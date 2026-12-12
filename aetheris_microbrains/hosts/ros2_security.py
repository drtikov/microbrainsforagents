"""SROS2 / DDS-Security enclave validation (pure stdlib, fail-closed).

ROS 2 security is off by default; when enabled, a node's identity is an
*enclave* containing a certificate, private key, ``permissions.xml`` (what the
node may publish/subscribe/call) and ``governance.xml`` (what must be
authenticated/encrypted).  A robot that silently falls back to unsecured DDS
after a misconfiguration is worse off than one that refuses to start, so every
check here fails closed.

Parsing is deliberately hardened: XML containing a DOCTYPE or ENTITY
declaration is rejected before parsing (no external entity expansion), and
certificate/key material is validated as a matching pair with the stdlib
``ssl`` module.
"""

from __future__ import annotations

import ssl
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
from xml.etree import ElementTree as ET

_TOPIC_OPS = ("publish", "subscribe", "call", "execute")


class EnclaveError(RuntimeError):
    """Raised for malformed or unsafe enclave configuration."""


@dataclass
class EnclavePolicy:
    """Parsed permissions/governance of one SROS2 enclave."""

    name: str
    publish: Set[str] = field(default_factory=set)
    subscribe: Set[str] = field(default_factory=set)
    call: Set[str] = field(default_factory=set)
    execute: Set[str] = field(default_factory=set)
    deny_topics: Set[str] = field(default_factory=set)
    default_allow: bool = False
    topic_protection: Dict[str, Dict[str, str]] = field(default_factory=dict)
    default_protection: Dict[str, str] = field(default_factory=dict)
    unauthenticated_participants_allowed: bool = True
    has_governance: bool = False

    def allows(self, topic: str, operation: str) -> bool:
        op = str(operation).strip().lower()
        if op not in _TOPIC_OPS:
            raise ValueError(f"unknown topic operation {operation!r}")
        topic = _normalize_topic(topic)
        if _matches_any(topic, self.deny_topics):
            return False
        allowed = getattr(self, op)
        matched = _matches_any(topic, allowed)
        if matched:
            return True
        return bool(self.default_allow)

    def protection(self, topic: str, direction: str) -> str:
        """Return the protection kind (NONE/ENCRYPT) for a topic direction."""
        topic = _normalize_topic(topic)
        for pattern, kinds in self.topic_protection.items():
            if _topic_matches(topic, pattern):
                return str(kinds.get(direction, kinds.get("default", "NONE"))).upper()
        return str(self.default_protection.get(direction, "NONE")).upper()

    def is_encrypted(self, topic: str, direction: str) -> bool:
        return self.protection(topic, direction) == "ENCRYPT"


def _normalize_topic(topic: str) -> str:
    return str(topic or "").strip().lstrip("/")


def _topic_matches(topic: str, pattern: str) -> bool:
    topic = _normalize_topic(topic)
    pattern = _normalize_topic(pattern)
    if pattern in ("*", topic):
        return True
    if pattern.endswith("*"):
        return topic.startswith(pattern[:-1])
    return False


def _matches_any(topic: str, patterns: Iterable[str]) -> bool:
    return any(_topic_matches(topic, p) for p in patterns)


def _reject_dtd(text: str, origin: str) -> None:
    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise EnclaveError(f"{origin}: DTD/ENTITY declarations are not allowed")


def _parse_xml(path: Path) -> ET.Element:
    try:
        text = path.read_text(encoding="utf-8", errors="strict")
    except OSError as exc:
        raise EnclaveError(f"cannot read {path}: {exc}") from exc
    _reject_dtd(text, str(path))
    try:
        return ET.fromstring(text)  # noqa: S314  # nosec B314 - DOCTYPE/ENTITY rejected above
    except ET.ParseError as exc:
        raise EnclaveError(f"{path}: invalid XML: {exc}") from exc


def _topic_texts(scope: ET.Element, tag: str) -> List[str]:
    out: List[str] = []
    for node in scope.findall(f".//{tag}/topics/topic") + scope.findall(f".//{tag}/topic"):
        text = (node.text or "").strip()
        if text:
            out.append(text)
    return out


def parse_permissions(path: Union[str, Path], name: Optional[str] = None) -> EnclavePolicy:
    """Parse an SROS2 ``permissions.xml`` into an :class:`EnclavePolicy`."""
    p = Path(path)
    root = _parse_xml(p)
    if root.tag != "permissions":
        raise EnclaveError(f"{p}: root element is {root.tag!r}, expected 'permissions'")
    policy = EnclavePolicy(name=name or p.parent.name)
    grants = root.findall("./grant")
    if not grants:
        raise EnclaveError(f"{p}: no <grant> element")
    default_nodes = root.findall(".//default")
    if default_nodes:
        policy.default_allow = (default_nodes[-1].text or "").strip().upper() == "ALLOW"
    for grant in grants:
        for rule in grant.findall("./deny_rule"):
            for op in _TOPIC_OPS:
                for topic in _topic_texts(rule, op):
                    policy.deny_topics.add(_normalize_topic(topic))
        for rule in grant.findall("./allow_rule"):
            for op in _TOPIC_OPS:
                getattr(policy, op).update(_normalize_topic(t) for t in _topic_texts(rule, op))
    return policy


def parse_governance(path: Union[str, Path], policy: EnclavePolicy) -> EnclavePolicy:
    """Merge a ``governance.xml`` protection profile into ``policy``."""
    p = Path(path)
    root = _parse_xml(p)
    policy.has_governance = True
    for node in root.findall(".//allow_unauthenticated_participants"):
        policy.unauthenticated_participants_allowed = (node.text or "").strip().lower() == "true"
    for tag, key in (
        ("discovery_protection_kind", "discovery"),
        ("rtps_protection_kind", "rtps"),
        ("read_access_protection_kind", "read"),
        ("write_access_protection_kind", "write"),
    ):
        node = root.find(f".//{tag}")
        if node is not None and (node.text or "").strip():
            policy.default_protection[key] = (node.text or "").strip().upper()
    for rule in root.findall(".//topic_access_rules/topic_rule"):
        expr_node = rule.find("topic_expression")
        if expr_node is None:
            continue
        expr = _normalize_topic(expr_node.text or "")
        kinds: Dict[str, str] = {}
        read = rule.find("read_access_protection_kind")
        write = rule.find("write_access_protection_kind")
        if read is not None and (read.text or "").strip():
            kinds["read"] = (read.text or "").strip().upper()
        if write is not None and (write.text or "").strip():
            kinds["write"] = (write.text or "").strip().upper()
        if kinds:
            policy.topic_protection[expr] = kinds
    return policy


def validate_keypair(cert_pem: Union[str, Path], key_pem: Union[str, Path]) -> bool:
    """True only when the certificate and private key form a usable TLS pair."""
    cert_path = Path(cert_pem)
    key_path = Path(key_pem)
    if not cert_path.is_file() or not key_path.is_file():
        return False
    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        return True
    except (ssl.SSLError, OSError, ValueError):
        return False


@dataclass
class SecurityCheck:
    ok: bool
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {"ok": self.ok, "failures": list(self.failures), "warnings": list(self.warnings)}


def load_enclave(directory: Union[str, Path], name: Optional[str] = None) -> Tuple[Optional[EnclavePolicy], SecurityCheck]:
    """Load and validate an enclave directory; returns (policy, check)."""
    d = Path(directory)
    check = SecurityCheck(ok=True)
    permissions = d / "permissions.xml"
    governance = d / "governance.xml"
    cert = d / "cert.pem"
    key = d / "key.pem"
    for required in (permissions, cert, key):
        if not required.is_file():
            check.ok = False
            check.failures.append(f"missing required enclave file: {required.name}")
    if not check.ok:
        return None, check
    policy = parse_permissions(permissions, name=name or d.name)
    if governance.is_file():
        policy = parse_governance(governance, policy)
    else:
        check.ok = False
        check.failures.append("missing governance.xml: protection profile cannot be verified")
    if not validate_keypair(cert, key):
        check.ok = False
        check.failures.append("cert.pem/key.pem is not a valid matching TLS key pair")
    return policy, check


def require_secure_enclave(
    directory: Union[str, Path],
    *,
    command_topics: Sequence[str] = (),
    sensor_topics: Sequence[str] = (),
) -> EnclavePolicy:
    """Fail-closed helper for ROS 2 startup paths: raise unless the enclave is safe.

    A robot bridge that cannot prove its DDS identity/permissions must not
    silently continue with unsecured communication.
    """
    policy, check = load_enclave(directory)
    if policy is None:
        raise EnclaveError("; ".join(check.failures) or "SROS2 enclave unavailable")
    verdict = verify_enclave(policy, command_topics=command_topics, sensor_topics=sensor_topics)
    if not verdict.ok:
        raise EnclaveError("; ".join(verdict.failures) or "SROS2 enclave failed verification")
    return policy


def verify_enclave(
    policy: EnclavePolicy,
    *,
    command_topics: Sequence[str] = (),
    sensor_topics: Sequence[str] = (),
) -> SecurityCheck:
    """Fail-closed check that command topics are writable and encrypted."""
    check = SecurityCheck(ok=True)
    if not policy.has_governance:
        check.ok = False
        check.failures.append("no governance profile: DDS traffic protection is unverified")
    if policy.default_allow:
        check.ok = False
        check.failures.append("permissions default is ALLOW; expected DENY")
    if policy.unauthenticated_participants_allowed:
        check.ok = False
        check.failures.append("governance allows unauthenticated participants")
    if "*" in policy.publish or "*" in policy.subscribe:
        check.warnings.append("wildcard topic permission grants broad access")
    for topic in command_topics:
        if not policy.allows(topic, "publish"):
            check.ok = False
            check.failures.append(f"command topic {topic!r} is not publish-allowed")
        if not policy.is_encrypted(topic, "write"):
            check.ok = False
            check.failures.append(f"command topic {topic!r} is not write-encrypted")
    for topic in sensor_topics:
        if not policy.allows(topic, "subscribe"):
            check.failures.append(f"sensor topic {topic!r} is not subscribe-allowed")
        if not policy.is_encrypted(topic, "read"):
            check.warnings.append(f"sensor topic {topic!r} is not read-encrypted")
    return check
