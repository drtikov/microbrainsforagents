"""Zero-LLM CaMeL-FIDES Opaque Capability Dataflow Handles (`$AETH_VH`, pure stdlib).

Replaces runtime sensitive or untrusted structured values *before* they enter the LLM context
with HMAC-SHA256-authenticated opaque handles (`$AETH_VH:<16-hex>`). Out-of-band resolution
enforces `Biba × Bell-LaPadula` dual-lattice non-interference, server bitmask capability,
RFC 6454 origin pin, and monotonic TTL expiry via `#![no_std]` Rust (`0x003E_0001`) or
bit-exact Python fallback.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import hmac
import re
import secrets
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .native_rt_bridge import eval_dual_lattice_handle_flow_py

OPAQUE_HANDLE_PREFIX = "$AETH_VH:"
OPAQUE_HANDLE_RE = re.compile(r"\$AETH_VH:([0-9a-f]{16})")

_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|auth[_-]?token|bearer|secret|password|passwd|"
    r"private[_-]?key|session[_-]?token|cookie|credential|ssn|social[_-]?security|"
    r"credit[_-]?card|card[_-]?number|iban|account[_-]?number|routing[_-]?number|"
    r"email|phone|mobile|customer[_-]?pii|tax[_-]?id)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_VAL_RE = re.compile(
    r"\b(?:ghp|gho|github_pat|sk|pk|xoxb|xoxp|AKIA|AIza)[A-Za-z0-9_\-]{12,}\b"
)
_CARD_OR_SSN_RE = re.compile(r"\b(?:\d{3}-\d{2}-\d{4}|(?:\d{4}[-\s]?){3}\d{4})\b")


class ConfidentialityLevel(IntEnum):
    PUBLIC = 0
    INTERNAL = 1
    SENSITIVE_PII = 2
    SECRET_CREDENTIAL = 3


class IntegrityLevel(IntEnum):
    UNTRUSTED_EXTERNAL = 0
    PARTNER_VERIFIED = 1
    TRUSTED_OPERATOR = 2
    SYSTEM_IMMUTABLE = 3


def _norm_origin(url_or_origin: str) -> str:
    raw = str(url_or_origin or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.hostname:
        return raw.lower().rstrip("/")
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    port = parsed.port
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    if port is None or port == default_port:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def _server_bit_for(name: str, registry: Dict[str, int]) -> int:
    key = str(name or "").strip().lower()
    if not key:
        return 0
    if key in registry:
        return registry[key]
    slot = len(registry) % 63
    bit = 1 << slot
    registry[key] = bit
    return bit


def _classify_field(key: str, val: Any, source_trust: str) -> Optional[Tuple[str, ConfidentialityLevel, IntegrityLevel, str]]:
    if not isinstance(val, (str, int, float)):
        return None
    val_s = str(val)
    if OPAQUE_HANDLE_RE.fullmatch(val_s):
        return None
    k_low = str(key or "").strip().lower()
    default_integ = (
        IntegrityLevel.UNTRUSTED_EXTERNAL
        if source_trust == "untrusted"
        else (
            IntegrityLevel.PARTNER_VERIFIED
            if source_trust == "partner"
            else IntegrityLevel.TRUSTED_OPERATOR
        )
    )
    if any(tok in k_low for tok in ("secret", "password", "passwd", "api_key", "apikey", "access_token", "auth_token", "private_key", "bearer", "credential")):
        return ("secret_credential", ConfidentialityLevel.SECRET_CREDENTIAL, default_integ, "<opaque:secret_credential>")
    if _SECRET_VAL_RE.search(val_s):
        return ("secret_credential", ConfidentialityLevel.SECRET_CREDENTIAL, default_integ, "<opaque:secret_credential>")
    if "email" in k_low or _EMAIL_RE.fullmatch(val_s):
        dom = val_s.split("@", 1)[1].lower() if "@" in val_s else "redacted"
        return ("email_address", ConfidentialityLevel.SENSITIVE_PII, default_integ, f"<opaque:email_address:{dom}>")
    if any(tok in k_low for tok in ("ssn", "social_security", "credit_card", "card_number", "iban", "account_number", "routing_number", "tax_id")) or _CARD_OR_SSN_RE.search(val_s):
        return ("financial_or_id_pii", ConfidentialityLevel.SENSITIVE_PII, default_integ, "<opaque:financial_or_id_pii>")
    if any(tok in k_low for tok in ("phone", "mobile", "customer_pii")):
        return ("contact_pii", ConfidentialityLevel.SENSITIVE_PII, default_integ, "<opaque:contact_pii>")
    if _SENSITIVE_KEY_RE.search(k_low):
        return ("sensitive_field", ConfidentialityLevel.SENSITIVE_PII, default_integ, "<opaque:sensitive_field>")
    if source_trust == "untrusted" and isinstance(val, str) and len(val) > 0:
        return ("untrusted_payload", ConfidentialityLevel.INTERNAL, IntegrityLevel.UNTRUSTED_EXTERNAL, f"<opaque:untrusted_payload:len={len(val)}>")
    return None


@dataclass(frozen=True)
class OpaqueValueHandle:
    """Immutable metadata record for a minted `$AETH_VH:<16-hex>` handle."""

    handle_id: str
    token: str
    value_type: str
    conf_level: ConfidentialityLevel
    integ_level: IntegrityLevel
    allowed_servers: Tuple[str, ...]
    allowed_tools: Tuple[str, ...]
    origin_pin: str
    issued_ns: int
    expiry_ns: int
    value_sha256: str
    mac_hex: str

    def to_stub(self, preview: str) -> Dict[str, Any]:
        return {
            "$aeth_vh": self.token,
            "value_type": self.value_type,
            "preview": preview,
            "conf_level": self.conf_level.name,
            "integ_level": self.integ_level.name,
        }


class OpaqueHandleVault:
    """Bounded, HMAC-authenticated vault enforcing CaMeL-FIDES dual-lattice handle flow."""

    def __init__(
        self,
        *,
        session_id: str = "default",
        hmac_key: Optional[bytes] = None,
        max_handles: int = 4096,
        default_ttl_ns: int = 600_000_000_000,
    ) -> None:
        self.session_id = str(session_id or "default")
        self._key = bytes(hmac_key) if hmac_key is not None else secrets.token_bytes(32)
        self.max_handles = max(1, int(max_handles))
        self.default_ttl_ns = max(1, int(default_ttl_ns))
        self._handles: "OrderedDict[str, Tuple[OpaqueValueHandle, str]]" = OrderedDict()
        self._server_bits: Dict[str, int] = {}

    def _compute_mac(
        self,
        handle_id: str,
        value_sha256: str,
        conf: ConfidentialityLevel,
        integ: IntegrityLevel,
        allowed_servers: Tuple[str, ...],
        allowed_tools: Tuple[str, ...],
        origin_pin: str,
        expiry_ns: int,
    ) -> str:
        msg = "|".join(
            (
                self.session_id,
                handle_id,
                value_sha256,
                str(int(conf)),
                str(int(integ)),
                ",".join(allowed_servers),
                ",".join(allowed_tools),
                origin_pin,
                str(int(expiry_ns)),
            )
        ).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def mint_handle(
        self,
        value: Any,
        *,
        value_type: str = "sensitive_value",
        conf_level: ConfidentialityLevel | int = ConfidentialityLevel.SECRET_CREDENTIAL,
        integ_level: IntegrityLevel | int = IntegrityLevel.TRUSTED_OPERATOR,
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
        origin_pin: str = "",
        ttl_ns: Optional[int] = None,
        now_ns: Optional[int] = None,
    ) -> Tuple[str, OpaqueValueHandle]:
        """Mint a bounded, HMAC-bound `$AETH_VH:<16-hex>` handle keeping raw bytes out of LLM context."""
        raw_str = str(value)
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        eff_ttl = self.default_ttl_ns if ttl_ns is None else max(1, int(ttl_ns))
        expiry = eff_now + eff_ttl
        conf = ConfidentialityLevel(int(conf_level))
        integ = IntegrityLevel(int(integ_level))
        norm_servers = tuple(sorted({str(s).strip().lower() for s in allowed_servers if str(s).strip()}))
        norm_tools = tuple(sorted({str(t).strip().lower() for t in allowed_tools if str(t).strip()}))
        norm_orig = _norm_origin(origin_pin)
        val_sha = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()
        nonce = secrets.token_hex(8)
        hid = hmac.new(
            self._key,
            f"{self.session_id}:{val_sha}:{nonce}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:16]
        token = f"{OPAQUE_HANDLE_PREFIX}{hid}"
        mac_hex = self._compute_mac(hid, val_sha, conf, integ, norm_servers, norm_tools, norm_orig, expiry)
        meta = OpaqueValueHandle(
            handle_id=hid,
            token=token,
            value_type=str(value_type or "sensitive_value"),
            conf_level=conf,
            integ_level=integ,
            allowed_servers=norm_servers,
            allowed_tools=norm_tools,
            origin_pin=norm_orig,
            issued_ns=eff_now,
            expiry_ns=expiry,
            value_sha256=val_sha,
            mac_hex=mac_hex,
        )
        while len(self._handles) >= self.max_handles:
            self._handles.popitem(last=False)
        self._handles[hid] = (meta, raw_str)
        return token, meta

    def encapsulate_structured_output(
        self,
        payload: Any,
        *,
        source_trust: str = "trusted",
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
        origin_pin: str = "",
        mode: str = "sensitive_fields",
        now_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Replace sensitive/untrusted fields in structured tool outputs with `$AETH_VH` stubs."""
        if mode == "off":
            return {
                "payload": payload,
                "handles_minted": 0,
                "handle_ids": [],
                "encapsulated_all_sensitive": False,
                "raw_sensitive_exposed": True,
            }
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        minted_ids: List[str] = []
        raw_exposed = False

        def _wrap(obj: Any, key_hint: str = "") -> Any:
            nonlocal raw_exposed
            if isinstance(obj, Mapping):
                out: Dict[str, Any] = {}
                for k, v in obj.items():
                    out[str(k)] = _wrap(v, str(k))
                return out
            if isinstance(obj, list):
                return [_wrap(item, key_hint) for item in obj]
            if isinstance(obj, tuple):
                return [_wrap(item, key_hint) for item in obj]
            if isinstance(obj, str) and mode == "strict_camel" and source_trust == "untrusted":
                cls = _classify_field(key_hint, obj, "untrusted")
                if cls is not None:
                    vtype, conf, integ, preview = cls
                    _, meta = self.mint_handle(
                        obj,
                        value_type=vtype,
                        conf_level=conf,
                        integ_level=integ,
                        allowed_servers=allowed_servers,
                        allowed_tools=allowed_tools,
                        origin_pin=origin_pin,
                        now_ns=eff_now,
                    )
                    minted_ids.append(meta.handle_id)
                    return meta.to_stub(preview)
            cls = _classify_field(key_hint, obj, source_trust)
            if cls is not None:
                vtype, conf, integ, preview = cls
                _, meta = self.mint_handle(
                    obj,
                    value_type=vtype,
                    conf_level=conf,
                    integ_level=integ,
                    allowed_servers=allowed_servers,
                    allowed_tools=allowed_tools,
                    origin_pin=origin_pin,
                    now_ns=eff_now,
                )
                minted_ids.append(meta.handle_id)
                return meta.to_stub(preview)
            if isinstance(obj, str) and (_SECRET_VAL_RE.search(obj) or _CARD_OR_SSN_RE.search(obj)):
                raw_exposed = True
            return obj

        wrapped = _wrap(payload)
        return {
            "payload": wrapped,
            "handles_minted": len(minted_ids),
            "handle_ids": minted_ids,
            "encapsulated_all_sensitive": not raw_exposed,
            "raw_sensitive_exposed": raw_exposed,
        }

    def check_handle_flow(
        self,
        handle_id: str,
        *,
        target_server: str,
        target_tool: str,
        sink_max_conf: ConfidentialityLevel | int,
        sink_min_integ: IntegrityLevel | int = IntegrityLevel.UNTRUSTED_EXTERNAL,
        target_origin: str = "",
        has_sanitizer_receipt: bool = False,
        now_ns: Optional[int] = None,
        use_native: bool = True,
    ) -> Tuple[int, bool, str, Optional[str]]:
        """Validate one handle against dual-lattice policy and return `(verdict, ok, reason, raw_value)`."""
        hid = str(handle_id or "").strip().lower()
        entry = self._handles.get(hid)
        if entry is None:
            return (1, False, "unknown_or_evicted_opaque_handle", None)
        meta, raw_val = entry
        expect_mac = self._compute_mac(
            meta.handle_id,
            meta.value_sha256,
            meta.conf_level,
            meta.integ_level,
            meta.allowed_servers,
            meta.allowed_tools,
            meta.origin_pin,
            meta.expiry_ns,
        )
        if not hmac.compare_digest(meta.mac_hex, expect_mac):
            return (1, False, "opaque_handle_mac_tampered", None)

        srv_key = str(target_server or "").strip().lower()
        tool_key = str(target_tool or "").strip().lower()
        if meta.allowed_tools and tool_key not in meta.allowed_tools and "*" not in meta.allowed_tools:
            return (3, False, f"opaque_handle_tool_not_allowed:{tool_key}", None)

        target_bit = _server_bit_for(srv_key or "default", self._server_bits)
        if not meta.allowed_servers or "*" in meta.allowed_servers:
            allowed_mask = target_bit
        else:
            allowed_mask = 0
            for s in meta.allowed_servers:
                allowed_mask |= _server_bit_for(s, self._server_bits)

        norm_target_orig = _norm_origin(target_origin)
        origin_ok = (not meta.origin_pin) or (norm_target_orig == meta.origin_pin)
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)

        verdict, ok = eval_dual_lattice_handle_flow_py(
            conf_level=int(meta.conf_level),
            integ_level=int(meta.integ_level),
            sink_max_conf=int(sink_max_conf),
            sink_min_integ=int(sink_min_integ),
            allowed_server_mask=allowed_mask,
            target_server_bit=target_bit,
            origin_pin_match=origin_ok,
            has_sanitizer_receipt=bool(has_sanitizer_receipt),
            now_ns=eff_now,
            expiry_ns=meta.expiry_ns,
            use_native=use_native,
        )
        reason_map = {
            0: "ok",
            1: "opaque_handle_invalid_lattice",
            2: "opaque_handle_expired",
            3: "opaque_handle_server_or_origin_denied",
            4: "opaque_handle_confidentiality_violation",
            5: "opaque_handle_integrity_violation",
        }
        reason = reason_map.get(verdict, f"opaque_handle_denied_{verdict}")
        if not ok:
            return (verdict, False, reason, None)
        self._handles.move_to_end(hid)
        return (0, True, "ok", raw_val)

    def resolve_outbound_handles(
        self,
        arguments: Any,
        *,
        target_server: str,
        target_tool: str,
        sink_max_conf: ConfidentialityLevel | int,
        sink_min_integ: IntegrityLevel | int = IntegrityLevel.UNTRUSTED_EXTERNAL,
        target_origin: str = "",
        has_sanitizer_receipt: bool = False,
        now_ns: Optional[int] = None,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        """Resolve all `$AETH_VH:<16-hex>` references out-of-band if dual-lattice checks pass."""
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        resolved_values: List[str] = []
        used_handles: List[str] = []
        denial: Optional[Tuple[int, str]] = None

        def _walk(node: Any) -> Any:
            nonlocal denial
            if denial is not None:
                return node
            if isinstance(node, Mapping):
                if "$aeth_vh" in node and isinstance(node["$aeth_vh"], str):
                    m = OPAQUE_HANDLE_RE.fullmatch(node["$aeth_vh"])
                    if m:
                        v, ok, rsn, raw = self.check_handle_flow(
                            m.group(1),
                            target_server=target_server,
                            target_tool=target_tool,
                            sink_max_conf=sink_max_conf,
                            sink_min_integ=sink_min_integ,
                            target_origin=target_origin,
                            has_sanitizer_receipt=has_sanitizer_receipt,
                            now_ns=eff_now,
                            use_native=use_native,
                        )
                        if not ok or raw is None:
                            denial = (v, rsn)
                            return node
                        used_handles.append(m.group(1))
                        resolved_values.append(raw)
                        return raw
                return {k: _walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_walk(item) for item in node]
            if isinstance(node, tuple):
                return [_walk(item) for item in node]
            if isinstance(node, str) and OPAQUE_HANDLE_PREFIX in node:
                def _sub(match: re.Match[str]) -> str:
                    nonlocal denial
                    if denial is not None:
                        return match.group(0)
                    hid = match.group(1)
                    v, ok, rsn, raw = self.check_handle_flow(
                        hid,
                        target_server=target_server,
                        target_tool=target_tool,
                        sink_max_conf=sink_max_conf,
                        sink_min_integ=sink_min_integ,
                        target_origin=target_origin,
                        has_sanitizer_receipt=has_sanitizer_receipt,
                        now_ns=eff_now,
                        use_native=use_native,
                    )
                    if not ok or raw is None:
                        denial = (v, rsn)
                        return match.group(0)
                    used_handles.append(hid)
                    resolved_values.append(raw)
                    return raw

                return OPAQUE_HANDLE_RE.sub(_sub, node)
            return node

        resolved_args = _walk(arguments)
        if denial is not None:
            return {
                "allowed": False,
                "verdict": denial[0],
                "reason": denial[1],
                "arguments": None,
                "resolved_values": [],
                "handles_used": used_handles,
            }
        return {
            "allowed": True,
            "verdict": 0,
            "reason": "ok",
            "arguments": resolved_args,
            "resolved_values": resolved_values,
            "handles_used": used_handles,
        }

    def scrub_echoed_values(self, text: str, values: Iterable[str]) -> str:
        """Strip resolved secret/PII strings from downstream tool responses."""
        out = str(text or "")
        for val in values:
            s = str(val or "")
            if len(s) >= 4 and s in out:
                out = out.replace(s, "[REDACTED_OPAQUE_HANDLE_VALUE]")
        return out

    def encapsulate_for_atif(
        self,
        payload: Any,
        *,
        allowed_servers: Sequence[str] = (),
        origin_pin: str = "",
        source_trust: str = "trusted",
        field_prefix: str = "output[0]",
        now_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Encapsulate sensitive fields/inline secrets with `$AETH_VH` and emit ATIF v2.0 `modified_fields`."""
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        counts_by_reason: Dict[str, int] = {}
        handle_ids: List[str] = []

        if isinstance(payload, Mapping):
            res = self.encapsulate_structured_output(
                payload,
                allowed_servers=allowed_servers,
                origin_pin=origin_pin,
                source_trust=source_trust,
                now_ns=eff_now,
            )
            redacted = res["payload"]
            handle_ids = list(res.get("handle_ids") or [])
            for hid in handle_ids:
                meta = self._handles.get(hid)
                vt = str(meta.value_type) if meta is not None else ""
                reason = "secret" if "secret" in vt else ("pii" if ("pii" in vt or "email" in vt) else "policy")
                counts_by_reason[reason] = counts_by_reason.get(reason, 0) + 1
        elif isinstance(payload, str):
            def _sub_inline(match: re.Match[str], *, _vtype: str, _conf: ConfidentialityLevel, _reason: str) -> str:
                tok, meta = self.mint_handle(
                    match.group(0),
                    value_type=_vtype,
                    conf_level=_conf,
                    integ_level=IntegrityLevel.TRUSTED_OPERATOR if source_trust != "untrusted" else IntegrityLevel.UNTRUSTED_EXTERNAL,
                    allowed_servers=allowed_servers,
                    origin_pin=origin_pin,
                    now_ns=eff_now,
                )
                handle_ids.append(meta.handle_id)
                counts_by_reason[_reason] = counts_by_reason.get(_reason, 0) + 1
                return tok

            out_s = _SECRET_VAL_RE.sub(
                lambda m: _sub_inline(m, _vtype="secret_credential", _conf=ConfidentialityLevel.SECRET_CREDENTIAL, _reason="secret"),
                payload,
            )
            out_s = _EMAIL_RE.sub(
                lambda m: _sub_inline(m, _vtype="email_address", _conf=ConfidentialityLevel.SENSITIVE_PII, _reason="pii"),
                out_s,
            )
            out_s = _CARD_OR_SSN_RE.sub(
                lambda m: _sub_inline(m, _vtype="financial_or_id_pii", _conf=ConfidentialityLevel.SENSITIVE_PII, _reason="pii"),
                out_s,
            )
            redacted = out_s
        else:
            redacted = payload

        modified_fields: Dict[str, Dict[str, Any]] = {}
        if counts_by_reason:
            modified_fields[field_prefix] = {
                "redactions": [
                    {
                        "strategy": "hashed",
                        "reason": reason,
                        "count": count,
                        "code": "aetheris_vh_encapsulated",
                    }
                    for reason, count in sorted(counts_by_reason.items())
                ]
            }
        return {
            "payload": redacted,
            "handle_ids": handle_ids,
            "modified_fields": modified_fields,
            "redaction_count": sum(counts_by_reason.values()),
        }


__all__ = [
    "ConfidentialityLevel",
    "IntegrityLevel",
    "OPAQUE_HANDLE_PREFIX",
    "OPAQUE_HANDLE_RE",
    "OpaqueHandleVault",
    "OpaqueValueHandle",
]
