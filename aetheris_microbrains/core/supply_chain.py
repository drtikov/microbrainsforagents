"""SBOM generation and signed artifact provenance for robot software bundles.

Provides two stdlib-only primitives used by release and fleet-bundle checks:

* :func:`build_cyclonedx_sbom` - a minimal CycloneDX 1.5 document describing the
  package and its components (name, version, purl, hashes).
* :class:`ProvenanceManifest` plus DSSE-style signing/verification built on the
  in-repo RFC 8032 Ed25519 implementation - so a wheel, native bundle, fleet
  bundle or brain-weight manifest can be verified end to end.

Verification is fail-closed: a missing artifact, a size/hash mismatch, an
unknown payload type or a bad signature all produce an explicit problem rather
than a silent pass.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)

DSSE_PAYLOAD_TYPE = "application/vnd.aetheris.provenance+json"

log = logging.getLogger(__name__)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, os.PathLike]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Component:
    """One SBOM component entry."""

    name: str
    version: str
    purl: str
    license: str = ""
    hashes: Tuple[Tuple[str, str], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "type": "library",
            "name": self.name,
            "version": self.version,
            "purl": self.purl,
            "bom-ref": f"{self.purl}@{self.version}",
        }
        if self.license:
            out["licenses"] = [{"license": {"id": self.license}}]
        if self.hashes:
            out["hashes"] = [{"alg": alg, "content": val} for alg, val in self.hashes]
        return out


def build_cyclonedx_sbom(
    package_name: str,
    version: str,
    components: Sequence[Component] = (),
    *,
    serial_number: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a minimal CycloneDX 1.5 BOM as a plain dict."""
    serial = serial_number or f"urn:uuid:{uuid.uuid4()}"
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "timestamp": ts,
            "component": {
                "type": "application",
                "name": package_name,
                "version": version,
                "bom-ref": f"pkg:pypi/{package_name}@{version}",
            },
        },
        "components": [c.to_dict() for c in components],
    }


def write_sbom(path: Union[str, os.PathLike], sbom: Dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(sbom, indent=2, sort_keys=True), encoding="utf-8")


def default_distribution_components(
    version: str,
    *,
    package_dir: Optional[Union[str, os.PathLike]] = None,
    repo_root: Optional[Union[str, os.PathLike]] = None,
) -> List[Component]:
    """Enumerate the shipped distribution: package, brain manifests and native artifacts.

    This is what the bare ``aetheris sbom`` command reports so that the
    document is a meaningful bill of materials instead of an empty list.
    """
    pkg = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parents[1]
    root = Path(repo_root) if repo_root is not None else pkg.parent
    components: List[Component] = [
        Component("aetheris-microbrains", str(version), "pkg:pypi/aetheris-microbrains", license="Apache-2.0")
    ]
    seen = {c.purl for c in components}

    def _add(comp: Component) -> None:
        if comp.purl not in seen:
            seen.add(comp.purl)
            components.append(comp)

    brain_dir = pkg / "memory" / "store" / "neuro_brains"
    if brain_dir.is_dir():
        for meta in sorted(brain_dir.glob("*_meta.json")):
            name = meta.stem[: -len("_meta")] if meta.stem.endswith("_meta") else meta.stem
            weights = brain_dir / f"{name}_weights.npz"
            if not weights.is_file():
                # A hashless component weakens the BOM: skip it and say so.
                log.warning("SBOM: skipping brain %s (missing %s)", name, weights.name)
                continue
            _add(
                Component(name, "brain", f"pkg:aetheris/brain/{name}",
                          hashes=(("SHA-256", sha256_file(weights)),))
            )

    native_patterns = (
        "rust/*/target/release/*.exe",
        "rust/*/target/release/*.dll",
        "rust/*/target/release/*.so",
        "rust/*/target/release/*.dylib",
        "rust/aetheris-gate/target/wasm32-unknown-unknown/release/*.wasm",
    )
    for pattern in native_patterns:
        for artifact in sorted(root.glob(pattern)):
            _add(
                Component(
                    artifact.stem,
                    "native",
                    f"pkg:aetheris/native/{artifact.stem}",
                    hashes=(("SHA-256", sha256_file(artifact)),),
                )
            )
    return components


@dataclass(frozen=True)
class Artifact:
    """A file covered by a provenance manifest (path relative to the root)."""

    path: str
    sha256: str
    size: int

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size}


@dataclass
class ProvenanceManifest:
    """Hash inventory of a distributable tree, signed as a DSSE envelope."""

    subject: str
    artifacts: List[Artifact] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    builder: str = "aetheris-microbrains"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-provenance/v1",
            "subject": self.subject,
            "created_at": self.created_at,
            "builder": self.builder,
            "artifacts": [a.to_dict() for a in self.artifacts],
        }

    def canonical_payload(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")


def collect_artifacts(
    root: Union[str, os.PathLike],
    relative_files: Optional[Iterable[str]] = None,
    *,
    exclude_suffixes: Sequence[str] = (".pyc",),
) -> List[Artifact]:
    """Hash the given relative files (or every file under ``root``)."""
    root_p = Path(root)
    if relative_files is None:
        candidates = sorted(p for p in root_p.rglob("*") if p.is_file())
    else:
        candidates = sorted(root_p / rel for rel in relative_files)
    out: List[Artifact] = []
    for p in candidates:
        if not p.is_file() or p.suffix in exclude_suffixes:
            continue
        out.append(
            Artifact(
                path=p.relative_to(root_p).as_posix(),
                sha256=sha256_file(p),
                size=p.stat().st_size,
            )
        )
    return out


def create_manifest(
    root: Union[str, os.PathLike],
    *,
    subject: str = "aetheris",
    relative_files: Optional[Iterable[str]] = None,
) -> ProvenanceManifest:
    return ProvenanceManifest(subject=subject, artifacts=collect_artifacts(root, relative_files))


def verify_artifacts(root: Union[str, os.PathLike], manifest: ProvenanceManifest) -> List[str]:
    """Return a list of problems; empty means every artifact matches."""
    root_p = Path(root)
    problems: List[str] = []
    for a in manifest.artifacts:
        target = root_p / a.path
        if not target.is_file():
            problems.append(f"missing artifact: {a.path}")
            continue
        if target.stat().st_size != a.size:
            problems.append(f"size mismatch: {a.path}")
            continue
        if sha256_file(target) != a.sha256:
            problems.append(f"hash mismatch: {a.path}")
    return problems


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


def sign_manifest(manifest: ProvenanceManifest, seed32: bytes) -> Dict[str, Any]:
    """Wrap a manifest in a DSSE-style envelope signed with Ed25519."""
    payload = manifest.canonical_payload()
    signature = ed25519_sign(seed32, payload)
    pubkey = ed25519_public_key_from_seed(seed32)
    return {
        "payloadType": DSSE_PAYLOAD_TYPE,
        "payload": _b64(payload),
        "signatures": [{"keyid": sha256_bytes(pubkey)[:16], "sig": _b64(signature)}],
    }


def verify_signed_manifest(
    envelope: Dict[str, Any],
    public_key32: bytes,
    *,
    transparency_receipt: Optional[Dict[str, Any]] = None,
    trusted_log_pubkey32: Optional[bytes] = None,
) -> Tuple[bool, Optional[ProvenanceManifest], List[str]]:
    """Verify a DSSE envelope (with optional RFC 6962 transparency receipt); returns (ok, manifest, problems)."""
    problems: List[str] = []
    if envelope.get("payloadType") != DSSE_PAYLOAD_TYPE:
        problems.append(f"unexpected payloadType: {envelope.get('payloadType')!r}")
        return False, None, problems
    try:
        payload = _unb64(str(envelope.get("payload") or ""))
    except (ValueError, TypeError):
        return False, None, ["payload is not valid base64"]
    sigs = envelope.get("signatures") or []
    if not isinstance(sigs, list) or not sigs:
        return False, None, ["envelope has no signatures"]
    verified = False
    for entry in sigs:
        try:
            sig = _unb64(str(entry.get("sig") or ""))
        except (ValueError, TypeError):
            continue
        if ed25519_verify(public_key32, payload, sig):
            verified = True
            break
    if not verified:
        problems.append("no valid Ed25519 signature")
        return False, None, problems
    if transparency_receipt is not None:
        from .transparency_merkle_and_slsa import verify_transparency_receipt

        tr = verify_transparency_receipt(
            transparency_receipt,
            expected_leaf_data=payload,
            trusted_log_pubkey32=trusted_log_pubkey32,
        )
        if not tr.get("valid"):
            problems.append(f"transparency proof failed: {tr.get('reason_code')}")
            return False, None, problems
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False, None, ["payload is not valid JSON"]
    if data.get("schema") != "aetheris-provenance/v1":
        return False, None, [f"unexpected manifest schema: {data.get('schema')!r}"]
    manifest = ProvenanceManifest(
        subject=str(data.get("subject", "")),
        artifacts=[
            Artifact(path=str(a["path"]), sha256=str(a["sha256"]), size=int(a["size"]))
            for a in data.get("artifacts", [])
        ],
        created_at=str(data.get("created_at", "")),
        builder=str(data.get("builder", "")),
    )
    return True, manifest, problems


def verify_slsa_v1_bundle(
    envelope: Dict[str, Any],
    *,
    trusted_pubkey32: bytes,
    expected_sha256_hex: str,
    allowed_builders: Sequence[str],
    expected_source_repo: Optional[str] = None,
    transparency_receipt: Optional[Dict[str, Any]] = None,
    trusted_log_pubkey32: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Delegate DSSE in-toto Statement v1 / SLSA v1.0 provenance verification."""
    from .transparency_merkle_and_slsa import verify_slsa_v1_provenance_dsse

    return verify_slsa_v1_provenance_dsse(
        envelope,
        trusted_pubkey32=trusted_pubkey32,
        expected_sha256_hex=expected_sha256_hex,
        allowed_builders=allowed_builders,
        expected_source_repo=expected_source_repo,
        transparency_receipt=transparency_receipt,
        trusted_log_pubkey32=trusted_log_pubkey32,
    )
