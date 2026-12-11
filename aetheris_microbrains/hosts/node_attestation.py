"""Fleet node attestation contract (envelope verified; hardware root asserted, not independently verified).

Collecting TPM 2.0 quotes or Secure Enclave attestations needs a hardware
agent; this module verifies the resulting evidence envelope and enforces the
deployment policy:

* the node must be in the trusted key set,
* the nonce must match the challenge (anti-replay),
* the evidence must be fresh and not from the future,
* the root of trust must be known, and hardware-backed when required,
* the Ed25519 signature must verify over the canonical payload.

A software Ed25519 root exists for development and tests only; it is rejected
whenever ``require_hardware=True``. A node that fails verification must never
feed its state into distributed CBF calculations.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from ..core.ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)

HARDWARE_ROOTS = frozenset({"tpm2", "tpm2_quote", "secure_enclave", "nitro_enclave"})
SOFTWARE_ROOTS = frozenset({"software_ed25519"})

# External agents are responsible for producing evidence for these roots.
EXTERNAL_EVIDENCE_REQUIRED = {
    "tpm2": "TPM2 quote over the nonce with AK-signed PCR digests",
    "secure_enclave": "DeviceCheck/App Attest style hardware attestation",
    "nitro_enclave": "AWS Nitro attestation document with a verified certificate chain",
}


@dataclass(frozen=True)
class AttestationEvidence:
    """Signed attestation for one fleet node."""

    node_id: str
    nonce: str
    root_of_trust: str
    public_key: bytes
    signature: bytes
    issued_at_s: float
    pcr_digests: Tuple[Tuple[str, str], ...] = ()

    @property
    def hardware_backed(self) -> bool:
        return str(self.root_of_trust).strip().lower() in HARDWARE_ROOTS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "nonce": self.nonce,
            "root_of_trust": self.root_of_trust,
            "public_key": bytes(self.public_key).hex(),
            "signature": bytes(self.signature).hex(),
            "issued_at_s": float(self.issued_at_s),
            "pcr_digests": [[str(k), str(v)] for k, v in self.pcr_digests],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AttestationEvidence":
        return cls(
            node_id=str(data["node_id"]),
            nonce=str(data["nonce"]),
            root_of_trust=str(data["root_of_trust"]),
            public_key=bytes.fromhex(str(data["public_key"])),
            signature=bytes.fromhex(str(data["signature"])),
            issued_at_s=float(data["issued_at_s"]),
            pcr_digests=tuple((str(k), str(v)) for k, v in (data.get("pcr_digests") or ())),
        )

    def canonical_payload(self) -> bytes:
        body = {
            "node_id": str(self.node_id),
            "nonce": str(self.nonce),
            "root_of_trust": str(self.root_of_trust).strip().lower(),
            "public_key": bytes(self.public_key).hex(),
            "issued_at_s": float(self.issued_at_s),
            "pcr_digests": [[str(k), str(v)] for k, v in sorted(self.pcr_digests)],
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class AttestationResult:
    ok: bool
    hardware_backed: bool
    root_of_trust: str
    reasons: list = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "hardware_backed": self.hardware_backed,
            "root_of_trust": self.root_of_trust,
            "reasons": list(self.reasons),
        }


def attest_node_software(
    node_id: str,
    seed32: bytes,
    nonce: str,
    *,
    now_s: Optional[float] = None,
    pcr_digests: Sequence[Tuple[str, str]] = (),
) -> AttestationEvidence:
    """Produce a *software-root* attestation (development/tests only)."""
    issued = float(time.time() if now_s is None else now_s)
    pub = ed25519_public_key_from_seed(seed32)
    evidence = AttestationEvidence(
        node_id=str(node_id),
        nonce=str(nonce),
        root_of_trust="software_ed25519",
        public_key=pub,
        signature=b"",
        issued_at_s=issued,
        pcr_digests=tuple((str(k), str(v)) for k, v in pcr_digests),
    )
    return replace(evidence, signature=ed25519_sign(seed32, evidence.canonical_payload()))


def verify_node_attestation(
    evidence: AttestationEvidence,
    *,
    expected_nonce: str,
    trusted_keys: Union[Mapping[str, bytes], Sequence[bytes]],
    now_s: Optional[float] = None,
    max_age_s: float = 30.0,
    require_hardware: bool = False,
) -> AttestationResult:
    """Fail-closed verification of a node attestation envelope."""
    reasons: list = []
    now = float(time.time() if now_s is None else now_s)
    root = str(evidence.root_of_trust).strip().lower()
    hardware = root in HARDWARE_ROOTS
    if root not in HARDWARE_ROOTS and root not in SOFTWARE_ROOTS:
        reasons.append("unknown_root_of_trust")
    if require_hardware and not hardware:
        reasons.append("hardware_root_required")
    if str(evidence.nonce) != str(expected_nonce):
        reasons.append("nonce_mismatch")
    age = now - float(evidence.issued_at_s)
    if not math.isfinite(age):
        reasons.append("invalid_timestamp")
    elif age < -1e-6:
        reasons.append("future_timestamp")
    elif age > float(max_age_s):
        reasons.append("stale_attestation")

    if isinstance(trusted_keys, Mapping):
        trusted = trusted_keys.get(str(evidence.node_id))
        if trusted is not None and bytes(trusted) != bytes(evidence.public_key):
            # The attested key field must agree with the pinned key for the node.
            reasons.append("attested_key_mismatch")
    else:
        trusted = next((k for k in trusted_keys if bytes(k) == bytes(evidence.public_key)), None)
    if trusted is None:
        reasons.append("untrusted_node")
    elif not ed25519_verify(trusted, evidence.canonical_payload(), evidence.signature):
        reasons.append("invalid_signature")
    return AttestationResult(not reasons, hardware, root, reasons)
