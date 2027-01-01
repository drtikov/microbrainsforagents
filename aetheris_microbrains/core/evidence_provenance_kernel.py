"""Cryptographic Evidence Provenance Kernel (`v0.55.0` hardening / `5.5`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe under ``python -O``).
Verifies independent Ed25519-signed receipts for:
  - Read-probe reconciliation of ``IN_DOUBT`` mutations (``read_probe_reconciliation``)
  - Human lifecycle transition co-signatures (``human_lifecycle_cosign``)
  - Post-repair calibrated cohort re-inspections (``cohort_reinspection_receipt``)

Prevents agent self-attestation, unsigned boolean flags, expired/future-skewed
timestamps, unpinned public keys, and nonce replay.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Set

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_verify,
)

DEFAULT_FORBIDDEN_PRINCIPALS: frozenset[str] = frozenset(
    {"agent", "agent_self", "llm", "mcp_proxy", "untrusted_model"}
)
MAX_CLOCK_SKEW_NS = 5_000_000_000


def _canonical_receipt_body(
    *,
    receipt_kind: str,
    payload: Mapping[str, Any],
    signer_principal: str,
    issued_at_ns: int,
    expires_at_ns: int,
    nonce: str,
) -> bytes:
    body = {
        "receipt_kind": str(receipt_kind),
        "payload": dict(payload),
        "signer_principal": str(signer_principal),
        "issued_at_ns": int(issued_at_ns),
        "expires_at_ns": int(expires_at_ns),
        "nonce": str(nonce),
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")


class EvidenceProvenanceKernel:
    """Ed25519 provenance mint/verify kernel blocking self-echo, unpinned keys & replay."""

    @staticmethod
    def mint_signed_receipt(
        *,
        receipt_kind: str,
        payload: Mapping[str, Any],
        signer_principal: str,
        signing_seed32: bytes,
        issued_at_ns: Optional[int] = None,
        ttl_ns: int = 300_000_000_000,
        nonce: str = "",
    ) -> Dict[str, Any]:
        kind = str(receipt_kind or "").strip()
        principal = str(signer_principal or "").strip().lower()
        if not kind or not principal:
            raise ValueError("receipt_kind and signer_principal must be non-empty")
        if not isinstance(signing_seed32, (bytes, bytearray)) or len(signing_seed32) != 32:
            raise ValueError("signing_seed32 must be exactly 32 bytes")
        if int(ttl_ns) <= 0:
            raise ValueError("ttl_ns must be positive")
        iat = int(time.time_ns() if issued_at_ns is None else issued_at_ns)
        exp = iat + int(ttl_ns)
        eff_nonce = str(nonce or secrets.token_hex(16)).strip()
        canon = _canonical_receipt_body(
            receipt_kind=kind,
            payload=payload,
            signer_principal=principal,
            issued_at_ns=iat,
            expires_at_ns=exp,
            nonce=eff_nonce,
        )
        seed_b = bytes(signing_seed32)
        pk_hex = ed25519_public_key_from_seed(seed_b).hex()
        sig_hex = ed25519_sign(seed_b, canon).hex()
        return {
            "receipt_kind": kind,
            "payload": dict(payload),
            "signer_principal": principal,
            "issued_at_ns": iat,
            "expires_at_ns": exp,
            "nonce": eff_nonce,
            "alg": "ed25519",
            "pubkey_hex": pk_hex,
            "sig_hex": sig_hex,
        }

    @staticmethod
    def verify_signed_receipt(
        receipt: Any,
        *,
        expected_kind: str,
        trusted_pubkeys_hex: Sequence[str],
        forbidden_principals: Sequence[str] = tuple(DEFAULT_FORBIDDEN_PRINCIPALS),
        now_ns: Optional[int] = None,
        seen_nonces: Optional[Set[str]] = None,
        max_clock_skew_ns: int = MAX_CLOCK_SKEW_NS,
    ) -> Dict[str, Any]:
        if not isinstance(receipt, Mapping):
            return {"ok": False, "reason_code": "provenance_receipt_missing_or_malformed"}

        kind = str(receipt.get("receipt_kind") or "").strip()
        if kind != str(expected_kind or "").strip():
            return {"ok": False, "reason_code": "provenance_receipt_kind_mismatch"}

        principal = str(receipt.get("signer_principal") or "").strip().lower()
        forbidden = {str(p).strip().lower() for p in forbidden_principals}
        if not principal or principal in forbidden:
            return {"ok": False, "reason_code": "provenance_signer_forbidden_or_self_attest"}

        if str(receipt.get("alg") or "").strip().lower() != "ed25519":
            return {"ok": False, "reason_code": "provenance_unsupported_alg"}

        pinned = {str(k).strip().lower() for k in trusted_pubkeys_hex if str(k).strip()}
        if not pinned:
            return {"ok": False, "reason_code": "provenance_no_trusted_pubkeys_pinned"}

        pk_hex = str(receipt.get("pubkey_hex") or "").strip().lower()
        sig_hex = str(receipt.get("sig_hex") or "").strip().lower()
        if pk_hex not in pinned:
            return {"ok": False, "reason_code": "provenance_untrusted_signer_pubkey"}

        try:
            pk = bytes.fromhex(pk_hex)
            sig = bytes.fromhex(sig_hex)
        except ValueError:
            return {"ok": False, "reason_code": "provenance_invalid_hex_encoding"}
        if len(pk) != 32 or len(sig) != 64:
            return {"ok": False, "reason_code": "provenance_invalid_key_or_sig_length"}

        iat = receipt.get("issued_at_ns")
        exp = receipt.get("expires_at_ns")
        if (
            isinstance(iat, bool)
            or isinstance(exp, bool)
            or not isinstance(iat, int)
            or not isinstance(exp, int)
            or exp <= iat
        ):
            return {"ok": False, "reason_code": "provenance_invalid_timestamp_window"}

        cur_ns = int(time.time_ns() if now_ns is None else now_ns)
        if cur_ns > exp:
            return {"ok": False, "reason_code": "provenance_receipt_expired"}
        if iat > cur_ns + int(max_clock_skew_ns):
            return {"ok": False, "reason_code": "provenance_receipt_future_dated"}

        nonce = str(receipt.get("nonce") or "").strip()
        if not nonce:
            return {"ok": False, "reason_code": "provenance_missing_nonce"}
        if seen_nonces is not None and nonce in seen_nonces:
            return {"ok": False, "reason_code": "provenance_nonce_replayed"}

        payload = receipt.get("payload")
        if not isinstance(payload, Mapping):
            return {"ok": False, "reason_code": "provenance_invalid_payload"}

        canon = _canonical_receipt_body(
            receipt_kind=kind,
            payload=payload,
            signer_principal=principal,
            issued_at_ns=iat,
            expires_at_ns=exp,
            nonce=nonce,
        )
        if not ed25519_verify(pk, canon, sig):
            return {"ok": False, "reason_code": "provenance_ed25519_signature_invalid"}

        if seen_nonces is not None:
            seen_nonces.add(nonce)

        return {
            "ok": True,
            "reason_code": "provenance_verified",
            "receipt_kind": kind,
            "signer_principal": principal,
            "pubkey_hex": pk_hex,
            "nonce": nonce,
            "payload": dict(payload),
        }


__all__ = [
    "DEFAULT_FORBIDDEN_PRINCIPALS",
    "EvidenceProvenanceKernel",
    "MAX_CLOCK_SKEW_NS",
]
