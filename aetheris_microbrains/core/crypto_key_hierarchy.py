"""SEC-13: RFC 5869 HKDF-SHA256 Key Hierarchy, ``kid`` Keyring Rotation & Signed Episode Assurance Receipts.

Pure Python standard-library cryptography primitives:
  1. ``hkdf_sha256_extract`` / ``hkdf_sha256_expand`` / ``derive_domain_subkey``:
     RFC 5869 compliant key derivation separating root secrets into isolated
     subkeys for Macaroon capabilities, Shield IPC frames, vault freeze
     attestation, flight-journal chaining, and episode assurance receipts.
  2. ``KeyRingStore``: Versioned ``kid`` keyring with zero-downtime grace-window
     rotation, emergency ``kid`` / token revocation, and atomic ``0o600`` storage.
  3. ``SignedEpisodeAssuranceReceipt``: Tamper-evident receipt binding an
     episode's resolved config Merkle root, frozen vault Merkle root, morphology
     calibration digest, tick/reflex/shield/deliberator counters, IFC taint
     summary, and flight-recorder Merkle root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from .atomic import atomic_replace
from .runtime_paths import file_lock

PURPOSE_MACAROON_CAPABILITY = "aetheris/v0.32/macaroon-capability"
PURPOSE_SHIELD_IPC_FRAME = "aetheris/v0.32/shield-ipc-frame"
PURPOSE_VAULT_FREEZE_ATTEST = "aetheris/v0.32/vault-freeze-attest"
PURPOSE_FLIGHT_JOURNAL_CHAIN = "aetheris/v0.32/flight-journal-chain"
PURPOSE_EPISODE_ASSURANCE_RECEIPT = "aetheris/v0.32/episode-assurance-receipt"

_HASH_LEN = 32  # SHA-256 digest size in bytes


def hkdf_sha256_extract(salt: Optional[bytes], ikm: bytes) -> bytes:
    """RFC 5869 Section 2.2 ``HKDF-Extract(salt, IKM) -> PRK`` using HMAC-SHA256."""
    eff_salt = salt if salt else (b"\x00" * _HASH_LEN)
    return hmac.new(eff_salt, bytes(ikm), hashlib.sha256).digest()


def hkdf_sha256_expand(prk: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 Section 2.3 ``HKDF-Expand(PRK, info, L) -> OKM`` using HMAC-SHA256."""
    if length <= 0 or length > 255 * _HASH_LEN:
        raise ValueError(f"HKDF-SHA256 output length out of bounds: {length}")
    n = (length + _HASH_LEN - 1) // _HASH_LEN
    okm = bytearray()
    prev = b""
    info_bytes = bytes(info)
    for counter in range(1, n + 1):
        prev = hmac.new(prk, prev + info_bytes + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
    return bytes(okm[:length])


def derive_domain_subkey(
    root_key: bytes | str,
    purpose: str,
    *,
    salt: Optional[bytes] = None,
    length: int = 32,
) -> bytes:
    """Derive a domain-separated subkey from ``root_key`` for ``purpose`` via RFC 5869 HKDF-SHA256."""
    ikm = root_key.encode("utf-8") if isinstance(root_key, str) else bytes(root_key)
    prk = hkdf_sha256_extract(salt, ikm)
    return hkdf_sha256_expand(prk, str(purpose).encode("utf-8"), length=length)


@dataclass
class KeyRecord:
    kid: str
    secret_hex: str
    created_at_s: float
    not_after_s: Optional[float] = None
    revoked: bool = False


class KeyRingStore:
    """Versioned ``kid`` keyring supporting rotation grace windows and instant revocation."""

    def __init__(
        self,
        *,
        active_kid: Optional[str] = None,
        keys: Optional[Dict[str, KeyRecord]] = None,
        revoked_token_ids: Optional[Set[str]] = None,
    ) -> None:
        self._keys: Dict[str, KeyRecord] = dict(keys or {})
        self.revoked_token_ids: Set[str] = set(revoked_token_ids or ())
        if active_kid is not None and active_kid in self._keys:
            self.active_kid = active_kid
        elif self._keys:
            self.active_kid = sorted(self._keys.keys())[-1]
        else:
            self.active_kid = self.rotate(now_s=time.time())

    def rotate(self, *, grace_seconds: float = 3600.0, now_s: Optional[float] = None) -> str:
        """Mint a new active ``kid`` and place the previous active key into a timed grace window."""
        now = float(now_s if now_s is not None else time.time())
        prev_kid = getattr(self, "active_kid", None)
        if prev_kid and prev_kid in self._keys and not self._keys[prev_kid].revoked:
            self._keys[prev_kid].not_after_s = now + max(0.0, float(grace_seconds))
        new_kid = f"kid-{int(now)}-{secrets.token_hex(4)}"
        self._keys[new_kid] = KeyRecord(
            kid=new_kid,
            secret_hex=secrets.token_hex(32),
            created_at_s=now,
            not_after_s=None,
            revoked=False,
        )
        self.active_kid = new_kid
        return new_kid

    def revoke_kid(self, kid: str) -> bool:
        rec = self._keys.get(str(kid))
        if rec is None:
            return False
        rec.revoked = True
        return True

    def revoke_token_id(self, token_id: str) -> None:
        self.revoked_token_ids.add(str(token_id))

    def _get_subkey(self, kid: str, purpose: str) -> bytes:
        rec = self._keys[kid]
        return derive_domain_subkey(bytes.fromhex(rec.secret_hex), purpose, length=32)

    def mint_mac(self, purpose: str, payload: bytes) -> Dict[str, str]:
        """Authenticate ``payload`` under the active ``kid`` and HKDF-derived ``purpose`` subkey."""
        rec = self._keys.get(self.active_kid)
        if rec is None or rec.revoked:
            raise RuntimeError("active_signing_kid_revoked_or_missing")
        subkey = self._get_subkey(self.active_kid, purpose)
        tag = hmac.new(subkey, bytes(payload), hashlib.sha256).hexdigest()
        return {"kid": self.active_kid, "tag_hex": tag, "purpose": str(purpose)}

    def verify_mac(
        self,
        purpose: str,
        payload: bytes,
        tag_hex: str,
        kid: str,
        *,
        token_id: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify ``tag_hex`` in constant time honoring grace windows and revocations."""
        if token_id is not None and str(token_id) in self.revoked_token_ids:
            return {"ok": False, "reason": "token_id_revoked"}
        rec = self._keys.get(str(kid))
        if rec is None:
            return {"ok": False, "reason": "unknown_kid"}
        if rec.revoked:
            return {"ok": False, "reason": "kid_revoked"}
        now = float(now_s if now_s is not None else time.time())
        if rec.not_after_s is not None and now > rec.not_after_s:
            return {"ok": False, "reason": "kid_grace_expired"}
        subkey = self._get_subkey(rec.kid, purpose)
        expected = hmac.new(subkey, bytes(payload), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, str(tag_hex)):
            return {"ok": False, "reason": "mac_mismatch"}
        return {"ok": True, "reason": "verified", "kid": rec.kid}

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": "aetheris-keyring/v1",
            "active_kid": self.active_kid,
            "keys": {
                k: {
                    "kid": rec.kid,
                    "secret_hex": rec.secret_hex,
                    "created_at_s": rec.created_at_s,
                    "not_after_s": rec.not_after_s,
                    "revoked": rec.revoked,
                }
                for k, rec in sorted(self._keys.items())
            },
            "revoked_token_ids": sorted(self.revoked_token_ids),
        }
        with file_lock(target):
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, sort_keys=True, indent=2), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            atomic_replace(tmp, target)

    @classmethod
    def load(cls, path: str | Path) -> "KeyRingStore":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        keys = {
            k: KeyRecord(
                kid=str(v["kid"]),
                secret_hex=str(v["secret_hex"]),
                created_at_s=float(v["created_at_s"]),
                not_after_s=(float(v["not_after_s"]) if v.get("not_after_s") is not None else None),
                revoked=bool(v.get("revoked", False)),
            )
            for k, v in (raw.get("keys") or {}).items()
        }
        return cls(
            active_kid=str(raw.get("active_kid") or ""),
            keys=keys,
            revoked_token_ids=set(raw.get("revoked_token_ids") or ()),
        )


def _canonical_receipt_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(body), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@dataclass
class SignedEpisodeAssuranceReceipt:
    """Tamper-evident episode assurance receipt signed with HKDF-HMAC (or optional Ed25519)."""

    body: Dict[str, Any]
    body_sha256: str
    kid: str
    alg: str
    signature_hex: str
    public_key_hex: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        episode_id: str,
        config_merkle_root: str,
        frozen_vault_merkle_root: str,
        morphology_calibration_sha256: str,
        total_ticks: int,
        reflex_preemptions: int,
        shield_rejections: int,
        deliberator_calls: int,
        ifc_taint_summary: Sequence[str],
        flight_recorder_merkle_root: str,
        keyring: Optional[KeyRingStore] = None,
        ed25519_seed_hex: Optional[str] = None,
        profile: str = "dev",
        created_at_s: Optional[float] = None,
    ) -> "SignedEpisodeAssuranceReceipt":
        body: Dict[str, Any] = {
            "schema": "aetheris-episode-assurance-receipt/v1",
            "episode_id": str(episode_id),
            "config_merkle_root": str(config_merkle_root),
            "frozen_vault_merkle_root": str(frozen_vault_merkle_root),
            "morphology_calibration_sha256": str(morphology_calibration_sha256),
            "total_ticks": int(total_ticks),
            "reflex_preemptions": int(reflex_preemptions),
            "shield_rejections": int(shield_rejections),
            "deliberator_calls": int(deliberator_calls),
            "ifc_taint_summary": sorted({str(t).strip().upper() for t in ifc_taint_summary if str(t).strip()}),
            "flight_recorder_merkle_root": str(flight_recorder_merkle_root),
            "created_at_s": float(created_at_s if created_at_s is not None else time.time()),
        }
        canon = _canonical_receipt_bytes(body)
        body_digest = hashlib.sha256(canon).hexdigest()
        msg = b"aetheris-episode-receipt-v1|" + canon

        if ed25519_seed_hex is not None:
            from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign_policy_enforced

            pub = ed25519_public_key_from_seed(ed25519_seed_hex)
            sig = ed25519_sign_policy_enforced(ed25519_seed_hex, msg, profile=profile)
            return cls(
                body=body,
                body_sha256=body_digest,
                kid=f"ed25519:{pub.hex()[:16]}",
                alg="ed25519",
                signature_hex=sig.hex(),
                public_key_hex=pub.hex(),
            )

        if keyring is None:
            raise ValueError("Either keyring or ed25519_seed_hex is required to sign an episode receipt")
        mac = keyring.mint_mac(PURPOSE_EPISODE_ASSURANCE_RECEIPT, msg)
        return cls(
            body=body,
            body_sha256=body_digest,
            kid=mac["kid"],
            alg="hkdf-hmac-sha256",
            signature_hex=mac["tag_hex"],
        )

    def verify(
        self,
        *,
        keyring: Optional[KeyRingStore] = None,
        expected_public_key_hex: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        canon = _canonical_receipt_bytes(self.body)
        actual_digest = hashlib.sha256(canon).hexdigest()
        if not hmac.compare_digest(actual_digest, self.body_sha256):
            return {"ok": False, "reason": "receipt_body_sha256_mismatch"}
        msg = b"aetheris-episode-receipt-v1|" + canon

        if self.alg == "ed25519":
            from .ed25519_and_uri_guard import ed25519_verify

            pk = expected_public_key_hex or self.public_key_hex
            if not pk:
                return {"ok": False, "reason": "missing_ed25519_public_key"}
            try:
                ok = ed25519_verify(pk, msg, bytes.fromhex(self.signature_hex))
            except (TypeError, ValueError):
                return {"ok": False, "reason": "malformed_ed25519_signature"}
            return {"ok": bool(ok), "reason": "verified" if ok else "ed25519_signature_invalid", "kid": self.kid}

        if self.alg == "hkdf-hmac-sha256":
            if keyring is None:
                return {"ok": False, "reason": "missing_keyring"}
            return keyring.verify_mac(
                PURPOSE_EPISODE_ASSURANCE_RECEIPT,
                msg,
                self.signature_hex,
                self.kid,
                now_s=now_s,
            )

        return {"ok": False, "reason": f"unsupported_receipt_alg:{self.alg}"}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "body": dict(self.body),
            "body_sha256": self.body_sha256,
            "kid": self.kid,
            "alg": self.alg,
            "signature_hex": self.signature_hex,
            "public_key_hex": self.public_key_hex,
        }
