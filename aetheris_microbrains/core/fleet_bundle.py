"""Signed Fleet Policy Bundle & Auditable Attestation (100% pure Python stdlib).

Provides HMAC-SHA256 signed, canonicalized policy + MCP pin bundles with
expiration and anti-rollback version enforcement, plus combined attestation over
the bundle and a hash-chained JSONL decision journal.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .ed25519_and_uri_guard import ed25519_sign, ed25519_validate_public_key, ed25519_verify
from .runtime_paths import verify_jsonl_hash_chain

BUNDLE_SCHEMA_VERSION = 1
BUNDLE_ALGORITHM = "hmac-sha256"
ED25519_BUNDLE_ALGORITHM = "ed25519"
ATTESTATION_SCHEMA_VERSION = 1


def _canonical_json(obj: Any) -> str:
    """Serialize `obj` deterministically for hashing and HMAC signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _normalize_signing_key(signing_key: bytes | str) -> Optional[bytes]:
    """Normalize a non-empty signing key to UTF-8/raw bytes, or None if invalid."""
    if isinstance(signing_key, (bytes, bytearray)):
        raw = bytes(signing_key)
    elif isinstance(signing_key, str):
        raw = signing_key.encode("utf-8")
    else:
        return None
    return raw if raw else None


def _is_finite_number(val: Any) -> bool:
    """Return True for non-boolean int/float values that are finite."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_hex64(val: Any) -> bool:
    """Return True if `val` is a 64-character lowercase/valid SHA-256 hex digest."""
    if not isinstance(val, str) or len(val) != 64:
        return False
    try:
        int(val, 16)
    except ValueError:
        return False
    return True


def _build_canonical_body(
    *,
    schema_version: int,
    org_id: str,
    version: int,
    issued_at: float,
    expires_at: Optional[float],
    policy: Mapping[str, Any],
    mcp_pins: Mapping[str, Any],
    extensions: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct the canonical JSON-normalized unsigned bundle body.

    ``extensions`` is optional and omitted entirely when absent, so existing
    bundles keep their canonical representation (and signatures) unchanged.
    """
    body: Dict[str, Any] = {
        "schema_version": int(schema_version),
        "org_id": str(org_id),
        "version": int(version),
        "issued_at": float(issued_at),
        "expires_at": float(expires_at) if expires_at is not None else None,
        "policy": json.loads(_canonical_json(dict(policy))),
        "mcp_pins": json.loads(_canonical_json(dict(mcp_pins))),
    }
    if extensions is not None:
        body["extensions"] = json.loads(_canonical_json(dict(extensions)))
    return body


def create_signed_fleet_bundle(
    *,
    org_id: str,
    version: int,
    policy: Mapping[str, Any],
    mcp_pins: Optional[Mapping[str, Any]] = None,
    signing_key: Optional[bytes | str] = None,
    algorithm: str = BUNDLE_ALGORITHM,
    ed25519_seed: Optional[bytes | str] = None,
    precomputed_signature: Optional[bytes | str] = None,
    verify_key: Optional[bytes | str] = None,
    key_id: Optional[str] = None,
    ttl_sec: Optional[float] = 86400.0,
    issued_at: Optional[float] = None,
    extensions: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a canonicalized, HMAC-SHA256 or Ed25519 signed fleet policy and MCP pin bundle.

    ``extensions`` can carry deployment metadata such as the Zenoh bridge plan
    or RMF task assignments; it is signed as part of the canonical body.
    """
    clean_org = str(org_id or "").strip()
    if not clean_org:
        raise ValueError("org_id must be a non-empty string")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError("version must be a non-negative integer")
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping")
    if mcp_pins is not None and not isinstance(mcp_pins, Mapping):
        raise TypeError("mcp_pins must be a mapping or None")

    alg = str(algorithm or BUNDLE_ALGORITHM).strip().lower()
    if alg not in {BUNDLE_ALGORITHM, ED25519_BUNDLE_ALGORITHM}:
        raise ValueError(f"Unsupported fleet bundle algorithm: {algorithm!r}")

    key_bytes: Optional[bytes] = None
    seed_src: Optional[bytes | str] = None
    pre_sig_bytes: Optional[bytes] = None
    if alg == BUNDLE_ALGORITHM:
        key_bytes = _normalize_signing_key(signing_key)
        if key_bytes is None:
            raise ValueError("signing_key must be non-empty bytes or str")
    elif precomputed_signature is not None:
        if isinstance(precomputed_signature, (bytes, bytearray)):
            pre_sig_bytes = bytes(precomputed_signature)
        elif isinstance(precomputed_signature, str):
            pre_sig_bytes = bytes.fromhex(precomputed_signature.strip())
        else:
            raise TypeError("precomputed_signature must be bytes or 128-char hex string")
        if len(pre_sig_bytes) != 64:
            raise ValueError("precomputed_signature for ed25519 must be exactly 64 bytes")
    else:
        seed_src = ed25519_seed if ed25519_seed is not None else signing_key
        if seed_src is None:
            raise ValueError("ed25519_seed (or precomputed_signature) is required for ed25519 bundles")

    issued_ts = float(time.time() if issued_at is None else issued_at)
    if not math.isfinite(issued_ts):
        raise ValueError("issued_at must be finite")

    expires_at: Optional[float] = None
    if ttl_sec is not None:
        ttl_val = float(ttl_sec)
        if not math.isfinite(ttl_val) or ttl_val < 0.0:
            raise ValueError("ttl_sec must be a finite non-negative number or None")
        expires_at = issued_ts + ttl_val

    body = _build_canonical_body(
        schema_version=BUNDLE_SCHEMA_VERSION,
        org_id=clean_org,
        version=version,
        issued_at=issued_ts,
        expires_at=expires_at,
        policy=policy,
        mcp_pins=mcp_pins if mcp_pins is not None else {},
        extensions=extensions,
    )
    canonical_body = _canonical_json(body)
    bundle_sha256 = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
    if alg == ED25519_BUNDLE_ALGORITHM:
        payload_bytes = canonical_body.encode("utf-8")
        if pre_sig_bytes is not None:
            if verify_key is not None and (
                not ed25519_validate_public_key(verify_key) or not ed25519_verify(verify_key, payload_bytes, pre_sig_bytes)
            ):
                raise ValueError("precomputed_signature failed verification against supplied verify_key")
            signature = pre_sig_bytes.hex()
        else:
            if seed_src is None:
                raise ValueError("Ed25519 signing seed is required when precomputed_signature is None")
            signature = ed25519_sign(seed_src, payload_bytes).hex()
    else:
        if key_bytes is None:
            raise ValueError("HMAC signing key_bytes is required")
        signature = hmac.new(key_bytes, canonical_body.encode("utf-8"), hashlib.sha256).hexdigest()

    out: Dict[str, Any] = {
        **body,
        "algorithm": alg,
        "bundle_sha256": bundle_sha256,
        "signature": signature,
    }
    if key_id is not None and str(key_id).strip():
        out["key_id"] = str(key_id).strip()
    return out


def verify_signed_fleet_bundle(
    bundle: Mapping[str, Any],
    *,
    signing_key: Optional[bytes | str] = None,
    verify_key: Optional[bytes | str] = None,
    trusted_verify_keys: Optional[Mapping[str, bytes | str]] = None,
    min_version: int = 0,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Fail-closed verification of bundle structure, HMAC-SHA256 or Ed25519 signature, expiry, and anti-rollback."""
    def _fail(
        reason: str,
        org_val: Optional[str] = None,
        ver_val: Optional[int] = None,
        sha_val: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "valid": False,
            "reason": reason,
            "org_id": org_val,
            "version": ver_val,
            "bundle_sha256": sha_val,
        }

    if not isinstance(bundle, Mapping):
        return _fail("invalid_bundle_type")

    raw_org = bundle.get("org_id")
    org_val = raw_org.strip() if isinstance(raw_org, str) and raw_org.strip() else None
    raw_ver = bundle.get("version")
    ver_val = raw_ver if (isinstance(raw_ver, int) and not isinstance(raw_ver, bool)) else None
    raw_sha = bundle.get("bundle_sha256")
    sha_val = raw_sha if isinstance(raw_sha, str) else None

    required_keys = (
        "schema_version",
        "org_id",
        "version",
        "issued_at",
        "expires_at",
        "policy",
        "mcp_pins",
        "algorithm",
        "bundle_sha256",
        "signature",
    )
    for k in required_keys:
        if k not in bundle:
            return _fail(f"missing_field:{k}", org_val, ver_val, sha_val)

    if bundle.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        return _fail("unsupported_schema_version", org_val, ver_val, sha_val)
    alg = str(bundle.get("algorithm") or "").strip().lower()
    if alg not in {BUNDLE_ALGORITHM, ED25519_BUNDLE_ALGORITHM}:
        return _fail("unsupported_algorithm", org_val, ver_val, sha_val)
    if org_val is None:
        return _fail("invalid_org_id", None, ver_val, sha_val)
    if ver_val is None or ver_val < 0:
        return _fail("invalid_version", org_val, None, sha_val)
    if not _is_finite_number(bundle.get("issued_at")):
        return _fail("invalid_issued_at", org_val, ver_val, sha_val)

    raw_exp = bundle.get("expires_at")
    if raw_exp is not None and not _is_finite_number(raw_exp):
        return _fail("invalid_expires_at", org_val, ver_val, sha_val)

    raw_policy = bundle.get("policy")
    raw_pins = bundle.get("mcp_pins")
    if not isinstance(raw_policy, Mapping) or not isinstance(raw_pins, Mapping):
        return _fail("invalid_payload_mapping", org_val, ver_val, sha_val)
    raw_extensions = bundle.get("extensions")
    if raw_extensions is not None and not isinstance(raw_extensions, Mapping):
        return _fail("invalid_extensions", org_val, ver_val, sha_val)

    if not _is_hex64(raw_sha):
        return _fail("invalid_bundle_sha256", org_val, ver_val, sha_val)
    raw_sig = bundle.get("signature")
    if not isinstance(raw_sig, str):
        return _fail("invalid_signature_format", org_val, ver_val, sha_val)
    sig_hex_len = 128 if alg == ED25519_BUNDLE_ALGORITHM else 64
    if len(raw_sig) != sig_hex_len or any(c not in "0123456789abcdefABCDEF" for c in raw_sig):
        return _fail("invalid_signature_format", org_val, ver_val, sha_val)

    try:
        body = _build_canonical_body(
            schema_version=BUNDLE_SCHEMA_VERSION,
            org_id=org_val,
            version=ver_val,
            issued_at=float(bundle["issued_at"]),
            expires_at=float(raw_exp) if raw_exp is not None else None,
            policy=raw_policy,
            mcp_pins=raw_pins,
            extensions=raw_extensions,
        )
        canonical_body = _canonical_json(body)
    except (TypeError, ValueError):
        return _fail("non_canonical_payload", org_val, ver_val, sha_val)

    expected_sha = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
    if alg == ED25519_BUNDLE_ALGORITHM:
        resolved_vk = verify_key
        if resolved_vk is None and trusted_verify_keys is not None:
            kid = str(bundle.get("key_id") or "").strip()
            if not kid or kid not in trusted_verify_keys:
                return _fail("untrusted_or_missing_key_id", org_val, ver_val, sha_val)
            resolved_vk = trusted_verify_keys[kid]
        if resolved_vk is None:
            return _fail("missing_ed25519_verify_key", org_val, ver_val, sha_val)
        if not ed25519_validate_public_key(resolved_vk):
            return _fail("invalid_or_small_order_ed25519_key", org_val, ver_val, sha_val)
        if not ed25519_verify(resolved_vk, canonical_body.encode("utf-8"), bytes.fromhex(raw_sig)):
            return _fail("invalid_signature", org_val, ver_val, sha_val)
    else:
        key_bytes = _normalize_signing_key(signing_key)
        if key_bytes is None:
            return _fail("invalid_signing_key", org_val, ver_val, sha_val)
        expected_sig = hmac.new(key_bytes, canonical_body.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(str(raw_sig).lower(), expected_sig):
            return _fail("invalid_signature", org_val, ver_val, sha_val)

    if not hmac.compare_digest(str(raw_sha).lower(), expected_sha):
        return _fail("bundle_sha256_mismatch", org_val, ver_val, sha_val)

    now_ts = float(time.time() if now is None else now)
    if not math.isfinite(now_ts):
        return _fail("invalid_now_timestamp", org_val, ver_val, expected_sha)

    if raw_exp is not None and now_ts > float(raw_exp):
        return _fail("bundle_expired", org_val, ver_val, expected_sha)

    if ver_val < int(min_version):
        return _fail("version_rollback", org_val, ver_val, expected_sha)

    return {
        "valid": True,
        "reason": "ok",
        "algorithm": alg,
        "org_id": org_val,
        "version": ver_val,
        "bundle_sha256": expected_sha,
    }


def build_fleet_attestation(
    bundle: Mapping[str, Any],
    *,
    journal_path: Optional[Path | str] = None,
    signing_key: bytes | str,
    min_version: int = 0,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify a signed fleet bundle and optional hash-chained journal into an attestation."""
    bundle_ver = verify_signed_fleet_bundle(
        bundle,
        signing_key=signing_key,
        min_version=min_version,
        now=now,
    )

    journal_ver: Optional[Dict[str, Any]] = None
    if journal_path is not None and str(journal_path).strip():
        journal_ver = verify_jsonl_hash_chain(Path(journal_path))

    journal_ok = bool(journal_ver.get("ok")) if journal_ver is not None else True
    overall_valid = bool(bundle_ver.get("valid")) and journal_ok

    if not bundle_ver.get("valid"):
        status_reason = f"bundle:{bundle_ver.get('reason')}"
    elif not journal_ok and journal_ver is not None:
        status_reason = f"journal:{journal_ver.get('reason', 'chain_invalid')}"
    else:
        status_reason = "ok"

    attested_ts = round(float(time.time() if now is None else now), 6)
    core_payload: Dict[str, Any] = {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "valid": overall_valid,
        "reason": status_reason,
        "attested_at": attested_ts,
        "org_id": bundle_ver.get("org_id"),
        "version": bundle_ver.get("version"),
        "bundle_sha256": bundle_ver.get("bundle_sha256"),
        "bundle_verification": bundle_ver,
        "journal_verification": journal_ver,
        "journal_head_hash": journal_ver.get("head_hash") if journal_ver is not None else None,
        "otel_attributes": {
            "aetheris.org_id": bundle_ver.get("org_id") or "unknown",
            "aetheris.bundle_version": bundle_ver.get("version") if bundle_ver.get("version") is not None else -1,
            "aetheris.bundle_sha256": bundle_ver.get("bundle_sha256") or "none",
            "aetheris.journal_head_hash": (journal_ver.get("head_hash") if journal_ver is not None else "none") or "none",
            "aetheris.attestation_valid": overall_valid,
        },
    }
    attestation_sha256 = hashlib.sha256(_canonical_json(core_payload).encode("utf-8")).hexdigest()
    return {
        **core_payload,
        "attestation_sha256": attestation_sha256,
    }
