"""Versioned cryptographic provider interface with strict/compat policy gating (pure stdlib default).

Auto-prefers the audited constant-time ``cryptography`` OpenSSL Ed25519 provider when
installed, falls back to pure-stdlib RFC 8032 Ed25519 for zero-dependency environments,
stamps ``crypto_backend`` onto every detached signature envelope, and hard-fails under
``AETHERIS_CRYPTO_POLICY=strict`` when no audited provider is available.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

from . import ed25519_and_uri_guard as _ed

BACKEND_OPENSSL = "openssl-cryptography"
BACKEND_STDLIB = "python-stdlib-compat"
POLICY_COMPAT = "compat"
POLICY_STRICT = "strict"


def _has_cryptography_ed25519() -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: F401
        return True
    except Exception:
        return False


def resolve_crypto_policy(policy: Optional[str] = None) -> str:
    raw = str(policy if policy is not None else os.getenv("AETHERIS_CRYPTO_POLICY", POLICY_COMPAT)).strip().lower()
    if not raw:
        return POLICY_COMPAT
    if raw not in (POLICY_COMPAT, POLICY_STRICT):
        raise ValueError(f"Unsupported crypto policy: {raw!r} (expected 'compat' or 'strict')")
    return raw


def get_active_crypto_backend(policy: Optional[str] = None) -> str:
    """Return active Ed25519 backend, enforcing ``strict`` policy when requested."""
    eff_policy = resolve_crypto_policy(policy)
    explicit = str(os.getenv("AETHERIS_ED25519_PROVIDER", "")).strip().lower()
    if explicit == "cryptography":
        if not _has_cryptography_ed25519():
            raise PermissionError("cryptography_provider_unavailable")
        return BACKEND_OPENSSL
    if explicit == "python":
        if eff_policy == POLICY_STRICT:
            raise PermissionError("strict_crypto_policy_requires_audited_provider")
        return BACKEND_STDLIB
    if explicit and explicit not in ("auto",):
        raise ValueError(f"Unsupported AETHERIS_ED25519_PROVIDER: {explicit!r}")

    if _has_cryptography_ed25519():
        return BACKEND_OPENSSL
    if eff_policy == POLICY_STRICT:
        raise PermissionError("strict_crypto_policy_requires_audited_provider")
    return BACKEND_STDLIB


def sign_detached(
    seed32: bytes,
    message: bytes,
    *,
    policy: Optional[str] = None,
) -> Dict[str, str]:
    """Sign ``message`` with a 32-byte Ed25519 seed and stamp ``crypto_backend``."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("seed32 must be exactly 32 bytes")
    backend = get_active_crypto_backend(policy=policy)
    if backend == BACKEND_OPENSSL:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        priv = Ed25519PrivateKey.from_private_bytes(bytes(seed32))
        pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        sig = priv.sign(bytes(message))
    else:
        pub = _ed.ed25519_public_key_python(bytes(seed32))
        sig = _ed.ed25519_sign_python(bytes(seed32), bytes(message))
    return {
        "algorithm": "ed25519",
        "crypto_backend": backend,
        "public_key_hex": pub.hex(),
        "signature_hex": sig.hex(),
    }


def verify_detached(
    public_key_hex: str,
    message: bytes,
    signature_hex: str,
    *,
    crypto_backend: str = "",
    policy: Optional[str] = None,
) -> bool:
    """Verify a detached Ed25519 signature under the requested crypto policy."""
    eff_policy = resolve_crypto_policy(policy)
    if eff_policy == POLICY_STRICT and crypto_backend == BACKEND_STDLIB:
        return False
    backend = get_active_crypto_backend(policy=eff_policy)
    try:
        pub = bytes.fromhex(str(public_key_hex).strip())
        sig = bytes.fromhex(str(signature_hex).strip())
    except ValueError:
        return False
    if len(pub) != 32 or len(sig) != 64:
        return False
    if backend == BACKEND_OPENSSL:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

            if not _ed.ed25519_validate_public_key_python(pub) or not _ed.ed25519_validate_public_key_python(sig[:32]):
                return False
            Ed25519PublicKey.from_public_bytes(pub).verify(sig, bytes(message))
            return True
        except Exception as exc:
            if isinstance(exc, ValueError) or exc.__class__.__name__ == "InvalidSignature":
                return False
            return False
    return bool(_ed.ed25519_verify_python(pub, bytes(message), sig))
