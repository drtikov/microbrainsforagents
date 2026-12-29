"""RFC 9449 Ed25519 DPoP sender-constrained proofs & signed webhook verifier (pure stdlib).

Reuses the repository's RFC 8032 Ed25519 implementation (`ed25519_and_uri_guard.py`)
with zero external JWT/crypto dependencies.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_validate_public_key,
    ed25519_verify,
)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    s = str(text or "").strip()
    if not s or not s.isascii():
        raise ValueError("invalid base64url input")
    padded = s + "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def normalize_dpop_htu(url: str) -> str:
    """Normalize HTTP target URI per RFC 9449 §4.2 (strip query and fragment, default ports)."""
    parsed = urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"DPoP htu must be http/https, got {scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("DPoP htu missing host")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    netloc = host if (port is None or port == default_port) else f"{host}:{port}"
    path = parsed.path or "/"
    return f"{scheme}://{netloc}{path}"


def compute_ed25519_jwk_thumbprint(pubkey32: bytes) -> str:
    """Compute RFC 7638 SHA-256 JWK thumbprint (`jkt`) for an Ed25519 public key."""
    if not isinstance(pubkey32, (bytes, bytearray)) or len(pubkey32) != 32:
        raise ValueError("pubkey32 must be exactly 32 bytes")
    canonical = json.dumps(
        {"crv": "Ed25519", "kty": "OKP", "x": _b64url_encode(bytes(pubkey32))},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _b64url_encode(hashlib.sha256(canonical).digest())


class DpopReplayWindow:
    """Thread-safe bounded LRU anti-replay cache for DPoP `jti` and webhook delivery IDs."""

    def __init__(self, max_entries: int = 4096) -> None:
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._seen: "OrderedDict[str, float]" = OrderedDict()

    def consume_once(self, identifier: str, *, now_s: float, ttl_s: float = 300.0) -> bool:
        key = str(identifier or "").strip()
        if not key:
            return False
        cutoff = float(now_s) - max(1.0, float(ttl_s))
        with self._lock:
            while self._seen:
                oldest_k, oldest_ts = next(iter(self._seen.items()))
                if oldest_ts < cutoff or len(self._seen) >= self.max_entries:
                    self._seen.popitem(last=False)
                else:
                    break
            if key in self._seen:
                return False
            self._seen[key] = float(now_s)
            return True


def mint_ed25519_dpop_proof(
    seed32: bytes,
    *,
    htm: str,
    htu: str,
    access_token: Optional[str] = None,
    now_s: Optional[float] = None,
    jti: Optional[str] = None,
    nonce: Optional[str] = None,
) -> str:
    """Mint a compact RFC 9449 `dpop+jwt` proof signed with Ed25519 (`EdDSA`)."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("seed32 must be exactly 32 bytes")
    pub = ed25519_public_key_from_seed(bytes(seed32))
    header = {
        "typ": "dpop+jwt",
        "alg": "EdDSA",
        "jwk": {"kty": "OKP", "crv": "Ed25519", "x": _b64url_encode(pub)},
    }
    payload: Dict[str, Any] = {
        "jti": str(jti or secrets.token_urlsafe(16)),
        "htm": str(htm or "").strip().upper(),
        "htu": normalize_dpop_htu(htu),
        "iat": int(round(time.time() if now_s is None else float(now_s))),
    }
    if access_token is not None:
        payload["ath"] = _b64url_encode(hashlib.sha256(str(access_token).encode("ascii")).digest())
    if nonce is not None:
        payload["nonce"] = str(nonce)

    h_b64 = _b64url_encode(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = ed25519_sign(bytes(seed32), signing_input)
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_ed25519_dpop_proof(
    dpop_jwt: str,
    *,
    expected_htm: str,
    expected_htu: str,
    access_token: Optional[str] = None,
    expected_jkt: Optional[str] = None,
    replay_window: Optional[DpopReplayWindow] = None,
    now_s: Optional[float] = None,
    max_skew_s: float = 60.0,
) -> Dict[str, Any]:
    """Strictly verify an RFC 9449 Ed25519 `dpop+jwt` proof (fail-closed)."""
    parts = str(dpop_jwt or "").strip().split(".")
    if len(parts) != 3:
        return {"valid": False, "reason": "malformed_dpop_jwt"}
    try:
        header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        sig = _b64url_decode(parts[2])
    except Exception:
        return {"valid": False, "reason": "invalid_dpop_encoding"}

    if not isinstance(header, dict) or not isinstance(payload, dict):
        return {"valid": False, "reason": "invalid_dpop_objects"}
    if header.get("typ") != "dpop+jwt" or header.get("alg") != "EdDSA":
        return {"valid": False, "reason": "invalid_dpop_header_alg_or_typ"}
    jwk = header.get("jwk")
    if not isinstance(jwk, dict) or jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519" or "d" in jwk:
        return {"valid": False, "reason": "invalid_dpop_jwk"}
    try:
        pub = _b64url_decode(str(jwk.get("x") or ""))
    except Exception:
        return {"valid": False, "reason": "invalid_dpop_jwk_x"}
    if len(pub) != 32 or len(sig) != 64 or not ed25519_validate_public_key(pub):
        return {"valid": False, "reason": "invalid_dpop_ed25519_key"}

    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    if not ed25519_verify(pub, signing_input, sig):
        return {"valid": False, "reason": "invalid_dpop_signature"}

    jkt = compute_ed25519_jwk_thumbprint(pub)
    if expected_jkt is not None and not hmac.compare_digest(jkt, str(expected_jkt).strip()):
        return {"valid": False, "reason": "dpop_jkt_mismatch"}

    if str(payload.get("htm") or "").upper() != str(expected_htm or "").strip().upper():
        return {"valid": False, "reason": "dpop_htm_mismatch"}
    try:
        want_htu = normalize_dpop_htu(expected_htu)
        got_htu = normalize_dpop_htu(str(payload.get("htu") or ""))
    except ValueError:
        return {"valid": False, "reason": "invalid_dpop_htu"}
    if got_htu != want_htu:
        return {"valid": False, "reason": "dpop_htu_mismatch"}

    iat = payload.get("iat")
    if isinstance(iat, bool) or not isinstance(iat, (int, float)):
        return {"valid": False, "reason": "missing_dpop_iat"}
    now = float(time.time() if now_s is None else now_s)
    if abs(now - float(iat)) > float(max_skew_s):
        return {"valid": False, "reason": "dpop_iat_skew_exceeded"}

    if access_token is not None:
        want_ath = _b64url_encode(hashlib.sha256(str(access_token).encode("ascii")).digest())
        got_ath = str(payload.get("ath") or "")
        if not got_ath or not hmac.compare_digest(got_ath, want_ath):
            return {"valid": False, "reason": "dpop_ath_mismatch"}

    jti = str(payload.get("jti") or "").strip()
    if not jti:
        return {"valid": False, "reason": "missing_dpop_jti"}
    if replay_window is not None and not replay_window.consume_once(jti, now_s=now, ttl_s=max(60.0, max_skew_s * 2.0)):
        return {"valid": False, "reason": "dpop_jti_replay"}

    return {"valid": True, "reason": "ok", "jkt": jkt, "jti": jti, "htu": got_htu, "htm": payload["htm"]}


def verify_signed_webhook(
    body: bytes,
    *,
    timestamp_s: float,
    signature_hex: str,
    delivery_id: str,
    hmac_secret: Optional[bytes] = None,
    ed25519_pubkey_hex: Optional[str] = None,
    replay_window: Optional[DpopReplayWindow] = None,
    now_s: Optional[float] = None,
    max_skew_s: float = 300.0,
    max_body_bytes: int = 2 * 1024 * 1024,
) -> Dict[str, Any]:
    """Verify timestamped HMAC-SHA256 or Ed25519 webhook payloads with anti-replay."""
    if not isinstance(body, (bytes, bytearray)) or len(body) > max_body_bytes:
        return {"valid": False, "reason": "invalid_or_oversized_webhook_body"}
    if not delivery_id or not str(delivery_id).strip():
        return {"valid": False, "reason": "missing_delivery_id"}
    now = float(time.time() if now_s is None else now_s)
    if isinstance(timestamp_s, bool) or abs(now - float(timestamp_s)) > float(max_skew_s):
        return {"valid": False, "reason": "webhook_timestamp_skew_exceeded"}

    signed_msg = f"{int(timestamp_s)}.".encode("ascii") + bytes(body)
    sig_clean = str(signature_hex or "").strip().lower()
    if sig_clean.startswith("v1="):
        sig_clean = sig_clean[3:]

    verified = False
    if hmac_secret is not None:
        expected = hmac.new(bytes(hmac_secret), signed_msg, hashlib.sha256).hexdigest()
        verified = bool(sig_clean) and hmac.compare_digest(sig_clean, expected)
    elif ed25519_pubkey_hex is not None:
        try:
            pub = bytes.fromhex(str(ed25519_pubkey_hex).strip())
            sig = bytes.fromhex(sig_clean)
            verified = len(pub) == 32 and len(sig) == 64 and ed25519_verify(pub, signed_msg, sig)
        except ValueError:
            verified = False
    else:
        return {"valid": False, "reason": "missing_webhook_verification_key"}

    if not verified:
        return {"valid": False, "reason": "invalid_webhook_signature"}
    if replay_window is not None and not replay_window.consume_once(
        f"wh:{delivery_id}", now_s=now, ttl_s=max(300.0, max_skew_s * 2.0)
    ):
        return {"valid": False, "reason": "webhook_delivery_replay"}
    return {"valid": True, "reason": "ok", "delivery_id": str(delivery_id)}
