"""TLS 1.3/mTLS, Pure-DER X.509 SPKI Pinning, ClientHello SNI, Bounded Streams & RFC 9421 HTTP Signatures (pure stdlib).

Uses `#![no_std]` Rust C-ABI accelerators via `NativeRTCoreBridge` when available,
with bit-identical pure-stdlib Python parity fallbacks (zero third-party deps).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import ssl
import time
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .dpop_and_webhook_auth import DpopReplayWindow, compute_ed25519_jwk_thumbprint
from .ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
    ed25519_validate_public_key,
    ed25519_verify,
)
from .native_rt_bridge import get_native_rt_bridge

_SNI_VERDICT_NAMES: Dict[int, str] = {
    0: "ok",
    1: "non_tls_protocol_on_tls_port",
    2: "malformed_tls_client_hello",
    3: "legacy_tls_version_rejected",
    4: "tls_sni_missing",
    5: "tls_sni_domain_fronting_mismatch",
    6: "tls_alpn_protocol_disallowed",
}

_SIG_PARAM_RE = re.compile(r'([a-z0-9_-]+)=("[^"]*"|\d+)')
_SIG_INPUT_LINE_RE = re.compile(r"^([a-z0-9_-]+)=\(([^)]*)\)(.*)$", re.IGNORECASE)
_SIG_VALUE_RE = re.compile(r"^([a-z0-9_-]+)=:([A-Za-z0-9+/=_-]*):$", re.IGNORECASE)


def _is_valid_dns_ascii(host: bytes) -> bool:
    h = host.rstrip(b".")
    if not h or len(h) > 253:
        return False
    labels = h.split(b".")
    for lbl in labels:
        if not lbl or len(lbl) > 63:
            return False
        for b in lbl:
            if not (48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or b == 45):
                return False
    return True


def _verify_tls_client_hello_sni_py(buf: bytes, expected_host: bytes) -> int:
    if not _is_valid_dns_ascii(expected_host):
        return 5
    if not buf:
        return 2
    if buf[0] != 0x16:
        return 1
    if len(buf) < 9:
        return 2
    if buf[1] != 0x03 or buf[2] == 0x00:
        return 3
    if buf[2] > 0x04:
        return 2
    rec_len = int.from_bytes(buf[3:5], "big")
    if rec_len < 4 or 5 + rec_len > len(buf):
        return 2
    rec = buf[5 : 5 + rec_len]
    if rec[0] != 0x01:
        return 2
    hs_len = (rec[1] << 16) | (rec[2] << 8) | rec[3]
    if hs_len < 38 or 4 + hs_len > len(rec):
        return 2
    ch = rec[4 : 4 + hs_len]
    client_ver = int.from_bytes(ch[0:2], "big")
    off = 34
    if off >= len(ch):
        return 2
    sid_len = ch[off]
    off += 1
    if sid_len > 32 or off + sid_len > len(ch):
        return 2
    off += sid_len
    if off + 2 > len(ch):
        return 2
    cs_len = int.from_bytes(ch[off : off + 2], "big")
    off += 2
    if cs_len < 2 or (cs_len & 1) != 0 or off + cs_len > len(ch):
        return 2
    off += cs_len
    if off >= len(ch):
        return 2
    cm_len = ch[off]
    off += 1
    if cm_len < 1 or off + cm_len > len(ch):
        return 2
    off += cm_len
    if off + 2 > len(ch):
        return 3 if client_ver < 0x0303 else 4
    ext_total = int.from_bytes(ch[off : off + 2], "big")
    off += 2
    ext_end = off + ext_total
    if ext_end > len(ch):
        return 2

    saw_sni = False
    sni_matched = False
    saw_sv = False
    max_sv = 0
    exp_low = expected_host.rstrip(b".").lower()

    while off < ext_end:
        if off + 4 > ext_end:
            return 2
        ext_type = int.from_bytes(ch[off : off + 2], "big")
        ext_len = int.from_bytes(ch[off + 2 : off + 4], "big")
        off += 4
        if off + ext_len > ext_end:
            return 2
        ext_data = ch[off : off + ext_len]
        off += ext_len
        if ext_type == 0x0000:
            if len(ext_data) < 2:
                return 2
            list_len = int.from_bytes(ext_data[0:2], "big")
            if 2 + list_len != len(ext_data):
                return 2
            p = 2
            while p < len(ext_data):
                if p + 3 > len(ext_data):
                    return 2
                ntype = ext_data[p]
                nlen = int.from_bytes(ext_data[p + 1 : p + 3], "big")
                p += 3
                if p + nlen > len(ext_data):
                    return 2
                if ntype == 0x00:
                    if saw_sni:
                        return 2
                    name = ext_data[p : p + nlen]
                    if not _is_valid_dns_ascii(name):
                        return 5
                    saw_sni = True
                    sni_matched = name.rstrip(b".").lower() == exp_low
                p += nlen
        elif ext_type == 0x002B:
            if not ext_data:
                return 2
            list_len = ext_data[0]
            if list_len < 2 or (list_len & 1) != 0 or 1 + list_len != len(ext_data):
                return 2
            saw_sv = True
            for p in range(1, len(ext_data), 2):
                ver = int.from_bytes(ext_data[p : p + 2], "big")
                if ver > max_sv:
                    max_sv = ver
        elif ext_type == 0x0010:
            if len(ext_data) < 2:
                return 2
            list_len = int.from_bytes(ext_data[0:2], "big")
            if list_len == 0 or 2 + list_len != len(ext_data):
                return 2
            p = 2
            while p < len(ext_data):
                plen = ext_data[p]
                p += 1
                if plen == 0 or p + plen > len(ext_data):
                    return 2
                proto = ext_data[p : p + plen]
                if proto not in (b"h2", b"http/1.1"):
                    return 6
                p += plen

    if saw_sv:
        if max_sv < 0x0303:
            return 3
    elif client_ver < 0x0303:
        return 3
    if not saw_sni:
        return 4
    return 0 if sni_matched else 5


def verify_tls_client_hello_sni(record_bytes: bytes, expected_host: str) -> Dict[str, Any]:
    """Verify plaintext TLS `ClientHello` SNI == `expected_host` and ALPN in `{h2, http/1.1}`."""
    raw = bytes(record_bytes or b"")
    host_b = str(expected_host or "").strip().strip("[]").encode("ascii", errors="replace")
    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        code = bridge.verify_tls_client_hello_sni(raw, str(expected_host or "").strip().strip("[]"))
        native_invoked = code >= 0
        if code < 0:
            code = _verify_tls_client_hello_sni_py(raw, host_b)
    else:
        code = _verify_tls_client_hello_sni_py(raw, host_b)
    return {
        "ok": code == 0,
        "code": int(code),
        "reason_code": _SNI_VERDICT_NAMES.get(int(code), "malformed_tls_client_hello"),
        "native_invoked": native_invoked,
    }


def _read_der_tlv_py(buf: bytes, offset: int) -> Tuple[int, int, int]:
    if offset >= len(buf) or offset + 1 >= len(buf):
        raise ValueError("der_truncated")
    tag = buf[offset]
    lb = buf[offset + 1]
    if lb < 0x80:
        hdr_len, val_len = 2, lb
    elif lb == 0x80:
        raise ValueError("der_indefinite_length")
    else:
        n = lb & 0x7F
        if n == 0 or n > 4 or offset + 2 + n > len(buf):
            raise ValueError("der_non_minimal_or_truncated")
        if buf[offset + 2] == 0:
            raise ValueError("der_non_minimal_length")
        val_len = int.from_bytes(buf[offset + 2 : offset + 2 + n], "big")
        if val_len < 128:
            raise ValueError("der_non_minimal_length")
        hdr_len = 2 + n
    v_start = offset + hdr_len
    v_end = v_start + val_len
    if v_end > len(buf):
        raise ValueError("der_truncated")
    return tag, v_start, v_end


def extract_x509_spki_der(cert_der: bytes) -> bytes:
    """Extract canonical DER-encoded `SubjectPublicKeyInfo` TLV bytes from an X.509 cert."""
    raw = bytes(cert_der or b"")
    if not raw:
        raise ValueError("empty_cert_der")
    bridge = get_native_rt_bridge()
    if bridge is not None:
        rng = bridge.extract_x509_spki_range(raw)
        if rng is not None and 0 < rng[0] < rng[1] <= len(raw):
            return raw[rng[0] : rng[1]]
    outer_tag, outer_vs, outer_ve = _read_der_tlv_py(raw, 0)
    if outer_tag != 0x30 or outer_ve != len(raw):
        raise ValueError("invalid_x509_outer_sequence")
    tbs_tag, tbs_vs, tbs_ve = _read_der_tlv_py(raw, outer_vs)
    if tbs_tag != 0x30 or tbs_ve > outer_ve:
        raise ValueError("invalid_x509_tbs_sequence")
    cur = tbs_vs
    if cur < tbs_ve and raw[cur] == 0xA0:
        _t, _vs, cur = _read_der_tlv_py(raw, cur)
    s_tag, _svs, cur = _read_der_tlv_py(raw, cur)
    if s_tag != 0x02 or cur > tbs_ve:
        raise ValueError("invalid_x509_serial")
    for _ in range(4):
        f_tag, _fvs, cur = _read_der_tlv_py(raw, cur)
        if f_tag != 0x30 or cur > tbs_ve:
            raise ValueError("invalid_x509_tbs_field")
    spki_start = cur
    spki_tag, spki_vs, spki_ve = _read_der_tlv_py(raw, spki_start)
    if spki_tag != 0x30 or spki_ve > tbs_ve:
        raise ValueError("invalid_x509_spki")
    alg_tag, _avs, alg_ve = _read_der_tlv_py(raw, spki_vs)
    if alg_tag != 0x30 or alg_ve > spki_ve:
        raise ValueError("invalid_x509_spki_alg")
    pk_tag, _pvs, pk_ve = _read_der_tlv_py(raw, alg_ve)
    if pk_tag != 0x03 or pk_ve > spki_ve:
        raise ValueError("invalid_x509_spki_bitstring")
    return raw[spki_start:spki_ve]


def _normalize_spki_pin(pin: str) -> str:
    p = str(pin or "").strip()
    for prefix in ("pin-sha256=", "sha256/"):
        if p.lower().startswith(prefix):
            p = p[len(prefix) :].strip().strip('"')
    return p


def compute_x509_spki_pin_sha256(cert_der: bytes) -> str:
    """Compute RFC 7469 base64-encoded SHA-256 `SubjectPublicKeyInfo` pin."""
    spki = extract_x509_spki_der(cert_der)
    return base64.b64encode(hashlib.sha256(spki).digest()).decode("ascii")


def verify_peer_spki_pin(tls_sock: Any, pinned_spki_sha256: Sequence[str] | str) -> Tuple[bool, str]:
    """Verify peer leaf X.509 certificate SPKI SHA-256 pin against allowed pin(s)."""
    pins = (
        [_normalize_spki_pin(pinned_spki_sha256)]
        if isinstance(pinned_spki_sha256, str)
        else [_normalize_spki_pin(p) for p in pinned_spki_sha256 if str(p).strip()]
    )
    if not pins:
        return False, "empty_spki_pin_allowlist"
    cert_der = tls_sock.getpeercert(binary_form=True)
    if not cert_der:
        return False, "missing_peer_certificate_der"
    try:
        actual = compute_x509_spki_pin_sha256(cert_der)
    except ValueError as exc:
        return False, f"invalid_peer_cert_der:{exc}"
    if any(hmac.compare_digest(actual, p) for p in pins):
        return True, actual
    return False, f"spki_pin_mismatch:{actual}"


def build_hardened_tls_context(
    *,
    minimum_tls_version: str = "1.2",
    client_certfile: Optional[str] = None,
    client_keyfile: Optional[str] = None,
    cafile: Optional[str] = None,
) -> ssl.SSLContext:
    """Build hardened stdlib TLS context (TLS 1.3 floor or TLS 1.2 AEAD + optional mTLS)."""
    ctx = ssl.create_default_context(cafile=cafile)
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    if hasattr(ssl, "OP_NO_COMPRESSION"):
        ctx.options |= ssl.OP_NO_COMPRESSION
    if str(minimum_tls_version or "1.2").strip() == "1.3" and hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    elif hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        try:
            ctx.set_ciphers("ECDHE+AESGCM:ECDHE+CHACHA20")
        except ssl.SSLError:
            pass
    if client_certfile:
        ctx.load_cert_chain(certfile=client_certfile, keyfile=client_keyfile)
    return ctx


def read_bounded_http_body(
    resp: Any,
    *,
    max_wire_bytes: int = 16 * 1024 * 1024,
    max_decoded_bytes: int = 16 * 1024 * 1024,
    max_expansion_ratio: float = 20.0,
    content_encoding: str = "",
) -> bytes:
    """Incrementally read HTTP response body enforcing wire caps and decompression-bomb limits."""
    enc = str(content_encoding or "").strip().lower()
    if not enc and hasattr(resp, "headers") and resp.headers is not None:
        enc = str(resp.headers.get("Content-Encoding") or "").strip().lower()
    max_wire = max(1, int(max_wire_bytes))
    max_dec = max(1, int(max_decoded_bytes))
    max_ratio = max(1.0, float(max_expansion_ratio))

    decompressor: Optional[Any] = None
    if enc == "gzip":
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif enc == "deflate":
        decompressor = zlib.decompressobj(zlib.MAX_WBITS)

    chunks: List[bytes] = []
    wire_total = 0
    dec_total = 0

    while True:
        part = resp.read(65536)
        if not part:
            break
        if isinstance(part, str):
            part = part.encode("utf-8")
        wire_total += len(part)
        if wire_total > max_wire:
            raise ValueError(f"http_body_exceeds_max_wire_bytes:{wire_total}>{max_wire}")
        if decompressor is not None:
            remaining = max_dec - dec_total + 1
            out = decompressor.decompress(part, max_length=remaining)
            dec_total += len(out)
            if dec_total > max_dec or decompressor.unconsumed_tail:
                raise ValueError("http_decompression_bomb_detected:max_decoded_bytes")
            if dec_total > max(4096, int(max(wire_total, 1024) * max_ratio)):
                raise ValueError("http_decompression_bomb_detected:expansion_ratio")
            if out:
                chunks.append(out)
        else:
            dec_total += len(part)
            chunks.append(part)

    if decompressor is not None:
        tail = decompressor.flush()
        dec_total += len(tail)
        if dec_total > max_dec or dec_total > max(4096, int(max(wire_total, 1024) * max_ratio)):
            raise ValueError("http_decompression_bomb_detected:flush_overflow")
        if tail:
            chunks.append(tail)

    return b"".join(chunks)


def compute_rfc9530_content_digest(body: bytes) -> str:
    """Compute RFC 9530 `Content-Digest: sha-256=:<b64>:` header value."""
    dig = base64.b64encode(hashlib.sha256(bytes(body or b"")).digest()).decode("ascii")
    return f"sha-256=:{dig}:"


def verify_rfc9530_content_digest(body: bytes, header_val: str) -> bool:
    """Verify RFC 9530 `Content-Digest` SHA-256 header value in constant time."""
    raw = str(header_val or "").strip()
    if not raw.lower().startswith("sha-256=:") or not raw.endswith(":"):
        return False
    expected = compute_rfc9530_content_digest(body)
    return hmac.compare_digest(raw, expected)


def _get_header_ci(headers: Mapping[str, str], name: str) -> str:
    target = name.lower()
    for k, v in headers.items():
        if str(k).strip().lower() == target:
            return str(v or "").strip()
    return ""


def _build_rfc9421_base(
    *,
    components: Sequence[str],
    method: str,
    target_uri: str,
    headers: Mapping[str, str],
    sig_params: str,
) -> bytes:
    lines: List[str] = []
    for comp in components:
        c = comp.lower()
        if c == "@method":
            val = str(method or "").strip().upper()
        elif c == "@target-uri":
            val = str(target_uri or "").strip()
        else:
            val = _get_header_ci(headers, c)
        lines.append(f'"{c}": {val}')
    lines.append(f'"@signature-params": ({ " ".join(chr(34) + c.lower() + chr(34) for c in components) }){sig_params}')
    return "\n".join(lines).encode("utf-8")


def sign_rfc9421_ed25519_request(
    seed32: bytes,
    *,
    method: str,
    target_uri: str,
    body: bytes,
    dpop_jwt: Optional[str] = None,
    now_s: Optional[float] = None,
    ttl_s: int = 60,
    nonce: Optional[str] = None,
) -> Dict[str, str]:
    """Emit RFC 9530 `Content-Digest` + RFC 9421 Ed25519 `Signature-Input` and `Signature` headers."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("seed32 must be exactly 32 bytes")
    pub = ed25519_public_key_from_seed(bytes(seed32))
    jkt = compute_ed25519_jwk_thumbprint(pub)
    cdigest = compute_rfc9530_content_digest(bytes(body or b""))
    created = int(round(time.time() if now_s is None else float(now_s)))
    expires = created + max(1, int(ttl_s))
    nval = str(nonce or secrets.token_urlsafe(16))
    comps = ["@method", "@target-uri", "content-digest"]
    hdr_map: Dict[str, str] = {"content-digest": cdigest}
    if dpop_jwt:
        comps.append("dpop")
        hdr_map["dpop"] = str(dpop_jwt).strip()
    sig_params = f';alg="ed25519";keyid="{jkt}";created={created};expires={expires};nonce="{nval}"'
    base = _build_rfc9421_base(
        components=comps,
        method=method,
        target_uri=target_uri,
        headers=hdr_map,
        sig_params=sig_params,
    )
    sig = ed25519_sign(bytes(seed32), base)
    return {
        "Content-Digest": cdigest,
        "Signature-Input": f'sig1=({" ".join(chr(34) + c + chr(34) for c in comps)}){sig_params}',
        "Signature": f"sig1=:{base64.b64encode(sig).decode('ascii')}:",
    }


def _extract_pubkey_from_dpop_header(dpop_jwt: str) -> Optional[bytes]:
    parts = str(dpop_jwt or "").strip().split(".")
    if len(parts) != 3:
        return None
    try:
        padded = parts[0] + "=" * ((4 - len(parts[0]) % 4) % 4)
        hdr = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        jwk = hdr.get("jwk") if isinstance(hdr, dict) else None
        if not isinstance(jwk, dict) or jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
            return None
        x_s = str(jwk.get("x") or "")
        x_pad = x_s + "=" * ((4 - len(x_s) % 4) % 4)
        pub = base64.urlsafe_b64decode(x_pad.encode("ascii"))
        if len(pub) == 32 and ed25519_validate_public_key(pub):
            return pub
    except Exception:
        return None
    return None


def verify_rfc9421_ed25519_request(
    *,
    method: str,
    target_uri: str,
    body: bytes,
    headers: Mapping[str, str],
    pubkey32: Optional[bytes] = None,
    allowed_jkts: Optional[Sequence[str]] = None,
    replay_window: Optional[DpopReplayWindow] = None,
    now_s: Optional[float] = None,
    max_ttl_s: int = 300,
    max_skew_s: int = 60,
) -> Dict[str, Any]:
    """Strictly verify RFC 9530 `Content-Digest` + RFC 9421 Ed25519 HTTP Message Signature."""
    cdigest = _get_header_ci(headers, "Content-Digest")
    sig_input = _get_header_ci(headers, "Signature-Input")
    sig_hdr = _get_header_ci(headers, "Signature")
    if not cdigest or not sig_input or not sig_hdr:
        return {"valid": False, "reason": "missing_http_signature_headers"}

    expected_sha256 = hashlib.sha256(bytes(body or b"")).digest()
    if not cdigest.lower().startswith("sha-256=:") or not cdigest.endswith(":"):
        return {"valid": False, "reason": "invalid_content_digest_format"}
    try:
        claimed_sha256 = base64.b64decode(cdigest.split(":", 2)[1])
    except Exception:
        return {"valid": False, "reason": "invalid_content_digest_b64"}
    if len(claimed_sha256) != 32:
        return {"valid": False, "reason": "invalid_content_digest_length"}

    m_in = _SIG_INPUT_LINE_RE.match(sig_input)
    m_val = _SIG_VALUE_RE.match(sig_hdr)
    if not m_in or not m_val or m_in.group(1).lower() != m_val.group(1).lower():
        return {"valid": False, "reason": "malformed_signature_input_or_value"}

    comps = [tok.strip().strip('"').lower() for tok in m_in.group(2).split() if tok.strip()]
    if not {"@method", "@target-uri", "content-digest"}.issubset(set(comps)):
        return {"valid": False, "reason": "missing_required_signed_components"}
    sig_params = m_in.group(3)
    params = {k.lower(): v.strip('"') for k, v in _SIG_PARAM_RE.findall(sig_params)}
    if params.get("alg", "").lower() != "ed25519":
        return {"valid": False, "reason": "unsupported_signature_alg"}

    try:
        created_s = int(params["created"])
        expires_s = int(params["expires"])
    except (KeyError, ValueError):
        return {"valid": False, "reason": "missing_or_invalid_sig_timestamps"}
    nonce = str(params.get("nonce") or "").strip()
    keyid = str(params.get("keyid") or "").strip()
    if not nonce or not keyid:
        return {"valid": False, "reason": "missing_sig_nonce_or_keyid"}

    now_i = int(round(time.time() if now_s is None else float(now_s)))
    bridge = get_native_rt_bridge()
    if bridge is not None:
        win_ok = bridge.verify_http_sig_window_and_digest32(
            expected_sha256, claimed_sha256, created_s, expires_s, now_i, int(max_ttl_s), int(max_skew_s)
        )
    else:
        win_ok = None
    if win_ok is None:
        win_ok = (
            hmac.compare_digest(expected_sha256, claimed_sha256)
            and expires_s >= created_s
            and (expires_s - created_s) <= int(max_ttl_s)
            and (now_i + int(max_skew_s)) >= created_s
            and now_i <= expires_s + int(max_skew_s)
        )
    if not win_ok:
        return {"valid": False, "reason": "content_digest_mismatch_or_expired"}

    eff_pub = bytes(pubkey32) if pubkey32 is not None else _extract_pubkey_from_dpop_header(_get_header_ci(headers, "DPoP"))
    if eff_pub is None or len(eff_pub) != 32 or not ed25519_validate_public_key(eff_pub):
        return {"valid": False, "reason": "missing_or_invalid_signer_pubkey"}
    jkt = compute_ed25519_jwk_thumbprint(eff_pub)
    if not hmac.compare_digest(jkt, keyid):
        return {"valid": False, "reason": "signature_keyid_jkt_mismatch"}
    if allowed_jkts is not None and not any(hmac.compare_digest(jkt, str(a).strip()) for a in allowed_jkts):
        return {"valid": False, "reason": "signature_key_not_allowlisted"}

    try:
        sig_bytes = base64.b64decode(m_val.group(2))
    except Exception:
        return {"valid": False, "reason": "invalid_signature_b64"}
    if len(sig_bytes) != 64:
        return {"valid": False, "reason": "invalid_signature_length"}

    base = _build_rfc9421_base(
        components=comps,
        method=method,
        target_uri=target_uri,
        headers=headers,
        sig_params=sig_params,
    )
    if not ed25519_verify(eff_pub, base, sig_bytes):
        return {"valid": False, "reason": "invalid_ed25519_http_signature"}

    if replay_window is not None and not replay_window.consume_once(
        f"sig9421:{nonce}", now_s=float(now_i), ttl_s=max(60.0, float(max_ttl_s))
    ):
        return {"valid": False, "reason": "http_signature_nonce_replay"}

    return {"valid": True, "reason": "ok", "keyid": jkt, "nonce": nonce}
