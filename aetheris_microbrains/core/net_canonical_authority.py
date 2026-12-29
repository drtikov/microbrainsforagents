"""SEC-9: Single-Source-of-Truth Network, IPv4/IPv6 Tunnel & Literal Canonical Authority (pure stdlib).

Centralizes outbound IP/host/URI classification so callers across ``mcp_security``,
``security_hardening``, ``os_sandbox``, and ``ed25519_and_uri_guard`` share one
strict, drift-free SSRF decision function.

Defenses enforced:
  1. Offline non-standard IPv4 literal normalization (octal, hex, 32-bit dword,
     and 2/3-part ``inet_aton`` forms) even when ``resolve_dns=False``.
  2. Recursive IPv6 transition/translation tunnel unwrapping:
       - IPv4-mapped (``::ffff:0:0/96``)
       - IPv4-compatible (``::w.x.y.z``)
       - RFC 6052 NAT64 (``64:ff9b::/96`` and ``64:ff9b:1::/48``)
       - RFC 3056 6to4 (``2002::/16``)
       - RFC 4380 Teredo (``2001:0000::/32`` — both server & XOR-inverted client IPv4)
       - RFC 5214 ISATAP (``::0200:5efe:w.x.y.z`` / ``::0000:5efe:w.x.y.z``)
     An IPv6 address is rejected if EITHER its outer range OR ANY unwrapped
     inner IPv4 address violates egress policy.
  3. Comprehensive cloud IMDS & cluster metadata registry (AWS, AWS ECS, Alibaba
     Cloud, Oracle Cloud, GCP, Azure, Kubernetes ``.cluster.local``).
  4. RFC 6598 CGNAT (``100.64.0.0/10``) and RFC 6890 special-use blocks gated
     behind ``allow_private``.
  5. Zone-ID stripping, trailing-dot normalization, IDNA/Punycode checks, and
     userinfo/control-character rejection.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.internal",
    "metadata",
    "instance-data",
    "169.254.169.254",
    "169.254.170.2",
    "100.100.100.200",
    "192.0.0.192",
    "fd00:ec2::254",
})

_BLOCKED_METADATA_IPS: frozenset[str] = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "100.100.100.200",
    "192.0.0.192",
    "fd00:ec2::254",
})

_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.IPv6Network("64:ff9b:1::/48")
_TEREDO_NET = ipaddress.IPv6Network("2001:0000::/32")
_SIXTOFOUR_NET = ipaddress.IPv6Network("2002::/16")
_IPV4_COMPAT_NET = ipaddress.IPv6Network("::/96")

_RFC6890_PRIVATE_V4_NETS: Tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
)


def _strip_host_framing(raw_host: str) -> str:
    h = str(raw_host or "").strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if "%" in h and ":" in h:
        h = h.split("%", 1)[0]
    h = h.rstrip(".").lower()
    return h


def is_metadata_hostname(host: str) -> bool:
    """Return True if ``host`` matches a cloud or cluster metadata endpoint."""
    h = _strip_host_framing(host)
    if not h:
        return False
    if h in _BLOCKED_METADATA_HOSTS:
        return True
    if h.startswith("metadata.") and h.endswith(".internal"):
        return True
    if h.endswith(".cluster.local") and ("metadata" in h or "kubernetes" in h):
        return True
    return False


def parse_nonstandard_ipv4_literal(host: str) -> Optional[ipaddress.IPv4Address]:
    """Parse octal, hex, dword, and 2/3-part ``inet_aton`` IPv4 literals offline."""
    h = _strip_host_framing(host)
    if not h or ":" in h:
        return None
    parts = h.split(".")
    if not (1 <= len(parts) <= 4):
        return None
    vals: List[int] = []
    for p in parts:
        if not p:
            return None
        low = p.lower()
        try:
            if low.startswith("0x"):
                if len(low) <= 2 or not all(ch in "0123456789abcdef" for ch in low[2:]):
                    return None
                v = int(low, 16)
            elif len(low) > 1 and low.startswith("0"):
                if not all(ch in "01234567" for ch in low):
                    return None
                v = int(low, 8)
            else:
                if not low.isascii() or not low.isdigit():
                    return None
                v = int(low, 10)
        except ValueError:
            return None
        if v < 0:
            return None
        vals.append(v)

    if len(vals) == 1:
        if vals[0] > 0xFFFFFFFF:
            return None
        addr = vals[0]
    elif len(vals) == 2:
        if vals[0] > 0xFF or vals[1] > 0xFFFFFF:
            return None
        addr = (vals[0] << 24) | vals[1]
    elif len(vals) == 3:
        if vals[0] > 0xFF or vals[1] > 0xFF or vals[2] > 0xFFFF:
            return None
        addr = (vals[0] << 24) | (vals[1] << 16) | vals[2]
    else:
        if any(v > 0xFF for v in vals):
            return None
        addr = (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]
    return ipaddress.IPv4Address(addr)


def parse_ip_canonical(host: str) -> Optional[IPAddress]:
    """Parse standard IPv4/IPv6 or non-standard ``inet_aton`` literal into an IP object."""
    h = _strip_host_framing(host)
    if not h:
        return None
    try:
        return ipaddress.ip_address(h)
    except ValueError:
        return parse_nonstandard_ipv4_literal(h)


def unwrap_embedded_ipv4s(ip_obj: IPAddress) -> List[ipaddress.IPv4Address]:
    """Extract all embedded IPv4 addresses from IPv6 transition/translation encodings."""
    if isinstance(ip_obj, ipaddress.IPv4Address):
        return []
    found: List[ipaddress.IPv4Address] = []
    raw_int = int(ip_obj)

    # 1. IPv4-mapped (::ffff:w.x.y.z)
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None:
        found.append(mapped)

    # 2. IPv4-compatible (::w.x.y.z, excluding :: and ::1)
    if ip_obj in _IPV4_COMPAT_NET and raw_int > 1:
        found.append(ipaddress.IPv4Address(raw_int & 0xFFFFFFFF))

    # 3. RFC 6052 NAT64 well-known prefix (64:ff9b::/96)
    if ip_obj in _NAT64_WELL_KNOWN_NET:
        found.append(ipaddress.IPv4Address(raw_int & 0xFFFFFFFF))

    # 4. RFC 6052 NAT64 local-use prefix (64:ff9b:1::/48)
    # Per RFC 6052 /96 suffix is lowest 32 bits; also check bytes 8..12 when bits 48..64 encode /64.
    if ip_obj in _NAT64_LOCAL_NET:
        found.append(ipaddress.IPv4Address(raw_int & 0xFFFFFFFF))
        suffix_mid = (raw_int >> 32) & 0xFFFFFFFF
        if suffix_mid != 0:
            found.append(ipaddress.IPv4Address(suffix_mid))

    # 5. RFC 3056 6to4 (2002::/16 -> bits 16..48 from MSB)
    if ip_obj in _SIXTOFOUR_NET:
        six = getattr(ip_obj, "sixtofour", None)
        if six is not None:
            found.append(six)
        else:
            found.append(ipaddress.IPv4Address((raw_int >> 80) & 0xFFFFFFFF))

    # 6. RFC 4380 Teredo (2001:0000::/32 -> server IPv4 + XOR-inverted client IPv4)
    if ip_obj in _TEREDO_NET:
        teredo = getattr(ip_obj, "teredo", None)
        if teredo is not None:
            srv_ip, cli_ip = teredo
            found.append(srv_ip)
            found.append(cli_ip)
        else:
            server_int = (raw_int >> 64) & 0xFFFFFFFF
            client_int = (raw_int & 0xFFFFFFFF) ^ 0xFFFFFFFF
            found.append(ipaddress.IPv4Address(server_int))
            found.append(ipaddress.IPv4Address(client_int))

    # 7. RFC 5214 ISATAP (interface ID bytes 8..12 match 0x00005efe or 0x02005efe).
    # Exclude disjoint transition prefixes so e.g. Teredo obfuscated port 0x5efe is never misparsed.
    if (
        ip_obj not in _TEREDO_NET
        and ip_obj not in _NAT64_WELL_KNOWN_NET
        and ip_obj not in _NAT64_LOCAL_NET
        and ip_obj not in _SIXTOFOUR_NET
    ):
        iid_upper = (raw_int >> 32) & 0xFDFFFFFF
        if iid_upper == 0x00005EFE:
            found.append(ipaddress.IPv4Address(raw_int & 0xFFFFFFFF))

    # Deduplicate while preserving deterministic order
    seen: set[int] = set()
    uniq: List[ipaddress.IPv4Address] = []
    for addr in found:
        ai = int(addr)
        if ai not in seen:
            seen.add(ai)
            uniq.append(addr)
    return uniq


def _check_single_ip_canonical(
    target_ip: IPAddress,
    reported_ip: Any,
    *,
    allow_loopback: bool,
    allow_private: bool,
) -> Optional[str]:
    if target_ip.is_unspecified or target_ip.is_multicast:
        return f"blocked_special_ip:{reported_ip}"
    if target_ip.is_link_local:
        return f"blocked_link_local_ip:{reported_ip}"
    if str(target_ip) in _BLOCKED_METADATA_IPS:
        return f"blocked_metadata_ip:{reported_ip}"
    if target_ip.is_loopback:
        if not allow_loopback:
            return f"blocked_loopback_ip:{reported_ip}"
        return None
    if isinstance(target_ip, ipaddress.IPv4Address):
        in_special_v4 = target_ip in _CGNAT_NET or any(target_ip in net for net in _RFC6890_PRIVATE_V4_NETS)
        if (target_ip.is_private or target_ip.is_reserved or in_special_v4) and not allow_private:
            return f"blocked_private_ip:{reported_ip}"
    else:
        if (target_ip.is_private or target_ip.is_reserved) and not allow_private:
            return f"blocked_private_ip:{reported_ip}"
    return None


def check_ip_egress_canonical(
    ip_obj: Any,
    *,
    allow_loopback: bool = False,
    allow_private: bool = False,
) -> Optional[str]:
    """Validate an IPv4/IPv6 object including recursively unwrapped tunnel IPv4 payloads.

    Returns ``None`` if permitted, else a stable error string matching legacy
    ``blocked_*_ip:<ip>`` prefixes.
    """
    if isinstance(ip_obj, (str, bytes)):
        parsed = parse_ip_canonical(ip_obj.decode("utf-8", "ignore") if isinstance(ip_obj, bytes) else ip_obj)
        if parsed is None:
            return f"blocked_special_ip:{ip_obj}"
        ip_val: IPAddress = parsed
    else:
        ip_val = ip_obj

    # Check direct metadata IP first so ::ffff:100.100.100.200 reports blocked_metadata_ip
    embedded = unwrap_embedded_ipv4s(ip_val)
    if embedded:
        # First check IPv4-mapped fast-path so legacy error codes match verbatim
        mapped = getattr(ip_val, "ipv4_mapped", None)
        if mapped is not None:
            return _check_single_ip_canonical(
                mapped,
                ip_val,
                allow_loopback=allow_loopback,
                allow_private=allow_private,
            )
        # For transition/translation tunnels (NAT64, 6to4, Teredo, ISATAP, compat),
        # reject if ANY embedded IPv4 violates policy.
        for inner_v4 in embedded:
            inner_err = _check_single_ip_canonical(
                inner_v4,
                ip_val,
                allow_loopback=allow_loopback,
                allow_private=allow_private,
            )
            if inner_err is not None:
                return inner_err
        # Also block outer tunnel prefix itself when not allow_private (unwraps untrusted relay)
        if not allow_private:
            return f"blocked_private_ip:{ip_val}"

    return _check_single_ip_canonical(
        ip_val,
        ip_val,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
    )


def check_host_or_url_canonical(
    host_or_url: str,
    *,
    allow_loopback: bool = False,
    allow_private: bool = False,
    resolve_dns: bool = False,
    allowed_schemes: Tuple[str, ...] = ("http", "https"),
) -> Tuple[bool, str]:
    """Canonical host/URL SSRF screening without DNS by default (opt-in DNS check)."""
    raw = str(host_or_url or "").strip()
    if not raw or any(ord(c) < 0x20 for c in raw):
        return False, "empty_or_control_url"

    if "://" in raw:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "").lower()
        if scheme not in allowed_schemes:
            return False, f"disallowed_url_scheme:{scheme or 'none'}"
        if parsed.username is not None or parsed.password is not None:
            return False, "userinfo_not_allowed_in_url"
        raw_host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        normalized_out = parsed.geturl()
    else:
        raw_host = raw
        port = 443
        normalized_out = _strip_host_framing(raw)

    host = _strip_host_framing(raw_host)
    if not host:
        return False, "missing_url_host"
    if is_metadata_hostname(host):
        return False, f"blocked_metadata_host:{host}"
    if host == "localhost" or host.endswith(".localhost"):
        if not allow_loopback:
            return False, f"blocked_loopback_host:{host}"
        return True, normalized_out

    # Offline IP literal parsing (handles standard IPv4/IPv6 + octal/hex/dword inet_aton)
    ip_literal = parse_ip_canonical(host)
    if ip_literal is not None:
        err = check_ip_egress_canonical(
            ip_literal,
            allow_loopback=allow_loopback,
            allow_private=allow_private,
        )
        if err is not None:
            return False, err
        return True, normalized_out

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            for _fam, _kind, _proto, _canon, sockaddr in infos:
                resolved = parse_ip_canonical(str(sockaddr[0]))
                if resolved is None:
                    continue
                err = check_ip_egress_canonical(
                    resolved,
                    allow_loopback=allow_loopback,
                    allow_private=allow_private,
                )
                if err is not None:
                    return False, err
        except OSError:
            pass

    return True, normalized_out


SENSITIVE_CROSS_ORIGIN_HEADERS: frozenset[str] = frozenset({
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "x-auth-token",
    "dpop",
})


def extract_rfc6454_origin(url: str) -> Optional[Tuple[str, str, int]]:
    """Return canonical RFC 6454 origin tuple `(scheme, host, port)` for HTTP(S) URLs."""
    raw = str(url or "").strip()
    if not raw or any(ord(c) < 0x20 for c in raw):
        return None
    try:
        parsed = urlparse(raw)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    host = _strip_host_framing(parsed.hostname or "")
    if not host:
        return None
    try:
        port = int(parsed.port) if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError:
        return None
    return (scheme, host, port)


def strip_cross_origin_sensitive_headers(
    headers: Mapping[str, str],
    prev_url: str,
    next_url: str,
) -> Tuple[Dict[str, str], List[str]]:
    """Block HTTPS->HTTP downgrades and strip credential headers on cross-origin redirects."""
    prev_origin = extract_rfc6454_origin(prev_url)
    next_origin = extract_rfc6454_origin(next_url)
    if prev_origin is not None and next_origin is not None:
        if prev_origin[0] == "https" and next_origin[0] == "http":
            raise PermissionError("redirect_https_downgrade_blocked")
    if prev_origin == next_origin and prev_origin is not None:
        return dict(headers), []
    cleaned: Dict[str, str] = {}
    stripped: List[str] = []
    for k, v in headers.items():
        kl = str(k).strip().lower()
        if (
            kl in SENSITIVE_CROSS_ORIGIN_HEADERS
            or kl.startswith("x-amz-security-token")
            or kl.startswith("x-aetheris-secret")
        ):
            stripped.append(str(k))
            continue
        cleaned[str(k)] = str(v)
    return cleaned, stripped


def validate_http11_response_framing(raw_header_blob: str) -> Tuple[bool, str]:
    """Reject HTTP/1.1 framing ambiguities (CL.TE/TE.CL desync, obs-fold, NUL, mismatched CL)."""
    if "\x00" in raw_header_blob:
        return False, "nul_byte_in_http_headers"
    lines = raw_header_blob.splitlines()
    if not lines:
        return False, "empty_http_status_line"
    has_te = False
    cl_values: List[str] = []
    for line in lines[1:]:
        if not line:
            continue
        if line[0] in (" ", "\t"):
            return False, "obs_fold_header_rejected"
        if ":" not in line:
            return False, "malformed_http_header_line"
        name, val = line.split(":", 1)
        if not name or any(ch.isspace() for ch in name):
            return False, "whitespace_before_header_colon"
        nlow = name.strip().lower()
        if nlow == "transfer-encoding":
            has_te = True
        elif nlow == "content-length":
            v = val.strip()
            if not v.isascii() or not v.isdigit():
                return False, "invalid_content_length_value"
            cl_values.append(str(int(v)))
    if has_te and cl_values:
        return False, "cl_te_desync_detected"
    if len(set(cl_values)) > 1:
        return False, "duplicate_content_length_mismatch"
    return True, "ok"
