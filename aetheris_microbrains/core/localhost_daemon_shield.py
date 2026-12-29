"""Unified Browser-to-Localhost Daemon Shield (pure stdlib, hard protocol boundary).

Defends every local HTTP control-plane server (`AuditUIServer`, `ZeroTrustEgressBroker`,
`MCPStreamableHTTPServer`, `A2AProxyServer`, `MetaRoutingProxyServer`, `blackbox/serve.py`,
and `hook_daemon.py`) against:
  1. TTL-0 DNS rebinding (`Host: evil.tld:<port>`)
  2. W3C Private Network Access (`Access-Control-Request-Private-Network: true`)
  3. Cross-site Fetch Metadata (`Sec-Fetch-Site: cross-site` / `same-site`)
  4. Cross-origin browser reads (`Origin: https://evil.tld` / `Origin: null`)
  5. Cross-Site WebSocket Hijacking (`Upgrade: websocket` without auth / allowed origin)
  6. `no-cors` simple-form CSRF (`POST`/`PUT`/`PATCH` with `text/plain`, `form-urlencoded`, or `multipart`)
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.parse
from typing import Any, Dict, Mapping, Optional, Sequence, Set

_LOOPBACK_HOSTS: Set[str] = {"localhost", "127.0.0.1", "::1"}
_SIMPLE_CSRF_CONTENT_TYPES: Set[str] = {
    "text/plain",
    "application/x-www-form-urlencoded",
    "multipart/form-data",
}

ZERO_TRUST_LOCAL_HEADERS: Dict[str, str] = {
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def is_loopback_bind_host(host: str) -> bool:
    """Return True when `host` resolves strictly to loopback (`127.0.0.1`, `localhost`, `::1`)."""
    h = str(host or "").strip().strip("[]").lower()
    return h in _LOOPBACK_HOSTS


def _get_header_ci(headers: Mapping[str, str], name: str) -> str:
    target = name.lower()
    for k, v in headers.items():
        if str(k).strip().lower() == target:
            return str(v or "").strip()
    return ""


def _is_host_header_allowed(
    host_header: str,
    *,
    bind_host: str,
    allowed_hosts: Sequence[str],
) -> bool:
    raw = str(host_header or "").strip().lower()
    if not raw or any(ord(c) < 0x20 or c.isspace() for c in raw):
        return False
    parsed = urllib.parse.urlparse(f"http://{raw}")
    hostname = (parsed.hostname or "").strip("[]").lower()
    if not hostname:
        return False
    req_port = parsed.port

    bare_allowed: Set[str] = set(_LOOPBACK_HOSTS)
    norm_bind = str(bind_host or "").strip("[]").lower()
    try:
        is_unspec = ipaddress.ip_address(norm_bind).is_unspecified
    except ValueError:
        is_unspec = False
    if norm_bind and not is_unspec:
        bare_allowed.add(norm_bind)

    for entry in allowed_hosts or ():
        e = str(entry or "").strip().lower()
        if not e:
            continue
        if ":" in e and not e.startswith("["):
            eh, ep = e.rsplit(":", 1)
            if ep.isdigit():
                if hostname == eh.strip("[]") and req_port == int(ep):
                    return True
                continue
        elif e.startswith("[") and "]:" in e:
            eh, ep = e.rsplit("]:", 1)
            if ep.isdigit():
                if hostname == eh.strip("[]") and req_port == int(ep):
                    return True
                continue
        bare_allowed.add(e.strip("[]"))

    return hostname in bare_allowed


def _is_origin_header_allowed(
    origin: str,
    *,
    allowed_origins: Optional[Sequence[str]],
) -> bool:
    norm = str(origin or "").strip().rstrip("/").lower()
    if not norm:
        return True
    if norm == "null":
        return False
    if allowed_origins is not None:
        allow_set = {str(o).strip().rstrip("/").lower() for o in allowed_origins if str(o).strip()}
        return norm in allow_set
    parsed = urllib.parse.urlparse(norm)
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").strip("[]").lower()
    return hostname in _LOOPBACK_HOSTS


def enforce_localhost_http_request_shield(
    method: str,
    headers: Mapping[str, str],
    *,
    bind_host: str = "127.0.0.1",
    allowed_hosts: Sequence[str] = (),
    allowed_origins: Optional[Sequence[str]] = None,
    require_json_post: bool = True,
    content_length: int = 0,
    has_valid_auth: bool = False,
) -> Dict[str, Any]:
    """Validate RFC 9112 framing, Host, PNA, Fetch Metadata, Origin, WebSocket Upgrade, and CSRF Content-Type."""
    from .http_smuggling_oauth_and_git_shield import verify_http_message_headers_no_smuggling

    smug = verify_http_message_headers_no_smuggling(headers)
    if not smug["ok"]:
        return {"allowed": False, "status": 400, "reason": str(smug["reason_code"])}

    host_hdr = _get_header_ci(headers, "Host")
    if not _is_host_header_allowed(host_hdr, bind_host=bind_host, allowed_hosts=allowed_hosts):
        return {"allowed": False, "status": 403, "reason": "dns_rebinding_host_rejected"}

    # W3C Private Network Access preflight veto
    pna = _get_header_ci(headers, "Access-Control-Request-Private-Network").lower()
    if pna == "true":
        return {"allowed": False, "status": 403, "reason": "private_network_access_denied"}

    origin_hdr = _get_header_ci(headers, "Origin")
    explicit_origin_ok = bool(
        origin_hdr
        and allowed_origins is not None
        and origin_hdr.rstrip("/").lower()
        in {str(o).strip().rstrip("/").lower() for o in allowed_origins if str(o).strip()}
    )

    # Fetch Metadata cross-site / same-site veto (browsers always set Sec-Fetch-Site)
    sec_fetch = _get_header_ci(headers, "Sec-Fetch-Site").lower()
    if sec_fetch in ("cross-site", "same-site") and not explicit_origin_ok:
        return {"allowed": False, "status": 403, "reason": "cross_site_fetch_blocked"}

    # Origin validation (including `Origin: null`)
    if origin_hdr and not _is_origin_header_allowed(origin_hdr, allowed_origins=allowed_origins):
        return {"allowed": False, "status": 403, "reason": "cross_origin_blocked"}

    # Cross-Site WebSocket Hijacking (CSWSH) veto
    upgrade_hdr = _get_header_ci(headers, "Upgrade").lower()
    if upgrade_hdr == "websocket":
        if (not has_valid_auth) or (
            origin_hdr and not _is_origin_header_allowed(origin_hdr, allowed_origins=allowed_origins)
        ):
            return {"allowed": False, "status": 403, "reason": "cswsh_upgrade_blocked"}

    # `no-cors` simple-form CSRF veto on state-mutating methods
    meth = str(method or "").strip().upper()
    if require_json_post and meth in ("POST", "PUT", "PATCH") and int(content_length) > 0:
        ctype_raw = _get_header_ci(headers, "Content-Type")
        media_type = ctype_raw.split(";", 1)[0].strip().lower() if ctype_raw else ""
        if not media_type or media_type in _SIMPLE_CSRF_CONTENT_TYPES:
            return {"allowed": False, "status": 415, "reason": "browser_form_csrf_blocked"}

    return {"allowed": True, "status": 200, "reason": "ok"}


def apply_zero_trust_response_headers(handler: Any, *, include_csp: bool = False) -> None:
    """Attach baseline anti-sniff / anti-clickjacking / CORP headers to HTTP responses."""
    for hk, hv in ZERO_TRUST_LOCAL_HEADERS.items():
        handler.send_header(hk, hv)
    if include_csp:
        handler.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )


def configure_exclusive_loopback_server(server_cls: type) -> None:
    """Disable SO_REUSEADDR on Windows so unprivileged processes cannot hijack loopback ports."""
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        server_cls.allow_reuse_address = False
