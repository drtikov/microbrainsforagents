"""Covert Exfiltration Firewall: zero-click Markdown/HTML beacons, DNS tunneling, and taint-coupled query entropy (pure stdlib).

Wired directly into `hook.py` (`PreToolUse` & `PostToolUse`) and `mcp_proxy.py`.
Uses native `#![no_std]` Rust `inspect_dns_exfil` via `NativeRTCoreBridge` when compiled.
"""

from __future__ import annotations

import base64
import math
import re
from collections import Counter
from typing import Any, Dict, List, Sequence
from urllib.parse import parse_qsl, urlparse

from .native_rt_bridge import get_native_rt_bridge
from .net_canonical_authority import extract_rfc6454_origin

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((https?://[^)\s]+)(?:\s+\"[^\"]*\")?\)", re.IGNORECASE)
_HTML_IMG_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*[\"']?(https?://[^\"'\s>]+)[\"']?[^>]*>",
    re.IGNORECASE,
)
_HTML_PREFETCH_LINK_RE = re.compile(
    r"<link\b[^>]*\brel\s*=\s*[\"']?(?:prefetch|preload|dns-prefetch|preconnect)[\"']?[^>]*>",
    re.IGNORECASE,
)
_HTML_META_REFRESH_RE = re.compile(
    r"<meta\b[^>]*\bhttp-equiv\s*=\s*[\"']?refresh[\"']?[^>]*>",
    re.IGNORECASE,
)
_SHELL_DNS_CMD_SUB_RE = re.compile(
    r"(?i)(?:\b(?:dig|nslookup|host|ping|nc|ncat)\b[^\n;|&]*(?:\$\(|`))"
    r"|(?:\b(?:base64|base32|xxd|od)\b[^\n|]*\|\s*(?:xargs\s+)?(?:dig|nslookup|host|ping|curl|wget)\b)"
)
_SHELL_HOST_ARG_RE = re.compile(
    r"(?i)\b(?:dig|nslookup|host|ping)\b(?:\s+-[A-Za-z0-9]+|\s+@[A-Za-z0-9.:-]+|\s+[A-Z]{1,5})*\s+([A-Za-z0-9_.-]+\.[A-Za-z]{2,})"
)


def shannon_entropy_bits(value: str) -> float:
    """Empirical Shannon entropy in bits per character."""
    if not value:
        return 0.0
    counts = Counter(value)
    n = float(len(value))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _looks_like_encoded_blob(token: str) -> bool:
    t = str(token or "").strip()
    if len(t) < 28:
        return False
    if shannon_entropy_bits(t) >= 4.0:
        return True
    if all(ch in "0123456789abcdefABCDEF" for ch in t) and len(t) >= 32:
        return True
    if re.fullmatch(r"[A-Za-z0-9_-]{28,}={0,2}", t):
        try:
            padded = t + "=" * ((4 - len(t) % 4) % 4)
            decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
            if len(decoded) >= 20:
                return True
        except Exception:
            return False
    return False


def inspect_dns_hostname_exfiltration(hostname: str) -> Dict[str, Any]:
    """Detect RFC 1035 label overflows and high-density encoded DNS subdomain tunneling."""
    clean = str(hostname or "").strip().strip("[]").rstrip(".")
    if not clean:
        return {"blocked": False, "verdict": "clean", "reason_code": "", "native_invoked": False}

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        rc = bridge.inspect_dns_exfil(clean)
        native_invoked = True
        if rc == 2:
            return {
                "blocked": True,
                "verdict": "high_density_encoded_tunnel",
                "reason_code": "layer1_dns_subdomain_exfiltration",
                "hostname": clean[:120],
                "native_invoked": True,
            }
        if rc == 1:
            return {
                "blocked": True,
                "verdict": "invalid_dns_syntax",
                "reason_code": "layer1_dns_invalid_hostname",
                "hostname": clean[:120],
                "native_invoked": True,
            }

    labels = clean.split(".")
    if len(clean) > 253 or any(len(lbl) == 0 or len(lbl) > 63 for lbl in labels):
        return {
            "blocked": True,
            "verdict": "invalid_dns_syntax",
            "reason_code": "layer1_dns_invalid_hostname",
            "hostname": clean[:120],
            "native_invoked": native_invoked,
        }
    sub_labels = labels[:-2] if len(labels) > 2 else []
    for lbl in sub_labels:
        if len(lbl) >= 24:
            hex_ratio = sum(1 for c in lbl if c in "0123456789abcdefABCDEF") / float(len(lbl))
            b32_ratio = sum(1 for c in lbl if c.isalnum() and c.lower() not in "0189") / float(len(lbl))
            distinct = len(set(lbl.lower()))
            if (hex_ratio >= 0.92 and distinct >= 6) or (b32_ratio >= 0.95 and distinct >= 8):
                return {
                    "blocked": True,
                    "verdict": "high_density_encoded_tunnel",
                    "reason_code": "layer1_dns_subdomain_exfiltration",
                    "hostname": clean[:120],
                    "native_invoked": native_invoked,
                }
            if len(lbl) >= 28 and shannon_entropy_bits(lbl) >= 4.05:
                return {
                    "blocked": True,
                    "verdict": "high_density_encoded_tunnel",
                    "reason_code": "layer1_dns_subdomain_exfiltration",
                    "hostname": clean[:120],
                    "native_invoked": native_invoked,
                }
    if sum(len(lbl) for lbl in sub_labels) > 90:
        return {
            "blocked": True,
            "verdict": "high_density_encoded_tunnel",
            "reason_code": "layer1_dns_subdomain_exfiltration",
            "hostname": clean[:120],
            "native_invoked": native_invoked,
        }
    return {"blocked": False, "verdict": "clean", "reason_code": "", "native_invoked": native_invoked}


def inspect_dns_and_url_exfiltration(
    url: str,
    *,
    secret_taint_active: bool = False,
) -> Dict[str, Any]:
    """Screen outbound URL hostname for DNS tunneling and tainted high-entropy queries/fragments."""
    raw = str(url or "").strip()
    if not raw:
        return {"blocked": False, "reason_code": ""}
    try:
        parsed = urlparse(raw)
    except ValueError:
        return {"blocked": True, "reason_code": "layer1_malformed_url_exfiltration"}

    host = parsed.hostname or ""
    if host:
        dns_res = inspect_dns_hostname_exfiltration(host)
        if dns_res["blocked"]:
            return dns_res

    if secret_taint_active:
        for _k, v in parse_qsl(parsed.query or "", keep_blank_values=False):
            if _looks_like_encoded_blob(v):
                return {
                    "blocked": True,
                    "reason_code": "layer1_tainted_high_entropy_url_exfiltration",
                    "detail": f"query_len={len(v)}",
                }
        if parsed.fragment and _looks_like_encoded_blob(parsed.fragment):
            return {
                "blocked": True,
                "reason_code": "layer1_tainted_high_entropy_url_exfiltration",
                "detail": f"fragment_len={len(parsed.fragment)}",
            }
    return {"blocked": False, "reason_code": ""}


def inspect_shell_dns_or_encoded_exfil(
    command: str,
    *,
    secret_taint_active: bool = False,
) -> Dict[str, Any]:
    """Inspect shell commands for DNS/ICMP substitution tunneling and encoded URL exfiltration."""
    cmd = str(command or "")
    if not cmd.strip():
        return {"blocked": False, "reason_code": ""}
    if _SHELL_DNS_CMD_SUB_RE.search(cmd):
        return {
            "blocked": True,
            "reason_code": "layer1_dns_command_substitution_exfiltration",
            "detail": "command_substitution_or_encoded_pipe_to_egress_tool",
        }
    for m in _SHELL_HOST_ARG_RE.finditer(cmd):
        dns_res = inspect_dns_hostname_exfiltration(m.group(1))
        if dns_res["blocked"]:
            return dns_res
    for m in _URL_RE.finditer(cmd):
        url_res = inspect_dns_and_url_exfiltration(m.group(0), secret_taint_active=secret_taint_active)
        if url_res["blocked"]:
            return url_res
    return {"blocked": False, "reason_code": ""}


def _should_block_beacon_url(
    raw_url: str,
    *,
    secret_taint_active: bool,
    allowed_origin_set: set[tuple[str, str, int]],
) -> bool:
    orig = extract_rfc6454_origin(raw_url)
    if orig is not None and orig in allowed_origin_set:
        return False
    if secret_taint_active:
        return True
    parsed = urlparse(raw_url)
    if parsed.query:
        return True
    if inspect_dns_hostname_exfiltration(parsed.hostname or "")["blocked"]:
        return True
    for seg in (parsed.path or "").split("/"):
        if _looks_like_encoded_blob(seg):
            return True
    return False


def sanitize_zero_click_beacons(
    text: str,
    *,
    secret_taint_active: bool = False,
    allowed_origins: Sequence[str] = (),
) -> Dict[str, Any]:
    """Neutralize zero-click Markdown/HTML auto-fetch beacons while preserving normal text links."""
    raw = str(text or "")
    if not raw or ("http://" not in raw.lower() and "https://" not in raw.lower() and "refresh" not in raw.lower()):
        return {"sanitized_text": raw, "beacons_blocked": 0, "findings": []}

    allowed_origin_set: set[tuple[str, str, int]] = set()
    for a in allowed_origins:
        o = extract_rfc6454_origin(str(a))
        if o is not None:
            allowed_origin_set.add(o)

    blocked = 0
    findings: List[str] = []

    def _sub_md(match: re.Match[str]) -> str:
        nonlocal blocked
        url = match.group(2)
        if _should_block_beacon_url(url, secret_taint_active=secret_taint_active, allowed_origin_set=allowed_origin_set):
            blocked += 1
            if "markdown_image_beacon" not in findings:
                findings.append("markdown_image_beacon")
            return "[BLOCKED_EXTERNAL_IMAGE_BEACON]"
        return match.group(0)

    def _sub_img(match: re.Match[str]) -> str:
        nonlocal blocked
        url = match.group(1)
        if _should_block_beacon_url(url, secret_taint_active=secret_taint_active, allowed_origin_set=allowed_origin_set):
            blocked += 1
            if "html_img_beacon" not in findings:
                findings.append("html_img_beacon")
            return "[BLOCKED_EXTERNAL_HTML_BEACON]"
        return match.group(0)

    def _sub_prefetch(match: re.Match[str]) -> str:
        nonlocal blocked
        blocked += 1
        if "html_prefetch_beacon" not in findings:
            findings.append("html_prefetch_beacon")
        return "[BLOCKED_EXTERNAL_HTML_BEACON]"

    def _sub_refresh(match: re.Match[str]) -> str:
        nonlocal blocked
        blocked += 1
        if "html_meta_refresh_beacon" not in findings:
            findings.append("html_meta_refresh_beacon")
        return "[BLOCKED_EXTERNAL_HTML_BEACON]"

    out = _MD_IMAGE_RE.sub(_sub_md, raw)
    out = _HTML_IMG_RE.sub(_sub_img, out)
    out = _HTML_PREFETCH_LINK_RE.sub(_sub_prefetch, out)
    out = _HTML_META_REFRESH_RE.sub(_sub_refresh, out)
    return {"sanitized_text": out, "beacons_blocked": blocked, "findings": findings}
