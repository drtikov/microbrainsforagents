"""RFC 9112 HTTP/1.1 Anti-Smuggling, Session-Pinned DNS, Git Transport RCE Shield, OAuth 2.1 & Cookie Firewall.

Pure Python stdlib module (zero third-party deps, zero bare `assert`).
Delegates raw HTTP/1.1 framing and OAuth 2.1 callback invariant verification to the
`#![no_std]` Rust TCB (`aetheris-rt-core` C-ABI `0x00290001`) when compiled, with
bit-identical pure-stdlib Python parity fallbacks.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import shlex
import socket
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .atomic import atomic_replace
from .native_rt_bridge import get_native_rt_bridge
from .net_canonical_authority import (
    check_ip_egress_canonical,
    is_metadata_hostname,
    parse_ip_canonical,
)
from .runtime_paths import file_lock

_HTTP11_VERDICT_NAMES: Dict[int, str] = {
    0: "ok",
    1: "http_smuggling_malformed_or_empty",
    2: "http_smuggling_bare_lf_or_control_byte",
    3: "http_smuggling_obs_fold_or_space_before_colon",
    4: "http_smuggling_cl_and_te_conflict",
    5: "http_smuggling_duplicate_or_invalid_cl",
    6: "http_smuggling_unsupported_te",
}

_OAUTH21_VERDICT_NAMES: Dict[int, str] = {
    0: "ok",
    1: "oauth21_pkce_s256_required",
    2: "oauth21_state_replay_rejected",
    3: "oauth21_state_mismatch",
    4: "oauth21_issuer_mixup_detected",
    5: "oauth21_state_expired_or_future",
}

_PUBLIC_HOSTING_SUFFIXES: frozenset[str] = frozenset({
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au", "org.au",
    "co.jp", "co.nz", "com.br", "com.cn", "co.in", "co.za",
    "github.io", "gitlab.io", "bitbucket.io", "vercel.app", "pages.dev",
    "netlify.app", "herokuapp.com", "onrender.com", "workers.dev",
    "amazonaws.com", "cloudfront.net", "azurewebsites.net", "run.app",
    "web.app", "firebaseapp.com", "fly.dev", "railway.app", "ngrok.io",
})

_DANGEROUS_GIT_CONFIG_KEYS: frozenset[str] = frozenset({
    "core.sshcommand",
    "core.fsmonitor",
    "core.askpass",
    "core.gitproxy",
    "core.hookspath",
    "core.editor",
    "core.pager",
    "credential.helper",
    "protocol.ext.allow",
    "protocol.fd.allow",
    "protocol.file.allow",
})

_DANGEROUS_GIT_CONFIG_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("filter.", ".clean"),
    ("filter.", ".smudge"),
    ("diff.", ".textconv"),
    ("diff.", ".command"),
    ("pager.", ""),
)

_GIT_REMOTE_SUBCOMMANDS: frozenset[str] = frozenset({
    "clone", "fetch", "pull", "push", "submodule", "remote", "ls-remote", "archive",
})

_UNSAFE_GIT_SCHEMES: Tuple[str, ...] = ("ext::", "fd::", "git://", "gopher://")
_SHELL_SEP_RE = re.compile(r"(?:&&|\|\||[;|\n])")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


# ---------------------------------------------------------------------------
# 1. RFC 9112 HTTP/1.1 Anti-Smuggling Verifier
# ---------------------------------------------------------------------------

def _verify_http11_framing_py(hdr_block: bytes) -> int:
    if not hdr_block or len(hdr_block) > 65_536:
        return 1
    i = 0
    n = len(hdr_block)
    while i < n:
        b = hdr_block[i]
        if b == 13:
            if i + 1 >= n or hdr_block[i + 1] != 10:
                return 2
            i += 2
            continue
        if b == 10:
            return 2
        i += 1

    lines = hdr_block.split(b"\r\n")
    if hdr_block.endswith(b"\r\n"):
        lines = lines[:-1]
    if not lines or not lines[0]:
        return 1
    for ch in lines[0]:
        if ch < 0x20 or ch == 0x7F:
            return 2

    saw_cl = False
    saw_te = False
    for line in lines[1:]:
        if not line:
            break
        if line[0] in (0x20, 0x09):
            return 3
        colon = line.find(b":")
        if colon <= 0:
            return 1
        name = line[:colon]
        for ch in name:
            if ch in (0x20, 0x09):
                return 3
            if not (0x21 <= ch <= 0x7E):
                return 2
        raw_val = line[colon + 1 :]
        for ch in raw_val:
            if ch != 0x09 and (ch < 0x20 or ch == 0x7F):
                return 2
        val = raw_val.strip(b" \t")
        name_low = name.lower()
        if name_low == b"content-length":
            if saw_cl or not val or not all(48 <= c <= 57 for c in val):
                return 5
            if int(val.decode("ascii")) > 0xFFFFFFFFFFFFFFFF:
                return 5
            saw_cl = True
        elif name_low == b"transfer-encoding":
            if saw_te or val.lower() != b"chunked":
                return 6
            saw_te = True
        if saw_cl and saw_te:
            return 4
    return 0


def verify_http11_header_block(raw_headers_bytes: bytes) -> Dict[str, Any]:
    """Verify raw wire HTTP/1.1 start-line + headers against CL/TE desync & obs-fold smuggling."""
    raw = bytes(raw_headers_bytes or b"")
    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        code = bridge.verify_http11_framing(raw)
        native_invoked = code >= 0
        if code < 0:
            code = _verify_http11_framing_py(raw)
    else:
        code = _verify_http11_framing_py(raw)
    return {
        "ok": code == 0,
        "code": int(code),
        "reason_code": _HTTP11_VERDICT_NAMES.get(int(code), "http_smuggling_malformed_or_empty"),
        "native_invoked": native_invoked,
    }


def _iter_header_pairs(headers_obj: Any) -> List[Tuple[str, str]]:
    if headers_obj is None:
        return []
    if hasattr(headers_obj, "raw_items"):
        try:
            return [(str(k), str(v)) for k, v in headers_obj.raw_items()]
        except Exception:
            return [(str(k), str(v)) for k, v in headers_obj.items()]
    if hasattr(headers_obj, "items"):
        return [(str(k), str(v)) for k, v in headers_obj.items()]
    return []


def verify_http_message_headers_no_smuggling(headers_obj: Any) -> Dict[str, Any]:
    """Validate parsed `http.client.HTTPMessage` or mapping against duplicate CL / CL+TE / bad TE."""
    defects = getattr(headers_obj, "defects", ()) or ()
    for defect in defects:
        dname = type(defect).__name__.lower()
        if any(tok in dname for tok in ("fold", "whitespace", "missing", "invalid")):
            return {"ok": False, "reason_code": "http_smuggling_obs_fold_or_space_before_colon"}

    pairs = _iter_header_pairs(headers_obj)
    cl_vals: List[str] = []
    te_vals: List[str] = []
    for k, v in pairs:
        if any(ord(c) < 0x21 or ord(c) > 0x7E for c in k):
            if any(c in (" ", "\t") for c in k):
                return {"ok": False, "reason_code": "http_smuggling_obs_fold_or_space_before_colon"}
            return {"ok": False, "reason_code": "http_smuggling_bare_lf_or_control_byte"}
        if any(c != "\t" and (ord(c) < 0x20 or ord(c) == 0x7F) for c in v):
            return {"ok": False, "reason_code": "http_smuggling_bare_lf_or_control_byte"}
        k_low = k.lower()
        if k_low == "content-length":
            cl_vals.append(v.strip(" \t"))
        elif k_low == "transfer-encoding":
            te_vals.append(v.strip(" \t"))

    if cl_vals and te_vals:
        return {"ok": False, "reason_code": "http_smuggling_cl_and_te_conflict"}
    if len(cl_vals) > 1:
        return {"ok": False, "reason_code": "http_smuggling_duplicate_or_invalid_cl"}
    if cl_vals:
        cv = cl_vals[0]
        if not cv or not cv.isascii() or not cv.isdigit():
            return {"ok": False, "reason_code": "http_smuggling_duplicate_or_invalid_cl"}
    if len(te_vals) > 1:
        return {"ok": False, "reason_code": "http_smuggling_unsupported_te"}
    if te_vals and te_vals[0].lower() != "chunked":
        return {"ok": False, "reason_code": "http_smuggling_unsupported_te"}
    return {"ok": True, "reason_code": "ok"}


# ---------------------------------------------------------------------------
# 2. Session-Pinned DNS Rebinding Cache & Mixed-RRset Quarantine
# ---------------------------------------------------------------------------

class SessionPinnedDnsCache:
    """Thread-safe TTL-pinned DNS cache quarantining mixed public+private RRsets."""

    def __init__(self, *, ttl_s: float = 60.0, max_entries: int = 1024) -> None:
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._cache: "OrderedDict[Tuple[str, int, bool, bool], Tuple[float, List[Tuple[Any, ...]]]]" = OrderedDict()
        self._quarantined: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()

    def is_quarantined(self, host: str, *, now_s: Optional[float] = None) -> Optional[str]:
        h = str(host or "").strip().strip("[]").rstrip(".").lower()
        now_f = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            item = self._quarantined.get(h)
            if item is None:
                return None
            exp_f, reason = item
            if exp_f <= now_f:
                self._quarantined.pop(h, None)
                return None
            return reason

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._quarantined.clear()

    def resolve_and_pin(
        self,
        host: str,
        port: int,
        *,
        allow_loopback: bool = False,
        allow_private: bool = False,
        resolver_fn: Optional[Callable[..., Any]] = None,
        now_s: Optional[float] = None,
    ) -> List[Tuple[Any, ...]]:
        """Atomically validate every IP in the RRset, quarantine on any violation, and pin."""
        clean_host = str(host or "").strip().strip("[]").rstrip(".").lower()
        if not clean_host:
            raise PermissionError("dns_empty_host")
        if is_metadata_hostname(clean_host):
            raise PermissionError(f"blocked_metadata_host:{clean_host}")

        now_f = time.monotonic() if now_s is None else float(now_s)
        key = (clean_host, int(port), bool(allow_loopback), bool(allow_private))
        use_cache = resolver_fn is None

        if use_cache:
            with self._lock:
                q = self._quarantined.get(clean_host)
                if q is not None and q[0] > now_f:
                    raise PermissionError(f"dns_host_quarantined:{clean_host}:{q[1]}")
                if q is not None:
                    self._quarantined.pop(clean_host, None)
                cached = self._cache.get(key)
                if cached is not None and cached[0] > now_f:
                    self._cache.move_to_end(key)
                    return list(cached[1])
                if cached is not None:
                    self._cache.pop(key, None)
            if os.environ.get("AETHERIS_STATE_DIR", "").strip():
                from .shared_security_state import get_shared_security_state_store

                _persisted = get_shared_security_state_store().get_dns_pin(f"{clean_host}:{int(port)}")
                if _persisted and _persisted.get("quarantine_reason"):
                    raise PermissionError(f"dns_host_quarantined:{clean_host}:{_persisted['quarantine_reason']}")

        lit_ip = parse_ip_canonical(clean_host)
        if lit_ip is not None:
            lit_err = check_ip_egress_canonical(
                lit_ip, allow_loopback=allow_loopback, allow_private=allow_private
            )
            if lit_err is not None:
                raise PermissionError(f"blocked_ip_literal:{clean_host}:{lit_err}")
            infos = [(socket.AF_INET6 if lit_ip.version == 6 else socket.AF_INET, socket.SOCK_STREAM, 6, "", (str(lit_ip), int(port)))]
            if use_cache:
                with self._lock:
                    self._cache[key] = (now_f + self.ttl_s, list(infos))
            return infos

        call = resolver_fn or socket.getaddrinfo
        infos_raw = call(clean_host, int(port), type=socket.SOCK_STREAM)
        if not infos_raw:
            raise OSError(f"dns_resolution_empty:{clean_host}")

        validated: List[Tuple[Any, ...]] = []
        for entry in infos_raw:
            af, socktype, proto, canon, sockaddr = entry
            addr_ip = str(sockaddr[0]).split("%", 1)[0]
            ip_obj = parse_ip_canonical(addr_ip)
            if ip_obj is None:
                with self._lock:
                    self._quarantined[clean_host] = (now_f + self.ttl_s, f"invalid_ip:{addr_ip}")
                raise PermissionError(f"mixed_or_blocked_dns_rrset:{clean_host}:invalid_ip:{addr_ip}")
            err = check_ip_egress_canonical(
                ip_obj, allow_loopback=allow_loopback, allow_private=allow_private
            )
            if err is not None:
                with self._lock:
                    self._quarantined[clean_host] = (now_f + self.ttl_s, err)
                    while len(self._quarantined) > self.max_entries:
                        self._quarantined.popitem(last=False)
                if os.environ.get("AETHERIS_STATE_DIR", "").strip():
                    from .shared_security_state import get_shared_security_state_store

                    get_shared_security_state_store().record_dns_pin(
                        f"{clean_host}:{int(port)}",
                        [],
                        quarantine_reason=err,
                        ttl_s=self.ttl_s,
                    )
                raise PermissionError(f"mixed_or_blocked_dns_rrset:{clean_host}:{err}")
            validated.append((af, socktype, proto, canon, sockaddr))

        if use_cache:
            with self._lock:
                self._cache[key] = (now_f + self.ttl_s, list(validated))
                while len(self._cache) > self.max_entries:
                    self._cache.popitem(last=False)
            if os.environ.get("AETHERIS_STATE_DIR", "").strip():
                from .shared_security_state import get_shared_security_state_store

                get_shared_security_state_store().record_dns_pin(
                    f"{clean_host}:{int(port)}",
                    [str(v[4][0]).split("%", 1)[0] for v in validated],
                    ttl_s=self.ttl_s,
                )
        return validated


_DEFAULT_DNS_CACHE = SessionPinnedDnsCache(ttl_s=60.0, max_entries=1024)


def get_default_pinned_dns_cache() -> SessionPinnedDnsCache:
    """Return the process-wide session-pinned DNS cache."""
    return _DEFAULT_DNS_CACHE


# ---------------------------------------------------------------------------
# 3. Git & VCS Remote Transport, Config-Injection & `.gitmodules` Firewall
# ---------------------------------------------------------------------------

def build_hardened_git_prefix() -> Tuple[str, ...]:
    """Defensive Git `-c` flags neutralizing ext::/file://, symlinks, fsmonitor & ambient credentials."""
    return (
        "git",
        "-c", "protocol.allow=user",
        "-c", "protocol.ext.allow=never",
        "-c", "protocol.file.allow=never",
        "-c", "core.symlinks=false",
        "-c", "core.fsmonitor=false",
        "-c", "credential.helper=",
    )


def _is_dangerous_git_config_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    if low in _DANGEROUS_GIT_CONFIG_KEYS:
        return True
    for pfx, sfx in _DANGEROUS_GIT_CONFIG_PREFIXES:
        if low.startswith(pfx) and (not sfx or low.endswith(sfx)):
            return True
    return False


def _inspect_git_remote_url(raw_url: str, *, allow_loopback: bool = False) -> Optional[Tuple[str, str]]:
    """Return `(reason_code, detail)` when a Git remote URL violates transport or SSRF policy."""
    u = str(raw_url or "").strip()
    low = u.lower()
    if not u:
        return None
    for scheme in _UNSAFE_GIT_SCHEMES:
        if low.startswith(scheme):
            return ("layer1_git_unsafe_transport_protocol", f"unsafe_git_scheme:{scheme}")
    if low.startswith("file://"):
        return ("layer1_git_unsafe_transport_protocol", "file_scheme_git_remote")
    if low.startswith("http://"):
        parsed = urlparse(u)
        host = (parsed.hostname or "").strip("[]").lower()
        if not (allow_loopback and host in _LOOPBACK_HOSTS):
            return ("layer1_git_unsafe_transport_protocol", f"plaintext_http_git_remote:{host}")
    if low.startswith(("https://", "http://", "ssh://", "git+ssh://")):
        parsed = urlparse(u)
        if parsed.username or parsed.password:
            if not (low.startswith(("ssh://", "git+ssh://")) and (parsed.username or "").lower() == "git" and not parsed.password):
                return ("layer1_git_unsafe_transport_protocol", "embedded_credentials_in_git_url")
        host = (parsed.hostname or "").strip("[]").lower()
        if host:
            if is_metadata_hostname(host):
                return ("layer1_git_remote_ssrf_blocked", f"metadata_host:{host}")
            lit = parse_ip_canonical(host)
            if lit is not None:
                err = check_ip_egress_canonical(lit, allow_loopback=allow_loopback, allow_private=False)
                if err is not None:
                    return ("layer1_git_remote_ssrf_blocked", err)
    elif "@" in u and ":" in u and "://" not in u:
        # SCP-like syntax: git@host:org/repo.git
        host_part = u.split("@", 1)[1].split(":", 1)[0].strip("[]").lower()
        if is_metadata_hostname(host_part):
            return ("layer1_git_remote_ssrf_blocked", f"metadata_host:{host_part}")
        lit = parse_ip_canonical(host_part)
        if lit is not None:
            err = check_ip_egress_canonical(lit, allow_loopback=allow_loopback, allow_private=False)
            if err is not None:
                return ("layer1_git_remote_ssrf_blocked", err)
    return None


def inspect_and_harden_git_command(command: str, *, allow_loopback: bool = False) -> Dict[str, Any]:
    """Screen shell commands containing `git` remote/config operations for RCE & SSRF."""
    cmd = str(command or "").strip()
    if not cmd or "git" not in cmd.lower():
        return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}

    findings: List[str] = []
    deny_reason = ""

    for seg in _SHELL_SEP_RE.split(cmd):
        seg = seg.strip()
        if not seg:
            continue
        try:
            toks = shlex.split(seg, posix=True)
        except ValueError:
            toks = seg.split()
        if not toks:
            continue

        git_idx = -1
        for i, t in enumerate(toks):
            base = t.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if base in ("git", "git.exe"):
                git_idx = i
                break
        if git_idx < 0:
            continue

        rest = toks[git_idx + 1 :]
        subcmd: Optional[str] = None
        i = 0
        while i < len(rest):
            tok = rest[i]
            low = tok.lower()
            if tok == "-c" and i + 1 < len(rest):
                kv = rest[i + 1]
                k, _, v = kv.partition("=")
                k_low = k.strip().lower()
                v_low = v.strip().lower()
                if _is_dangerous_git_config_key(k_low) or (k_low == "protocol.allow" and v_low == "always"):
                    deny_reason = deny_reason or "layer1_git_config_exec_injection"
                    findings.append(f"dangerous_git_config:{k_low}")
                i += 2
                continue
            if low.startswith("--config-env="):
                k = tok.split("=", 1)[1].split("=", 1)[0].strip().lower()
                if _is_dangerous_git_config_key(k):
                    deny_reason = deny_reason or "layer1_git_config_exec_injection"
                    findings.append(f"dangerous_git_config_env:{k}")
                i += 1
                continue
            if low.startswith(("--upload-pack", "--receive-pack", "--exec")):
                deny_reason = deny_reason or "layer1_git_config_exec_injection"
                findings.append(f"dangerous_git_flag:{low.split('=', 1)[0]}")
                i += 1
                continue
            if subcmd is None and tok in ("-C", "--git-dir", "--work-tree", "--namespace"):
                i += 2
                continue
            if subcmd is None and not tok.startswith("-"):
                subcmd = low
                i += 1
                continue
            if subcmd in _GIT_REMOTE_SUBCOMMANDS:
                if low == "-u" and subcmd in ("clone", "fetch", "pull", "ls-remote"):
                    deny_reason = deny_reason or "layer1_git_config_exec_injection"
                    findings.append("dangerous_git_flag:-u_upload_pack")
                    i += 1
                    continue
                if low.startswith("ext::") or low.startswith("fd::") or low.startswith("git://") or low.startswith("file://") or low.startswith("http://") or low.startswith("https://") or low.startswith("ssh://") or ("@" in tok and ":" in tok and not tok.startswith("-")):
                    hit = _inspect_git_remote_url(tok, allow_loopback=allow_loopback)
                    if hit is not None:
                        deny_reason = deny_reason or hit[0]
                        findings.append(hit[1])
                elif subcmd == "clone" and tok == "--" and i + 1 < len(rest) and rest[i + 1].startswith("-"):
                    deny_reason = deny_reason or "layer1_git_option_injection"
                    findings.append(f"git_option_injection:{rest[i + 1][:32]}")
            i += 1

    if findings:
        return {
            "safe": False,
            "decision": "deny",
            "reason_code": deny_reason or "layer1_git_unsafe_transport_protocol",
            "findings": list(dict.fromkeys(findings)),
            "hardened_prefix": list(build_hardened_git_prefix()),
        }
    return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}


def inspect_gitmodules_safety(content: str, *, allow_loopback: bool = False) -> Dict[str, Any]:
    """Screen `.gitmodules` for CVE-2024-32002 case-folding symlinks, `!cmd` hooks & unsafe URLs."""
    text = str(content or "")
    findings: List[str] = []
    seen_paths_lower: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";", "[")):
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        k_low = key.strip().lower()
        v_str = val.strip().strip("\"'")
        if k_low == "update" and v_str.startswith("!"):
            findings.append("gitmodules_shell_update_hook")
        elif k_low == "path":
            if "\\" in v_str or v_str.startswith("/") or ".." in Path(v_str).parts:
                findings.append(f"gitmodules_path_traversal:{v_str[:48]}")
            norm_p = v_str.rstrip("/").lower()
            if norm_p in seen_paths_lower:
                findings.append(f"gitmodules_case_collision:{norm_p[:48]}")
            seen_paths_lower.add(norm_p)
        elif k_low == "url":
            if v_str.startswith("-"):
                findings.append("gitmodules_url_option_injection")
            else:
                hit = _inspect_git_remote_url(v_str, allow_loopback=allow_loopback)
                if hit is not None:
                    findings.append(f"gitmodules_{hit[1]}")

    if findings:
        return {
            "safe": False,
            "decision": "deny",
            "reason_code": "layer1_gitmodules_rce_or_ssrf",
            "findings": list(dict.fromkeys(findings)),
        }
    return {"safe": True, "decision": "allow", "reason_code": "", "findings": []}


# ---------------------------------------------------------------------------
# 4. OAuth 2.1 Sender-Constrained PKCE/Mix-Up State Machine & Cookie Guard
# ---------------------------------------------------------------------------

def _canonical_issuer(url: str, *, allow_loopback: bool = False) -> str:
    parsed = urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip("[]").lower()
    if not host or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("oauth21_invalid_issuer_url")
    if scheme != "https" and not (scheme == "http" and allow_loopback and host in _LOOPBACK_HOSTS):
        raise ValueError("oauth21_issuer_requires_https")
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != default_port:
        netloc = f"{netloc}:{port}"
    path = (parsed.path or "").rstrip("/")
    return f"{scheme}://{netloc}{path}"


def _b64url_no_pad(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


class OAuth21TransactionStore:
    """Single-use OAuth 2.1 S256-PKCE & RFC 9207 `iss` Mix-Up transaction store."""

    def __init__(
        self,
        *,
        persist_path: Optional[Path | str] = None,
        ttl_s: float = 300.0,
        allow_loopback: bool = False,
        max_entries: int = 1024,
    ) -> None:
        self.persist_path = Path(persist_path) if persist_path is not None else None
        self.ttl_s = max(1.0, float(ttl_s))
        self.allow_loopback = bool(allow_loopback)
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._txns: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        if self.persist_path is not None:
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            data = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        txns = data.get("txns") if isinstance(data, dict) else None
        if isinstance(txns, dict):
            self._txns = OrderedDict((str(k), dict(v)) for k, v in txns.items() if isinstance(v, dict))

    def _save_unlocked(self) -> None:
        if self.persist_path is None:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "txns": dict(self._txns)}
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.persist_path.name}.",
            suffix=".tmp",
            dir=str(self.persist_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
            if os.name != "nt":
                os.chmod(tmp_name, 0o600)
            atomic_replace(tmp_name, self.persist_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def begin_authorization(
        self,
        *,
        issuer: str,
        token_endpoint: str,
        redirect_uri: str,
        resource_uri: str = "",
        dpop_jkt: str = "",
        code_challenge_method: str = "S256",
        now_s: Optional[float] = None,
    ) -> Dict[str, str]:
        """Start a single-use OAuth 2.1 S256-PKCE flow bound to canonical issuer & endpoints."""
        if str(code_challenge_method or "").strip() != "S256":
            raise ValueError("oauth21_requires_pkce_s256")
        canon_iss = _canonical_issuer(issuer, allow_loopback=self.allow_loopback)
        canon_tok = _canonical_issuer(token_endpoint, allow_loopback=self.allow_loopback)
        redir_p = urlparse(str(redirect_uri or "").strip())
        if redir_p.scheme == "http":
            if not (self.allow_loopback and (redir_p.hostname or "").lower() in _LOOPBACK_HOSTS):
                raise ValueError("oauth21_redirect_requires_https_or_loopback")
        elif redir_p.scheme != "https":
            raise ValueError("oauth21_invalid_redirect_scheme")
        if redir_p.fragment or ".." in (redir_p.path or ""):
            raise ValueError("oauth21_unsafe_redirect_uri")

        verifier = _b64url_no_pad(secrets.token_bytes(32))
        challenge = _b64url_no_pad(hashlib.sha256(verifier.encode("ascii")).digest())
        state_bytes = secrets.token_bytes(16)
        state_hex = state_bytes.hex()
        issued = int(time.time() if now_s is None else float(now_s))
        rec = {
            "state_hex": state_hex,
            "issuer": canon_iss,
            "token_endpoint": canon_tok,
            "redirect_uri": str(redirect_uri).strip(),
            "resource_uri": str(resource_uri or "").strip(),
            "dpop_jkt": str(dpop_jkt or "").strip(),
            "code_verifier": verifier,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "issued_at_s": issued,
            "consumed": False,
        }
        with self._lock:
            if self.persist_path is not None:
                with file_lock(self.persist_path):
                    self._load_unlocked()
                    self._txns[state_hex] = rec
                    while len(self._txns) > self.max_entries:
                        self._txns.popitem(last=False)
                    self._save_unlocked()
            else:
                self._txns[state_hex] = rec
                while len(self._txns) > self.max_entries:
                    self._txns.popitem(last=False)
        return {
            "state": state_hex,
            "code_verifier": verifier,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "issuer": canon_iss,
            "token_endpoint": canon_tok,
            "redirect_uri": rec["redirect_uri"],
            "resource_uri": rec["resource_uri"],
            "dpop_jkt": rec["dpop_jkt"],
        }

    def verify_callback_and_consume(
        self,
        *,
        state: str,
        callback_issuer: str,
        redirect_uri: str = "",
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify OAuth 2.1 callback (S256, RFC 9207 `iss` mix-up, replay, TTL) and burn state."""
        state_key = str(state or "").strip().lower()
        now_i = int(time.time() if now_s is None else float(now_s))
        try:
            got_iss = _canonical_issuer(callback_issuer, allow_loopback=self.allow_loopback)
        except ValueError:
            return {"valid": False, "reason_code": "oauth21_issuer_mixup_detected"}

        def _check(rec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
            if rec is None:
                return {"valid": False, "reason_code": "oauth21_state_mismatch"}
            try:
                se16 = bytes.fromhex(str(rec.get("state_hex") or ""))
                sg16 = bytes.fromhex(state_key)
            except ValueError:
                return {"valid": False, "reason_code": "oauth21_state_mismatch"}
            if len(se16) != 16 or len(sg16) != 16:
                return {"valid": False, "reason_code": "oauth21_state_mismatch"}
            ie32 = hashlib.sha256(str(rec.get("issuer") or "").encode("utf-8")).digest()
            ig32 = hashlib.sha256(got_iss.encode("utf-8")).digest()
            is_s256 = str(rec.get("code_challenge_method") or "") == "S256"
            consumed = bool(rec.get("consumed", False))
            issued_at_s = int(rec.get("issued_at_s") or 0)
            max_ttl_s = int(self.ttl_s)

            bridge = get_native_rt_bridge()
            native_invoked = False
            if bridge is not None:
                rc = bridge.verify_oauth21_callback_invariants(
                    is_s256=is_s256,
                    already_consumed=consumed,
                    state_exp16=se16,
                    state_got16=sg16,
                    iss_exp32=ie32,
                    iss_got32=ig32,
                    issued_at_s=issued_at_s,
                    now_s=now_i,
                    max_ttl_s=max_ttl_s,
                )
                native_invoked = rc >= 0
            else:
                rc = -1

            if rc < 0:
                if not is_s256:
                    rc = 1
                elif consumed:
                    rc = 2
                elif not hmac.compare_digest(se16, sg16):
                    rc = 3
                elif not hmac.compare_digest(ie32, ig32):
                    rc = 4
                elif max_ttl_s <= 0 or now_i < issued_at_s or (now_i - issued_at_s) > max_ttl_s:
                    rc = 5
                else:
                    rc = 0

            if rc != 0:
                return {
                    "valid": False,
                    "reason_code": _OAUTH21_VERDICT_NAMES.get(rc, "oauth21_state_mismatch"),
                    "native_invoked": native_invoked,
                }
            if redirect_uri and str(redirect_uri).strip() != str(rec.get("redirect_uri") or ""):
                return {"valid": False, "reason_code": "oauth21_redirect_uri_mismatch", "native_invoked": native_invoked}
            rec["consumed"] = True
            return {
                "valid": True,
                "reason_code": "ok",
                "code_verifier": rec["code_verifier"],
                "token_endpoint": rec["token_endpoint"],
                "issuer": rec["issuer"],
                "dpop_jkt": rec.get("dpop_jkt", ""),
                "resource_uri": rec.get("resource_uri", ""),
                "native_invoked": native_invoked,
            }

        with self._lock:
            if self.persist_path is not None:
                with file_lock(self.persist_path):
                    self._load_unlocked()
                    res = _check(self._txns.get(state_key))
                    if res["valid"]:
                        self._save_unlocked()
                    return res
            return _check(self._txns.get(state_key))

    def verify_protected_resource_metadata(
        self,
        resource_metadata: Mapping[str, Any],
        *,
        expected_resource_uri: str,
        trusted_issuers: Sequence[str],
    ) -> Dict[str, Any]:
        """Validate RFC 9728 `/.well-known/oauth-protected-resource` issuer consistency."""
        if not isinstance(resource_metadata, Mapping):
            return {"valid": False, "reason_code": "oauth21_invalid_prm"}
        res_uri = str(resource_metadata.get("resource") or "").strip().rstrip("/")
        exp_uri = str(expected_resource_uri or "").strip().rstrip("/")
        if not res_uri or not hmac.compare_digest(res_uri, exp_uri):
            return {"valid": False, "reason_code": "oauth21_prm_resource_mismatch"}
        auth_srvs = resource_metadata.get("authorization_servers")
        if not isinstance(auth_srvs, list) or not auth_srvs:
            return {"valid": False, "reason_code": "oauth21_prm_missing_auth_servers"}
        trusted_norm = set()
        for ti in trusted_issuers:
            try:
                trusted_norm.add(_canonical_issuer(ti, allow_loopback=self.allow_loopback))
            except ValueError:
                continue
        for srv in auth_srvs:
            try:
                cs = _canonical_issuer(str(srv), allow_loopback=self.allow_loopback)
            except ValueError:
                return {"valid": False, "reason_code": "oauth21_issuer_requires_https"}
            if cs not in trusted_norm:
                return {"valid": False, "reason_code": "oauth21_untrusted_authorization_server"}
        return {"valid": True, "reason_code": "ok"}


def validate_set_cookie_security(set_cookie_header: str, *, request_url: str) -> Dict[str, Any]:
    """Enforce RFC 6265bis `__Host-`/`__Secure-`/`SameSite=None` & public-suffix anti-tossing."""
    raw = str(set_cookie_header or "")
    if not raw or "\r" in raw or "\n" in raw or "\x00" in raw:
        return {"valid": False, "reason_code": "cookie_malformed_or_crlf"}
    parsed = urlparse(str(request_url or "").strip())
    req_scheme = (parsed.scheme or "").lower()
    req_host = (parsed.hostname or "").strip("[]").rstrip(".").lower()
    if not req_host:
        return {"valid": False, "reason_code": "cookie_missing_request_host"}

    parts = [p.strip() for p in raw.split(";")]
    nv = parts[0]
    if "=" not in nv:
        return {"valid": False, "reason_code": "cookie_missing_name_value"}
    name = nv.split("=", 1)[0].strip()
    if not name:
        return {"valid": False, "reason_code": "cookie_empty_name"}

    has_secure = False
    has_domain = False
    domain_val = ""
    path_val = ""
    samesite_val = ""

    for attr in parts[1:]:
        if not attr:
            continue
        if "=" in attr:
            ak, av = attr.split("=", 1)
            ak_l = ak.strip().lower()
            av_s = av.strip()
        else:
            ak_l, av_s = attr.lower(), ""
        if ak_l == "secure":
            has_secure = True
        elif ak_l == "domain":
            has_domain = True
            domain_val = av_s.lstrip(".").rstrip(".").lower()
        elif ak_l == "path":
            path_val = av_s
        elif ak_l == "samesite":
            samesite_val = av_s.lower()

    if name.startswith("__Host-"):
        if req_scheme != "https" or not has_secure or has_domain or path_val != "/":
            return {"valid": False, "reason_code": "cookie_host_prefix_violation"}
    if name.startswith("__Secure-") and (req_scheme != "https" or not has_secure):
        return {"valid": False, "reason_code": "cookie_secure_prefix_violation"}
    if samesite_val == "none" and (req_scheme != "https" or not has_secure):
        return {"valid": False, "reason_code": "cookie_samesite_none_requires_secure_https"}

    if has_domain:
        if not domain_val or parse_ip_canonical(domain_val) is not None:
            return {"valid": False, "reason_code": "cookie_domain_tossing_or_psl_supercookie"}
        labels = domain_val.split(".")
        if len(labels) < 2 or domain_val in _PUBLIC_HOSTING_SUFFIXES:
            return {"valid": False, "reason_code": "cookie_domain_tossing_or_psl_supercookie"}
        if req_host != domain_val and not req_host.endswith("." + domain_val):
            return {"valid": False, "reason_code": "cookie_domain_tossing_or_psl_supercookie"}

    return {"valid": True, "reason_code": "ok"}
