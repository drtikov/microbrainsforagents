"""RFC 8259 strict JSON parser-differential firewall, Alt-Svc hijack veto & HSTS ledger.

Pure Python standard library (zero third-party dependencies, zero bare ``assert``).
When the compiled ``0x002A0001`` ``aetheris-rt-core`` native bridge is available,
``verify_strict_json_bytes`` executes the `#![no_std]` Kani-verified Rust verifier
alongside the Python reference scanner.
"""

from __future__ import annotations

import ipaddress
import json
import re
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .atomic import atomic_write
from .native_rt_bridge import get_native_rt_bridge
from .runtime_paths import file_lock, get_state_dir

DEFAULT_MAX_JSON_DEPTH = 32

_VERDICT_REASON_MAP: Dict[int, str] = {
    0: "ok",
    1: "json_malformed_syntax",
    2: "json_nesting_depth_exceeded",
    3: "json_nul_or_surrogate_blocked",
    4: "json_nul_or_surrogate_blocked",
    5: "json_duplicate_key_smuggling_blocked",
    6: "json_object_key_limit_exceeded",
}

_BUILTIN_HSTS_PRELOAD_HOSTS: Tuple[str, ...] = (
    "github.com",
    "api.github.com",
    "pypi.org",
    "files.pythonhosted.org",
    "registry.npmjs.org",
    "api.openai.com",
    "api.anthropic.com",
    "googleapis.com",
    "accounts.google.com",
    "cloudflare.com",
    "amazonaws.com",
)

_ALT_SVC_ENTRY_RE = re.compile(
    r'^\s*([A-Za-z0-9!#$%&\'*+\-.^_`|~]+)="([^"]*)"(?:\s*;.*)?$'
)
_STS_MAX_AGE_RE = re.compile(r"(?i)\bmax-age\s*=\s*(\d+)")
_STS_INCLUDE_SUBDOMAINS_RE = re.compile(r"(?i)(?:^|;)\s*includeSubDomains\s*(?:;|$)")


class JsonStrictError(ValueError):
    """Raised when untrusted wire JSON violates strict RFC 8259 security invariants."""

    def __init__(self, reason_code: str, verdict_code: int = 1, detail: str = "") -> None:
        self.reason_code = str(reason_code)
        self.verdict_code = int(verdict_code)
        msg = f"{self.reason_code}: {detail}" if detail else self.reason_code
        super().__init__(msg)


def _scan_json_string_py(text: str, pos: int) -> Tuple[str, int]:
    """Scan and unescape a JSON string starting at opening quote, enforcing NUL & surrogate rules."""
    n = len(text)
    if pos >= n or text[pos] != '"':
        raise JsonStrictError("json_malformed_syntax", 1, "expected string quote")
    i = pos + 1
    out: List[str] = []
    while i < n:
        ch = text[i]
        o = ord(ch)
        if ch == '"':
            return "".join(out), i + 1
        if o == 0:
            raise JsonStrictError("json_nul_or_surrogate_blocked", 3, "raw NUL byte in string")
        if o < 0x20:
            raise JsonStrictError("json_malformed_syntax", 1, "unescaped control character")
        if 0xD800 <= o <= 0xDFFF:
            raise JsonStrictError("json_nul_or_surrogate_blocked", 4, "lone UTF-16 surrogate in string")
        if ch == "\\":
            i += 1
            if i >= n:
                raise JsonStrictError("json_malformed_syntax", 1, "unterminated escape")
            esc = text[i]
            if esc in ('"', "\\", "/"):
                out.append(esc)
                i += 1
            elif esc == "b":
                out.append("\b")
                i += 1
            elif esc == "f":
                out.append("\f")
                i += 1
            elif esc == "n":
                out.append("\n")
                i += 1
            elif esc == "r":
                out.append("\r")
                i += 1
            elif esc == "t":
                out.append("\t")
                i += 1
            elif esc == "u":
                hex_part = text[i + 1 : i + 5]
                if len(hex_part) != 4:
                    raise JsonStrictError("json_malformed_syntax", 1, "short \\u escape")
                try:
                    code = int(hex_part, 16)
                except ValueError as exc:
                    raise JsonStrictError("json_malformed_syntax", 1, "invalid \\u hex") from exc
                if code == 0:
                    raise JsonStrictError("json_nul_or_surrogate_blocked", 3, "\\u0000 escape blocked")
                if 0xD800 <= code <= 0xDBFF:
                    if text[i + 5 : i + 7] != "\\u":
                        raise JsonStrictError("json_nul_or_surrogate_blocked", 4, "lone high surrogate")
                    low_hex = text[i + 7 : i + 11]
                    if len(low_hex) != 4:
                        raise JsonStrictError("json_malformed_syntax", 1, "short low-surrogate escape")
                    try:
                        low = int(low_hex, 16)
                    except ValueError as exc:
                        raise JsonStrictError("json_malformed_syntax", 1, "invalid low-surrogate hex") from exc
                    if not (0xDC00 <= low <= 0xDFFF):
                        raise JsonStrictError("json_nul_or_surrogate_blocked", 4, "invalid low surrogate range")
                    scalar = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    out.append(chr(scalar))
                    i += 11
                elif 0xDC00 <= code <= 0xDFFF:
                    raise JsonStrictError("json_nul_or_surrogate_blocked", 4, "lone low surrogate")
                else:
                    out.append(chr(code))
                    i += 5
            else:
                raise JsonStrictError("json_malformed_syntax", 1, f"invalid escape \\{esc}")
        else:
            out.append(ch)
            i += 1
    raise JsonStrictError("json_malformed_syntax", 1, "unterminated string")


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in (" ", "\t", "\r", "\n"):
        pos += 1
    return pos


def _scan_number_py(text: str, pos: int) -> int:
    n = len(text)
    i = pos
    if i < n and text[i] == "-":
        i += 1
    if i >= n:
        raise JsonStrictError("json_malformed_syntax", 1, "incomplete number")
    if text[i] == "0":
        i += 1
    elif "1" <= text[i] <= "9":
        while i < n and "0" <= text[i] <= "9":
            i += 1
    else:
        raise JsonStrictError("json_malformed_syntax", 1, "invalid number")
    if i < n and text[i] == ".":
        i += 1
        if i >= n or not ("0" <= text[i] <= "9"):
            raise JsonStrictError("json_malformed_syntax", 1, "invalid fractional number")
        while i < n and "0" <= text[i] <= "9":
            i += 1
    if i < n and text[i] in ("e", "E"):
        i += 1
        if i < n and text[i] in ("+", "-"):
            i += 1
        if i >= n or not ("0" <= text[i] <= "9"):
            raise JsonStrictError("json_malformed_syntax", 1, "invalid exponent")
        while i < n and "0" <= text[i] <= "9":
            i += 1
    return i


def _verify_json_strict_py(text: str, max_depth: int) -> int:
    """Iterative Python reference verifier matching `#![no_std]` Rust invariants."""
    eff_max = DEFAULT_MAX_JSON_DEPTH if max_depth <= 0 else min(int(max_depth), 64)
    n = len(text)
    i = _skip_ws(text, 0)
    # Stack entries: ["obj_start"|"obj_key"|"obj_after"|"arr_start"|"arr_val"|"arr_after", seen_keys_or_None]
    stack: List[List[Any]] = []
    expect_value = True
    root_done = False

    while True:
        if expect_value:
            if i >= n:
                raise JsonStrictError("json_malformed_syntax", 1, "unexpected EOF")
            ch = text[i]
            if ch == "{":
                if len(stack) >= eff_max:
                    raise JsonStrictError("json_nesting_depth_exceeded", 2, f"depth > {eff_max}")
                stack.append(["obj_start", set()])
                i = _skip_ws(text, i + 1)
                expect_value = False
            elif ch == "[":
                if len(stack) >= eff_max:
                    raise JsonStrictError("json_nesting_depth_exceeded", 2, f"depth > {eff_max}")
                stack.append(["arr_start", None])
                i = _skip_ws(text, i + 1)
                expect_value = False
            elif ch == '"':
                _, i = _scan_json_string_py(text, i)
                i = _skip_ws(text, i)
                expect_value = False
                if not stack:
                    root_done = True
            elif text.startswith("true", i):
                i = _skip_ws(text, i + 4)
                expect_value = False
                if not stack:
                    root_done = True
            elif text.startswith("false", i):
                i = _skip_ws(text, i + 5)
                expect_value = False
                if not stack:
                    root_done = True
            elif text.startswith("null", i):
                i = _skip_ws(text, i + 4)
                expect_value = False
                if not stack:
                    root_done = True
            elif ch == "-" or ("0" <= ch <= "9"):
                i = _skip_ws(text, _scan_number_py(text, i))
                expect_value = False
                if not stack:
                    root_done = True
            else:
                raise JsonStrictError("json_malformed_syntax", 1, f"unexpected token at {i}")
            continue

        if root_done or not stack:
            if _skip_ws(text, i) != n:
                raise JsonStrictError("json_malformed_syntax", 1, "trailing data")
            return 0

        if i >= n:
            raise JsonStrictError("json_malformed_syntax", 1, "unexpected EOF inside container")

        frame = stack[-1]
        kind = frame[0]
        ch = text[i]
        if kind == "obj_start":
            if ch == "}":
                stack.pop()
                i = _skip_ws(text, i + 1)
                if not stack:
                    root_done = True
            elif ch == '"':
                frame[0] = "obj_key"
            else:
                raise JsonStrictError("json_malformed_syntax", 1, "expected object key or }")
        elif kind == "obj_key":
            if ch != '"':
                raise JsonStrictError("json_malformed_syntax", 1, "expected object key string")
            key, after_key = _scan_json_string_py(text, i)
            seen: set = frame[1]
            if key in seen:
                raise JsonStrictError("json_duplicate_key_smuggling_blocked", 5, f"duplicate key {key!r}")
            seen.add(key)
            after_ws = _skip_ws(text, after_key)
            if after_ws >= n or text[after_ws] != ":":
                raise JsonStrictError("json_malformed_syntax", 1, "expected colon after object key")
            i = _skip_ws(text, after_ws + 1)
            frame[0] = "obj_after"
            expect_value = True
        elif kind == "obj_after":
            if ch == ",":
                i = _skip_ws(text, i + 1)
                frame[0] = "obj_key"
            elif ch == "}":
                stack.pop()
                i = _skip_ws(text, i + 1)
                if not stack:
                    root_done = True
            else:
                raise JsonStrictError("json_malformed_syntax", 1, "expected , or }")
        elif kind == "arr_start":
            if ch == "]":
                stack.pop()
                i = _skip_ws(text, i + 1)
                if not stack:
                    root_done = True
            else:
                frame[0] = "arr_after"
                expect_value = True
        elif kind == "arr_val":
            frame[0] = "arr_after"
            expect_value = True
        elif kind == "arr_after":
            if ch == ",":
                i = _skip_ws(text, i + 1)
                frame[0] = "arr_val"
            elif ch == "]":
                stack.pop()
                i = _skip_ws(text, i + 1)
                if not stack:
                    root_done = True
            else:
                raise JsonStrictError("json_malformed_syntax", 1, "expected , or ]")


def verify_strict_json_bytes(
    raw_bytes: Union[bytes, bytearray],
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> Dict[str, Any]:
    """Validate raw JSON bytes against duplicate keys (incl. ``\\uXXXX``), NULs, surrogates, and depth."""
    raw = bytes(raw_bytes)
    native_invoked = False
    bridge = get_native_rt_bridge()
    if bridge is not None and 0 < len(raw) <= 1_048_576 and max_depth <= 32:
        rc = bridge.verify_json_strict_no_dup_or_nul(raw, max_depth=max_depth)
        native_invoked = True
        if rc > 0 and rc != 6:
            return {
                "ok": False,
                "reason_code": _VERDICT_REASON_MAP.get(rc, "json_malformed_syntax"),
                "verdict_code": rc,
                "native_invoked": True,
            }
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {
            "ok": False,
            "reason_code": "json_nul_or_surrogate_blocked",
            "verdict_code": 4,
            "native_invoked": native_invoked,
        }
    try:
        _verify_json_strict_py(text, max_depth=max_depth)
    except JsonStrictError as exc:
        return {
            "ok": False,
            "reason_code": exc.reason_code,
            "verdict_code": exc.verdict_code,
            "native_invoked": native_invoked,
        }
    return {
        "ok": True,
        "reason_code": "ok",
        "verdict_code": 0,
        "native_invoked": native_invoked,
    }


def _reject_duplicate_and_nul_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if "\x00" in k:
            raise JsonStrictError("json_nul_or_surrogate_blocked", 3, "NUL byte in object key")
        if k in out:
            raise JsonStrictError("json_duplicate_key_smuggling_blocked", 5, f"duplicate key {k!r}")
        if isinstance(v, str) and "\x00" in v:
            raise JsonStrictError("json_nul_or_surrogate_blocked", 3, "NUL byte in string value")
        out[k] = v
    return out


def loads_strict_json(
    raw: Union[bytes, bytearray, str],
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> Any:
    """Strictly parse untrusted JSON, blocking duplicate/unicode-escaped keys, NULs, surrogates, and depth bombs."""
    if isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
    elif isinstance(raw, str):
        try:
            raw_bytes = raw.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise JsonStrictError("json_nul_or_surrogate_blocked", 4, "lone surrogate in string") from exc
    else:
        raise JsonStrictError("json_malformed_syntax", 1, f"expected bytes or str, got {type(raw).__name__}")

    check = verify_strict_json_bytes(raw_bytes, max_depth=max_depth)
    if not check["ok"]:
        raise JsonStrictError(check["reason_code"], check["verdict_code"])
    try:
        return json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_and_nul_pairs)
    except JsonStrictError:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        raise JsonStrictError("json_malformed_syntax", 1, str(exc)) from exc


def _is_ip_literal(host: str) -> bool:
    cleaned = host.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def validate_alt_svc_header(header_value: str, *, origin_url: str) -> Dict[str, Any]:
    """Validate RFC 7838 ``Alt-Svc`` header against cross-origin QUIC hijacking and unsafe ports."""
    raw = str(header_value or "")
    if "\r" in raw or "\n" in raw or "\x00" in raw:
        return {"valid": False, "reason_code": "alt_svc_crlf_or_control_blocked"}
    stripped = raw.strip()
    if not stripped or stripped.lower() == "clear":
        return {"valid": True, "reason_code": "allow"}

    parsed_origin = urllib.parse.urlparse(str(origin_url or ""))
    origin_host = (parsed_origin.hostname or "").strip().lower().rstrip(".")
    origin_is_ip = _is_ip_literal(origin_host) if origin_host else False

    for part in stripped.split(","):
        token = part.strip()
        if not token:
            continue
        m = _ALT_SVC_ENTRY_RE.match(token)
        if not m:
            return {"valid": False, "reason_code": "alt_svc_malformed_header"}
        authority = m.group(2).strip()
        if not authority or ":" not in authority:
            return {"valid": False, "reason_code": "alt_svc_malformed_header"}
        if authority.startswith("["):
            end_br = authority.find("]")
            if end_br < 0 or end_br + 1 >= len(authority) or authority[end_br + 1] != ":":
                return {"valid": False, "reason_code": "alt_svc_malformed_header"}
            alt_host = authority[1:end_br].strip().lower()
            port_s = authority[end_br + 2 :].strip()
        else:
            alt_host, port_s = authority.rsplit(":", 1)
            alt_host = alt_host.strip().lower().rstrip(".")
        try:
            alt_port = int(port_s)
        except ValueError:
            return {"valid": False, "reason_code": "alt_svc_unsafe_port_blocked"}
        if alt_port < 1 or alt_port > 65535 or (alt_port < 1024 and alt_port != 443):
            return {"valid": False, "reason_code": "alt_svc_unsafe_port_blocked"}
        if alt_host:
            if not origin_is_ip and _is_ip_literal(alt_host):
                return {"valid": False, "reason_code": "alt_svc_cross_origin_hijack_blocked"}
            if not origin_host or alt_host != origin_host:
                return {"valid": False, "reason_code": "alt_svc_cross_origin_hijack_blocked"}
    return {"valid": True, "reason_code": "allow"}


class HstsPolicyLedger:
    """Thread-safe, optionally disk-persisted HSTS policy ledger blocking plaintext ``http://`` downgrades."""

    def __init__(
        self,
        preload_hosts: Tuple[str, ...] = _BUILTIN_HSTS_PRELOAD_HOSTS,
        *,
        persist_path: Optional[Path | str] = None,
        max_entries: int = 2048,
    ) -> None:
        self._lock = threading.Lock()
        self.persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self.max_entries = max(16, int(max_entries))
        self._preload: Dict[str, bool] = {
            h.strip().lower().rstrip("."): True for h in preload_hosts if h and h.strip()
        }
        # host -> (expires_at_s, include_subdomains)
        self._dynamic: Dict[str, Tuple[float, bool]] = {}
        if self.persist_path is not None:
            self._load_persisted_unlocked(now_s=time.time())

    def _load_persisted_unlocked(self, *, now_s: float) -> None:
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return
        for host, rec in entries.items():
            if isinstance(rec, list) and len(rec) == 2:
                try:
                    exp_s = float(rec[0])
                    inc_sub = bool(rec[1])
                except (TypeError, ValueError):
                    continue
                if exp_s > now_s:
                    self._dynamic[str(host).strip().lower().rstrip(".")] = (exp_s, inc_sub)

    def _save_persisted_unlocked(self, *, now_s: float) -> None:
        if self.persist_path is None:
            return
        alive = {h: [exp_s, inc_sub] for h, (exp_s, inc_sub) in self._dynamic.items() if exp_s > now_s}
        if len(alive) > self.max_entries:
            ordered = sorted(alive.items(), key=lambda kv: kv[1][0], reverse=True)[: self.max_entries]
            alive = dict(ordered)
        atomic_write(
            self.persist_path,
            {"schema": "aetheris-hsts-ledger/v1", "entries": alive},
        )

    def observe_sts_header(
        self,
        origin_url: str,
        sts_header: str,
        *,
        now_s: Optional[float] = None,
    ) -> None:
        """Record ``Strict-Transport-Security`` only when observed over HTTPS."""
        parsed = urllib.parse.urlparse(str(origin_url or ""))
        if parsed.scheme.lower() != "https":
            return
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if not host or _is_ip_literal(host):
            return
        raw = str(sts_header or "")
        m_age = _STS_MAX_AGE_RE.search(raw)
        if not m_age:
            return
        max_age = int(m_age.group(1))
        include_sub = bool(_STS_INCLUDE_SUBDOMAINS_RE.search(raw))
        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            if max_age == 0:
                self._dynamic.pop(host, None)
            else:
                self._dynamic[host] = (now + min(max_age, 63_072_000), include_sub)
            if self.persist_path is not None:
                with file_lock(self.persist_path):
                    self._save_persisted_unlocked(now_s=now)

    def check_request_url(
        self,
        url: str,
        *,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Refuse plaintext ``http://`` requests to any HSTS-pinned or dynamically pinned host."""
        parsed = urllib.parse.urlparse(str(url or ""))
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if parsed.scheme.lower() != "http" or not host:
            return {"allowed": True, "reason_code": "allow", "host": host}

        now = time.time() if now_s is None else float(now_s)
        with self._lock:
            labels = host.split(".")
            for idx in range(len(labels)):
                cand = ".".join(labels[idx:])
                if cand in self._preload and (idx == 0 or self._preload[cand]):
                    return {
                        "allowed": False,
                        "reason_code": "hsts_plaintext_http_blocked",
                        "host": host,
                    }
                dyn = self._dynamic.get(cand)
                if dyn is not None:
                    exp_s, inc_sub = dyn
                    if now >= exp_s:
                        self._dynamic.pop(cand, None)
                        continue
                    if idx == 0 or inc_sub:
                        return {
                            "allowed": False,
                            "reason_code": "hsts_plaintext_http_blocked",
                            "host": host,
                        }
        return {"allowed": True, "reason_code": "allow", "host": host}


_DEFAULT_HSTS_LOCK = threading.Lock()
_DEFAULT_HSTS_LEDGERS: Dict[str, HstsPolicyLedger] = {}


def get_default_hsts_ledger() -> HstsPolicyLedger:
    """Return the disk-backed default HSTS policy ledger scoped to ``get_state_dir()``."""
    state_dir = get_state_dir()
    key = str(state_dir)
    with _DEFAULT_HSTS_LOCK:
        ledger = _DEFAULT_HSTS_LEDGERS.get(key)
        if ledger is None:
            ledger = HstsPolicyLedger(persist_path=state_dir / "hsts_policy_ledger.json")
            _DEFAULT_HSTS_LEDGERS[key] = ledger
        return ledger
