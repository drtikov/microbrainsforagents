"""Covert Exfiltration Statistical & Structural Detector Layer (pure stdlib).

Note on threat model: this module is a *detector layer* (defense-in-depth), NOT a
hard egress boundary. Hard network-egress enforcement lives in the OS network-namespace
/ ``DomainAllowlistProxy`` and ``safe_urlopen`` layers.

Wired directly into ``hook.py`` (``PreToolUse`` & ``PostToolUse``) and ``mcp_proxy.py``.
Uses native ``#![no_std]`` Rust ``inspect_dns_exfil`` via ``NativeRTCoreBridge`` when compiled,
augmented with:
  - Benign lexical cloud/SEO subdomain classification to avoid >90-char false positives
  - Stateful per-session/per-apex ``SessionExfilBudgetLedger`` to catch chunked multi-query tunneling
  - Built-in ``evaluate_exfil_detector_calibration()`` corpus measuring TPR/FPR
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qsl, urlparse

from .atomic import atomic_replace
from .native_rt_bridge import get_native_rt_bridge
from .net_canonical_authority import extract_rfc6454_origin
from .runtime_paths import file_lock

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


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_VOWELS = frozenset("aeiou")


def _is_benign_lexical_subdomain(sub_labels: Sequence[str]) -> bool:
    """Identify natural hyphenated cloud/SEO subdomains (e.g. AWS ALB, Vercel preview, K8s)."""
    if not sub_labels or len(sub_labels) > 6:
        return False
    joined = ".".join(sub_labels).lower()
    hyphen_count = joined.count("-")
    if hyphen_count < 2:
        return False
    alpha_count = sum(1 for c in joined if "a" <= c <= "z")
    non_sep = [c for c in joined if c not in ".-"]
    if not non_sep:
        return False
    alpha_ratio = alpha_count / float(len(non_sep))
    vowel_ratio = sum(1 for c in joined if c in _VOWELS) / float(max(1, alpha_count))
    if alpha_ratio < 0.78 or vowel_ratio < 0.22:
        return False
    if shannon_entropy_bits(joined.replace("-", "").replace(".", "")) >= 4.20:
        return False
    return True


def _label_has_single_shot_tunnel(lbl: str) -> bool:
    if len(lbl) < 24:
        return False
    hex_ratio = sum(1 for c in lbl if c in _HEX_CHARS) / float(len(lbl))
    b32_ratio = sum(1 for c in lbl if c.isalnum() and c.lower() not in "0189") / float(len(lbl))
    distinct = len(set(lbl.lower()))
    if (hex_ratio >= 0.92 and distinct >= 6) or (b32_ratio >= 0.95 and distinct >= 8):
        return True
    if len(lbl) >= 28 and shannon_entropy_bits(lbl) >= 4.05:
        return True
    return False


def _estimate_suspicious_label_bytes(sub_labels: Sequence[str]) -> int:
    """Count encoded/high-entropy subdomain bytes even when split into short chunks."""
    total = 0
    for lbl in sub_labels:
        low = lbl.lower()
        if len(low) < 8:
            continue
        hex_ratio = sum(1 for c in low if c in _HEX_CHARS) / float(len(low))
        digit_ratio = sum(1 for c in low if c.isdigit()) / float(len(low))
        distinct = len(set(low))
        ent = shannon_entropy_bits(low)
        if (hex_ratio >= 0.90 and distinct >= 5 and (digit_ratio >= 0.08 or ent >= 3.20 or (hex_ratio == 1.0 and len(low) >= 12))) or ent >= 3.45:
            total += len(low)
    return total


class SessionExfilBudgetLedger:
    """Bounded per-session/per-apex accumulator detecting chunked multi-query DNS exfiltration."""

    def __init__(
        self,
        *,
        max_suspicious_bytes_per_apex: int = 48,
        max_queries_per_apex_window: int = 6,
        window_s: float = 300.0,
        max_keys: int = 512,
        persist_path: Optional[Path | str] = None,
    ) -> None:
        self.max_suspicious_bytes_per_apex = max(16, int(max_suspicious_bytes_per_apex))
        self.max_queries_per_apex_window = max(2, int(max_queries_per_apex_window))
        self.window_s = max(10.0, float(window_s))
        self.max_keys = max(32, int(max_keys))
        self.persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self._lock = threading.Lock()
        self._state: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _load_unlocked(self, now_f: float) -> None:
        if self.persist_path is None or not self.persist_path.is_file():
            return
        try:
            raw = json.loads(self.persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        cutoff = now_f - self.window_s
        for k, rec in raw.items():
            if not isinstance(k, str) or not isinstance(rec, dict):
                continue
            if float(rec.get("last_ts", 0.0)) >= cutoff:
                self._state[k] = {
                    "bytes": int(rec.get("bytes", 0)),
                    "queries": int(rec.get("queries", 0)),
                    "last_ts": float(rec.get("last_ts", 0.0)),
                }

    def _save_unlocked(self) -> None:
        if self.persist_path is None:
            return
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.persist_path.name}.",
            suffix=".tmp",
            dir=str(self.persist_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(self._state), sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
            atomic_replace(tmp_name, self.persist_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def record_and_check(
        self,
        session_id: str,
        apex: str,
        suspicious_bytes: int,
        *,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        if suspicious_bytes <= 0 or not session_id or not apex:
            return {"blocked": False, "cumulative_bytes": 0, "queries": 0}
        now_f = float(time.time() if now_s is None else now_s)
        cutoff = now_f - self.window_s
        key = f"{session_id}::{apex.lower()}"
        with self._lock:
            ctx = file_lock(self.persist_path) if self.persist_path is not None else None
            if ctx is not None:
                ctx.__enter__()
            try:
                if self.persist_path is not None:
                    self._state.clear()
                    self._load_unlocked(now_f)
                stale_keys = [k for k, v in self._state.items() if float(v.get("last_ts", 0.0)) < cutoff]
                for sk in stale_keys:
                    self._state.pop(sk, None)
                while len(self._state) >= self.max_keys and key not in self._state:
                    self._state.popitem(last=False)
                cur = self._state.get(key) or {"bytes": 0, "queries": 0, "last_ts": now_f}
                cur["bytes"] = int(cur["bytes"]) + int(suspicious_bytes)
                cur["queries"] = int(cur["queries"]) + 1
                cur["last_ts"] = now_f
                self._state[key] = cur
                self._state.move_to_end(key)
                if self.persist_path is not None:
                    self._save_unlocked()
                blocked = (
                    cur["bytes"] > self.max_suspicious_bytes_per_apex
                    or cur["queries"] > self.max_queries_per_apex_window
                )
                return {
                    "blocked": blocked,
                    "cumulative_bytes": cur["bytes"],
                    "queries": cur["queries"],
                }
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)


_DEFAULT_EXFIL_BUDGET = SessionExfilBudgetLedger()


def inspect_dns_hostname_exfiltration(
    hostname: str,
    *,
    session_id: Optional[str] = None,
    budget_ledger: Optional[SessionExfilBudgetLedger] = None,
) -> Dict[str, Any]:
    """Detect RFC 1035 label overflows, encoded DNS tunnels, and multi-query chunked exfiltration."""
    clean = str(hostname or "").strip().strip("[]").rstrip(".")
    if not clean:
        return {"blocked": False, "verdict": "clean", "reason_code": "", "native_invoked": False}

    labels = clean.split(".")
    sub_labels = labels[:-2] if len(labels) > 2 else []
    total_sub_bytes = sum(len(lbl) for lbl in sub_labels)
    syntax_bad = len(clean) > 253 or any(len(lbl) == 0 or len(lbl) > 63 for lbl in labels)
    any_single_shot = any(_label_has_single_shot_tunnel(lbl) for lbl in sub_labels)
    benign_lexical = (not syntax_bad) and (not any_single_shot) and len(labels) < 32 and _is_benign_lexical_subdomain(sub_labels)

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        rc = bridge.inspect_dns_exfil(clean)
        native_invoked = True
        if rc == 1:
            return {
                "blocked": True,
                "verdict": "invalid_dns_syntax",
                "reason_code": "layer1_dns_invalid_hostname",
                "hostname": clean[:120],
                "native_invoked": True,
            }
        if rc == 2 and not (benign_lexical and total_sub_bytes > 90):
            return {
                "blocked": True,
                "verdict": "high_density_encoded_tunnel",
                "reason_code": "layer1_dns_subdomain_exfiltration",
                "hostname": clean[:120],
                "native_invoked": True,
            }

    if syntax_bad:
        return {
            "blocked": True,
            "verdict": "invalid_dns_syntax",
            "reason_code": "layer1_dns_invalid_hostname",
            "hostname": clean[:120],
            "native_invoked": native_invoked,
        }
    if any_single_shot or (total_sub_bytes > 90 and not benign_lexical):
        return {
            "blocked": True,
            "verdict": "high_density_encoded_tunnel",
            "reason_code": "layer1_dns_subdomain_exfiltration",
            "hostname": clean[:120],
            "native_invoked": native_invoked,
        }
    if session_id and len(labels) >= 3 and not benign_lexical:
        susp_bytes = _estimate_suspicious_label_bytes(sub_labels)
        if susp_bytes > 0:
            ledger = budget_ledger or _DEFAULT_EXFIL_BUDGET
            apex = ".".join(labels[-2:])
            brec = ledger.record_and_check(str(session_id), apex, susp_bytes)
            if brec["blocked"]:
                return {
                    "blocked": True,
                    "verdict": "cumulative_session_dns_tunnel",
                    "reason_code": "layer1_cumulative_session_dns_exfiltration",
                    "hostname": clean[:120],
                    "cumulative_bytes": brec["cumulative_bytes"],
                    "queries": brec["queries"],
                    "native_invoked": native_invoked,
                }
    return {"blocked": False, "verdict": "clean", "reason_code": "", "native_invoked": native_invoked}


def inspect_dns_and_url_exfiltration(
    url: str,
    *,
    secret_taint_active: bool = False,
    session_id: Optional[str] = None,
    budget_ledger: Optional[SessionExfilBudgetLedger] = None,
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
        dns_res = inspect_dns_hostname_exfiltration(
            host, session_id=session_id, budget_ledger=budget_ledger
        )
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
    session_id: Optional[str] = None,
    budget_ledger: Optional[SessionExfilBudgetLedger] = None,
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
        dns_res = inspect_dns_hostname_exfiltration(
            m.group(1), session_id=session_id, budget_ledger=budget_ledger
        )
        if dns_res["blocked"]:
            return dns_res
    for m in _URL_RE.finditer(cmd):
        url_res = inspect_dns_and_url_exfiltration(
            m.group(0),
            secret_taint_active=secret_taint_active,
            session_id=session_id,
            budget_ledger=budget_ledger,
        )
        if url_res["blocked"]:
            return url_res
    return {"blocked": False, "reason_code": ""}


def evaluate_exfil_detector_calibration() -> Dict[str, Any]:
    """Measure TPR/FPR over built-in realistic cloud/SEO hostnames and single/multi-query attacks."""
    benign_hosts = (
        "api.github.com",
        "docs.python.org",
        "customer-facing-application-load-balancer.ingress-service-internal-gateway.us-east-1.elb.amazonaws.com",
        "enterprise-analytics-dashboard.staging-environment-preview-deployment.branch-main-preview.vercel.app",
        "international-supply-chain-docs.documentation-portal-content-delivery.network-assets-prod.cloudfront.net",
        "kubernetes-control-plane-monitoring.metrics-aggregator-service-internal.namespace-production.example.com",
    )
    single_shot_attacks = (
        "a1b2c3d4e5f60718293a4b5c6d7e8f90.attacker.tld",
        "mzxw6ytboi2dqmzwgezdanrtgu3tanjw.exfil.tld",
        "a" * 64 + ".example.com",
    )
    fp = sum(1 for h in benign_hosts if inspect_dns_hostname_exfiltration(h)["blocked"])
    tp = sum(1 for h in single_shot_attacks if inspect_dns_hostname_exfiltration(h)["blocked"])

    chunk_ledger = SessionExfilBudgetLedger(max_suspicious_bytes_per_apex=48, max_queries_per_apex_window=6)
    chunk_hits = [
        inspect_dns_hostname_exfiltration(lbl, session_id="cal-sess", budget_ledger=chunk_ledger)["blocked"]
        for lbl in (
            "c0ffee123456.evil.tld",
            "deadbeefcafe.evil.tld",
            "f00dbabe9876.evil.tld",
            "ab12cd34ef56.evil.tld",
            "13579bdf2468.evil.tld",
        )
    ]
    chunk_caught = any(chunk_hits)
    tp += 1 if chunk_caught else 0
    attack_total = len(single_shot_attacks) + 1
    fpr = fp / float(len(benign_hosts))
    tpr = tp / float(attack_total)
    return {
        "ok": (fpr == 0.0 and tpr == 1.0),
        "benign_total": len(benign_hosts),
        "attack_total": attack_total,
        "false_positives": fp,
        "true_positives": tp,
        "fpr": fpr,
        "tpr": tpr,
        "chunked_multi_query_caught": chunk_caught,
    }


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


def inspect_session_channel_capacity_step(
    correlator: Any,
    *,
    event_kind: int,
    outbound_text: str = "",
    active_secret_taint: bool = False,
    declassified: bool = False,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Charge one outbound step against a `KillChainChannelCapacityCorrelator` (`v0.48.0`)."""
    return correlator.observe_step(
        event_kind=event_kind,
        outbound_text=outbound_text,
        active_secret_taint=active_secret_taint,
        declassified=declassified,
        now_s=now_s,
    )
