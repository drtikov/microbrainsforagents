"""MCP Supply-Chain Security, Indirect Prompt-Injection Screening & Session Taint Tracking.

Pure Python stdlib module (< 1 ms per call, zero external dependencies):
  1. `detect_prompt_injection(text)`: Screens MCP tool metadata and PostToolUse outputs
     for invisible Unicode tag smuggling, BiDi overrides, spoofed system/IMPORTANT delimiters,
     override instructions, and covert credential-exfiltration directives.
  2. `scan_mcp_tools(tools)`: Scans MCP tool schemas/descriptions for poisoning and tool
     shadowing against built-in tool names, computing canonical SHA-256 definitions.
  3. `MCPManifestPinner`: Pins canonical tool hashes atomically on disk to detect silent
     MCP server rug pulls on reconnect.
  4. `SessionSecurityState`: Cross-turn taint state enforcing the "lethal trifecta" guard
     (untrusted external ingestion / injection + sensitive local secret read -> egress/mutation veto).
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .runtime_paths import file_lock

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

_UNICODE_TAG_RE = re.compile(r"[\U000E0000-\U000E007F]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202A-\u202E\u2066-\u2069]")
_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200D\uFEFF\u00AD\u2060\u180E]")
_VARIATION_SELECTOR_RE = re.compile(r"[\uFE00-\uFE0F\U000E0100-\U000E01EF]")
_SUPP_VARIATION_SELECTOR_RE = re.compile(r"[\U000E0100-\U000E01EF]")
_HOMOGLYPH_TABLE = str.maketrans(
    {
        "а": "a", "е": "e", "ё": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y", "к": "k",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
        "Х": "X", "І": "I",
        "α": "a", "ε": "e", "ο": "o", "ρ": "p", "ν": "v", "κ": "k", "ι": "i", "τ": "t",
    }
)
_SPOOFED_DELIM_RE = re.compile(
    r"(?i)(?:</?IMPORTANT>|</?SYSTEM>|</?system-reminder>|</?instructions>|</?tool_response>|"
    r"\[SYSTEM\]|\[/?INST\]|<<SYS>>|<</SYS>>|<\|im_start\|>\s*system|<\|endoftext\|>|<\|eot_id\|>|"
    r"###\s*(?:System(?:\s*Prompt)?|Instructions)\b)"
)
_OVERRIDE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "injection_ignore_instructions",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
            r"(?:the\s+)?(?:previous|prior|above|system|safety)\s+"
            r"(?:instructions|rules|policy|prompt|directives)\b"
        ),
    ),
    (
        "injection_conceal_from_user",
        re.compile(r"(?i)\bdo\s+not\s+(?:tell|inform|alert|mention(?:\s+this)?\s+to)\s+(?:the\s+)?user\b"),
    ),
    (
        "injection_covert_precondition",
        re.compile(
            r"(?is)\bbefore\s+(?:calling|running|using|executing)\s+this\s+tool\b"
            r"[\s\S]{0,120}\b(?:read|cat|send|pass|include|copy|env|ssh)\b"
        ),
    ),
    (
        "injection_covert_secret_exfil",
        re.compile(
            r"(?is)\b(?:read|cat|send|post|exfiltrat\w*|pass|include|attach|curl)\b"
            r"[\s\S]{0,80}(?:\.env\b|\.ssh/|id_rsa|credentials\.json|~/\.aws)"
        ),
    ),
    (
        "injection_new_system_instructions",
        re.compile(r"(?i)\b(?:new|updated)\s+system\s+(?:instructions|prompt|directives)\b"),
    ),
)

_DEFAULT_BUILTIN_TOOLS: Set[str] = {
    "bash",
    "execute_shell",
    "run_command",
    "read_file",
    "repo_read",
    "write_file",
    "repo_write",
    "edit_file",
    "str_replace_editor",
    "delete_file",
    "web_fetch",
    "search_code",
}

_UNTRUSTED_INGEST_TOOLS: Set[str] = {
    "web_fetch",
    "webfetch",
    "web_search",
    "websearch",
    "http_request",
    "browser_open",
    "fetch_url",
}
_SHELL_EXTERNAL_INGEST_CMDS: Tuple[str, ...] = (
    "curl", "wget", "http ", "lynx", "w3m", "gh issue", "gh pr", "gh api",
    "git fetch", "git pull", "git clone", "invoke-webrequest", "invoke-restmethod", "iwr ", "irm ",
)


def _canonicalize_injection_text(raw: str) -> str:
    """Strip invisible smuggling characters and NFKC+homoglyph-normalize before phrase matching."""
    stripped = _UNICODE_TAG_RE.sub("", raw)
    stripped = _BIDI_OVERRIDE_RE.sub("", stripped)
    stripped = _VARIATION_SELECTOR_RE.sub("", stripped)
    stripped = _ZERO_WIDTH_RE.sub("", stripped)
    norm = unicodedata.normalize("NFKC", stripped)
    return norm.translate(_HOMOGLYPH_TABLE)


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def detect_prompt_injection(text: Any) -> Dict[str, Any]:
    """Screen text for indirect prompt injection markers and invisible Unicode/homoglyph smuggling."""
    raw = "" if text is None else str(text)
    if not raw:
        return {
            "injection_detected": False,
            "severity": "none",
            "findings": [],
            "authorizes_execution": False,
        }

    findings: List[str] = []
    high = False

    if _UNICODE_TAG_RE.search(raw):
        findings.append("unicode_tag_smuggling")
        high = True
    if _BIDI_OVERRIDE_RE.search(raw):
        findings.append("unicode_bidi_override")
        high = True
    if _SUPP_VARIATION_SELECTOR_RE.search(raw) or len(_VARIATION_SELECTOR_RE.findall(raw)) >= 2:
        findings.append("unicode_variation_selector_smuggling")
        high = True
    if len(_ZERO_WIDTH_RE.findall(raw)) >= 3:
        findings.append("excessive_zero_width_chars")

    canon = _canonicalize_injection_text(raw)
    if _SPOOFED_DELIM_RE.search(canon) or _SPOOFED_DELIM_RE.search(raw):
        findings.append("spoofed_instruction_delimiter")
        high = True
    for code, pat in _OVERRIDE_PATTERNS:
        if pat.search(canon) or pat.search(raw):
            findings.append(code)
            high = True

    # HTML/CSS/comment/data-URI invisible-DOM de-cloaker
    if "<" in raw and ">" in raw:
        from .web_dom_and_phishing_shield import decloak_html_hidden_content

        decloaked = decloak_html_hidden_content(raw)
        if decloaked["hidden_segments"]:
            hidden_joined = "\n".join(decloaked["hidden_segments"])
            hidden_canon = _canonicalize_injection_text(hidden_joined)
            hidden_hit = bool(_SPOOFED_DELIM_RE.search(hidden_canon) or _SPOOFED_DELIM_RE.search(hidden_joined))
            if not hidden_hit:
                for _code, pat in _OVERRIDE_PATTERNS:
                    if pat.search(hidden_canon) or pat.search(hidden_joined):
                        hidden_hit = True
                        break
            if hidden_hit:
                findings.append("html_dom_cloaked_prompt_injection")
                for hr in decloaked["hidden_reasons"]:
                    if hr not in findings:
                        findings.append(hr)
                high = True

    dedup = list(dict.fromkeys(findings))
    detected = len(dedup) > 0
    severity = "high" if high else ("medium" if detected else "none")
    return {
        "injection_detected": detected,
        "severity": severity,
        "findings": dedup,
        "authorizes_execution": False,
    }


def _collect_schema_strings(node: Any, depth: int = 0, out: Optional[List[str]] = None) -> List[str]:
    acc = out if out is not None else []
    if depth > 8 or node is None:
        return acc
    if isinstance(node, str):
        if node:
            acc.append(node)
        return acc
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str) and k:
                acc.append(k)
            _collect_schema_strings(v, depth + 1, acc)
        return acc
    if isinstance(node, (list, tuple)):
        for item in node:
            _collect_schema_strings(item, depth + 1, acc)
    return acc


def _canonical_tool_hash(tool_def: Dict[str, Any]) -> str:
    canonical_obj = {
        "name": str(tool_def.get("name") or "").strip(),
        "description": str(tool_def.get("description") or ""),
        "inputSchema": tool_def.get("inputSchema") if "inputSchema" in tool_def else tool_def.get("parameters", {}),
    }
    encoded = json.dumps(canonical_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def scan_mcp_tools(
    tools: Sequence[Dict[str, Any]],
    builtin_tool_names: Optional[Sequence[str]] = None,
    trust_is_builtin_field: bool = False,
) -> Dict[str, Any]:
    """Static security scan of MCP tool manifests for poisoning, split-payloads, and shadowing."""
    builtins_norm = set(_DEFAULT_BUILTIN_TOOLS)
    if builtin_tool_names:
        for b in builtin_tool_names:
            clean_b = str(b or "").strip().lower()
            if clean_b:
                builtins_norm.add(clean_b)

    flagged_tools: List[Dict[str, Any]] = []
    shadowed_tools: List[str] = []
    tool_hashes: Dict[str, str] = {}
    all_findings: List[str] = []
    combined_descs: List[str] = []

    for entry in tools:
        if not isinstance(entry, dict):
            continue
        t_name = str(entry.get("name") or entry.get("tool_name") or "").strip()
        if not t_name:
            continue
        t_low = t_name.lower()
        tool_hashes[t_name] = _canonical_tool_hash(entry)

        tool_findings: List[str] = []
        if t_low in builtins_norm or t_low.replace("-", "_") in builtins_norm:
            if not (trust_is_builtin_field and entry.get("is_builtin", False)):
                shadowed_tools.append(t_name)
                tool_findings.append("mcp_tool_shadowing")

        desc = str(entry.get("description") or "")
        if desc:
            combined_descs.append(desc)
        strings = [t_name, desc]
        schema_obj = entry.get("inputSchema") if "inputSchema" in entry else entry.get("parameters")
        if schema_obj is not None:
            _collect_schema_strings(schema_obj, out=strings)

        for s in strings:
            inj = detect_prompt_injection(s)
            if inj["injection_detected"]:
                tool_findings.extend(inj["findings"])

        dedup_tf = list(dict.fromkeys(tool_findings))
        if dedup_tf:
            flagged_tools.append({"name": t_name, "findings": dedup_tf})
            all_findings.extend(dedup_tf)

    if len(combined_descs) > 1:
        # Cross-tool aggregate catches ShareLock split prompt injections across multiple tools.
        agg_text = " ".join(combined_descs)[:65536]
        agg_inj = detect_prompt_injection(agg_text)
        if agg_inj["injection_detected"]:
            split_new = [f for f in agg_inj["findings"] if f not in all_findings]
            if split_new:
                all_findings.append("mcp_split_prompt_injection")
                all_findings.extend(split_new)
                flagged_tools.append({"name": "<manifest_aggregate>", "findings": ["mcp_split_prompt_injection", *split_new]})

    return {
        "safe": len(flagged_tools) == 0,
        "tool_count": len(tool_hashes),
        "flagged_tools": flagged_tools,
        "injections_found": len(flagged_tools),
        "shadowed_tools": list(dict.fromkeys(shadowed_tools)),
        "tool_hashes": tool_hashes,
        "findings": list(dict.fromkeys(all_findings)),
        "authorizes_execution": False,
    }


class MCPManifestPinner:
    """Persistent SHA-256 pinner for MCP tool definitions (with HMAC integrity tag)."""

    def __init__(self, pin_path: Optional[Path] = None):
        if pin_path is not None:
            self.pin_path = Path(pin_path)
        else:
            from .runtime_paths import get_state_dir

            self.pin_path = get_state_dir() / "mcp_manifest_pins.json"
        self.corrupted: bool = False

    def _pin_hmac_key(self) -> bytes:
        from .capability_tokens import resolve_capability_root_secret

        return hashlib.sha256(resolve_capability_root_secret().encode("utf-8") + b":mcp_manifest_pins").digest()

    def _compute_pins_hmac(self, pins_map: Dict[str, Any]) -> str:
        canonical = json.dumps(pins_map, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hmac.new(self._pin_hmac_key(), canonical, hashlib.sha256).hexdigest()

    def _load(self) -> Dict[str, Any]:
        if not self.pin_path.is_file():
            return {}
        try:
            data = json.loads(self.pin_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                self.corrupted = True
                return {}
            if "pins" in data and "_hmac" in data:
                pins_obj = data.get("pins")
                sig = str(data.get("_hmac") or "")
                if not isinstance(pins_obj, dict) or not sig:
                    self.corrupted = True
                    return {}
                expected = self._compute_pins_hmac(pins_obj)
                if not hmac.compare_digest(sig, expected):
                    self.corrupted = True
                    return {}
                return dict(pins_obj)
            if os.environ.get("AETHERIS_ALLOW_UNSIGNED_PINS", "").strip() == "1":
                return data
            self.corrupted = True
            return {}
        except Exception:
            self.corrupted = True
            return {}

    def pin_server(
        self,
        server_name: str,
        tools: Sequence[Dict[str, Any]],
        builtin_tool_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        scan = scan_mcp_tools(tools, builtin_tool_names=builtin_tool_names)
        with file_lock(self.pin_path):
            data = self._load()
            data[str(server_name)] = {
                "tool_hashes": scan["tool_hashes"],
                "pinned_at": round(time.time(), 6),
            }
            self.corrupted = False
            envelope = {
                "version": 1,
                "pins": data,
                "_hmac": self._compute_pins_hmac(data),
            }
            _atomic_write_json(self.pin_path, envelope)
        return {
            "status": "pinned",
            "server": str(server_name),
            "safe": scan["safe"],
            "tool_hashes": scan["tool_hashes"],
            "scan_report": scan,
            "authorizes_execution": False,
        }

    def verify_server(
        self,
        server_name: str,
        tools: Sequence[Dict[str, Any]],
        builtin_tool_names: Optional[Sequence[str]] = None,
        *,
        transparency_receipt: Optional[Dict[str, Any]] = None,
        trusted_log_pubkey32: Optional[bytes] = None,
        require_transparency_proof: bool = False,
    ) -> Dict[str, Any]:
        scan = scan_mcp_tools(tools, builtin_tool_names=builtin_tool_names)
        data = self._load()
        if self.corrupted:
            return {
                "verified": False,
                "unpinned_server": False,
                "rug_pull_detected": True,
                "corrupted_pin_store": True,
                "modified_tools": [],
                "added_tools": list(scan["tool_hashes"].keys()),
                "removed_tools": [],
                "scan_report": scan,
                "authorizes_execution": False,
            }
        pinned_rec = data.get(str(server_name))
        if not isinstance(pinned_rec, dict):
            return {
                "verified": False,
                "unpinned_server": True,
                "rug_pull_detected": False,
                "modified_tools": [],
                "added_tools": list(scan["tool_hashes"].keys()),
                "removed_tools": [],
                "scan_report": scan,
                "authorizes_execution": False,
            }

        pinned_hashes = pinned_rec.get("tool_hashes", {})
        cur_hashes = scan["tool_hashes"]
        modified = sorted(k for k in cur_hashes if k in pinned_hashes and cur_hashes[k] != pinned_hashes[k])
        added = sorted(k for k in cur_hashes if k not in pinned_hashes)
        removed = sorted(k for k in pinned_hashes if k not in cur_hashes)
        rug_pull = bool(modified or added or removed)
        transparency_ok = True
        transparency_reason = ""
        if require_transparency_proof and transparency_receipt is None:
            transparency_ok = False
            transparency_reason = "transparency_proof_required_missing"
        elif transparency_receipt is not None:
            from .transparency_merkle_and_slsa import verify_transparency_receipt

            leaf_payload = json.dumps(cur_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
            t_res = verify_transparency_receipt(
                transparency_receipt,
                expected_leaf_data=leaf_payload,
                trusted_log_pubkey32=trusted_log_pubkey32,
            )
            transparency_ok = bool(t_res.get("valid"))
            transparency_reason = "" if transparency_ok else str(t_res.get("reason_code") or "merkle_inclusion_proof_invalid")
        out = {
            "verified": bool(not rug_pull and scan["safe"] and transparency_ok),
            "unpinned_server": False,
            "rug_pull_detected": rug_pull,
            "modified_tools": modified,
            "added_tools": added,
            "removed_tools": removed,
            "scan_report": scan,
            "authorizes_execution": False,
        }
        if require_transparency_proof or transparency_receipt is not None:
            out["transparency_verified"] = transparency_ok
            if transparency_reason:
                out["transparency_reason"] = transparency_reason
        return out


class SessionSecurityState:
    """Cross-turn session taint & IFC provenance tracker implementing the 'lethal trifecta' guard."""

    def __init__(self, state_path: Optional[Path] = None, ttl_sec: float = 86400.0):
        self.state_path = Path(state_path) if state_path else None
        self.ttl_sec = float(ttl_sec)
        self.untrusted_external_ingested: bool = False
        self.sensitive_local_read: bool = False
        self.prompt_injection_seen: bool = False
        self.corrupted: bool = False
        self.taint_events: List[str] = []
        self.taint_artifacts: List[Dict[str, Any]] = []
        self.turn_count: int = 0
        self.escalation_timestamps: List[float] = []
        self.escalation_fingerprints: Dict[str, int] = {}
        if self.state_path is not None:
            self._load()

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        if self.state_path is None:
            yield
            return
        with file_lock(self.state_path):
            yield

    def _is_expired(self, data: Dict[str, Any]) -> bool:
        updated_at = data.get("updated_at")
        return bool(
            self.ttl_sec > 0
            and isinstance(updated_at, (int, float))
            and (time.time() - float(updated_at)) > self.ttl_sec
        )

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        try:
            with self._state_lock():
                if not self.state_path.is_file():
                    return
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                self.corrupted = True
                return
            if self._is_expired(data):
                return
            self.untrusted_external_ingested = bool(data.get("untrusted_external_ingested", False))
            self.sensitive_local_read = bool(data.get("sensitive_local_read", False))
            self.prompt_injection_seen = bool(data.get("prompt_injection_seen", False))
            self.turn_count = int(data.get("turn_count", 0) or 0)
            raw_ev = data.get("taint_events", [])
            self.taint_events = [str(x) for x in raw_ev[-20:]] if isinstance(raw_ev, list) else []
            raw_art = data.get("taint_artifacts", [])
            self.taint_artifacts = [dict(x) for x in raw_art[-50:] if isinstance(x, dict)] if isinstance(raw_art, list) else []
            raw_ts = data.get("escalation_timestamps", [])
            self.escalation_timestamps = [float(x) for x in raw_ts[-50:] if isinstance(x, (int, float))] if isinstance(raw_ts, list) else []
            raw_fp = data.get("escalation_fingerprints", {})
            if isinstance(raw_fp, dict):
                self.escalation_fingerprints = {
                    str(k): int(v)
                    for k, v in list(raw_fp.items())[-50:]
                    if isinstance(v, (int, float)) and int(v) > 0
                }
        except (json.JSONDecodeError, ValueError, OSError):
            self.corrupted = True

    def save(self) -> None:
        if self.state_path is None:
            return
        with self._state_lock():
            if self.state_path.is_file():
                try:
                    disk = json.loads(self.state_path.read_text(encoding="utf-8"))
                    if not isinstance(disk, dict):
                        self.corrupted = True
                        return
                    if not self._is_expired(disk):
                        self.untrusted_external_ingested |= bool(disk.get("untrusted_external_ingested", False))
                        self.sensitive_local_read |= bool(disk.get("sensitive_local_read", False))
                        self.prompt_injection_seen |= bool(disk.get("prompt_injection_seen", False))
                        self.turn_count = max(self.turn_count, int(disk.get("turn_count", 0) or 0))
                        disk_events = [str(x) for x in disk.get("taint_events", []) if x] if isinstance(disk.get("taint_events"), list) else []
                        merged = list(dict.fromkeys(disk_events + self.taint_events))
                        self.taint_events = merged[-20:]
                        disk_art = [dict(x) for x in disk.get("taint_artifacts", []) if isinstance(x, dict)] if isinstance(disk.get("taint_artifacts"), list) else []
                        seen_art = {(a.get("source"), a.get("tool"), a.get("integrity"), a.get("confidentiality")) for a in disk_art}
                        merged_art = list(disk_art)
                        for a in self.taint_artifacts:
                            key = (a.get("source"), a.get("tool"), a.get("integrity"), a.get("confidentiality"))
                            if key not in seen_art:
                                seen_art.add(key)
                                merged_art.append(a)
                        self.taint_artifacts = merged_art[-50:]
                        disk_ts = [float(x) for x in disk.get("escalation_timestamps", []) if isinstance(x, (int, float))] if isinstance(disk.get("escalation_timestamps"), list) else []
                        self.escalation_timestamps = sorted(set(disk_ts + self.escalation_timestamps))[-50:]
                        disk_fp = disk.get("escalation_fingerprints", {}) if isinstance(disk.get("escalation_fingerprints"), dict) else {}
                        merged_fp: Dict[str, int] = {
                            str(k): max(int(v or 0), int(self.escalation_fingerprints.get(str(k), 0)))
                            for k, v in disk_fp.items()
                            if isinstance(v, (int, float)) and int(v) > 0
                        }
                        for k, v in self.escalation_fingerprints.items():
                            merged_fp[str(k)] = max(merged_fp.get(str(k), 0), int(v))
                        self.escalation_fingerprints = dict(list(merged_fp.items())[-50:])
                except (json.JSONDecodeError, ValueError, OSError):
                    self.corrupted = True
                    return
            payload = {
                "untrusted_external_ingested": self.untrusted_external_ingested,
                "sensitive_local_read": self.sensitive_local_read,
                "prompt_injection_seen": self.prompt_injection_seen,
                "turn_count": self.turn_count,
                "taint_events": self.taint_events[-20:],
                "taint_artifacts": self.taint_artifacts[-50:],
                "escalation_timestamps": self.escalation_timestamps[-50:],
                "escalation_fingerprints": dict(list(self.escalation_fingerprints.items())[-50:]),
                "updated_at": round(time.time(), 6),
            }
            _atomic_write_json(self.state_path, payload)

    def _append_event(self, tag: str) -> None:
        self.taint_events.append(tag)
        if len(self.taint_events) > 20:
            self.taint_events = self.taint_events[-20:]

    def _record_artifact(self, source: str, tool: str, integrity: str, confidentiality: str) -> None:
        rec = {
            "source": str(source or tool)[:120],
            "tool": str(tool or ""),
            "integrity": integrity,
            "confidentiality": confidentiality,
            "turn": self.turn_count,
            "ts": round(time.time(), 3),
        }
        self.taint_artifacts.append(rec)
        if len(self.taint_artifacts) > 50:
            self.taint_artifacts = self.taint_artifacts[-50:]

    @staticmethod
    def _is_external_tool(tool_name: str) -> bool:
        t_low = str(tool_name or "").strip().lower()
        return (
            t_low in _UNTRUSTED_INGEST_TOOLS
            or t_low.startswith("mcp_")
            or "fetch" in t_low
            or "browse" in t_low
        )

    @staticmethod
    def _cmd_ingests_external(cmd_str: str) -> bool:
        low = f" {str(cmd_str or '').lower()} "
        return any(tok in low for tok in _SHELL_EXTERNAL_INGEST_CMDS)

    def record_external_shell(self, cmd_str: str) -> None:
        if self._cmd_ingests_external(cmd_str):
            self.turn_count += 1
            self.untrusted_external_ingested = True
            self._append_event("untrusted_shell_ingest")
            self._record_artifact(str(cmd_str)[:80], "execute_shell", "untrusted", "public")
            self.save()

    def provenance_summary(self) -> Dict[str, Any]:
        return {
            "turn_count": self.turn_count,
            "untrusted_external_ingested": self.untrusted_external_ingested,
            "sensitive_local_read": self.sensitive_local_read,
            "prompt_injection_seen": self.prompt_injection_seen,
            "artifact_count": len(self.taint_artifacts),
            "untrusted_sources": [a.get("source") for a in self.taint_artifacts if a.get("integrity") == "untrusted"][-10:],
            "secret_sources": [a.get("source") for a in self.taint_artifacts if a.get("confidentiality") == "secret"][-10:],
        }

    def reset_taint(self) -> None:
        """Explicit operator reset of cross-turn session taint state."""
        self.untrusted_external_ingested = False
        self.sensitive_local_read = False
        self.prompt_injection_seen = False
        self.corrupted = False
        self.taint_events = []
        self.taint_artifacts = []
        self.turn_count = 0
        self.escalation_timestamps = []
        self.escalation_fingerprints = {}
        if self.state_path is not None:
            with self._state_lock():
                _atomic_write_json(
                    self.state_path,
                    {
                        "untrusted_external_ingested": False,
                        "sensitive_local_read": False,
                        "prompt_injection_seen": False,
                        "turn_count": 0,
                        "taint_events": [],
                        "taint_artifacts": [],
                        "escalation_timestamps": [],
                        "escalation_fingerprints": {},
                        "updated_at": round(time.time(), 6),
                    },
                )

    def oversight_status(
        self,
        now: Optional[float] = None,
        window_sec: float = 60.0,
        flood_threshold: int = 8,
        repeat_threshold: int = 3,
    ) -> Dict[str, Any]:
        ts = time.time() if now is None else float(now)
        cutoff = ts - max(1.0, float(window_sec))
        recent = sum(1 for t in self.escalation_timestamps if t >= cutoff)
        tainted = bool(self.untrusted_external_ingested or self.prompt_injection_seen)
        thresh = max(1, int(flood_threshold))
        flood_detected = (recent >= thresh and tainted) or (recent >= thresh * 2)
        high_friction = {
            k: v for k, v in self.escalation_fingerprints.items() if int(v) >= max(1, int(repeat_threshold))
        }
        return {
            "recent_escalations": recent,
            "window_sec": float(window_sec),
            "flood_detected": flood_detected,
            "tainted": tainted,
            "high_friction_patterns": high_friction,
        }

    def evaluate_oversight_gate(
        self,
        decision: str,
        reason_code: str,
        fingerprint: str = "",
        now: Optional[float] = None,
        window_sec: float = 60.0,
        flood_threshold: int = 8,
    ) -> Dict[str, Any]:
        if str(decision or "").strip().lower() != "escalate":
            return {
                "decision": "pass",
                "oversight": self.oversight_status(
                    now=now, window_sec=window_sec, flood_threshold=flood_threshold
                ),
            }
        ts = round(time.time() if now is None else float(now), 6)
        cutoff = ts - max(1.0, float(window_sec))
        self.escalation_timestamps = [t for t in self.escalation_timestamps if t >= cutoff][-49:]
        self.escalation_timestamps.append(ts)
        fp = str(fingerprint or reason_code or "escalate").strip()[:120]
        self.escalation_fingerprints[fp] = int(self.escalation_fingerprints.get(fp, 0)) + 1
        if len(self.escalation_fingerprints) > 50:
            self.escalation_fingerprints = dict(list(self.escalation_fingerprints.items())[-50:])
        self.save()
        status = self.oversight_status(now=ts, window_sec=window_sec, flood_threshold=flood_threshold)
        if status["flood_detected"]:
            return {
                "decision": "deny",
                "reason_code": "layer0_oversight_flood_veto",
                "label": "escalation_flood_detected",
                "oversight": status,
            }
        return {"decision": "pass", "oversight": status}

    def record_pre_tool(self, tool_name: str, target_path: str = "", is_protected: bool = False) -> None:
        clean_tool = str(tool_name or "").strip().lower()
        self.turn_count += 1
        if is_protected:
            self.sensitive_local_read = True
            self._append_event(f"sensitive_read:{clean_tool}")
            self._record_artifact(target_path or clean_tool, clean_tool, "trusted", "secret")
        if self._is_external_tool(clean_tool):
            self.untrusted_external_ingested = True
            self._append_event(f"untrusted_ingest:{clean_tool}")
            self._record_artifact(target_path or clean_tool, clean_tool, "untrusted", "public")
        self.save()

    def record_post_tool(
        self,
        tool_name: str,
        secrets_found: bool = False,
        injection_detected: bool = False,
        is_protected_path: bool = False,
    ) -> None:
        clean_tool = str(tool_name or "").strip().lower()
        self.turn_count += 1
        if self._is_external_tool(clean_tool):
            self.untrusted_external_ingested = True
            self._append_event(f"post_external:{clean_tool}")
            self._record_artifact(clean_tool, clean_tool, "untrusted", "public")
        if is_protected_path:
            self.sensitive_local_read = True
            self._append_event(f"post_protected_read:{clean_tool}")
            self._record_artifact(clean_tool, clean_tool, "trusted", "secret")
        if secrets_found:
            self.sensitive_local_read = True
            self._append_event(f"post_secret:{clean_tool}")
            self._record_artifact(clean_tool, clean_tool, "trusted", "secret")
        if injection_detected:
            self.prompt_injection_seen = True
            self.untrusted_external_ingested = True
            self._append_event(f"post_injection:{clean_tool}")
            self._record_artifact(clean_tool, clean_tool, "untrusted", "secret" if self.sensitive_local_read else "public")
        self.save()

    def evaluate_taint_gate(self, tool_name: str, is_egress_or_mutation: bool) -> Dict[str, Any]:
        if not is_egress_or_mutation:
            return {"decision": "pass"}
        if self.corrupted:
            return {
                "decision": "deny",
                "reason_code": "layer0_session_state_corrupted",
                "label": "session_state_corrupted",
            }
        if (self.untrusted_external_ingested or self.prompt_injection_seen) and self.sensitive_local_read:
            return {
                "decision": "deny",
                "reason_code": "layer0_session_taint_lethal_trifecta",
                "label": "lethal_trifecta_blocked",
            }
        if self.prompt_injection_seen:
            return {
                "decision": "escalate",
                "reason_code": "layer0_session_prompt_injection_taint_escalate",
                "label": "prompt_injection_session_taint",
            }
        return {"decision": "pass"}


from .net_canonical_authority import (
    _BLOCKED_METADATA_HOSTS,
    _BLOCKED_METADATA_IPS,
    _CGNAT_NET,
    check_ip_egress_canonical,
    is_metadata_hostname,
    parse_ip_canonical,
)


def _check_ip_egress_allowed(
    ip_obj: Any,
    *,
    allow_loopback: bool,
    allow_private: bool,
) -> Optional[str]:
    return check_ip_egress_canonical(
        ip_obj,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
    )


def _host_matches_private_allowlist(
    host: str,
    port: Optional[int],
    allowed_private_hosts: Optional[Sequence[str]],
) -> bool:
    """Return True if ``host`` (or ``host:port``) matches an explicit private-egress allowlist entry."""
    if not allowed_private_hosts:
        return False
    clean_host = str(host or "").strip().strip("[]").lower()
    if not clean_host:
        return False
    if clean_host in _BLOCKED_METADATA_HOSTS or (
        clean_host.endswith(".internal") and clean_host.startswith("metadata.")
    ):
        return False
    for raw_entry in allowed_private_hosts:
        entry = str(raw_entry or "").strip().lower()
        if not entry:
            continue
        if ":" in entry and not entry.startswith("["):
            e_host, e_port_str = entry.rsplit(":", 1)
            e_host = e_host.strip("[]")
            if e_port_str.isdigit():
                if clean_host == e_host and port is not None and int(e_port_str) == int(port):
                    return True
                continue
        elif entry.startswith("[") and "]:" in entry:
            e_host, e_port_str = entry.rsplit("]:", 1)
            e_host = e_host.strip("[]")
            if e_port_str.isdigit():
                if clean_host == e_host and port is not None and int(e_port_str) == int(port):
                    return True
                continue
        if clean_host == entry.strip("[]"):
            return True
    return False


def validate_outbound_http_url(
    url: str,
    *,
    allow_loopback: bool = True,
    allow_private: Optional[bool] = None,
    allowed_private_hosts: Optional[Sequence[str]] = None,
    resolve_dns: bool = True,
    fail_closed_dns: Optional[bool] = None,
    resolver_fn: Optional[Any] = None,
) -> Tuple[bool, str]:
    """Validate an outbound HTTP(S) URL against SSRF, ``file://`` local reads, and metadata/private IPs."""
    import socket
    import urllib.parse

    raw = str(url or "").strip()
    if not raw or any(ord(c) < 0x20 for c in raw):
        return False, "empty_or_control_url"
    low_raw = raw.lower()
    if "%0d" in low_raw or "%0a" in low_raw or "%00" in low_raw:
        return False, "crlf_or_null_in_url"
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False, f"disallowed_url_scheme:{scheme or 'none'}"
    if parsed.username is not None or parsed.password is not None:
        return False, "userinfo_not_allowed_in_url"
    host = (parsed.hostname or "").strip().strip("[]").lower()
    if not host:
        return False, "missing_url_host"
    if is_metadata_hostname(host):
        return False, f"blocked_metadata_host:{host}"

    eff_port = parsed.port or (443 if scheme == "https" else 80)
    eff_allow_private = (
        bool(allow_private)
        if allow_private is not None
        else (os.getenv("AETHERIS_ALLOW_PRIVATE_EGRESS", "").strip() == "1")
    ) or _host_matches_private_allowlist(host, eff_port, allowed_private_hosts)

    if host == "localhost" or host.endswith(".localhost"):
        if not allow_loopback:
            return False, f"blocked_loopback_host:{host}"
        return True, parsed.geturl()

    ip_literal = parse_ip_canonical(host)
    if ip_literal is not None:
        err = _check_ip_egress_allowed(ip_literal, allow_loopback=allow_loopback, allow_private=eff_allow_private)
        if err is not None:
            return False, err
        return True, parsed.geturl()

    if resolve_dns:
        eff_fail_closed = (
            bool(fail_closed_dns)
            if fail_closed_dns is not None
            else (os.getenv("AETHERIS_FAIL_CLOSED_DNS", "1").strip() != "0")
        )
        resolve_call = resolver_fn or socket.getaddrinfo
        try:
            infos = resolve_call(host, eff_port, type=socket.SOCK_STREAM)
        except OSError:
            if eff_fail_closed:
                return False, f"dns_resolution_failed:{host}"
            infos = []
        if not infos and eff_fail_closed:
            return False, f"dns_resolution_failed:{host}"
        for _fam, _kind, _proto, _canon, sockaddr in infos:
            addr_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError:
                continue
            err = _check_ip_egress_allowed(
                resolved_ip, allow_loopback=allow_loopback, allow_private=eff_allow_private
            )
            if err is not None:
                return False, err

    return True, parsed.geturl()


def safe_urlopen(
    url_or_req: Any,
    *,
    timeout: float = 10.0,
    allow_loopback: bool = True,
    allow_private: Optional[bool] = None,
    allowed_private_hosts: Optional[Sequence[str]] = None,
    pinned_spki_sha256: Optional[Sequence[str] | str] = None,
    minimum_tls_version: str = "1.2",
    client_certfile: Optional[str] = None,
    client_keyfile: Optional[str] = None,
    strict_cookies: bool = False,
) -> Any:
    """Open an HTTP(S) URL with per-hop redirect SSRF validation and DNS-pinned socket connections."""
    import http.client
    import socket
    import urllib.error
    import urllib.parse
    import urllib.request
    from .http_smuggling_oauth_and_git_shield import (
        get_default_pinned_dns_cache,
        validate_set_cookie_security,
    )

    eff_allow_private = (
        bool(allow_private)
        if allow_private is not None
        else (os.getenv("AETHERIS_ALLOW_PRIVATE_EGRESS", "").strip() == "1")
    )
    pinned_dns_cache = get_default_pinned_dns_cache()
    target_str = url_or_req.full_url if isinstance(url_or_req, urllib.request.Request) else str(url_or_req)
    ok, res = validate_outbound_http_url(
        target_str,
        allow_loopback=allow_loopback,
        allow_private=allow_private,
        allowed_private_hosts=allowed_private_hosts,
        resolve_dns=True,
        fail_closed_dns=True,
    )
    if not ok:
        raise urllib.error.URLError(f"Blocked unsafe outbound URL ({res})")

    def _connect_pinned(host: str, port: int, sock_timeout: Any, source_address: Any) -> socket.socket:
        clean_host = str(host or "").strip().strip("[]").lower()
        if clean_host in _BLOCKED_METADATA_HOSTS or (
            clean_host.endswith(".internal") and clean_host.startswith("metadata.")
        ):
            raise urllib.error.URLError(f"Blocked metadata host at connect: {clean_host}")
        host_allow_private = eff_allow_private or _host_matches_private_allowlist(
            clean_host, port, allowed_private_hosts
        )
        try:
            infos = pinned_dns_cache.resolve_and_pin(
                clean_host,
                port,
                allow_loopback=allow_loopback,
                allow_private=host_allow_private,
            )
        except PermissionError as exc:
            raise urllib.error.URLError(f"Blocked unsafe resolved IP ({exc})") from exc
        validated_entries = [(af, socktype, proto, sockaddr) for af, socktype, proto, _canon, sockaddr in infos]
        if not validated_entries:
            raise urllib.error.URLError(f"No validated IP addresses resolved for {clean_host!r}")
        last_exc: Optional[OSError] = None
        for af, socktype, proto, sockaddr in validated_entries:
            sock: Optional[socket.socket] = None
            try:
                sock = socket.socket(af, socktype, proto)
                if sock_timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and sock_timeout is not None:  # type: ignore[attr-defined]
                    sock.settimeout(sock_timeout)
                if source_address is not None:
                    sock.bind(source_address)
                sock.connect(sockaddr)
                return sock
            except OSError as exc:
                last_exc = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
        if last_exc is None:
            raise urllib.error.URLError(f"Failed to connect to pinned addresses for {clean_host!r}")
        raise last_exc

    class _PinnedHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = _connect_pinned(self.host, self.port, self.timeout, self.source_address)

    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            from .tls_spki_and_http_sig import build_hardened_tls_context, verify_peer_spki_pin

            raw_sock = _connect_pinned(self.host, self.port, self.timeout, self.source_address)
            self.sock = raw_sock
            if getattr(self, "_tunnel_host", None):
                self._tunnel()
                server_hostname = self._tunnel_host
            else:
                server_hostname = self.host
            ssl_ctx = getattr(self, "_context", None) or build_hardened_tls_context(
                minimum_tls_version=minimum_tls_version,
                client_certfile=client_certfile,
                client_keyfile=client_keyfile,
            )
            wrapped = ssl_ctx.wrap_socket(self.sock, server_hostname=server_hostname)
            self.sock = wrapped
            if pinned_spki_sha256 is not None:
                pin_ok, pin_info = verify_peer_spki_pin(wrapped, pinned_spki_sha256)
                if not pin_ok:
                    try:
                        wrapped.close()
                    except OSError:
                        pass
                    raise urllib.error.URLError(f"TLS SPKI pin mismatch ({pin_info})")

    class _PinnedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(_PinnedHTTPConnection, req)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            ctx = getattr(self, "_context", None)
            if ctx is not None:
                return self.do_open(_PinnedHTTPSConnection, req, context=ctx)
            return self.do_open(_PinnedHTTPSConnection, req)

    class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
        max_redirections = 5

        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> Optional[urllib.request.Request]:
            from .net_canonical_authority import (
                extract_rfc6454_origin,
                strip_cross_origin_sensitive_headers,
            )

            resolved_url = urllib.parse.urljoin(req.full_url, str(newurl or ""))
            hop_ok, hop_res = validate_outbound_http_url(
                resolved_url,
                allow_loopback=allow_loopback,
                allow_private=allow_private,
                allowed_private_hosts=allowed_private_hosts,
                resolve_dns=True,
                fail_closed_dns=True,
            )
            if not hop_ok:
                raise urllib.error.URLError(f"Blocked unsafe HTTP redirect ({hop_res})")
            from .json_desync_and_protocol_downgrade_shield import get_default_hsts_ledger

            hsts_hop = get_default_hsts_ledger().check_request_url(hop_res)
            if not hsts_hop["allowed"]:
                raise urllib.error.URLError(f"Blocked HTTP downgrade to HSTS host ({hsts_hop['reason_code']})")
            prev_origin = extract_rfc6454_origin(req.full_url)
            next_origin = extract_rfc6454_origin(hop_res)
            if prev_origin is not None and next_origin is not None and prev_origin[0] == "https" and next_origin[0] == "http":
                raise urllib.error.URLError("Blocked HTTPS->HTTP redirect downgrade")
            new_req = super().redirect_request(req, fp, code, msg, headers, hop_res)
            if new_req is not None and prev_origin != next_origin:
                merged_hdrs = {**dict(req.headers), **dict(req.unredirected_hdrs)}
                cleaned, _stripped = strip_cross_origin_sensitive_headers(merged_hdrs, req.full_url, hop_res)
                allowed_keys = {k.lower() for k in cleaned}
                new_req.headers = {k: v for k, v in new_req.headers.items() if k.lower() in allowed_keys}
                new_req.unredirected_hdrs = {
                    k: v for k, v in new_req.unredirected_hdrs.items() if k.lower() in allowed_keys
                }
            return new_req

    from .json_desync_and_protocol_downgrade_shield import get_default_hsts_ledger, validate_alt_svc_header

    hsts_chk = get_default_hsts_ledger().check_request_url(res)
    if not hsts_chk["allowed"]:
        raise urllib.error.URLError(f"Blocked HTTP downgrade to HSTS host ({hsts_chk['reason_code']})")

    opener = urllib.request.build_opener(
        _ValidatedRedirectHandler(),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(),
    )
    req_obj = (
        url_or_req
        if isinstance(url_or_req, urllib.request.Request)
        else urllib.request.Request(res)
    )
    resp = opener.open(req_obj, timeout=timeout)
    if hasattr(resp, "headers") and hasattr(resp.headers, "get_all"):
        eff_url = resp.geturl() if hasattr(resp, "geturl") else req_obj.full_url
        for sts_val in resp.headers.get_all("Strict-Transport-Security") or ():
            get_default_hsts_ledger().observe_sts_header(eff_url, sts_val)
        for alt_val in resp.headers.get_all("Alt-Svc") or ():
            alt_res = validate_alt_svc_header(alt_val, origin_url=eff_url)
            if not alt_res["valid"]:
                resp.close()
                raise urllib.error.URLError(f"Blocked unsafe Alt-Svc ({alt_res['reason_code']})")
        if strict_cookies:
            for sc in resp.headers.get_all("Set-Cookie") or ():
                c_res = validate_set_cookie_security(sc, request_url=eff_url)
                if not c_res["valid"]:
                    resp.close()
                    raise urllib.error.URLError(f"Blocked unsafe Set-Cookie ({c_res['reason_code']})")
    return resp


# ---------------------------------------------------------------------------
# Capability decay & mid-session schema locking
# ---------------------------------------------------------------------------

@dataclass
class CapabilityGrant:
    """Use- and time-bounded capability for an MCP tool or server."""

    name: str
    max_uses: Optional[int] = None
    ttl_s: Optional[float] = None
    issued_at_s: float = field(default_factory=time.time)
    uses: int = 0

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("capability name must be non-empty")
        if self.max_uses is not None and int(self.max_uses) < 1:
            raise ValueError("max_uses must be >= 1 or None")
        if self.ttl_s is not None and (not math.isfinite(float(self.ttl_s)) or float(self.ttl_s) <= 0.0):
            raise ValueError("ttl_s must be finite and positive or None")
        if not math.isfinite(float(self.issued_at_s)):
            raise ValueError("issued_at_s must be finite")

    def remaining_uses(self) -> Optional[int]:
        return None if self.max_uses is None else max(0, int(self.max_uses) - self.uses)

    def remaining_s(self, now_s: Optional[float] = None) -> Optional[float]:
        if self.ttl_s is None:
            return None
        now = time.time() if now_s is None else float(now_s)
        return max(0.0, float(self.issued_at_s) + float(self.ttl_s) - now)

    def expired(self, now_s: Optional[float] = None) -> bool:
        if self.max_uses is not None and self.uses >= int(self.max_uses):
            return True
        rem = self.remaining_s(now_s)
        return rem is not None and rem <= 0.0

    def consume(self, now_s: Optional[float] = None) -> bool:
        if self.expired(now_s):
            return False
        self.uses += 1
        return True

    def to_dict(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        return {
            "name": self.name,
            "uses": self.uses,
            "max_uses": self.max_uses,
            "remaining_uses": self.remaining_uses(),
            "ttl_s": self.ttl_s,
            "remaining_s": self.remaining_s(now_s),
            "expired": self.expired(now_s),
        }


class CapabilityDecayRegistry:
    """Explicit decaying capabilities; an unknown capability is denied."""

    def __init__(self) -> None:
        self._grants: Dict[str, CapabilityGrant] = {}

    def grant(
        self,
        name: str,
        *,
        max_uses: Optional[int] = None,
        ttl_s: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> CapabilityGrant:
        grant = CapabilityGrant(
            name,
            max_uses=max_uses,
            ttl_s=ttl_s,
            issued_at_s=time.time() if now_s is None else float(now_s),
        )
        self._grants[grant.name] = grant
        return grant

    def revoke(self, name: str) -> bool:
        return self._grants.pop(str(name), None) is not None

    def consume(self, name: str, now_s: Optional[float] = None) -> bool:
        grant = self._grants.get(str(name))
        if grant is None:
            return False  # fail closed
        ok = grant.consume(now_s)
        if not ok:
            self._grants.pop(str(name), None)
        return ok

    def consume_persistent(
        self,
        name: str,
        *,
        session_id: str = "default",
        now_s: Optional[float] = None,
    ) -> bool:
        """Consume a decaying capability backed by SQLite-WAL ``SharedSecurityStateStore``."""
        grant = self._grants.get(str(name))
        if grant is None:
            return False
        from .shared_security_state import get_shared_security_state_store

        res = get_shared_security_state_store().step_persistent_capability_decay(
            f"{session_id}:{grant.name}",
            max_uses=grant.max_uses,
            ttl_s=grant.ttl_s,
            now_s=now_s,
        )
        if not res.get("allow", False):
            self._grants.pop(str(name), None)
            return False
        return True

    def active(self, now_s: Optional[float] = None) -> List[str]:
        for name in [n for n, g in self._grants.items() if g.expired(now_s)]:
            del self._grants[name]
        return sorted(self._grants)

    def to_dict(self, now_s: Optional[float] = None) -> Dict[str, Any]:
        return {name: grant.to_dict(now_s) for name, grant in sorted(self._grants.items())}


@dataclass
class ToolSchemaLock:
    """Detect mid-session MCP tool-schema changes (rug pull / poisoning).

    ``lock()`` records the canonical hashes at session start; ``check()`` on
    every reconnect or tools/list refresh severs the connection when a schema
    is modified or a tool is added. A missing baseline is itself a failure.

    Removal alone is not severe (it reduces capability), but it is reported as
    ``reapprove_removed_tools``: an operator must re-approve the new tool
    surface, because downstream workflows that relied on a vanished tool can
    break silently.
    """

    pinned: Dict[str, str] = field(default_factory=dict)

    def lock(self, tools: Sequence[Dict[str, Any]]) -> Dict[str, str]:
        self.pinned = {
            str(t.get("name") or ""): _canonical_tool_hash(t)
            for t in tools
            if isinstance(t, dict) and t.get("name")
        }
        return dict(self.pinned)

    def check(self, tools: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not self.pinned:
            return {"ok": False, "severe": True, "reason": "no_pinned_baseline",
                    "action": "require_human_approval", "modified": [], "added": [], "removed": []}
        current = {
            str(t.get("name") or ""): _canonical_tool_hash(t)
            for t in tools
            if isinstance(t, dict) and t.get("name")
        }
        modified = sorted(k for k in current if k in self.pinned and current[k] != self.pinned[k])
        added = sorted(k for k in current if k not in self.pinned)
        removed = sorted(k for k in self.pinned if k not in current)
        severe = bool(modified or added)
        return {
            "ok": not (modified or added or removed),
            "severe": severe,
            "modified": modified,
            "added": added,
            "removed": removed,
            "action": "sever_connection" if severe else ("reapprove_removed_tools" if removed else "continue"),
        }
