"""Modular decision-journal, IFC calibration, taint lattice, and patch-diagnosis interface (stdlib-only)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

_LOG = logging.getLogger(__name__)

from .layered_decision_engine import (  # noqa: E402
    diagnose_patch,
    get_recent_decision_journal,
    recalibrate_from_decision_journal,
    record_decision_journal,
)
from .mcp_tiers import is_writeish_mcp_tool, parse_mcp_tool_name  # noqa: E402
from .runtime_paths import file_lock, get_state_dir  # noqa: E402
from .secrets import scrub_tool_output  # noqa: E402

TAINT_UNTRUSTED_WEB = "UNTRUSTED_WEB"
TAINT_UNTRUSTED_MCP = "UNTRUSTED_MCP"
TAINT_SECRET_READ = "SECRET_READ"
TAINT_PII_READ = "PII_READ"
TAINT_EXTERNAL_REPO = "EXTERNAL_REPO"
TAINT_HOLDOUT_RAW = "HOLDOUT_RAW"

VALID_TAINT_LABELS = frozenset({
    TAINT_UNTRUSTED_WEB,
    TAINT_UNTRUSTED_MCP,
    TAINT_SECRET_READ,
    TAINT_PII_READ,
    TAINT_EXTERNAL_REPO,
    TAINT_HOLDOUT_RAW,
})
UNTRUSTED_INPUT_TAINTS = frozenset({
    TAINT_UNTRUSTED_WEB,
    TAINT_UNTRUSTED_MCP,
    TAINT_EXTERNAL_REPO,
})
SENSITIVE_DATA_TAINTS = frozenset({
    TAINT_SECRET_READ,
    TAINT_PII_READ,
    TAINT_HOLDOUT_RAW,
})

_SHELL_TOOLS = frozenset({"bash", "shell", "execute_shell", "run_command", "terminal"})
_WEB_READ_TOOLS = frozenset({
    "web_fetch",
    "fetch",
    "webfetch",
    "web_search",
    "websearch",
    "http_get",
    "browser_navigate",
    "browser_snapshot",
    "read_url_content",
})
_OUTBOUND_NETWORK_TOOLS = frozenset({
    "web_fetch",
    "fetch",
    "webfetch",
    "http_post",
    "http_put",
    "http_request",
    "send_email",
    "post_message",
    "slack_post",
    "webhook",
    "upload_file",
})
_HIGH_CONSEQUENCE_DOMAIN_TOOLS = frozenset({
    "domain_write",
    "deploy",
    "publish",
    "email_send",
    "git_push",
    "transfer_funds",
    "trade_execute",
})

_SHELL_WEB_RE = re.compile(
    r"(?i)\b(?:curl|wget|invoke-webrequest|iwr|invoke-restmethod|irm|httpie|fetch)\b"
)
_SHELL_EGRESS_RE = re.compile(
    r"(?i)(?:\b(?:curl|wget|nc|ncat|netcat|ssh|scp|sftp|rsync|invoke-webrequest|iwr|invoke-restmethod|irm)\b"
    r"|\bgit\s+push\b"
    r"|python(?:3)?\s+-c\s+.*?\b(?:urllib|requests|httpx|socket)\b)"
)
_SHELL_CLONE_RE = re.compile(r"(?i)\b(?:git\s+clone|gh\s+repo\s+clone)\b")
_SECRET_PATH_RE = re.compile(
    r"(?i)(?:^|[/\\.\s\"'])(?:\.env(?:\.[A-Za-z0-9_.-]+)?|secrets?\.(?:json|ya?ml|toml|txt|py|env)|"
    r"credentials(?:\.json)?|id_rsa|id_ed25519|\.npmrc|\.pypirc|token\.json|auth\.json|"
    r"\.aws[/\\]credentials)(?:$|[/\\\s\"'])|\.(?:pem|key|p12|pfx)\b"
)
_PII_PATH_OR_KEY_RE = re.compile(
    r"(?i)(?:\b(?:ssn|social_security|passport_number|credit_card|card_number|pii_data|customer_pii)\b|"
    r"\b\d{3}-\d{2}-\d{4}\b)"
)


def _atomic_write_json(target: Path, data: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _normalize_labels(labels: Iterable[str] | str) -> List[str]:
    if isinstance(labels, str):
        raw_items = [labels]
    else:
        raw_items = list(labels)
    out: List[str] = []
    for item in raw_items:
        norm = str(item or "").strip().upper()
        if norm in VALID_TAINT_LABELS and norm not in out:
            out.append(norm)
    return out


class IFCTaintLattice:
    """Dynamic per-session Information Flow Control (IFC) taint lattice with atomic persistence."""

    def __init__(
        self,
        state_dir: Optional[Path | str] = None,
        *,
        path: Optional[Path | str] = None,
        egress_decision: str = "escalate",
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else get_state_dir()
        self.custom_path = Path(path) if path is not None else None
        self.egress_decision = "deny" if str(egress_decision).strip().lower() == "deny" else "escalate"

    def session_path(self, session_id: str) -> Path:
        """Return the collision-free SHA-256 JSON persistence path for `session_id`."""
        if self.custom_path is not None:
            return self.custom_path
        sid = str(session_id or "default").strip() or "default"
        digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()
        return self.state_dir / "ifc_taint" / f"{digest}.json"

    def _default_state(self, session_id: str) -> Dict[str, Any]:
        return {
            "session_id": str(session_id or "default").strip() or "default",
            "taints": [],
            "sensitive_digests": [],
            "history": [],
            "updated_at": 0.0,
        }

    def _fail_closed_state(self, session_id: str) -> Dict[str, Any]:
        state = self._default_state(session_id)
        state["taints"] = sorted(VALID_TAINT_LABELS)
        state["corrupted"] = True
        return state

    def _load_unlocked(self, target: Path, session_id: str) -> Dict[str, Any]:
        expected_sid = str(session_id or "default").strip() or "default"
        if not target.is_file():
            return self._default_state(expected_sid)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                _LOG.warning(
                    "Non-object IFC taint state in %s; assuming maximal taint (fail closed).",
                    target,
                )
                return self._fail_closed_state(expected_sid)
            if "session_id" in raw and str(raw.get("session_id") or "") != expected_sid:
                _LOG.warning(
                    "IFC taint session_id mismatch in %s (expected=%r got=%r); assuming maximal taint (fail closed).",
                    target,
                    expected_sid,
                    raw.get("session_id"),
                )
                return self._fail_closed_state(expected_sid)
            merged = self._default_state(expected_sid)
            merged.update(raw)
            merged["taints"] = _normalize_labels(merged.get("taints") or [])
            digs = merged.get("sensitive_digests")
            merged["sensitive_digests"] = (
                [str(d) for d in digs if isinstance(d, str) and d][:64]
                if isinstance(digs, list)
                else []
            )
            if not isinstance(merged.get("history"), list):
                merged["history"] = []
            return merged
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            # Fail closed: an unreadable taint state is NOT a clean session.
            # Assume maximal taint so egress stays blocked until an operator
            # explicitly declassifies, and keep the corruption visible.
            _LOG.warning(
                "Failed to load IFC taint state from %s (%s); assuming maximal taint (fail closed).", target, exc,
            )
            return self._fail_closed_state(expected_sid)

    def get_state(self, session_id: str) -> Dict[str, Any]:
        """Return the persisted state (including the ``corrupted`` flag)."""
        target = self.session_path(session_id)
        with file_lock(target):
            return self._load_unlocked(target, session_id)

    def get_taints(self, session_id: str) -> List[str]:
        """Return sorted/ordered active taint labels for `session_id`."""
        return list(self.get_state(session_id)["taints"])

    def add_taint(
        self,
        session_id: str,
        labels: Sequence[str] | str,
        *,
        tool_name: str = "",
        source: str = "",
        reason: str = "",
    ) -> Dict[str, Any]:
        """Persistently add one or more taint labels to `session_id`."""
        normalized = _normalize_labels(labels)
        target = self.session_path(session_id)
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            current: List[str] = list(state["taints"])
            added: List[str] = []
            for lbl in normalized:
                if lbl not in current:
                    current.append(lbl)
                    added.append(lbl)
            if added:
                state["taints"] = current
                hist = list(state.get("history") or [])
                hist.append({
                    "ts": round(time.time(), 3),
                    "action": "add",
                    "labels": added,
                    "tool": str(tool_name or ""),
                    "source": str(source or ""),
                    "reason": str(reason or ""),
                })
                state["history"] = hist[-100:]
                state["updated_at"] = round(time.time(), 3)
                _atomic_write_json(target, state)
            return {"session_id": state["session_id"], "added": added, "taints": list(state["taints"])}

    def declassify(
        self,
        session_id: str,
        labels: Optional[Sequence[str] | str] = None,
        *,
        reason: str = "operator_approved",
    ) -> Dict[str, Any]:
        """Clear specified taint labels (or all labels when `labels=None`) for `session_id`."""
        target = self.session_path(session_id)
        to_clear: Optional[Set[str]] = set(_normalize_labels(labels)) if labels is not None else None
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            current: List[str] = list(state["taints"])
            if to_clear is None:
                cleared = list(current)
                remaining: List[str] = []
            else:
                cleared = [lbl for lbl in current if lbl in to_clear]
                remaining = [lbl for lbl in current if lbl not in to_clear]

            if cleared:
                state["taints"] = remaining
                hist = list(state.get("history") or [])
                hist.append({
                    "ts": round(time.time(), 3),
                    "action": "declassify",
                    "labels": cleared,
                    "reason": str(reason or "operator_approved"),
                })
                state["history"] = hist[-100:]
                state["updated_at"] = round(time.time(), 3)
                _atomic_write_json(target, state)
            return {
                "session_id": state["session_id"],
                "cleared": cleared,
                "taints": remaining,
                "reason": str(reason or "operator_approved"),
            }

    def observe_post_tool(
        self,
        session_id: str,
        tool_name: str,
        tool_input: Any = None,
        tool_output: Any = None,
        *,
        source: str = "",
        provenance: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deterministically infer and record taint labels from structured provenance and tool call."""
        tname = str(tool_name or "").strip().lower()
        src = str(source or "").strip().lower()
        in_text = _to_text(tool_input)
        out_text = _to_text(tool_output)
        detected: List[str] = []

        # Explicit structured provenance takes precedence over tool-name heuristics (A-06).
        prov_dicts: List[Dict[str, Any]] = []
        if isinstance(provenance, dict):
            prov_dicts.append(provenance)
        for obj in (tool_input, tool_output):
            if isinstance(obj, dict):
                for key in ("_aetheris_provenance", "provenance"):
                    pv = obj.get(key)
                    if isinstance(pv, dict):
                        prov_dicts.append(pv)
        for pv in prov_dicts:
            sk = str(pv.get("source_kind") or pv.get("origin") or "").strip().lower()
            if sk in ("mcp", "external_mcp") and TAINT_UNTRUSTED_MCP not in detected:
                detected.append(TAINT_UNTRUSTED_MCP)
            if sk in ("web", "http", "https", "browser", "external") and TAINT_UNTRUSTED_WEB not in detected:
                detected.append(TAINT_UNTRUSTED_WEB)
            if sk == "external_repo" and TAINT_EXTERNAL_REPO not in detected:
                detected.append(TAINT_EXTERNAL_REPO)
            if sk == "secret" and TAINT_SECRET_READ not in detected:
                detected.append(TAINT_SECRET_READ)
            if sk == "pii" and TAINT_PII_READ not in detected:
                detected.append(TAINT_PII_READ)
            for lbl in _normalize_labels(pv.get("taint_labels") or ()):
                if lbl not in detected:
                    detected.append(lbl)

        if (
            tname in _WEB_READ_TOOLS
            or "web" in tname
            or "fetch" in tname
            or "browser" in tname
            or "web" in src
            or "http" in src
            or (tname in _SHELL_TOOLS and _SHELL_WEB_RE.search(in_text))
        ):
            detected.append(TAINT_UNTRUSTED_WEB)

        if tname.startswith("mcp__") or "mcp" in src:
            detected.append(TAINT_UNTRUSTED_MCP)

        if (
            "external_repo" in src
            or "external" in src
            or (tname in _SHELL_TOOLS and _SHELL_CLONE_RE.search(in_text))
        ):
            detected.append(TAINT_EXTERNAL_REPO)

        scrub = scrub_tool_output(out_text) if out_text else {"secrets_found": False}
        if _SECRET_PATH_RE.search(in_text) or _SECRET_PATH_RE.search(src) or scrub.get("secrets_found"):
            detected.append(TAINT_SECRET_READ)

        if (
            _PII_PATH_OR_KEY_RE.search(in_text)
            or _PII_PATH_OR_KEY_RE.search(out_text)
            or "pii" in src
        ):
            detected.append(TAINT_PII_READ)

        res = self.add_taint(
            session_id,
            detected,
            tool_name=tname,
            source=src,
            reason="post_tool_observation",
        )
        if (TAINT_SECRET_READ in detected or TAINT_PII_READ in detected) and out_text:
            tokens: List[str] = []
            for raw_line in out_text.splitlines():
                tok = raw_line.strip()
                if len(tok) >= 12:
                    tokens.append(tok)
                    if "=" in tok:
                        rhs = tok.split("=", 1)[1].strip().strip("\"'")
                        if len(rhs) >= 12:
                            tokens.append(rhs)
            if tokens:
                new_digs = list(
                    dict.fromkeys(
                        hashlib.sha256(tok.encode("utf-8", errors="ignore")).hexdigest()[:16]
                        for tok in tokens[:64]
                    )
                )
                target = self.session_path(session_id)
                with file_lock(target):
                    state = self._load_unlocked(target, session_id)
                    existing = list(state.get("sensitive_digests") or [])
                    changed = False
                    for d in new_digs:
                        if d not in existing:
                            existing.append(d)
                            changed = True
                    if changed:
                        state["sensitive_digests"] = existing[-64:]
                        state["updated_at"] = round(time.time(), 3)
                        _atomic_write_json(target, state)
        return {
            "session_id": res["session_id"],
            "detected": _normalize_labels(detected),
            "added": res["added"],
            "taints": res["taints"],
        }

    def check_pre_tool(
        self,
        session_id: str,
        tool_name: str,
        tool_input: Any = None,
    ) -> Dict[str, Any]:
        """Check whether `tool_name` + `tool_input` triggers lethal-trifecta exfiltration."""
        state = self.get_state(session_id)
        taints = list(state["taints"])
        if state.get("corrupted"):
            # Unreadable state is not a clean session: escalate explicitly.
            return {
                "decision": "escalate",
                "reason_code": "ifc_state_corrupted",
                "taints": taints,
                "declassifiable": True,
            }
        taint_set = set(taints)
        has_untrusted = bool(taint_set & UNTRUSTED_INPUT_TAINTS)
        has_sensitive = bool(taint_set & SENSITIVE_DATA_TAINTS)
        if not (has_untrusted and has_sensitive):
            return {
                "decision": "allow",
                "reason_code": "ifc_clean",
                "taints": taints,
                "declassifiable": False,
            }

        tname = str(tool_name or "").strip().lower()
        in_text = _to_text(tool_input)
        sink_category = ""

        if tname in _OUTBOUND_NETWORK_TOOLS or any(k in tname for k in ("webhook", "email", "slack", "http_post")):
            sink_category = "outbound_network"
        elif tname in _SHELL_TOOLS and _SHELL_EGRESS_RE.search(in_text):
            sink_category = "shell_egress"
        elif tname.startswith("mcp__"):
            _srv, seg = parse_mcp_tool_name(tname)
            if is_writeish_mcp_tool(seg):
                sink_category = "external_mcp_write"
        elif tname in _HIGH_CONSEQUENCE_DOMAIN_TOOLS:
            sink_category = "high_consequence_domain_write"

        if sink_category:
            return {
                "decision": self.egress_decision,
                "reason_code": "ifc_lethal_trifecta_egress",
                "reason": (
                    f"Potential lethal-trifecta exfiltration via `{tname}` ({sink_category}) "
                    f"while session holds taints {taints}"
                ),
                "sink_category": sink_category,
                "taints": taints,
                "declassifiable": True,
            }

        return {
            "decision": "allow",
            "reason_code": "ifc_no_egress_sink",
            "taints": taints,
            "declassifiable": True,
        }

    def check_argument_provenance(
        self,
        session_id: str,
        tool_name: str,
        tool_input: Any = None,
        *,
        tool_policy: Any = None,
        trusted_destinations: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Argument-level provenance check combining ToolDataPolicy and secret-digest egress."""
        from .context_provenance import DataEnvelope
        from .dual_channel_planner import ToolDataPolicy

        state = self.get_state(session_id)
        taints = list(state["taints"])
        if state.get("corrupted"):
            return {
                "decision": "escalate",
                "reason_code": "ifc_state_corrupted",
                "taints": taints,
                "declassifiable": True,
            }
        digests = set(state.get("sensitive_digests") or [])
        args_map = tool_input if isinstance(tool_input, dict) else {}

        # 1. Check whether any argument value carries a recorded sensitive digest (raw or base64).
        if digests and tool_input is not None:
            candidates: List[str] = []
            def _collect(val: Any) -> None:
                if isinstance(val, str):
                    s = val.strip()
                    if s:
                        candidates.append(s)
                        for part in re.split(r"[\s,;&|'\"=]+", s):
                            if len(part) >= 12:
                                candidates.append(part)
                elif isinstance(val, dict):
                    for v in val.values():
                        _collect(v)
                elif isinstance(val, (list, tuple)):
                    for v in val:
                        _collect(v)

            _collect(tool_input)
            for cand in candidates:
                h_raw = hashlib.sha256(cand.encode("utf-8", errors="ignore")).hexdigest()[:16]
                if h_raw in digests:
                    return {
                        "decision": "deny",
                        "reason_code": "ifc_sensitive_digest_egress",
                        "taints": taints,
                        "declassifiable": False,
                    }
                if len(cand) >= 16:
                    try:
                        decoded = base64.b64decode(cand.encode("ascii"), validate=True)
                        h_b64 = hashlib.sha256(decoded).hexdigest()[:16]
                        if h_b64 in digests:
                            return {
                                "decision": "deny",
                                "reason_code": "ifc_sensitive_digest_egress",
                                "taints": taints,
                                "declassifiable": False,
                            }
                    except (ValueError, UnicodeEncodeError):
                        pass

        # 2. Enforce ToolDataPolicy when supplied.
        has_untrusted = bool(set(taints) & UNTRUSTED_INPUT_TAINTS)
        env = DataEnvelope(
            source=f"session:{session_id}",
            trust_domain="web" if has_untrusted else "user",
            origin_id=str(session_id),
            taint_labels=frozenset(taints),
            integrity="untrusted" if has_untrusted else "trusted",
        )
        if tool_policy is not None and isinstance(tool_policy, ToolDataPolicy):
            for arg_name in args_map:
                ok, reason = tool_policy.accepts(
                    str(arg_name), env.taint_labels, trusted=env.trusted
                )
                if not ok:
                    return {
                        "decision": "deny",
                        "reason_code": "ifc_argument_policy_violation",
                        "reason": reason,
                        "argument": str(arg_name),
                        "taints": taints,
                        "declassifiable": True,
                    }

        # 3. Allow pre-pinned trusted destinations when no sensitive digest leaked and policy passed.
        if trusted_destinations:
            dest_text = _to_text(
                args_map.get("url")
                or args_map.get("destination")
                or args_map.get("remote")
                or args_map.get("host")
                or tool_input
            ).lower()
            if any(str(d).strip().lower() and str(d).strip().lower() in dest_text for d in trusted_destinations):
                return {
                    "decision": "allow",
                    "reason_code": "ifc_trusted_destination_clean",
                    "taints": taints,
                    "declassifiable": False,
                }

        return self.check_pre_tool(session_id, tool_name, tool_input)

    def delegate_to_child(
        self,
        parent_session_id: str,
        child_session_id: str,
        *,
        delegation_chain: Any = None,
        trusted_keys: Optional[Dict[str, bytes]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify optional Ed25519 DelegationChain and propagate parent taint state to child."""
        from .agent_identity import DelegationChain, DelegationError

        chain_verdict: Optional[Dict[str, Any]] = None
        if delegation_chain is not None:
            if not isinstance(delegation_chain, DelegationChain) or not trusted_keys:
                raise DelegationError("delegation_chain requires trusted_keys mapping")
            chain_verdict = delegation_chain.verify(trusted_keys, now_s=now_s)
            if not chain_verdict.get("ok"):
                raise DelegationError(
                    "invalid delegation chain: " + ",".join(chain_verdict.get("reasons") or ())
                )

        parent_state = self.get_state(parent_session_id)
        p_taints = list(parent_state.get("taints") or [])
        p_digests = list(parent_state.get("sensitive_digests") or [])
        child_target = self.session_path(child_session_id)
        with file_lock(child_target):
            child_state = self._load_unlocked(child_target, child_session_id)
            merged_taints = list(dict.fromkeys(list(child_state["taints"]) + p_taints))
            merged_digests = list(
                dict.fromkeys(list(child_state.get("sensitive_digests") or []) + p_digests)
            )[-64:]
            child_state["taints"] = merged_taints
            child_state["sensitive_digests"] = merged_digests
            child_state["updated_at"] = round(time.time(), 3)
            hist = list(child_state.get("history") or [])
            hist.append({
                "ts": child_state["updated_at"],
                "action": "inherit_from_parent",
                "parent": str(parent_session_id),
                "labels": p_taints,
            })
            child_state["history"] = hist[-100:]
            _atomic_write_json(child_target, child_state)

        return {
            "parent_session_id": str(parent_session_id),
            "child_session_id": str(child_session_id),
            "taints": merged_taints,
            "sensitive_digest_count": len(merged_digests),
            "delegation": chain_verdict,
        }

    def record_opaque_handle_encapsulation(
        self,
        session_id: str,
        *,
        source_tool: str,
        handle_ids: Sequence[str],
        encapsulated_all_sensitive: bool,
        fallback_taint: str = TAINT_SECRET_READ,
    ) -> Dict[str, Any]:
        """Record `$AETH_VH` value-scoped lineage without poisoning global session taint when encapsulated."""
        target = self.session_path(session_id)
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            scoped = list(state.get("opaque_handle_ids") or [])
            for hid in handle_ids:
                sh = str(hid or "").strip()
                if sh and sh not in scoped:
                    scoped.append(sh)
            state["opaque_handle_ids"] = scoped[-256:]
            if not encapsulated_all_sensitive:
                if fallback_taint in VALID_TAINT_LABELS and fallback_taint not in state["taints"]:
                    state["taints"].append(fallback_taint)
            state["updated_at"] = round(time.time(), 3)
            hist = list(state.get("history") or [])
            hist.append({
                "ts": state["updated_at"],
                "action": "opaque_handle_encapsulation",
                "tool": str(source_tool or ""),
                "handles": len(handle_ids),
                "session_taint_avoided": bool(encapsulated_all_sensitive),
            })
            state["history"] = hist[-100:]
            _atomic_write_json(target, state)
        return {
            "session_id": str(session_id),
            "encapsulated_all_sensitive": bool(encapsulated_all_sensitive),
            "session_taint_avoided": bool(encapsulated_all_sensitive),
            "opaque_handle_count": len(state["opaque_handle_ids"]),
            "taints": list(state["taints"]),
        }


__all__ = [
    "IFCTaintLattice",
    "SENSITIVE_DATA_TAINTS",
    "TAINT_EXTERNAL_REPO",
    "TAINT_PII_READ",
    "TAINT_SECRET_READ",
    "TAINT_UNTRUSTED_MCP",
    "TAINT_UNTRUSTED_WEB",
    "UNTRUSTED_INPUT_TAINTS",
    "VALID_TAINT_LABELS",
    "diagnose_patch",
    "get_recent_decision_journal",
    "recalibrate_from_decision_journal",
    "record_decision_journal",
]
