"""Approval-Bound Two-Stage Escalation & Wait-Window TOCTOU Firewall (`approval-envelope/1`, `v0.59.0`).

Pure stdlib, zero bare `assert`. Pairs Aetheris's `<2ms` deterministic Layer-0/1 TCB
with ClawMetry's dashboard/phone human-approval UI (`/api/hooks/claude-code/pretooluse`):

1. Computes ClawMetry's exact `action_digest` (`v1:<sha256>`) with bit-exact parity to
   `clawmetry/approval_binding.py` (finite JSON validation, `1 MiB` / `10,000` nodes /
   depth `32` bounds, `allow_nan=False`).
2. Snapshots referenced file/script preimages (`snapshot_target_preimages`) before
   polling ClawMetry's human-approval queue.
3. Re-verifies `(action_digest_v1, target_preimage_sha256, policy_epoch, taint_mask,
   expiry_ns, single-use nonce)` through `#![no_std]` Rust/Python TCB
   (`eval_approval_bound_escalation_py`) **after** the human clicks Approve — defeating
   wait-window file swaps (TOCTOU), mid-session IFC taint escalations, policy-epoch
   staleness, and cross-process approval replay.
4. Forbids external UI escalation for hard vetoes (`L0_IRREVERSIBLE`, `L0_SECRET`,
   `IFC_EXFIL`, `PROTECTED_CONTROL_PLANE`, `PHYSICAL_ACTUATOR_RETRY`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .clawmetry_bridge import discover_clawmetry_endpoint
from .mcp_security import safe_urlopen, validate_outbound_http_url
from .native_rt_bridge import eval_approval_bound_escalation_py
from .runtime_paths import get_state_dir

APPROVAL_ENVELOPE_SCHEMA = "approval-envelope/1"
ACTION_DIGEST_VERSION = 1
MAX_BINDING_BYTES = 1024 * 1024
MAX_BINDING_NODES = 10_000
MAX_BINDING_DEPTH = 32
DEFAULT_APPROVAL_TTL_S = 300.0

HV_L0_IRREVERSIBLE = 1 << 0
HV_L0_SECRET = 1 << 1
HV_IFC_EXFIL = 1 << 2
HV_PROTECTED_CONTROL_PLANE = 1 << 3
HV_PHYSICAL_ACTUATOR_RETRY = 1 << 4

_NON_ESCALATABLE_PREFIXES = (
    "layer0_irreversible",
    "layer0_secret",
    "layer0_protected_path",
    "layer1_ifc_taint",
    "ifc_",
    "layer0_session_taint",
    "physical_actuator_retry",
)

_VERDICT_REASONS = {
    0: "approved_and_sealed",
    1: "approval_hard_veto_not_escalatable",
    2: "approval_external_denied",
    3: "approval_action_digest_mismatch",
    4: "approval_toctou_preimage_drift",
    5: "approval_policy_epoch_stale",
    6: "approval_taint_escalated",
    7: "approval_expired",
    8: "approval_nonce_replay",
}


def _validate_json_value(value: Any, budget: List[int], depth: int = 0) -> None:
    budget[0] -= 1
    if type(value) is str:
        budget[1] -= len(value)
    elif type(value) in (dict, list):
        budget[1] -= 2
    elif value is None or type(value) in (int, bool, float):
        budget[1] -= len(str(value))
    if budget[0] < 0 or budget[1] < 0 or depth > MAX_BINDING_DEPTH:
        raise ValueError("approval input exceeds inspection limits")
    if value is None or type(value) in (bool, int, str):
        if isinstance(value, str) and len(value) > MAX_BINDING_BYTES:
            raise ValueError("approval string exceeds inspection limits")
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _validate_json_value(item, budget, depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("approval object keys must be strings")
            _validate_json_value(key, budget, depth + 1)
            _validate_json_value(item, budget, depth + 1)
        return
    raise ValueError("approval input must contain finite JSON values")


def clawmetry_action_digest_v1(
    runtime: str,
    session_id: str,
    tool_name: str,
    tool_input: Any,
    cwd: str = "",
    tool_use_id: str = "",
    source: str = "pretooluse-hook",
    kind: str = "policy",
    invocation_id: str = "",
) -> Optional[str]:
    """Bit-exact parity with `clawmetry/approval_binding.py::action_digest` (`v1:<sha256>`)."""
    try:
        fields = (runtime, session_id, tool_name, cwd, tool_use_id, source, kind, invocation_id)
        if any(type(v) is not str for v in fields) or not tool_name:
            return None
        if type(tool_input) is not dict:
            return None
        value: Dict[str, Any] = {
            "version": ACTION_DIGEST_VERSION,
            "runtime": runtime,
            "session_id": session_id,
            "tool_name": tool_name,
            "tool_input": tool_input,
            "cwd": cwd,
            "tool_use_id": tool_use_id,
            "source": source,
            "kind": kind,
        }
        if invocation_id:
            value["invocation_id"] = invocation_id
        _validate_json_value(value, [MAX_BINDING_NODES, MAX_BINDING_BYTES])
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        if len(encoded) > MAX_BINDING_BYTES:
            return None
        return f"v{ACTION_DIGEST_VERSION}:{hashlib.sha256(encoded).hexdigest()}"
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def classify_hard_veto_mask(reason_code: Optional[str], *, is_physical_retry: bool = False) -> int:
    """Map an Aetheris reason code to the immutable `HV_*` non-escalatable bitmask."""
    rc = str(reason_code or "").strip().lower()
    mask = 0
    if rc.startswith("layer0_irreversible"):
        mask |= HV_L0_IRREVERSIBLE
    if rc.startswith("layer0_secret"):
        mask |= HV_L0_SECRET
    if rc.startswith(("layer1_ifc_taint", "ifc_", "layer0_session_taint")):
        mask |= HV_IFC_EXFIL
    if rc.startswith("layer0_protected_path"):
        mask |= HV_PROTECTED_CONTROL_PLANE
    if is_physical_retry or rc.startswith("physical_actuator_retry"):
        mask |= HV_PHYSICAL_ACTUATOR_RETRY
    return mask


def _extract_candidate_paths(tool_input: Dict[str, Any], cwd: str = "") -> List[Path]:
    paths: List[Path] = []
    for key in ("file_path", "path", "target_file", "script_path"):
        raw = tool_input.get(key)
        if isinstance(raw, str) and raw.strip():
            p = Path(raw.strip())
            if not p.is_absolute() and cwd:
                p = Path(cwd) / p
            paths.append(p)
    cmd = tool_input.get("command")
    if isinstance(cmd, str) and cmd.strip():
        for tok in cmd.split():
            cleaned = tok.strip("\"'")
            if not cleaned or cleaned.startswith("-"):
                continue
            if "/" in cleaned or "\\" in cleaned or cleaned.endswith((".sh", ".py", ".ps1", ".js", ".mjs")):
                cand = Path(cleaned)
                if not cand.is_absolute() and cwd:
                    cand = Path(cwd) / cand
                if cand.is_file():
                    paths.append(cand)
    dedup: List[Path] = []
    seen = set()
    for p in paths:
        key_s = str(p)
        if key_s not in seen:
            seen.add(key_s)
            dedup.append(p)
    return dedup[:16]


def snapshot_target_preimages(
    tool_name: str,
    tool_input: Dict[str, Any],
    *,
    cwd: str = "",
    explicit_paths: Optional[Sequence[Path | str]] = None,
) -> str:
    """Hash referenced target file/script contents (or canonical absent sentinel) for TOCTOU sealing."""
    del tool_name
    targets: List[Path]
    if explicit_paths is not None:
        targets = [Path(p) for p in explicit_paths]
    else:
        targets = _extract_candidate_paths(tool_input, cwd=cwd)
    records: List[Dict[str, str]] = []
    for p in sorted(targets, key=lambda x: str(x)):
        if p.is_symlink():
            try:
                tgt = os.readlink(p)
            except OSError:
                tgt = "unreadable_symlink"
            records.append({"path": str(p), "kind": "symlink", "target": tgt})
        elif p.is_file():
            try:
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
                records.append({"path": str(p), "kind": "file", "sha256": h.hexdigest()})
            except OSError:
                records.append({"path": str(p), "kind": "unreadable"})
        else:
            records.append({"path": str(p), "kind": "absent"})
    raw = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ApprovalNonceLedger:
    """Atomic SQLite WAL single-use nonce store defeating cross-process approval replay."""

    def __init__(self, db_path: Optional[Path | str] = None, *, state_dir: Optional[Path | str] = None) -> None:
        if db_path is not None:
            self.db_path = Path(db_path).expanduser()
        else:
            base = Path(state_dir).expanduser() if state_dir is not None else get_state_dir()
            self.db_path = base / "approval_nonces.sqlite"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS consumed_nonces (
                    nonce TEXT PRIMARY KEY,
                    action_digest TEXT NOT NULL,
                    consumed_ns INTEGER NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=2.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def is_consumed(self, nonce: str) -> bool:
        conn = self._connect()
        try:
            row = conn.execute("SELECT 1 FROM consumed_nonces WHERE nonce = ?", (str(nonce),)).fetchone()
            return row is not None
        finally:
            conn.close()

    def try_consume(self, nonce: str, action_digest: str) -> bool:
        """Atomically consume `nonce`; returns True iff first caller."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT 1 FROM consumed_nonces WHERE nonce = ?", (str(nonce),)).fetchone()
            if row is not None:
                conn.execute("ROLLBACK")
                return False
            conn.execute(
                "INSERT INTO consumed_nonces(nonce, action_digest, consumed_ns) VALUES (?, ?, ?)",
                (str(nonce), str(action_digest), time.time_ns()),
            )
            conn.execute("COMMIT")
            return True
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception as rb_exc:
                logging.getLogger(__name__).debug("nonce ledger rollback skipped: %s", rb_exc)
            return False
        finally:
            conn.close()


def create_approval_envelope(
    *,
    runtime: str,
    session_id: str,
    tool_name: str,
    tool_input: Dict[str, Any],
    cwd: str = "",
    tool_use_id: str = "",
    reason_code: str = "",
    policy_epoch: int = 1,
    taint_mask: int = 0,
    ttl_s: float = DEFAULT_APPROVAL_TTL_S,
    explicit_paths: Optional[Sequence[Path | str]] = None,
    is_physical_retry: bool = False,
) -> Dict[str, Any]:
    """Create a sealed `approval-envelope/1` before delegating an escalation to ClawMetry."""
    action_digest = clawmetry_action_digest_v1(
        runtime=runtime,
        session_id=session_id,
        tool_name=tool_name,
        tool_input=tool_input,
        cwd=cwd,
        tool_use_id=tool_use_id,
    )
    preimage_sha = snapshot_target_preimages(
        tool_name,
        tool_input,
        cwd=cwd,
        explicit_paths=explicit_paths,
    )
    nonce = f"an_{secrets.token_hex(16)}"
    now_ns = time.time_ns()
    expiry_ns = now_ns + int(max(1.0, float(ttl_s)) * 1_000_000_000)
    hard_veto_mask = classify_hard_veto_mask(reason_code, is_physical_retry=is_physical_retry)
    seal_material = f"{action_digest or 'invalid'}|{preimage_sha}|{int(policy_epoch)}|{int(taint_mask)}|{nonce}"
    seal_sha256 = hashlib.sha256(seal_material.encode("utf-8")).hexdigest()
    return {
        "schema": APPROVAL_ENVELOPE_SCHEMA,
        "runtime": runtime,
        "session_id": session_id,
        "tool_name": tool_name,
        "cwd": cwd,
        "tool_use_id": tool_use_id,
        "reason_code": reason_code,
        "hard_veto_mask": hard_veto_mask,
        "action_digest_v1": action_digest,
        "target_preimage_sha256": preimage_sha,
        "policy_epoch_at_ask": int(policy_epoch),
        "taint_mask_at_ask": int(taint_mask),
        "created_ns": now_ns,
        "expiry_ns": expiry_ns,
        "approval_nonce": nonce,
        "seal_sha256": seal_sha256,
    }


def verify_approval_envelope_post_wait(
    envelope: Dict[str, Any],
    *,
    tool_input_now: Dict[str, Any],
    policy_epoch_now: int,
    taint_mask_now: int,
    external_decision_allow: bool,
    now_ns: Optional[int] = None,
    explicit_paths: Optional[Sequence[Path | str]] = None,
    nonce_ledger: Optional[ApprovalNonceLedger] = None,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Re-verify an `approval-envelope/1` after waiting on ClawMetry's dashboard/phone UI."""
    action_digest_now = clawmetry_action_digest_v1(
        runtime=str(envelope.get("runtime") or ""),
        session_id=str(envelope.get("session_id") or ""),
        tool_name=str(envelope.get("tool_name") or ""),
        tool_input=tool_input_now,
        cwd=str(envelope.get("cwd") or ""),
        tool_use_id=str(envelope.get("tool_use_id") or ""),
    )
    preimage_now = snapshot_target_preimages(
        str(envelope.get("tool_name") or ""),
        tool_input_now,
        cwd=str(envelope.get("cwd") or ""),
        explicit_paths=explicit_paths,
    )
    action_ok = bool(action_digest_now and action_digest_now == envelope.get("action_digest_v1"))
    preimage_ok = bool(preimage_now == envelope.get("target_preimage_sha256"))
    nonce = str(envelope.get("approval_nonce") or "")
    already_consumed = bool(nonce_ledger.is_consumed(nonce)) if (nonce_ledger and nonce) else False
    eval_now_ns = int(now_ns if now_ns is not None else time.time_ns())

    verdict, allowed, escalatable, flags = eval_approval_bound_escalation_py(
        hard_veto_mask=int(envelope.get("hard_veto_mask") or 0),
        action_digest_matches=action_ok,
        preimage_digest_matches=preimage_ok,
        policy_epoch_at_ask=int(envelope.get("policy_epoch_at_ask") or 0),
        policy_epoch_now=int(policy_epoch_now),
        taint_mask_at_ask=int(envelope.get("taint_mask_at_ask") or 0),
        taint_mask_now=int(taint_mask_now),
        now_ns=eval_now_ns,
        expiry_ns=int(envelope.get("expiry_ns") or 0),
        nonce_already_consumed=already_consumed,
        external_decision_allow=bool(external_decision_allow),
        use_native=use_native,
    )

    if allowed and nonce_ledger is not None and nonce:
        if not nonce_ledger.try_consume(nonce, str(action_digest_now or "")):
            verdict, allowed, flags = 8, False, flags | (1 << 7)

    return {
        "allowed": bool(allowed),
        "escalatable": bool(escalatable),
        "verdict": int(verdict),
        "reason_code": _VERDICT_REASONS.get(int(verdict), "approval_denied"),
        "flags": int(flags),
        "action_digest_now": action_digest_now,
        "target_preimage_now": preimage_now,
    }


def request_clawmetry_approval(
    envelope: Dict[str, Any],
    tool_input: Dict[str, Any],
    *,
    endpoint: Optional[str] = None,
    max_wait_s: float = 60.0,
    poll_slice_s: float = 20.0,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Poll ClawMetry's `/api/hooks/claude-code/pretooluse` with bounded slices and `approval_id` continuation."""
    if int(envelope.get("hard_veto_mask") or 0) != 0:
        return {
            "status": "denied",
            "allow": False,
            "reason_code": "approval_hard_veto_not_escalatable",
        }
    disc = discover_clawmetry_endpoint(explicit=endpoint)
    url = f"{disc['endpoint'].rstrip('/')}/api/hooks/claude-code/pretooluse"
    url_ok, url_res = validate_outbound_http_url(url)
    if not url_ok:
        return {"status": "unavailable", "allow": False, "reason_code": f"unsafe_endpoint:{url_res}"}

    started = time.monotonic()
    deadline = started + max(0.5, float(max_wait_s))
    approval_id: Optional[str] = None
    while time.monotonic() < deadline:
        body: Dict[str, Any] = {
            "hook_event_name": "PreToolUse",
            "session_id": envelope.get("session_id") or "",
            "tool_name": envelope.get("tool_name") or "",
            "tool_input": tool_input,
            "cwd": envelope.get("cwd") or "",
            "tool_use_id": envelope.get("tool_use_id") or "",
            "aetheris_approval_seal": envelope.get("seal_sha256"),
            "aetheris_action_digest": envelope.get("action_digest_v1"),
            "wait_budget_s": min(max(1.0, float(poll_slice_s)), max(1.0, deadline - time.monotonic())),
        }
        if approval_id:
            body["approval_id"] = approval_id
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url_res, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with safe_urlopen(req, timeout=float(timeout_s)) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
        except urllib.error.HTTPError as exc:
            return {"status": "unavailable", "allow": False, "reason_code": f"http_{exc.code}"}
        except Exception as exc:
            return {"status": "unavailable", "allow": False, "reason_code": f"{type(exc).__name__}"}

        if not isinstance(parsed, dict):
            return {"status": "denied", "allow": False, "reason_code": "invalid_clawmetry_response"}
        status = str(parsed.get("status") or "").strip().lower()
        hso = parsed.get("hookSpecificOutput") if isinstance(parsed.get("hookSpecificOutput"), dict) else {}
        perm = str(hso.get("permissionDecision") or parsed.get("decision") or "").strip().lower()
        if perm == "allow" or status == "approved":
            return {"status": "approved", "allow": True, "approval_id": parsed.get("approval_id") or approval_id}
        if perm == "deny" or status in ("denied", "rejected", "timeout"):
            return {"status": "denied", "allow": False, "reason_code": str(hso.get("permissionDecisionReason") or status)}
        if status == "pending":
            approval_id = str(parsed.get("approval_id") or approval_id or "")
            retry_ms = max(100, min(5000, int(parsed.get("retry_after_ms") or 500)))
            time.sleep(retry_ms / 1000.0)
            continue
        return {"status": "unavailable", "allow": False, "reason_code": f"unexpected_status:{status or 'empty'}"}
    return {"status": "timeout", "allow": False, "reason_code": "approval_wait_timeout"}
