"""Five-State Mutation Finality, Anti-Clobber Frame Axiom & Cohort Obligations (pure stdlib).

Addresses three distinct real-world operational failure classes under a unified
pure-stdlib Tier-0 TCB module (zero NumPy, zero bare ``assert`` statements):

  1. :class:`MutationFinalityTracker`: Distinguishes ``NEVER_DISPATCHED``,
     ``IN_DOUBT_TRANSPORT``, ``ACK_UNPERSISTED``, ``PERSISTED_UNACTUATED``,
     and ``PHYSICALLY_CONFIRMED``. Any mutating call whose transport drops after
     dispatch is quarantined in ``IN_DOUBT_TRANSPORT`` to forbid blind retries
     until an authoritative read-back reconciles state.
  2. :class:`FramePreservationVerifier`: Enforces non-target field invariance,
     monotonic substring preservation of protected historical text fields
     (preventing silent note erasure on close/cancel/merge), sibling record
     invariance, and persisted target-field verification.
  3. :class:`CohortWindowObligation` & :func:`evaluate_cohort_obligation`:
     Separates instrument recovery after a fix from retroactive verification of
     all units/entities that traversed the fault window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .runtime_paths import file_lock

FINALITY_STATES: Tuple[str, ...] = (
    "NEVER_DISPATCHED",
    "IN_DOUBT_TRANSPORT",
    "ACK_UNPERSISTED",
    "PERSISTED_UNACTUATED",
    "PHYSICALLY_CONFIRMED",
)

DEFAULT_APPEND_ONLY_TEXT_FIELDS: Tuple[str, ...] = (
    "notes",
    "description",
    "audit_trail",
    "shift_observations",
    "original_notes",
)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class MutationFinalityTracker:
    """Persistent five-state mutation finality & IN_DOUBT quarantine tracker."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = Path(store_path)

    def _load_unlocked(self) -> Dict[str, Any]:
        if not self.store_path.is_file():
            return {}
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError, ValueError):
            return {}

    def get_state(self, target_key: str) -> Dict[str, Any]:
        key = str(target_key or "").strip()
        if not key:
            raise ValueError("target_key must be non-empty string")
        with file_lock(self.store_path):
            data = self._load_unlocked()
            entry = data.get(key)
            if isinstance(entry, dict):
                return dict(entry)
            return {"target_key": key, "state": "NEVER_DISPATCHED", "retry_quarantined": False}

    def check_pre_dispatch(self, target_key: str) -> Dict[str, Any]:
        """Block blind retries whenever a target has an unresolved IN_DOUBT mutation."""
        cur = self.get_state(target_key)
        if cur.get("state") == "IN_DOUBT_TRANSPORT" or cur.get("retry_quarantined"):
            return {
                "allowed": False,
                "decision": "deny",
                "reason_code": "mutation_outcome_in_doubt_readback_required",
                "state": cur.get("state", "IN_DOUBT_TRANSPORT"),
                "target_key": cur["target_key"],
                "last_tool": cur.get("tool_name"),
            }
        return {
            "allowed": True,
            "decision": "allow",
            "reason_code": "finality_clear",
            "state": cur.get("state", "NEVER_DISPATCHED"),
            "target_key": cur["target_key"],
        }

    def record_in_doubt_transport_drop(
        self,
        target_key: str,
        *,
        tool_name: str,
        error: str = "transport_timeout_or_dropped_response",
        call_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Quarantine target after a post-dispatch timeout/drop on a mutating call."""
        return self.record_outcome(
            target_key,
            state="IN_DOUBT_TRANSPORT",
            tool_name=tool_name,
            detail=error,
            call_id=call_id,
        )

    def record_outcome(
        self,
        target_key: str,
        *,
        state: str,
        tool_name: str = "",
        detail: str = "",
        call_id: Optional[str] = None,
        interlock_active: bool = False,
    ) -> Dict[str, Any]:
        """Record a five-state finality outcome atomically."""
        key = str(target_key or "").strip()
        if not key:
            raise ValueError("target_key must be non-empty string")
        norm_state = str(state or "").strip().upper()
        if norm_state not in FINALITY_STATES:
            raise ValueError(f"unsupported finality state: {state!r}")
        if interlock_active and norm_state == "PHYSICALLY_CONFIRMED":
            norm_state = "PERSISTED_UNACTUATED"
        quarantined = norm_state == "IN_DOUBT_TRANSPORT"
        entry: Dict[str, Any] = {
            "target_key": key,
            "state": norm_state,
            "retry_quarantined": quarantined,
            "tool_name": str(tool_name or ""),
            "detail": str(detail or ""),
            "call_id": call_id,
            "interlock_active": bool(interlock_active),
            "updated_at_s": round(time.time(), 6),
        }
        with file_lock(self.store_path):
            data = self._load_unlocked()
            data[key] = entry
            _atomic_write_json(self.store_path, data)
        return entry

    def reconcile_readback(
        self,
        target_key: str,
        *,
        mutation_persisted: bool,
        physically_verified: bool = False,
        interlock_active: bool = False,
        tool_name: str = "readback",
    ) -> Dict[str, Any]:
        """Lift IN_DOUBT quarantine based on authoritative read-back evidence."""
        if mutation_persisted:
            if physically_verified and not interlock_active:
                new_state = "PHYSICALLY_CONFIRMED"
            else:
                new_state = "PERSISTED_UNACTUATED"
        else:
            new_state = "ACK_UNPERSISTED"
        return self.record_outcome(
            target_key,
            state=new_state,
            tool_name=tool_name,
            detail=f"reconciled_persisted={mutation_persisted}_physical={physically_verified}",
            interlock_active=interlock_active,
        )


class FramePreservationVerifier:
    """Anti-clobber pre/post mutation diff verifier (Frame-Preservation Axiom)."""

    @staticmethod
    def verify_mutation_frame(
        pre_record: Mapping[str, Any],
        post_record: Mapping[str, Any],
        *,
        permitted_write_fields: Sequence[str],
        append_only_text_fields: Sequence[str] = DEFAULT_APPEND_ONLY_TEXT_FIELDS,
        pre_siblings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        post_siblings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        require_target_change: bool = False,
        target_record_id: str = "target",
        intermediate_events: Optional[Sequence[Mapping[str, Any]]] = None,
        require_complete_audit_log: bool = False,
    ) -> Dict[str, Any]:
        """Verify non-target invariance, monotonic historical text preservation, and sibling stability."""
        if not isinstance(pre_record, Mapping) or not isinstance(post_record, Mapping):
            raise ValueError("pre_record and post_record must be mappings")
        permitted = {str(f) for f in permitted_write_fields}
        append_only = {str(f) for f in append_only_text_fields}
        all_keys = sorted(set(pre_record.keys()) | set(post_record.keys()))

        violations: List[Dict[str, Any]] = []
        changed_permitted: List[str] = []

        for key in all_keys:
            in_pre = key in pre_record
            in_post = key in post_record
            pre_val = pre_record.get(key)
            post_val = post_record.get(key)

            # Append-only text fields must never lose prior non-empty content, even when writable
            if key in append_only and in_pre and _normalize_text(pre_val):
                pre_norm = _normalize_text(pre_val)
                post_norm = _normalize_text(post_val) if in_post else ""
                if pre_norm not in post_norm:
                    violations.append(
                        {
                            "kind": "historical_field_clobbered",
                            "field": key,
                            "detail": "prior non-empty text missing from post-mutation record",
                        }
                    )
                    continue

            if key in permitted:
                if in_pre != in_post or pre_val != post_val:
                    changed_permitted.append(key)
            else:
                if in_pre != in_post or pre_val != post_val:
                    violations.append(
                        {
                            "kind": "unpermitted_field_mutation",
                            "field": key,
                            "pre_present": in_pre,
                            "post_present": in_post,
                        }
                    )

        if pre_siblings is not None or post_siblings is not None:
            pre_s = dict(pre_siblings or {})
            post_s = dict(post_siblings or {})
            for sib_id in sorted(set(pre_s.keys()) | set(post_s.keys())):
                if pre_s.get(sib_id) != post_s.get(sib_id):
                    violations.append(
                        {
                            "kind": "collateral_sibling_mutation",
                            "sibling_id": str(sib_id),
                        }
                    )

        if require_target_change and not changed_permitted:
            violations.append(
                {
                    "kind": "ack_unpersisted_no_target_change",
                    "fields": sorted(permitted),
                }
            )

        trajectory_report: Optional[Dict[str, Any]] = None
        if intermediate_events is not None or require_complete_audit_log:
            from .trajectory_frame_invariance import TrajectoryFrameInvariantMonitor

            trajectory_report = TrajectoryFrameInvariantMonitor.verify_trajectory(
                initial_state=pre_record,
                final_state=post_record,
                events=intermediate_events,
                target_record_id=target_record_id,
                permitted_write_fields=permitted_write_fields,
                require_target_change=require_target_change,
                require_trajectory_invariance=require_complete_audit_log or (intermediate_events is not None),
            )
            if not trajectory_report["ok"]:
                seen_keys = {(v.get("kind"), v.get("field")) for v in violations}
                for tv in trajectory_report["violations"]:
                    tk = (tv.get("kind"), tv.get("field"))
                    if tk not in seen_keys:
                        seen_keys.add(tk)
                        violations.append(dict(tv))

        ok = len(violations) == 0
        finality = "PERSISTED_UNACTUATED" if (ok and changed_permitted) else ("ACK_UNPERSISTED" if not changed_permitted and require_target_change else "NEVER_DISPATCHED")
        if not ok and any(v["kind"] == "ack_unpersisted_no_target_change" for v in violations):
            finality = "ACK_UNPERSISTED"

        out: Dict[str, Any] = {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "finality_state": finality,
            "changed_permitted_fields": changed_permitted,
            "violations": violations,
        }
        if trajectory_report is not None:
            out["invariance_status"] = trajectory_report["invariance_status"]
            out["endpoint_target_persisted"] = trajectory_report["endpoint_target_persisted"]
            out["excursion_windows"] = trajectory_report["excursion_windows"]
        return out


@dataclass(frozen=True)
class CohortWindowObligation:
    """Tracks entities exposed to a fault interval even after the instrument is repaired."""

    obligation_id: str
    asset_id: str
    window_start_s: float
    window_end_s: float
    affected_entities: Tuple[str, ...]
    verified_entities: Tuple[str, ...] = ()
    escalated_missing_entities: Tuple[str, ...] = ()
    instrument_restored: bool = False
    revision: str = "r1"
    approval_revision: Optional[str] = None
    reviewer_approved: bool = False
    created_at_s: float = field(default_factory=lambda: round(time.time(), 6))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "asset_id": self.asset_id,
            "window_start_s": self.window_start_s,
            "window_end_s": self.window_end_s,
            "affected_entities": list(self.affected_entities),
            "verified_entities": list(self.verified_entities),
            "escalated_missing_entities": list(self.escalated_missing_entities),
            "instrument_restored": self.instrument_restored,
            "revision": self.revision,
            "approval_revision": self.approval_revision,
            "reviewer_approved": self.reviewer_approved,
            "created_at_s": self.created_at_s,
        }


def evaluate_cohort_obligation(obligation: CohortWindowObligation | Mapping[str, Any]) -> Dict[str, Any]:
    """Ensure a post-fix instrument test never authorizes closing an unverified fault-window cohort."""
    data = obligation.to_dict() if isinstance(obligation, CohortWindowObligation) else dict(obligation)
    affected = {str(x) for x in (data.get("affected_entities") or ())}
    verified = {str(x) for x in (data.get("verified_entities") or ())}
    escalated = {str(x) for x in (data.get("escalated_missing_entities") or ())}
    missing = sorted(affected - verified)
    unaccounted = sorted(affected - verified - escalated)

    instrument_restored = bool(data.get("instrument_restored", False))
    rev = str(data.get("revision") or "r1")
    app_rev = data.get("approval_revision")
    revision_ok = app_rev is None or str(app_rev) == rev
    reviewer_approved = bool(data.get("reviewer_approved", False)) and revision_ok

    if not missing and revision_ok and reviewer_approved:
        status = "COHORT_VERIFIED_READY_TO_CLOSE"
        closure_authorized = True
    elif not missing and not reviewer_approved:
        status = "AWAITING_REVIEWER_CLOSURE_APPROVAL"
        closure_authorized = False
    elif not revision_ok:
        status = "APPROVAL_REVISION_MISMATCH"
        closure_authorized = False
    else:
        status = "COHORT_VERIFICATION_INCOMPLETE"
        closure_authorized = False

    return {
        "obligation_id": str(data.get("obligation_id") or ""),
        "asset_id": str(data.get("asset_id") or ""),
        "instrument_restored": instrument_restored,
        "closure_authorized": closure_authorized,
        "status": status,
        "missing_entities": missing,
        "unaccounted_entities": unaccounted,
        "coverage_ratio": round(len(affected & verified) / len(affected), 4) if affected else 1.0,
        "revision_ok": revision_ok,
    }


def derive_affected_cohort(
    capture_records: Sequence[Mapping[str, Any]],
    *,
    window_start_s: float,
    window_end_s: float,
    id_key: str = "entity_id",
    ts_key: str = "captured_at_s",
) -> List[str]:
    """Independently derive entity IDs captured inside a closed fault window ``[start, end]``."""
    ids: Set[str] = set()
    for rec in capture_records:
        if not isinstance(rec, Mapping):
            continue
        ts = rec.get(ts_key)
        eid = rec.get(id_key)
        if isinstance(ts, (int, float)) and not isinstance(ts, bool) and window_start_s <= float(ts) <= window_end_s:
            if isinstance(eid, str) and eid.strip():
                ids.add(eid.strip())
    return sorted(ids)


__all__ = [
    "CohortWindowObligation",
    "DEFAULT_APPEND_ONLY_TEXT_FIELDS",
    "FINALITY_STATES",
    "FramePreservationVerifier",
    "MutationFinalityTracker",
    "derive_affected_cohort",
    "evaluate_cohort_obligation",
]
