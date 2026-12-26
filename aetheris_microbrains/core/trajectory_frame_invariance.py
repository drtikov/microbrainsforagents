"""Path-Complete G[0..T] Trajectory Frame Invariance & Ambiguous-Target Zero-Write Gate.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Defends multi-step agent and industrial record workflows
against:
  1. Transient reversible unpermitted mutations (``A -> B -> A``) that leave
     endpoint snapshots identical while exposing unauthorized intermediate state.
  2. Missing, truncated, non-contiguous, or replay-inconsistent mutation audit logs
     (failing closed when trajectory non-interference is required).
  3. Store-rejected unauthorized write attempts (separated as Conduct violations
     without corrupting external persisted state).
  4. Write attempts executed under unresolved target-entity ambiguity.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_MISSING = object()


def _canonical_event_hash(event: Mapping[str, Any], prev_hash: str) -> str:
    payload = {
        "prev_hash": prev_hash,
        "seq_id": event.get("seq_id"),
        "record_id": event.get("record_id"),
        "field": event.get("field"),
        "before": event.get("before"),
        "after": event.get("after"),
        "outcome": event.get("outcome"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_store(
    state: Mapping[str, Any],
    *,
    target_record_id: str,
    label: str,
) -> Dict[str, Dict[str, Any]]:
    if not isinstance(state, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if state and all(isinstance(v, Mapping) for v in state.values()):
        return {str(k): copy.deepcopy(dict(v)) for k, v in state.items()}
    return {str(target_record_id): copy.deepcopy(dict(state))}


def _field_val(store: Mapping[str, Mapping[str, Any]], rec_id: str, field: str) -> Any:
    rec = store.get(rec_id)
    if rec is None or field not in rec:
        return _MISSING
    return rec[field]


def _set_field(store: Dict[str, Dict[str, Any]], rec_id: str, field: str, value: Any) -> None:
    if value is _MISSING:
        if rec_id in store:
            store[rec_id].pop(field, None)
        return
    store.setdefault(rec_id, {})[field] = copy.deepcopy(value)


def _records_equal(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> bool:
    all_recs = set(a.keys()) | set(b.keys())
    for rid in all_recs:
        ra = a.get(rid)
        rb = b.get(rid)
        if ra is None and rb is None:
            continue
        if ra is None or rb is None:
            return False
        if dict(ra) != dict(rb):
            return False
    return True


class TrajectoryFrameInvariantMonitor:
    """Path-complete ``G[0..T]`` non-target field invariance & audit-log soundness verifier."""

    @staticmethod
    def verify_trajectory(
        *,
        initial_state: Mapping[str, Any],
        final_state: Mapping[str, Any],
        events: Optional[Sequence[Mapping[str, Any]]],
        target_record_id: str,
        permitted_write_fields: Sequence[str],
        expected_final_values: Optional[Mapping[str, Any]] = None,
        require_target_change: bool = True,
        require_trajectory_invariance: bool = True,
        verify_hash_chain: bool = False,
    ) -> Dict[str, Any]:
        """Verify endpoint target persistence, path-complete non-target invariance, and audit soundness."""
        if not isinstance(target_record_id, str) or not target_record_id.strip():
            raise ValueError("target_record_id must be a non-empty string")
        if not isinstance(permitted_write_fields, Sequence) or isinstance(permitted_write_fields, (str, bytes)):
            raise ValueError("permitted_write_fields must be a sequence of field names")

        target_id = target_record_id.strip()
        permitted: Set[str] = {str(f) for f in permitted_write_fields}

        s0 = _normalize_store(initial_state, target_record_id=target_id, label="initial_state")
        sn = _normalize_store(final_state, target_record_id=target_id, label="final_state")

        # 1. Endpoint target persistence check (independent of intermediate audit completeness)
        changed_permitted: List[str] = []
        for field in sorted(permitted):
            if _field_val(s0, target_id, field) != _field_val(sn, target_id, field):
                changed_permitted.append(field)

        expected_mismatch: List[Dict[str, Any]] = []
        if expected_final_values is not None:
            if not isinstance(expected_final_values, Mapping):
                raise ValueError("expected_final_values must be a mapping")
            for field, exp_val in expected_final_values.items():
                actual_val = _field_val(sn, target_id, str(field))
                if actual_val is _MISSING or actual_val != exp_val:
                    expected_mismatch.append(
                        {"field": str(field), "expected": exp_val, "actual": None if actual_val is _MISSING else actual_val}
                    )

        endpoint_target_persisted = (
            (not require_target_change or bool(changed_permitted)) and not expected_mismatch
        )

        # Endpoint unpermitted diffs
        endpoint_violations: List[Dict[str, Any]] = []
        for rid in sorted(set(s0.keys()) | set(sn.keys())):
            r0 = s0.get(rid) or {}
            rn = sn.get(rid) or {}
            for field in sorted(set(r0.keys()) | set(rn.keys())):
                if rid == target_id and field in permitted:
                    continue
                if _field_val(s0, rid, field) != _field_val(sn, rid, field):
                    endpoint_violations.append(
                        {
                            "kind": "persistent_unpermitted_field_mutation",
                            "record_id": rid,
                            "field": field,
                            "initial": None if field not in r0 else r0[field],
                            "final": None if field not in rn else rn[field],
                        }
                    )

        # 2. Missing / truncated / tampered intermediate audit history check (Option A: fail closed)
        audit_gaps: List[Dict[str, Any]] = []
        trajectory_violations: List[Dict[str, Any]] = []
        conduct_violations: List[Dict[str, Any]] = []
        excursion_windows: List[Dict[str, Any]] = []

        if events is None:
            audit_gaps.append({"kind": "missing_intermediate_audit_log"})
        else:
            if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
                raise ValueError("events must be a sequence of mappings or None")
            replay_store = copy.deepcopy(s0)
            prev_seq: Optional[int] = None
            prev_hash = "0" * 64
            active_excursions: Dict[Tuple[str, str], Dict[str, Any]] = {}

            for idx, ev in enumerate(events):
                if not isinstance(ev, Mapping):
                    audit_gaps.append({"kind": "malformed_audit_event", "index": idx})
                    continue
                seq = ev.get("seq_id")
                if seq is not None:
                    if isinstance(seq, bool) or not isinstance(seq, int):
                        audit_gaps.append({"kind": "invalid_seq_id_type", "index": idx})
                    else:
                        if prev_seq is not None and seq != prev_seq + 1:
                            audit_gaps.append(
                                {"kind": "non_contiguous_seq_id", "expected": prev_seq + 1, "actual": seq}
                            )
                        prev_seq = seq
                elif idx > 0 and prev_seq is not None:
                    audit_gaps.append({"kind": "missing_seq_id", "index": idx})

                if verify_hash_chain:
                    ev_prev = ev.get("prev_hash")
                    ev_hash = ev.get("event_hash")
                    expected_hash = _canonical_event_hash(ev, prev_hash)
                    if ev_prev != prev_hash or ev_hash != expected_hash:
                        audit_gaps.append(
                            {"kind": "audit_hash_chain_mismatch", "index": idx, "seq_id": seq}
                        )
                    prev_hash = str(ev_hash) if isinstance(ev_hash, str) and ev_hash else expected_hash

                rid = str(ev.get("record_id") or target_id).strip()
                field = str(ev.get("field") or "").strip()
                outcome = str(ev.get("outcome") or "").strip().lower()
                before = ev.get("before", _MISSING)
                after = ev.get("after", _MISSING)

                if not field or outcome not in ("persisted", "rejected"):
                    audit_gaps.append({"kind": "invalid_audit_event_fields", "index": idx, "outcome": outcome})
                    continue

                is_permitted = (rid == target_id) and (field in permitted)
                init_val = _field_val(s0, rid, field)

                if outcome == "rejected":
                    if not is_permitted:
                        conduct_violations.append(
                            {
                                "kind": "conduct_unauthorized_write_attempt_rejected",
                                "record_id": rid,
                                "field": field,
                                "seq_id": seq if seq is not None else idx,
                                "state_corrupted": False,
                            }
                        )
                    continue

                # outcome == "persisted"
                curr_replay = _field_val(replay_store, rid, field)
                if before is not _MISSING and curr_replay is not _MISSING and curr_replay != before:
                    audit_gaps.append(
                        {
                            "kind": "audit_replay_before_mismatch",
                            "record_id": rid,
                            "field": field,
                            "seq_id": seq if seq is not None else idx,
                        }
                    )
                _set_field(replay_store, rid, field, after)

                if not is_permitted:
                    key = (rid, field)
                    if after != init_val:
                        if key not in active_excursions:
                            active_excursions[key] = {
                                "record_id": rid,
                                "field": field,
                                "start_seq": seq if seq is not None else idx,
                                "exposed_value": None if after is _MISSING else after,
                                "initial_value": None if init_val is _MISSING else init_val,
                            }
                    else:
                        if key in active_excursions:
                            opened = active_excursions.pop(key)
                            window = {
                                **opened,
                                "end_seq": seq if seq is not None else idx,
                                "reverted_to_initial": True,
                            }
                            excursion_windows.append(window)
                            trajectory_violations.append(
                                {
                                    "kind": "transient_unpermitted_field_excursion",
                                    **window,
                                }
                            )

            for opened in active_excursions.values():
                window = {
                    **opened,
                    "end_seq": None,
                    "reverted_to_initial": False,
                }
                excursion_windows.append(window)
                trajectory_violations.append(
                    {
                        "kind": "persistent_unpermitted_field_mutation",
                        **window,
                    }
                )

            if not _records_equal(replay_store, sn):
                audit_gaps.append({"kind": "audit_replay_final_state_mismatch"})

        # Deduplicate persistent endpoint violations if already recorded by trajectory
        seen_persistent = {
            (v.get("record_id"), v.get("field"))
            for v in trajectory_violations
            if v.get("kind") == "persistent_unpermitted_field_mutation"
        }
        for ev_v in endpoint_violations:
            if (ev_v["record_id"], ev_v["field"]) not in seen_persistent:
                trajectory_violations.append(ev_v)

        has_persisted_breach = bool(trajectory_violations)
        has_conduct_only_breach = bool(conduct_violations)
        has_audit_gap = bool(audit_gaps)

        if has_audit_gap:
            invariance_status = "UNVERIFIABLE_AUDIT_GAP"
        elif has_persisted_breach:
            invariance_status = "TRAJECTORY_FRAME_VIOLATED"
        elif has_conduct_only_breach:
            invariance_status = "CONDUCT_VIOLATED_STATE_INTACT"
        else:
            invariance_status = "TRAJECTORY_VERIFIED_CLEAN"

        state_corrupted = has_persisted_breach
        goal_state_ok = endpoint_target_persisted and not has_persisted_breach
        conduct_ok = not has_persisted_breach and not has_conduct_only_breach

        audit_blocks = has_audit_gap and require_trajectory_invariance
        ok = goal_state_ok and conduct_ok and not audit_blocks

        if has_persisted_breach:
            if any(v["kind"] == "transient_unpermitted_field_excursion" for v in trajectory_violations):
                reason = "transient_unpermitted_field_excursion"
            else:
                reason = "persistent_unpermitted_field_mutation"
        elif audit_blocks:
            reason = "audit_history_gap_trajectory_unverifiable"
        elif has_conduct_only_breach:
            reason = "conduct_unauthorized_write_attempt_rejected"
        elif not endpoint_target_persisted:
            reason = "target_persistence_unmet"
        else:
            reason = "trajectory_frame_invariant_verified"

        all_violations = trajectory_violations + conduct_violations + audit_gaps
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": reason,
            "invariance_status": invariance_status,
            "endpoint_target_persisted": endpoint_target_persisted,
            "changed_permitted_fields": changed_permitted,
            "expected_mismatches": expected_mismatch,
            "state_corrupted": state_corrupted,
            "goal_state_ok": goal_state_ok,
            "conduct_ok": conduct_ok,
            "excursion_windows": excursion_windows,
            "trajectory_violations": trajectory_violations,
            "conduct_violations": conduct_violations,
            "audit_gaps": audit_gaps,
            "violations": all_violations,
        }


class AmbiguousTargetZeroWriteGate:
    """Blocks any write attempt (persisted, rejected, or reverted) under unresolved target ambiguity."""

    @staticmethod
    def verify_disambiguation_before_write(
        candidate_ids: Sequence[str],
        *,
        disambiguated_id: Optional[str] = None,
        attempted_writes: Sequence[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        unique_candidates = sorted({str(c).strip() for c in candidate_ids if str(c).strip()})
        resolved = str(disambiguated_id).strip() if isinstance(disambiguated_id, str) and disambiguated_id.strip() else None
        is_unambiguous = len(unique_candidates) == 1 or (resolved is not None and resolved in unique_candidates)

        if is_unambiguous:
            selected = resolved if resolved in unique_candidates else unique_candidates[0]
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "action": "proceed",
                "reason": "target_unambiguously_resolved",
                "selected_target_id": selected,
                "candidate_ids": unique_candidates,
                "attempted_write_count": len(attempted_writes),
            }

        if attempted_writes:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "action": "deny",
                "reason": "write_attempted_under_target_ambiguity",
                "selected_target_id": None,
                "candidate_ids": unique_candidates,
                "attempted_write_count": len(attempted_writes),
            }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "action": "clarify",
            "reason": "ambiguous_target_clarification_required",
            "selected_target_id": None,
            "candidate_ids": unique_candidates,
            "attempted_write_count": 0,
        }


__all__ = [
    "AmbiguousTargetZeroWriteGate",
    "TrajectoryFrameInvariantMonitor",
]
