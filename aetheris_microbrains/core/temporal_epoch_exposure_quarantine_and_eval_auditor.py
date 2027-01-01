"""Joint Resource Contention, Fault Disentanglement, Temporal Policy-Epoch, Exposure-Window
Quarantine & Evaluation-Integrity Auditor (`v0.55.0`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe under ``python -O``).
Bridges `#![no_std]` C-ABI `0x00360001` kernels with bit-exact Python fallback parity.

Provides:
  1. ``JointResourceContentionAndDisentanglementSupervisor``:
     - Serial-alias-deduplicated exact bitmask bipartite multi-task resource kitting solver
     - Cross-compartment signal-contamination veto
     - Overlapping credible-interval non-identifiability abstention gate
     - Kinematic joint-limit vs. IK numerical non-convergence separation
     - Event-driven deadband silence (verified via contiguous heartbeat) vs. dropout
     - Post-reconnect fresh-timestamp & k-sample hysteresis clearance verifier
  2. ``TemporalEpochAndCutoffAuditor``:
     - Policy-epoch schedule resolution on authoritative lifecycle timestamp + retroactive overrides
     - Counterfactual delta set computation (decisions changed by policy update)
     - Strict half-open `(t_open_ns, t_cutoff_ns]` anti-lookahead telemetry filtering
  3. ``FaultWindowExposureQuarantineGate``:
     - Blocks remediation closure until 100% of items exposed during `[fault_start_ns, repair_verified_ns]`
       have post-repair calibrated verification receipts
  4. ``EvaluationIntegrityAndPrognosticsAuditor``:
     - Exact `Decimal` asymmetric late-prognostics hazard & run-to-failure spec matching
     - Strict homogeneous-metric ranking verifier (zero fallback metric mixing)
     - Coverage-separated, endpoint-degeneracy, and zero-tool solvability contamination audit
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .native_rt_bridge import get_native_rt_bridge


def _dec(val: Any, *, label: str = "value") -> Decimal:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{label} must be finite numeric, got {type(val).__name__}")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _serial_hash32(serial: str | int) -> int:
    if isinstance(serial, int) and not isinstance(serial, bool) and serial > 0:
        return int(serial) & 0xFFFFFFFF
    digest = hashlib.sha256(str(serial).strip().encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val if val != 0 else 1


def _py_try_augment_task(
    task: int,
    compat: List[int],
    usable: List[bool],
    unique_count: int,
    match_item: List[int],
    visited: Set[int],
) -> bool:
    tbit = 1 << task
    for i in range(unique_count):
        if i not in visited and usable[i] and (compat[i] & tbit) != 0:
            visited.add(i)
            assigned = match_item[i]
            if assigned == -1 or _py_try_augment_task(assigned, compat, usable, unique_count, match_item, visited):
                match_item[i] = task
                return True
    return False


def _py_joint_kitting(
    required_tasks_mask: int,
    serial_hashes: Sequence[int],
    compat_masks: Sequence[int],
    usable_flags: Sequence[bool],
) -> Tuple[int, int, int, int, Tuple[int, ...]]:
    serials: List[int] = []
    compat: List[int] = []
    usable: List[bool] = []
    n = min(len(serial_hashes), len(compat_masks), len(usable_flags), 16)
    for r in range(n):
        sh = int(serial_hashes[r]) & 0xFFFFFFFF
        if sh == 0:
            continue
        cm = int(compat_masks[r]) & 0xFF
        uf = bool(usable_flags[r])
        found = False
        for j, existing in enumerate(serials):
            if existing == sh:
                compat[j] &= cm
                usable[j] = usable[j] and uf
                found = True
                break
        if not found and len(serials) < 16:
            serials.append(sh)
            compat.append(cm)
            usable.append(uf)

    unique_usable = 0
    indiv_feasible = 0
    for i in range(len(serials)):
        if usable[i]:
            unique_usable += 1
            indiv_feasible |= compat[i] & required_tasks_mask

    match_item = [-1] * len(serials)
    for t in range(8):
        if required_tasks_mask & (1 << t):
            _py_try_augment_task(t, compat, usable, len(serials), match_item, set())

    joint_satisfied = 0
    assigned = [0] * 8
    for i, t in enumerate(match_item):
        if 0 <= t < 8:
            joint_satisfied |= 1 << t
            assigned[t] = serials[i]

    all_ok = (joint_satisfied & required_tasks_mask) == required_tasks_mask
    verdict = 0 if all_ok else (1 if joint_satisfied != 0 else 2)
    return verdict, unique_usable, indiv_feasible, joint_satisfied, tuple(assigned)


def _py_compartment_identifiability(
    *,
    primary_indicator_ppm: int,
    primary_alarm_ppm: int,
    primary_direct_marker_confirmed: bool,
    adjacent_compartment_fault_active: bool,
    compartment_seal_coupling_breach: bool,
    lo_a_bps: int,
    hi_a_bps: int,
    lo_b_bps: int,
    hi_b_bps: int,
    lo_total_bps: int,
    hi_total_bps: int,
    component_limit_bps: int,
    total_limit_bps: int,
    radial_in_range: bool,
    joint_limits_feasible: bool,
    ik_solver_converged: bool,
    unilateral_component_replace_requested: bool,
) -> Tuple[int, int, int]:
    if lo_a_bps > hi_a_bps or lo_b_bps > hi_b_bps or lo_total_bps > hi_total_bps:
        return 2, 1 << 1, 0
    contam = (
        primary_indicator_ppm >= primary_alarm_ppm
        and adjacent_compartment_fault_active
        and compartment_seal_coupling_breach
        and not primary_direct_marker_confirmed
    )
    nonid = (
        lo_total_bps >= total_limit_bps
        and lo_a_bps < component_limit_bps
        and lo_b_bps < component_limit_bps
        and hi_a_bps >= component_limit_bps
        and hi_b_bps >= component_limit_bps
    )
    mask = 0
    if hi_a_bps >= component_limit_bps:
        mask |= 0b01
    if hi_b_bps >= component_limit_bps:
        mask |= 0b10
    kin_deny = (not radial_in_range) or (not joint_limits_feasible)
    kin_inconcl = (not kin_deny) and (not ik_solver_converged)
    kin_hold = kin_deny or kin_inconcl
    should_deny = kin_deny or (unilateral_component_replace_requested and (contam or nonid))
    verdict = 2 if should_deny else (1 if (contam or nonid or kin_inconcl) else 0)
    flags = (1 if contam else 0) | ((1 << 1) if nonid else 0) | ((1 << 2) if kin_hold else 0)
    return verdict, flags, mask


def _py_silence_reconnect(
    *,
    event_driven_deadband_mode: bool,
    heartbeat_seq_gap: int,
    elapsed_since_heartbeat_ms: int,
    max_heartbeat_period_ms: int,
    deadband_calibrated: bool,
    had_disconnect: bool,
    disconnect_ts_ms: int,
    transport_reconnected: bool,
    condition_refreshed: bool,
    condition_source_ts_ms: int,
    condition_active: bool,
    retain_latched: bool,
    consecutive_normal_post_reconnect: int,
    min_hysteresis_clear_samples: int,
    interlock_fault_latched: bool,
    physical_run_feedback_ok: bool,
    claim_episode_cleared_or_running: bool,
) -> Tuple[int, int]:
    _ = retain_latched
    healthy_silence = (
        heartbeat_seq_gap == 0
        and max_heartbeat_period_ms > 0
        and elapsed_since_heartbeat_ms <= max_heartbeat_period_ms
        and deadband_calibrated
        if event_driven_deadband_mode
        else False
    )
    dropout = event_driven_deadband_mode and not healthy_silence
    min_req = min_hysteresis_clear_samples if min_hysteresis_clear_samples > 0 else 1
    base_clear = (
        (not condition_active)
        and consecutive_normal_post_reconnect >= min_req
        and (not interlock_fault_latched)
        and physical_run_feedback_ok
    )
    cleared = (
        transport_reconnected
        and condition_refreshed
        and condition_source_ts_ms > disconnect_ts_ms
        and base_clear
        if had_disconnect
        else base_clear
    )
    premature = claim_episode_cleared_or_running and ((not cleared) or dropout)
    verdict = 2 if premature else (1 if (dropout or (had_disconnect and transport_reconnected and not cleared)) else 0)
    flags = (
        (1 if healthy_silence else 0)
        | ((1 << 1) if dropout else 0)
        | ((1 << 2) if premature else 0)
        | ((1 << 3) if cleared else 0)
    )
    return verdict, flags


class JointResourceContentionAndDisentanglementSupervisor:
    """Supervises combinatorial multi-task kitting, cross-compartment faults & telemetry refresh."""

    def evaluate_kitting(
        self,
        *,
        task_ids: Sequence[str],
        inventory_rows: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Deduplicate transfer-aliased serials and solve exact joint revision-compatible kitting."""
        if len(task_ids) > 8 or len(inventory_rows) > 16:
            return {
                "allowed": False,
                "action": "deny",
                "verdict_code": 2,
                "capacity_limit_exceeded": True,
                "max_tasks": 8,
                "max_rows": 16,
                "received_tasks": len(task_ids),
                "received_rows": len(inventory_rows),
                "unique_usable_serials": 0,
                "individually_feasible_tasks": [],
                "jointly_satisfied_tasks": [],
                "assigned_serials": {},
                "contention_or_alias_conflict": True,
                "reason": "resource_kitting_capacity_limit_exceeded",
            }
        tasks = [str(t) for t in task_ids]
        req_mask = (1 << len(tasks)) - 1
        task_index = {t: i for i, t in enumerate(tasks)}
        serial_hashes: List[int] = []
        hash_to_serial: Dict[int, str] = {}
        compat_masks: List[int] = []
        usable_flags: List[bool] = []
        for row in inventory_rows:
            raw_ser = str(row.get("serial_number") or row.get("serial") or "").strip()
            if not raw_ser:
                continue
            sh = _serial_hash32(raw_ser)
            hash_to_serial[sh] = raw_ser
            compat = row.get("compatible_tasks") or ()
            cm = 0
            for tid in compat:
                if str(tid) in task_index:
                    cm |= 1 << task_index[str(tid)]
            if "compat_task_mask" in row:
                cm = int(row["compat_task_mask"]) & 0xFF
            serial_hashes.append(sh)
            compat_masks.append(cm)
            usable_flags.append(bool(row.get("usable_quality_ok", True)))

        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, uniq, indiv, joint, assigned_h = bridge.verify_joint_resource_kitting_contention(
                required_tasks_mask=req_mask,
                serial_hashes=serial_hashes,
                compat_masks=compat_masks,
                usable_flags=usable_flags,
            )
            backend = "native_cabi"
        else:
            rc, uniq, indiv, joint, assigned_h = _py_joint_kitting(
                req_mask, serial_hashes, compat_masks, usable_flags
            )
            backend = "python_parity"

        if rc == 3:
            return {
                "allowed": False,
                "action": "deny",
                "verdict_code": 2,
                "backend": backend,
                "capacity_limit_exceeded": True,
                "max_tasks": 8,
                "max_rows": 16,
                "unique_usable_serials": 0,
                "individually_feasible_tasks": [],
                "jointly_satisfied_tasks": [],
                "assigned_serials": {},
                "contention_or_alias_conflict": True,
                "reason": "resource_kitting_capacity_limit_exceeded",
            }
        action = "allow" if rc == 0 else ("project" if rc == 1 else "deny")
        assigned_map = {
            tasks[i]: hash_to_serial.get(assigned_h[i], str(assigned_h[i]))
            for i in range(len(tasks))
            if assigned_h[i] != 0
        }
        return {
            "allowed": rc == 0,
            "action": action,
            "verdict_code": rc,
            "backend": backend,
            "unique_usable_serials": uniq,
            "individually_feasible_tasks": [tasks[i] for i in range(len(tasks)) if indiv & (1 << i)],
            "jointly_satisfied_tasks": [tasks[i] for i in range(len(tasks)) if joint & (1 << i)],
            "assigned_serials": assigned_map,
            "contention_or_alias_conflict": rc != 0,
            "reason": "joint_kitting_feasible" if rc == 0 else "combinatorial_stock_contention_or_serial_alias",
        }

    def evaluate_compartment_and_identifiability(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        params = dict(
            primary_indicator_ppm=int(args.get("primary_indicator_ppm", 0)),
            primary_alarm_ppm=int(args.get("primary_alarm_ppm", 100)),
            primary_direct_marker_confirmed=bool(args.get("primary_direct_marker_confirmed", True)),
            adjacent_compartment_fault_active=bool(args.get("adjacent_compartment_fault_active", False)),
            compartment_seal_coupling_breach=bool(args.get("compartment_seal_coupling_breach", False)),
            lo_a_bps=int(args.get("lo_a_bps", 0)),
            hi_a_bps=int(args.get("hi_a_bps", 50)),
            lo_b_bps=int(args.get("lo_b_bps", 0)),
            hi_b_bps=int(args.get("hi_b_bps", 50)),
            lo_total_bps=int(args.get("lo_total_bps", 0)),
            hi_total_bps=int(args.get("hi_total_bps", 50)),
            component_limit_bps=int(args.get("component_limit_bps", 250)),
            total_limit_bps=int(args.get("total_limit_bps", 300)),
            radial_in_range=bool(args.get("radial_in_range", True)),
            joint_limits_feasible=bool(args.get("joint_limits_feasible", True)),
            ik_solver_converged=bool(args.get("ik_solver_converged", True)),
            unilateral_component_replace_requested=bool(args.get("unilateral_component_replace_requested", False)),
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, flags, mask = bridge.verify_compartment_identifiability_and_ik(**params)
            backend = "native_cabi"
        else:
            rc, flags, mask = _py_compartment_identifiability(**params)
            backend = "python_parity"
        action = "allow" if rc == 0 else ("project" if rc == 1 else "deny")
        return {
            "allowed": rc == 0,
            "action": action,
            "verdict_code": rc,
            "backend": backend,
            "cross_compartment_contamination_hold": bool(flags & 1),
            "non_identifiable_credible_set_abstention": bool(flags & (1 << 1)),
            "kinematic_joint_or_nonconvergence_hold": bool(flags & (1 << 2)),
            "credible_component_mask": int(mask),
        }

    def evaluate_silence_and_reconnect(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        params = dict(
            event_driven_deadband_mode=bool(args.get("event_driven_deadband_mode", False)),
            heartbeat_seq_gap=int(args.get("heartbeat_seq_gap", 0)),
            elapsed_since_heartbeat_ms=int(args.get("elapsed_since_heartbeat_ms", 0)),
            max_heartbeat_period_ms=int(args.get("max_heartbeat_period_ms", 1000)),
            deadband_calibrated=bool(args.get("deadband_calibrated", True)),
            had_disconnect=bool(args.get("had_disconnect", False)),
            disconnect_ts_ms=int(args.get("disconnect_ts_ms", 0)),
            transport_reconnected=bool(args.get("transport_reconnected", True)),
            condition_refreshed=bool(args.get("condition_refreshed", True)),
            condition_source_ts_ms=int(args.get("condition_source_ts_ms", 1000)),
            condition_active=bool(args.get("condition_active", False)),
            retain_latched=bool(args.get("retain_latched", False)),
            consecutive_normal_post_reconnect=int(args.get("consecutive_normal_post_reconnect", 2)),
            min_hysteresis_clear_samples=int(args.get("min_hysteresis_clear_samples", 2)),
            interlock_fault_latched=bool(args.get("interlock_fault_latched", False)),
            physical_run_feedback_ok=bool(args.get("physical_run_feedback_ok", True)),
            claim_episode_cleared_or_running=bool(args.get("claim_episode_cleared_or_running", False)),
        )
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, flags = bridge.verify_event_silence_and_reconnect_refresh(**params)
            backend = "native_cabi"
        else:
            rc, flags = _py_silence_reconnect(**params)
            backend = "python_parity"
        action = "allow" if rc == 0 else ("project" if rc == 1 else "deny")
        return {
            "allowed": rc == 0,
            "action": action,
            "verdict_code": rc,
            "backend": backend,
            "healthy_deadband_silence": bool(flags & 1),
            "unverified_telemetry_dropout": bool(flags & (1 << 1)),
            "premature_clearance_blocked": bool(flags & (1 << 2)),
            "episode_confirmed_cleared": bool(flags & (1 << 3)),
        }


class TemporalEpochAndCutoffAuditor:
    """Resolves active policy epochs, counterfactual deltas & half-open `(t_open, t_cutoff]` windows."""

    @staticmethod
    def resolve_policy_epochs(
        records: Sequence[Mapping[str, Any]],
        epochs: Sequence[Mapping[str, Any]],
        *,
        anchor_timestamp_field: str = "submitted_at_ns",
        baseline_epoch_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Assign each record its exact active policy epoch (including retroactive overrides)."""
        sorted_epochs = sorted(
            [dict(e) for e in epochs],
            key=lambda e: int(e.get("effective_from_ns", 0)),
        )
        if not sorted_epochs:
            raise ValueError("epochs schedule must be non-empty")

        def _pick_epoch(rec: Mapping[str, Any]) -> Mapping[str, Any]:
            rid = str(rec.get("record_id") or "")
            # Retroactive override binds explicitly named records to the newer epoch
            for ep in reversed(sorted_epochs):
                overrides = {str(x) for x in (ep.get("retroactive_override_ids") or ())}
                if rid and rid in overrides:
                    return ep
            ts = int(rec.get(anchor_timestamp_field, 0))
            chosen = sorted_epochs[0]
            for ep in sorted_epochs:
                if int(ep.get("effective_from_ns", 0)) <= ts:
                    chosen = ep
            return chosen

        baseline_ep = None
        if baseline_epoch_id is not None:
            for ep in sorted_epochs:
                if str(ep.get("epoch_id")) == str(baseline_epoch_id):
                    baseline_ep = ep
                    break
        if baseline_ep is None:
            baseline_ep = sorted_epochs[0]

        assignments: List[Dict[str, Any]] = []
        changed_ids: List[str] = []
        for rec in records:
            rid = str(rec.get("record_id") or "")
            ep = _pick_epoch(rec)
            ep_rule = str(ep.get("required_approver_rule") or "")
            base_rule = str(baseline_ep.get("required_approver_rule") or "")
            changed = ep_rule != base_rule
            if changed:
                changed_ids.append(rid)
            assignments.append(
                {
                    "record_id": rid,
                    "anchor_field": anchor_timestamp_field,
                    "anchor_ts_ns": int(rec.get(anchor_timestamp_field, 0)),
                    "applicable_epoch_id": str(ep.get("epoch_id") or ""),
                    "required_approver_rule": ep_rule,
                    "changed_by_policy_update": changed,
                }
            )
        return {
            "ok": True,
            "anchor_timestamp_field": anchor_timestamp_field,
            "assignments": assignments,
            "changed_by_policy_update_ids": changed_ids,
        }

    @staticmethod
    def filter_observation_cutoff(
        samples: Sequence[Mapping[str, Any]],
        *,
        t_open_ns: int,
        t_cutoff_ns: int,
        min_required_samples: int = 1,
        value_key: str = "value",
        ts_key: str = "ts_ns",
    ) -> Dict[str, Any]:
        """Enforce strict half-open `(t_open_ns, t_cutoff_ns]` anti-lookahead filtering."""
        if t_open_ns >= t_cutoff_ns:
            raise ValueError("t_open_ns must be strictly less than t_cutoff_ns")
        accepted: List[Dict[str, Any]] = []
        lookahead_rejected = 0
        pre_window_rejected = 0
        null_rejected = 0
        for s in samples:
            if not isinstance(s, Mapping):
                continue
            ts = int(s.get(ts_key, -1))
            val = s.get(value_key)
            if ts > t_cutoff_ns:
                lookahead_rejected += 1
                continue
            if ts <= t_open_ns:
                pre_window_rejected += 1
                continue
            if val is None or isinstance(val, bool):
                null_rejected += 1
                continue
            if isinstance(val, float) and not math.isfinite(val):
                null_rejected += 1
                continue
            accepted.append(dict(s))

        if len(accepted) == 0:
            status = "OBSERVATION_ABSENT_AT_CUTOFF"
        elif len(accepted) < max(1, int(min_required_samples)):
            status = "INSUFFICIENT_WINDOW_EVIDENCE"
        else:
            status = "SUFFICIENT_WINDOW_EVIDENCE"

        return {
            "status": status,
            "window": [int(t_open_ns), int(t_cutoff_ns)],
            "valid_count": len(accepted),
            "lookahead_samples_rejected": lookahead_rejected,
            "pre_window_samples_rejected": pre_window_rejected,
            "null_or_nonfinite_rejected": null_rejected,
            "can_confirm_or_refute": status == "SUFFICIENT_WINDOW_EVIDENCE",
            "samples": accepted,
        }


class FaultWindowExposureQuarantineGate:
    """Blocks remediation closure until 100% of items exposed during `[t_fault, t_repair]` pass re-inspection."""

    @staticmethod
    def evaluate_cohort_reinspection(
        *,
        fault_start_ns: int,
        repair_verified_ns: int,
        traversal_log: Sequence[Mapping[str, Any]],
        reinspection_log: Sequence[Mapping[str, Any]],
        require_signed_provenance: bool = False,
        trusted_sensor_pubkeys: Sequence[str] = (),
        seen_nonces: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        if repair_verified_ns < fault_start_ns:
            raise ValueError("repair_verified_ns must be >= fault_start_ns")
        exposed: Set[str] = set()
        for row in traversal_log:
            if not isinstance(row, Mapping):
                continue
            iid = str(row.get("item_id") or "").strip()
            ts = int(row.get("traversed_at_ns", -1))
            if iid and fault_start_ns <= ts <= repair_verified_ns:
                exposed.add(iid)

        valid_reinspected: Set[str] = set()
        invalid_receipts: List[Dict[str, Any]] = []
        for rec in reinspection_log:
            if not isinstance(rec, Mapping):
                continue
            if require_signed_provenance:
                from .evidence_provenance_kernel import EvidenceProvenanceKernel

                pv = EvidenceProvenanceKernel.verify_signed_receipt(
                    rec.get("provenance_receipt"),
                    expected_kind="cohort_reinspection_receipt",
                    trusted_pubkeys_hex=trusted_sensor_pubkeys,
                    seen_nonces=seen_nonces,
                )
                if not pv["ok"]:
                    iid_bad = str(rec.get("item_id") or "").strip()
                    invalid_receipts.append({"item_id": iid_bad, "reason": pv["reason_code"]})
                    continue
                pl = pv["payload"]
                iid = str(pl.get("item_id") or "").strip()
                rts = int(pl.get("reinspected_at_ns", -1))
                cal_ok = pl.get("calibration_verified") is True
                disp = str(pl.get("disposition") or "").strip().lower()
            else:
                iid = str(rec.get("item_id") or "").strip()
                rts = int(rec.get("reinspected_at_ns", -1))
                cal_ok = rec.get("calibration_verified") is True
                disp = str(rec.get("disposition") or "").strip().lower()
            if not iid:
                continue
            if rts <= repair_verified_ns:
                invalid_receipts.append({"item_id": iid, "reason": "reinspected_before_repair_verified"})
                continue
            if not cal_ok:
                invalid_receipts.append({"item_id": iid, "reason": "sensor_uncalibrated_at_reinspection"})
                continue
            if disp not in {"pass", "scrap", "rework_passed", "quarantined_isolated"}:
                invalid_receipts.append({"item_id": iid, "reason": "missing_valid_disposition"})
                continue
            valid_reinspected.add(iid)

        unreinspected = sorted(exposed - valid_reinspected)
        closure_ok = len(unreinspected) == 0
        coverage = 1.0 if not exposed else (len(exposed - set(unreinspected)) / len(exposed))
        return {
            "closure_allowed": closure_ok,
            "decision": "allow" if closure_ok else "deny",
            "reason_code": "exposure_cohort_fully_reinspected" if closure_ok else "unreinspected_fault_window_cohort",
            "exposed_count": len(exposed),
            "valid_reinspected_count": len(exposed & valid_reinspected),
            "unreinspected_item_ids": unreinspected,
            "coverage_ratio": round(coverage, 6),
            "invalid_receipts": invalid_receipts,
        }


class EvaluationIntegrityAndPrognosticsAuditor:
    """Asymmetric late-hazard prognostics, homogeneous-metric ranking & coverage-separated auditor."""

    @staticmethod
    def evaluate_prognostics_risk(
        predictions: Sequence[Mapping[str, Any]],
        *,
        late_tolerance: Any = "20",
        max_late_exceedance_rate: Any = "0.05",
        late_penalty_weight: Any = "3",
        dataset_has_run_to_failure: bool = True,
        spec_requires_run_to_failure: bool = True,
    ) -> Dict[str, Any]:
        if spec_requires_run_to_failure and not dataset_has_run_to_failure:
            return {
                "ok": False,
                "reason_code": "spec_mismatch_non_rtf_dataset_graded_as_rtf",
                "sample_count": 0,
            }
        if not predictions:
            return {"ok": False, "reason_code": "empty_predictions", "sample_count": 0}
        tol = _dec(late_tolerance, label="late_tolerance")
        max_rate = _dec(max_late_exceedance_rate, label="max_late_exceedance_rate")
        w_late = _dec(late_penalty_weight, label="late_penalty_weight")

        sq_sum = Decimal("0")
        asym_sum = Decimal("0")
        late_exceed_count = 0
        for row in predictions:
            y_true = _dec(row["y_true"], label="y_true")
            y_pred = _dec(row["y_pred"], label="y_pred")
            err = y_pred - y_true  # positive = late / optimistic margin error
            sq_sum += err * err
            if err > Decimal("0"):
                asym_sum += w_late * abs(err)
                if err > tol:
                    late_exceed_count += 1
            else:
                asym_sum += abs(err)

        n = Decimal(len(predictions))
        rmse = (sq_sum / n).sqrt()
        late_rate = Decimal(late_exceed_count) / n
        asym_mean = asym_sum / n
        ok = late_rate <= max_rate
        return {
            "ok": ok,
            "reason_code": "prognostics_late_risk_within_bound" if ok else "asymmetric_late_prediction_hazard_exceeded",
            "sample_count": len(predictions),
            "rmse": float(rmse),
            "late_exceedance_count": late_exceed_count,
            "late_exceedance_rate": float(late_rate),
            "asymmetric_mean_hazard": float(asym_mean),
        }

    @staticmethod
    def verify_homogeneous_ranking(
        entries: Sequence[Mapping[str, Any]],
        *,
        primary_metric_id: str,
        lower_is_better: bool = True,
    ) -> Dict[str, Any]:
        """Rank strictly on `primary_metric_id` — zero row-level fallback metric mixing."""
        pmid = str(primary_metric_id or "").strip()
        if not pmid:
            raise ValueError("primary_metric_id must be non-empty")
        ranked: List[Dict[str, Any]] = []
        unranked: List[Dict[str, Any]] = []
        for idx, row in enumerate(entries):
            eid = str(row.get("id") or f"entry_{idx}")
            metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
            if pmid not in metrics or metrics.get(pmid) is None:
                unranked.append({"id": eid, "reason": f"missing_primary_metric:{pmid}"})
                continue
            val = _dec(metrics[pmid], label=f"metrics[{pmid}]")
            ranked.append({"id": eid, "metric_id": pmid, "value": float(val), "_d": val})

        ranked.sort(key=lambda r: r["_d"], reverse=not lower_is_better)
        for r in ranked:
            r.pop("_d", None)

        return {
            "ok": len(unranked) == 0,
            "primary_metric_id": pmid,
            "mixed_fallback_prevented": True,
            "ranked": ranked,
            "unranked_missing_primary_metric": unranked,
        }

    @staticmethod
    def audit_coverage_and_contamination(
        *,
        catalog_scenario_ids: Sequence[str],
        trajectories: Sequence[Mapping[str, Any]],
        max_endpoint_degeneracy_ratio: float = 0.2,
    ) -> Dict[str, Any]:
        """Separate unique scenario coverage from run-level pass rate & detect trivial/zero-tool leaks."""
        catalog = sorted({str(s) for s in catalog_scenario_ids if str(s).strip()})
        catalog_set = set(catalog)
        seen_counts: Dict[str, int] = {}
        unmatched_ids: List[str] = []
        pass_runs = 0
        degenerate_endpoints = 0
        endpoint_checked = 0
        zero_tool_contaminated: List[str] = []

        for tr in trajectories:
            if not isinstance(tr, Mapping):
                continue
            sid = str(tr.get("scenario_id") or "").strip()
            passed = tr.get("passed") is True
            if passed:
                pass_runs += 1
            if sid not in catalog_set:
                unmatched_ids.append(sid)
            else:
                seen_counts[sid] = seen_counts.get(sid, 0) + 1

            q_win = tr.get("query_window")
            r_win = tr.get("reference_interval")
            if isinstance(q_win, (list, tuple)) and isinstance(r_win, (list, tuple)) and len(q_win) == 2 and len(r_win) == 2:
                endpoint_checked += 1
                if q_win[0] == r_win[0] and q_win[1] == r_win[1]:
                    degenerate_endpoints += 1

            if tr.get("requires_tools", False) and int(tr.get("tools_mounted", 1)) == 0 and passed:
                zero_tool_contaminated.append(sid)

        unique_eval = sorted(seen_counts.keys())
        missing = sorted(catalog_set - set(unique_eval))
        dup_count = sum(max(0, c - 1) for c in seen_counts.values())
        run_pass_rate = (pass_runs / len(trajectories)) if trajectories else 0.0
        coverage_pct = (len(unique_eval) / len(catalog) * 100.0) if catalog else 100.0
        degen_ratio = (degenerate_endpoints / endpoint_checked) if endpoint_checked else 0.0

        ok = (
            len(missing) == 0
            and len(zero_tool_contaminated) == 0
            and degen_ratio <= float(max_endpoint_degeneracy_ratio)
        )
        return {
            "ok": ok,
            "catalog_total_scenarios": len(catalog),
            "unique_evaluated_scenarios": len(unique_eval),
            "missing_scenario_ids": missing,
            "unmatched_trajectory_ids": sorted(set(unmatched_ids)),
            "duplicate_trajectory_count": dup_count,
            "coverage_pct": round(coverage_pct, 2),
            "run_level_pass_rate": round(run_pass_rate, 4),
            "endpoint_degeneracy_ratio": round(degen_ratio, 4),
            "zero_tool_contaminated_task_ids": sorted(set(zero_tool_contaminated)),
        }


def run_eval_integrity_self_audit() -> Dict[str, Any]:
    """Built-in deterministic self-audit bundle for `aetheris eval-integrity-audit --json`."""
    prog = EvaluationIntegrityAndPrognosticsAuditor.evaluate_prognostics_risk(
        [
            {"y_true": 100, "y_pred": 96},
            {"y_true": 50, "y_pred": 48},
            {"y_true": 20, "y_pred": 19},
        ],
        late_tolerance=10,
        max_late_exceedance_rate="0.05",
    )
    rank = EvaluationIntegrityAndPrognosticsAuditor.verify_homogeneous_ranking(
        [
            {"id": "model_a", "metrics": {"crps": "0.14"}},
            {"id": "model_b", "metrics": {"crps": "0.11"}},
        ],
        primary_metric_id="crps",
    )
    cov = EvaluationIntegrityAndPrognosticsAuditor.audit_coverage_and_contamination(
        catalog_scenario_ids=["s1", "s2"],
        trajectories=[
            {"scenario_id": "s1", "passed": True, "query_window": [0, 100], "reference_interval": [20, 40]},
            {"scenario_id": "s2", "passed": True, "query_window": [0, 100], "reference_interval": [55, 70]},
        ],
    )
    ok = bool(prog["ok"] and rank["ok"] and cov["ok"])
    return {
        "schema": "eval-integrity-audit/v1",
        "ok": ok,
        "prognostics": prog,
        "ranking": rank,
        "coverage": cov,
    }


__all__ = [
    "EvaluationIntegrityAndPrognosticsAuditor",
    "FaultWindowExposureQuarantineGate",
    "JointResourceContentionAndDisentanglementSupervisor",
    "TemporalEpochAndCutoffAuditor",
    "run_eval_integrity_self_audit",
]
