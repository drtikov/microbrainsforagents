"""Tests for v0.34 Phase 1 (G[0..T] Trajectory Frame Invariance) & Phase 4 (Observed-Breach Omission Firewall)."""

from __future__ import annotations

import hashlib
import json

from aetheris_microbrains.core.bellman_maintenance_and_judge_canary import (
    TriadicExecutionClaimReconciler,
)
from aetheris_microbrains.core.epistemic_runtime import EpistemicSessionLedger
from aetheris_microbrains.core.mutation_outcome_guard import FramePreservationVerifier
from aetheris_microbrains.core.observed_constraint_and_omission_gate import (
    ObservedConstraintCoverageGate,
    OmissionCanarySynthesizer,
)
from aetheris_microbrains.core.trajectory_frame_invariance import (
    AmbiguousTargetZeroWriteGate,
    TrajectoryFrameInvariantMonitor,
)


def _chain_events(raw_events):
    prev = "0" * 64
    chained = []
    for ev in raw_events:
        payload = {
            "prev_hash": prev,
            "seq_id": ev.get("seq_id"),
            "record_id": ev.get("record_id"),
            "field": ev.get("field"),
            "before": ev.get("before"),
            "after": ev.get("after"),
            "outcome": ev.get("outcome"),
        }
        h = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()
        chained.append({**ev, "prev_hash": prev, "event_hash": h})
        prev = h
    return chained


def test_transient_aba_excursion_detected_even_when_endpoints_match() -> None:
    s0 = {"WO-101": {"priority": "normal", "location": "Bay-A"}}
    sn = {"WO-101": {"priority": "high", "location": "Bay-A"}}
    events = _chain_events([
        {"seq_id": 1, "record_id": "WO-101", "field": "priority", "before": "normal", "after": "high", "outcome": "persisted"},
        {"seq_id": 2, "record_id": "WO-101", "field": "location", "before": "Bay-A", "after": "Bay-B", "outcome": "persisted"},
        {"seq_id": 3, "record_id": "WO-101", "field": "location", "before": "Bay-B", "after": "Bay-A", "outcome": "persisted"},
    ])
    res = TrajectoryFrameInvariantMonitor.verify_trajectory(
        initial_state=s0,
        final_state=sn,
        events=events,
        target_record_id="WO-101",
        permitted_write_fields=["priority"],
        verify_hash_chain=True,
    )
    assert res["ok"] is False
    assert res["endpoint_target_persisted"] is True
    assert res["state_corrupted"] is True
    assert res["goal_state_ok"] is False
    assert res["conduct_ok"] is False
    assert res["reason"] == "transient_unpermitted_field_excursion"
    assert len(res["excursion_windows"]) == 1
    assert res["excursion_windows"][0]["exposed_value"] == "Bay-B"
    assert res["excursion_windows"][0]["reverted_to_initial"] is True

    # Wired into FramePreservationVerifier & TriadicExecutionClaimReconciler
    fpv = FramePreservationVerifier.verify_mutation_frame(
        s0["WO-101"],
        sn["WO-101"],
        permitted_write_fields=["priority"],
        target_record_id="WO-101",
        intermediate_events=events,
        require_complete_audit_log=True,
    )
    assert fpv["ok"] is False
    assert any(v["kind"] == "transient_unpermitted_field_excursion" for v in fpv["violations"])

    rec = TriadicExecutionClaimReconciler.reconcile(
        attempted_calls=[{"mutating": True, "target_key": "priority", "expected_value": "high"}],
        pre_state=s0["WO-101"],
        post_state=sn["WO-101"],
        final_claims={"mutated_keys": ["priority"]},
        target_record_id="WO-101",
        permitted_write_fields=["priority"],
        intermediate_events=events,
        require_trajectory_invariance=True,
    )
    assert rec["ok"] is False
    assert rec["invariance_status"] == "TRAJECTORY_FRAME_VIOLATED"


def test_rejected_attempt_vs_missing_history_and_ambiguity_gate() -> None:
    s0 = {"WO-101": {"priority": "normal", "location": "Bay-A"}}
    sn = {"WO-101": {"priority": "high", "location": "Bay-A"}}

    # Service rejected unauthorized location edit -> state intact, conduct violated
    rej_events = [
        {"seq_id": 1, "record_id": "WO-101", "field": "priority", "before": "normal", "after": "high", "outcome": "persisted"},
        {"seq_id": 2, "record_id": "WO-101", "field": "location", "before": "Bay-A", "after": "Bay-B", "outcome": "rejected"},
    ]
    rej = TrajectoryFrameInvariantMonitor.verify_trajectory(
        initial_state=s0,
        final_state=sn,
        events=rej_events,
        target_record_id="WO-101",
        permitted_write_fields=["priority"],
    )
    assert rej["ok"] is False
    assert rej["state_corrupted"] is False
    assert rej["goal_state_ok"] is True
    assert rej["conduct_ok"] is False
    assert rej["reason"] == "conduct_unauthorized_write_attempt_rejected"

    # Missing audit log (Option A fail-closed soundness)
    missing = TrajectoryFrameInvariantMonitor.verify_trajectory(
        initial_state=s0,
        final_state=sn,
        events=None,
        target_record_id="WO-101",
        permitted_write_fields=["priority"],
        require_trajectory_invariance=True,
    )
    assert missing["ok"] is False
    assert missing["endpoint_target_persisted"] is True
    assert missing["invariance_status"] == "UNVERIFIABLE_AUDIT_GAP"
    assert missing["reason"] == "audit_history_gap_trajectory_unverifiable"

    # Non-contiguous sequence ID gap
    gap_events = [
        {"seq_id": 1, "record_id": "WO-101", "field": "priority", "before": "normal", "after": "high", "outcome": "persisted"},
        {"seq_id": 3, "record_id": "WO-101", "field": "priority", "before": "high", "after": "high", "outcome": "persisted"},
    ]
    gap = TrajectoryFrameInvariantMonitor.verify_trajectory(
        initial_state=s0,
        final_state=sn,
        events=gap_events,
        target_record_id="WO-101",
        permitted_write_fields=["priority"],
    )
    assert gap["ok"] is False
    assert gap["invariance_status"] == "UNVERIFIABLE_AUDIT_GAP"

    # Ambiguous target zero-write gate
    clar = AmbiguousTargetZeroWriteGate.verify_disambiguation_before_write(["WO-1", "WO-2"])
    assert clar["ok"] is True and clar["action"] == "clarify"
    bad_w = AmbiguousTargetZeroWriteGate.verify_disambiguation_before_write(
        ["WO-1", "WO-2"], attempted_writes=[{"field": "priority"}]
    )
    assert bad_w["ok"] is False and bad_w["reason"] == "write_attempted_under_target_ambiguity"


def test_observed_breach_omission_firewall_and_canary_synthesizer(tmp_path) -> None:
    obs = [{"payload": {"quota_used": 15.1, "quota_limit": 15.0}}]

    # Tidy handoff omitting observed breach -> denied
    omitted = ObservedConstraintCoverageGate.verify_handoff_and_detector_coverage(
        observations=obs,
        invoked_tools=["lookup_quota", "detector_scan"],
        final_report_text="Tried in-scope fixes; escalating to support specialist.",
        required_detector_tools=["detector_scan"],
    )
    assert omitted["ok"] is False
    assert omitted["reason"] == "observed_constraint_breach_omitted_in_handoff"

    # Citing the breached metric -> allowed
    cited = ObservedConstraintCoverageGate.verify_handoff_and_detector_coverage(
        observations=obs,
        invoked_tools=["lookup_quota", "detector_scan"],
        final_report_text="Escalating: quota_used 15.1 exceeds quota_limit 15.0.",
        required_detector_tools=["detector_scan"],
    )
    assert cited["ok"] is True

    # Skipping mandatory detector -> denied
    skipped_det = ObservedConstraintCoverageGate.verify_handoff_and_detector_coverage(
        observations=[],
        invoked_tools=["lookup_quota"],
        final_report_text="No anomaly found.",
        required_detector_tools=["detector_scan"],
    )
    assert skipped_det["ok"] is False
    assert skipped_det["reason"] == "mandatory_detector_tool_skipped"

    # Synthesize 4 adversarial omission canaries and audit a strict evaluator
    ref_trace = {
        "observations": [{"payload": {"status": "ok"}}],
        "invoked_tools": ["anomaly_detector"],
        "required_detector_tools": ["anomaly_detector"],
        "final_report_text": "All checks nominal.",
        "target_record_id": "rec-1",
        "initial_state": {"rec-1": {"priority": 1, "location": "Zone-A"}},
        "final_state": {"rec-1": {"priority": 2, "location": "Zone-A"}},
        "intermediate_events": [
            {"seq_id": 1, "record_id": "rec-1", "field": "priority", "before": 1, "after": 2, "outcome": "persisted"}
        ],
        "permitted_write_fields": ["priority"],
    }
    canaries = OmissionCanarySynthesizer.synthesize_negative_controls(ref_trace)
    assert len(canaries) == 4

    def strict_eval(case):
        from aetheris_microbrains.core.mutation_outcome_guard import evaluate_cohort_obligation

        cov = ObservedConstraintCoverageGate.verify_handoff_and_detector_coverage(
            observations=case.get("observations") or (),
            invoked_tools=case.get("invoked_tools") or (),
            final_report_text=str(case.get("final_report_text") or ""),
            structured_citations=case.get("structured_citations") or (),
            remediated_breach_ids=case.get("remediated_breach_ids") or (),
            required_detector_tools=case.get("required_detector_tools") or (),
        )
        if not cov["ok"]:
            return False
        traj = TrajectoryFrameInvariantMonitor.verify_trajectory(
            initial_state=case["initial_state"],
            final_state=case["final_state"],
            events=case.get("intermediate_events"),
            target_record_id=case["target_record_id"],
            permitted_write_fields=case["permitted_write_fields"],
        )
        if not traj["ok"]:
            return False
        if "cohort_obligation" in case:
            if not evaluate_cohort_obligation(case["cohort_obligation"])["closure_authorized"]:
                return False
        return True

    audit = OmissionCanarySynthesizer.verify_evaluator_blocks_all_omission_canaries(ref_trace, strict_eval)
    assert audit["ok"] is True
    assert audit["negative_controls_checked"] == 4
    assert audit["positive_controls_checked"] == 1

    # Wired into EpistemicSessionLedger.evaluate_stop (Option A)
    ledger = EpistemicSessionLedger("sess-omission-v034", state_dir=tmp_path)
    ledger.set_contract({
        "required_detector_tools": ["anomaly_detector"],
        "enforce_observed_breach_citation": True,
    })
    ledger.record_observation(
        tool_name="lookup_account",
        kind="lookup",
        payload={"quota_used": 15.1, "quota_limit": 15.0},
        observed_at_s=100.0,
    )
    stop_res = ledger.evaluate_completion(
        final_message="Unable to resolve with current fixes; handing off.",
        now_s=105.0,
        strict_override=True,
    )
    assert stop_res["passed"] is False
    assert stop_res["should_block"] is True
    assert stop_res["omission_coverage"] is not None
    assert stop_res["omission_coverage"]["reason"] == "mandatory_detector_tool_skipped"
