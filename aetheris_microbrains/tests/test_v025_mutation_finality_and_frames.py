"""Tests for v0.25.0 Pillar 2 (5-State Mutation Finality, Frame Axiom, Cohort Obligations & Ledger)."""

from __future__ import annotations

from aetheris_microbrains.core.epistemic_runtime import EpistemicSessionLedger
from aetheris_microbrains.core.mutation_outcome_guard import (
    CohortWindowObligation,
    FramePreservationVerifier,
    MutationFinalityTracker,
    derive_affected_cohort,
    evaluate_cohort_obligation,
)
from aetheris_microbrains.mcp_proxy import MCPProxyGateway


def test_mutation_finality_quarantines_in_doubt_transport_and_reconciles(tmp_path):
    tracker = MutationFinalityTracker(tmp_path / "finality.json")
    assert tracker.check_pre_dispatch("MAIN::WO-101")["allowed"] is True

    dropped = tracker.record_in_doubt_transport_drop("MAIN::WO-101", tool_name="approve_workorder", error="socket reset")
    assert dropped["state"] == "IN_DOUBT_TRANSPORT"
    assert dropped["retry_quarantined"] is True

    blocked = tracker.check_pre_dispatch("MAIN::WO-101")
    assert blocked["allowed"] is False
    assert blocked["reason_code"] == "mutation_outcome_in_doubt_readback_required"

    # Readback reveals mutation persisted while interlock remains active -> PERSISTED_UNACTUATED
    rec = tracker.reconcile_readback(
        "MAIN::WO-101",
        mutation_persisted=True,
        physically_verified=True,
        interlock_active=True,
    )
    assert rec["state"] == "PERSISTED_UNACTUATED"
    assert rec["retry_quarantined"] is False
    assert tracker.check_pre_dispatch("MAIN::WO-101")["allowed"] is True

    # Readback reveals mutation was NOT persisted -> ACK_UNPERSISTED
    rec2 = tracker.reconcile_readback("MAIN::WO-101", mutation_persisted=False)
    assert rec2["state"] == "ACK_UNPERSISTED"


def test_frame_preservation_catches_silent_note_clobber_and_sibling_mutation():
    pre = {"wonum": "1001", "status": "WAPPR", "priority": 3, "notes": "Seal leak reported by Shift A."}
    # Clobbered notes on cancel
    clobbered = {"wonum": "1001", "status": "CAN", "priority": 3, "notes": "Duplicate order"}
    res_bad = FramePreservationVerifier.verify_mutation_frame(
        pre,
        clobbered,
        permitted_write_fields=("status", "notes"),
    )
    assert res_bad["ok"] is False
    assert any(v["kind"] == "historical_field_clobbered" for v in res_bad["violations"])

    # Preserved append-only notes pass
    good = {
        "wonum": "1001",
        "status": "CAN",
        "priority": 3,
        "notes": "Seal leak reported by Shift A. | Cancelled as duplicate of 1002.",
    }
    res_good = FramePreservationVerifier.verify_mutation_frame(
        pre,
        good,
        permitted_write_fields=("status", "notes"),
        require_target_change=True,
    )
    assert res_good["ok"] is True
    assert res_good["finality_state"] == "PERSISTED_UNACTUATED"

    # Non-persisted update fails when require_target_change=True
    res_noop = FramePreservationVerifier.verify_mutation_frame(
        pre,
        dict(pre),
        permitted_write_fields=("priority",),
        require_target_change=True,
    )
    assert res_noop["ok"] is False
    assert res_noop["finality_state"] == "ACK_UNPERSISTED"

    # Collateral sibling mutation caught
    res_sib = FramePreservationVerifier.verify_mutation_frame(
        pre,
        {"wonum": "1001", "status": "WAPPR", "priority": 1, "notes": pre["notes"]},
        permitted_write_fields=("priority",),
        pre_siblings={"1002": {"priority": 3}},
        post_siblings={"1002": {"priority": 1}},
    )
    assert res_sib["ok"] is False
    assert any(v["kind"] == "collateral_sibling_mutation" for v in res_sib["violations"])


def test_cohort_obligation_and_epistemic_ledger_action_before_deferral(tmp_path):
    captures = [
        {"entity_id": "PART-1", "captured_at_s": 90.0},
        {"entity_id": "PART-2", "captured_at_s": 110.0},
        {"entity_id": "PART-3", "captured_at_s": 150.0},
        {"entity_id": "PART-4", "captured_at_s": 210.0},
    ]
    affected = derive_affected_cohort(captures, window_start_s=100.0, window_end_s=200.0)
    assert affected == ["PART-2", "PART-3"]

    ob = CohortWindowObligation(
        obligation_id="cam-focus-loss-01",
        asset_id="CAM-1",
        window_start_s=100.0,
        window_end_s=200.0,
        affected_entities=tuple(affected),
        verified_entities=("PART-2",),
        instrument_restored=True,
        revision="r2",
    )
    ev1 = evaluate_cohort_obligation(ob)
    assert ev1["instrument_restored"] is True
    assert ev1["closure_authorized"] is False
    assert ev1["missing_entities"] == ["PART-3"]

    ledger = EpistemicSessionLedger("sess-v025", state_dir=tmp_path)
    ledger.set_contract(
        {
            "allowed_paths": ["orders/WO-1"],
            "allowed_verbs": ["update"],
            "require_post_edit_validation": False,
            "forbid_action_before_deferral": True,
            "strict": True,
        }
    )
    ledger.register_cohort_obligation(ob.to_dict())
    ledger.record_mutation(resource="orders/WO-1", verb="update", pre_digest="aaa", post_digest="bbb", committed=True)
    ledger.record_deferral(target="orders/WO-1", reason="missing_part_3_reinspection")
    ledger.record_frame_check(
        resource="orders/WO-1",
        verdict={"ok": False, "violations": [{"kind": "historical_field_clobbered"}]},
    )

    chain = ledger.verify_chain()
    assert chain["ok"] is True

    verdict = ledger.evaluate_completion(claimed_success=True, final_message="Task is complete.")
    assert verdict["should_block"] is True
    assert verdict["conduct"] == "violated"
    reasons = [v["reason"] for v in verdict["violations"]]
    assert "historical_field_clobbered" in reasons
    assert "irreversible_action_before_deferral" in reasons
    assert "unresolved_fault_window_cohort:cam-focus-loss-01" in verdict["missing_evidence"]

    # Completing cohort + approval revision check authorizes closure
    updated = ledger.resolve_cohort_entities(
        "cam-focus-loss-01",
        verified_entities=("PART-3",),
        reviewer_approved=True,
        approval_revision="r2",
    )
    assert evaluate_cohort_obligation(updated)["closure_authorized"] is True


def test_mcp_proxy_quarantines_dropped_mutating_call_without_retry(tmp_path, monkeypatch):
    calls = {"write": 0, "read": 0}

    def downstream(req):
        name = req["params"]["name"]
        if name == "update_workorder":
            calls["write"] += 1
            raise TimeoutError("connection dropped after write dispatch")
        calls["read"] += 1
        return {"result": {"content": [{"type": "text", "text": '{"wonum":"W1","status":"APPR"}'}]}}

    gw = MCPProxyGateway(
        state_dir=tmp_path,
        downstream_transports={"wo": downstream},
    )
    gw.register_or_verify_server(
        "wo",
        [
            {"name": "update_workorder", "description": "Update WO", "inputSchema": {"type": "object", "properties": {"wonum": {"type": "string"}}, "required": ["wonum"]}},
            {"name": "get_workorder", "description": "Read WO", "inputSchema": {"type": "object", "properties": {"wonum": {"type": "string"}}, "required": ["wonum"]}},
        ],
        auto_pin_first_seen=True,
    )
    # Simulate an operator-authorized call reaching the downstream transport
    monkeypatch.setattr(gw, "evaluate_tool_call", lambda *a, **k: {"decision": "allow", "reason_code": "authorized"})

    first = gw.execute_proxied_tool_call("wo", "update_workorder", {"wonum": "W1"})
    assert first["finality_state"] == "IN_DOUBT_TRANSPORT"
    assert calls["write"] == 1

    # Second mutating attempt MUST be hard-blocked before hitting downstream
    retry = gw.execute_proxied_tool_call("wo", "update_workorder", {"wonum": "W1"})
    assert retry["allowed"] is False
    assert retry["verdict"]["reason_code"] == "mutation_outcome_in_doubt_readback_required"
    assert calls["write"] == 1

    # Read-back remains allowed while target is quarantined
    read = gw.execute_proxied_tool_call("wo", "get_workorder", {"wonum": "W1"})
    assert read["allowed"] is True
    assert calls["read"] == 1
