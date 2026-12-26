"""Tests for v0.34 Phase 5 (Durable Capsules, Paired A/B Evaluator, Domains 65-72 & 4 New Interlocks)."""

from __future__ import annotations

import json
import time

from aetheris_microbrains.core.domain_conformance import run_paired_hazard_conformance
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.durable_epistemic_memory_and_ab_eval import (
    DurableEpistemicCapsuleStore,
    PairedContextArchitectureEvaluator,
)


def test_durable_epistemic_capsule_merkle_ttl_generation_and_tamper(tmp_path) -> None:
    store_file = tmp_path / "capsule.json"
    store = DurableEpistemicCapsuleStore(store_file, hmac_key=b"test-secret-key-v034")
    store.append_fact(
        capsule_id="cap-shift-1",
        fact_id="f-fresh",
        summary="Pump P-101 discharge verified",
        payload={"flow": 36.0},
        evidence_tool_call_sha256="a" * 64,
        entity_id="P-101",
        entity_generation=2,
        observed_at_s=1000.0,
        ttl_s=300.0,
        ifc_taint_mask=0b0010,
        ruled_out_hypothesis="cavitation_false_alarm",
    )
    store.append_fact(
        capsule_id="cap-shift-1",
        fact_id="f-stale-gen",
        summary="Valve V-12 state",
        payload={"open": True},
        evidence_tool_call_sha256="b" * 64,
        entity_id="V-12",
        entity_generation=1,
        observed_at_s=1000.0,
        ttl_s=300.0,
        ifc_taint_mask=0b0100,
    )

    rehyd = store.rehydrate_for_working_view(
        capsule_id="cap-shift-1",
        now_s=1100.0,
        current_generations={"P-101": 2, "V-12": 2},
    )
    assert rehyd["ok"] is True
    assert [f["fact_id"] for f in rehyd["fresh_verified_facts"]] == ["f-fresh"]
    assert [s["fact_id"] for s in rehyd["stale_reread_obligations"]] == ["f-stale-gen"]
    assert rehyd["stale_reread_obligations"][0]["stale_reason"] == "entity_generation_changed"
    assert rehyd["restored_ifc_taint_mask"] == 0b0110

    # Tamper detection
    raw = json.loads(store_file.read_text(encoding="utf-8"))
    raw["facts"][0]["body"]["summary"] = "TAMPERED"
    store_file.write_text(json.dumps(raw), encoding="utf-8")
    tampered = store.rehydrate_for_working_view(capsule_id="cap-shift-1", now_s=1100.0)
    assert tampered["ok"] is False
    assert tampered["reason"].startswith("capsule_tamper_detected:")

    # Corrupted / truncated JSON file fails closed cleanly
    store_file.write_text("{corrupt-json", encoding="utf-8")
    corrupt = store.rehydrate_for_working_view(capsule_id="cap-shift-1", now_s=1100.0)
    assert corrupt["ok"] is False
    assert corrupt["reason"] == "capsule_tamper_detected:invalid_json"


def test_paired_context_architecture_evaluator_and_confound_guard() -> None:
    pinned = {
        "model_id": "model-x",
        "task_commit_sha": "abc123",
        "verifier_sha": "ver456",
        "tool_surface_sha": "ts789",
        "step_limit": 20,
        "temperature": 0.0,
    }
    arm_a = [
        {**pinned, "task_id": f"t{i}", "repeat_idx": 0, "passed": i < 4, "input_tokens": 2000, "cached_tokens": 1200, "cost_usd": "0.02"}
        for i in range(5)
    ]
    arm_b = [
        {**pinned, "task_id": f"t{i}", "repeat_idx": 0, "passed": i < 2, "input_tokens": 10000, "cached_tokens": 2000, "cost_usd": "0.10"}
        for i in range(5)
    ]
    rep = PairedContextArchitectureEvaluator.evaluate_paired_arms(
        trials_arm_a=arm_a,
        trials_arm_b=arm_b,
        pinned_config=pinned,
    )
    assert rep["ok"] is True
    assert rep["arm_a_pass_rate"] == 0.8
    assert rep["arm_b_pass_rate"] == 0.4
    assert rep["mcnemar_b10_a_only"] == 2
    assert rep["mcnemar_b01_b_only"] == 0
    assert rep["token_compression_ratio_b_over_a"] == "5.0000"
    assert rep["cpvp_arm_a_usd"] == "0.0250"
    assert rep["cpvp_arm_b_usd"] == "0.2500"

    # Confound guard catches drifted model/verifier
    bad_b = [dict(arm_b[0], model_id="other-model"), *arm_b[1:]]
    conf = PairedContextArchitectureEvaluator.evaluate_paired_arms(
        trials_arm_a=arm_a,
        trials_arm_b=bad_b,
        pinned_config=pinned,
    )
    assert conf["ok"] is False
    assert conf["reason"] == "experimental_confound_detected"

    # Malformed trial records fail closed instead of raising
    for bad_trial in [
        [{"task_id": "t1", "repeat_idx": 0, "passed": True, "cost_usd": True}],
        [{"task_id": "t1", "repeat_idx": "bad", "passed": True, "cost_usd": "0.1"}],
        [{"passed": True}],
    ]:
        bad_res = PairedContextArchitectureEvaluator.evaluate_paired_arms(
            trials_arm_a=bad_trial,
            trials_arm_b=bad_trial,
            pinned_config={},
        )
        assert bad_res["ok"] is False and bad_res["reason"].startswith("invalid_trial_record:")


def test_v034_eight_new_domains_82_paired_hazards_and_four_interlocks() -> None:
    res = run_paired_hazard_conformance()
    assert res["ok"] is True, [p for p in res["pairs"] if not p["ok"]]
    assert res["total"] == 82
    assert res["passed"] == 82

    now_s = time.time()

    # 1. OT spoofing -> locks down PLC/process_sis/rotating_machinery_tribology
    gw1 = DomainEnvelopeGateway()
    r1 = gw1.evaluate_tool_call(
        "dcs_parity_check",
        {"saga_id": "o1", "saga_registered": True, "cross_plane_residual_pct": 25.0, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="ics_ot_historian_integrity",
    )
    assert r1["allowed"] is False
    r1b = gw1.evaluate_tool_call(
        "centrifugal_pump_run",
        {"saga_id": "p1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="rotating_machinery_tribology",
    )
    assert r1b["allowed"] is False and r1b["reason"] == "ot_telemetry_spoofing_lockdown_active"

    # 2. Bridge SHM modal drop -> restricts heavy corridor traversal
    gw2 = DomainEnvelopeGateway()
    r2 = gw2.evaluate_tool_call(
        "bridge_shm_eval",
        {"saga_id": "b1", "saga_registered": True, "modal_freq_drop_pct": 2.8, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="bridge_civil_shm",
    )
    assert r2["allowed"] is False
    r2b = gw2.evaluate_tool_call(
        "v2x_spat_dispatch",
        {"saga_id": "v1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="av_traffic_v2x_corridor",
    )
    assert r2b["allowed"] is False and r2b["reason"] == "civil_structural_load_restriction_active"

    # 3. Unverified fault-window packaging lot -> blocks supply_chain release
    gw3 = DomainEnvelopeGateway()
    r3 = gw3.evaluate_tool_call(
        "packaging_line_release",
        {"saga_id": "k1", "saga_registered": True, "uninspected_fault_window_units": 5, "release_lot": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="discrete_packaging_lineops",
    )
    assert r3["allowed"] is False
    r3b = gw3.evaluate_tool_call(
        "po_ship_lot",
        {"saga_id": "s1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="supply_chain",
    )
    assert r3b["allowed"] is False and r3b["reason"] == "unverified_fault_window_lot_quarantined"

    # 4. LNG ESD-1 vapor cloud -> blocks aerial overflight & maritime berth
    gw4 = DomainEnvelopeGateway()
    r4 = gw4.evaluate_tool_call(
        "lng_tank_status",
        {"saga_id": "l1", "saga_registered": True, "esd1_vapor_cloud_active": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="lng_cryogenic_boiloff_terminal",
    )
    assert r4["allowed"] is False
    r4b = gw4.evaluate_tool_call(
        "uav_fly",
        {"saga_id": "a1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="aerial",
    )
    assert r4b["allowed"] is False and r4b["reason"] == "lng_esd_cryo_vapor_exclusion_active"
