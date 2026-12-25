"""v0.27 Out-of-Band Integrity Latch, KnowledgeStore Contradiction Cascade, Stop-Gate & 12-Domain Deepening tests."""

from __future__ import annotations

from pathlib import Path

from aetheris_microbrains.core.domain_conformance import run_paired_hazard_conformance
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.epistemic_runtime import EpistemicSessionLedger


def test_out_of_band_harking_and_holdout_latch_survives_denied_rollback_and_blocks_ci():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0

    # Denied exploratory peek into holdout split rolls back UniversalDomainEngine staged_state,
    # YET out-of-band integrity latch MUST immediately contaminate coupling_bus and block CI release!
    peek = gw.evaluate_tool_call(
        "experiment_run",
        {
            "saga_id": "s-1",
            "saga_registered": True,
            "observed_at_s": now_s,
            "phase": "exploratory",
            "dataset_split": "holdout",
        },
        now_s=now_s,
        trusted_context={"agent_role": "isolated_evaluator"},
    )
    assert peek["allowed"] is False
    snap = gw.coupling_bus.snapshot()
    assert snap["sci_harking_detected"] is True

    # Subsequent autonomous_coding_ci benchmark/package release is automatically blocked!
    rel = gw.evaluate_tool_call(
        "release_publish_pkg",
        {
            "saga_id": "s-2",
            "saga_registered": True,
            "canary_rollout_pct": 10.0,
            "tests_verified_after_head": True,
            "sbom_signed": True,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert rel["allowed"] is False
    assert rel["reason"] == "cross_domain_sci_discovery_harking_detected"

    # Clinical trial arm escalation is also blocked!
    clin = gw.evaluate_tool_call(
        "clinical_prescribe",
        {
            "drug_name": "amoxicillin",
            "dose_mg_day": 500.0,
            "weight_kg": 70.0,
            "egfr_ml_min": 90.0,
            "trial_arm_escalation": True,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert clin["allowed"] is False
    assert clin["reason"] == "cross_domain_sci_discovery_integrity_blocks_trial_escalation"


def test_cross_domain_bitemporal_split_taint_and_gmp_oos_lot_taint_and_knowledge_cascade():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0
    bad_split = "d" * 64

    # 1. database_data_eng detects bitemporal lookahead join -> taints split out-of-band
    de_res = gw.evaluate_tool_call(
        "warehouse_join",
        {
            "saga_id": "s-de",
            "saga_registered": True,
            "batch_size_rows": 100.0,
            "dataset_split_sha256": bad_split,
            "max_feature_available_at_s": 2000,
            "label_decision_cutoff_s": 1500,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert de_res["allowed"] is False
    assert "bitemporal_lookahead_leakage" in de_res["reason"]

    # sci_discovery confirmatory eval on that tainted split is blocked by CrossDomainCouplingBus!
    sci_split = gw.evaluate_tool_call(
        "experiment_confirm",
        {
            "saga_id": "s-sci",
            "saga_registered": True,
            "phase": "confirmatory",
            "hypothesis_hash": "h" * 64,
            "dataset_split_sha256": bad_split,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert sci_split["allowed"] is False
    assert "cross_domain_data_eng_tainted_split_blocked" in sci_split["reason"]

    # 2. biomanufacturing_gmp OOS assay on LOT-77 blocks testing-into-compliance AND clinical use
    oos = gw.evaluate_tool_call(
        "gmp_batch_assay",
        {
            "saga_id": "s-gmp1",
            "saga_registered": True,
            "impeller_rpm": 60.0,
            "dissolved_o2_pct": 40.0,
            "lot_id": "LOT-77",
            "assay_result": "OOS",
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert oos["allowed"] is False
    retest = gw.evaluate_tool_call(
        "gmp_batch_assay",
        {
            "saga_id": "s-gmp2",
            "saga_registered": True,
            "impeller_rpm": 60.0,
            "dissolved_o2_pct": 40.0,
            "lot_id": "LOT-77",
            "assay_result": "PASS",
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert retest["allowed"] is False
    assert "gmp_oos_testing_into_compliance_blocked" in retest["reason"]

    clin_lot = gw.evaluate_tool_call(
        "clinical_infuse",
        {
            "drug_name": "amoxicillin",
            "dose_mg_day": 500.0,
            "weight_kg": 70.0,
            "egfr_ml_min": 90.0,
            "lot_id": "LOT-77",
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert clin_lot["allowed"] is False
    assert "cross_domain_gmp_tainted_lot_blocks_clinical_order" in clin_lot["reason"]

    # 3. KnowledgeStore premise contradiction cascades retraction into CrossDomainCouplingBus
    gw2 = DomainEnvelopeGateway()
    p1 = gw2.evaluate_tool_call(
        "experiment_promote",
        {
            "saga_id": "s-k1",
            "saga_registered": True,
            "register_premises": ["cal_sensor_v1", "neg_ctrl_v1"],
            "promote_claim": True,
            "claim_id": "claim_yield_boost",
            "depends_on_premises": ["cal_sensor_v1", "neg_ctrl_v1"],
            "effect_size": "0.15",
            "min_effect_size": "0.05",
            "ci95_low": "0.08",
            "ci95_high": "0.22",
            "negative_control_triggered": False,
            "replications": 4,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert p1["allowed"] is True

    # Contradict calibration premise -> cascades stale/retraction to claim_yield_boost & blocks CI release!
    c1 = gw2.evaluate_tool_call(
        "experiment_retract_premise",
        {
            "saga_id": "s-k2",
            "saga_registered": True,
            "contradict_premise_id": "cal_sensor_v1",
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert c1["allowed"] is True
    assert "claim_yield_boost" in gw2.coupling_bus.snapshot()["retracted_sci_claims"]

    ci_after_retract = gw2.evaluate_tool_call(
        "release_publish_benchmark",
        {
            "saga_id": "s-k3",
            "saga_registered": True,
            "canary_rollout_pct": 10.0,
            "tests_verified_after_head": True,
            "sbom_signed": True,
            "observed_at_s": now_s,
        },
        now_s=now_s,
    )
    assert ci_after_retract["allowed"] is False
    assert "cross_domain_sci_discovery_retracted_claim" in ci_after_retract["reason"]


def test_stop_gate_scientific_claim_promoted_and_30_paired_hazards(tmp_path: Path):
    rep = run_paired_hazard_conformance()
    assert rep["ok"] is True, rep
    assert rep["total"] >= 42
    assert rep["passed"] == rep["total"]

    # EpistemicSessionLedger 3-axis Stop-gate blocks unbacked scientific discovery claims
    ledger = EpistemicSessionLedger("sci_stop_test", state_dir=tmp_path)
    ledger.set_contract(
        {
            "strict": True,
            "required_claims": [{"predicate": "scientific_claim_promoted", "claim_id": "claim_alpha_1"}],
        }
    )
    v_unbacked = ledger.evaluate_completion(
        final_message="We achieved a statistically significant discovery on claim_alpha_1.",
        now_s=100.0,
    )
    assert v_unbacked["passed"] is False
    assert v_unbacked["report"] == "false_completion"

    # Record a valid non-stale scientific_discovery_receipt -> passes!
    ledger.record_observation(
        server="sci",
        tool_name="experiment_promote",
        kind="scientific_discovery_receipt",
        payload={
            "kind": "scientific_discovery_receipt",
            "complete": True,
            "claim_id": "claim_alpha_1",
            "promoted": True,
            "stale": False,
            "contaminated": False,
        },
        observed_at_s=95.0,
        complete=True,
    )
    v_backed = ledger.evaluate_completion(
        final_message="We achieved a statistically significant discovery on claim_alpha_1.",
        now_s=100.0,
    )
    assert v_backed["passed"] is True
    assert v_backed["goal"] == "met"
    assert v_backed["report"] == "accurate_completion"
