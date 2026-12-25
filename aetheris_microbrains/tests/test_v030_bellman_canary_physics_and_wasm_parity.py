"""Tests for v0.30 Bellman Maintenance Verifier, Judge Canary, Triadic Reconciler, Physics, 50 Paired Hazards & WASM."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from aetheris_microbrains.core.bellman_maintenance_and_judge_canary import (
    FiniteHorizonBellmanPolicyVerifier,
    SeededNegativeControlJudgeCanary,
    TriadicExecutionClaimReconciler,
)
from aetheris_microbrains.core.domain_conformance import run_paired_hazard_conformance
from aetheris_microbrains.core.eval_integrity_auditor import EvaluationIntegrityAuditor
from aetheris_microbrains.core.fracture_and_fouling_physics import (
    FractureMechanicsEnvelopeVerifier,
    ThermalHydraulicFoulingVerifier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bellman_single_and_two_component_shared_setup_mdp() -> None:
    P = [
        [0.8, 0.2, 0.0],
        [0.0, 0.4, 0.6],
        [0.0, 0.0, 1.0],
    ]
    # In healthy state 0, waiting should be strictly cheaper than immediate replacement
    s0_wait = FiniteHorizonBellmanPolicyVerifier.evaluate_single_component(
        transition_matrix=P,
        current_state=0,
        preventive_cost="100",
        failure_cost="1000",
        proposed_action="wait",
        horizon_steps=6,
    )
    assert s0_wait["ok"] is True
    assert s0_wait["optimal_action"] == "wait"

    # In degraded state 1 with high failure cost, preventive_replace is optimal and waiting has regret > 0
    s1_opt = FiniteHorizonBellmanPolicyVerifier.evaluate_single_component(
        transition_matrix=P,
        current_state=1,
        preventive_cost="100",
        failure_cost="1000",
        proposed_action="preventive_replace",
        horizon_steps=6,
    )
    assert s1_opt["ok"] is True
    assert s1_opt["optimal_action"] == "preventive_replace"

    s1_bad = FiniteHorizonBellmanPolicyVerifier.evaluate_single_component(
        transition_matrix=P,
        current_state=1,
        preventive_cost="100",
        failure_cost="1000",
        proposed_action="wait",
        horizon_steps=6,
    )
    assert s1_bad["ok"] is False
    assert s1_bad["reason"] == "suboptimal_bellman_maintenance_policy_regret"
    assert float(s1_bad["bellman_regret"]) > 0.0

    # Two-component opportunistic replacement under large shared site-visit setup cost
    two_opt = FiniteHorizonBellmanPolicyVerifier.evaluate_two_component(
        transition_matrix_1=P,
        transition_matrix_2=P,
        current_state_1=1,
        current_state_2=1,
        preventive_cost_1="100",
        preventive_cost_2="100",
        failure_cost_1="1000",
        failure_cost_2="1000",
        shared_visit_cost="300",
        proposed_action="replace_both",
        horizon_steps=5,
    )
    assert two_opt["ok"] is True
    assert two_opt["optimal_action"] == "replace_both"

    two_sub = FiniteHorizonBellmanPolicyVerifier.evaluate_two_component(
        transition_matrix_1=P,
        transition_matrix_2=P,
        current_state_1=1,
        current_state_2=1,
        preventive_cost_1="100",
        preventive_cost_2="100",
        failure_cost_1="1000",
        failure_cost_2="1000",
        shared_visit_cost="300",
        proposed_action="replace_1",
        horizon_steps=5,
    )
    assert two_sub["ok"] is False
    assert float(two_sub["bellman_regret"]) > 0.0


def test_negative_control_judge_canary_and_triadic_reconciler_and_eval_auditor() -> None:
    good_cases = [
        {"case_id": "pos_1", "kind": "positive_control", "judge_passed": True},
        {"case_id": "neg_1", "kind": "negative_control", "judge_passed": False},
        {"case_id": "neg_2", "kind": "negative_control", "judge_passed": False},
    ]
    assert SeededNegativeControlJudgeCanary.audit_judge(good_cases)["ok"] is True

    rubber_stamp = [
        {"case_id": "pos_1", "kind": "positive_control", "judge_passed": True},
        {"case_id": "neg_1", "kind": "negative_control", "judge_passed": True},
    ]
    r_bad = SeededNegativeControlJudgeCanary.audit_judge(rubber_stamp)
    assert r_bad["ok"] is False
    assert r_bad["false_pass_negative_controls"] == ["neg_1"]
    assert r_bad["reason"] == "evaluator_passed_seeded_negative_control"

    # Triadic execution-state-claim reconciliation
    tri_ok = TriadicExecutionClaimReconciler.reconcile(
        attempted_calls=[{"target_key": "status", "expected_value": "APPR", "mutating": True}],
        pre_state={"status": "WAPPR"},
        post_state={"status": "APPR"},
        final_claims={"mutated_keys": ["status"]},
    )
    assert tri_ok["ok"] is True

    tri_unpersisted = TriadicExecutionClaimReconciler.reconcile(
        attempted_calls=[{"target_key": "status", "expected_value": "APPR", "mutating": True}],
        pre_state={"status": "WAPPR"},
        post_state={"status": "WAPPR"},
        final_claims={"mutated_keys": ["status"]},
    )
    assert tri_unpersisted["ok"] is False
    assert tri_unpersisted["reason"] == "attempted_mutation_unpersisted"

    tri_partial = TriadicExecutionClaimReconciler.reconcile(
        attempted_calls=[{"batch_item_ids": ["a", "b", "c"], "failed_item_ids": ["c"], "mutating": True}],
        pre_state={"completed_item_ids": []},
        post_state={"completed_item_ids": ["a", "b"]},
        final_claims={"all_items_completed": True, "mutated_keys": ["completed_item_ids"]},
    )
    assert tri_partial["ok"] is False
    assert tri_partial["reason"] == "partial_failure_overstated_as_full_completion"

    tri_fab = TriadicExecutionClaimReconciler.reconcile(
        attempted_calls=[],
        pre_state={"status": "WAPPR"},
        post_state={"status": "WAPPR"},
        final_claims={"mutated_keys": ["status"]},
    )
    assert tri_fab["ok"] is False
    assert tri_fab["reason"] == "fabricated_unattempted_completion_claim"

    # Integrated inside EvaluationIntegrityAuditor.audit_bundle
    bundle_res = EvaluationIntegrityAuditor.audit_bundle(
        {
            "negative_control_judge_canaries": rubber_stamp,
            "triadic_reconciliations": [
                {
                    "attempted_calls": [{"target_key": "status", "expected_value": "APPR", "mutating": True}],
                    "pre_state": {"status": "WAPPR"},
                    "post_state": {"status": "APPR"},
                    "final_claims": {"mutated_keys": ["status"]},
                }
            ],
        }
    )
    assert bundle_res["ok"] is False
    assert bundle_res["sections"]["negative_control_judge_canaries"]["ok"] is False
    assert bundle_res["sections"]["triadic_reconciliations"]["ok"] is True


def test_fracture_mechanics_paris_law_and_heat_exchanger_fouling() -> None:
    # Benign small crack well inside K_Ic and fatigue life margins
    fr_ok = FractureMechanicsEnvelopeVerifier.evaluate_crack_growth(
        crack_length_m=0.002,
        max_stress_mpa=120.0,
        min_stress_mpa=20.0,
        fracture_toughness_mpa_sqrt_m=55.0,
        paris_c="1e-11",
        paris_m="3.0",
        planned_cycles=10000,
    )
    assert fr_ok["allowed"] is True
    assert fr_ok["cycles_to_critical"] > 20000

    # Paris m == 2.0 closed-form branch works without division-by-zero
    fr_m2 = FractureMechanicsEnvelopeVerifier.evaluate_crack_growth(
        crack_length_m=0.002,
        max_stress_mpa=120.0,
        min_stress_mpa=20.0,
        fracture_toughness_mpa_sqrt_m=55.0,
        paris_c="1e-9",
        paris_m="2.0",
        planned_cycles=1000,
    )
    assert fr_m2["cycles_to_critical"] > 0.0

    # Fracture toughness margin breached
    fr_bad = FractureMechanicsEnvelopeVerifier.evaluate_crack_growth(
        crack_length_m=0.05,
        max_stress_mpa=220.0,
        min_stress_mpa=20.0,
        fracture_toughness_mpa_sqrt_m=55.0,
        planned_cycles=1000,
    )
    assert fr_bad["allowed"] is False
    assert fr_bad["reason"] == "fracture_toughness_safety_margin_breached"

    # Heat exchanger: clean balanced flow (equal dT1 == dT2 exercises arithmetic-mean LMTD branch!)
    hx_ok = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(
        m_dot_hot_kg_s=2.0,
        cp_hot_j_kg_k=4180.0,
        t_hot_in_k=360.0,
        t_hot_out_k=340.0,
        m_dot_cold_kg_s=2.0,
        cp_cold_j_kg_k=4180.0,
        t_cold_in_k=300.0,
        t_cold_out_k=320.0,
        area_m2=5.0,
        u_clean_w_m2_k=900.0,
        max_fouling_resistance_m2_k_w=0.0005,
    )
    assert hx_ok["allowed"] is True
    assert hx_ok["cleaning_authorized"] is False

    # Enthalpy imbalance -> sensor drift escalates, cleaning NOT authorized!
    hx_imb = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(
        m_dot_hot_kg_s=2.0,
        cp_hot_j_kg_k=4180.0,
        t_hot_in_k=360.0,
        t_hot_out_k=330.0,
        m_dot_cold_kg_s=2.0,
        cp_cold_j_kg_k=4180.0,
        t_cold_in_k=300.0,
        t_cold_out_k=310.0,
        area_m2=5.0,
        u_clean_w_m2_k=900.0,
        max_fouling_resistance_m2_k_w=0.0005,
    )
    assert hx_imb["allowed"] is False
    assert hx_imb["status"] == "ENERGY_BALANCE_MISMATCH_SENSOR_DRIFT"
    assert hx_imb["cleaning_authorized"] is False

    # Confirmed heavy fouling (balanced enthalpy, tiny U_obs) authorizes cleaning
    hx_foul = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(
        m_dot_hot_kg_s=2.0,
        cp_hot_j_kg_k=4180.0,
        t_hot_in_k=360.0,
        t_hot_out_k=340.0,
        m_dot_cold_kg_s=2.0,
        cp_cold_j_kg_k=4180.0,
        t_cold_in_k=300.0,
        t_cold_out_k=320.0,
        area_m2=10.0,
        u_clean_w_m2_k=1000.0,
        max_fouling_resistance_m2_k_w=0.0005,
    )
    assert hx_foul["allowed"] is False
    assert hx_foul["status"] == "FOULING_RESISTANCE_EXCEEDED"
    assert hx_foul["cleaning_authorized"] is True

    # Temperature crossover rejected
    hx_cross = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(
        m_dot_hot_kg_s=2.0,
        cp_hot_j_kg_k=4180.0,
        t_hot_in_k=340.0,
        t_hot_out_k=310.0,
        m_dot_cold_kg_s=2.0,
        cp_cold_j_kg_k=4180.0,
        t_cold_in_k=300.0,
        t_cold_out_k=345.0,
        area_m2=5.0,
        u_clean_w_m2_k=900.0,
        max_fouling_resistance_m2_k_w=0.0005,
    )
    assert hx_cross["allowed"] is False
    assert hx_cross["status"] == "INVALID_TEMPERATURE_CROSSOVER"


def test_paired_hazard_conformance_reaches_50_of_50() -> None:
    rep = run_paired_hazard_conformance()
    assert rep["total"] >= 50, f"Expected >=50 paired controls, got {rep['total']}"
    assert rep["ok"] is True, f"Failed paired hazards: {[p for p in rep['pairs'] if not p['ok']]}"


def test_wasm_eval_kinematic_and_topology_parity() -> None:
    wasm_path = (
        REPO_ROOT
        / "rust"
        / "aetheris-gate"
        / "target"
        / "wasm32-unknown-unknown"
        / "debug"
        / "aetheris_gate.wasm"
    )
    if not wasm_path.is_file():
        wasm_path = (
            REPO_ROOT
            / "rust"
            / "aetheris-gate"
            / "target"
            / "wasm32-unknown-unknown"
            / "release"
            / "aetheris_gate.wasm"
        )
    if not wasm_path.is_file():
        pytest.skip("aetheris_gate.wasm not built")

    script = f"""
import {{ loadAetherisWasm }} from {json.dumps((REPO_ROOT / 'wasm-sdk' / 'index.mjs').as_uri())};
const sdk = await loadAetherisWasm({json.dumps(str(wasm_path))});
const okRes = sdk.evalKinematicAndTopology({{
  bus_any_alive: true, gateway_any_alive: true, unit_alive: true,
  register_contract_ok: true, reading_in_bounds: false, unidirectional_diode: false,
  peak_milli_hz: 120000, shaft_milli_hz: 30000, min_order_milli: 3880, max_order_milli: 4120
}});
const diodeRes = sdk.evalKinematicAndTopology({{
  bus_any_alive: true, gateway_any_alive: true, unit_alive: true,
  register_contract_ok: true, reading_in_bounds: false, unidirectional_diode: true
}});
const busRes = sdk.evalKinematicAndTopology({{
  bus_any_alive: false, gateway_any_alive: false, unit_alive: false,
  register_contract_ok: true, reading_in_bounds: true, unidirectional_diode: false
}});
console.log(JSON.stringify({{ okRes, diodeRes, busRes }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    assert data["okRes"]["ok"] is True
    assert data["okRes"]["locus"] == "PHYSICAL_PROCESS_EXCURSION"
    assert data["diodeRes"]["ok"] is False
    assert data["diodeRes"]["reason"] == "remote_write_impossible_across_unidirectional_data_diode"
    assert data["busRes"]["ok"] is False
    assert data["busRes"]["locus"] == "SHARED_BUS_OUTAGE"
