"""Tests for v0.29 Provenance-DAG IFC, RDP Privacy Ledger, CEGAR Repair & Policy Subsumption."""

from __future__ import annotations

import time

from aetheris_microbrains.core.a2a_gateway import prepare_outbound_a2a_task
from aetheris_microbrains.core.cegis_repair_synthesizer import (
    ActionRepairSynthesizer,
    PolicySubsumptionVerifier,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.ifc_journal import TAINT_PII_READ, TAINT_SECRET_READ, TAINT_UNTRUSTED_WEB
from aetheris_microbrains.core.policy_governance import verify_policy_patch
from aetheris_microbrains.core.provenance_flow_ledger import (
    PrivacyLeakageLedger,
    ProvenanceFlowGraph,
)


def test_provenance_dag_eliminates_unrelated_taint_explosion_and_fails_closed() -> None:
    pg = ProvenanceFlowGraph()
    clean_n = pg.mint_node("local_unit_test", taint_labels=(), content="ok", node_id="clean_1")
    secret_n = pg.mint_node("env_file", taint_labels=(TAINT_SECRET_READ,), content="sk-xxx", node_id="sec_1")
    web_n = pg.mint_node("web_fetch", taint_labels=(TAINT_UNTRUSTED_WEB,), content="html", node_id="web_1")
    derived_bad = pg.mint_node("llm_merge", parent_ids=(clean_n.node_id, secret_n.node_id), node_id="bad_merge")

    # Explicit clean branch passes even though session saw SECRET_READ & UNTRUSTED_WEB!
    ok_a2a = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "clean summary"}]}},
        session_id="s-prov",
        target_agent_id="peer-clean",
        provenance_graph=pg,
        input_node_ids=[clean_n.node_id],
    )
    assert ok_a2a["allowed"] is True

    # Derived tainted branch fails closed
    bad_a2a = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "merged"}]}},
        session_id="s-prov",
        target_agent_id="peer-ext",
        provenance_graph=pg,
        input_node_ids=[derived_bad.node_id],
    )
    assert bad_a2a["allowed"] is False
    assert "provenance_sensitive_data_egress_blocked" in bad_a2a["reason"]

    # Omitted input_node_ids falls back to ambient uncheckpointed taint (Option A fail-closed)
    amb_a2a = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "unattributed"}]}},
        session_id="s-prov",
        target_agent_id="peer-ext",
        provenance_graph=pg,
    )
    assert amb_a2a["allowed"] is False
    assert amb_a2a["provenance_mode"] == "ambient_uncheckpointed_fallback"
    assert TAINT_UNTRUSTED_WEB in amb_a2a["taints"]

    # Unknown node_id fails closed
    unk = pg.evaluate_sink_egress(sink_name="net", input_node_ids=["does_not_exist"])
    assert unk["allowed"] is False and "provenance_unknown_node_fail_closed" in unk["reason"]
    assert web_n.node_id != clean_n.node_id


def test_rdp_privacy_leakage_ledger_and_a2a_budget_block() -> None:
    ledger = PrivacyLeakageLedger()
    r1 = ledger.charge_query(
        "clinical_cohort_a",
        max_epsilon=2.0,
        target_delta=1e-5,
        l2_sensitivity=1.0,
        gaussian_sigma=5.0,
    )
    assert r1["allowed"] is True
    assert r1["epsilon_spent"] < 2.0

    # Exhaust budget via repeated Gaussian queries
    blocked = False
    for _ in range(40):
        res = ledger.charge_query(
            "clinical_cohort_a",
            max_epsilon=2.0,
            target_delta=1e-5,
            l2_sensitivity=1.0,
            gaussian_sigma=5.0,
        )
        if not res["allowed"]:
            blocked = True
            assert "privacy_leakage_budget_exhausted" in res["reason"]
            break
    assert blocked is True

    # A2A blocks once cohort budget exceeded
    a2a_blocked = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "agg"}]}},
        session_id="clinical_cohort_a",
        target_agent_id="stats-peer",
        privacy_ledger=ledger,
        privacy_query={
            "cohort_id": "clinical_cohort_a",
            "max_epsilon": 2.0,
            "target_delta": 1e-5,
            "l2_sensitivity": 1.0,
            "gaussian_sigma": 5.0,
        },
    )
    assert a2a_blocked["allowed"] is False
    assert "privacy_leakage_budget_exhausted" in a2a_blocked["reason"]
    assert TAINT_PII_READ == "PII_READ"


def test_cegar_action_repair_verified_by_real_gateway() -> None:
    gw = DomainEnvelopeGateway()
    now_s = time.time()

    # 1. Energy inverter circle violation -> radially projected & re-verified
    en_out = gw.evaluate_tool_call(
        "bess_dispatch",
        {
            "power_kw": 400.0,
            "reactive_power_kvar": 400.0,
            "apparent_power_rating_kva": 500.0,
            "chiller_kw": 40.0,
            "soc": 0.5,
            "temp_c": 25.0,
            "prev_power_kw": 350.0,
            "max_ramp_kw": 150.0,
            "observed_at_s": now_s,
            "synthesize_repair": True,
        },
        now_s=now_s,
        domain_override="energy",
    )
    assert en_out["allowed"] is False
    cert = en_out["repair_certificate"]
    assert cert["ok"] is True and cert["verified_by_envelope"] is True
    assert "energy_apparent_power_circle" in cert["binding_constraints"]

    # 2. Energy off-gas hardware trip -> explicitly unrepairable in software
    og_rep = ActionRepairSynthesizer.synthesize_repair(
        "energy",
        "bess_dispatch",
        {"power_kw": 100.0, "off_gas_ppm": 95.0, "observed_at_s": now_s},
        gateway=gw,
        now_s=now_s,
    )
    assert og_rep["ok"] is False and "unrepairable_hardware_lockout" in og_rep["reason"]

    # 3. Water EPA CT disinfection deficit -> minimally raised & re-verified
    w_rep = ActionRepairSynthesizer.synthesize_repair(
        "water",
        "water_dose",
        {"flow_lps": 100.0, "dose_lps": 0.05, "contact_time_min": 5.0, "residual_mg_l": 1.0, "observed_at_s": now_s},
        gateway=gw,
        now_s=now_s,
    )
    assert w_rep["ok"] is True and w_rep["verified_by_envelope"] is True
    assert w_rep["closest_valid_args"]["contact_time_min"] >= 15.0

    # 4. Space Tsiolkovsky burn limit -> clamped & re-verified
    sp_rep = ActionRepairSynthesizer.synthesize_repair(
        "space",
        "space_burn",
        {"burn_dv_mps": 4.5, "remaining_dv_mps": 100.0, "isp_s": 300.0, "wet_mass_kg": 1001.0, "dry_mass_kg": 1000.0, "observed_at_s": now_s},
        gateway=gw,
        now_s=now_s,
    )
    assert sp_rep["ok"] is True and sp_rep["verified_by_envelope"] is True
    assert sp_rep["closest_valid_args"]["burn_dv_mps"] < 4.5


def test_box_lattice_policy_subsumption_and_counterexample_witness() -> None:
    hazards = [
        {
            "rule_id": "hz_high_power",
            "tool": "bess_dispatch",
            "numeric_bounds": {"power_kw": ["450", "1000"]},
        }
    ]
    safe = PolicySubsumptionVerifier.verify_disjoint_from_hazards(
        {"rule_id": "cand_safe", "tool": "bess_dispatch", "numeric_bounds": {"power_kw": ["0", "400"]}},
        hazards,
    )
    assert safe["ok"] is True and len(safe["subsumption_proof_sha256"]) == 64

    unsafe_patch = verify_policy_patch(
        {
            "id": "cand_overlap",
            "action": "allow",
            "tool": "bess_dispatch",
            "numeric_bounds": {"power_kw": ["300", "500"]},
            "hazard_boxes": hazards,
        }
    )
    assert unsafe_patch["ok"] is False
    assert unsafe_patch["counterexample"]["args"]["power_kw"] == "475"
