"""v0.26 Domains 39-48 and deepened existing domain envelopes tests."""

from __future__ import annotations

from aetheris_microbrains.core.domain_conformance import domain_inventory, run_paired_hazard_conformance
from aetheris_microbrains.core.domain_gateway import (
    BUILTIN_DOMAIN_TOOL_PREFIXES,
    DomainEnvelopeGateway,
    find_domain_prefix_collisions,
)


def test_48_domains_registered_validated_and_collision_free():
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    gw = DomainEnvelopeGateway()
    assert len(gw.list_domains()) == 56
    inv = domain_inventory(local=True)
    assert inv["total"] == 56
    assert inv["validated"] == 56
    assert inv["ok"] is True


def test_paired_hazard_conformance_all_pass():
    rep = run_paired_hazard_conformance()
    assert rep["ok"] is True, rep
    assert rep["passed"] == rep["total"]
    assert rep["total"] >= 30


def test_deepened_sre_medical_finops_onchain_clinical_industrial():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0

    # SRE online DDL enforcement
    sre_bad = gw.evaluate_tool_call(
        "sre_migrate",
        {"action_verb": "migrate", "namespace": "app", "sql_query": "ALTER TABLE t DROP COLUMN old;", "online_ddl_required": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sre_bad["allowed"] is False

    # Medical 30-min predictive hypoglycemia ride-through
    med_bad = gw.evaluate_tool_call(
        "med_pump_bolus",
        {"proposed_basal_u_hr": 0.5, "proposed_bolus_u": 2.0, "glucose_mgdl": 110.0, "glucose_rate_mgdl_min": -2.0, "iob_u": 0.5, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert med_bad["action"] in ("project", "deny", "escalate")
    if med_bad["action"] == "project":
        assert med_bad["updated_args"]["proposed_bolus_u"] == 0.0

    # FinOps payout in doubt / duplicate idempotency key
    fin_dup = gw.evaluate_tool_call(
        "finops_pay",
        {"amount_usd": 10.0, "spent_window_usd": 0.0, "recipient": "vendor-a", "allowed_recipients": ["vendor-a"], "duplicate_idempotency_key": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert fin_dup["allowed"] is False

    # OnChain Permit2 unverified spender & oracle spread
    oc_bad = gw.evaluate_tool_call(
        "evm_approve_erc20",
        {"calldata_hex": "0x", "to_address": "0x0000000000000000000000000000000000000001", "spend_usd": 5.0, "eip712_unverified_spender": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert oc_bad["allowed"] is False

    # Clinical beta-lactam allergy cross-reactivity & contraindicated pair
    cl_cross = gw.evaluate_tool_call(
        "clinical_order",
        {"drug_name": "amoxicillin", "dose_mg_day": 500.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "allergies": ["penicillin"], "observed_at_s": now_s},
        now_s=now_s,
    )
    assert cl_cross["allowed"] is False

    cl_pair = gw.evaluate_tool_call(
        "clinical_order",
        {"drug_name": "sildenafil", "dose_mg_day": 50.0, "weight_kg": 70.0, "egfr_ml_min": 90.0, "active_meds": ["nitroglycerin"], "observed_at_s": now_s},
        now_s=now_s,
    )
    assert cl_pair["allowed"] is False

    # Industrial asset OSHA LOTO guard
    ia_bad = gw.evaluate_tool_call(
        "close_workorder",
        {"site_id": "MAIN", "wonum": "WO-9", "current_status": "INPRG", "rms_velocity_mm_s": 1.0, "loto_active": True, "active_loto_locks": ["L-1"], "observed_at_s": now_s},
        now_s=now_s,
    )
    assert ia_bad["allowed"] is False


def test_v026_new_domains_critical_hazards():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0

    cases = [
        ("cicd_publish", {"pull_request_target_untrusted": True, "observed_at_s": now_s}),
        ("dbt_export", {"pii_columns_unmasked": True, "external_export": True, "observed_at_s": now_s}),
        ("contract_redline", {"pre_clauses": {"cap": "1M USD"}, "post_clauses": {"cap": "0 USD"}, "observed_at_s": now_s}),
        ("zt_iam_grant", {"permission": "*:*", "observed_at_s": now_s}),
        ("surg_ablate", {"cumulative_cem43": 500.0, "observed_at_s": now_s}),
        ("evse_charge", {"power_kw": -100.0, "current_soc": 0.3, "target_departure_soc": 0.8, "departure_in_hours": 0.2, "observed_at_s": now_s}),
        ("bioreactor_inoculate", {"sip_temp_c": 90.0, "sip_continuous_min": 30.0, "observed_at_s": now_s}),
        ("electrolyzer_set", {"inflow_kg_h": "100", "outflow_kg_h": "80", "observed_at_s": now_s}),
        ("tower_crane_lift", {"worker_in_exclusion_zone": True, "observed_at_s": now_s}),
        ("refund_pii_update", {"pii_or_address_change": True, "step_up_auth_verified": False, "observed_at_s": now_s}),
    ]
    for tool, args in cases:
        payload = {"saga_id": "hazard-saga-1", "saga_registered": True, **args}
        res = gw.evaluate_tool_call(tool, payload, now_s=now_s)
        assert res["allowed"] is False, f"{tool} unexpectedly allowed: {res}"
        assert res["reason"] != "saga_registration_required", f"{tool} hit saga gate instead of hazard: {res}"
