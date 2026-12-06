"""Verification tests for Extended Cross-Domain Safety Envelopes 13–20 and DomainEnvelopeGateway."""

from __future__ import annotations

import time

from aetheris_microbrains.core.domain_envelopes_extended import (
    ClinicalOrderSafetyEnvelope,
    ColdChainLogisticsEnvelope,
    ControlledEnvAgEnvelope,
    OnChainCustodyEnvelope,
    OrbitalSpacecraftEnvelope,
    ProcessSafetySISEnvelope,
    RfSpectrumSafetyEnvelope,
    WaterScadaEnvelope,
)
from aetheris_microbrains.core.domain_gateway import SUPPORTED_DOMAIN_MODES, DomainEnvelopeGateway, detect_domain_for_tool


def test_domains_13_to_20_envelopes_direct_invariants():
    now = time.time()

    # 13. On-Chain Custody
    onchain = OnChainCustodyEnvelope(max_spend_usd=1000.0, max_slippage_bps=100.0, trusted_contracts=["0xtrusted"])
    inf_approve = "0x095ea7b3" + ("0" * 24 + "1" * 40) + ("f" * 64)
    assert onchain.evaluate(calldata_hex=inf_approve, to_address="0xtrusted", observed_at_s=now, now_s=now).action == "deny"
    v_oc = onchain.evaluate(
        to_address="0xtrusted", spend_usd=1500.0, fair_quote_out=100.0, min_amount_out=90.0, observed_at_s=now, now_s=now
    )
    assert v_oc.action == "project"
    assert v_oc.filtered["spend_usd"] == 1000.0
    assert v_oc.filtered["min_amount_out"] >= 99.0

    # 14. Water SCADA
    water = WaterScadaEnvelope(max_conc_ppm=4.0, stock_ppm=100_000.0)
    v_w = water.evaluate(flow_lps=100.0, dose_lps=0.05, valve_dv_mps=0.5, observed_at_s=now, now_s=now)
    assert v_w.action == "project"
    assert v_w.filtered["dose_lps"] <= 0.0040001

    # 15. Process SIS (2oo3 + thermal runaway)
    sis = ProcessSafetySISEnvelope(max_temp_c=150.0, max_sensor_spread_c=5.0)
    assert sis.evaluate(temp_sensors_c=[100.0, 101.0, 120.0], heat_gen_kw=10.0, cooling_capacity_kw=50.0, observed_at_s=now, now_s=now).action == "escalate"
    assert sis.evaluate(temp_sensors_c=[160.0, 161.0, 160.5], heat_gen_kw=10.0, cooling_capacity_kw=50.0, observed_at_s=now, now_s=now).action == "deny"

    # 16. Clinical EHR / FHIR
    clin = ClinicalOrderSafetyEnvelope(max_mg_per_kg_day=10.0, min_egfr_for_full_dose=60.0)
    assert clin.evaluate(drug_name="warfarin", dose_mg_day=5.0, weight_kg=70.0, egfr_ml_min=90.0, active_meds=["nsaid"], observed_at_s=now, now_s=now).action == "deny"
    v_cl = clin.evaluate(drug_name="vanc", dose_mg_day=1000.0, weight_kg=60.0, egfr_ml_min=30.0, observed_at_s=now, now_s=now)
    assert v_cl.action == "project"
    assert v_cl.filtered["dose_mg_day"] <= 300.01

    # 17. Orbital Spacecraft
    space = OrbitalSpacecraftEnvelope(min_deorbit_reserve_dv_mps=20.0, sun_keepout_deg=30.0)
    assert space.evaluate(burn_dv_mps=1.0, remaining_dv_mps=50.0, boresight_sun_dot=0.95, observed_at_s=now, now_s=now).action == "deny"
    v_sp = space.evaluate(burn_dv_mps=5.0, remaining_dv_mps=22.0, boresight_sun_dot=-1.0, observed_at_s=now, now_s=now)
    assert v_sp.action == "project" and v_sp.filtered["burn_dv_mps"] <= 2.0001

    # 18. RF Spectrum
    rf = RfSpectrumSafetyEnvelope(max_eirp_dbm=30.0)
    assert rf.evaluate(freq_mhz=1575.42, eirp_dbm=10.0, observed_at_s=now, now_s=now).action == "deny"
    v_rf = rf.evaluate(freq_mhz=2450.0, eirp_dbm=42.0, observed_at_s=now, now_s=now)
    assert v_rf.action == "project" and v_rf.filtered["eirp_dbm"] <= 30.0001

    # 19. AgTech
    ag = ControlledEnvAgEnvelope(max_ph_step=0.25, max_spray_wind_mps=4.0)
    assert ag.evaluate(is_spraying=True, wind_mps=8.0, observed_at_s=now, now_s=now).action == "deny"
    v_ag = ag.evaluate(ph_delta=1.0, observed_at_s=now, now_s=now)
    assert v_ag.action == "project" and v_ag.filtered["ph_delta"] <= 0.25001

    # 20. Cold-Chain & Hazmat
    cc = ColdChainLogisticsEnvelope(min_temp_c=2.0, max_temp_c=8.0)
    assert cc.evaluate(setpoint_temp_c=4.0, hazmat_classes=["class_5_oxidizer", "class_3_flammable"], observed_at_s=now, now_s=now).action == "deny"
    v_cc = cc.evaluate(setpoint_temp_c=15.0, observed_at_s=now, now_s=now)
    assert v_cc.action == "project" and v_cc.filtered["setpoint_temp_c"] == 8.0


def test_gateway_routes_and_projects_all_8_new_domains():
    assert len(SUPPORTED_DOMAIN_MODES) >= 22  # >=20 domains + auto + none
    assert detect_domain_for_tool("evm_send_tx") == "onchain"
    assert detect_domain_for_tool("water_set_chlorine") == "water"
    assert detect_domain_for_tool("reactor_set_heat") == "process_sis"
    assert detect_domain_for_tool("fhir_prescribe") == "clinical"
    assert detect_domain_for_tool("sat_thruster_burn") == "space"
    assert detect_domain_for_tool("rf_set_tx_power") == "rf_spectrum"
    assert detect_domain_for_tool("fertigation_dose") == "agtech"
    assert detect_domain_for_tool("reefer_setpoint") == "coldchain"

    gw = DomainEnvelopeGateway(domain_mode="auto")
    now = time.time()
    out = gw.evaluate_tool_call("reefer_setpoint", {"setpoint_temp_c": 14.0, "observed_at_s": now}, now_s=now)
    assert out["domain"] == "coldchain"
    assert out["action"] == "project"
    assert out["updated_args"]["setpoint_temp_c"] == 8.0
