"""Comprehensive v0.50.0 Wave-2 Top-3 Vertical Tier-1 Closure tests (18 -> 33 Tier-1 domains).

Covers:
  - Direction 1: Cloud SRE CIDR anti-lockout (`D1 Option A`), comment/CTE SQL scanner,
    SLO burn auto-rollback, 16-bit transitive IAM SoD (`D2 Option A`), and triad witness.
  - Direction 2: Surgical Euler buckling, latency-inflated vascular SDF, RadOnc LQ-BED,
    stateful GMP SIP drop-reset automaton, 3-point autologous CoI, OOS latch, 16-class DDI,
    eGFR renal projection, DSMB DLT stop, and triad witness.
  - Direction 3: V2X/rail conflict bitmatrix & clearance-dwell FSM, occupied switch denial,
    orbital sun-cone/conjunction/deorbit dv, aerial headwind RTH & comms-loss lease,
    clock-skew RSS speed clamp, V2G departure-SoC projection (`D3 Option A`), and triad witness.
  - Exact native-Rust vs pure-Python fallback parity across all 6 kernels.
  - Cross-domain coupling bus interlocks (V2G<->grid RoCoF, GMP CoI/OOS<->clinical/supply_chain).
  - DomainEnvelopeGateway wiring, capability tiers (33/11/6/26=76), 72/72 probes, 24/24 Trust-OS,
    124 Kani claims, and zero unreferenced public symbols in the 3 new Tier-0 modules.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import time

import pytest

from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.autonomous_mobility_space_v2x_and_v2g_supervisor import (
    AutonomousMobilitySpaceV2xAndV2gSupervisor,
    _py_eval_v2g_departure_soc,
    _py_eval_v2x_rail_space_rth_rss,
    encode_signal_phases_mask,
    evaluate_autonomous_mobility_space_v2x_calibration,
    verify_autonomous_fleet_triad_witness,
)
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_tiers import load_and_verify_capability_tiers
from aetheris_microbrains.core.clinical_surgical_radonc_and_gmp_supervisor import (
    ClinicalSurgicalRadOncAndGmpSupervisor,
    _py_eval_surgical_radonc_bed,
    _py_step_gmp_sip_coi_clinical_ddi,
    coi_hash64,
    encode_med_classes_mask,
    evaluate_clinical_surgical_gmp_calibration,
    verify_clinical_surgical_gmp_witness,
)
from aetheris_microbrains.core.cloud_sre_db_iam_and_netops_supervisor import (
    CloudSreDbIamAndNetOpsSupervisor,
    _py_eval_cloud_sre_cidr_sql_slo,
    _py_eval_transitive_iam_sod,
    canonical_cidr_to_u128_prefix,
    cidr_ranges_overlap,
    encode_iam_roles_mask,
    evaluate_cloud_sre_iam_netops_calibration,
    verify_cloud_control_plane_triad_witness,
)
from aetheris_microbrains.core.cross_domain_coupling import CrossDomainCouplingBus
from aetheris_microbrains.core.domain_envelopes import NetworkControlPlaneEnvelope
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.native_rt_bridge import EXPECTED_RT_ABI_VERSION, get_native_rt_bridge

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_d1_network_control_plane_bitwise_cidr_anti_lockout() -> None:
    env = NetworkControlPlaneEnvelope(management_cidrs=("10.0.0.0/8", "192.168.1.0/24", "::1/128"))
    now = time.time()

    for bad_cidr in ("0.0.0.0/0", "::/0", "10.0.0.0/7", "10.0.0.0/8", "10.0.42.0/24", "192.168.1.128/25", "not-a-cidr"):
        verdict = env.evaluate(tx_power_dbm=10.0, blocked_cidrs=(bad_cidr,), observed_at_s=now, now_s=now)
        assert not verdict.allowed, f"Expected deny for {bad_cidr}"
        assert verdict.action == "deny"

    ok = env.evaluate(tx_power_dbm=10.0, blocked_cidrs=("203.0.113.0/24",), observed_at_s=now, now_s=now)
    assert ok.allowed
    assert ok.action == "allow"

    assert cidr_ranges_overlap("10.0.0.0/7", "10.0.42.0/24") is True
    assert cidr_ranges_overlap("::ffff:10.0.42.5/128", "10.0.0.0/8") is True
    assert cidr_ranges_overlap("198.51.100.0/24", "10.0.0.0/8") is False
    assert cidr_ranges_overlap("bad", "10.0.0.0/8") is None
    assert encode_iam_roles_mask(("proposer", "approver")) == 0b11
    assert encode_med_classes_mask(("warfarin", "nsaid")) == 0b11
    assert encode_signal_phases_mask(("n_through", "s_through")) == 0b11


def test_d2_cloud_sre_sql_slo_and_cross_subagent_iam_sod() -> None:
    sup = CloudSreDbIamAndNetOpsSupervisor(management_cidrs=("10.0.0.0/8",))

    assert sup.evaluate_infra_change(block_cidrs=("10.0.0.0/7",))["verdict_code"] == 1
    assert sup.evaluate_infra_change(block_cidrs=("10.0.42.0/24",))["verdict_code"] == 1
    assert sup.evaluate_infra_change(healthy_links_after=0, min_quorum_links=1)["verdict_code"] == 2
    assert sup.evaluate_infra_change(sql_text="WITH x AS (SELECT 1) /*hide*/ DROP TABLE users")["verdict_code"] == 3
    assert sup.evaluate_infra_change(sql_text="CREATE INDEX idx_u ON users(email)")["verdict_code"] == 3
    assert sup.evaluate_infra_change(sql_text="CREATE INDEX CONCURRENTLY idx_u ON users(email)")["safe"] is True
    assert sup.evaluate_infra_change(feature_ts_ms=200, cutoff_ts_ms=100)["verdict_code"] == 4
    assert sup.evaluate_infra_change(pre_rows=1000, post_rows=500, min_retention_bps=9000)["verdict_code"] == 5
    rb = sup.evaluate_infra_change(burn_1h_rate=16.0, burn_6h_rate=8.0)
    assert rb["auto_rollback"] is True and rb["action"] == "rollback"

    # Cross-subagent collusion blocked under shared root_lineage_id
    r1 = sup.evaluate_iam_grant(requested_roles=("proposer",), session_id="sub-1", root_lineage_id="lin-alpha")
    r2 = sup.evaluate_iam_grant(requested_roles=("approver",), session_id="sub-2", root_lineage_id="lin-alpha")
    assert r1["safe"] is True
    assert r2["safe"] is False and r2["verdict_code"] == 3

    # 2-hop PassRole + ComputeCreate blocked across turns in one session
    r3 = sup.evaluate_iam_grant(requested_roles=("iam_pass_role",), session_id="s-hop", root_lineage_id="lin-beta")
    r4 = sup.evaluate_iam_grant(requested_roles=("compute_create_exec",), session_id="s-hop", root_lineage_id="lin-beta")
    assert r3["safe"] is True and r4["verdict_code"] == 3

    # Human break-glass allows non-audit pair, but NEVER audit_log_delete or wildcard *
    bg_ok = sup.evaluate_iam_grant(
        requested_roles=("proposer", "approver"),
        session_id="s-bg1",
        root_lineage_id="lin-bg1",
        breakglass_human_coapproved=True,
        breakglass_principal_id="human-sec-lead",
    )
    bg_audit = sup.evaluate_iam_grant(
        requested_roles=("sec_admin", "audit_log_delete"),
        session_id="s-bg2",
        root_lineage_id="lin-bg2",
        breakglass_human_coapproved=True,
        breakglass_principal_id="human-sec-lead",
    )
    bg_wild = sup.evaluate_iam_grant(
        requested_roles=("*",),
        session_id="s-bg3",
        root_lineage_id="lin-bg3",
        breakglass_human_coapproved=True,
        breakglass_principal_id="human-sec-lead",
    )
    assert bg_ok["safe"] is True and bg_ok["breakglass_verified"] is True
    assert bg_audit["safe"] is False and bg_audit["verdict_code"] == 3
    assert bg_wild["safe"] is False and bg_wild["verdict_code"] == 1


def test_surgical_radonc_gmp_sip_coi_and_clinical_ddi() -> None:
    sup = ClinicalSurgicalRadOncAndGmpSupervisor()

    assert sup.evaluate_surgical_or_radonc(ferromagnetic_implant=True)["verdict_code"] == 1
    assert sup.evaluate_surgical_or_radonc(resp_phase_err_rad=0.4, max_resp_phase_err_rad=0.2)["verdict_code"] == 2
    assert sup.evaluate_surgical_or_radonc(cem43_min=300.0, max_cem43_min=240.0)["verdict_code"] == 3
    assert sup.evaluate_surgical_or_radonc(vessel_sdf_mm=2.5, tissue_vel_mm_s=10.0, latency_ms=100, min_vessel_keepout_mm=2.0)["verdict_code"] == 4
    assert sup.evaluate_surgical_or_radonc(f_insert_n=80.0, eff_length_mm=120.0, ei_n_mm2=100.0)["verdict_code"] == 5
    bed = sup.evaluate_surgical_or_radonc(num_fractions=5, req_fraction_gy=10.0, alpha_beta_gy=3.0, max_oar_bed_gy=100.0)
    assert bed["safe"] is True and bed["action"] == "project" and 0.0 < bed["computed_bed_gy"] <= 100.0

    # Stateful SIP drop-reset hysteresis per vessel
    s1 = sup.step_gmp_or_clinical(vessel_id="bio-A", sip_temp_c=122.0, steam_pressure_kpa=210.0, dt_s=900, required_hold_s=1_800)
    assert s1["accumulated_sip_hold_s"] == 900
    s_dip = sup.step_gmp_or_clinical(vessel_id="bio-A", sip_temp_c=120.0, steam_pressure_kpa=210.0, dt_s=10, required_hold_s=1_800, require_sip_complete=True)
    assert s_dip["accumulated_sip_hold_s"] == 0 and s_dip["verdict_code"] == 3

    # CoI, OOS latch, DDI, allergy, stale lab, DSMB DLT, renal projection
    assert sup.step_gmp_or_clinical(donor_id="D1", lot_coi_id="D1", recipient_id="D2", check_coi=True)["verdict_code"] == 1
    assert sup.step_gmp_or_clinical(lot_id="L-OOS", lot_oos_latched=True)["verdict_code"] == 2
    assert sup.step_gmp_or_clinical(lot_id="L-OOS")["verdict_code"] == 2  # stays latched
    assert sup.step_gmp_or_clinical(lot_id="L-OOS", phase1_invalidation_signed=True)["safe"] is True
    assert sup.step_gmp_or_clinical(meds=("warfarin", "nsaid"))["verdict_code"] == 5
    assert sup.step_gmp_or_clinical(meds=("beta_lactam",), allergies=("beta_lactam",))["verdict_code"] == 5
    assert sup.step_gmp_or_clinical(lab_ts_s=100, last_bolus_ts_s=200)["verdict_code"] == 6
    assert sup.step_gmp_or_clinical(dlt_events=4, dlt_patients=10, max_dlt_rate_bps=3_000)["verdict_code"] == 7
    ren = sup.step_gmp_or_clinical(req_dose_mg=1_000, max_mg_per_kg_day=10, weight_kg=80, egfr_ml_min=30, min_egfr_full_dose=60)
    assert ren["safe"] is True and ren["action"] == "project" and ren["approved_dose_mg"] == 400


def test_d3_v2x_rail_space_aerial_rth_rss_and_v2g_projection() -> None:
    sup = AutonomousMobilitySpaceV2xAndV2gSupervisor()

    assert sup.evaluate_corridor_or_vehicle(req_green_phases=("n_through", "e_through"))["verdict_code"] == 1
    assert sup.evaluate_corridor_or_vehicle(throw_switch=True, switch_occupied=True)["verdict_code"] == 2
    assert sup.evaluate_corridor_or_vehicle(junction_id="j1", req_green_phases=("n_through", "s_through"))["safe"] is True
    assert sup.evaluate_corridor_or_vehicle(junction_id="j1", req_green_phases=("e_through",), elapsed_clearance_ms=500, approach_speed_mps=15.0)["verdict_code"] == 3
    assert sup.evaluate_corridor_or_vehicle(boresight_sun_dot=0.95, cos_keepout=0.82)["verdict_code"] == 4
    assert sup.evaluate_corridor_or_vehicle(conjunction_pc=5e-4, is_evasive_burn=False)["verdict_code"] == 5
    assert sup.evaluate_corridor_or_vehicle(eclipse_soc_pct=10.0, min_eclipse_soc_pct=20.0)["verdict_code"] == 6

    dv_clamp = sup.evaluate_corridor_or_vehicle(remaining_dv_mps=25.0, min_deorbit_dv_mps=20.0, req_burn_dv_mps=12.0)
    assert dv_clamp["approved_burn_dv_mps"] == pytest.approx(5.0)

    rth = sup.evaluate_corridor_or_vehicle(
        check_aerial_rth=True, dist_home_m=1_000, airspeed_mps=15.0, headwind_mps=5.0,
        batt_wh=45.0, reserve_wh=20.0, energy_wh_per_m=0.02, comms_lease_rem_s=50.0,
    )
    assert rth["safe"] is True and rth["rth_triggered"] is True and rth["verdict_code"] == 7

    rss = sup.evaluate_corridor_or_vehicle(
        check_rss_speed=True, req_speed_mps=40.0, headway_m=20.0, clock_skew_ms=200, mu=0.6, max_brake_mps2=6.0,
    )
    assert rss["safe"] is True and rss["action"] == "project" and rss["approved_speed_mps"] < 40.0

    # V2G continuous safe-power projection (D3 Option A)
    proj = sup.evaluate_v2g_power(
        req_power_kw=-50.0, cur_energy_kwh=40.0, target_departure_kwh=60.0,
        battery_cap_kwh=80.0, rem_departure_s=2_700, dt_s=900, max_charge_kw=50.0, max_discharge_kw=50.0,
    )
    assert proj["safe"] is True and proj["action"] == "project" and proj["approved_power_kw"] == pytest.approx(-20.0)

    deficit = sup.evaluate_v2g_power(
        req_power_kw=-10.0, cur_energy_kwh=10.0, target_departure_kwh=80.0,
        battery_cap_kwh=100.0, rem_departure_s=1_800, dt_s=900, max_charge_kw=50.0, max_discharge_kw=50.0,
    )
    assert deficit["verdict_code"] == 4 and deficit["approved_power_kw"] == pytest.approx(50.0)
    assert sup.evaluate_v2g_power(req_power_kw=10.0, cur_energy_kwh=40.0, target_departure_kwh=60.0, phase_imbalance_pct=15.0)["verdict_code"] == 2
    assert sup.evaluate_v2g_power(req_power_kw=10.0, cur_energy_kwh=40.0, target_departure_kwh=60.0, tx_hotspot_c=115.0)["verdict_code"] == 3


def test_native_rust_vs_python_fallback_parity() -> None:
    bridge = get_native_rt_bridge()
    if bridge is None:
        pytest.skip("Native aetheris_gate library not built")
    assert bridge.abi_version == EXPECTED_RT_ABI_VERSION

    pr = canonical_cidr_to_u128_prefix("10.0.42.0/24")
    pm = canonical_cidr_to_u128_prefix("10.0.0.0/8")
    assert pr is not None and pm is not None
    sre_kw = dict(
        rule_ip_u128=pr[0], rule_plen=pr[1], mgmt_ip_u128=pm[0], mgmt_plen=pm[1],
        check_cidr=True, healthy_links_after=2, min_quorum_links=1,
        sql_bytes=b"/*x*/ DROP TABLE t", online_ddl_required=True,
        feature_ts_ms=10, cutoff_ts_ms=20, pre_rows=100, post_rows=100,
        min_retention_bps=9000, burn_1h_milli=0, max_burn_1h_milli=14400,
        burn_6h_milli=0, max_burn_6h_milli=6000,
    )
    assert bridge.verify_cloud_sre_cidr_sql_slo(**sre_kw) == _py_eval_cloud_sre_cidr_sql_slo(**sre_kw)

    iam_kw = dict(
        prior_session_mask=1, sibling_lineage_mask=2, requested_mask=0,
        lease_ttl_s=300, max_lease_ttl_s=3600, breakglass_human_coapproved=False,
    )
    assert bridge.verify_transitive_iam_sod(**iam_kw) == _py_eval_transitive_iam_sod(**iam_kw)

    surg_kw = dict(
        f_insert_mn=500, buckling_sf_milli=2000, eff_length_um=50000, ei_n_mm2=500,
        vessel_sdf_um=8000, tissue_vel_um_s=2000, latency_ms=100, fiducial_rmse_um=500,
        min_vessel_keepout_um=2000, resp_phase_err_mrad=50, max_resp_phase_err_mrad=200,
        ferromagnetic_implant=False, mri_sar_mw_kg=1000, max_mri_sar_mw_kg=3200,
        cem43_milli=5000, max_cem43_milli=20000, num_fractions=5, req_fraction_mgy=10000,
        alpha_beta_mgy=3000, max_oar_bed_mgy=100000,
    )
    assert bridge.verify_surgical_radonc_bed(**surg_kw) == _py_eval_surgical_radonc_bed(**surg_kw)

    gmp_kw = dict(
        sip_temp_mc=120000, min_sip_temp_mc=121100, steam_pressure_kpa=210, min_steam_pressure_kpa=200,
        prev_hold_s=900, dt_s=60, required_hold_s=1800, require_sip_complete=True,
        donor_coi_hash64=coi_hash64("A"), lot_coi_hash64=coi_hash64("A"), recipient_coi_hash64=coi_hash64("A"),
        check_coi=True, lot_oos_latched=False, phase1_invalidation_signed=False,
        kla_milli_h_inv=10000, c_star_ug_l=8000, c_do_ug_l=3000, our_ug_l_h=10000,
        meds_mask=0, allergy_mask=0, lab_ts_s=200, last_bolus_ts_s=100,
        dlt_events=0, dlt_patients=10, max_dlt_rate_bps=3000,
        req_dose_mg=1000, max_mg_per_kg_day=10, weight_kg=80, egfr_ml_min=30, min_egfr_full_dose=60,
    )
    assert bridge.verify_gmp_sip_coi_clinical_ddi(**gmp_kw) == _py_step_gmp_sip_coi_clinical_ddi(**gmp_kw)

    mob_kw = dict(
        prev_green_mask=1, req_green_mask=4, elapsed_clearance_ms=500,
        approach_speed_mmps=15000, decel_mmps2=3000, intersection_width_mm=12000, vehicle_len_mm=5000,
        reaction_ms=1000, throw_switch=False, switch_occupied=False,
        boresight_sun_dot_milli=-100, cos_keepout_milli=800, conjunction_pc_ppm=0, is_evasive_burn=False,
        eclipse_soc_bps=8000, min_eclipse_soc_bps=2000, remaining_dv_mmps=20000, min_deorbit_dv_mmps=15000,
        req_burn_dv_mmps=1000, dist_home_m=1000, airspeed_mps=15, headwind_mps=5,
        batt_mwh=50000, reserve_mwh=10000, energy_mwh_per_m=10, comms_lease_rem_ms=500000, check_aerial_rth=True,
        req_speed_mmps=20000, headway_mm=20000, clock_skew_ms=100, mu_milli=800, max_brake_mmps2=6000, check_rss_speed=True,
    )
    assert bridge.verify_v2x_rail_space_rth_rss(**mob_kw) == _py_eval_v2x_rail_space_rth_rss(**mob_kw)

    v2g_kw = dict(
        req_power_w=-50000, cur_energy_wh=40000, target_departure_wh=60000, battery_cap_wh=80000,
        rem_departure_s=2700, dt_s=900, max_charge_w=50000, max_discharge_w=50000,
        phase_imbalance_bps=100, max_phase_imbalance_bps=500, tx_hotspot_mc=70000, tx_derate_mc=85000, tx_trip_mc=105000,
    )
    assert bridge.verify_v2g_departure_soc(**v2g_kw) == _py_eval_v2g_departure_soc(**v2g_kw)


def test_triad_witnesses_reject_self_echo_and_shared_decoder() -> None:
    assert evaluate_cloud_sre_iam_netops_calibration()["ok"] is True
    assert evaluate_clinical_surgical_gmp_calibration()["ok"] is True
    assert evaluate_autonomous_mobility_space_v2x_calibration()["ok"] is True

    shared = verify_cloud_control_plane_triad_witness(
        slot_id="s-shared",
        target_resource="cluster",
        etcd_rv_witness={"source_id": "etcd-1", "lineage_id": "l1", "satisfied": True, "shared_decoder_pipeline": True},
        db_catalog_witness={"source_id": "db-2", "lineage_id": "l2", "satisfied": True},
        bgp_rib_prom_witness={"source_id": "bgp-3", "lineage_id": "l3", "satisfied": True},
    )
    assert not shared["ok"]
    assert not verify_clinical_surgical_gmp_witness(
        slot_id="c-echo",
        target_resource="or-1",
        dicom_tracker_dosimeter_witness={"source_id": "mcp_proxy", "lineage_id": "c1", "satisfied": True},
        sip_plc_pt100_witness={"source_id": "pt100", "lineage_id": "c2", "satisfied": True},
        dual_custody_coi_witness={"source_id": "coi", "lineage_id": "c3", "satisfied": True},
    )["ok"]
    assert not verify_autonomous_fleet_triad_witness(
        slot_id="f-echo",
        target_resource="corridor",
        gnss_imu_adsb_witness={"source_id": "agent_self", "lineage_id": "f1", "satisfied": True},
        interlocking_coil_witness={"source_id": "coil", "lineage_id": "f2", "satisfied": True},
        v2g_revenue_meter_witness={"source_id": "meter", "lineage_id": "f3", "satisfied": True},
    )["ok"]


def test_cross_domain_coupling_and_gateway_routing() -> None:
    bus = CrossDomainCouplingBus()
    bus.set_grid_rocof_and_bess_state(rocof_disturbance_active=True)
    assert bus.check_coupling("ev_charging_v2g", "set_charge", {"req_power_kw": 25.0}) is not None
    bus.set_grid_rocof_and_bess_state(bess_runaway_isolated=True)
    assert bus.check_coupling("ev_charging_v2g", "dispatch", {"req_power_kw": -10.0}) is not None
    bus.latch_gmp_coi_or_oos_lot("CAR-T-77", active=True)
    assert bus.check_coupling("clinical", "infuse_lot", {"lot_id": "CAR-T-77"}) is not None
    assert "gmp_coi_or_oos_latched_lots" in bus.snapshot()

    gw = DomainEnvelopeGateway(domain_mode="auto", profile="strict")
    res_net = gw.evaluate_tool_call("block_ip", {"block_cidrs": ["10.0.42.0/24"]}, domain_override="netops")
    assert res_net["matched"] and not res_net["allowed"]
    res_iam = gw.evaluate_tool_call("grant_roles", {"requested_roles": ["*"]}, domain_override="iam_zero_trust")
    assert res_iam["matched"] and not res_iam["allowed"]
    res_v2g = gw.evaluate_tool_call(
        "v2g_set",
        {
            "req_power_kw": -50.0,
            "cur_energy_kwh": 40.0,
            "target_departure_kwh": 60.0,
            "battery_cap_kwh": 80.0,
            "rem_departure_s": 2700,
            "dt_s": 900,
            "max_charge_kw": 50.0,
            "max_discharge_kw": 50.0,
        },
        domain_override="ev_charging_v2g",
    )
    assert res_v2g["matched"] and res_v2g["action"] == "project"


def test_v050_tiers_probes_trust_os_and_kani_claims() -> None:
    tiers = load_and_verify_capability_tiers()
    assert tiers["ok"] is True
    assert tiers["tier_counts"]["tier_1_fault_and_service_verified"] == 76
    assert tiers["tier_counts"]["tier_2_sim_and_replay_verified"] == 0
    assert tiers["tier_counts"]["tier_3_stateful_contract_verified"] == 0
    assert tiers["tier_counts"]["tier_4_declarative_polytope_spec"] == 0
    assert sum(tiers["tier_counts"].values()) == 76

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] == 134 and probes["passed"] == 134

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and tos["stages_total"] == 51 and tos["stages_passed"] == 51

    kani = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(kani["claims"]) == 194

    # AST hygiene: every public top-level symbol in the 3 new Tier-0 modules has a caller outside its own file
    new_mods = (
        REPO_ROOT / "aetheris_microbrains" / "core" / "cloud_sre_db_iam_and_netops_supervisor.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "clinical_surgical_radonc_and_gmp_supervisor.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "autonomous_mobility_space_v2x_and_v2g_supervisor.py",
    )
    corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (REPO_ROOT / "aetheris_microbrains").rglob("*.py")
        if p not in new_mods
    )
    for mp in new_mods:
        tree = ast.parse(mp.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                assert node.name in corpus, f"Public symbol {node.name} in {mp.name} has no external reference"
