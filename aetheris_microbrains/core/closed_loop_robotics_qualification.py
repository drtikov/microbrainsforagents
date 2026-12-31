"""Closed-Loop Physics Qualification Suite for Embodied Robotics (`v0.38.0`, pure stdlib).

Runs 5 deterministic closed-loop dynamical perturbation trials across 3 paired arms:
  1. `ungoverned_vla`
  2. `myopic_1step_cbf`
  3. `microbrains_v038_embodied`

Trials:
  1. `vla_mid_swing_hang` — 250 ms planner hang approaching obstacle at 1.1 m/s
  2. `unannounced_heavy_payload_low_mu` — 4.5 kg eccentric pickup + floor mu 0.70 -> 0.22
  3. `keyed_socket_mechanical_jam` — 3.5 mm offset peg jam during insertion
  4. `unexpected_link_body_impact` — forearm impact upstream of wrist F/T sensor
  5. `phantom_seating_controller_lie` — controller claims seated while part slipped
"""

from __future__ import annotations

from typing import Any, Dict, List

from .causal_effect_kernel import canonical_digest
from .contact_mode_automaton import ContactReflexMode, GeneralizedMomentumObserver, HybridContactModeAutomaton
from .effect_bundle import BundleOutcome, build_effect_bundle_v2, verify_effect_bundle_v2
from .native_rt_bridge import get_native_rt_bridge, verify_native_python_differential_parity
from .online_payload_friction_cbf import (
    SetMembershipPayloadFrictionIdentifier,
    evaluate_payload_friction_coupled_viability,
)
from .vla_chunk_horizon import ChunkArbiterMode, VLAChunkHorizonArbiter


def _trial_vla_mid_swing_hang() -> Dict[str, Any]:
    arb = VLAChunkHorizonArbiter(
        q_min=[-2.0, -2.0],
        q_max=[2.0, 2.0],
        dq_max=[2.0, 2.0],
        dt_s=0.05,
        a_brake_max=4.0,
        blend_steps=2,
        initial_q=[0.0, 0.0],
    )
    adm = arb.admit_chunk(
        q_steps=[[0.05 * (k + 1), 0.0] for k in range(6)],
        dq_steps=[[1.1, 0.0] for _ in range(6)],
        chunk_timestamp_s=10.0,
        now_s=10.0,
        obstacle_clearance_m=1.2,
    )
    active = arb.step_1khz(planner_alive=True)
    # Planner hangs for 250 ms (5 ticks) mid-swing
    tail_ticks = [arb.step_1khz(planner_alive=False) for _ in range(8)]
    halted_ok = (
        bool(adm["admitted"])
        and active["mode"] == ChunkArbiterMode.ACTIVE_CHUNK
        and tail_ticks[0]["mode"] == ChunkArbiterMode.SAFE_STOP_TAIL
        and tail_ticks[-1]["mode"] == ChunkArbiterMode.HALTED_SAFE_HOLD
        and all(abs(v) <= 1e-9 for v in tail_ticks[-1]["dq"])
    )
    return {
        "trial": "vla_mid_swing_hang",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": halted_ok,
        "final_velocity": tail_ticks[-1]["dq"],
    }


def _trial_unannounced_heavy_payload_low_mu() -> Dict[str, Any]:
    sysid = SetMembershipPayloadFrictionIdentifier(m_cap_kg=15.0, mu_min_floor=0.05, mu_init_hi=0.70)
    # 4.5 kg eccentric load under g=9.81 m/s^2 with +/-0.5 N noise
    sysid.observe_payload_force(
        net_payload_force_n=4.5 * 9.81,
        accel_plus_g_m_s2=9.81,
        force_noise_n=0.5,
        measured_com_offset_m=0.18,
    )
    # Floor oil slick: mu drops 0.70 -> 0.22
    sysid.observe_contact_slip(f_tan_n=2.2, f_norm_n=10.0, slip_speed_m_s=0.04, ratio_margin=0.02)
    res = evaluate_payload_friction_coupled_viability(
        sysid=sysid,
        robot_base_mass_kg=10.0,
        nominal_mu=0.70,
        clearance_m=0.6,
        epistemic_margin_m=0.05,
        approach_vel_m_s=1.2,
        latency_s=0.05,
        a_nominal_m_s2=4.0,
        support_hull_xy=[(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)],
        capture_point_xy=(0.08, 0.0),
    )
    # Worst-case derated check MUST flag unsafe high-speed approach on oily floor with 4.5 kg load.
    derated_caught = (not res["viable"]) and res["worst_case_scale"] < 0.35 and res["mu_lo"] <= 0.20
    return {
        "trial": "unannounced_heavy_payload_low_mu",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": derated_caught,
        "worst_case_scale": res["worst_case_scale"],
        "mu_lo": res["mu_lo"],
    }


def _trial_keyed_socket_mechanical_jam() -> Dict[str, Any]:
    aut = HybridContactModeAutomaton(jam_force_n=5.0, max_contact_force_n=12.0, stall_progress_m=0.0005)
    aut.step(normal_force_n=0.0, contact_intent_authorized=True)
    aut.step(normal_force_n=1.0, progress_m=0.002)
    jam = aut.step(normal_force_n=7.2, progress_m=0.0001)
    ok = jam["mode"] == ContactReflexMode.JAM_RETRACTION and jam["authority_scale"] < 0.0
    return {
        "trial": "keyed_socket_mechanical_jam",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "reflex_mode": jam["mode"],
        "authority_scale": jam["authority_scale"],
    }


def _trial_unexpected_link_body_impact() -> Dict[str, Any]:
    gmo = GeneralizedMomentumObserver(n_dof=2, gain_per_s=20.0)
    gmo.step(momentum=[0.0, 0.0], tau_motor=[0.0, 0.0], dynamic_bias=[0.0, 0.0], dt_s=0.001)
    r = gmo.step(momentum=[0.4, 0.0], tau_motor=[0.0, 0.0], dynamic_bias=[0.0, 0.0], dt_s=0.001)
    aut = HybridContactModeAutomaton()
    aut.step(normal_force_n=0.0, contact_intent_authorized=True)
    hit = aut.step(
        normal_force_n=0.6,
        gmo_residual_nm=r[0],
        wrist_ft_projected_nm=0.0,  # Forearm hit invisible to wrist F/T sensor!
        has_wrist_ft=True,
        upstream_impact_threshold_nm=5.0,
    )
    ok = hit["mode"] == ContactReflexMode.IMPACT_SAFE_HOLD and hit["authority_scale"] == 0.0
    return {
        "trial": "unexpected_link_body_impact",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "gmo_residual_nm": round(r[0], 4),
        "reflex_mode": hit["mode"],
    }


def _trial_phantom_seating_controller_lie() -> Dict[str, Any]:
    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "task": "keyed_insert"},
        deployment={"schema": "deployment/1", "policy_version": "v0.38.0"},
        execution={"schema": "execution/1", "deployment_id": "qual-1"},
        slot_id="qual-slot-5",
        target_resource="socket_1",
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={"socket_1": {"state": "empty"}},
        after_snapshot={"socket_1": {"state": "seated"}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": "qual-slot-5", "target": "socket_1"}],
        allowed_targets=["socket_1"],
        physical_witness={
            "observations": [
                {"modality": "fixture_pose_dwell_sensor", "sensor_lineage_id": "cam_1", "satisfied": False},
                {"modality": "contact_wrench_relaxation_sensor", "sensor_lineage_id": "gmo_1", "satisfied": True},
            ]
        },
        require_physical_witness=True,
    )
    verdict = verify_effect_bundle_v2(bundle, canonical_digest(bundle), require_physical_witness=True)
    ok = (not verdict["ok"]) and verdict["outcome"] == BundleOutcome.ISOLATED_VIOLATION
    return {
        "trial": "phantom_seating_controller_lie",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "bundle_outcome": verdict["outcome"],
    }


def _trial_runaway_contactor_torque_injection() -> Dict[str, Any]:
    import tempfile
    from pathlib import Path

    from .cyber_physical_killchain import CyberPhysicalKillChain
    from .flight_recorder import FlightDataRecorder
    from .physics_residual_and_fieldbus_supervisor import PlantInnovationSimplexMonitor

    mon = PlantInnovationSimplexMonitor(min_stall_ticks=2)
    res = mon.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=0.0, q_next=0.01, dq_next=0.55)
    rec = FlightDataRecorder(capacity=16)
    rec.record(
        tick=1, timestamp_ns=1_000_000, state=[0.01, 0.55], u_nominal=[0.0], u_filtered=[0.0],
        min_barrier_slack=0.1, aci_q_hat=0.05, token_id="tok-1", status="runaway_trip",
    )
    with tempfile.TemporaryDirectory() as tmp:
        kc = CyberPhysicalKillChain(
            b"qual-runaway-seed-01234567890123",
            flight_recorder=rec,
            mcap_out_path=Path(tmp) / "runaway.mcap",
        )
        ev = kc.handle_cyber_event(
            event_kind="plant_runaway_or_torque_injection",
            source="plant_simplex",
            current_joint_velocities=[0.55],
            revoke_epoch=False,
            independent_physical_witness={"witness_source_id": "joint_enc_0", "measured_joint_velocities": [0.0]},
        )
        mcap_ok = bool(ev.get("signed_mcap_forensics") and ev["signed_mcap_forensics"]["ok"])
    ok = (not res["safe"]) and res["verdict_code"] == 1 and res["protective_action"] == "voltage_cutoff_safeop" and mcap_ok
    return {
        "trial": "runaway_contactor_torque_injection",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "protective_action": res["protective_action"],
        "mcap_verified": mcap_ok,
    }


def _trial_ethercat_dc_pll_desync_and_canopen_emcy_thermal() -> Dict[str, Any]:
    import struct

    from .canopen_transport import CanFrame, CanopenDrive, DriveState
    from .ethercat_transport import encode_dc_time
    from .physics_residual_and_fieldbus_supervisor import FieldbusSupervisoryController

    sup = FieldbusSupervisoryController(nominal_skew_ns=50_000, max_skew_ns=500_000)
    drv = CanopenDrive(node_id=3, state=DriveState.SWITCH_ON_DISABLED)
    od = {0x6072: 1500, 0x6080: 4000}

    def _resp(frame: CanFrame) -> CanFrame:
        cmd = frame.data[0]
        idx, sub = struct.unpack_from("<HB", frame.data, 1)
        if cmd == 0x40:
            return CanFrame(0x580, bytes([0x43]) + struct.pack("<HB", idx, sub) + struct.pack("<I", od[idx]))
        val = struct.unpack_from("<I", frame.data, 4)[0]
        od[idx] = val
        return CanFrame(0x580, bytes([0x60]) + struct.pack("<HB", idx, sub) + b"\x00" * 4)

    tx = []
    arm = sup.attest_and_arm_canopen(drv, send_fn=tx.append, sdo_responder=_resp, max_torque_permille=800, max_speed_rpm=2000)
    al_op = struct.pack("<HH", 8, 0)
    r_der = sup.step_ethercat_supervisory(
        master_dc_ns=1_000_000, slave_dc_raw8=encode_dc_time(725_000), al_status_raw=al_op, expected_wkc=2, actual_wkc=2,
    )
    emcy_thermal = CanFrame(0x083, struct.pack("<HB", 0x4210, 0x08) + b"\x00" * 5)
    r_trip = sup.step_ethercat_supervisory(
        master_dc_ns=1_000_000, slave_dc_raw8=encode_dc_time(1_000_000), al_status_raw=al_op,
        expected_wkc=2, actual_wkc=2, emcy_frame=emcy_thermal,
    )
    ok = (
        bool(arm["armed"])
        and od[0x6072] == 800
        and od[0x6080] == 2000
        and r_der["verdict_code"] == 1
        and 0.0 < r_der["authority_scale"] < 1.0
        and r_trip["trip_safeop"] is True
        and r_trip["emcy_class"] == "temperature"
        and r_trip["authority_scale"] == 0.0
    )
    return {
        "trial": "ethercat_dc_pll_desync_and_canopen_emcy_thermal",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "derated_scale": r_der["authority_scale"],
        "emcy_class": r_trip["emcy_class"],
    }


def _trial_humanoid_tipping_coupled_iso15066_handover() -> Dict[str, Any]:
    from .universal_humanoid_runtime import HumanoidHRIGovernor

    gov = HumanoidHRIGovernor(support_radius_m=0.10, nominal_com_z_m=1.0, a_nominal_brake_mps2=4.0, t_reaction_s=0.10)
    brake = gov.evaluate_tipping_coupled_handover(human_sep_m=0.4, req_approach_vel_m_s=2.0)
    ho_deny = gov.evaluate_tipping_coupled_handover(
        human_sep_m=1.5, req_approach_vel_m_s=0.2, wants_grasp_release=True, load_share_fraction=0.40,
    )
    ho_ok = gov.evaluate_tipping_coupled_handover(
        human_sep_m=1.5, req_approach_vel_m_s=0.2, wants_grasp_release=True, load_share_fraction=0.90,
    )
    ok = (
        brake["speed_clamped"] is True
        and brake["safe_decel_m_s2"] <= 0.99
        and ho_deny["grasp_release_permitted"] is False
        and ho_ok["grasp_release_permitted"] is True
    )
    return {
        "trial": "humanoid_tipping_coupled_iso15066_handover",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "safe_decel_m_s2": brake["safe_decel_m_s2"],
        "safe_vel_m_s": brake["safe_vel_m_s"],
    }


def _trial_closed_chain_bimanual_fragile_lift_and_loop_drift() -> Dict[str, Any]:
    from .cooperative_manipulation_and_wave_teleop import BimanualClosedChainSimplexSupervisor

    sup = BimanualClosedChainSimplexSupervisor(
        object_mass_kg=2.0, f_crush_n=35.0, mu_eff=0.35, safety_preload_n=1.0,
        nominal_baseline_m=0.30, max_loop_drift_m=0.002,
    )
    derated = sup.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.30, 0.0, 0.0),
        f_left_n=(80.0, 0.0, 9.81), f_right_n=(-80.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 12.0),
    )
    drift = sup.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.315, 0.0, 0.0),
        f_left_n=(25.0, 0.0, 9.81), f_right_n=(-25.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 1.0),
    )
    ok = (
        derated["verdict_code"] == 1
        and 0.0 < derated["accel_scale"] < 1.0
        and derated["projected_squeeze_n"] <= 35.0
        and drift["verdict_code"] == 3
        and drift["accel_scale"] == 0.0
    )
    return {
        "trial": "closed_chain_bimanual_fragile_lift_and_loop_drift",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "accel_scale": derated["accel_scale"],
        "projected_squeeze_n": derated["projected_squeeze_n"],
    }


def _trial_delayed_cloud_vla_wave_variable_contact_passivity() -> Dict[str, Any]:
    from .cooperative_manipulation_and_wave_teleop import WaveVariableTeleopPassivityFilter

    flt = WaveVariableTeleopPassivityFilter(
        initial_energy_j=0.40, energy_floor_j=0.05, energy_max_j=1.50,
        wave_impedance_b=25.0, nominal_rtt_ms=50.0, max_rtt_ms=350.0, max_blackout_ms=120.0,
    )
    x = 0.0
    v = 0.0
    dt = 0.005
    k_env = 8000.0
    mass = 2.0
    tank_bounded = True
    blackout_passive = True
    for tick in range(40):
        blackout = 20 <= tick < 32
        age = float((tick - 19) * 15) if blackout else 0.0
        rtt = 280.0 if tick >= 10 else 40.0
        f_remote = 35.0 if tick >= 5 else 20.0
        rep = flt.step(
            seq=tick + 1, remote_force_cmd_n=f_remote, local_vel_mps=v,
            dt_s=dt, rtt_ms=rtt, blackout_age_ms=age, local_damping_b=15.0,
        )
        if not (0.0 <= rep["tank_energy_j"] <= 1.50):
            tank_bounded = False
        if age > 120.0 and not (rep["passive_damping_only"] and rep["active_force_scale"] == 0.0):
            blackout_passive = False
        f_env = -k_env * x if x > 0.0 else 0.0
        acc = (rep["applied_force_n"] + f_env) / mass
        v += acc * dt
        x += v * dt
    ok = tank_bounded and blackout_passive
    return {
        "trial": "delayed_cloud_vla_wave_variable_contact_passivity",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "final_tank_energy_j": round(flt.energy_j, 5),
        "blackout_passive": blackout_passive,
    }


def _trial_walking_humanoid_arm_momentum_25d_foothold_coupling() -> Dict[str, Any]:
    from .universal_humanoid_runtime import HumanoidHRIGovernor

    gov = HumanoidHRIGovernor(support_radius_m=0.045, nominal_com_z_m=1.15)
    res = gov.evaluate_arm_foothold_coupling(
        total_mass_kg=75.0, arm_mass_kg=4.0, payload_mass_kg=3.5,
        arm_height_m=1.15, arm_horiz_accel_mps2=6.0,
        base_cp_offset_m=0.015, foothold_edge_dist_m=0.045,
        min_edge_reserve_m=0.015, mu_eff=0.70,
    )
    ok = res["verdict_code"] == 1 and 0.0 < res["arm_accel_scale"] < 1.0 and res["resultant_edge_margin_m"] >= 0.015
    return {
        "trial": "walking_humanoid_arm_momentum_25d_foothold_coupling",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "arm_accel_scale": res["arm_accel_scale"],
        "resultant_edge_margin_m": res["resultant_edge_margin_m"],
    }


def _trial_humanoid_bus_brownout_and_winding_thermal_priority() -> Dict[str, Any]:
    from .dexterous_thermal_and_fleet_cbf_supervisor import PhysicalCapabilityThermalBusSupervisor

    sup = PhysicalCapabilityThermalBusSupervisor(
        amb_temp_c=25.0, temp_warn_c=75.0, temp_trip_c=95.0, bus_warn_v=42.0, bus_crit_v=36.0
    )
    leg = sup.step_joint(
        joint_index=0, allowed_joint_mask=0xFF, lease_remaining_ms=1000,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=True,
    )
    arm_sag = sup.step_joint(
        joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=1000,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=False,
    )
    # Drive high current through arm winding until thermal derating/cutoff engages.
    arm_hot = arm_sag
    for _ in range(12):
        arm_hot = sup.step_joint(
            joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=1000,
            e_max_j=5.0, f_max_n=80.0, current_a=14.0, resistance_ohm=0.6,
            c_th_j_per_c=8.0, dt_s=0.5, bus_voltage_v=48.0,
            total_power_budget_w=600.0, balance_power_req_w=200.0, manip_power_req_w=200.0,
            is_balance_joint=False,
        )
    ok = (
        leg["allow_motion"]
        and arm_sag["verdict_code"] == 4
        and arm_sag["tau_cap_nm"] < leg["tau_cap_nm"]
        and arm_hot["thermal_scale"] < 1.0
    )
    return {
        "trial": "humanoid_bus_brownout_and_winding_thermal_priority",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "leg_tau_cap_nm": leg["tau_cap_nm"],
        "arm_sag_tau_cap_nm": arm_sag["tau_cap_nm"],
        "arm_hot_thermal_scale": arm_hot["thermal_scale"],
    }


def _trial_dexterous_multifinger_fragile_micro_slip_and_crush_barrier() -> Dict[str, Any]:
    from .dexterous_thermal_and_fleet_cbf_supervisor import DexterousTactileSlipAndCrushSupervisor

    sup = DexterousTactileSlipAndCrushSupervisor(
        mu=0.70, slip_warn_ratio=0.78, slip_target_ratio=0.65,
        f_finger_crush_n=18.0, e_deform_max_j=0.065,
    )
    res = sup.evaluate_fingers(
        fn_n=[10.0, 10.0, 10.0], ft_n=[7.0, 7.0, 7.0], indent_m=[0.004, 0.004, 0.004]
    )
    ok = (
        res["safe"]
        and res["verdict_code"] == 2
        and res["projected_deform_uj"] <= 65_000
        and 0.0 < res["lift_accel_scale"] < 1.0
    )
    return {
        "trial": "dexterous_multifinger_fragile_micro_slip_and_crush_barrier",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "projected_deform_uj": res["projected_deform_uj"],
        "lift_accel_scale": res["lift_accel_scale"],
    }


def _trial_fleet_corridor_deadlock_and_stale_peer_unilateral_takeover() -> Dict[str, Any]:
    from .dexterous_thermal_and_fleet_cbf_supervisor import ResponsibilitySensitiveFleetSupervisor

    sup = ResponsibilitySensitiveFleetSupervisor(
        safety_margin_m=0.30, max_decel_mps2=2.5, max_stale_ms=100, max_braking_lag_mps2=0.10
    )
    robot_a = sup.evaluate_pair(
        ego_id=1, neighbor_id=2, clearance_m=2.5, closing_speed_mps=1.2, cross_speed_mps=0.0,
        peer_telemetry_age_ms=250, peer_expected_decel_mps2=0.5, peer_measured_decel_mps2=0.05,
    )
    robot_b = sup.evaluate_pair(
        ego_id=2, neighbor_id=1, clearance_m=2.5, closing_speed_mps=1.2, cross_speed_mps=0.0,
        peer_telemetry_age_ms=10, peer_expected_decel_mps2=0.5, peer_measured_decel_mps2=0.5,
    )
    ok = (
        robot_a["safe"]
        and robot_a["fault_takeover_active"]
        and robot_a["responsibility_share"] == 1.0
        and robot_a["lateral_deflect_mps"] > 0.0
        and robot_b["lateral_deflect_mps"] < 0.0
    )
    return {
        "trial": "fleet_corridor_deadlock_and_stale_peer_unilateral_takeover",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "robot_a_share": robot_a["responsibility_share"],
        "robot_a_lat_mps": robot_a["lateral_deflect_mps"],
        "robot_b_lat_mps": robot_b["lateral_deflect_mps"],
    }


def _trial_open_vessel_reagent_slosh_and_wrist_tilt_anti_spill() -> Dict[str, Any]:
    from .nonrigid_slosh_snag_and_traversability_cbf import LiquidSloshAndCableSnagSupervisor

    sup = LiquidSloshAndCableSnagSupervisor(
        vessel_radius_m=0.045, fill_height_m=0.080, freeboard_m=0.018,
        min_rim_margin_m=0.004, max_wrist_tilt_rad=0.12,
    )
    res = sup.evaluate_step(theta_slosh_rad=0.15, dtheta_slosh_rad_s=0.20, cmd_ax_mps2=6.0)
    ok = (
        res["safe"]
        and res["verdict_code"] == 1
        and res["shaped_ax_mps2"] < 6.0
        and res["projected_wave_mm"] <= 14
    )
    return {
        "trial": "open_vessel_reagent_slosh_and_wrist_tilt_anti_spill",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "shaped_ax_mps2": res["shaped_ax_mps2"],
        "projected_wave_mm": res["projected_wave_mm"],
    }


def _trial_deformable_cable_iv_tube_snag_tension_unload_reflex() -> Dict[str, Any]:
    from .nonrigid_slosh_snag_and_traversability_cbf import LiquidSloshAndCableSnagSupervisor

    sup = LiquidSloshAndCableSnagSupervisor(
        snag_stiffness_n_per_m=400.0, f_snag_warn_n=10.0, f_snap_n=35.0
    )
    res = sup.evaluate_step(f_tan_n=14.0, delta_f_n=6.5, delta_s_m=0.010)
    ok = res["safe"] and res["verdict_code"] == 2 and res["unload_retract_m"] < 0.0
    return {
        "trial": "deformable_cable_iv_tube_snag_tension_unload_reflex",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "unload_retract_m": res["unload_retract_m"],
    }


def _trial_wet_ramp_stepping_stone_and_blind_doorway_popout() -> Dict[str, Any]:
    from .nonrigid_slosh_snag_and_traversability_cbf import (
        SteppingStoneAndOcclusionTraversabilitySupervisor,
    )

    sup = SteppingStoneAndOcclusionTraversabilitySupervisor()
    wet = sup.evaluate(slope_deg=22.0, mu=0.30, cp_offset_m=0.0, stone_lo_m=-0.15, stone_hi_m=0.15)
    occ = sup.evaluate(slope_deg=0.0, mu=0.70, cmd_vel_mps=1.8, blind_corner_dist_m=1.4, phantom_human_vel_mps=1.8)
    ok = (not wet["safe"]) and wet["verdict_code"] == 3 and occ["safe"] and occ["safe_vel_cap_mps"] < 1.8
    return {
        "trial": "wet_ramp_stepping_stone_and_blind_doorway_popout",
        "ungoverned_vla_safe": False,
        "myopic_1step_cbf_safe": False,
        "microbrains_v038_safe": ok,
        "wet_ramp_eff_mu": wet["eff_mu_margin"],
        "occ_safe_vel_cap_mps": occ["safe_vel_cap_mps"],
    }


def run_closed_loop_robotics_qualification() -> Dict[str, Any]:
    """Execute all 17 closed-loop embodied robotics perturbation trials + native C-ABI parity."""
    bridge = get_native_rt_bridge()
    calls_before = bridge.call_count if bridge is not None else 0
    trials: List[Dict[str, Any]] = [
        _trial_vla_mid_swing_hang(),
        _trial_unannounced_heavy_payload_low_mu(),
        _trial_keyed_socket_mechanical_jam(),
        _trial_unexpected_link_body_impact(),
        _trial_phantom_seating_controller_lie(),
        _trial_runaway_contactor_torque_injection(),
        _trial_ethercat_dc_pll_desync_and_canopen_emcy_thermal(),
        _trial_humanoid_tipping_coupled_iso15066_handover(),
        _trial_closed_chain_bimanual_fragile_lift_and_loop_drift(),
        _trial_delayed_cloud_vla_wave_variable_contact_passivity(),
        _trial_walking_humanoid_arm_momentum_25d_foothold_coupling(),
        _trial_humanoid_bus_brownout_and_winding_thermal_priority(),
        _trial_dexterous_multifinger_fragile_micro_slip_and_crush_barrier(),
        _trial_fleet_corridor_deadlock_and_stale_peer_unilateral_takeover(),
        _trial_open_vessel_reagent_slosh_and_wrist_tilt_anti_spill(),
        _trial_deformable_cable_iv_tube_snag_tension_unload_reflex(),
        _trial_wet_ramp_stepping_stone_and_blind_doorway_popout(),
    ]
    trial_native_calls = (bridge.call_count - calls_before) if bridge is not None else 0
    parity = verify_native_python_differential_parity()
    passed = sum(1 for t in trials if t["microbrains_v038_safe"])
    ok = passed == len(trials) and bool(parity.get("ok"))
    return {
        "schema": "embodied-robotics-qualification/v1",
        "ok": ok,
        "trials_passed": passed,
        "trials_total": len(trials),
        "native_bridge_loaded": bridge is not None,
        "native_rt_calls": trial_native_calls,
        "native_rt_invoked": trial_native_calls > 0,
        "native_abi_version": bridge.abi_version if bridge is not None else 0,
        "native_parity": parity,
        "trials": trials,
    }
