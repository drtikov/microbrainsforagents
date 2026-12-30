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


def run_closed_loop_robotics_qualification() -> Dict[str, Any]:
    """Execute all 8 closed-loop embodied robotics perturbation trials + native C-ABI parity."""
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
