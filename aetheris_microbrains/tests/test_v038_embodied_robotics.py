"""Comprehensive tests for Microbrains v0.38.0 Embodied Robotics & Attested C-ABI Execution."""

from __future__ import annotations

import pytest

from aetheris_microbrains.autonomy.contact_workcell import run_transactional_workcell
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_missions import export_mission_pceb_v2, mission
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.causal_effect_kernel import EffectOutcome, canonical_digest
from aetheris_microbrains.core.closed_loop_robotics_qualification import (
    run_closed_loop_robotics_qualification,
)
from aetheris_microbrains.core.contact_mode_automaton import (
    ContactReflexMode,
    GeneralizedMomentumObserver,
    HybridContactModeAutomaton,
)
from aetheris_microbrains.core.cyber_physical_pipeline import CyberPhysicalControlPipeline
from aetheris_microbrains.core.effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from aetheris_microbrains.core.native_attestation import evaluate_calibrated_point_speed_margin
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)
from aetheris_microbrains.core.online_payload_friction_cbf import (
    SetMembershipPayloadFrictionIdentifier,
    evaluate_payload_friction_coupled_viability,
)
from aetheris_microbrains.core.shm_sensorimotor_bus import SharedMemorySensorimotorBus
from aetheris_microbrains.core.vla_chunk_horizon import (
    ChunkArbiterMode,
    VLAChunkHorizonArbiter,
    quintic_blend_c2,
    synthesize_safe_stop_tail,
)
from aetheris_microbrains.hosts.isaac_inspection import Replay


def test_native_rt_bridge_parity_and_honest_fallback(monkeypatch):
    parity = verify_native_python_differential_parity()
    assert parity["ok"] is True
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION
        res = evaluate_calibrated_point_speed_margin(
            point_speed_m_s=1.2,
            calibrated=True,
            frame_id="base_link",
            calibration_digest="sha256:cal-v38",
            observation_age_s=0.05,
            max_age_s=0.5,
            registration_error_m=0.02,
            max_registration_error_m=0.2,
            require_native=True,
        )
        assert res["admitted"] is True
        assert res["native_invoked"] is True
        assert res["execution_backend"] == "rust-no-std-c-abi-executed"
        assert res["abi_version"] == EXPECTED_RT_ABI_VERSION

    # Explicit disable forces Python reference fallback & require_native fails closed
    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    py_res = evaluate_calibrated_point_speed_margin(
        point_speed_m_s=1.2,
        calibrated=True,
        frame_id="base_link",
        calibration_digest="sha256:cal-v38",
        observation_age_s=0.05,
        max_age_s=0.5,
        registration_error_m=0.02,
        max_registration_error_m=0.2,
    )
    assert py_res["admitted"] is True
    assert py_res["native_invoked"] is False
    assert py_res["execution_backend"] == "python-reference-executed"
    with pytest.raises(PermissionError, match="native_execution_not_invoked"):
        evaluate_calibrated_point_speed_margin(
            point_speed_m_s=1.2,
            calibrated=True,
            frame_id="base_link",
            calibration_digest="sha256:cal-v38",
            observation_age_s=0.05,
            max_age_s=0.5,
            registration_error_m=0.02,
            max_registration_error_m=0.2,
            require_native=True,
        )


def test_vla_chunk_horizon_c2_splice_and_safe_stop_tail_takeover():
    assert quintic_blend_c2(0.0) == (0.0, 0.0, 0.0)
    assert quintic_blend_c2(1.0) == (1.0, 0.0, 0.0)
    tq, tdq = synthesize_safe_stop_tail([0.2, -0.1], [1.0, -0.5], dt_s=0.05, a_brake_max=4.0)
    assert len(tq) >= 1 and tdq[-1] == [0.0, 0.0]

    arb = VLAChunkHorizonArbiter(
        q_min=[-2.0, -2.0],
        q_max=[2.0, 2.0],
        dq_max=[2.0, 2.0],
        dt_s=0.05,
        a_brake_max=4.0,
        blend_steps=2,
        max_staleness_s=0.25,
        initial_q=[0.0, 0.0],
    )
    # Reject stale chunk
    stale = arb.admit_chunk(
        q_steps=[[0.1, 0.0]], dq_steps=[[0.5, 0.0]], chunk_timestamp_s=1.0, now_s=2.0
    )
    assert not stale["admitted"] and stale["reason"] == "chunk_stale_or_future"

    # Reject non-zero terminal velocity tail
    bad_tail = arb.admit_chunk(
        q_steps=[[0.1, 0.0]],
        dq_steps=[[0.5, 0.0]],
        chunk_timestamp_s=10.0,
        now_s=10.0,
        tail_q_steps=[[0.2, 0.0]],
        tail_dq_steps=[[0.2, 0.0]],
    )
    assert not bad_tail["admitted"] and bad_tail["reason"] == "tail_terminal_velocity_nonzero"

    bus = SharedMemorySensorimotorBus(
        state_dim=2, control_dim=2, capacity=4, auth_key=b"v038-asmb-v2-bus-key-32-bytes!!!", unlink_on_exit=True
    )
    try:
        adm = arb.admit_chunk(
            q_steps=[[0.05 * (k + 1), 0.0] for k in range(5)],
            dq_steps=[[1.0, 0.0] for _ in range(5)],
            chunk_timestamp_s=10.0,
            now_s=10.0,
            obstacle_clearance_m=1.2,
            bus=bus,
            lease_generation=2,
        )
        assert adm["admitted"] is True
        rx = bus.read_latest_authenticated()
        assert rx["authenticated"] is True
    finally:
        bus.close()

    t1 = arb.step_1khz(planner_alive=True)
    assert t1["mode"] == ChunkArbiterMode.ACTIVE_CHUNK
    t2 = arb.step_1khz(planner_alive=False)
    assert t2["mode"] == ChunkArbiterMode.SAFE_STOP_TAIL and t2["tail_takeover"] is True
    for _ in range(10):
        tf = arb.step_1khz(planner_alive=False)
    assert tf["mode"] == ChunkArbiterMode.HALTED_SAFE_HOLD and tf["dq"] == [0.0, 0.0]


def test_gmo_contact_automaton_jam_and_upstream_link_impact():
    gmo = GeneralizedMomentumObserver(n_dof=2, gain_per_s=20.0)
    assert gmo.step(momentum=[0.0, 0.0], tau_motor=[0.0, 0.0], dynamic_bias=[0.0, 0.0], dt_s=0.001) == [0.0, 0.0]
    r = gmo.step(momentum=[0.4, 0.0], tau_motor=[0.0, 0.0], dynamic_bias=[0.0, 0.0], dt_s=0.001)
    assert r[0] > 5.0

    aut = HybridContactModeAutomaton(jam_force_n=5.0, max_contact_force_n=12.0, stall_progress_m=0.0005)
    assert aut.step(normal_force_n=0.0, contact_intent_authorized=True)["mode"] == ContactReflexMode.GUARDED_APPROACH
    assert aut.step(normal_force_n=1.0, progress_m=0.002)["mode"] == ContactReflexMode.COMPLIANT_CONTACT
    jam = aut.step(normal_force_n=7.0, progress_m=0.0001)
    assert jam["mode"] == ContactReflexMode.JAM_RETRACTION and jam["authority_scale"] < 0.0
    relieved = aut.step(normal_force_n=0.0, allow_retry=True)
    assert relieved["mode"] == ContactReflexMode.GUARDED_APPROACH

    # Upstream elbow impact with zero wrist F/T must latch IMPACT_SAFE_HOLD
    hit = aut.step(
        normal_force_n=0.5,
        gmo_residual_nm=r[0],
        wrist_ft_projected_nm=0.0,
        has_wrist_ft=True,
        upstream_impact_threshold_nm=5.0,
    )
    assert hit["mode"] == ContactReflexMode.IMPACT_SAFE_HOLD
    assert aut.reset_authenticated(False) is False
    assert aut.reset_authenticated(True) is True
    assert aut.mode == ContactReflexMode.FREE_SPACE


def test_set_membership_sysid_enclosure_and_coupled_viability():
    sysid = SetMembershipPayloadFrictionIdentifier(m_cap_kg=15.0, mu_min_floor=0.05, mu_init_hi=0.70)
    upd = sysid.observe_payload_force(net_payload_force_n=4.5 * 9.81, accel_plus_g_m_s2=9.81, force_noise_n=0.5, measured_com_offset_m=0.18)
    assert upd["updated"] is True
    assert sysid.m_lo_kg <= 4.5 <= sysid.m_hi_kg
    assert sysid.observe_payload_force(net_payload_force_n=1.0, accel_plus_g_m_s2=0.2)["updated"] is False

    s_dry = sysid.worst_case_braking_scale(robot_base_mass_kg=10.0, nominal_mu=0.70)
    sysid.observe_contact_slip(f_tan_n=2.2, f_norm_n=10.0, slip_speed_m_s=0.05, ratio_margin=0.02)
    s_wet = sysid.worst_case_braking_scale(robot_base_mass_kg=10.0, nominal_mu=0.70)
    assert 0.0 < s_wet < s_dry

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
    assert res["viable"] is False


def test_physical_effect_witness_missions_and_workcell(tmp_path):
    # 1. Single-lineage witness caps at UNRESOLVED_EVIDENCE
    common = dict(
        intent={"schema": "intent/1"},
        deployment={"schema": "deployment/1", "policy_version": "v0.38.0"},
        execution={"schema": "execution/1", "deployment_id": "t1"},
        slot_id="s1",
        target_resource="sock-1",
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={"sock-1": {"s": 0}},
        after_snapshot={"sock-1": {"s": 1}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": "s1", "target": "sock-1"}],
        allowed_targets=["sock-1"],
        require_physical_witness=True,
    )
    b_single = build_effect_bundle_v2(
        physical_witness={"observations": [{"modality": "cam", "sensor_lineage_id": "l1", "satisfied": True}]},
        **common,
    )
    v_single = verify_effect_bundle_v2(b_single, canonical_digest(b_single), require_physical_witness=True)
    assert v_single["outcome"] == BundleOutcome.UNRESOLVED_EVIDENCE
    assert v_single["assurance_categories"]["physical_outcome_witness"] == "unresolved"

    # 2. robot_missions exports verified 2PCEC PCEB v2 bundle with 2-lineage witness
    host = Host(tmp_path / "missions")
    mres = mission(host, "inspection-replay", Replay, 9, "clear")
    assert mres["state"] == "verified"
    exported = export_mission_pceb_v2(host, mres["mission"])
    assert exported is not None and exported["schema"] == "effect-bundle/2"
    v_exp = verify_effect_bundle_v2(exported, canonical_digest(exported), require_physical_witness=True)
    assert v_exp["outcome"] == BundleOutcome.VERIFIED
    assert v_exp["assurance_categories"]["physical_outcome_witness"] == "verified_multi_modal"

    # 3. contact_workcell transactional runner (analytical fallback works without mujoco)
    w_ok = run_transactional_workcell(tmp_path / "wc", "aligned", use_mujoco_if_available=False)
    assert w_ok["effect_outcome"] == EffectOutcome.COMMITTED
    assert w_ok["bundle_outcome"] == BundleOutcome.VERIFIED

    w_jam = run_transactional_workcell(tmp_path / "wc", "jam", use_mujoco_if_available=False)
    assert w_jam["jam_retraction_triggered"] is True
    assert w_jam["effect_outcome"] == EffectOutcome.ABORTED_PROVEN

    w_lie = run_transactional_workcell(
        tmp_path / "wc", "partial", controller_lie_seated=True, use_mujoco_if_available=False
    )
    assert w_lie["controller_claimed_completed"] is True
    assert w_lie["bundle_outcome"] == BundleOutcome.ISOLATED_VIOLATION


def test_cyber_physical_pipeline_embodied_step_and_qualification():
    pipe = CyberPhysicalControlPipeline(
        session_key32=b"v038-pipe-session-key-32-bytes!!",
        chunk_arbiter=VLAChunkHorizonArbiter(q_min=[-2.0], q_max=[2.0], dq_max=[2.0]),
        contact_automaton=HybridContactModeAutomaton(),
        sysid_identifier=SetMembershipPayloadFrictionIdentifier(m_cap_kg=10.0),
    )
    try:
        pipe.chunk_arbiter.admit_chunk(
            q_steps=[[0.1]], dq_steps=[[0.5]], chunk_timestamp_s=1.0, now_s=1.0
        )
        step = pipe.evaluate_embodied_step(planner_alive=False, normal_force_n=0.0)
        assert step["chunk_arbiter"]["mode"] == ChunkArbiterMode.SAFE_STOP_TAIL
    finally:
        pipe.close()

    qual = run_closed_loop_robotics_qualification()
    assert qual["ok"] is True
    assert qual["trials_passed"] == qual["trials_total"] and qual["trials_total"] >= 8

    bw = run_behavioral_wiring_probes()
    assert bw["ok"] is True
    assert bw["passed"] == bw["total"] and bw["total"] >= 10


def test_native_rt_invoked_tracks_actual_calls_and_step_uses_sysid():
    # 1. No optional modules attached -> native_rt_calls MUST be 0 even if bridge is loaded.
    pipe_empty = CyberPhysicalControlPipeline(session_key32=b"v038-empty-pipe-key-32-bytes!!!!")
    try:
        res_empty = pipe_empty.evaluate_embodied_step(planner_alive=True)
        assert res_empty["native_rt_calls"] == 0
        assert res_empty["native_rt_invoked"] is False
    finally:
        pipe_empty.close()

    # 2. Attached sysid_identifier actively tightens friction inside primary step(...) AND counts C-ABI calls.
    sysid = SetMembershipPayloadFrictionIdentifier(m_cap_kg=10.0, mu_min_floor=0.05, mu_init_hi=0.70)
    sysid.observe_contact_slip(f_tan_n=1.8, f_norm_n=10.0, slip_speed_m_s=0.05, ratio_margin=0.02)
    pipe_sys = CyberPhysicalControlPipeline(
        session_key32=b"v038-sysid-pipe-key-32-bytes!!!!",
        sysid_identifier=sysid,
    )
    try:
        step_emb = pipe_sys.evaluate_embodied_step(planner_alive=True)
        bridge = get_native_rt_bridge()
        if bridge is not None:
            assert step_emb["native_bridge_loaded"] is True
            assert step_emb["native_rt_calls"] > 0
            assert step_emb["native_rt_invoked"] is True
        else:
            assert step_emb["native_rt_calls"] == 0
            assert step_emb["native_rt_invoked"] is False

        out = pipe_sys.step(
            seq=1,
            publisher_id="planner-primary",
            lease_generation=1,
            state=[0.0, 0.0, 0.0],
            u_nominal=[1.0, 1.0],
            scene_text="",
            requested_vel_mps=1.0,
            requested_energy_j=1.0,
            requested_force_n=0.0,
            clearance_m=0.6,
            friction_scale=1.0,
            capsule_pairs=(),
            fk_delta_norm_m=0.01,
            perceptual_flow_norm=0.01,
            frame_sha256="a" * 64,
        )
        # SysID slip drop (mu_lo <= 0.16) must tighten braking viability inside step(...)
        assert out["viability"]["viable"] is False
        assert out["u_filtered"] == [0.0, 0.0]
        if bridge is not None:
            assert out["native_rt_calls"] > 0
            assert out["native_rt_invoked"] is True
    finally:
        pipe_sys.close()
