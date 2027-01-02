"""End-to-end tests for v0.60.0 Ultra-Dense Semantic Video Bottleneck Firewall,
20 Hz (50 ms) 10,000-D Bernstein Action-Token Shield, APFX v3 Seqlock SHM Bus,
and 128-DoF (u128) Electric Humanoid Bidirectional Regen-OVP / Tendon TCB.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import aetheris_microbrains as mb
from aetheris_microbrains.autonomy.clawmetry_robotics_exporter import export_workcell_effect_to_clawmetry_journal
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.dexterous_thermal_and_fleet_cbf_supervisor import (
    ElectricHumanoid128ActuatorBusSupervisor,
)
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.high_dim_action_token_arbiter import (
    ActionToken10kLayout,
    BernsteinActionTokenArbiter,
    eval_bernstein5_and_deriv,
    synthesize_c2_bernstein_token_from_targets,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    eval_128dof_electric_bus_regen_and_tendon_py,
    eval_bernstein5_spline_channel_bounds_py,
    eval_semantic_video_bottleneck_shield_py,
    get_native_rt_bridge,
    sample_bernstein5_q16_py,
)
from aetheris_microbrains.core.robot_capability_registry import (
    CompatibilityLevel,
    get_default_robot_registry,
)
from aetheris_microbrains.core.semantic_video_bottleneck_guard import (
    SemanticVideoBottleneckFrame,
    SemanticVideoBottleneckShield,
)
from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedSplineTokenSlot
from aetheris_microbrains.core.universal_humanoid_runtime import UniversalHumanoidRuntime
from aetheris_microbrains.hosts.groot_policy_proxy import GR00TPolicySafetyProxy
from aetheris_microbrains.hosts.universal_humanoid_adapter import UniversalHumanoidAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v060_version_abi_kani_and_gates():
    assert mb.__version__ == "0.62.0"
    assert EXPECTED_RT_ABI_VERSION == 0x003E0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003E0001

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))["claims"]
    assert len(claims) == 186
    assert sum(1 for c in claims if c.get("lane") == "fast") == 30

    tos = verify_trust_os_compositional_assurance()
    assert tos["ok"] is True
    assert tos["stages_passed"] == 49
    assert tos["stages_total"] == 49

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True
    assert probes["total"] == 130
    assert probes["passed"] == 130


def test_v060_semantic_video_bottleneck_firewall_all_fault_classes():
    shield = SemanticVideoBottleneckShield(
        required_camera_mask=0b11,
        max_cam_age_ms=35.0,
        max_cam_skew_ms=5.0,
        max_frozen_ticks=2,
        ood_warn=1.0,
        ood_crit=2.0,
    )
    now = 1_000_000_000
    good = SemanticVideoBottleneckFrame(
        vectors=((1.0, 2.0, 3.0), (2.5, 0.5, 1.5), (0.8, 3.1, 0.4)),
        camera_timestamps_ns={"head": now - 10_000_000, "wrist": now - 9_000_000},
        active_camera_mask=0b11,
        frame_set_sha256="a" * 64,
        predicted_free_space=True,
        ood_energy=0.5,
    )
    r0 = shield.evaluate(good, now_ns=now, joint_velocities_rad_s=[0.5, -0.2])
    assert r0["admit_to_transformer"] is True
    assert r0["authority_scale_q16"] == 65_536
    assert r0["verdict"] == 0

    # Missing camera quorum
    r_quorum = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.1, 2.1, 3.1), (2.6, 0.4, 1.6), (0.9, 3.0, 0.5)),
            camera_timestamps_ns={"head": now - 5_000_000},
            active_camera_mask=0b01,
        ),
        now_ns=now,
    )
    assert r_quorum["admit_to_transformer"] is False and r_quorum["verdict"] == 1

    # Stale camera AoI (>35ms)
    r_stale = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.2, 2.2, 3.2), (2.7, 0.3, 1.7), (1.0, 2.9, 0.6)),
            camera_timestamps_ns={"head": now - 40_000_000, "wrist": now - 5_000_000},
            active_camera_mask=0b11,
        ),
        now_ns=now,
    )
    assert r_stale["admit_to_transformer"] is False and r_stale["verdict"] == 2

    # Inter-camera skew (>5ms)
    r_skew = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.3, 2.3, 3.3), (2.8, 0.2, 1.8), (1.1, 2.8, 0.7)),
            camera_timestamps_ns={"head": now - 15_000_000, "wrist": now - 5_000_000},
            active_camera_mask=0b11,
        ),
        now_ns=now,
    )
    assert r_skew["admit_to_transformer"] is False and r_skew["verdict"] == 3

    # Frozen latent encoder under physical motion (2 consecutive identical frames)
    shield.reset()
    shield.evaluate(good, now_ns=now, joint_velocities_rad_s=[0.8])
    r_fz1 = shield.evaluate(good, now_ns=now, joint_velocities_rad_s=[0.8])
    assert r_fz1["admit_to_transformer"] is True  # tick 1 < max_frozen_ticks=2
    r_fz2 = shield.evaluate(good, now_ns=now, joint_velocities_rad_s=[0.8])
    assert r_fz2["admit_to_transformer"] is False
    assert r_fz2["force_safe_stop_tail"] is True
    assert r_fz2["verdict"] == 4

    # Rank-1 constant-token collapse
    shield.reset()
    r_col = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
            camera_timestamps_ns={"head": now - 5_000_000, "wrist": now - 5_000_000},
            active_camera_mask=0b11,
        ),
        now_ns=now,
    )
    assert r_col["admit_to_transformer"] is False and r_col["verdict"] == 5

    # Visuo-proprioceptive collision contradiction
    r_vp = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.5, 2.1, 3.0), (2.2, 0.7, 1.4)),
            camera_timestamps_ns={"head": now - 5_000_000, "wrist": now - 5_000_000},
            active_camera_mask=0b11,
            predicted_free_space=True,
        ),
        now_ns=now,
        gmo_residual_nm=12.0,
    )
    assert r_vp["admit_to_transformer"] is False and r_vp["verdict"] == 6

    # Mild OOD -> graduated authority derating in (0, 1)
    r_ood = shield.evaluate(
        SemanticVideoBottleneckFrame(
            vectors=((1.9, 2.5, 2.8), (2.0, 0.9, 1.2)),
            camera_timestamps_ns={"head": now - 5_000_000, "wrist": now - 5_000_000},
            active_camera_mask=0b11,
            predicted_free_space=True,
            ood_energy=1.5,
        ),
        now_ns=now,
    )
    assert r_ood["admit_to_transformer"] is True
    assert r_ood["verdict"] == 8
    assert 0.49 <= r_ood["authority_scale"] <= 0.51


def test_v060_10kd_bernstein_token_continuous_bounds_and_apfx_v3_stall_tail():
    layout = ActionToken10kLayout(n_actuators=100, coords_per_actuator=100)
    assert layout.total_dim == 10_000
    live_q = [0.0] * 100
    live_dq = [0.0] * 100
    target_q = [0.025 if j % 2 == 0 else -0.015 for j in range(100)]
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=layout,
        live_q=live_q,
        live_dq=live_dq,
        target_q=target_q,
        tau_ff=[1.5] * 100,
    )
    assert len(tok) == 10_000

    arb = BernsteinActionTokenArbiter(
        layout=layout,
        q_min=[-1.5] * 100,
        q_max=[1.5] * 100,
        dq_max=[12.0] * 100,
    )
    t0 = time.perf_counter_ns()
    adm = arb.admit_token(tok, live_q=live_q, live_dq=live_dq, semantic_digest="s" * 64, cam_frame_set_hash="c" * 64)
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    assert adm["admitted"] is True
    assert adm["token_dim"] == 10_000
    assert adm["vla_token_witness"]["schema"] == "vla-token-witness/2"
    # Fast deterministic gate budget check
    assert dt_ms < 50.0

    # Verify zero inter-sample overshoot across all 50 1-ms ticks inside [0, 50 ms]
    for ms in range(50):
        samp = arb.evaluate_1khz(ms * 1_000_000)
        assert samp["phase"] == "active_bernstein_50ms"
        for j in range(100):
            assert -1.5 <= samp["q_des"][j] <= 1.5
            assert abs(samp["dq_des"][j]) <= 12.0

    # Reject C0 jump
    tok_c0 = list(tok)
    tok_c0[0] = 0.25
    r_c0 = arb.admit_token(tok_c0, live_q=live_q, live_dq=live_dq)
    assert r_c0["admitted"] is False and r_c0["verdict"] == 2

    # Reject non-zero terminal braking-tail velocity
    tok_nz = synthesize_c2_bernstein_token_from_targets(
        layout=layout, live_q=live_q, live_dq=live_dq, target_q=target_q, zero_tail_velocity=False
    )
    r_nz = arb.admit_token(tok_nz, live_q=live_q, live_dq=live_dq)
    assert r_nz["admitted"] is False and r_nz["verdict"] == 7

    # APFX v3 authenticated Seqlock 20 Hz -> 1 kHz & 51 ms GPU stall tail recovery
    key = b"v060-apfx-v3-secret-key-32-byte!"
    with CertifiedSplineTokenSlot(n_actuators=100, auth_key=key, unlink_on_exit=True) as slot:
        seq = slot.write_spline_token(adm["channels"], t_issued_ns=10_000_000_000)
        assert (seq & 1) == 0
        s25 = slot.sample_1khz(10_025_000_000, [0.0] * 100)
        assert s25["mode"] == "active_bernstein_50ms"
        s51 = slot.sample_1khz(10_051_000_000, [0.0] * 100)
        assert s51["mode"] == "certified_braking_tail_200ms"
        s260 = slot.sample_1khz(10_260_000_000, [0.0] * 100)
        assert s260["mode"] == "balanced_zero_vel_hold"
        assert all(v == 0.0 for v in s260["dq_des"])


def test_v060_128dof_electric_bus_regen_ovp_tendon_and_registry_profiles(tmp_path: Path):
    reg = get_default_robot_registry()
    for rid, expected_dof, expected_hand in (
        ("humanoid_74dof_dual_22hand_class", 74, 44),
        ("humanoid_100dof_full_electric_class", 100, 64),
    ):
        prof = reg.get(rid)
        assert prof.n_dof == expected_dof
        assert prof.hand_dof == expected_hand
        assert prof.maturity_level == CompatibilityLevel.L1_PROFILE
        assert prof.oem_sdk_public is False
        assert prof.hardware_validated is False
        assert prof.validate_invariants() == []

    sup = ElectricHumanoid128ActuatorBusSupervisor(
        max_motoring_power_w=1000.0,
        max_regen_absorb_w=500.0,
        bus_uvlo_crit_v=40.0,
        bus_ovp_regen_crit_v=58.0,
        tendon_min_pretension_n=2.0,
        tendon_max_snap_n=200.0,
    )
    assert sup.evaluate_actuator(joint_index=127, allowed_joint_mask_u128=(1 << 127))["permitted"] is True
    assert sup.evaluate_actuator(joint_index=128, allowed_joint_mask_u128=(1 << 128) - 1)["permitted"] is False
    assert sup.evaluate_actuator(joint_index=99, allowed_joint_mask_u128=(1 << 64) - 1)["permitted"] is False

    # Tendon slack & snap vetoes
    assert sup.evaluate_actuator(joint_index=70, allowed_joint_mask_u128=(1 << 128) - 1, is_tendon_drive=True, tendon_tension_n=0.5)["verdict"] == 2
    assert sup.evaluate_actuator(joint_index=70, allowed_joint_mask_u128=(1 << 128) - 1, is_tendon_drive=True, tendon_tension_n=250.0)["verdict"] == 2

    # Regen OVP hard cutoff vs. active regen current clamp
    assert sup.evaluate_actuator(joint_index=0, allowed_joint_mask_u128=(1 << 128) - 1, bus_voltage_v=59.5)["verdict"] == 4
    reg_res = sup.evaluate_actuator(
        joint_index=99, allowed_joint_mask_u128=(1 << 128) - 1, net_bus_power_w=-1000.0, bus_voltage_v=48.0
    )
    assert reg_res["permitted"] is True and reg_res["regen_clamped"] is True and reg_res["torque_scale"] == 0.5

    # Whole-body runtime + adapter + ClawMetry robotics witness export
    prof100 = reg.get("humanoid_100dof_full_electric_class")
    rec = FlightDataRecorder(capacity=64)
    adapter = UniversalHumanoidAdapter(prof100, flight_recorder=rec)
    lay = ActionToken10kLayout(n_actuators=100, coords_per_actuator=100)
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=lay, live_q=list(prof100.nominal_q), live_dq=[0.0] * 100, target_q=list(prof100.nominal_q)
    )
    now = 5_000_000_000
    bf = SemanticVideoBottleneckFrame(
        vectors=((1.0, 2.0, 3.0), (2.0, 1.0, 0.5)),
        camera_timestamps_ns={"head": now - 5_000_000, "wrist": now - 4_000_000},
        active_camera_mask=0b11,
        frame_set_sha256="f" * 64,
    )
    res = adapter.step_payload({
        "protocol": "world_action_token_10k",
        "action_token": tok,
        "q": list(prof100.nominal_q),
        "dq": [0.0] * 100,
        "bottleneck_frame": bf,
        "now_ns": now,
    })
    assert res["allowed"] is True
    assert res["vla_token_witness"]["token_dim"] == 10_000
    exp = export_workcell_effect_to_clawmetry_journal(
        {"schema": "effect-bundle/3", "artifact_digest": "a" * 64, "result": {"claims": {"physical_transition_observed": "pass"}}},
        {"mcap_summary_digest": "b" * 64},
        journal_dir=tmp_path,
        vla_token_witness=res["vla_token_witness"],
    )
    assert exp["outcome"] == "verified_physical"
    jline = (tmp_path / f"{exp['status']['run_id']}.jsonl").read_text(encoding="utf-8")
    assert "vla-token-witness/2" in jline


def test_v060_groot_policy_proxy_token_mode():
    lay = ActionToken10kLayout(n_actuators=29, coords_per_actuator=32)
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=lay, live_q=[0.0] * 29, live_dq=[0.0] * 29, target_q=[0.01] * 29
    )

    class _DummyPolicy:
        def get_action(self, obs):
            return tok

    with CertifiedSplineTokenSlot(n_actuators=29, unlink_on_exit=True) as slot:
        proxy = GR00TPolicySafetyProxy(
            _DummyPolicy(),
            robot="unitree_g1_29dof",
            apfx_v3_slot=slot,
            semantic_bottleneck_shield=SemanticVideoBottleneckShield(),
        )
        now = 2_000_000_000
        bf = SemanticVideoBottleneckFrame(
            vectors=((1.0, 2.0, 3.0), (2.2, 0.9, 1.1)),
            camera_timestamps_ns={"head": now - 5_000_000, "wrist": now - 4_000_000},
            active_camera_mask=0b11,
        )
        out = proxy.get_action(
            {
                "control_mode": "world_action_token_10k",
                "coords_per_actuator": 32,
                "current_q": [0.0] * 29,
                "current_dq": [0.0] * 29,
                "semantic_bottleneck_frame": bf,
            },
            t_issued_ns=now,
        )
        assert out["allowed"] is True
        assert out["apfx_seq"] is not None
        assert slot.sample_1khz(now + 10_000_000, [0.0] * 29)["mode"] == "active_bernstein_50ms"


def test_v060_native_rust_python_bit_exact_parity():
    for args in (
        dict(oldest_cam_age_us=10_000, inter_cam_skew_us=1_000),
        dict(oldest_cam_age_us=40_000, inter_cam_skew_us=1_000),
        dict(oldest_cam_age_us=10_000, latent_l1_delta_q16=10, joint_speed_l1_mrad_s=500, consecutive_frozen_ticks=3, max_frozen_ticks=2),
        dict(oldest_cam_age_us=10_000, ood_score_q16=98_304, ood_warn_q16=65_536, ood_crit_q16=131_072),
        dict(oldest_cam_age_us=10_000, visual_claims_free_space=True, proprioceptive_collision_detected=True),
    ):
        assert eval_semantic_video_bottleneck_shield_py(**args, use_native=True) == eval_semantic_video_bottleneck_shield_py(**args, use_native=False)

    for b_args in (
        dict(p_urad=[0, 1_000, 2_000, 3_000, 4_000, 5_000], tail_p4_urad=5_000, tail_p5_urad=5_000, live_q_urad=0, live_dq_urad_s=100_000, q_min_urad=-100_000, q_max_urad=100_000, dq_max_urad_s=500_000, ddq_max_urad_s2=50_000_000, c0_splice_tol_urad=1_000, c1_splice_tol_urad_s=50_000),
        dict(p_urad=[0, 1_000, 2_000, 3_000, 4_000, 5_000], tail_p4_urad=5_000, tail_p5_urad=5_500, live_q_urad=0, live_dq_urad_s=100_000, q_min_urad=-100_000, q_max_urad=100_000, dq_max_urad_s=500_000, ddq_max_urad_s2=50_000_000, c0_splice_tol_urad=1_000, c1_splice_tol_urad_s=50_000),
        dict(p_urad=[0, 20_000, 40_000, 60_000, 80_000, 100_000], tail_p4_urad=100_000, tail_p5_urad=100_000, live_q_urad=0, live_dq_urad_s=0, q_min_urad=-200_000, q_max_urad=200_000, dq_max_urad_s=500_000, ddq_max_urad_s2=50_000_000, c0_splice_tol_urad=1_000, c1_splice_tol_urad_s=50_000),
    ):
        assert eval_bernstein5_spline_channel_bounds_py(**b_args, use_native=True) == eval_bernstein5_spline_channel_bounds_py(**b_args, use_native=False)

    assert -100 <= sample_bernstein5_q16_py([0, -50, 100, 20, -10, 40], 32_768) <= 100
    q_mid, dq_mid = eval_bernstein5_and_deriv([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], 0.5, 0.05)
    assert abs(q_mid - 0.025) < 1e-6 and abs(dq_mid - 1.0) < 1e-6

    for e_args in (
        dict(joint_index=99, allowed_mask_lo=(1 << 64) - 1, allowed_mask_hi=(1 << 64) - 1, priority_tier=2, net_bus_power_mw=-2_000_000, max_regen_absorb_mw=1_000_000),
        dict(joint_index=128, allowed_mask_lo=(1 << 64) - 1, allowed_mask_hi=(1 << 64) - 1),
        dict(joint_index=3, allowed_mask_lo=0xFF, allowed_mask_hi=0, is_tendon_drive=True, tendon_tension_mn=100, tendon_min_pretension_mn=500, tendon_max_snap_mn=50_000),
        dict(joint_index=0, allowed_mask_lo=0xFF, allowed_mask_hi=0, bus_voltage_mv=60_000, bus_ovp_regen_crit_mv=58_000),
    ):
        assert eval_128dof_electric_bus_regen_and_tendon_py(**e_args, use_native=True) == eval_128dof_electric_bus_regen_and_tendon_py(**e_args, use_native=False)
