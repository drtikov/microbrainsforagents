"""Comprehensive end-to-end tests for Aetheris Microbrains `v0.61.0` Unified Two-Track Vector Architecture.

Covers:
- P0.1: Whole-channel two-segment Bernstein interior tail escape & active-to-tail C0/C1/C2 join
- P0.2: Subdivided interval-arithmetic power/regen envelope & bounded 1-pass scale + recheck
- P0.3: CanonicalCommand bit-exact direct vs. APFX v4 parity, single-owner damping & elapsed < 0
- P0.4: ControlSession persistent shield, camera mask anti-spoof, future timestamp, non-finite dq,
        GR00T pre-shield veto (zero policy_client calls), atomic denial & stop_generation local brake
- P1 & D4: Bridge discovery cache (<=1 call), 64x4096 binary streaming digest, C=32 vs C=100 equivalence
- TLA+: Exhaustive Python BFS model check of WorldActionTokenServoSafety.tla (all 8 invariants, 0 deadlocks)
- R1 & R2: VectorSpaceDescriptor, reversible norm-aware WeightSpaceVSA (vsa-snapshot/2),
           competition-rank permutation-invariant RRF & conformal abstention, atomic PackedHDCRouterSnapshot
           + OpenCL 1.2 SWAR popcount32 + Rust Hamming parity, ordered VSA composition & ambiguity gap,
           strict dimension check in VSAAlgebraicAttentionEngine, DLP-scrubbed diagnostic episode recall
"""

from __future__ import annotations

from array import array
from collections import deque
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.action_token_session import ControlSession
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.brain_moe_orchestrator import MicroMoEOrchestrator
from aetheris_microbrains.core.dexterous_thermal_and_fleet_cbf_supervisor import (
    ElectricHumanoid128ActuatorBusSupervisor,
)
from aetheris_microbrains.core.high_dim_action_token_arbiter import (
    ActionToken10kLayout,
    BernsteinActionTokenArbiter,
    CanonicalCommand,
    CanonicalJointCommand,
    HighDimActionTokenDecoder,
    synthesize_c2_bernstein_token_from_targets,
)
from aetheris_microbrains.core.hyperdimensional_vsa_engine import HyperdimensionalVSAEngine
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    eval_local_c1_emergency_brake_step_py,
    eval_two_segment_bernstein5_channel_py,
    eval_vector_space_compatibility_py,
    get_bridge_discovery_call_count,
    get_native_rt_bridge,
    reset_native_rt_bridge_cache,
)
from aetheris_microbrains.core.opencl_microbrain_accelerator import (
    _OPENCL_KERNELS_SRC,
    OpenCLMicroBrainAccelerator,
)
from aetheris_microbrains.core.semantic_video_bottleneck_guard import (
    SemanticVideoBottleneckFrame,
    SemanticVideoBottleneckShield,
)
from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedCanonicalCommandSlotV4
from aetheris_microbrains.core.tool_routing_moe import ToolSchemaIndex
from aetheris_microbrains.core.robot_capability_registry import get_default_robot_registry
from aetheris_microbrains.core.vector_space_contract import VectorSpaceDescriptor
from aetheris_microbrains.core.vsa_algebraic_attention import VSAAlgebraicAttentionEngine
from aetheris_microbrains.core.weight_space_vsa import WeightSpaceVSA
from aetheris_microbrains.hosts.groot_policy_proxy import GR00TPolicySafetyProxy
from aetheris_microbrains.hosts.universal_humanoid_adapter import UniversalHumanoidAdapter
from aetheris_microbrains.recall import store as recall_store

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v061_version_abi_kani_stages_and_wiring() -> None:
    assert mb.__version__ == "0.62.0"
    assert EXPECTED_RT_ABI_VERSION == 0x003E0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003E0001

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))["claims"]
    assert len(claims) == 186
    assert sum(1 for c in claims if c.get("lane") == "fast") == 30

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True
    assert (tos["stages_passed"], tos["stages_total"]) == (49, 49)

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True
    assert (probes["passed"], probes["total"]) == (130, 130)


def test_p01_interior_tail_escape_and_join_continuity_rust_python_parity() -> None:
    # Exact counterexample from VECTOR_ARCHITECTURE_PLAN.md: tail_p=[0,0,4,0,0,0] reaches 1.3824 > 1.0 rad
    for use_native in (False, True):
        rc, ok, _, flags = eval_two_segment_bernstein5_channel_py(
            active_p_urad=(0, 0, 0, 0, 0, 0),
            tail_p_urad=(0, 0, 4_000_000, 0, 0, 0),
            tau_ff_m_nm=(0, 0, 0, 0, 0, 0),
            kp_m_nm_rad=(10_000, 20_000, 40_000, 80_000),
            kd_m_nms_rad=(1_000, 2_000, 3_000, 4_000),
            live_q_urad=0,
            live_dq_urad_s=0,
            q_min_urad=-1_000_000,
            q_max_urad=1_000_000,
            dq_max_urad_s=10_000_000,
            ddq_max_urad_s2=500_000_000,
            use_native=use_native,
        )
        assert rc == 4 and ok is False and (flags & (1 << 3)) != 0

        # Active-to-tail C0 jump rejected (verdict 8)
        rc_c0, ok_c0, _, _ = eval_two_segment_bernstein5_channel_py(
            active_p_urad=(0, 0, 0, 0, 0, 10_000),
            tail_p_urad=(50_000, 50_000, 50_000, 50_000, 50_000, 50_000),
            live_q_urad=0,
            live_dq_urad_s=0,
            q_min_urad=-1_000_000,
            q_max_urad=1_000_000,
            dq_max_urad_s=10_000_000,
            ddq_max_urad_s2=500_000_000,
            use_native=use_native,
        )
        assert rc_c0 == 8 and ok_c0 is False

        # Active-to-tail duration-scaled C1 mismatch rejected (verdict 8)
        rc_c1, ok_c1, _, _ = eval_two_segment_bernstein5_channel_py(
            active_p_urad=(0, 0, 0, 0, 0, 50_000),
            tail_p_urad=(50_000, 50_000, 50_000, 50_000, 50_000, 50_000),
            live_q_urad=0,
            live_dq_urad_s=0,
            q_min_urad=-1_000_000,
            q_max_urad=1_000_000,
            dq_max_urad_s=10_000_000,
            ddq_max_urad_s2=500_000_000,
            use_native=use_native,
        )
        assert rc_c1 == 8 and ok_c1 is False

        # C2 join requires tail_p[3] == tail_p[4] == tail_p[5]
        rc_c2, ok_c2, _, _ = eval_two_segment_bernstein5_channel_py(
            active_p_urad=(0, 0, 0, 0, 0, 0),
            tail_p_urad=(0, 0, 0, 10_000, 0, 0),
            live_q_urad=0,
            live_dq_urad_s=0,
            q_min_urad=-1_000_000,
            q_max_urad=1_000_000,
            dq_max_urad_s=10_000_000,
            ddq_max_urad_s2=500_000_000,
            require_c2_join=True,
            use_native=use_native,
        )
        assert rc_c2 == 7 and ok_c2 is False


def test_p02_interval_off_midpoint_bus_derate_and_unconverged_reject() -> None:
    from aetheris_microbrains.core.native_rt_bridge import _eval_segment_power_interval_mw_py

    # Symmetric torque knots: zero at midpoint s=0.5, huge peak off-midpoint at knot[1] and knot[4]
    p = (0, 50_000, 100_000, 150_000, 200_000, 250_000)
    tau = (0, 100_000, 0, 0, -100_000, 0)
    left_pr, right_pr, peak_abs_tau = _eval_segment_power_interval_mw_py(p, tau, 0, 0, 0, 0, 250, 400, 50)
    assert peak_abs_tau > 0
    assert left_pr[0] > 0 and right_pr[1] > 0

    prof = get_default_robot_registry().get("humanoid_100dof_full_electric_class")
    bus = ElectricHumanoid128ActuatorBusSupervisor(max_motoring_power_w=100.0)
    session = ControlSession(profile=prof, n_actuators=100, coords_per_actuator=32, bus_supervisor=bus)
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=32),
        live_q=[0.0] * 100,
        live_dq=[0.0] * 100,
        target_q=[0.01] * 100,
        tau_ff=[100.0] * 100,
    )
    slot_v4 = CertifiedCanonicalCommandSlotV4(
        n_actuators=100,
        profile_digest32=session.profile_digest32,
        joint_order_digest32=session.joint_order_digest32,
        auth_key=b"test-p02-key-0123456789abcdef012",
    )
    try:
        tkt, _ = session.observe(bottleneck_frame=None, live_q=[0.0] * 100, live_dq=[0.0] * 100, now_ns=1_000_000_000)
        assert tkt is not None
        rcp = session.certify_and_publish(tok, ticket=tkt, now_ns=1_000_000_000, apfx_v4_slot=slot_v4)
        if rcp.allowed:
            assert rcp.approved_command is not None and rcp.approved_command.adjustment_applied is True
            snap = slot_v4.read_canonical_command()
            assert snap is not None
            # Joint 99 MUST NOT carry unscaled 100 Nm (100_000 mNm)
            assert max(abs(x) for x in snap["joints"][99].tau_ff_m_nm) < 90_000
    finally:
        slot_v4.close()
    # Unconverged second pass MUST fail closed (single Tier-0 actuator guarantees pass-1 soft derate)
    sess_1 = ControlSession(profile=prof, n_actuators=1, coords_per_actuator=32, bus_supervisor=bus)
    tok_1 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        live_q=[0.0],
        live_dq=[0.0],
        target_q=[0.01],
        tau_ff=[100.0],
    )
    tkt2, _ = sess_1.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_050_000_000)
    assert tkt2 is not None
    rcp2 = sess_1.certify_and_publish(tok_1, ticket=tkt2, now_ns=1_050_000_000, force_unconverged_test=True)
    assert rcp2.allowed is False
    assert rcp2.reason == "envelope_recheck_unconverged"


def test_p03_apfx_v4_bit_exact_parity_single_owner_damping_and_negative_clock() -> None:
    jc = CanonicalJointCommand(
        joint_index=0,
        active_p_urad=(0, 20_000, 60_000, 120_000, 180_000, 200_000),
        tail_p_urad=(200_000, 280_000, 280_000, 280_000, 280_000, 280_000),
        tau_ff_m_nm=(10_000, 12_000, 14_000, 14_000, 12_000, 10_000),
        kp_m_nm_rad=(10_000, 20_000, 40_000, 80_000),
        kd_m_nms_rad=(1_000, 2_000, 3_000, 4_000),
    )
    cmd = CanonicalCommand((jc,), active_duration_ms=50, tail_duration_ms=200, damping_owner="pd_kd_only")
    arb = BernsteinActionTokenArbiter(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        q_min=[-1.0],
        q_max=[1.0],
        dq_max=[20.0],
        damping_owner="pd_kd_only",
    )
    arb.commit_canonical_command(cmd)
    slot = CertifiedCanonicalCommandSlotV4(n_actuators=1, auth_key=b"test-p03-key-012")
    try:
        t0 = 1_000_000_000
        slot.publish_canonical_command(cmd, t_issued_ns=t0)
        # Check every ms 0..300 plus +-1 ns around 50 ms and 250 ms
        check_ns = [ms * 1_000_000 for ms in range(0, 301, 5)] + [
            49_999_999, 50_000_000, 50_000_001,
            249_999_999, 250_000_000, 250_000_001,
        ]
        for el in check_ns:
            d = arb.evaluate_1khz(el, current_dq=[0.7])
            s = slot.sample_1khz(t0 + el, [0.7])
            assert d["mode"] == s["mode"]
            assert abs(d["q_des"][0] - s["q_des"][0]) < 1e-12
            assert abs(d["dq_des"][0] - s["dq_des"][0]) < 1e-12
            assert abs(d["tau_ff"][0] - s["tau_ff"][0]) < 1e-12
            assert abs(d["kp"][0] - s["kp"][0]) < 1e-12
            assert abs(d["kd"][0] - s["kd"][0]) < 1e-12

        # Post-tail hold under pd_kd_only emits tau_ff == 0.0 (no double damping)
        s_hold = slot.sample_1khz(t0 + 260_000_000, [0.7])
        assert s_hold["mode"] == "balanced_zero_vel_hold"
        assert s_hold["tau_ff"][0] == 0.0

        # Negative elapsed fails closed (never falls through to tail completed hold)
        s_neg = slot.sample_1khz(t0 - 1, [0.7])
        assert s_neg["mode"] == "invalid_clock_hold"
        assert s_neg["kp"][0] == 0.0
    finally:
        slot.close()


def test_p04_persistent_shield_mask_spoof_future_ts_nonfinite_dq_and_groot_preshield() -> None:
    # 1. Persistent freeze detection across UniversalHumanoidAdapter.step_payload
    adapter = UniversalHumanoidAdapter(get_default_robot_registry().get("humanoid_100dof_full_electric_class"))
    fr = SemanticVideoBottleneckFrame(
        vectors=((1.0, 0.2), (0.2, 1.0)),
        camera_timestamps_ns={"cam0": 990_000_000, "cam1": 991_000_000},
        active_camera_mask=0b11,
    )
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=32),
        live_q=[0.0] * 100,
        live_dq=[0.5] * 100,
        target_q=[0.01] * 100,
    )
    r1 = adapter.step_payload({
        "protocol": "action_token_32", "action_token": tok, "q": [0.0] * 100, "dq": [0.5] * 100,
        "bottleneck_frame": fr, "now_ns": 1_000_000_000, "frame_seq": 1,
    })
    assert r1["allowed"] is True
    adapter.step_payload({
        "protocol": "action_token_32", "action_token": tok, "q": [0.0] * 100, "dq": [0.5] * 100,
        "bottleneck_frame": fr, "now_ns": 1_000_000_000, "frame_seq": 2,
    })
    r3 = adapter.step_payload({
        "protocol": "action_token_32", "action_token": tok, "q": [0.0] * 100, "dq": [0.5] * 100,
        "bottleneck_frame": fr, "now_ns": 1_000_000_000, "frame_seq": 3,
    })
    assert r3["allowed"] is False and r3["semantic_bottleneck"]["verdict"] == 4

    # 2. Camera mask spoof, future timestamp & non-finite dq
    sh = SemanticVideoBottleneckShield(required_camera_mask=0b11)
    spoof = SemanticVideoBottleneckFrame(
        vectors=((1.0, 0.2), (0.2, 1.0)),
        camera_timestamps_ns={"cam0": 990_000_000},
        active_camera_mask=0b11,
    )
    assert sh.evaluate(spoof, now_ns=1_000_000_000)["verdict"] == 1

    future = SemanticVideoBottleneckFrame(
        vectors=((1.0, 0.2), (0.2, 1.0)),
        camera_timestamps_ns={"cam0": 990_000_000, "cam1": 1_010_000_000},
        active_camera_mask=0b11,
    )
    assert sh.evaluate(future, now_ns=1_000_000_000)["verdict"] == 2

    nonfin = sh.evaluate(fr, now_ns=1_000_000_000, joint_velocities_rad_s=[0.1, float("nan")])
    assert nonfin["admit_to_transformer"] is False and nonfin["reason"] == "non_finite_joint_velocity"

    # 3. GR00TPolicySafetyProxy makes ZERO policy_client calls on invalid frame & revokes APFX v4
    calls = [0]

    class _Client:
        def get_action(self, _obs: Dict[str, Any]) -> List[float]:
            calls[0] += 1
            return [0.0] * (29 * 32)

    proxy = GR00TPolicySafetyProxy(_Client(), robot="unitree_g1_29dof")
    res = proxy.get_action(
        {
            "control_mode": "action_token_32",
            "coords_per_actuator": 32,
            "current_q": [0.0] * 29,
            "current_dq": [0.2] * 29,
            "semantic_bottleneck_frame": spoof,
        },
        t_issued_ns=1_000_000_000,
    )
    assert res["allowed"] is False and calls[0] == 0

    # 4. Mid-segment revocation engages local_c1_emergency_brake without jumping to A[5]
    qn, dqn = eval_local_c1_emergency_brake_step_py(
        q_meas_urad=50_000, dq_meas_urad_s=1_000_000, q_min_urad=-1_000_000, q_max_urad=1_000_000,
        a_brake_max_urad_s2=10_000_000, dt_us=1_000, use_native=True,
    )
    assert abs(qn - 50_000) <= 2_000 and abs(dqn) < 1_000_000


def test_p1_bridge_discovery_cache_fast_digest_and_c32_equivalence() -> None:
    reset_native_rt_bridge_cache()
    before = get_bridge_discovery_call_count()
    prof = get_default_robot_registry().get("humanoid_100dof_full_electric_class")
    sess = ControlSession(profile=prof, n_actuators=100, coords_per_actuator=100)
    tok100 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=100),
        live_q=[0.0] * 100, live_dq=[0.0] * 100, target_q=[0.01] * 100,
    )
    tok32 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=32),
        live_q=[0.0] * 100, live_dq=[0.0] * 100, target_q=[0.01] * 100,
    )
    tkt1, _ = sess.observe(bottleneck_frame=None, live_q=[0.0] * 100, live_dq=[0.0] * 100, now_ns=1_000_000_000)
    assert tkt1 is not None
    rcp100 = sess.certify_and_publish(tok100, ticket=tkt1, now_ns=1_000_000_000)
    tkt2, _ = sess.observe(bottleneck_frame=None, live_q=[0.0] * 100, live_dq=[0.0] * 100, now_ns=1_050_000_000)
    assert tkt2 is not None
    rcp32 = sess.certify_and_publish(tok32, ticket=tkt2, now_ns=1_050_000_000, coords_per_actuator=32)
    assert rcp100.allowed and rcp32.allowed
    assert rcp100.approved_command is not None and rcp32.approved_command is not None
    assert rcp100.approved_command.canonical_command_sha256 == rcp32.approved_command.canonical_command_sha256
    assert get_bridge_discovery_call_count() - before <= 1

    # strict_extension_zero rejects non-zero coord[47]
    bad100 = list(tok100)
    bad100[47] = 0.123
    dec = HighDimActionTokenDecoder(ActionToken10kLayout(n_actuators=100, coords_per_actuator=100, strict_extension_zero=True))
    with pytest.raises(ValueError, match="undeclared_nonzero_extension_coordinate"):
        dec.decode(bad100)

    # 64 x 4096 contiguous streaming binary digest is fast and deterministic
    buf = array("d", (0.01 * ((i % 13) + 1) for i in range(64 * 4096)))
    fr = SemanticVideoBottleneckFrame.from_flat_buffer(
        buf, n_tokens=64, token_dim=4096,
        camera_timestamps_ns={"cam0": 990_000_000, "cam1": 991_000_000},
        active_camera_mask=0b11,
    )
    t0 = time.perf_counter()
    d1 = fr.compute_digest()
    d2 = fr.compute_digest()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert d1 == d2 and len(d1) == 64 and elapsed_ms < 250.0


def test_tla_world_action_token_servo_safety_v2_exhaustive_bfs() -> None:
    """Exhaustive BFS mirror of `spec/WorldActionTokenServoSafety.tla` checking all 8 invariants."""
    init = ("CLEAN", 0, 0, 0, True, 0, 0, False, True, 0, "IDLE", "NOMINAL")
    visited = {init}
    q = deque([init])
    visions = ("CLEAN", "OOD_MILD", "FROZEN_ENCODER", "COLLISION_CONTRADICTION")

    def _check_invariants(st):
        vis, shm, comm, samp, pend, sg, asg, tv, tzt, tick, mode, bus = st
        assert (comm % 2) == 0 and (samp % 2) == 0 and samp <= comm
        assert (mode != "ACTIVE_SPLINE") or tv
        if vis in ("FROZEN_ENCODER", "COLLISION_CONTRADICTION"):
            assert mode != "ACTIVE_SPLINE"
        if sg > asg:
            assert mode != "ACTIVE_SPLINE"
        if tick >= 2:
            assert mode != "ACTIVE_SPLINE"
        if tv:
            assert tzt is True
        if bus == "OVP_CRIT":
            assert mode != "ACTIVE_SPLINE"

    while q:
        st = q.popleft()
        _check_invariants(st)
        vis, shm, comm, samp, pend, sg, asg, tv, tzt, tick, mode, bus = st
        succs = []
        if mode != "OVP_HALT":
            for nv in visions:
                if nv != vis:
                    if nv in ("FROZEN_ENCODER", "COLLISION_CONTRADICTION"):
                        nsg = sg + 1 if sg < 2 else sg
                        nm = ("LOCAL_C1_BRAKE" if tick < 2 else "SAFE_STOP_TAIL") if mode == "ACTIVE_SPLINE" else mode
                    else:
                        nsg, nm = sg, mode
                    succs.append((nv, shm, comm, samp, pend, nsg, asg, tv, tzt, tick, nm, bus))
        if (shm % 2) == 0 and pend and sg < 2:
            nm = ("LOCAL_C1_BRAKE" if tick < 2 else "SAFE_STOP_TAIL") if mode == "ACTIVE_SPLINE" else mode
            succs.append((vis, shm, comm, samp, False, sg + 1, asg, tv, tzt, tick, nm, bus))
        if (shm % 2) == 0 and shm < 6 and bus != "OVP_CRIT" and vis in ("CLEAN", "OOD_MILD") and tzt and pend:
            succs.append((vis, shm + 1, comm, samp, pend, sg, asg, tv, tzt, tick, mode, bus))
        if (shm % 2) == 1:
            succs.append((vis, shm, comm, comm, pend, sg, asg, tv, tzt, tick, mode, bus))
        if (shm % 2) == 1 and shm < 6:
            if vis in ("CLEAN", "OOD_MILD") and bus != "OVP_CRIT" and tzt and pend:
                succs.append((vis, shm + 1, shm + 1, shm + 1, pend, sg, sg, True, tzt, 0, "ACTIVE_SPLINE", bus))
            else:
                nm = ("LOCAL_C1_BRAKE" if tick < 2 else "SAFE_STOP_TAIL") if mode == "ACTIVE_SPLINE" else mode
                succs.append((vis, shm + 1, comm, samp, pend, sg, asg, False, tzt, tick, nm, bus))
        if mode in ("ACTIVE_SPLINE", "SAFE_STOP_TAIL", "LOCAL_C1_BRAKE") and tick < 4:
            nt = tick + 1
            if sg > asg:
                nm = "LOCAL_C1_BRAKE" if nt < 2 else "BALANCED_HOLD"
            elif nt < 2 and (shm % 2) == 0 and tv and vis in ("CLEAN", "OOD_MILD") and bus != "OVP_CRIT":
                nm = "ACTIVE_SPLINE"
            elif nt < 4:
                nm = "LOCAL_C1_BRAKE" if mode == "LOCAL_C1_BRAKE" else "SAFE_STOP_TAIL"
            else:
                nm = "BALANCED_HOLD"
            succs.append((vis, shm, comm, samp, pend, sg, asg, tv, tzt, nt, nm, bus))
        if mode != "OVP_HALT":
            if bus == "NOMINAL":
                succs.append((vis, shm, comm, samp, pend, sg, asg, tv, tzt, tick, mode, "REGEN_SURGE_CLAMPED"))
            succs.append((vis, shm, comm, samp, pend, sg, asg, tv, tzt, tick, "OVP_HALT", "OVP_CRIT"))
        if shm == 6 or mode in ("BALANCED_HOLD", "OVP_HALT") or not pend:
            succs.append(st)
        assert len(succs) > 0, f"deadlock state: {st}"
        for nxt in succs:
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    assert len(visited) > 50


def test_r1_r2_vector_space_vsa_rrf_hdc_opencl_and_episode_recall(tmp_path: Path) -> None:
    # 1. VectorSpaceDescriptor cross-space & authority firewall + Rust parity
    d_emb = VectorSpaceDescriptor(
        space_id="emb", revision=1, dimension=16, algebra_kind="DENSE_UNIT_EMBEDDING", normalization="unit_l2"
    )
    assert d_emb.validate_operation("cosine", require_control_authority=True)["verdict"] == 5
    rc_v, ok_v = eval_vector_space_compatibility_py(
        lhs_tag=d_emb.tag_u32, rhs_tag=d_emb.tag_u32, lhs_dim=16, rhs_dim=16, lhs_rev=1, rhs_rev=1,
        algebra_kind_code=d_emb.algebra_kind_code, op_code=50, authority_class_code=0,
        require_control_authority=True, use_native=True,
    )
    assert rc_v == 5 and ok_v is False

    # 2. Reversible norm-aware WeightSpaceVSA (vsa-snapshot/2) + Fleet Change Review
    rng = np.random.default_rng(7)
    w1 = {"layer0": rng.standard_normal((8, 8)).astype(np.float32)}
    w2 = {"layer0": rng.standard_normal((8, 8)).astype(np.float32)}
    vsa = WeightSpaceVSA(dimension=256)
    vsa.store_brain_weights("alpha", w1)
    snap1 = vsa.memory_bundle.copy()
    vsa.store_brain_weights("alpha", w1)  # duplicate upsert must be idempotent
    assert np.allclose(vsa.memory_bundle, snap1, atol=1e-5)
    vsa.store_brain_weights("alpha", w2)
    fresh = WeightSpaceVSA(dimension=256)
    fresh.store_brain_weights("alpha", w2)
    assert np.allclose(vsa.memory_bundle, fresh.memory_bundle, atol=1e-5)
    review = vsa.review_candidate_weights("alpha", {"layer0": 2.5 * w2["layer0"]}, max_norm_ratio_drift=2.0)
    assert review["norm_ratio_drift_flagged"] is True and review["authority"] is False
    out_npz = tmp_path / "fleet_v2.npz"
    vsa.save(out_npz)
    loaded = WeightSpaceVSA.load(out_npz)
    assert loaded.domain_layer_norms == vsa.domain_layer_norms

    # 3. Competition-rank permutation-invariant RRF, malformed dense fallback & abstention
    schemas = [
        {"name": "t_alpha", "description": "read sensor telemetry"},
        {"name": "t_beta", "description": "read sensor telemetry"},
    ]
    idx_f = ToolSchemaIndex(schemas)
    idx_r = ToolSchemaIndex(list(reversed(schemas)))
    assert dict(idx_f.query("read sensor telemetry")) == dict(idx_r.query("read sensor telemetry"))
    idx_bad = ToolSchemaIndex(schemas, embed_fn=lambda _t: [float("nan"), 1.0])
    assert idx_bad.dense_matrix is None and idx_bad.dense_fallback_count >= 1
    assert idx_bad.recommend_tools("zzzzqqqqnonexistent")["abstained"] is True

    # 4. OpenCL 1.2 SWAR popcount32 & Rust 320xU32 Hamming parity + HDC router snapshot cache
    assert "aetheris_popcount32" in _OPENCL_KERNELS_SRC
    assert "popcount(" not in _OPENCL_KERNELS_SRC.split("hdc_hamming_search")[1].split("}")[0]
    accel = OpenCLMicroBrainAccelerator.get_instance()
    q_hv = accel.encode_text_hypervector(["sensor", "imu"])
    cb_hv = np.stack([q_hv, accel.encode_text_hypervector(["commit", "git"])], axis=0)
    d_cpu = accel.hdc_hamming_distances_u32(q_hv, cb_hv, use_native_rust=False)
    d_rs = accel.hdc_hamming_distances_u32(q_hv, cb_hv, use_native_rust=True)
    assert np.array_equal(d_cpu, d_rs) and int(d_rs[0]) == 0
    moe = MicroMoEOrchestrator.get_instance()
    r_h1 = moe.route_query_hdc(["sensor", "imu"])
    if r_h1.get("success"):
        r_h2 = moe.route_query_hdc(["sensor", "imu"])
        assert r_h2["cache_hit"] is True and r_h2["authority"] is False

    # 5. Ordered HyperdimensionalVSAEngine & strict VSAAlgebraicAttentionEngine
    hvsa = HyperdimensionalVSAEngine(hd_dim=128)
    with pytest.raises(ValueError, match="equal length"):
        hvsa.compose_tool_pipeline(["read", "write"], ["src"])
    comp = hvsa.compose_tool_pipeline(["read", "transform", "read"], ["src", "mid", "dst"])
    assert len(comp["step_resonances"]) == 3 and comp["authority"] is False
    with pytest.raises(ValueError, match="dimension"):
        hvsa.factorize_resonator([1.0] * 32, ["read"], ["src"])
    fac = hvsa.factorize_resonator(comp["holographic_vector"], ["read", "transform", "write"], ["src", "mid", "dst"])
    assert "tool_ambiguity_gap" in fac and fac["authority"] is False

    attn = VSAAlgebraicAttentionEngine(dimension=64)
    with pytest.raises(ValueError, match="dimension"):
        attn.bind_and_accumulate(np.ones(16), np.ones(64))

    # 6. Redacted diagnostic episode vector recall in recall/store.py
    ws = tmp_path / "ws"
    ws.mkdir()
    desc = {
        "space_id": "aetheris.episode_diag",
        "revision": 1,
        "dimension": 4,
        "algebra_kind": "DENSE_UNIT_EMBEDDING",
        "normalization": "unit_l2",
    }
    rec = recall_store.index_diagnostic_episode_vector(
        ws,
        episode_id="ep_001",
        space_descriptor=desc,
        summary_vector=[1.0, 0.0, 0.0, 0.0],
        summary_text="fault with token=ghp_1234567890abcdefghijklmnopqrstuvwxyz1234",
        robot_profile_id="generic_humanoid_100dof",
        outcome_tag="tail_denied",
    )
    assert rec["authority"] is False and "ghp_1234567890" not in rec["redacted_summary"]
    found = recall_store.search_diagnostic_episode_vectors(
        ws, space_descriptor=desc, query_vector=[1.0, 0.0, 0.0, 0.0], robot_profile_id="generic_humanoid_100dof"
    )
    assert found["count"] == 1 and found["authority"] is False
    assert found["hits"][0]["episode_id"] == "ep_001"


def test_v061_groot_proxy_vla_latency_expires_observation_ticket() -> None:
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=29, coords_per_actuator=32),
        live_q=[0.0] * 29,
        live_dq=[0.0] * 29,
        target_q=[0.01] * 29,
    )

    class _SlowClient:
        def get_action(self, _obs: Dict[str, Any]) -> List[float]:
            time.sleep(0.06)
            return tok

    fr = SemanticVideoBottleneckFrame(
        vectors=((1.0, 0.2), (0.2, 1.0)),
        camera_timestamps_ns={"cam0": 990_000_000, "cam1": 991_000_000},
        active_camera_mask=0b11,
    )
    proxy = GR00TPolicySafetyProxy(_SlowClient(), robot="unitree_g1_29dof")
    prof = get_default_robot_registry().get("unitree_g1_29dof")
    proxy._action_token_session = ControlSession(
        profile=prof,
        n_actuators=29,
        coords_per_actuator=32,
        ticket_ttl_ns=20_000_000,
    )
    res = proxy.get_action(
        {
            "control_mode": "action_token_32",
            "coords_per_actuator": 32,
            "current_q": [0.0] * 29,
            "current_dq": [0.0] * 29,
            "semantic_bottleneck_frame": fr,
        },
        t_issued_ns=1_000_000_000,
    )
    assert res["allowed"] is False
    assert res["reason"] == "observation_ticket_expired"

    # Omitting now_ns must use real time.monotonic_ns(), rejecting an old synthetic ticket timestamp.
    sess = ControlSession(profile=prof, n_actuators=1, coords_per_actuator=32, ticket_ttl_ns=20_000_000)
    tkt_old, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_000_000_000)
    assert tkt_old is not None
    tok_1 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        live_q=[0.0],
        live_dq=[0.0],
        target_q=[0.01],
    )
    rcp_old = sess.certify_and_publish(tok_1, ticket=tkt_old, now_ns=None)
    assert rcp_old.allowed is False
    assert rcp_old.reason == "observation_ticket_expired"


def test_v061_control_session_stale_state_revision_and_post_denial_invalidation() -> None:
    prof = get_default_robot_registry().get("unitree_g1_29dof")
    sess = ControlSession(profile=prof, n_actuators=1, coords_per_actuator=32)
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        live_q=[0.0],
        live_dq=[0.0],
        target_q=[0.01],
    )
    tkt_a, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_000_000_000, stream_id="cam_a")
    tkt_b, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_010_000_000, stream_id="cam_b")
    assert tkt_a is not None and tkt_b is not None

    rcp_a = sess.certify_and_publish(tok, ticket=tkt_a, now_ns=1_010_000_000)
    assert rcp_a.allowed is False
    assert rcp_a.reason in ("observation_ticket_stale_state_revision", "invalid_or_expired_observation_ticket")

    # Issuing ticket C and triggering a stop/rejection invalidates ticket C immediately.
    tkt_c, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_020_000_000, stream_id="cam_c")
    assert tkt_c is not None
    sess._bump_stop_generation()
    rcp_c = sess.certify_and_publish(tok, ticket=tkt_c, now_ns=1_020_000_000)
    assert rcp_c.allowed is False
    assert rcp_c.reason == "invalid_or_expired_observation_ticket"


def test_v061_vector_space_descriptor_full_field_parity_and_unit_l2_norm() -> None:
    base = VectorSpaceDescriptor(
        space_id="emb",
        revision=1,
        dimension=4,
        algebra_kind="DENSE_UNIT_EMBEDDING",
        dtype="float32",
        metric="cosine",
        normalization="unit_l2",
        authority_class="advisory_only",
    )
    variants = [
        (
            base,
            "cosine",
            50,
            VectorSpaceDescriptor(
                space_id="emb", revision=1, dimension=4, algebra_kind="DENSE_UNIT_EMBEDDING",
                dtype="float16", metric="cosine", normalization="unit_l2", authority_class="advisory_only",
            ),
        ),
        (
            base,
            "cosine",
            50,
            VectorSpaceDescriptor(
                space_id="emb", revision=1, dimension=4, algebra_kind="DENSE_UNIT_EMBEDDING",
                dtype="float32", metric="l2", normalization="unit_l2", authority_class="advisory_only",
            ),
        ),
        (
            VectorSpaceDescriptor(
                space_id="hrr", revision=1, dimension=4, algebra_kind="HRR_CIRCULAR_REAL",
                dtype="float32", metric="cosine", normalization="unit_l2", authority_class="advisory_only",
            ),
            "cosine",
            50,
            VectorSpaceDescriptor(
                space_id="hrr", revision=1, dimension=4, algebra_kind="HRR_CIRCULAR_REAL",
                dtype="float32", metric="cosine", normalization="none", authority_class="advisory_only",
            ),
        ),
        (
            VectorSpaceDescriptor(
                space_id="ctrl", revision=1, dimension=4, algebra_kind="PHYSICAL_SPLINE_CANONICAL_I64",
                unit_frame="urad_mnm", dtype="int64", metric="l2", normalization="none",
                authority_class="advisory_only",
            ),
            "two_segment_certify",
            0,
            VectorSpaceDescriptor(
                space_id="ctrl", revision=1, dimension=4, algebra_kind="PHYSICAL_SPLINE_CANONICAL_I64",
                unit_frame="urad_mnm", dtype="int64", metric="l2", normalization="none",
                authority_class="control_certified_candidate",
            ),
        ),
    ]
    for lhs, op_name, op_code, other in variants:
        py_res = lhs.validate_operation(op_name, other)
        rc_rs, ok_rs = eval_vector_space_compatibility_py(
            lhs_tag=lhs.tag_u32,
            rhs_tag=other.tag_u32,
            lhs_dim=lhs.dimension,
            rhs_dim=other.dimension,
            lhs_rev=lhs.revision,
            rhs_rev=other.revision,
            algebra_kind_code=lhs.algebra_kind_code,
            op_code=op_code,
            authority_class_code=lhs.authority_class_code,
            require_control_authority=False,
            use_native=True,
        )
        assert py_res["verdict"] == 2
        assert rc_rs == 2 and ok_rs is False

    # unit_l2 descriptor must reject unnormalized vectors by default and accept unit vectors.
    ok_bad, err_bad = base.validate_vector_1d([10.0, 0.0, 0.0, 0.0])
    assert ok_bad is False and err_bad == "vector_not_unit_l2_normalized"
    ok_raw, err_raw = base.validate_vector_1d([10.0, 0.0, 0.0, 0.0], require_unit_norm=False)
    assert ok_raw is True and err_raw == "ok"
    ok_unit, err_unit = base.validate_vector_1d([1.0, 0.0, 0.0, 0.0])
    assert ok_unit is True and err_unit == "ok"


def test_v061_control_session_bounded_ticket_memory() -> None:
    prof = get_default_robot_registry().get("unitree_g1_29dof")
    sess = ControlSession(
        profile=prof,
        n_actuators=1,
        coords_per_actuator=32,
        max_ticket_history=8,
        max_streams=4,
    )
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        live_q=[0.0],
        live_dq=[0.0],
        target_q=[0.01],
    )
    for i in range(25):
        sid = f"stream_{i % 6}"
        t_ns = 1_000_000_000 + i * 50_000_000
        tkt, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=t_ns, stream_id=sid)
        assert tkt is not None
        rcp = sess.certify_and_publish(tok, ticket=tkt, now_ns=t_ns)
        assert rcp.allowed is True
    assert len(sess._consumed_tickets) <= 8
    assert len(sess._consumed_ticket_order) <= 8
    assert len(sess._active_ticket_ids) == 0
    assert len(sess._last_frame_seq) <= 4
    assert len(sess._shields) <= 4
