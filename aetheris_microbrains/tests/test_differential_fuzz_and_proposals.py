"""Comprehensive tests for embodied bundle, carry, compliance, power CBF, crossfade, Ed25519, URI guard, SEC-7/8."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import socket
import sys
import uuid

import pytest

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.actuator_bus_power_cbf import (
    ActuatorBusPowerCBF,
    ActuatorCurrentParams,
    RC2BatteryPackModel,
    bus_current,
    bus_current_native,
)
from aetheris_microbrains.core.capability_tokens import (
    CapabilityCaveat,
    attenuate_capability,
    extract_effective_taints,
    mint_root_capability,
)
from aetheris_microbrains.core.compliant_yield_and_momentum import (
    FallMitigationTuckReflex,
    GeneralizedMomentumCollisionObserver,
    ProprioceptiveInverseMotionEstimator,
    SelectiveCompliantYieldController,
)
from aetheris_microbrains.core.ed25519_and_uri_guard import (
    ContentAddressedAssetResolver,
    _ed_decode_point,
    _ed_encode_point,
    _ed_point_add,
    ed25519_is_small_order_point,
    ed25519_public_key_from_seed,
    ed25519_public_key_native,
    ed25519_public_key_python,
    ed25519_sign,
    ed25519_sign_native,
    ed25519_sign_python,
    ed25519_validate_public_key,
    ed25519_validate_public_key_native,
    ed25519_validate_public_key_python,
    ed25519_verify,
    ed25519_verify_native,
    ed25519_verify_python,
)
from aetheris_microbrains.core.embodied_bundle_verifier import (
    BUNDLE_SCHEMA_VERSION,
    extract_onnx_io_signature,
    verify_embodied_policy_bundle,
    verify_sim_export_action_equivalence,
)
from aetheris_microbrains.core.embodied_threat_guard import (
    mint_mission_envelope,
    verify_mission_envelope,
)
from aetheris_microbrains.core.fleet_bundle import (
    create_signed_fleet_bundle,
    verify_signed_fleet_bundle,
)
from aetheris_microbrains.core.hypervisor import AgentHypervisor
from aetheris_microbrains.core.layered_decision_engine import PolicyConfig
from aetheris_microbrains.core.legged_centroidal_cbf import AdaptiveFrictionSlipMonitor
from aetheris_microbrains.core.linear_state_space_microbrain import LinearStateSpaceMicroBrain
from aetheris_microbrains.core.liquid_state_reservoir import LiquidStateReservoir
from aetheris_microbrains.core.mode_crossfade_supervisor import (
    ModeCrossfadeSupervisor,
    ModeTerminationSpec,
    PolicyModeSpec,
    TransitionPrecondition,
    crossfade_blend_alpha,
    validate_mode_graph,
)
from aetheris_microbrains.core.recurrent_carry_and_delay import (
    CarryContractSpec,
    ObservationHistoryDelayBuffer,
    verify_carry_step,
)
from aetheris_microbrains.hook import evaluate_hook_payload

np = pytest.importorskip("numpy")


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib ONNX Protobuf Builder Helpers (M1)
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(data)) + data


def _pb_int_field(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _onnx_value_info(name: str, dims: list[int]) -> bytes:
    shape_bytes = b"".join(_pb_bytes(1, _pb_int_field(1, d)) for d in dims if d > 0)
    tensor_type = _pb_int_field(1, 1) + _pb_bytes(2, shape_bytes)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_bytes(1, name.encode("utf-8")) + _pb_bytes(2, type_proto)


def _build_minimal_onnx(
    inputs: dict[str, list[int]],
    outputs: dict[str, list[int]],
) -> bytes:
    graph_parts = [
        b"".join(_pb_bytes(11, _onnx_value_info(k, v)) for k, v in inputs.items()),
        b"".join(_pb_bytes(12, _onnx_value_info(k, v)) for k, v in outputs.items()),
    ]
    graph = b"".join(graph_parts)
    return _pb_int_field(1, 9) + _pb_bytes(7, graph)


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# ---------------------------------------------------------------------------
# M1: Offline Embodied Policy Bundle Verifier & CLI + Sim-Export Equivalence
# ---------------------------------------------------------------------------


def _make_valid_bundle(tmp_path: Path, *, sign_ed25519: bool = True) -> tuple[Path, bytes]:
    bundle_dir = tmp_path / "embodied_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joints = ["hip_l", "knee_l", "hip_r", "knee_r"]
    onnx_bytes = _build_minimal_onnx(
        inputs={
            "base_ang_vel": [1, 3],
            "projected_gravity": [1, 3],
            "joint_pos": [1, 4],
            "joint_vel": [1, 4],
            "velocity_commands": [1, 3],
            "measured_total_current": [1, 1],
            "h_state": [1, 16],
        },
        outputs={
            "motor_targets": [1, 4],
            "stiffness": [1, 4],
            "damping": [1, 4],
            "updated_h_state": [1, 16],
        },
    )
    (bundle_dir / "policy.onnx").write_bytes(onnx_bytes)
    settings = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "control_dt": 0.02,
        "hardware_revision": "biped-rev2",
        "vx_range": [-1.0, 1.5],
        "vy_range": [-0.5, 0.5],
        "wz_range": [-1.2, 1.2],
        "policy_joint_names": joints,
        "default_pose": [0.0, 0.4, 0.0, 0.4],
        "default_pose_kp": [30.0, 40.0, 30.0, 40.0],
        "default_pose_kd": [1.5, 2.0, 1.5, 2.0],
        "joint_pos_action_scale": 0.25,
        "warn_max_current": False,
        "apply_current_limits": True,
        "max_total_current": 32.0,
        "policy_inputs": [
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "velocity_commands",
            "measured_total_current",
        ],
        "policy_outputs": ["motor_targets", "stiffness", "damping", "updated_h_state"],
        "carry": {"h_state": [16]},
    }
    (bundle_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    seed = hashlib.sha256(b"test-bundle-signer").digest()
    pubkey = ed25519_public_key_from_seed(seed)
    unsigned_meta = {
        "hashes": {"policy.onnx": hashlib.sha256(onnx_bytes).hexdigest()},
        "created_at": "2026-12-07T00:00:00Z",
    }
    meta = dict(unsigned_meta)
    if sign_ed25519:
        payload = _canonical_json({"settings": settings, "metadata": unsigned_meta}).encode("utf-8")
        meta["signature_algorithm"] = "ed25519"
        meta["signature"] = ed25519_sign(seed, payload).hex()
    (bundle_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_dir, pubkey


def test_m1_embodied_policy_bundle_verifier_and_cli(tmp_path: Path, capsys) -> None:
    bundle_dir, pubkey = _make_valid_bundle(tmp_path)
    sig = extract_onnx_io_signature((bundle_dir / "policy.onnx").read_bytes())
    assert "motor_targets" in sig["outputs"]
    assert sig["outputs"]["motor_targets"] == [1, 4]

    res = verify_embodied_policy_bundle(bundle_dir, verify_key=pubkey)
    assert res["ok"] is True, res
    assert res["joint_count"] == 4

    rc = cli_main(["verify-bundle", str(bundle_dir), "--strict", "--verify-key", pubkey.hex(), "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True

    # Reject debug current-limit bypasses
    settings_path = bundle_dir / "settings.json"
    bad_settings = json.loads(settings_path.read_text(encoding="utf-8"))
    bad_settings["warn_max_current"] = True
    bad_settings["apply_current_limits"] = False
    settings_path.write_text(json.dumps(bad_settings), encoding="utf-8")
    res_bad = verify_embodied_policy_bundle(bundle_dir, verify_key=pubkey)
    assert res_bad["ok"] is False
    assert any("warn_max_current" in p for p in res_bad["problems"])
    assert any("apply_current_limits" in p for p in res_bad["problems"])

    # Reject unsafe serialized artifacts (.pt / .pkl)
    (bundle_dir / "rogue.pt").write_bytes(b"pickle")
    res_unsafe = verify_embodied_policy_bundle(bundle_dir, verify_key=pubkey)
    assert res_unsafe["ok"] is False
    assert any(".pt" in p or "rogue.pt" in p for p in res_unsafe["problems"])


def test_m1_bundle_rejects_onnx_tamper_and_missing_carry_output(tmp_path: Path) -> None:
    bundle_dir, pubkey = _make_valid_bundle(tmp_path)
    tampered = _build_minimal_onnx(
        inputs={
            "base_ang_vel": [1, 3],
            "projected_gravity": [1, 3],
            "joint_pos": [1, 4],
            "joint_vel": [1, 4],
            "velocity_commands": [1, 3],
            "measured_total_current": [1, 1],
            "h_state": [1, 16],
        },
        outputs={
            "motor_targets": [1, 4],
            "stiffness": [1, 4],
            "damping": [1, 4],
        },
    )
    (bundle_dir / "policy.onnx").write_bytes(tampered)
    res = verify_embodied_policy_bundle(bundle_dir, verify_key=pubkey)
    assert res["ok"] is False
    assert any("updated_h_state" in p for p in res["problems"])
    assert any("SHA-256 mismatch" in p for p in res["problems"])


def test_m1_sim_export_action_equivalence() -> None:
    ok_res = verify_sim_export_action_equivalence(
        raw_actions=[0.4, -0.8, 0.2, 0.0],
        exported_motor_targets=[0.1, 0.2, 0.15, 0.4],
        action_scale=0.25,
        action_offset=[0.0, 0.4, 0.1, 0.4],
        joint_names=["hip_l", "knee_l", "hip_r", "knee_r"],
    )
    assert ok_res["ok"] is True

    bad_offset = verify_sim_export_action_equivalence(
        raw_actions=[0.0, 0.0],
        exported_motor_targets=[0.0, 0.0],
        action_scale=0.25,
        action_offset=0.0,
        uses_dynamic_offset=True,
        term_is_dynamic_offset=False,
    )
    assert bad_offset["ok"] is False
    assert bad_offset["reason"] == "offset_strategy_mismatch"

    bad_affine = verify_sim_export_action_equivalence(
        raw_actions=[1.0, 0.0],
        exported_motor_targets=[0.9, 0.0],
        action_scale=0.25,
        action_offset=0.0,
    )
    assert bad_affine["ok"] is False
    assert bad_affine["reason"] == "motor_target_affine_mismatch"


# ---------------------------------------------------------------------------
# M2: Pure-Functional Recurrent Carry Contracts & Delayed Observation Ring
# ---------------------------------------------------------------------------


def test_m2_carry_contract_and_observation_delay_buffer() -> None:
    spec = CarryContractSpec({"hidden": (4, 8)})
    carry0 = spec.zero_carry()
    good_out = {"updated_hidden": np.ones((4, 8), dtype=np.float32)}
    assert verify_carry_step(spec, carry0, good_out)["ok"] is True

    bad_out = {"updated_hidden": np.array([[float("nan")] * 8] * 4, dtype=np.float32)}
    nan_chk = verify_carry_step(spec, carry0, bad_out)
    assert nan_chk["ok"] is False
    assert any("non-finite" in p for p in nan_chk["problems"])

    ssm = LinearStateSpaceMicroBrain(d_model=4, d_state=8)
    before_state = ssm.hidden_state.copy()
    c_in = {"hidden": np.zeros((4, 8), dtype=np.float32)}
    out1, c_out1 = ssm.step_with_carry([0.1, 0.2, 0.3, 0.4], c_in)
    assert np.allclose(ssm.hidden_state, before_state)
    assert verify_carry_step(spec, c_in, out1, carry_out=c_out1)["ok"] is True

    res = LiquidStateReservoir(input_dim=4, reservoir_dim=12)
    before_res = res.state.copy()
    r_spec = CarryContractSpec({"hidden": (12,)})
    rc_in = r_spec.zero_carry()
    r_out, rc_out = res.step_with_carry([0.5, -0.2, 0.1, 0.0], rc_in)
    assert np.allclose(res.state, before_res)
    assert verify_carry_step(r_spec, rc_in, r_out, carry_out=rc_out)["ok"] is True

    ring = ObservationHistoryDelayBuffer(obs_dim=2, n_history=3, max_delay_steps=4)
    for step_idx in range(1, 6):
        ring.push([float(step_idx), float(step_idx) * 10.0])
    # Zero delay returns [3, 4, 5]
    h0 = ring.read_delayed_history(0.0)
    assert np.allclose(h0, [[3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    # Half-step delay blends adjacent ticks
    h_half = ring.read_delayed_history(0.5)
    assert np.allclose(h_half[-1], [4.5, 45.0])
    with pytest.raises(ValueError):
        ring.push([float("nan"), 1.0])


# ---------------------------------------------------------------------------
# M3 & R21: Proprioceptive Inverse-Motion Compliance, Momentum Observer, Fall-Tuck, Slip
# ---------------------------------------------------------------------------


def test_m3_inverse_motion_and_selective_compliance() -> None:
    rng = np.random.default_rng(123)
    est = ProprioceptiveInverseMotionEstimator(proprio_dim=4, n_history=3, target_dim=2, l2_reg=1e-3)
    X = rng.normal(size=(80, 12))
    true_w = rng.normal(size=(12, 2))
    Y = X @ true_w
    fit_res = est.fit(X, Y)
    assert fit_res["fit_mse"] < 1e-4

    # Online RLS adaptation + push push
    pred = est.update_online([0.1, 0.2, 0.3, 0.4], true_vel=[0.5, -0.25])
    assert pred["push_speed_mps"] >= 0.0

    ctrl = SelectiveCompliantYieldController(
        n_joints=6,
        compliant_joint_indices=[0, 1],
        stance_joint_indices=[2, 3, 4, 5],
        bias_limit=0.4,
        bias_stiffness=0.2,
        push_sensitivity=0.5,
    )
    cmd = ctrl.compute_compliant_command(
        q_nom=[0.0] * 6,
        kp_nom=[50.0] * 6,
        kd_nom=[2.0] * 6,
        push_velocity_xyz=[2.0, 0.0, 0.0],
    )
    assert abs(cmd["yield_bias"][0]) == pytest.approx(0.4)
    assert cmd["kp"][0] == pytest.approx(10.0)
    assert cmd["yield_bias"][2:] == [0.0, 0.0, 0.0, 0.0]
    assert cmd["kp"][2:] == [50.0, 50.0, 50.0, 50.0]


def test_r21_momentum_collision_fall_tuck_and_friction_slip() -> None:
    obs = GeneralizedMomentumCollisionObserver(n_joints=4, observer_gain=40.0, collision_threshold_nm=3.5)
    M = np.eye(4) * 2.0
    # Steady zero motion -> no collision
    r0 = obs.step(mass_matrix=M, dq=[0.0] * 4, tau_cmd=[0.0] * 4, coriolis_transpose_dq_minus_g=[0.0] * 4, dt_s=0.01)
    assert r0["collision_detected"] is False
    # External torque opposes commanded torque [0, 0, 12.0, 0] while joint remains blocked -> persistent residual
    r_hit = {}
    for _ in range(15):
        r_hit = obs.step(
            mass_matrix=M,
            dq=[0.0, 0.0, 0.0, 0.0],
            tau_cmd=[0.0, 0.0, 12.0, 0.0],
            coriolis_transpose_dq_minus_g=[0.0] * 4,
            dt_s=0.01,
        )
    assert r_hit["collision_detected"] is True
    assert 2 in r_hit["isolated_joints"]

    tuck = FallMitigationTuckReflex([0.2, -1.2, 0.2, -1.2], duration_s=0.4, kd_tuck=3.0)
    mid = tuck.step(elapsed_s=0.2, q_start=[0.0] * 4, kp_nom=[40.0] * 4)
    assert mid["passive_damping_latched"] is False
    assert mid["kp"][0] == pytest.approx(20.0)
    end = tuck.step(elapsed_s=0.4, q_start=[0.0] * 4, kp_nom=[40.0] * 4)
    assert end["passive_damping_latched"] is True
    assert end["kp"] == [0.0, 0.0, 0.0, 0.0]
    assert end["q_target"] == pytest.approx([0.2, -1.2, 0.2, -1.2])

    slip = AdaptiveFrictionSlipMonitor(n_feet=2, mu_nominal=0.7, mu_min=0.2, slip_vel_thresh_mps=0.05, contraction_rate=0.5)
    res_slip = slip.update(
        foot_velocities=[[0.25, 0.0], [0.0, 0.0]],
        contact_mask=[True, True],
        surface_normals=[[0.2, 0.0, 0.98], [0.0, 0.0, 1.0]],
    )
    assert res_slip["slipping_feet"] == [0]
    assert res_slip["mu_hat"][0] == pytest.approx(0.35)
    assert res_slip["recommended_allocator_mu"] < 0.35


# ---------------------------------------------------------------------------
# R19 & R20: Bus Power CBF, RC2 Battery Model & Mode Crossfade Supervisor
# ---------------------------------------------------------------------------


def test_r19_bus_power_cbf_and_rc2_battery() -> None:
    p_single = ActuatorCurrentParams("servo_md", a=0.08, n=1.6, eta=0.8)
    p_dual = p_single.coeffs_for_parallel(2)
    assert p_dual.a < p_single.a

    # Motoring vs braking asymmetry
    i_motor = bus_current(10.0, 5.0, 0.08, 1.6, 0.8, 48.0)
    i_brake = bus_current(10.0, -5.0, 0.08, 1.6, 0.8, 48.0)
    assert i_motor > i_brake

    batt = RC2BatteryPackModel(r0_ohm=0.05, n_series=13, initial_soc=0.5, v_cutoff=40.0, idle_current_a=2.0)
    step_b = batt.step(20.0, 0.5)
    assert step_b["max_safe_current_a"] > 0.0

    cbf = ActuatorBusPowerCBF(
        [p_single, p_single, p_dual, p_dual],
        bus_id_per_joint=[0, 0, 1, 1],
        bus_limits_a=[8.0, 8.0],
        max_total_current_a=12.0,
        v_bus_nominal=48.0,
        battery_model=batt,
    )
    res = cbf.filter_torques([40.0, 40.0, 40.0, 40.0], [4.0, 4.0, 4.0, 4.0])
    assert res["ok"] is True
    assert res["intervened"] is True
    assert 0.0 <= res["scale"] < 1.0

    # Fail-closed NaN rejection
    bad = cbf.filter_torques([float("nan"), 1.0, 1.0, 1.0], [0.0] * 4)
    assert bad["ok"] is False
    assert bad["tau_safe"] == [0.0, 0.0, 0.0, 0.0]

    gains = cbf.attenuate_impedance_gains(
        q=[0.0] * 4,
        dq=[1.0] * 4,
        q_target=[1.5] * 4,
        kp=[400.0] * 4,
        kd=[2.0] * 4,
    )
    assert gains["ok"] is True
    assert gains["q_target_preserved"] == [1.5] * 4
    assert gains["kp_safe"][0] < 400.0


def test_r20_mode_crossfade_supervisor() -> None:
    damping = PolicyModeSpec(
        name="damping",
        slot_index=0,
        policy_path="modes/damping.onnx",
        transitions={"stand": TransitionPrecondition(max_cmd_vel=0.05, max_tilt_rad=0.25)},
        is_passive_damping=True,
    )
    stand = PolicyModeSpec(
        name="stand",
        slot_index=1,
        policy_path="modes/stand.onnx",
        transitions={
            "damping": TransitionPrecondition(),
            "walk": TransitionPrecondition(max_cmd_vel=0.2, base_height_range=(0.55, 0.85)),
        },
        entry_crossfade_steps=8,
        terminations=ModeTerminationSpec(max_tilt_rad=0.45, max_joint_vel_rads=15.0, allow_motor_disconnects=False),
    )
    walk = PolicyModeSpec(
        name="walk",
        slot_index=2,
        policy_path="modes/walk.onnx",
        transitions={"stand": TransitionPrecondition(max_cmd_vel=0.5)},
        entry_crossfade_steps=8,
    )

    assert validate_mode_graph([damping, stand, walk])["ok"] is True
    # Missing slot_index=0 passive damping must fail
    assert validate_mode_graph([stand, walk])["ok"] is False

    sup = ModeCrossfadeSupervisor([damping, stand, walk])
    # Blocked when tilted above precondition limit
    blocked = sup.request_transition("stand", cmd_vel_norm=0.0, tilt_rad=0.6)
    assert blocked["accepted"] is False
    assert blocked["reason"] == "precondition_tilt_limit"

    accepted = sup.request_transition(
        "stand",
        cmd_vel_norm=0.0,
        tilt_rad=0.05,
        last_q_cmd=[0.0, 0.0],
        last_kp=[0.0, 0.0],
        last_kd=[2.0, 2.0],
    )
    assert accepted["accepted"] is True
    assert accepted["active_mode"] == "stand"

    alphas = []
    for _ in range(8):
        out = sup.step(
            q_target=[1.0, 1.0],
            kp=[40.0, 40.0],
            kd=[4.0, 4.0],
            projected_gravity_xyz=[0.0, 0.0, -1.0],
            q_meas=[0.2, 0.2],
            dq_meas=[0.0, 0.0],
        )
        alphas.append(out["crossfade_alpha"])
    assert alphas[0] == pytest.approx(crossfade_blend_alpha(0, 8))
    assert all(alphas[i] <= alphas[i + 1] + 1e-12 for i in range(len(alphas) - 1))

    # Motor disconnect forces immediate passive damping fallback (kp == 0)
    fault_out = sup.step(
        q_target=[1.0, 1.0],
        kp=[40.0, 40.0],
        kd=[4.0, 4.0],
        projected_gravity_xyz=[0.0, 0.0, -1.0],
        q_meas=[0.2, 0.2],
        dq_meas=[0.0, 0.0],
        disconnect_mask=1,
    )
    assert fault_out["fault_triggered"] == "motor_disconnect"
    assert fault_out["active_mode"] == "damping"
    assert fault_out["kp"] == [0.0, 0.0]


# ---------------------------------------------------------------------------
# SEC-5 & SEC-6: RFC 8032 Ed25519 Parity, Fleet/Mission Signing, Asset Resolver
# ---------------------------------------------------------------------------


_ED25519_P = (1 << 255) - 19
_ED25519_L = (1 << 252) + 27742317777372353535851937790883648493
_E8_TORSION_HEX = (
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000080",
    "0100000000000000000000000000000000000000000000000000000000000000",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
    "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
)


def test_sec5_ed25519_rfc8032_and_fleet_mission_signing() -> None:
    # RFC 8032 Section 7.1 Test Vectors 1, 2, 3
    vectors = (
        (
            bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
            bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
            b"",
            bytes.fromhex(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
            ),
        ),
        (
            bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
            bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
            b"\x72",
            bytes.fromhex(
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
            ),
        ),
        (
            bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
            bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
            b"\xaf\x82",
            bytes.fromhex(
                "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
            ),
        ),
    )
    for seed, pk, msg, sig in vectors:
        assert ed25519_public_key_python(seed) == pk
        assert ed25519_public_key_from_seed(seed) == pk
        assert ed25519_sign_python(seed, msg) == sig
        assert ed25519_sign(seed, msg) == sig
        nat_pk = ed25519_public_key_native(seed)
        nat_sig = ed25519_sign_native(seed, msg)
        if nat_pk is not None:
            assert nat_pk == pk
        if nat_sig is not None:
            assert nat_sig == sig
        assert ed25519_validate_public_key_python(pk) is True
        assert ed25519_validate_public_key(pk) is True
        assert ed25519_verify_python(pk, msg, sig) is True
        assert ed25519_verify(pk, b"tampered-" + msg, sig) is False
        native_ok = ed25519_verify_native(pk, msg, sig)
        if native_ok is not None:
            assert native_ok is True

    seed1, pk1, _, sig1 = vectors[0]

    bundle = create_signed_fleet_bundle(
        org_id="org-robotics-1",
        version=3,
        policy={"profile": "prod"},
        algorithm="ed25519",
        ed25519_seed=seed1,
        key_id="k1",
    )
    v_bundle = verify_signed_fleet_bundle(bundle, trusted_verify_keys={"k1": pk1}, min_version=2)
    assert v_bundle["valid"] is True

    # Offline HSM / precomputed signature flow (no seed supplied)
    pre_bundle = create_signed_fleet_bundle(
        org_id="org-robotics-1",
        version=4,
        policy={"profile": "prod"},
        algorithm="ed25519",
        precomputed_signature=bytes.fromhex(bundle["signature"]),
        key_id="k1",
    )
    assert pre_bundle["signature"] == bundle["signature"]

    mission = mint_mission_envelope(
        mission_id="m-42",
        algorithm="ed25519",
        ed25519_seed=seed1,
        key_id="k1",
        max_speed_mps=1.5,
    )
    v_mission = verify_mission_envelope(mission, verify_key=pk1)
    assert v_mission["verified"] is True

    pre_mission = mint_mission_envelope(
        mission_id="m-42",
        issued_at=mission.issued_at,
        expires_at=mission.expires_at,
        max_speed_mps=1.5,
        algorithm="ed25519",
        precomputed_signature=mission.signature_hex,
        verify_key=pk1,
        key_id="k1",
    )
    assert verify_mission_envelope(pre_mission, verify_key=pk1)["verified"] is True


def test_sec5_ed25519_rejects_torsion_mixed_order_noncanonical_and_signing_guardrails(monkeypatch) -> None:
    seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    a1_pt = _ed_decode_point(pk1)
    assert a1_pt is not None

    # 1. All 8 canonical E[8] torsion points must be rejected as BOTH pubkey and R
    identity_hex = "01" + "00" * 31
    for t_hex in _E8_TORSION_HEX:
        tp = bytes.fromhex(t_hex)
        assert ed25519_is_small_order_point(tp) is True
        assert ed25519_validate_public_key_python(tp) is False
        nat_val = ed25519_validate_public_key_native(tp)
        if nat_val is not None:
            assert nat_val is False
        forge_zero_s = tp + b"\x00" * 32
        assert ed25519_verify_python(tp, b"arbitrary", forge_zero_s) is False
        assert ed25519_verify_python(pk1, b"arbitrary", forge_zero_s) is False
        assert ed25519_verify_python(tp, b"", sig1) is False
        if nat_val is not None:
            assert ed25519_verify_native(tp, b"arbitrary", forge_zero_s) is False
            assert ed25519_verify_native(pk1, b"arbitrary", forge_zero_s) is False
            assert ed25519_verify_native(tp, b"", sig1) is False

        # 2. Mixed-order points (A1 + P8) for every non-identity P8 in E[8] must fail subgroup validation
        if t_hex != identity_hex:
            p8 = _ed_decode_point(tp)
            assert p8 is not None
            mixed = _ed_encode_point(_ed_point_add(a1_pt, p8))
            assert ed25519_is_small_order_point(mixed) is False
            assert ed25519_validate_public_key_python(mixed) is False
            assert ed25519_verify_python(mixed, b"", sig1) is False
            mixed_sig_r = mixed + sig1[32:]
            assert ed25519_verify_python(pk1, b"", mixed_sig_r) is False
            if nat_val is not None:
                assert ed25519_validate_public_key_native(mixed) is False
                assert ed25519_verify_native(mixed, b"", sig1) is False
                assert ed25519_verify_native(pk1, b"", mixed_sig_r) is False

    # 3. Non-canonical y >= p, negative zero, off-curve y, and non-canonical S >= L
    non_canonical_pts = [
        _ED25519_P.to_bytes(32, "little"),
        (_ED25519_P + 1).to_bytes(32, "little"),
        ((1 << 255) - 1).to_bytes(32, "little"),
        bytes.fromhex("01" + "00" * 30 + "80"),  # x == 0, sign == 1 at y = 1
        bytes.fromhex("ec" + "ff" * 31),  # x == 0, sign == 1 at y = p - 1
        (2).to_bytes(32, "little"),  # off-curve y
    ]
    for bad_pt in non_canonical_pts:
        assert ed25519_validate_public_key_python(bad_pt) is False
        assert ed25519_verify_python(bad_pt, b"", sig1) is False
        assert ed25519_verify_python(pk1, b"", bad_pt + sig1[32:]) is False
        nat_pt = ed25519_validate_public_key_native(bad_pt)
        if nat_pt is not None:
            assert nat_pt is False
            assert ed25519_verify_native(bad_pt, b"", sig1) is False
            assert ed25519_verify_native(pk1, b"", bad_pt + sig1[32:]) is False

    for bad_s in (_ED25519_L, _ED25519_L + 1, (1 << 256) - 1):
        malleable = sig1[:32] + bad_s.to_bytes(32, "little")
        assert ed25519_verify_python(pk1, b"", malleable) is False
        nat_s = ed25519_verify_native(pk1, b"", malleable)
        if nat_s is not None:
            assert nat_s is False

    # Fleet & Mission verifiers reject degenerate/small-order keys
    id_pk = bytes.fromhex(identity_hex)
    bad_bundle = create_signed_fleet_bundle(
        org_id="org-deg",
        version=1,
        policy={"profile": "prod"},
        algorithm="ed25519",
        precomputed_signature=id_pk + b"\x00" * 32,
    )
    res_deg_b = verify_signed_fleet_bundle(bad_bundle, verify_key=id_pk)
    assert res_deg_b["valid"] is False
    assert res_deg_b["reason"] == "invalid_or_small_order_ed25519_key"

    bad_mission = mint_mission_envelope(
        mission_id="m-deg",
        algorithm="ed25519",
        precomputed_signature=id_pk + b"\x00" * 32,
    )
    res_deg_m = verify_mission_envelope(bad_mission, verify_key=id_pk)
    assert res_deg_m["verified"] is False
    assert res_deg_m["reason"] == "invalid_or_small_order_mission_key"

    # 4. High-value key guardrails: disable Python fallback or disable all in-process signing
    with monkeypatch.context() as mp:
        mp.setattr("aetheris_microbrains.core.rust_shim.get_native_rt_gate_lib", lambda: None)
        with pytest.raises(PermissionError):
            ed25519_sign(seed1, b"", allow_non_ct_python_fallback=False)
        with pytest.raises(PermissionError):
            ed25519_public_key_from_seed(seed1, allow_non_ct_python_fallback=False)
        mp.setenv("AETHERIS_ED25519_FORBID_PYTHON_SIGN", "1")
        with pytest.raises(PermissionError):
            ed25519_sign(seed1, b"")

    with monkeypatch.context() as mp:
        mp.setenv("AETHERIS_ED25519_EXTERNAL_SIGN_ONLY", "1")
        with pytest.raises(PermissionError):
            ed25519_sign(seed1, b"")
        with pytest.raises(PermissionError):
            ed25519_public_key_from_seed(seed1)


def test_sec6_content_addressed_asset_resolver(tmp_path: Path) -> None:
    asset_root = tmp_path / "assets"
    asset_root.mkdir()
    outside = tmp_path / "secret.onnx"
    outside.write_bytes(b"secret")

    model = asset_root / "policy.onnx"
    data = b"safe-onnx-model-bytes"
    model.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()

    bad_ext = asset_root / "unsafe.pkl"
    bad_ext.write_bytes(b"pickle-bytes")

    def fake_dns(host: str, port: int, type: int = 0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    resolver = ContentAddressedAssetResolver(asset_root, resolver_fn=fake_dns)
    assert resolver.resolve_and_load("policy.onnx", expected_sha256=digest) == data

    with pytest.raises(PermissionError):
        resolver.resolve_local_path("../secret.onnx")
    with pytest.raises(PermissionError):
        resolver.resolve_local_path("unsafe.pkl")
    with pytest.raises(ValueError):
        resolver.resolve_and_load("policy.onnx", expected_sha256="0" * 64)
    with pytest.raises(PermissionError):
        resolver.validate_resolved_ips("evil-rebind.example.com")


# ---------------------------------------------------------------------------
# SEC-7: Non-Launderable Subagent Taints & Strict Prod/Embodied Hook Profiles
# ---------------------------------------------------------------------------


def test_sec7_sealed_taints_and_prod_profile_replay_enforcement(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    secret = "0123456789abcdef0123456789abcdef"
    root = mint_root_capability(
        secret,
        subject="parent-agent",
        caveat=CapabilityCaveat(allowed_tools=("read_file", "web_fetch"), sealed_taints=("UNTRUSTED_WEB",)),
        allow_non_expiring=True,
    )
    child = attenuate_capability(
        root,
        CapabilityCaveat(allowed_tools=("read_file",), sealed_taints=("WORKSPACE_WRITE",)),
    )
    assert extract_effective_taints(child) == ("UNTRUSTED_WEB", "WORKSPACE_WRITE")

    hv = AgentHypervisor(session_id="sec7-sess", state_dir=tmp_path / "hv", root_secret=secret, use_kernel=False)
    child_dict = hv._mint_subagent_token(
        payload={"ifc_taints": ["EXTERNAL_UNTRUSTED"], "capability_token": child.to_dict()},
        tool_input={"role": "worker-1"},
    )
    child_caveats = child_dict.get("caveats") or []
    sealed_seen = [t for c in child_caveats for t in (c.get("sealed_taints") or [])]
    assert "UNTRUSTED_WEB" in sealed_seen
    assert "EXTERNAL_UNTRUSTED" in sealed_seen

    assert PolicyConfig(profile="prod").require_replay_guard is True
    assert PolicyConfig(profile="embodied").require_replay_guard is True

    sid = f"prod-sess-{uuid.uuid4().hex[:8]}"
    unseq = evaluate_hook_payload(
        {
            "session_id": sid,
            "tool_name": "Bash",
            "tool_input": {"command": "echo ok"},
        },
        profile="prod",
    )
    assert unseq["decision"] == "deny"
    assert "replay_guard" in str(unseq.get("reason_code") or "")

    seq_ok = evaluate_hook_payload(
        {
            "session_id": sid,
            "tool_name": "Bash",
            "tool_input": {"command": "echo ok"},
            "seq_no": 1,
        },
        profile="embodied",
    )
    assert seq_ok["decision"] == "allow"


# ---------------------------------------------------------------------------
# SEC-8: Differential Rust <-> Python Fuzzing & Clean Naming Audit
# ---------------------------------------------------------------------------


def test_sec8_differential_fuzz_rust_python_and_naming_audit() -> None:
    rng = random.Random(20261207)
    for trial in range(200):
        tau = rng.uniform(-50.0, 50.0)
        omega = rng.uniform(-20.0, 20.0)
        a = rng.uniform(0.01, 0.25)
        n = rng.uniform(1.0, 2.5)
        eta = rng.uniform(0.55, 0.99)
        v_bus = rng.uniform(24.0, 60.0)
        py_val = float(bus_current(tau, omega, a, n, eta, v_bus))
        nat_val = float(bus_current_native(tau, omega, a, n, eta, v_bus))
        assert abs(py_val - nat_val) <= 1e-7, f"bus_current mismatch at trial {trial}: {py_val} vs {nat_val}"

        if trial < 60:
            nj = 4
            params = [ActuatorCurrentParams(f"m{j}", a=0.05 + 0.01 * j, n=1.4 + 0.1 * j, eta=0.82) for j in range(nj)]
            cbf = ActuatorBusPowerCBF(
                params,
                bus_id_per_joint=[0, 0, 1, 1],
                bus_limits_a=[8.0, 8.0],
                max_total_current_a=12.0,
                v_bus_nominal=v_bus,
            )
            taus = [rng.uniform(-30.0, 30.0) for _ in range(nj)]
            oms = [rng.uniform(-12.0, 12.0) for _ in range(nj)]
            r_nat = cbf.filter_torques(taus, oms, prefer_native=True)
            r_py = cbf.filter_torques(taus, oms, prefer_native=False)
            assert abs(float(r_nat["scale"]) - float(r_py["scale"])) <= 1e-6
            for a_t, b_t in zip(r_nat["tau_safe"], r_py["tau_safe"]):
                assert abs(a_t - b_t) <= 1e-5

        if trial < 40:
            seed = rng.randbytes(32)
            msg = rng.randbytes((trial % 17) + 1)
            pk = ed25519_public_key_from_seed(seed)
            sig = ed25519_sign(seed, msg)
            assert ed25519_verify_python(pk, msg, sig) is True
            nat_sig = ed25519_verify_native(pk, msg, sig)
            if nat_sig is not None:
                assert nat_sig is True
                assert ed25519_public_key_python(seed) == ed25519_public_key_native(seed)
                assert ed25519_sign_python(seed, msg) == ed25519_sign_native(seed, msg)
                flipped = bytes([sig[0] ^ 0x01]) + sig[1:]
                assert ed25519_verify_python(pk, msg, flipped) is False
                assert ed25519_verify_native(pk, msg, flipped) is False
                tp = bytes.fromhex(_E8_TORSION_HEX[trial % len(_E8_TORSION_HEX)])
                assert ed25519_verify_python(tp, msg, tp + sig[32:]) is False
                assert ed25519_verify_native(tp, msg, tp + sig[32:]) is False
                noise = rng.randbytes(64)
                assert ed25519_verify_python(pk, msg, noise) == ed25519_verify_native(pk, msg, noise)

    # Audit touched modules and docs for zero unintended third-party vendor identifiers
    forbidden_tokens = (
        bytes.fromhex("6661756e61").decode("ascii"),
        bytes.fromhex("7370726f7574").decode("ascii"),
    )
    repo_root = Path(__file__).resolve().parents[2]
    audit_files = [
        repo_root / "README.md",
        repo_root / "WHITEPAPER.md",
        repo_root / ".github" / "workflows" / "ci.yml",
        repo_root / "aetheris_microbrains" / "core" / "ed25519_and_uri_guard.py",
        repo_root / "aetheris_microbrains" / "core" / "embodied_bundle_verifier.py",
        repo_root / "aetheris_microbrains" / "core" / "actuator_bus_power_cbf.py",
        repo_root / "aetheris_microbrains" / "core" / "mode_crossfade_supervisor.py",
        repo_root / "aetheris_microbrains" / "core" / "recurrent_carry_and_delay.py",
        repo_root / "aetheris_microbrains" / "core" / "compliant_yield_and_momentum.py",
        repo_root / "rust" / "aetheris-rt-core" / "src" / "power_cbf.rs",
        repo_root / "rust" / "aetheris-rt-core" / "src" / "mode_crossfade.rs",
        repo_root / "rust" / "aetheris-rt-core" / "src" / "momentum_and_fall.rs",
    ]
    for path in audit_files:
        text = path.read_text(encoding="utf-8").lower()
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden token leaked into {path}"
