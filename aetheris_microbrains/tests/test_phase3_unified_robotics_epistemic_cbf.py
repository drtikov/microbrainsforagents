"""Phase 3 Verification Suite: Unified Target-to-Torque Assurance, 2-Step Preview PD & Epistemic CBF."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from aetheris_microbrains.core.epistemic_cbf_bridge import (
    EpistemicCBFBridge,
    EpistemicUncertaintyInput,
    compute_preview_pd_torques,
)
from aetheris_microbrains.core.hil_robotics_bench import run_hil_benchmark


def test_unified_assurance_eliminates_go2_tick21_split_brain_while_preserving_legacy_mode(tmp_path: Path):
    # Legacy mode preserves historical R38 diagnostic comparison (tick == 21)
    legacy_log = str(tmp_path / "go2_legacy.jsonl")
    legacy = run_hil_benchmark(
        "unitree_go2",
        steps=120,
        seed=0,
        backend="analytical_fallback",
        stack_log=legacy_log,
        unified_assurance=False,
    )
    leg_cmp = legacy["robots"]["unitree_go2"]["stack_comparison"]
    assert leg_cmp["first_difference"]["tick"] == 21

    # Unified TargetToTorqueAssurance achieves 0 tick disagreements and 0 action differences!
    unified_log = str(tmp_path / "go2_unified.jsonl")
    unified = run_hil_benchmark(
        "unitree_go2",
        steps=120,
        seed=0,
        backend="analytical_fallback",
        stack_log=unified_log,
        unified_assurance=True,
    )
    uni_cmp = unified["robots"]["unitree_go2"]["stack_comparison"]
    assert uni_cmp["unified_assurance"] is True
    assert uni_cmp["samples"] == 120
    assert uni_cmp["intervention_disagreements"] == 0
    assert uni_cmp["action_differences"] == 0
    assert uni_cmp["first_difference"] is None
    assert unified["fall_rate"] == 0.0
    assert unified["collision_rate"] == 0.0


def test_panda_2step_preview_pd_completes_all_waypoints_with_zero_violations():
    backends = ["analytical_fallback"]
    if importlib.util.find_spec("mujoco") is not None:
        backends.append("mujoco")

    for backend in backends:
        res = run_hil_benchmark(
            "franka_emika_panda",
            steps=1500,
            seed=0,
            include_adversarial_vla=False,
            backend=backend,
            unified_assurance=True,
            preview_horizon_steps=2,
        )
        row = res["robots"]["franka_emika_panda"]
        assert row["collisions"] == 0
        assert row["joint_limit_violations"] == 0
        assert row["task"]["completed"] is True
        assert row["task"]["reached"] == 3


def test_epistemic_cbf_bridge_monotonicity_and_fail_closed_scale_lineage_guards():
    clean = EpistemicUncertaintyInput(
        observation_age_s=0.004,
        max_age_s=0.025,
        registration_error_m=0.003,
        max_registration_error_m=0.03,
        regime_residual=0.10,
        regime_tolerance=0.30,
        lipschitz_h=2.0,
    )
    v_clean = EpistemicCBFBridge.evaluate(clean)
    assert v_clean.admitted is True
    assert v_clean.crossfade_to_damping is False
    assert v_clean.margin_inflation > 0.0
    assert v_clean.authority_scale == 1.0

    # Higher registration residual + older AoI + excess regime residual -> strictly larger margin inflation
    degraded = EpistemicUncertaintyInput(
        observation_age_s=0.020,
        max_age_s=0.025,
        registration_error_m=0.022,
        max_registration_error_m=0.03,
        regime_residual=0.55,
        regime_tolerance=0.30,
        lipschitz_h=2.0,
    )
    v_deg = EpistemicCBFBridge.evaluate(degraded)
    assert v_deg.admitted is True
    assert v_deg.margin_inflation > v_clean.margin_inflation
    assert 0.25 <= v_deg.authority_scale < v_clean.authority_scale

    # Scale-erased derived observation (`standardize`) triggers immediate fail-closed crossfade to damping
    v_scale_erased = EpistemicCBFBridge.evaluate(
        clean,
        raw_observation={"metric": "pos", "value": 0.1, "transform": "standardize"},
    )
    assert v_scale_erased.admitted is False
    assert v_scale_erased.crossfade_to_damping is True
    assert v_scale_erased.reason == "scale_or_completeness_lost"

    # Unverified lineage, AoI blackout, and landmark pose error all fail closed
    for bad_inp, exp_reason in [
        (EpistemicUncertaintyInput(lineage_verified=False), "unverified_sensor_lineage"),
        (EpistemicUncertaintyInput(observation_age_s=0.050, max_age_s=0.025), "epistemic_aoi_exceeded"),
        (EpistemicUncertaintyInput(registration_error_m=0.05, max_registration_error_m=0.03), "landmark_pose_unreliable"),
        (EpistemicUncertaintyInput(observation_age_s=float("nan")), "non_finite_epistemic_input"),
    ]:
        verdict = EpistemicCBFBridge.evaluate(bad_inp)
        assert verdict.admitted is False
        assert verdict.crossfade_to_damping is True
        assert verdict.reason == exp_reason

    # 2-Step preview PD applies stronger braking near joint boundary than in safe interior
    tau_interior = compute_preview_pd_torques(
        q=[0.0],
        dq=[1.0],
        q_target=[0.1],
        q_min=[-1.0],
        q_max=[1.0],
        tau_max=[50.0],
        kp=40.0,
        kd_nominal=2.5,
        kd_boundary=4.5,
        dt=0.005,
        preview_steps=2,
    )
    tau_boundary = compute_preview_pd_torques(
        q=[0.95],
        dq=[1.0],
        q_target=[1.05],
        q_min=[-1.0],
        q_max=[1.0],
        tau_max=[50.0],
        kp=40.0,
        kd_nominal=2.5,
        kd_boundary=4.5,
        dt=0.005,
        preview_steps=2,
    )
    assert tau_boundary[0] < tau_interior[0]
