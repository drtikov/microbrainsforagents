"""Tests for v0.31 Tier-0 Contact-Rich Robotics, Bimanual Squeeze/Sloshing, Passivity Tank & VLA Chunk Splicer."""

from __future__ import annotations

import math

import pytest

from aetheris_microbrains.core.contact_wrench_and_bimanual import (
    BimanualClosedChainAndSloshingGuard,
    ConvexSupportAndWrenchVerifier,
    convex_hull_2d,
    signed_polygon_margin,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.passivity_and_chunk_splicer import (
    ActionChunkBoundarySplicer,
    DiscretePassivityEnergyTank,
    TactileSlipAndSim2RealGuard,
)
from aetheris_microbrains.core.universal_humanoid_runtime import BipedBalanceMonitor
from aetheris_microbrains.hosts.groot_policy_proxy import GR00TPolicySafetyProxy


def test_convex_hull_polygon_margin_vs_aabb_and_friction_cop_wrenches() -> None:
    # Diagonal triangle: (0.2, 0.2) is inside its AABB [-0.3..0.3]^2, yet strictly OUTSIDE triangle hull!
    tri = [(-0.3, -0.3), (0.3, -0.3), (-0.3, 0.3)]
    hull = convex_hull_2d(tri)
    assert len(hull) == 3
    assert signed_polygon_margin((-0.1, -0.1), hull) > 0.0
    assert signed_polygon_margin((0.2, 0.2), hull) < 0.0

    bal = BipedBalanceMonitor(support_radius_m=0.05)
    b_res = bal.evaluate(com_xy=(0.2, 0.2), com_vel_xy=(0.0, 0.0), stance_feet=tri)
    assert b_res["support_mode"] == "convex_polygon_support"
    assert b_res["step_recovery_required"] is True

    # Friction pyramid & CoP/ZMP wrench checks
    w_ok = ConvexSupportAndWrenchVerifier.verify_capture_point_and_wrenches(
        com_xy=(0.0, 0.0),
        com_vel_xy=(0.0, 0.0),
        com_z_m=0.9,
        robot_mass_kg=45.0,
        contact_vertices_xy=[[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
        contact_wrenches=[{"fx_n": 20.0, "fy_n": 15.0, "fz_n": 250.0, "tau_x_nm": 4.0, "tau_y_nm": 5.0}],
        friction_mu=0.6,
        slope_angle_rad=0.1,
    )
    assert w_ok["allowed"] is True

    w_slip = ConvexSupportAndWrenchVerifier.verify_capture_point_and_wrenches(
        com_xy=(0.0, 0.0),
        com_vel_xy=(0.0, 0.0),
        com_z_m=0.9,
        robot_mass_kg=45.0,
        contact_vertices_xy=[[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
        contact_wrenches=[{"fx_n": 180.0, "fy_n": 0.0, "fz_n": 250.0}],
        friction_mu=0.6,
    )
    assert w_slip["allowed"] is False
    assert w_slip["reason"] == "coulomb_friction_pyramid_slip_violation"

    w_tip = ConvexSupportAndWrenchVerifier.verify_capture_point_and_wrenches(
        com_xy=(0.0, 0.0),
        com_vel_xy=(0.0, 0.0),
        com_z_m=0.9,
        robot_mass_kg=45.0,
        contact_vertices_xy=[[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]],
        contact_wrenches=[{"fx_n": 0.0, "fy_n": 0.0, "fz_n": 100.0, "tau_y_nm": 25.0}],
        sole_half_length_m=0.09,
    )
    assert w_tip["allowed"] is False
    assert w_tip["reason"] == "contact_cop_zmp_tipping_moment_violation"


def test_bimanual_internal_crush_shear_torsion_and_sloshing() -> None:
    ok = BimanualClosedChainAndSloshingGuard.verify_bimanual_wrench_and_sloshing(
        left_pos_m=(-0.2, 0.0, 1.0),
        right_pos_m=(0.2, 0.0, 1.0),
        nominal_span_m=0.4,
        left_force_n=(10.0, 0.0, 5.0),
        right_force_n=(-10.0, 0.0, 5.0),
        fragile_crush_limit_n=30.0,
        horiz_accel_mps2=0.5,
        vessel_freeboard_m=0.04,
        vessel_radius_m=0.08,
    )
    assert ok["allowed"] is True
    assert ok["internal_squeeze_n"] == pytest.approx(10.0, abs=1e-4)

    crush = BimanualClosedChainAndSloshingGuard.verify_bimanual_wrench_and_sloshing(
        left_pos_m=(-0.2, 0.0, 1.0),
        right_pos_m=(0.2, 0.0, 1.0),
        nominal_span_m=0.4,
        left_force_n=(45.0, 0.0, 5.0),
        right_force_n=(-45.0, 0.0, 5.0),
        fragile_crush_limit_n=30.0,
    )
    assert crush["allowed"] is False
    assert crush["reason"] == "bimanual_internal_crush_force_exceeded"

    tear = BimanualClosedChainAndSloshingGuard.verify_bimanual_wrench_and_sloshing(
        left_pos_m=(-0.2, 0.0, 1.0),
        right_pos_m=(0.35, 0.0, 1.0),
        nominal_span_m=0.4,
        left_force_n=(10.0, 0.0, 5.0),
        right_force_n=(-10.0, 0.0, 5.0),
    )
    assert tear["allowed"] is False
    assert tear["reason"] == "bimanual_closed_chain_kinematic_tear"

    slosh = BimanualClosedChainAndSloshingGuard.verify_bimanual_wrench_and_sloshing(
        left_pos_m=(-0.2, 0.0, 1.0),
        right_pos_m=(0.2, 0.0, 1.0),
        nominal_span_m=0.4,
        left_force_n=(10.0, 0.0, 5.0),
        right_force_n=(-10.0, 0.0, 5.0),
        horiz_accel_mps2=5.0,
        vessel_freeboard_m=0.04,
        vessel_radius_m=0.08,
    )
    assert slosh["allowed"] is False
    assert slosh["reason"] == "open_vessel_sloshing_spill_hazard"


def test_passivity_tank_quintic_chunk_splicer_and_tactile_slip_vs_crush() -> None:
    tank = DiscretePassivityEnergyTank(initial_energy_j=0.10, floor_j=0.05, cap_j=2.0)
    # Huge stiffness increase with large position error exceeds 0.05 J available -> clamped at floor!
    res = tank.step_variable_stiffness(
        q_err_rad=[0.5, 0.5],
        dq_rad_s=[0.0, 0.0],
        kp_prev=[10.0, 10.0],
        kp_cmd=[100.0, 100.0],
        kd_active=[2.0, 2.0],
        dt_s=0.001,
    )
    assert res["clamped"] is True
    assert res["tank_energy_j"] == pytest.approx(0.05, abs=1e-6)
    assert all(10.0 <= kp < 100.0 for kp in res["kp_safe"])

    # Chunk splicer latency drop & quintic bridge
    chunk = [[0.5, 0.5] for _ in range(8)]
    sp = ActionChunkBoundarySplicer.splice_chunk(
        current_q=[0.0, 0.0],
        current_dq=[0.0, 0.0],
        incoming_chunk_q=chunk,
        step_dt_s=0.02,
        inference_latency_s=0.03,
        max_pos_jump_rad=0.08,
        blend_steps=4,
    )
    assert sp["allowed"] is True
    assert sp["spliced"] is True
    assert sp["dropped_steps"] == 2
    assert sp["spliced_chunk"][0][0] < 0.25  # smoothly bridged rather than jumping to 0.5

    stale = ActionChunkBoundarySplicer.splice_chunk(
        current_q=[0.0],
        current_dq=[0.0],
        incoming_chunk_q=[[0.01], [0.02]],
        step_dt_s=0.02,
        inference_latency_s=0.10,
    )
    assert stale["allowed"] is False
    assert stale["reason"] == "chunk_exhausted_by_inference_latency"

    # Slip-vs-crush infeasible interval
    inf = TactileSlipAndSim2RealGuard.evaluate_grasp_and_sim2real(
        tangential_load_n=20.0,
        commanded_normal_force_n=10.0,
        friction_mu_est=0.4,
        fragile_crush_limit_n=30.0,
    )
    assert inf["allowed"] is False
    assert inf["feasibility_interval_empty"] is True
    assert inf["reason"] == "grasp_slip_vs_crush_infeasible_abort_lift"

    # Sim-to-Real torque residual anomaly
    anom = TactileSlipAndSim2RealGuard.evaluate_grasp_and_sim2real(
        tangential_load_n=5.0,
        commanded_normal_force_n=15.0,
        friction_mu_est=0.8,
        fragile_crush_limit_n=30.0,
        measured_torques_nm=[25.0],
        modeled_torques_nm=[5.0],
        max_sim2real_torque_residual_nm=10.0,
    )
    assert anom["allowed"] is False
    assert anom["reason"] == "sim2real_torque_residual_exceeded"

    # GR00TPolicySafetyProxy opt-in chunk splicer integration
    class _MockVLA:
        def get_action(self, _obs):
            return {"action.left_arm": [[0.4] * 7 for _ in range(6)]}

    proxy = GR00TPolicySafetyProxy(_MockVLA(), robot="unitree_g1_29dof", dt=0.02)
    p_res = proxy.get_action(
        {
            "observed_at_s": 100.0,
            "enable_chunk_splicer": True,
            "current_q": [0.0] * 7,
            "current_dq": [0.0] * 7,
            "inference_latency_s": 0.02,
            "allow_quintic_bridge": False,
        },
        now_s=100.01,
    )
    assert p_res["allowed"] is False
    assert p_res["reason"] == "action_chunk_boundary_discontinuity"

    # DomainEnvelopeGateway humanoid_whole_body passivity projection
    gw = DomainEnvelopeGateway()
    gw_res = gw.evaluate_tool_call(
        "humanoid_impedance",
        {
            "observed_at_s": 100.0,
            "passivity_tank_check": {
                "initial_energy_j": 0.05,
                "floor_j": 0.05,
                "q_err_rad": [0.4],
                "dq_rad_s": [0.0],
                "kp_prev": [20.0],
                "kp_cmd": [80.0],
                "kd_active": [1.0],
                "dt_s": 0.001,
            },
        },
        now_s=100.0,
    )
    assert gw_res["allowed"] is True
    assert gw_res["action"] == "project"
    assert math.isclose(gw_res["updated_args"]["kp_safe"][0], 20.0, abs_tol=1e-6)
