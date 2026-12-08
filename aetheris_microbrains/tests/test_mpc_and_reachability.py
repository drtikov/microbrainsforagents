"""Tests for the MPPI/DCM horizon layer and the HJ reachability critic."""

from __future__ import annotations

import numpy as np

from aetheris_microbrains.core.mpc_cbf import CentroidalDCMPlanner, MPPIConfig, MPPISafetyFilter
from aetheris_microbrains.core.reachability_critic import DoubleIntegratorGrid, HJReachability1D
from aetheris_microbrains.core.state_cbf_filter import HalfPlaneBarrier, LinearDynamics


def _integrator() -> LinearDynamics:
    return LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))


def test_mppi_respects_wall_barrier_and_box():
    wall = HalfPlaneBarrier([-1.0], -1.0)  # h(x) = 1 - x >= 0  =>  x <= 1
    filt = MPPISafetyFilter(
        _integrator(),
        [wall],
        u_min=[-1.0],
        u_max=[1.0],
        config=MPPIConfig(horizon=5, n_samples=64, noise_sigma=0.1, dt=0.05, seed=3),
    )
    res = filt.filter([0.9], [1.0])
    assert res.verified_safe is True
    # hdot + alpha*h = -u + 0.5*0.1 >= 0  =>  u <= 0.05
    assert res.u_safe[0] <= 0.05 + 1e-6
    assert -1.0 - 1e-9 <= res.u_safe[0] <= 1.0 + 1e-9
    assert res.effective_sample_size > 1.0


def test_mppi_infeasible_fails_closed():
    # Opposing walls x <= 0 and x >= 2 at x = 1: the two CBF halfspaces
    # require u <= -0.5 and u >= 0.5 simultaneously.
    left_wall = HalfPlaneBarrier([-1.0], 0.0)
    right_wall = HalfPlaneBarrier([1.0], 2.0)
    filt = MPPISafetyFilter(
        _integrator(), [left_wall, right_wall], u_min=[-1.0], u_max=[1.0],
        config=MPPIConfig(horizon=4, n_samples=32, seed=1),
    )
    res = filt.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "unsafe_no_solution"
    assert -1.0 - 1e-9 <= res.u_safe[0] <= 1.0 + 1e-9


def test_mppi_deterministic_for_seed():
    wall = HalfPlaneBarrier([-1.0], -1.0)
    cfg = MPPIConfig(horizon=5, n_samples=48, seed=7)
    a = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg).filter([0.5], [0.4])
    b = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg).filter([0.5], [0.4])
    assert np.allclose(a.u_mean, b.u_mean)
    assert np.allclose(a.costs, b.costs)


def test_dcm_planner_converges_and_stays_in_support():
    planner = CentroidalDCMPlanner(com_height=0.8, dt=0.01)
    plan = planner.plan(
        com0=[0.0, 0.0], com_vel0=[0.0, 0.0], dcm_ref=[0.1, 0.0],
        zmp_min=[-0.2, -0.2], zmp_max=[0.2, 0.2], horizon=30,
    )
    initial_error = np.linalg.norm(np.array([0.0, 0.0]) - np.array([0.1, 0.0]))
    assert plan.stable is True
    assert np.all(plan.zmp <= 0.2 + 1e-9) and np.all(plan.zmp >= -0.2 - 1e-9)
    assert plan.final_dcm_error < initial_error


def test_dcm_tight_bounds_still_stable_but_unreachable_reference():
    planner = CentroidalDCMPlanner(com_height=0.8, dt=0.01)
    plan = planner.plan(
        com0=[0.0, 0.0], com_vel0=[0.0, 0.0], dcm_ref=[0.5, 0.0],
        zmp_min=[-0.05, -0.05], zmp_max=[0.05, 0.05], horizon=20,
    )
    assert plan.stable is True
    assert plan.final_dcm_error > 0.1


def test_capture_point_formula():
    planner = CentroidalDCMPlanner(com_height=0.8)
    cp = planner.capture_point([0.0], [0.5])
    assert np.isclose(cp[0], 0.5 / planner.omega)


def test_hj_reachability_viability_kernel():
    grid = DoubleIntegratorGrid(x_lo=-2, x_hi=2, v_lo=-2, v_hi=2, nx=41, nv=41)
    hj = HJReachability1D(grid, u_max=1.0, dt=0.05, obstacle_centers=(1.0,), obstacle_radius=0.2)
    safe = hj.compute()
    assert safe.shape == grid.shape
    assert hj.is_safe(0.0, 0.0) is True
    assert hj.is_safe(1.0, 0.0) is False  # inside obstacle
    assert hj.margin(0.0, 0.0) > 0.0
    assert hj.margin(1.0, 0.0) <= 0.0
    assert hj.iterations >= 1


def test_hj_braking_authority_changes_safe_set():
    grid = DoubleIntegratorGrid(x_lo=-2, x_hi=2, v_lo=-2, v_hi=2, nx=41, nv=41)
    weak = HJReachability1D(grid, u_max=0.1, dt=0.05, obstacle_centers=(1.0,), obstacle_radius=0.2)
    strong = HJReachability1D(grid, u_max=5.0, dt=0.05, obstacle_centers=(1.0,), obstacle_radius=0.2)
    weak.compute()
    strong.compute()
    # Moving fast toward the obstacle: weak braking cannot stop in time, strong can.
    assert weak.is_safe(0.0, 1.5) is False
    assert strong.is_safe(0.0, 1.5) is True


def test_hj_cbf_comparison_counts_sum_to_samples():
    grid = DoubleIntegratorGrid(x_lo=-2, x_hi=2, v_lo=-2, v_hi=2, nx=31, nv=31)
    hj = HJReachability1D(grid, u_max=1.0, dt=0.05, obstacle_centers=(1.0,), obstacle_radius=0.2)
    hj.compute()
    stats = hj.compare_with_cbf(lambda x, v: 1.0 - x - 0.1 * v, n_samples=300, seed=4)
    assert sum(stats.values()) == 300
    assert set(stats) == {"agree_safe", "agree_unsafe", "cbf_unsound", "cbf_conservative"}
