"""Tests for DualGuard MPPI and the pluggable batched rollout backend."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.mpc_cbf import DualGuardMPPIFilter, MPPIConfig, MPPISafetyFilter
from aetheris_microbrains.core.state_cbf_filter import HalfPlaneBarrier, LinearDynamics


def _integrator() -> LinearDynamics:
    return LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))


class _Critic:
    """Margin shrinks as x grows: unsafe beyond 0.2."""

    def margin_for(self, x):
        return 0.2 - float(np.asarray(x).flatten()[0])


def test_dual_guard_penalizes_reachability_violations():
    wall = HalfPlaneBarrier([-1.0], -1.0)  # x <= 1
    cfg = MPPIConfig(horizon=6, n_samples=64, noise_sigma=0.15, dt=0.05, seed=4)
    plain = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg)
    dual = DualGuardMPPIFilter(_integrator(), [wall], [-1.0], [1.0], cfg, safety_critic=_Critic())

    unsafe_states = np.array([[0.1], [0.25], [0.4]])
    u_seq = np.zeros((2, 1))
    ref = np.zeros(1)
    assert dual._sequence_cost(unsafe_states, u_seq, ref, ref) > plain._sequence_cost(unsafe_states, u_seq, ref, ref)

    safe_states = np.array([[0.0], [0.05]])
    assert dual._sequence_cost(safe_states, u_seq[:1], ref, ref) == pytest.approx(
        plain._sequence_cost(safe_states, u_seq[:1], ref, ref)
    )
    assert dual.filter([0.1], [1.0]).verified_safe is True


def test_dual_guard_without_critic_matches_plain():
    wall = HalfPlaneBarrier([-1.0], -1.0)
    cfg = MPPIConfig(horizon=4, n_samples=32, seed=2)
    a = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg).filter([0.2], [0.5])
    b = DualGuardMPPIFilter(_integrator(), [wall], [-1.0], [1.0], cfg).filter([0.2], [0.5])
    assert np.allclose(a.u_mean, b.u_mean)


def test_batched_rollout_backend_is_used_and_matches_reference():
    wall = HalfPlaneBarrier([-1.0], -1.0)
    cfg = MPPIConfig(horizon=5, n_samples=32, dt=0.05, seed=9)
    calls = {"n": 0}

    def batch_rollout(x0, u_samples):
        calls["n"] += 1
        out = np.empty((u_samples.shape[0], u_samples.shape[1] + 1, x0.shape[0]))
        out[:, 0, :] = x0
        for k in range(u_samples.shape[1]):
            out[:, k + 1, :] = out[:, k, :] + 0.05 * u_samples[:, k, :]
        return out

    batched = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg, batch_rollout_fn=batch_rollout)
    reference = MPPISafetyFilter(_integrator(), [wall], [-1.0], [1.0], cfg)
    a = batched.filter([0.3], [0.4])
    b = reference.filter([0.3], [0.4])
    assert calls["n"] == 1
    assert np.allclose(a.u_mean, b.u_mean)
    assert np.allclose(a.costs, b.costs)


def test_mppi_fallback_contract_is_explicit():
    left = HalfPlaneBarrier([-1.0], -1.0)  # x <= 1
    right = HalfPlaneBarrier([1.0], -1.0)  # x >= -1
    filt = MPPISafetyFilter(
        _integrator(), [left, right], [-1.0], [1.0],
        MPPIConfig(horizon=4, n_samples=16, seed=0),
    )
    # Feasible at x=0: projection verifies and is cached.
    first = filt.filter([0.0], [0.0])
    assert first.verified_safe is True
    assert first.fallback_basis == "projected"
    # At x=5 the barrier halfspaces and box are infeasible: never present the
    # unverified projection as safe.
    second = filt.filter([5.0], [0.0])
    assert second.verified_safe is False
    assert second.fallback_basis == "last_feasible"
    assert np.allclose(second.u_safe, first.u_safe)

    # No cached feasible control -> explicit zero hold inside the box.
    fresh = MPPISafetyFilter(
        _integrator(), [left, right], [-1.0], [1.0],
        MPPIConfig(horizon=4, n_samples=16, seed=0),
    )
    none_cached = fresh.filter([5.0], [0.0])
    assert none_cached.verified_safe is False
    assert none_cached.fallback_basis == "zero_hold"
    assert np.allclose(none_cached.u_safe, [0.0])
    assert fresh.filter([float("nan")], [0.0]).fallback_basis == "invalid_input"


def test_batched_rollout_shape_is_validated():
    wall = HalfPlaneBarrier([-1.0], -1.0)
    bad = MPPISafetyFilter(
        _integrator(), [wall], [-1.0], [1.0],
        MPPIConfig(horizon=3, n_samples=8),
        batch_rollout_fn=lambda x0, u: np.zeros((2, 2, 2)),
    )
    with pytest.raises(ValueError):
        bad.filter([0.0], [0.0])
