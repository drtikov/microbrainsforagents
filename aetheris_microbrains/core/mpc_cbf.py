"""Short-horizon MPC on top of the one-step CBF filter.

Two complementary planners:

* :class:`MPPISafetyFilter` - sampling-based MPC (MPPI) over control sequences,
  with CBF penalties inside the rollout cost and a final exact CBF projection of
  the first control.  It reuses :mod:`state_cbf_filter` dynamics/barriers, so it
  works with the same models as the 1 kHz filter and needs no QP solver.
* :class:`CentroidalDCMPlanner` - a linear Divergent-Component-of-Motion (DCM /
  capture point) MPC for humanoids and quadrupeds.  The ZMP trajectory is the
  decision variable; the resulting problem is a box-constrained quadratic that
  is solved by projected gradient, and the plan reports whether it stayed
  inside the support polygon.

Both are deterministic for a fixed seed and fail closed: an infeasible plan is
reported as such rather than silently returned as safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .state_cbf_filter import BarrierConstraint, ControlAffineDynamics, LinearDynamics, StateCBFSafetyFilter


# ---------------------------------------------------------------------------
# MPPI
# ---------------------------------------------------------------------------

@dataclass
class MPPIConfig:
    horizon: int = 10
    n_samples: int = 128
    noise_sigma: float = 0.2
    temperature: float = 1.0
    dt: float = 0.05
    seed: int = 0
    barrier_weight: float = 1e4
    slack_weight: float = 1e2
    q_state: float = 1.0
    r_control: float = 0.05


@dataclass
class MPPIResult:
    u_safe: np.ndarray
    u_mean: np.ndarray
    u_sequence: np.ndarray
    predicted_states: np.ndarray
    min_barrier: float
    verified_safe: bool
    status: str
    effective_sample_size: float
    costs: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    fallback_basis: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u_safe": self.u_safe.tolist(),
            "u_mean": self.u_mean.tolist(),
            "min_barrier": round(float(self.min_barrier), 6),
            "verified_safe": bool(self.verified_safe),
            "status": self.status,
            "effective_sample_size": round(float(self.effective_sample_size), 3),
            "fallback_basis": self.fallback_basis,
        }


def _softmax_weights(costs: np.ndarray, temperature: float) -> np.ndarray:
    c = np.asarray(costs, dtype=np.float64)
    c = c - np.min(c)
    scaled = -c / max(1e-9, float(temperature))
    scaled -= np.max(scaled)
    w = np.exp(scaled)
    total = float(np.sum(w))
    if not np.isfinite(total) or total <= 0.0:
        w = np.full_like(c, 1.0 / max(1, c.size))
    else:
        w = w / total
    return w


class MPPISafetyFilter:
    """Sampling MPC with CBF-penalized rollouts and exact first-step projection.

    Fallback contract when the projection does not verify the first control:

    1. reuse the last *verified* control (``fallback_basis="last_feasible"``),
    2. otherwise hold zero clipped to the control box (``fallback_basis="zero_hold"``).

    A non-verified result is always reported with ``verified_safe=False``;
    clamping into the box alone is never presented as proof of safety.
    """

    def __init__(
        self,
        dynamics: ControlAffineDynamics,
        barriers: Sequence[BarrierConstraint],
        u_min: Optional[Sequence[float]] = None,
        u_max: Optional[Sequence[float]] = None,
        config: Optional[MPPIConfig] = None,
        batch_rollout_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    ):
        if not barriers:
            raise ValueError("MPPISafetyFilter requires at least one barrier")
        self.dynamics = dynamics
        self.barriers = list(barriers)
        # Optional batched rollout backend (e.g. a JAX/Warp/Torch GPU kernel).
        # Signature: (x0 [n], u_samples [N,H,du]) -> states [N,H+1,n].
        self.batch_rollout_fn = batch_rollout_fn
        n_u = dynamics.control_dim
        self.u_min = np.full(n_u, -np.inf) if u_min is None else np.asarray(u_min, dtype=np.float64).flatten()
        self.u_max = np.full(n_u, np.inf) if u_max is None else np.asarray(u_max, dtype=np.float64).flatten()
        if self.u_min.shape != (n_u,) or self.u_max.shape != (n_u,):
            raise ValueError("u_min/u_max dimension mismatch")
        self.cfg = config or MPPIConfig()
        self._projector = StateCBFSafetyFilter(dynamics, self.barriers, self.u_min, self.u_max)
        self._last_feasible_u: Optional[np.ndarray] = None

    # -- internals ---------------------------------------------------------
    def _barrier_values(self, x: np.ndarray) -> np.ndarray:
        return np.array([float(b.h(x)) for b in self.barriers], dtype=np.float64)

    def _rollout(self, x0: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
        states = np.empty((u_seq.shape[0] + 1, x0.shape[0]), dtype=np.float64)
        states[0] = x0
        x = x0
        for k in range(u_seq.shape[0]):
            x = x + self.cfg.dt * (self.dynamics.f(x) + self.dynamics.g(x) @ u_seq[k])
            if not np.all(np.isfinite(x)):
                x = np.full_like(x, np.nan)
                states[k + 1 :] = np.nan
                break
            states[k + 1] = x
        return states

    def _rollout_batch(self, x0: np.ndarray, u_samples: np.ndarray) -> np.ndarray:
        """Roll out all samples at once; uses a pluggable GPU backend when supplied."""
        if self.batch_rollout_fn is not None:
            states = np.asarray(self.batch_rollout_fn(x0, u_samples), dtype=np.float64)
            if states.shape != (u_samples.shape[0], u_samples.shape[1] + 1, x0.shape[0]):
                raise ValueError("batch_rollout_fn returned an unexpected shape")
            return states
        if isinstance(self.dynamics, LinearDynamics):
            # Same Euler step as `_rollout`: x + dt * (A x + B u).
            A, B = self.dynamics.A, self.dynamics.B
            n, h = u_samples.shape[0], u_samples.shape[1]
            states = np.empty((n, h + 1, x0.shape[0]), dtype=np.float64)
            states[:, 0, :] = x0
            for k in range(h):
                states[:, k + 1, :] = states[:, k, :] + self.cfg.dt * (
                    states[:, k, :] @ A.T + u_samples[:, k, :] @ B.T
                )
            return states
        return np.stack([self._rollout(x0, u_samples[i]) for i in range(u_samples.shape[0])])

    def _sequence_cost(self, states: np.ndarray, u_seq: np.ndarray, x_ref: np.ndarray, u_ref: np.ndarray) -> float:
        if not np.all(np.isfinite(states)):
            return 1e12
        cost = 0.0
        for k in range(u_seq.shape[0]):
            x, u = states[k], u_seq[k]
            cost += self.cfg.q_state * float(np.sum((x - x_ref) ** 2))
            cost += self.cfg.r_control * float(np.sum((u - u_ref) ** 2))
            hv = self._barrier_values(x)
            cost += self.cfg.barrier_weight * float(np.sum(np.square(np.minimum(0.0, hv))))
            for b, h in zip(self.barriers, hv):
                gh = np.asarray(b.grad_h(x), dtype=np.float64).flatten()
                hdot = float(gh @ (self.dynamics.f(x) + self.dynamics.g(x) @ u)) + float(getattr(b, "alpha", 0.5)) * float(h)
                cost += self.cfg.slack_weight * max(0.0, -hdot) ** 2
        return float(cost)

    # -- API ---------------------------------------------------------------
    def filter(
        self,
        x0: Sequence[float],
        u_nominal: Sequence[float],
        *,
        x_ref: Optional[Sequence[float]] = None,
        u_ref: Optional[Sequence[float]] = None,
    ) -> MPPIResult:
        x = np.asarray(x0, dtype=np.float64).flatten()
        u_nom = np.clip(np.asarray(u_nominal, dtype=np.float64).flatten(), self.u_min, self.u_max)
        if x.shape != (self.dynamics.state_dim,) or u_nom.shape != (self.dynamics.control_dim,):
            raise ValueError("x0/u_nominal dimension mismatch")
        x_target = x if x_ref is None else np.asarray(x_ref, dtype=np.float64).flatten()
        u_target = np.zeros_like(u_nom) if u_ref is None else np.asarray(u_ref, dtype=np.float64).flatten()
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(u_nom))):
            return MPPIResult(u_nom, u_nom, np.tile(u_nom, (self.cfg.horizon, 1)),
                              np.tile(x, (self.cfg.horizon + 1, 1)), -1.0, False,
                              "invalid_nonfinite_input", 0.0, fallback_basis="invalid_input")

        rng = np.random.default_rng(self.cfg.seed)
        u_mean = np.tile(u_nom, (self.cfg.horizon, 1))
        n, h, du = self.cfg.n_samples, self.cfg.horizon, self.dynamics.control_dim
        noise = rng.normal(0.0, self.cfg.noise_sigma, size=(n, h, du))
        u_samples = np.clip(u_mean[None, :, :] + noise, self.u_min, self.u_max)

        states_batch = self._rollout_batch(x, u_samples)
        costs = np.empty(n, dtype=np.float64)
        for i in range(n):
            costs[i] = self._sequence_cost(states_batch[i], u_samples[i], x_target, u_target)

        weights = _softmax_weights(costs, self.cfg.temperature)
        u_mean = np.einsum("n,nhd->hd", weights, u_samples)
        ess = float(1.0 / max(1e-12, np.sum(weights**2)))

        proj = self._projector.filter(x, u_mean[0])
        u_safe = np.asarray(proj.get("u_filtered", u_mean[0]), dtype=np.float64).flatten()
        verified = bool(proj.get("verified_safe", False))
        if verified:
            u_safe = np.clip(u_safe, self.u_min, self.u_max)
            self._last_feasible_u = u_safe.copy()
            fallback_basis = "projected"
        elif self._last_feasible_u is not None and self._last_feasible_u.shape == u_safe.shape:
            u_safe = self._last_feasible_u.copy()
            fallback_basis = "last_feasible"
        else:
            u_safe = np.clip(np.zeros_like(u_safe), self.u_min, self.u_max)
            fallback_basis = "zero_hold"
        states = self._rollout(x, np.vstack([u_safe[None, :], u_mean[1:]]))
        if np.all(np.isfinite(states)):
            min_h = float(min(np.min(self._barrier_values(s)) for s in states))
        else:
            min_h = -1.0
        return MPPIResult(
            u_safe=u_safe,
            u_mean=u_mean[0],
            u_sequence=u_mean,
            predicted_states=states,
            min_barrier=min_h,
            verified_safe=verified,
            status=str(proj.get("status", "unknown")),
            effective_sample_size=ess,
            costs=costs,
            fallback_basis=fallback_basis,
        )


class DualGuardMPPIFilter(MPPISafetyFilter):
    """MPPI with a second, reachability-style safety guard inside the rollout cost.

    ``safety_critic`` may expose ``margin_for(state)`` or ``margin(x, v)``
    (as :class:`~aetheris_microbrains.core.reachability_critic.HJReachability1D`
    does).  Any sampled trajectory entering the critic's unsafe set receives a
    prohibitive cost, so sampling focuses on states that are both CBF-feasible
    and reachability-safe.
    """

    def __init__(
        self,
        *args: Any,
        safety_critic: Optional[Any] = None,
        safety_margin: float = 0.0,
        unsafe_penalty: float = 1e6,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.safety_critic = safety_critic
        self.safety_margin = float(safety_margin)
        self.unsafe_penalty = float(unsafe_penalty)

    def _reachability_margin(self, x: np.ndarray) -> float:
        critic = self.safety_critic
        if critic is None:
            return float("inf")
        if hasattr(critic, "margin_for"):
            return float(critic.margin_for(x))
        if hasattr(critic, "margin") and x.shape[0] >= 2:
            return float(critic.margin(float(x[0]), float(x[1])))
        return float("inf")

    def _sequence_cost(self, states: np.ndarray, u_seq: np.ndarray, x_ref: np.ndarray, u_ref: np.ndarray) -> float:
        cost = super()._sequence_cost(states, u_seq, x_ref, u_ref)
        if self.safety_critic is None or not np.all(np.isfinite(states)):
            return cost
        for state in states:
            margin = self._reachability_margin(state)
            if margin < self.safety_margin:
                cost += self.unsafe_penalty * (1.0 + self.safety_margin - margin)
        return float(cost)


# ---------------------------------------------------------------------------
# Centroidal DCM / capture-point MPC
# ---------------------------------------------------------------------------

@dataclass
class DCMPlan:
    com: np.ndarray
    dcm: np.ndarray
    zmp: np.ndarray
    omega: float
    stable: bool
    final_dcm_error: float
    cost: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "omega": round(float(self.omega), 4),
            "stable": bool(self.stable),
            "final_dcm_error": round(float(self.final_dcm_error), 5),
            "cost": round(float(self.cost), 6),
            "zmp_min": np.min(self.zmp, axis=0).round(5).tolist(),
            "zmp_max": np.max(self.zmp, axis=0).round(5).tolist(),
        }


class CentroidalDCMPlanner:
    """Linear DCM/capture-point MPC with box-constrained ZMP decisions."""

    def __init__(self, com_height: float = 0.8, gravity: float = 9.81, dt: float = 0.01):
        if com_height <= 0.0:
            raise ValueError("com_height must be positive")
        self.com_height = float(com_height)
        self.gravity = float(gravity)
        self.dt = float(dt)
        self.omega = float(np.sqrt(self.gravity / self.com_height))

    def capture_point(self, com: Sequence[float], com_vel: Sequence[float]) -> np.ndarray:
        c = np.asarray(com, dtype=np.float64).flatten()
        v = np.asarray(com_vel, dtype=np.float64).flatten()
        if c.shape != v.shape:
            raise ValueError("com and com_vel must have the same shape")
        return c + v / self.omega

    def _dcm_matrix(self, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
        """ZMP-to-DCM map ``xi = M p + decay_powers * xi0`` (unit initial DCM)."""
        decay = float(np.exp(-self.omega * self.dt))
        gain = 1.0 - decay
        M = np.zeros((horizon, horizon), dtype=np.float64)
        decay_powers = np.zeros(horizon, dtype=np.float64)
        for k in range(horizon):
            # xi_{k+1} = decay * xi_k + gain * p_k
            for j in range(k + 1):
                M[k, j] = gain * (decay ** (k - j))
            decay_powers[k] = decay ** (k + 1)
        return M, decay_powers

    def plan(
        self,
        com0: Sequence[float],
        com_vel0: Sequence[float],
        dcm_ref: Sequence[float],
        zmp_min: Sequence[float],
        zmp_max: Sequence[float],
        *,
        horizon: int = 40,
        weight_zmp: float = 0.1,
        iters: int = 300,
    ) -> DCMPlan:
        c0 = np.asarray(com0, dtype=np.float64).flatten()
        v0 = np.asarray(com_vel0, dtype=np.float64).flatten()
        ref = np.asarray(dcm_ref, dtype=np.float64).flatten()
        lo = np.asarray(zmp_min, dtype=np.float64).flatten()
        hi = np.asarray(zmp_max, dtype=np.float64).flatten()
        dim = c0.shape[0]
        if not (v0.shape == ref.shape == lo.shape == hi.shape == (dim,)):
            raise ValueError("state/reference/bounds dimension mismatch")
        if np.any(lo > hi):
            raise ValueError("zmp_min must be <= zmp_max")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")

        xi0 = c0 + v0 / self.omega
        M, decay_powers = self._dcm_matrix(horizon)
        refs = np.tile(ref, (horizon, 1))

        # Per-dimension solve: min ||M p + b - ref||^2 + w ||D p||^2, lo<=p<=hi
        P = np.zeros((horizon, dim), dtype=np.float64)
        D = np.eye(horizon) - np.eye(horizon, k=-1)
        H = 2.0 * (M.T @ M + weight_zmp * (D.T @ D))
        lip = float(np.linalg.eigvalsh(H).max()) if horizon > 1 else float(H.max())
        step = 1.0 / max(lip, 1e-9)
        for d in range(dim):
            p = np.clip(np.full(horizon, 0.5 * (lo[d] + hi[d])), lo[d], hi[d])
            grad_b = 2.0 * M.T @ (xi0[d] * decay_powers - ref[d])
            for _ in range(max(1, iters)):
                grad = H @ p + grad_b
                p = np.clip(p - step * grad, lo[d], hi[d])
            P[:, d] = p

        decay = float(np.exp(-self.omega * self.dt))
        dcm = np.empty((horizon + 1, dim), dtype=np.float64)
        com = np.empty((horizon + 1, dim), dtype=np.float64)
        dcm[0] = xi0
        com[0] = c0
        for k in range(horizon):
            com[k + 1] = P[k] + (com[k] - P[k]) * decay
            dcm[k + 1] = P[k] + (dcm[k] - P[k]) * decay
        residual = M @ P + xi0[None, :] * decay_powers[:, None] - refs
        cost = float(np.sum(residual**2) + weight_zmp * np.sum((P[1:] - P[:-1]) ** 2))
        stable = bool(np.all(P >= lo - 1e-9) and np.all(P <= hi + 1e-9))
        return DCMPlan(
            com=com,
            dcm=dcm,
            zmp=P,
            omega=self.omega,
            stable=stable,
            final_dcm_error=float(np.linalg.norm(dcm[-1] - ref)),
            cost=cost,
        )
