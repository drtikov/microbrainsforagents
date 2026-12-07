"""M3 & R21: Proprioceptive Inverse-Motion Compliance, Selective Yielding, Momentum Collision Observer & Fall-Tuck Reflex."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .recurrent_carry_and_delay import ObservationHistoryDelayBuffer


class ProprioceptiveInverseMotionEstimator:
    """Compact online ridge-regression / RLS estimator inferring uncommanded base push velocity from proprioceptive history."""

    def __init__(
        self,
        proprio_dim: int,
        *,
        n_history: int = 6,
        target_dim: int = 3,
        l2_reg: float = 1e-2,
        rls_forgetting: float = 0.995,
    ) -> None:
        if int(proprio_dim) <= 0 or int(n_history) <= 0 or int(target_dim) <= 0:
            raise ValueError("proprio_dim, n_history, and target_dim must be positive")
        self.proprio_dim = int(proprio_dim)
        self.n_history = int(n_history)
        self.target_dim = int(target_dim)
        self.feat_dim = self.proprio_dim * self.n_history
        self.l2_reg = max(1e-6, float(l2_reg))
        self.forgetting = min(1.0, max(0.9, float(rls_forgetting)))
        self.buffer = ObservationHistoryDelayBuffer(self.proprio_dim, n_history=self.n_history, max_delay_steps=4)
        self.weights = np.zeros((self.feat_dim, self.target_dim), dtype=np.float64)
        self._p_mat = np.eye(self.feat_dim, dtype=np.float64) / self.l2_reg

    def fit(self, X_hist: Sequence[Sequence[float]] | np.ndarray, y_vel: Sequence[Sequence[float]] | np.ndarray) -> Dict[str, float]:
        """Closed-form Tikhonov ridge fit mapping flattened proprioceptive histories `(N, H*D)` -> `(N, target_dim)`."""
        X = np.asarray(X_hist, dtype=np.float64)
        Y = np.asarray(y_vel, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.feat_dim:
            raise ValueError(f"Expected X shape (N, {self.feat_dim}), got {X.shape}")
        if Y.ndim != 2 or Y.shape != (X.shape[0], self.target_dim):
            raise ValueError(f"Expected Y shape ({X.shape[0]}, {self.target_dim}), got {Y.shape}")
        gram = X.T @ X + self.l2_reg * np.eye(self.feat_dim, dtype=np.float64)
        self.weights = np.linalg.solve(gram, X.T @ Y)
        pred = X @ self.weights
        mse = float(np.mean((pred - Y) ** 2))
        return {"fit_mse": mse, "n_samples": float(X.shape[0])}

    def update_online(self, proprio_obs: Sequence[float] | np.ndarray, true_vel: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        """Push one proprioceptive frame, predict push velocity, and optionally run an online RLS update."""
        self.buffer.push(proprio_obs)
        feat = self.buffer.read_delayed_history(0.0, flatten=True).astype(np.float64)
        pred = feat @ self.weights
        if true_vel is not None:
            y = np.asarray(true_vel, dtype=np.float64).reshape(self.target_dim)
            px = self._p_mat @ feat
            denom = self.forgetting + float(feat @ px)
            gain = px / max(1e-12, denom)
            err = y - pred
            self.weights = self.weights + np.outer(gain, err)
            self._p_mat = (self._p_mat - np.outer(gain, px)) / self.forgetting
        return {"estimated_vel": pred.tolist(), "push_speed_mps": float(np.linalg.norm(pred))}

    def predict(self, proprio_hist_flat: Optional[Sequence[float] | np.ndarray] = None) -> np.ndarray:
        feat = (
            np.asarray(proprio_hist_flat, dtype=np.float64).reshape(self.feat_dim)
            if proprio_hist_flat is not None
            else self.buffer.read_delayed_history(0.0, flatten=True).astype(np.float64)
        )
        return feat @ self.weights


class SelectiveCompliantYieldController:
    """Selective impedance softening & push-yielding bias on non-stance upper-body joints (`M3`)."""

    def __init__(
        self,
        n_joints: int,
        *,
        compliant_joint_indices: Sequence[int],
        stance_joint_indices: Sequence[int] = (),
        bias_limit: float = 0.5,
        bias_stiffness: float = 0.175,
        push_sensitivity: float = 0.25,
    ) -> None:
        if int(n_joints) <= 0:
            raise ValueError("n_joints must be positive")
        self.n_joints = int(n_joints)
        self.compliant_set = {int(i) for i in compliant_joint_indices if 0 <= int(i) < self.n_joints}
        self.stance_set = {int(i) for i in stance_joint_indices if 0 <= int(i) < self.n_joints}
        if self.compliant_set & self.stance_set:
            raise ValueError("Joint index cannot belong to both compliant_joint_indices and stance_joint_indices")
        self.bias_limit = max(0.0, float(bias_limit))
        self.bias_stiffness = max(0.0, float(bias_stiffness))
        self.push_sensitivity = float(push_sensitivity)

    def compute_compliant_command(
        self,
        *,
        q_nom: Sequence[float],
        kp_nom: Sequence[float],
        kd_nom: Sequence[float],
        push_velocity_xyz: Sequence[float],
        joint_push_projection: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Yield upper-body compliant targets within `[-bias_limit, +bias_limit]` while keeping stance legs stiff."""
        q_arr = np.asarray(q_nom, dtype=np.float64).reshape(-1)
        kp_arr = np.asarray(kp_nom, dtype=np.float64).reshape(-1)
        kd_arr = np.asarray(kd_nom, dtype=np.float64).reshape(-1)
        push = np.asarray(push_velocity_xyz, dtype=np.float64).reshape(-1)
        if q_arr.shape[0] != self.n_joints or kp_arr.shape[0] != self.n_joints or kd_arr.shape[0] != self.n_joints:
            raise ValueError("Nominal joint command vectors must match n_joints")
        if push.shape[0] < 1 or not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(push))):
            raise ValueError("Non-finite nominal joint command or push velocity")

        push_mag = float(np.linalg.norm(push))
        q_out = q_arr.copy()
        kp_out = kp_arr.copy()
        kd_out = kd_arr.copy()
        yield_bias = np.zeros(self.n_joints, dtype=np.float64)

        for idx in self.compliant_set:
            proj = float(joint_push_projection[idx]) if joint_push_projection is not None else (float(push[0]) if push_mag > 1e-6 else 0.0)
            delta = float(np.clip(self.push_sensitivity * proj, -self.bias_limit, self.bias_limit))
            yield_bias[idx] = delta
            q_out[idx] += delta
            if self.bias_stiffness > 0.0:
                kp_out[idx] = min(kp_out[idx], float(kp_arr[idx]) * self.bias_stiffness)

        return {
            "q_target": q_out.tolist(),
            "kp": kp_out.tolist(),
            "kd": kd_out.tolist(),
            "yield_bias": yield_bias.tolist(),
            "push_magnitude": push_mag,
            "stance_preserved_indices": sorted(self.stance_set),
        }

    def sample_uncontrolled_joint_walk(
        self,
        q_current: Sequence[float],
        *,
        dt_s: float = 0.02,
        sigma: float = 0.08,
        reversion_rate: float = 1.5,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Mean-reverting Gaussian random walk over compliant joints only (for sim robustness perturbations)."""
        gen = rng if rng is not None else np.random.default_rng(0)
        q_vec = np.asarray(q_current, dtype=np.float64).reshape(self.n_joints).copy()
        step_std = float(sigma) * math.sqrt(max(1e-6, float(dt_s)))
        for idx in self.compliant_set:
            drift = -float(reversion_rate) * q_vec[idx] * float(dt_s)
            q_vec[idx] = float(np.clip(q_vec[idx] + drift + gen.normal(0.0, step_std), -self.bias_limit, self.bias_limit))
        return q_vec


class GeneralizedMomentumCollisionObserver:
    """De Luca generalized momentum observer estimating external link contact torques without torque sensors (`R21`)."""

    def __init__(self, n_joints: int, *, observer_gain: float = 30.0, collision_threshold_nm: float = 4.0) -> None:
        if int(n_joints) <= 0 or float(observer_gain) <= 0.0 or float(collision_threshold_nm) <= 0.0:
            raise ValueError("n_joints, observer_gain, and collision_threshold_nm must be strictly positive")
        self.n_joints = int(n_joints)
        self.observer_gain = float(observer_gain)
        self.collision_threshold_nm = float(collision_threshold_nm)
        self._integral = np.zeros(self.n_joints, dtype=np.float64)
        self.residual = np.zeros(self.n_joints, dtype=np.float64)

    def reset(self) -> None:
        self._integral.fill(0.0)
        self.residual.fill(0.0)

    def step(
        self,
        *,
        mass_matrix: Sequence[Sequence[float]] | np.ndarray,
        dq: Sequence[float],
        tau_cmd: Sequence[float],
        coriolis_transpose_dq_minus_g: Sequence[float],
        dt_s: float,
    ) -> Dict[str, Any]:
        dt = float(dt_s)
        M = np.asarray(mass_matrix, dtype=np.float64)
        dq_v = np.asarray(dq, dtype=np.float64).reshape(self.n_joints)
        tau_v = np.asarray(tau_cmd, dtype=np.float64).reshape(self.n_joints)
        bias_v = np.asarray(coriolis_transpose_dq_minus_g, dtype=np.float64).reshape(self.n_joints)
        if M.shape == (self.n_joints,):
            M = np.diag(M)
        if M.shape != (self.n_joints, self.n_joints) or dt <= 0.0:
            raise ValueError("Invalid inertia shape or non-positive dt_s")
        if not (np.all(np.isfinite(M)) and np.all(np.isfinite(dq_v)) and np.all(np.isfinite(tau_v)) and np.all(np.isfinite(bias_v))):
            self.residual.fill(0.0)
            return {"ok": False, "collision_detected": False, "residual_nm": self.residual.tolist(), "isolated_joints": []}

        p = M @ dq_v
        self._integral += (tau_v + bias_v + self.residual) * dt
        self.residual = self.observer_gain * (p - self._integral)
        abs_r = np.abs(self.residual)
        hit_joints = [int(i) for i in range(self.n_joints) if abs_r[i] >= self.collision_threshold_nm]
        return {
            "ok": True,
            "collision_detected": len(hit_joints) > 0,
            "residual_nm": self.residual.tolist(),
            "max_residual_nm": float(np.max(abs_r)),
            "isolated_joints": hit_joints,
        }


class FallMitigationTuckReflex:
    """Current-bounded energy-dissipating tuck reflex decaying stiffness cleanly to passive damping (`R21`)."""

    def __init__(self, q_tuck: Sequence[float], *, duration_s: float = 0.35, kd_tuck: Sequence[float] | float = 2.5) -> None:
        self.q_tuck = np.asarray(q_tuck, dtype=np.float64).reshape(-1)
        if self.q_tuck.size == 0 or float(duration_s) <= 0.0:
            raise ValueError("q_tuck must be non-empty and duration_s > 0")
        self.duration_s = float(duration_s)
        n = self.q_tuck.size
        if isinstance(kd_tuck, (int, float)):
            self.kd_tuck = np.full(n, max(0.0, float(kd_tuck)), dtype=np.float64)
        else:
            self.kd_tuck = np.maximum(0.0, np.asarray(kd_tuck, dtype=np.float64).reshape(n))

    def step(self, *, elapsed_s: float, q_start: Sequence[float], kp_nom: Sequence[float]) -> Dict[str, Any]:
        n = self.q_tuck.size
        qs = np.asarray(q_start, dtype=np.float64).reshape(n)
        kpn = np.maximum(0.0, np.asarray(kp_nom, dtype=np.float64).reshape(n))
        t = max(0.0, float(elapsed_s))
        s = min(1.0, t / self.duration_s)
        damping_latched = t >= self.duration_s
        q_cmd = qs + s * (self.q_tuck - qs)
        kp_cmd = np.zeros(n, dtype=np.float64) if damping_latched else kpn * (1.0 - s)
        return {
            "q_target": q_cmd.tolist(),
            "kp": kp_cmd.tolist(),
            "kd": self.kd_tuck.tolist(),
            "phase": s,
            "passive_damping_latched": damping_latched,
        }


__all__ = [
    "FallMitigationTuckReflex",
    "GeneralizedMomentumCollisionObserver",
    "ProprioceptiveInverseMotionEstimator",
    "SelectiveCompliantYieldController",
]
