"""World-model predictive review for the Robotics Intelligence Layer.

RIL currently checks a plan against the *current* state and reconciles after
execution.  This module adds the missing middle: a cheap latent dynamics model
rolls out the candidate action chunk with propagated uncertainty, and a plan is
only admitted when the predicted constraint-violation probability stays under
a threshold.  Model error can be absorbed by a conformal margin.

The dynamics model is fitted by ridge least squares from logged transitions,
so it works with the existing flight-recorder / MCAP logs without a training
stack.  Sampling is seeded and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LinearLatentModel:
    """x_{k+1} = A x_k + B u_k + noise(0, Q)."""

    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.B = np.asarray(self.B, dtype=np.float64)
        self.Q = np.asarray(self.Q, dtype=np.float64)
        n, u = self.A.shape[0], self.B.shape[1]
        if self.A.shape != (n, n) or self.B.shape[0] != n or self.Q.shape != (n, n):
            raise ValueError("inconsistent A/B/Q dimensions")
        if u < 1:
            raise ValueError("control dimension must be >= 1")

    @classmethod
    def fit(
        cls,
        states: Sequence[Sequence[float]],
        actions: Sequence[Sequence[float]],
        next_states: Sequence[Sequence[float]],
        ridge: float = 1e-6,
    ) -> "LinearLatentModel":
        X = np.asarray(states, dtype=np.float64)
        U = np.asarray(actions, dtype=np.float64)
        Y = np.asarray(next_states, dtype=np.float64)
        if X.ndim != 2 or U.ndim != 2 or Y.ndim != 2:
            raise ValueError("states/actions/next_states must be 2-D")
        n = X.shape[0]
        if n < 2 or U.shape[0] != n or Y.shape != X.shape or U.shape[1] < 1:
            raise ValueError("need matching non-trivial transition batches")
        phi = np.hstack([X, U])
        target = Y - X
        reg = ridge * np.eye(phi.shape[1])
        theta = np.linalg.solve(phi.T @ phi + reg, phi.T @ target)
        dx = phi @ theta
        resid = target - dx
        cov = (resid.T @ resid) / max(1, n - 1) + 1e-9 * np.eye(X.shape[1])
        return cls(
            # The regression target is x_{k+1} - x_k = (A - I) x_k + B u_k.
            A=theta[: X.shape[1]].T + np.eye(X.shape[1]),
            B=theta[X.shape[1] :].T,
            Q=cov,
        )

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.A @ np.asarray(x, dtype=np.float64) + self.B @ np.asarray(u, dtype=np.float64)

    def rollout(
        self,
        x0: Sequence[float],
        actions: Sequence[Sequence[float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean states [H+1, n], per-step std [H+1, n]) under linear covariance propagation."""
        x = np.asarray(x0, dtype=np.float64).flatten()
        U = np.atleast_2d(np.asarray(actions, dtype=np.float64))
        if U.shape[1] != self.B.shape[1]:
            raise ValueError("action dimension mismatch")
        H = U.shape[0]
        mean = np.empty((H + 1, x.shape[0]), dtype=np.float64)
        std = np.empty_like(mean)
        cov = np.zeros((x.shape[0], x.shape[0]), dtype=np.float64)
        mean[0] = x
        std[0] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        for k in range(H):
            x = self.step(x, U[k])
            cov = self.A @ cov @ self.A.T + self.Q
            mean[k + 1] = x
            std[k + 1] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        return mean, std


@dataclass(frozen=True)
class PlanConstraint:
    """Named constraint whose margin is >= 0 when safe."""

    name: str
    margin_fn: Callable[[np.ndarray], float]
    hard: bool = True


def calibrate_residual_margin(
    model: LinearLatentModel,
    states: Sequence[Sequence[float]],
    actions: Sequence[Sequence[float]],
    next_states: Sequence[Sequence[float]],
    *,
    alpha: float = 0.1,
    train_fraction: float = 0.7,
) -> Tuple[float, Any]:
    """Fit a conformal model to world-model residuals and return its margin.

    The data is split chronologically into fit/calibration parts so the
    returned quantile is a genuine split-conformal bound.
    """
    from .gp_residual_dynamics import ConformalResidualModel, SparseGP

    X = np.asarray(states, dtype=np.float64)
    U = np.asarray(actions, dtype=np.float64)
    Y = np.asarray(next_states, dtype=np.float64)
    if X.ndim != 2 or U.ndim != 2 or Y.shape != X.shape or X.shape[0] < 4:
        raise ValueError("need at least 4 matching transition rows")
    residuals = np.stack([Y[i] - model.step(X[i], U[i]) for i in range(X.shape[0])], axis=0)
    features = np.hstack([X, U])
    n_train = max(2, int(X.shape[0] * float(train_fraction)))
    conformal = ConformalResidualModel(
        gp=SparseGP(lengthscale=1.0, signal_var=1.0, noise_var=1e-4),
        alpha=alpha,
    )
    conformal.fit(features[:n_train], residuals[:n_train])
    q = conformal.calibrate(features[n_train:], residuals[n_train:])
    return q, conformal


@dataclass
class PredictiveVerdict:
    admit: bool
    violation_probability: float
    worst_step: int
    worst_constraint: str
    min_margin: float
    n_samples: int
    samples_violating: int
    reasons: List[str] = field(default_factory=list)
    predicted_mean: Optional[np.ndarray] = None
    predicted_std: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "admit": bool(self.admit),
            "violation_probability": round(float(self.violation_probability), 4),
            "worst_step": int(self.worst_step),
            "worst_constraint": self.worst_constraint,
            "min_margin": round(float(self.min_margin), 5),
            "n_samples": int(self.n_samples),
            "samples_violating": int(self.samples_violating),
            "reasons": list(self.reasons),
        }


class PredictivePlanReviewer:
    """Admit/reject an action chunk from sampled world-model rollouts."""

    def __init__(
        self,
        model: LinearLatentModel,
        constraints: Sequence[PlanConstraint],
        *,
        n_samples: int = 64,
        seed: int = 0,
        violation_threshold: float = 0.05,
        conformal_margin: float = 0.0,
    ):
        if not constraints:
            raise ValueError("at least one constraint is required")
        if not 0.0 <= violation_threshold <= 1.0:
            raise ValueError("violation_threshold must be in [0, 1]")
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        self.model = model
        self.constraints = list(constraints)
        self.n_samples = int(n_samples)
        self.seed = int(seed)
        self.violation_threshold = float(violation_threshold)
        self.conformal_margin = max(0.0, float(conformal_margin))

    @classmethod
    def with_conformal_margin(
        cls,
        model: LinearLatentModel,
        constraints: Sequence[PlanConstraint],
        residual_model: Any,
        **kwargs: Any,
    ) -> "PredictivePlanReviewer":
        """Build a reviewer whose margins absorb the calibrated model error."""
        q = getattr(residual_model, "quantile", None)
        if q is None:
            raise ValueError("residual_model must be calibrated (quantile is None)")
        kwargs.setdefault("conformal_margin", float(q))
        return cls(model, constraints, **kwargs)

    def review(self, x0: Sequence[float], action_chunk: Sequence[Sequence[float]]) -> PredictiveVerdict:
        mean, std = self.model.rollout(x0, action_chunk)
        rng = np.random.default_rng(self.seed)
        H = mean.shape[0] - 1
        violating = 0
        worst_step = 0
        worst_constraint = ""
        min_margin = float("inf")
        for _ in range(self.n_samples):
            sample_violated = False
            for k in range(1, H + 1):
                x = mean[k] + std[k] * rng.standard_normal(mean.shape[1])
                for c in self.constraints:
                    m = float(c.margin_fn(x)) - self.conformal_margin
                    min_margin = min(min_margin, m)
                    if m < 0.0:
                        if not sample_violated:
                            violating += 1
                            sample_violated = True
                        if not worst_constraint or k < worst_step:
                            worst_step, worst_constraint = k, c.name
                        break
                if sample_violated:
                    break
        prob = violating / float(self.n_samples)
        admit = prob <= self.violation_threshold
        reasons: List[str] = []
        if not admit:
            reasons.append(
                f"{worst_constraint or 'constraint'} predicted violated at step {worst_step} "
                f"in {prob:.1%} of rollouts (threshold {self.violation_threshold:.1%})"
            )
        if not np.isfinite(min_margin):
            min_margin = 0.0
        return PredictiveVerdict(
            admit=admit,
            violation_probability=prob,
            worst_step=worst_step,
            worst_constraint=worst_constraint,
            min_margin=min_margin,
            n_samples=self.n_samples,
            samples_violating=violating,
            reasons=reasons,
            predicted_mean=mean,
            predicted_std=std,
        )
