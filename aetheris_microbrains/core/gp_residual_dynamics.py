"""Learned residual dynamics with conformal error sets.

A sparse Gaussian-process model learns the residual between the analytic
rigid-body model and measured accelerations; split-conformal calibration then
turns the GP predictive uncertainty into a distribution-free error band that
can tighten a CBF margin:

``h_robust(x) = h(x) - q * ||grad h(x)||``

The GP is intentionally small and deterministic (subset selection by even
index spacing, fixed jitter, Cholesky with pinv fallback) so it can run on the
CPU next to the 1 kHz filter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, lengthscale: float, signal_var: float) -> np.ndarray:
    d2 = (
        np.sum(X1**2, axis=1)[:, None]
        + np.sum(X2**2, axis=1)[None, :]
        - 2.0 * X1 @ X2.T
    )
    d2 = np.maximum(d2, 0.0)
    return float(signal_var) * np.exp(-0.5 * d2 / (float(lengthscale) ** 2))


@dataclass
class GPPrediction:
    mean: np.ndarray
    std: np.ndarray


class SparseGP:
    """Subset-of-data GP regression with RBF kernel (deterministic)."""

    def __init__(
        self,
        lengthscale: float = 1.0,
        signal_var: float = 1.0,
        noise_var: float = 0.05,
        max_points: int = 200,
        jitter: float = 1e-8,
    ):
        if lengthscale <= 0 or signal_var <= 0 or noise_var < 0:
            raise ValueError("kernel hyperparameters must be positive (noise >= 0)")
        self.lengthscale = float(lengthscale)
        self.signal_var = float(signal_var)
        self.noise_var = float(noise_var)
        self.max_points = int(max_points)
        self.jitter = float(jitter)
        self._X: Optional[np.ndarray] = None
        self._Y: Optional[np.ndarray] = None
        self._L: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._selected: Optional[np.ndarray] = None

    def _subset(self, n: int) -> np.ndarray:
        if n <= self.max_points:
            return np.arange(n)
        idx = np.linspace(0, n - 1, self.max_points)
        return np.unique(np.rint(idx).astype(int))

    def fit(self, X: Sequence[Sequence[float]], Y: Sequence[Sequence[float]]) -> "SparseGP":
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 1:
            Ya = Ya[:, None]
        if Xa.shape[0] != Ya.shape[0] or Xa.shape[0] == 0:
            raise ValueError("X/Y must have the same non-zero number of rows")
        sel = self._subset(Xa.shape[0])
        self._selected = sel
        self._X = Xa[sel]
        self._Y = Ya[sel]
        K = rbf_kernel(self._X, self._X, self.lengthscale, self.signal_var)
        K = K + (self.noise_var + self.jitter) * np.eye(K.shape[0])
        try:
            self._L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(self._L.T, np.linalg.solve(self._L, self._Y))
        except np.linalg.LinAlgError:
            self._L = None
            self._alpha = np.linalg.pinv(K) @ self._Y
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> GPPrediction:
        if self._X is None or self._Y is None or self._alpha is None:
            raise RuntimeError("fit() the GP first")
        Xs = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if Xs.shape[1] != self._X.shape[1]:
            raise ValueError("prediction dimension mismatch")
        Ks = rbf_kernel(Xs, self._X, self.lengthscale, self.signal_var)
        mean = Ks @ self._alpha
        if self._L is not None:
            v = np.linalg.solve(self._L, Ks.T)
            var = self.signal_var - np.sum(v**2, axis=0)
        else:
            K_inv = np.linalg.pinv(
                rbf_kernel(self._X, self._X, self.lengthscale, self.signal_var)
                + (self.noise_var + self.jitter) * np.eye(self._X.shape[0])
            )
            var = self.signal_var - np.sum((Ks @ K_inv) * Ks, axis=1)
        var = np.maximum(var, 0.0)
        return GPPrediction(mean=mean, std=np.sqrt(var))


@dataclass
class ConformalResidualModel:
    """GP residual predictor plus split-conformal calibration."""

    gp: SparseGP = field(default_factory=SparseGP)
    alpha: float = 0.1
    quantile: Optional[float] = None
    scores: List[float] = field(default_factory=list)
    coverage: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], Y: Sequence[Sequence[float]]) -> "ConformalResidualModel":
        self.gp.fit(X, Y)
        return self

    def calibrate(
        self,
        X_cal: Sequence[Sequence[float]],
        Y_cal: Sequence[Sequence[float]],
    ) -> float:
        """Split-conformal quantile over max-abs residuals (finite-sample corrected)."""
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        pred = self.gp.predict(X_cal)
        Ya = np.asarray(Y_cal, dtype=np.float64)
        if Ya.ndim == 1:
            Ya = Ya[:, None]
        if Ya.shape != pred.mean.shape:
            raise ValueError("calibration target shape mismatch")
        scores = np.max(np.abs(Ya - pred.mean), axis=1)
        self.scores = sorted(float(s) for s in scores)
        n = len(self.scores)
        if n == 0:
            raise ValueError("calibration set is empty")
        rank = min(n, int(math.ceil((n + 1) * (1.0 - self.alpha))))
        self.quantile = float(self.scores[rank - 1])
        self.coverage = float(np.mean(scores <= self.quantile))
        return self.quantile

    def _require_calibrated(self) -> float:
        if self.quantile is None:
            raise RuntimeError("calibrate() the conformal model first")
        return float(self.quantile)

    def interval(self, X: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
        q = self._require_calibrated()
        pred = self.gp.predict(X)
        return pred.mean - q, pred.mean + q

    def empirical_coverage(self, X: Sequence[Sequence[float]], Y: Sequence[Sequence[float]]) -> float:
        q = self._require_calibrated()
        pred = self.gp.predict(X)
        Ya = np.asarray(Y, dtype=np.float64)
        if Ya.ndim == 1:
            Ya = Ya[:, None]
        return float(np.mean(np.max(np.abs(Ya - pred.mean), axis=1) <= q))

    def tighten_barrier(self, grad_norm: float, quantile: Optional[float] = None) -> float:
        """Robust CBF margin for a residual error band ``q``."""
        q = self._require_calibrated() if quantile is None else float(quantile)
        return max(0.0, float(grad_norm)) * q
