"""Online Exchangeability Betting Martingale & Conformal Shift Detector (pure stdlib).

Zero NumPy, zero external dependencies, zero bare ``assert`` statements (all
invariants remain active under ``python -O``). Monitors conformal residual
streams for distribution shift without assuming fixed stationarity:

  - Computes deterministic rank ``p``-values with midpoint tie-breaking.
  - Updates an anytime-valid Vovk-style power/linear betting martingale mixture
    ``M_t = mean_lambda prod_{k=1}^t (1 + lambda * (0.5 - p_k))``.
  - Trips ``shift_detected = (M_t >= 1 / alpha_shift)`` and exposes an adaptive
    ``margin_scale >= 1.0`` for downstream safety envelopes and CBF bridges.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

DEFAULT_BET_LAMBDAS: Tuple[float, ...] = (-0.8, -0.4, 0.4, 0.8)


class ConformalShiftMartingale:
    """Anytime-valid exchangeability betting martingale over scalar nonconformity scores."""

    def __init__(
        self,
        *,
        alpha_shift: float = 0.01,
        max_window: int = 256,
        lambdas: Sequence[float] = (-0.8, -0.4, 0.4, 0.8),
        max_margin_scale: float = 2.5,
        freeze_reference_after_warmup: bool = False,
    ) -> None:
        if not (0.0 < float(alpha_shift) < 1.0):
            raise ValueError("alpha_shift must lie strictly in (0, 1)")
        if isinstance(max_window, bool) or not isinstance(max_window, int) or max_window < 5:
            raise ValueError("max_window must be int >= 5")
        clean_l = tuple(float(x) for x in lambdas)
        if not clean_l or any(abs(x) > 1.0 for x in clean_l):
            raise ValueError("lambdas must be non-empty with |lambda| <= 1.0")
        self.alpha_shift = float(alpha_shift)
        self.threshold = 1.0 / self.alpha_shift
        self.max_window = int(max_window)
        self.lambdas = clean_l
        self.max_margin_scale = max(1.0, float(max_margin_scale))
        self.freeze_reference_after_warmup = bool(freeze_reference_after_warmup)
        self.reference_frozen: bool = False
        self.quarantine_scores: List[float] = []
        self._scores: List[float] = []
        self._wealth_by_lambda: List[float] = [1.0 for _ in clean_l]
        self.shift_detected: bool = False
        self.steps: int = 0

    @property
    def wealth(self) -> float:
        return sum(self._wealth_by_lambda) / len(self._wealth_by_lambda)

    @property
    def margin_scale(self) -> float:
        w = self.wealth
        if w <= 1.0:
            return 1.0
        # Smooth logarithmic inflation capped at max_margin_scale
        ratio = math.log10(max(1.0, w)) / max(1e-6, math.log10(self.threshold))
        return min(self.max_margin_scale, 1.0 + max(0.0, ratio) * (self.max_margin_scale - 1.0))

    def observe(self, score: float) -> Dict[str, Any]:
        s = float(score)
        if not math.isfinite(s):
            self.shift_detected = True
            return {
                "step": self.steps,
                "p_value": 0.0,
                "wealth": self.wealth,
                "threshold": self.threshold,
                "shift_detected": True,
                "margin_scale": self.max_margin_scale,
                "reason": "non_finite_conformity_score",
            }

        # Deterministic rank p-value relative to prior window scores
        n = len(self._scores)
        greater = sum(1 for x in self._scores if x > s)
        equal = sum(1 for x in self._scores if x == s)
        p_val = (greater + 0.5 * (equal + 1.0)) / (n + 1.0)
        p_val = max(1e-12, min(1.0, p_val))

        # Only bet once we have a small baseline calibration window (n >= 5)
        if n >= 5:
            next_w: List[float] = []
            for w_k, lam in zip(self._wealth_by_lambda, self.lambdas):
                factor = 1.0 + lam * (0.5 - p_val)
                val = w_k * factor
                next_w.append(min(val, 1e18) if math.isfinite(val) else 1e18)
            self._wealth_by_lambda = next_w

        if self.freeze_reference_after_warmup and self.reference_frozen:
            self.quarantine_scores.append(s)
            if len(self.quarantine_scores) > self.max_window:
                self.quarantine_scores = self.quarantine_scores[-self.max_window :]
        else:
            self._scores.append(s)
            if len(self._scores) >= self.max_window:
                self._scores = self._scores[-self.max_window :]
                if self.freeze_reference_after_warmup:
                    self.reference_frozen = True
        self.steps += 1

        w_now = self.wealth
        if w_now >= self.threshold:
            self.shift_detected = True

        return {
            "step": self.steps,
            "p_value": round(p_val, 6),
            "wealth": w_now,
            "threshold": self.threshold,
            "shift_detected": self.shift_detected,
            "margin_scale": round(self.margin_scale, 4),
            "reason": "exchangeability_shift_detected" if self.shift_detected else "exchangeable",
        }

    def reset_after_recalibration(self) -> None:
        self._scores.clear()
        self.quarantine_scores.clear()
        self.reference_frozen = False
        self._wealth_by_lambda = [1.0 for _ in self.lambdas]
        self.shift_detected = False
        self.steps = 0


class SplitAnchorConformalMartingale(ConformalShiftMartingale):
    """Contamination-free `ConformalShiftMartingale` that freezes its reference baseline after warmup."""

    def __init__(
        self,
        *,
        alpha_shift: float = 0.01,
        max_window: int = 64,
        lambdas: Sequence[float] = (-0.8, -0.4, 0.4, 0.8),
        max_margin_scale: float = 2.5,
    ) -> None:
        super().__init__(
            alpha_shift=alpha_shift,
            max_window=max_window,
            lambdas=lambdas,
            max_margin_scale=max_margin_scale,
            freeze_reference_after_warmup=True,
        )


__all__ = [
    "ConformalShiftMartingale",
    "SplitAnchorConformalMartingale",
]
