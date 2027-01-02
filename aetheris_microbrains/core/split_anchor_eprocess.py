"""Contamination-Free Split-Anchor Multi-Channel Conformal E-Process (pure stdlib).

Scores live observations against an **immutable** sorted reference bank `R_0` while
buffering incoming samples into a separate probationary quarantine ring `Q_t`. Post-shift
samples NEVER contaminate `R_0`. Convex combinations of orthogonal channel `e`-processes
preserve Ville's anytime-valid inequality `P(exists t: E_t >= 1/alpha) <= alpha` and output
a monotone fixed-point `tube_scale_q16` backed by `#![no_std]` Rust (`0x003E_0001`).

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .native_rt_bridge import (
    eval_convex_eprocess_mixer_py,
    eval_split_anchor_eprocess_step_py,
)

MICRO_WEALTH_ONE = 1_000_000
Q16_ONE = 65_536


def _to_q16_int(val: float) -> int:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError("non_finite_conformity_score")
    scaled = int(round(fv * Q16_ONE))
    return max(-(1 << 62), min((1 << 62), scaled))


class SplitAnchorChannelEProcess:
    """Single-channel split-anchor betting `e`-process with immutable reference bank `R_0`."""

    def __init__(
        self,
        name: str,
        *,
        alpha_shift: float = 0.05,
        min_anchors: int = 8,
        max_anchors: int = 256,
        max_quarantine: int = 256,
        max_tube_scale: float = 2.5,
        anchor_scores: Optional[Sequence[float]] = None,
    ) -> None:
        if not (0.0 < float(alpha_shift) < 1.0):
            raise ValueError("alpha_shift must lie strictly in (0, 1)")
        if min_anchors < 4 or max_anchors < min_anchors or max_anchors > 256:
            raise ValueError("anchors bounds must satisfy 4 <= min_anchors <= max_anchors <= 256")
        if max_tube_scale < 1.0:
            raise ValueError("max_tube_scale must be >= 1.0")
        self.name = str(name or "default")
        self.alpha_shift = float(alpha_shift)
        self.alpha_inv_micro = max(MICRO_WEALTH_ONE + 1, int(round((1.0 / self.alpha_shift) * MICRO_WEALTH_ONE)))
        self.min_anchors = int(min_anchors)
        self.max_anchors = int(max_anchors)
        self.max_quarantine = max(self.min_anchors, int(max_quarantine))
        self.max_tube_scale_q16 = int(round(float(max_tube_scale) * Q16_ONE))

        self._warmup_buf: List[int] = []
        self._anchor_scores_q16: Tuple[int, ...] = ()
        self._anchor_frozen: bool = False
        self._anchor_epoch: int = 0
        self._quarantine_ring: deque = deque(maxlen=self.max_quarantine)
        self._wealth_micro: List[int] = [MICRO_WEALTH_ONE] * 4
        self._mean_wealth_micro: int = MICRO_WEALTH_ONE
        self._peak_quarantine_wealth_micro: int = MICRO_WEALTH_ONE
        self._tube_scale_q16: int = Q16_ONE
        self._shift_detected: bool = False
        self.steps: int = 0

        if anchor_scores is not None:
            self.calibrate_anchors(anchor_scores)

    @property
    def anchor_frozen(self) -> bool:
        return self._anchor_frozen

    @property
    def anchor_epoch(self) -> int:
        return self._anchor_epoch

    @property
    def anchor_scores_q16(self) -> Tuple[int, ...]:
        return self._anchor_scores_q16

    @property
    def mean_wealth_micro(self) -> int:
        return self._mean_wealth_micro

    @property
    def wealth(self) -> float:
        return float(self._mean_wealth_micro) / float(MICRO_WEALTH_ONE)

    @property
    def tube_scale_q16(self) -> int:
        return self._tube_scale_q16

    @property
    def shift_detected(self) -> bool:
        return self._shift_detected

    def calibrate_anchors(self, scores: Sequence[float]) -> None:
        cleaned = sorted(_to_q16_int(x) for x in scores)[: self.max_anchors]
        if len(cleaned) < self.min_anchors:
            raise ValueError(f"need at least {self.min_anchors} anchor scores, got {len(cleaned)}")
        self._anchor_scores_q16 = tuple(cleaned)
        self._anchor_frozen = True
        self._anchor_epoch += 1
        self._warmup_buf.clear()
        self._quarantine_ring.clear()
        self._wealth_micro = [MICRO_WEALTH_ONE] * 4
        self._mean_wealth_micro = MICRO_WEALTH_ONE
        self._peak_quarantine_wealth_micro = MICRO_WEALTH_ONE
        self._tube_scale_q16 = Q16_ONE
        self._shift_detected = False

    def observe(self, score: float, *, use_native: bool = True) -> Dict[str, Any]:
        try:
            sq16 = _to_q16_int(score)
        except ValueError:
            self._shift_detected = True
            self._tube_scale_q16 = self.max_tube_scale_q16
            return {
                "channel": self.name,
                "verdict": 1,
                "anchor_frozen": self._anchor_frozen,
                "anchor_epoch": self._anchor_epoch,
                "p_value_q16": 1,
                "mean_wealth_micro": self._mean_wealth_micro,
                "wealth": self.wealth,
                "tube_scale_q16": self._tube_scale_q16,
                "shift_detected": True,
                "reason": "non_finite_conformity_score",
            }

        if not self._anchor_frozen:
            self._warmup_buf.append(sq16)
            if len(self._warmup_buf) >= self.min_anchors:
                self._anchor_scores_q16 = tuple(sorted(self._warmup_buf))
                self._anchor_frozen = True
                self._anchor_epoch = 1
                self._warmup_buf.clear()
            self.steps += 1
            return {
                "channel": self.name,
                "verdict": 0,
                "anchor_frozen": self._anchor_frozen,
                "anchor_epoch": self._anchor_epoch,
                "p_value_q16": Q16_ONE // 2,
                "mean_wealth_micro": MICRO_WEALTH_ONE,
                "wealth": 1.0,
                "tube_scale_q16": Q16_ONE,
                "shift_detected": False,
                "reason": "calibrating_anchor",
            }

        # IMMUTABLE ANCHOR: incoming sample enters quarantine ring Q_t, NEVER R_0!
        self._quarantine_ring.append(sq16)
        res = eval_split_anchor_eprocess_step_py(
            anchors_sorted=self._anchor_scores_q16,
            score=sq16,
            prev_wealth_micro=self._wealth_micro,
            alpha_inv_micro=self.alpha_inv_micro,
            max_tube_scale_q16=self.max_tube_scale_q16,
            use_native=use_native,
        )
        self._wealth_micro = list(res["next_wealth_micro"])
        self._mean_wealth_micro = int(res["mean_wealth_micro"])
        if self._mean_wealth_micro > self._peak_quarantine_wealth_micro:
            self._peak_quarantine_wealth_micro = self._mean_wealth_micro
        self._tube_scale_q16 = int(res["tube_scale_q16"])
        if res["shift_detected"]:
            self._shift_detected = True
        self.steps += 1
        return {
            "channel": self.name,
            "verdict": int(res["verdict"]),
            "anchor_frozen": True,
            "anchor_epoch": self._anchor_epoch,
            "p_value_q16": int(res["p_value_q16"]),
            "mean_wealth_micro": self._mean_wealth_micro,
            "wealth": self.wealth,
            "tube_scale_q16": self._tube_scale_q16,
            "shift_detected": self._shift_detected,
            "quarantine_count": len(self._quarantine_ring),
            "reason": "exchangeability_shift_detected" if self._shift_detected else "exchangeable",
        }

    def promote_quarantine_epoch(
        self,
        *,
        witness_verified: bool,
        max_allowed_wealth: float = 1.0,
    ) -> Dict[str, Any]:
        """Promote buffered quarantine samples `Q_t` to new epoch `R_{k+1}` only when attested clean."""
        if not witness_verified:
            return {"promoted": False, "reason": "witness_not_verified", "anchor_epoch": self._anchor_epoch}
        if len(self._quarantine_ring) < self.min_anchors:
            return {"promoted": False, "reason": "insufficient_quarantine_samples", "anchor_epoch": self._anchor_epoch}
        max_w_micro = int(round(float(max_allowed_wealth) * MICRO_WEALTH_ONE))
        if self._shift_detected or self._peak_quarantine_wealth_micro > max_w_micro:
            return {"promoted": False, "reason": "quarantine_not_stationary", "anchor_epoch": self._anchor_epoch}
        next_anchors = sorted(list(self._quarantine_ring))[: self.max_anchors]
        self._anchor_scores_q16 = tuple(next_anchors)
        self._anchor_frozen = True
        self._anchor_epoch += 1
        self._quarantine_ring.clear()
        self._wealth_micro = [MICRO_WEALTH_ONE] * 4
        self._mean_wealth_micro = MICRO_WEALTH_ONE
        self._peak_quarantine_wealth_micro = MICRO_WEALTH_ONE
        self._tube_scale_q16 = Q16_ONE
        self._shift_detected = False
        return {"promoted": True, "reason": "epoch_promoted", "anchor_epoch": self._anchor_epoch}


class MultiChannelVilleEProcess:
    """Convex Ville-preserving multi-channel `e`-process mixer (`1..=8` orthogonal channels)."""

    def __init__(
        self,
        channels: Sequence[SplitAnchorChannelEProcess],
        *,
        weights: Optional[Sequence[float]] = None,
        alpha_shift: float = 0.05,
        max_tube_scale: float = 2.5,
    ) -> None:
        if not (1 <= len(channels) <= 8):
            raise ValueError("MultiChannelVilleEProcess requires 1..=8 channels")
        self.channels: List[SplitAnchorChannelEProcess] = list(channels)
        self._by_name: Dict[str, SplitAnchorChannelEProcess] = {c.name: c for c in self.channels}
        n = len(self.channels)
        if weights is None:
            base = Q16_ONE // n
            wq = [base] * n
            wq[0] += Q16_ONE - sum(wq)
        else:
            if len(weights) != n:
                raise ValueError("weights length must match channels length")
            total = sum(float(w) for w in weights)
            if total <= 0.0:
                raise ValueError("weights sum must be > 0")
            wq = [int(round((float(w) / total) * Q16_ONE)) for w in weights]
            wq[0] += Q16_ONE - sum(wq)
        self.weights_q16: List[int] = wq
        self.alpha_shift = float(alpha_shift)
        self.alpha_inv_micro = max(MICRO_WEALTH_ONE + 1, int(round((1.0 / self.alpha_shift) * MICRO_WEALTH_ONE)))
        self.max_tube_scale_q16 = int(round(max(1.0, float(max_tube_scale)) * Q16_ONE))
        self._fused_wealth_micro: int = MICRO_WEALTH_ONE
        self._tube_scale_q16: int = Q16_ONE
        self._shift_detected: bool = False

    @property
    def fused_wealth_micro(self) -> int:
        return self._fused_wealth_micro

    @property
    def tube_scale_q16(self) -> int:
        return self._tube_scale_q16

    @property
    def shift_detected(self) -> bool:
        return self._shift_detected

    def observe(self, scores_by_channel: Dict[str, float], *, use_native: bool = True) -> Dict[str, Any]:
        ch_reports: Dict[str, Dict[str, Any]] = {}
        for ch in self.channels:
            if ch.name in scores_by_channel:
                ch_reports[ch.name] = ch.observe(scores_by_channel[ch.name], use_native=use_native)
        wealth_vec = [ch.mean_wealth_micro for ch in self.channels]
        verdict, fused, scale, shift = eval_convex_eprocess_mixer_py(
            channel_wealth_micro=wealth_vec,
            weights_q16=self.weights_q16,
            alpha_inv_micro=self.alpha_inv_micro,
            max_tube_scale_q16=self.max_tube_scale_q16,
            use_native=use_native,
        )
        self._fused_wealth_micro = int(fused)
        self._tube_scale_q16 = int(scale)
        self._shift_detected = bool(shift or any(c.shift_detected for c in self.channels))
        return {
            "verdict": int(verdict),
            "fused_wealth_micro": self._fused_wealth_micro,
            "fused_e_value": float(self._fused_wealth_micro) / float(MICRO_WEALTH_ONE),
            "tube_scale_q16": self._tube_scale_q16,
            "shift_detected": self._shift_detected,
            "channels": ch_reports,
        }


__all__ = [
    "MICRO_WEALTH_ONE",
    "MultiChannelVilleEProcess",
    "Q16_ONE",
    "SplitAnchorChannelEProcess",
]
