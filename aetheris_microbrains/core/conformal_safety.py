"""Adaptive conformal primitives for runtime safety decisions.

Three composable pieces:

* :class:`AdaptiveConformalThreshold` - adaptive conformal inference (ACI):
  ``q_{t+1} = q_t + gamma * (1[error_t > q_t] - alpha)`` (Gibbs & Candes):
  a miss widens the threshold, coverage shrinks it.  The long-run miscoverage
  guarantee is established for a fixed step size; this module optionally
  boosts ``gamma`` on detected drift, which is an engineering heuristic and
  carries no such guarantee.
* :class:`AdaptiveConformalSafetyFilter` - an ACoFi-style switch between a
  nominal action and a safe action based on the *lower/upper* predicted safety
  score, updating its threshold from observed errors.
* :class:`TrustedInferenceRegion` - calibrates the region where a learned
  inference module is reliable and certifies safety only inside it using an
  exact binomial upper bound (JIST-style verification).
* :class:`ConformalPerceptionCalibrator` - turns perception errors (detector or
  scene-completion distance error) into a distribution-free bound used to
  inflate ESDF clearance conservatively.

All methods are NumPy/stdlib only and deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


def split_quantile(scores: Sequence[float], alpha: float) -> float:
    """Return the finite-sample order statistic, capped at the sample maximum.

    A capped rank alone cannot establish coverage for undersized samples.
    Callers track sample sufficiency and provenance separately.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not len(scores) or not all(math.isfinite(x) and x >= 0 for x in scores):
        raise ValueError("expected non-empty, finite nonnegative scores")
    rank = min(len(scores), math.ceil((len(scores) + 1) * (1 - alpha)))
    return float(sorted(scores)[rank - 1])


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

@dataclass
class PageHinkleyDriftDetector:
    """CUSUM/Page-Hinkley mean-shift detector on nonconformity scores.

    Non-finite scores are treated as a large error (fail-closed).
    """

    delta: float = 0.005
    threshold: float = 5.0
    _n: int = 0
    _mean: float = 0.0
    _sum: float = 0.0
    _min_sum: float = 0.0
    _max_seen: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.delta) and self.delta >= 0.0):
            raise ValueError("delta must be finite and non-negative")
        if not (math.isfinite(self.threshold) and self.threshold > 0.0):
            raise ValueError("threshold must be finite and positive")

    def update(self, value: float) -> bool:
        v = float(value)
        if math.isfinite(v):
            self._max_seen = max(self._max_seen, v)
        else:
            # Scale-relative sentinel: a non-finite score is treated as larger
            # than anything observed so far, instead of the scale-dependent 1.0.
            v = 2.0 * max(self._max_seen, 1.0)
        self._n += 1
        self._mean += (v - self._mean) / self._n
        self._sum += v - self._mean - self.delta
        self._min_sum = min(self._min_sum, self._sum)
        return (self._sum - self._min_sum) > self.threshold

    def reset(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._sum = 0.0
        self._min_sum = 0.0
        self._max_seen = 0.0


@dataclass
class KSWindowMonitor:
    """Two-sample Kolmogorov-Smirnov monitor against a frozen reference window."""

    reference: Sequence[float] = ()
    window: int = 100
    threshold: float = 0.2
    _reference_sorted: List[float] = field(default_factory=list)
    _current: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if int(self.window) < 5:
            raise ValueError("window must be >= 5")
        if not (math.isfinite(self.threshold) and 0.0 < self.threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        if self.reference:
            self.set_reference(self.reference)

    def set_reference(self, values: Sequence[float]) -> None:
        ref = sorted(float(v) for v in values if math.isfinite(float(v)))
        if not ref:
            raise ValueError("reference window must contain finite values")
        self._reference_sorted = ref
        self._current = []

    @staticmethod
    def _ks(a: Sequence[float], b: Sequence[float]) -> float:
        """Two-sample Kolmogorov-Smirnov statistic for sorted samples.

        Ties are consumed from *both* samples at once, otherwise identical
        samples with repeated values would produce a spurious statistic near 1.
        An empty sample is treated as maximally distant (fail-closed for
        drift), except when both are empty.
        """
        na, nb = len(a), len(b)
        if na == 0 and nb == 0:
            return 0.0
        if na == 0 or nb == 0:
            return 1.0
        i = j = 0
        stat = 0.0
        while i < na and j < nb:
            if a[i] < b[j]:
                i += 1
            elif a[i] > b[j]:
                j += 1
            else:
                value = a[i]
                while i < na and a[i] == value:
                    i += 1
                while j < nb and b[j] == value:
                    j += 1
            stat = max(stat, abs(i / na - j / nb))
        return max(stat, abs(i / na - j / nb))

    def update(self, value: float) -> bool:
        if not self._reference_sorted:
            return False
        v = float(value)
        if not math.isfinite(v):
            v = self._reference_sorted[-1] + 1.0
        self._current.append(v)
        if len(self._current) > int(self.window):
            del self._current[0]
        # Compare only full windows: a partially filled window has a different
        # empirical CDF and would report spurious drift.
        if len(self._current) < int(self.window):
            return False
        return self._ks(self._reference_sorted, sorted(self._current)) > self.threshold


# ---------------------------------------------------------------------------
# Adaptive conformal inference
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveConformalThreshold:
    """ACI threshold with miscoverage tracking.

    The drift-triggered ``gamma`` boost is an engineering heuristic: standard
    ACI long-run miscoverage guarantees are derived for a fixed step size and
    do not automatically carry over to a time-varying one.  Boosting ``gamma``
    accelerates adaptation in *both* directions - a miss widens the threshold
    faster, but a covered sample also shrinks it faster - so the variant is not
    monotone-conservative.  No guarantee is claimed; its statistical properties
    require separate analysis and controlled-shift experiments.
    """

    alpha: float = 0.1
    gamma: float = 0.01
    q: float = 0.5
    window: int = 500
    drift_detector: Optional[Any] = None
    drift_gamma_scale: float = 4.0
    drift_events: int = 0
    _misses: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not math.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError("gamma must be a finite positive number")
        if not math.isfinite(self.q) or self.q < 0.0:
            raise ValueError("initial q must be a finite non-negative number")
        if int(self.window) < 1:
            raise ValueError("window must be >= 1")
        if not math.isfinite(self.drift_gamma_scale) or self.drift_gamma_scale < 1.0:
            raise ValueError("drift_gamma_scale must be finite and >= 1")

    def update(self, error: float) -> float:
        """Observe one nonconformity value and return the next threshold."""
        if not math.isfinite(float(error)):
            # Non-finite errors are treated as misses (fail-closed).
            miss = 1
        else:
            miss = 1 if float(error) > self.q else 0
        drifted = bool(self.drift_detector.update(error)) if self.drift_detector is not None else False
        if drifted:
            self.drift_events += 1
        # React faster to a detected shift: widen the threshold aggressively so
        # the next decisions are conservative.
        gamma = self.gamma * (self.drift_gamma_scale if drifted else 1.0)
        self.q = max(0.0, self.q + gamma * (miss - self.alpha))
        self._misses.append(miss)
        if len(self._misses) > self.window:
            del self._misses[0]
        return self.q

    def covers(self, error: float) -> bool:
        return math.isfinite(float(error)) and float(error) <= self.q

    @property
    def empirical_coverage(self) -> Optional[float]:
        if not self._misses:
            return None
        return 1.0 - sum(self._misses) / len(self._misses)


@dataclass(frozen=True)
class SwitchDecision:
    action: str  # "nominal" | "safe" | "human"
    reason: str
    score_lower: float
    score_upper: float
    threshold: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "action": self.action,
            "reason": self.reason,
            "score_lower": round(self.score_lower, 6),
            "score_upper": round(self.score_upper, 6),
            "threshold": round(self.threshold, 6),
        }


class AdaptiveConformalSafetyFilter:
    """Switch to the safe action whenever the nominal score might be below threshold."""

    def __init__(self, aci: Optional[AdaptiveConformalThreshold] = None):
        self.aci = aci or AdaptiveConformalThreshold()

    def decide(
        self,
        score_lower: float,
        score_upper: float,
        *,
        safe_action_available: bool = True,
    ) -> SwitchDecision:
        if not (math.isfinite(score_lower) and math.isfinite(score_upper)):
            return SwitchDecision("human" if not safe_action_available else "safe", "non_finite_score",
                                   float(score_lower), float(score_upper), self.aci.q)
        if score_lower > score_upper:
            score_lower, score_upper = score_upper, score_lower
        q = self.aci.q
        if score_lower >= q:
            return SwitchDecision("nominal", "score_lower_above_threshold", score_lower, score_upper, q)
        if not safe_action_available:
            return SwitchDecision("human", "no_safe_action_available", score_lower, score_upper, q)
        reason = "score_upper_below_threshold" if score_upper < q else "ambiguous_switch_to_safe"
        return SwitchDecision("safe", reason, score_lower, score_upper, q)

    def observe(self, nonconformity: float) -> float:
        """Feed an explicit nonconformity score into the ACI update.

        The score must be the raw error (e.g. ``|predicted - actual|`` or a
        safety-value shortfall), not a value already clipped by ``q``: clipping
        would make a miss impossible and let the threshold decay to zero.
        """
        return self.aci.update(float(nonconformity))

    def drift_margin_scale(self) -> float:
        """CBF margin scale: 1.0 without drift, shrinking with each drift event."""
        return 1.0 / (1.0 + float(getattr(self.aci, "drift_events", 0)))

    def drift_induced_stop(self, max_events: int = 10) -> bool:
        return int(getattr(self.aci, "drift_events", 0)) >= int(max_events)

    def drift_stop_certificate(self, *, robot: str = "") -> Dict[str, object]:
        """Machine-readable recommendation after drift (never a certification)."""
        events = int(getattr(self.aci, "drift_events", 0))
        return {
            "event": "drift_induced_stop" if self.drift_induced_stop() else "drift_observed",
            "robot": robot,
            "drift_events": events,
            "margin_scale": round(self.drift_margin_scale(), 6),
            "threshold": round(self.aci.q, 6),
            "empirical_coverage": None if self.aci.empirical_coverage is None else round(self.aci.empirical_coverage, 6),
            "recommended_mode": "validated_hold" if self.drift_induced_stop() else "tighten_margins",
        }


# ---------------------------------------------------------------------------
# Risk control and anytime-valid monitoring
# ---------------------------------------------------------------------------

@dataclass
class ConformalRiskController:
    """Distribution-free risk control (Learn-then-Test) for a monotone loss.

    For a threshold ``lambda`` the loss ``L_lambda(score)`` must be
    non-increasing in ``lambda`` and bounded in ``[0, 1]``.  The controller
    picks the smallest ``lambda`` whose ``(1 - delta)`` upper confidence bound
    on the risk is at most ``alpha``.  Binary losses use the exact
    Clopper-Pearson bound; general bounded losses use Hoeffding's inequality.
    """

    alpha: float = 0.05
    delta: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not 0.0 < self.delta < 1.0:
            raise ValueError("delta must be in (0, 1)")

    @staticmethod
    def _loss(score: float, lam: float, loss_fn: Optional[Callable[[float, float], float]]) -> float:
        if loss_fn is None:
            if not math.isfinite(score):
                return 1.0
            return 1.0 if score > lam else 0.0
        value = float(loss_fn(score, lam))
        if not math.isfinite(value):
            return 1.0
        return min(1.0, max(0.0, value))

    def calibrate(
        self,
        scores: Sequence[float],
        lambda_grid: Sequence[float],
        loss_fn: Optional[Callable[[float, float], float]] = None,
    ) -> Dict[str, Any]:
        """Return the certified threshold (or ``None``) plus the risk curve."""
        if not scores:
            raise ValueError("scores must be non-empty")
        grid = sorted(float(lam) for lam in lambda_grid)
        if not grid:
            raise ValueError("lambda_grid must be non-empty")
        if any(not math.isfinite(lam) for lam in grid):
            raise ValueError("lambda_grid must be finite")
        n = len(scores)
        curve: List[Dict[str, float]] = []
        chosen: Optional[float] = None
        for lam in grid:
            losses = [self._loss(float(s), lam, loss_fn) for s in scores]
            risk = sum(losses) / n
            if loss_fn is None:
                failures = sum(1 for value in losses if value >= 0.5)
                upper = binomial_upper_failure_bound(failures, n, 1.0 - self.delta)
            else:
                upper = min(1.0, risk + math.sqrt(math.log(1.0 / self.delta) / (2.0 * n)))
            curve.append({"lambda": lam, "risk_hat": round(risk, 8), "risk_upper": round(upper, 8)})
            if chosen is None and upper <= self.alpha:
                chosen = lam
        risks = [entry["risk_hat"] for entry in curve]
        monotone = all(risks[i] >= risks[i + 1] for i in range(len(risks) - 1))
        return {
            "lambda": chosen,
            "certified": chosen is not None,
            "alpha": self.alpha,
            "delta": self.delta,
            "n": n,
            "monotone_loss": monotone,
            "curve": curve,
        }


@dataclass
class BettingEProcess:
    """Anytime-valid calibration monitor via e-values (Ville's inequality).

    Tests ``H0: E[X] <= mu0`` for bounded observations ``X in [0, 1]`` against an
    upward shift.  The wealth process ``prod_t (1 + lam (X_t - mu0))`` is a
    non-negative supermartingale under ``H0``, so ``P(sup_t wealth_t >= 1/alpha)
    <= alpha`` holds under optional stopping - unlike a fixed-window KS test,
    you may look at it after every tick without inflating false alarms.

    Non-finite observations are treated as ``1.0`` (fail-closed).
    """

    mu0: float = 0.1
    alpha: float = 0.05
    lam: Optional[float] = None
    _log_wealth: float = 0.0
    _max_log_wealth: float = 0.0
    _n: int = 0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu0) and 0.0 <= self.mu0 < 1.0):
            raise ValueError("mu0 must be in [0, 1)")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.lam is None:
            # Keep the betting factor strictly positive for x in [0, 1].
            self.lam = 0.5 / max(self.mu0, 0.5)
        if not (math.isfinite(self.lam) and 0.0 < self.lam < (1.0 / self.mu0 if self.mu0 > 0 else math.inf)):
            raise ValueError("lam must be in (0, 1/mu0)")

    @property
    def wealth(self) -> float:
        return math.exp(self._log_wealth)

    def update(self, value: float) -> bool:
        """Observe one value; return True when the null is rejected (drift)."""
        x = float(value)
        if not math.isfinite(x):
            x = 1.0
        x = min(1.0, max(0.0, x))
        factor = 1.0 + float(self.lam) * (x - self.mu0)
        if factor <= 1e-12:  # cannot happen with the validated lam, fail closed anyway
            factor = 1e-12
        self._log_wealth += math.log(factor)
        self._max_log_wealth = max(self._max_log_wealth, self._log_wealth)
        self._n += 1
        return self._max_log_wealth >= math.log(1.0 / self.alpha)

    def reset(self) -> None:
        self._log_wealth = 0.0
        self._max_log_wealth = 0.0
        self._n = 0


# ---------------------------------------------------------------------------
# Cost-aware deferral
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeferralCosts:
    """Relative costs of the three outcomes (must be finite and non-negative)."""

    allow_unsafe: float = 100.0
    deny_safe: float = 1.0
    ask: float = 5.0

    def __post_init__(self) -> None:
        for name in ("allow_unsafe", "deny_safe", "ask"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class DeferralDecision:
    action: str  # "allow" | "deny" | "ask"
    expected_cost: float
    alternatives: Dict[str, float]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "expected_cost": round(self.expected_cost, 6),
            "alternatives": {k: round(v, 6) for k, v in self.alternatives.items()},
            "reason": self.reason,
        }


class CostAwareDeferralGate:
    """Choose allow/deny/ask by expected cost under a conformal guarantee.

    ``p_unsafe`` must be a calibrated probability.  When ``prediction_set`` is
    supplied it is authoritative if it is a singleton: a conformal set
    ``{"safe"}`` allows and ``{"unsafe"}`` denies.  Any invalid or unverified
    input defers to a human instead of allowing.
    """

    def __init__(self, alpha: float = 0.1, costs: Optional[DeferralCosts] = None):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.costs = costs or DeferralCosts()

    def decide(
        self,
        p_unsafe: float,
        *,
        prediction_set: Optional[Sequence[str]] = None,
        conformal_valid: bool = True,
    ) -> DeferralDecision:
        try:
            p = float(p_unsafe)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("p_unsafe must be numeric") from None
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("p_unsafe must be finite and in [0, 1]")
        if not conformal_valid:
            return DeferralDecision("ask", self.costs.ask, {}, "conformal_guarantee_invalid")
        if prediction_set is not None:
            labels = {str(label).strip().lower() for label in prediction_set}
            if labels == {"safe"}:
                return DeferralDecision("allow", 0.0, {}, "singleton_conformal_set_safe")
            if labels == {"unsafe"}:
                return DeferralDecision("deny", 0.0, {}, "singleton_conformal_set_unsafe")
        alternatives = {
            "allow": p * self.costs.allow_unsafe,
            "deny": (1.0 - p) * self.costs.deny_safe,
            "ask": self.costs.ask,
        }
        action = min(alternatives, key=lambda key: (alternatives[key], key))
        return DeferralDecision(action, alternatives[action], alternatives, "min_expected_cost")


# ---------------------------------------------------------------------------
# Trusted inference region + exact certification
# ---------------------------------------------------------------------------

def _binomial_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    return sum(math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(0, k + 1))


def binomial_upper_failure_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact (Clopper-Pearson) upper bound on a failure probability.

    Returns the largest ``p`` such that ``P(K <= k | n, p) >= 1 - confidence``.
    With zero failures this is the familiar ``1 - (1 - confidence)**(1/n)``
    bound.
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    beta = 1.0 - float(confidence)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(k, n, mid) >= beta:
            lo = mid
        else:
            hi = mid
    return lo


class TrustedInferenceRegion:
    """Calibrate where a learned inference module is reliable, then certify inside it."""

    def __init__(self, alpha: float = 0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.threshold: Optional[float] = None
        self._scores: List[float] = []

    def calibrate(self, quality_scores: Sequence[float]) -> float:
        """Lower ``alpha`` empirical quantile of quality scores on correct inferences."""
        scores = sorted(float(s) for s in quality_scores if math.isfinite(float(s)))
        if not scores:
            raise ValueError("calibration scores must be non-empty and finite")
        self._scores = scores
        idx = max(0, int(math.floor(self.alpha * len(scores))))
        self.threshold = scores[idx]
        return self.threshold

    def is_trusted(self, quality: float) -> bool:
        if self.threshold is None:
            raise RuntimeError("calibrate() first")
        return math.isfinite(float(quality)) and float(quality) >= self.threshold

    def certify(
        self,
        sampled_safety: Sequence[float],
        trusted: Sequence[bool],
        *,
        confidence: float = 0.95,
    ) -> Dict[str, object]:
        """JIST-style safety certificate over samples drawn from the trusted region.

        This is a statistical upper bound on the failure rate, valid under the
        exchangeability / i.i.d. sampling assumptions behind conformal
        prediction.  It is not a guarantee for future observations under
        arbitrary distribution shift; combine it with a runtime monitor.
        """
        if len(sampled_safety) != len(trusted):
            raise ValueError("sampled_safety and trusted must have equal length")
        values = [(float(v), bool(t)) for v, t in zip(sampled_safety, trusted) if t]
        n = len(values)
        # Non-finite safety values are invalid observations, never successes:
        # they count as failures (fail closed).
        non_finite = sum(1 for v, _ in values if not math.isfinite(v))
        failures = sum(1 for v, _ in values if not math.isfinite(v) or v < 0.0)
        bound = binomial_upper_failure_bound(failures, n, confidence)
        return {
            "n_trusted_samples": n,
            "failures": failures,
            "non_finite_samples": non_finite,
            "failure_rate_upper_bound": round(bound, 6),
            "safety_coverage_lower_bound": round(1.0 - bound, 6),
            "confidence": float(confidence),
            "trusted_threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# Perception calibration
# ---------------------------------------------------------------------------

class ConformalPerceptionCalibrator:
    """Distribution-free bound on perception error (distance / IoU shortfall)."""

    def __init__(self, alpha: float = 0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.q: Optional[float] = None
        self._scores: List[float] = []

    def calibrate(self, errors: Sequence[float]) -> float:
        self.q = None
        self._scores = []
        scores = [float(e) for e in errors]
        self.q = split_quantile(scores, self.alpha)
        self._scores = sorted(scores)
        return self.q

    def error_bound(self) -> float:
        if self.q is None:
            raise RuntimeError("calibrate() first")
        return float(self.q)

    def inflate_distance(self, measured_distance: float) -> float:
        """Conservative clearance: subtract the calibrated perception error."""
        return float(measured_distance) - self.error_bound()

    def is_clear(self, measured_distance: float, min_clearance: float = 0.0) -> bool:
        return self.inflate_distance(measured_distance) > float(min_clearance)
