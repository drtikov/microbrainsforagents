"""Anytime-Valid e-Processes, Thresholdout Holdout Vault & TOST Power Gates (pure stdlib).

Zero NumPy, zero SciPy, zero bare ``assert`` statements (``python -O`` safe).
Implements exact-``Decimal`` sequential scientific inference firewalls:

  1. :class:`EValueMartingaleLedger`: Anytime-valid test martingales / ``e``-processes
     ``E_{h,t} = prod_{s=1..t} e_{h,s}`` with Ville's inequality
     ``P_{H_0}(exists t: E_t >= 1/alpha) <= alpha`` (immune to optional stopping
     and continuous sample peeking), Vovk-Wang ``p``-to-``e`` calibrators, and
     arbitrary-dependence ``e``-BH (FDR) / ``e``-Holm (FWER) batch procedures.
  2. :class:`ThresholdoutHoldoutVault`: Unified reusable holdout firewall
     implementing Dwork et al.'s generalization tolerance band (returning only the
     validation estimate + ``WITHIN_BAND`` certificate when
     ``|R_hold - R_val| <= tolerance`` so raw holdout scalars do not leak).
  3. :class:`EquivalenceAndPowerGate`: Two One-Sided Tests (TOST) equivalence
     verification and pre-experiment minimum-detectable-effect (MDE) sample-power
     gating.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]


def _dec(value: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")


class EValueMartingaleLedger:
    """Anytime-valid sequential ``e``-process / test martingale ledger."""

    MAX_WEALTH_CAP = Decimal("1e30")

    def __init__(self, *, alpha_total: NumericLike = "0.05") -> None:
        a_tot = _dec(alpha_total, label="alpha_total")
        if not (Decimal("0") < a_tot < Decimal("1")):
            raise ValueError("alpha_total must lie strictly in (0, 1)")
        self.alpha_total: Decimal = a_tot
        self._wealth: Dict[str, Decimal] = {}
        self._steps: Dict[str, int] = {}
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def compute_subgaussian_e_factor(
        observation: NumericLike,
        *,
        null_mean: NumericLike,
        sigma: NumericLike,
        betting_lambda: NumericLike,
    ) -> Decimal:
        """Valid 1-step sub-Gaussian likelihood-ratio e-variable ``exp(lambda*(X-mu0) - lambda^2*sigma^2/2)``."""
        x = _dec(observation, label="observation")
        mu0 = _dec(null_mean, label="null_mean")
        sig = _dec(sigma, label="sigma")
        lam = _dec(betting_lambda, label="betting_lambda")
        if sig <= Decimal("0"):
            raise ValueError("sigma must be > 0")
        exponent = float(lam * (x - mu0) - (lam * lam * sig * sig) / Decimal("2"))
        exponent = max(-60.0, min(60.0, exponent))
        return Decimal(str(math.exp(exponent)))

    @staticmethod
    def compute_binomial_e_factor(
        successes: int,
        trials: int,
        *,
        null_p: NumericLike,
        alt_p: NumericLike,
    ) -> Decimal:
        """Exact likelihood-ratio e-variable ``(p1/p0)^k * ((1-p1)/(1-p0))^(n-k)`` for Bernoulli/Binomial batches."""
        if isinstance(successes, bool) or isinstance(trials, bool) or not isinstance(successes, int) or not isinstance(trials, int):
            raise ValueError("successes and trials must be integers")
        if trials < 1 or successes < 0 or successes > trials:
            raise ValueError("invalid binomial counts")
        p0 = _dec(null_p, label="null_p")
        p1 = _dec(alt_p, label="alt_p")
        if not (Decimal("0") < p0 < Decimal("1")) or not (Decimal("0") < p1 < Decimal("1")):
            raise ValueError("null_p and alt_p must lie strictly in (0, 1)")
        term1 = (p1 / p0) ** successes
        term2 = ((Decimal("1") - p1) / (Decimal("1") - p0)) ** (trials - successes)
        return term1 * term2

    @staticmethod
    def calibrate_p_to_e(p_value: NumericLike, *, kappa: NumericLike = "0.5") -> Decimal:
        """Vovk-Wang admissible ``p``-to-``e`` calibrator ``e(p) = kappa * p^(kappa - 1)`` for ``kappa in (0, 1)``."""
        pv = _dec(p_value, label="p_value")
        kp = _dec(kappa, label="kappa")
        if not (Decimal("0") <= pv <= Decimal("1")):
            raise ValueError("p_value must lie in [0, 1]")
        if not (Decimal("0") < kp < Decimal("1")):
            raise ValueError("kappa must lie strictly in (0, 1)")
        if pv == Decimal("0"):
            return EValueMartingaleLedger.MAX_WEALTH_CAP
        val = float(kp) * (float(pv) ** (float(kp) - 1.0))
        if not math.isfinite(val):
            return EValueMartingaleLedger.MAX_WEALTH_CAP
        return min(EValueMartingaleLedger.MAX_WEALTH_CAP, Decimal(str(val)))

    def update_and_test(
        self,
        hypothesis_id: str,
        e_factor: NumericLike,
        *,
        alpha_hypothesis: Optional[NumericLike] = None,
    ) -> Dict[str, Any]:
        """Multiply martingale wealth ``E_t = E_{t-1} * e_t`` and test Ville threshold ``E_t >= 1/alpha``."""
        hid = str(hypothesis_id or "").strip()
        if not hid:
            raise ValueError("hypothesis_id must be non-empty string")
        ef = _dec(e_factor, label="e_factor")
        if ef < Decimal("0"):
            raise ValueError("e_factor must be non-negative")
        alpha_eff = _dec(alpha_hypothesis, label="alpha_hypothesis") if alpha_hypothesis is not None else self.alpha_total
        if not (Decimal("0") < alpha_eff < Decimal("1")):
            raise ValueError("alpha_hypothesis must lie strictly in (0, 1)")

        prev_w = self._wealth.get(hid, Decimal("1"))
        new_w = min(self.MAX_WEALTH_CAP, prev_w * ef)
        step_no = self._steps.get(hid, 0) + 1
        self._wealth[hid] = new_w
        self._steps[hid] = step_no

        ville_threshold = Decimal("1") / alpha_eff
        rejected_null = (new_w * alpha_eff) >= Decimal("1")
        entry = {
            "hypothesis_id": hid,
            "step": step_no,
            "e_factor": str(ef),
            "e_wealth": str(new_w),
            "alpha": str(alpha_eff),
            "ville_threshold": str(ville_threshold),
            "significant": rejected_null,
        }
        self.history.append(entry)
        return {
            "ok": rejected_null,
            "decision": "allow" if rejected_null else "deny",
            "reason": (
                "anytime_e_process_significant"
                if rejected_null
                else "anytime_e_process_below_ville_threshold"
            ),
            "significant": rejected_null,
            "e_wealth": str(new_w),
            "ville_threshold": str(ville_threshold),
            "step": step_no,
        }

    @staticmethod
    def evaluate_ebh_batch(
        e_values_by_hypothesis: Mapping[str, NumericLike],
        *,
        alpha_total: NumericLike = "0.05",
    ) -> Dict[str, Any]:
        """Wang & Ramdas ``e``-BH procedure controlling FDR <= alpha under arbitrary dependence."""
        if not isinstance(e_values_by_hypothesis, Mapping) or not e_values_by_hypothesis:
            raise ValueError("e_values_by_hypothesis must be non-empty mapping")
        alpha = _dec(alpha_total, label="alpha_total")
        if not (Decimal("0") < alpha < Decimal("1")):
            raise ValueError("alpha_total must lie strictly in (0, 1)")

        items: List[Tuple[str, Decimal]] = []
        for hid, ev in e_values_by_hypothesis.items():
            d_ev = _dec(ev, label=f"e[{hid!r}]")
            if d_ev < Decimal("0"):
                raise ValueError(f"e-value for {hid!r} must be non-negative")
            items.append((str(hid), d_ev))
        # Sort descending by e-value, tie-breaking deterministically by hypothesis_id
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        m = len(items)
        k_star = 0
        for rank, (_hid, ev) in enumerate(items, 1):
            # Condition: (rank * e_(rank)) / m >= 1 / alpha  <=>  rank * e_(rank) * alpha >= m
            if Decimal(rank) * ev * alpha >= Decimal(m):
                k_star = rank

        rejected = [hid for hid, _ in items[:k_star]]
        retained = [hid for hid, _ in items[k_star:]]
        return {
            "alpha_total": str(alpha),
            "hypothesis_count": m,
            "rejected_hypotheses": rejected,
            "retained_hypotheses": retained,
            "k_star": k_star,
        }

    @staticmethod
    def evaluate_eholm_batch(
        e_values_by_hypothesis: Mapping[str, NumericLike],
        *,
        alpha_total: NumericLike = "0.05",
    ) -> Dict[str, Any]:
        """Step-down ``e``-Holm procedure controlling FWER <= alpha under arbitrary dependence."""
        if not isinstance(e_values_by_hypothesis, Mapping) or not e_values_by_hypothesis:
            raise ValueError("e_values_by_hypothesis must be non-empty mapping")
        alpha = _dec(alpha_total, label="alpha_total")
        if not (Decimal("0") < alpha < Decimal("1")):
            raise ValueError("alpha_total must lie strictly in (0, 1)")

        items = sorted(
            ((str(hid), _dec(ev, label=f"e[{hid!r}]")) for hid, ev in e_values_by_hypothesis.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        m = len(items)
        rejected: List[str] = []
        retained: List[str] = []
        stopped = False
        for rank, (hid, ev) in enumerate(items, 1):
            if ev < Decimal("0"):
                raise ValueError(f"e-value for {hid!r} must be non-negative")
            # Condition: e_(rank) >= (m - rank + 1) / alpha  <=>  e_(rank) * alpha >= (m - rank + 1)
            is_rej = (not stopped) and (ev * alpha >= Decimal(m - rank + 1))
            if is_rej:
                rejected.append(hid)
            else:
                stopped = True
                retained.append(hid)
        return {
            "alpha_total": str(alpha),
            "hypothesis_count": m,
            "rejected_hypotheses": rejected,
            "retained_hypotheses": retained,
        }

    def export_state(self) -> Dict[str, Any]:
        return {
            "alpha_total": str(self.alpha_total),
            "wealth": {k: str(v) for k, v in self._wealth.items()},
            "steps": dict(self._steps),
            "history": list(self.history),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        if "wealth" in state and isinstance(state["wealth"], Mapping):
            self._wealth = {str(k): _dec(v, label="wealth") for k, v in state["wealth"].items()}
        if "steps" in state and isinstance(state["steps"], Mapping):
            self._steps = {str(k): int(v) for k, v in state["steps"].items()}
        if "history" in state and isinstance(state["history"], list):
            self.history = list(state["history"])


class ThresholdoutHoldoutVault:
    """Reusable Holdout (`Thresholdout`) suppressing raw holdout scalar leakage."""

    def __init__(
        self,
        *,
        max_budget: int = 5,
        gap_breach_cost: int = 3,
        default_tolerance: NumericLike = "0.02",
    ) -> None:
        if isinstance(max_budget, bool) or not isinstance(max_budget, int) or max_budget < 1:
            raise ValueError("max_budget must be int >= 1")
        if isinstance(gap_breach_cost, bool) or not isinstance(gap_breach_cost, int) or gap_breach_cost < 1:
            raise ValueError("gap_breach_cost must be int >= 1")
        tol = _dec(default_tolerance, label="default_tolerance")
        if tol < Decimal("0"):
            raise ValueError("default_tolerance must be >= 0")
        self.max_budget = max_budget
        self.gap_breach_cost = gap_breach_cost
        self.default_tolerance = tol
        self.budget_used: int = 0
        self.queries_used: int = 0
        self._split_to_model_digest: Dict[str, str] = {}
        self.contaminated: bool = False

    def evaluate_holdout(
        self,
        *,
        split_id: str,
        model_config_digest: str,
        val_metric: NumericLike,
        holdout_metric: NumericLike,
        tolerance: Optional[NumericLike] = None,
        direction: str = "lower",
        discretized_quantum: Optional[NumericLike] = None,
    ) -> Dict[str, Any]:
        sid = str(split_id or "default_holdout").strip()
        md = str(model_config_digest or "").strip()
        if not md:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "missing_model_config_digest_for_holdout",
            }
        prev = self._split_to_model_digest.get(sid)
        if prev is not None and prev != md:
            self.contaminated = True
            return {
                "ok": False,
                "decision": "deny",
                "reason": "adaptive_holdout_conditioning_blocked",
                "split_id": sid,
            }
        if self.budget_used >= self.max_budget:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"thresholdout_budget_exhausted:{self.budget_used}>={self.max_budget}",
            }

        v_m = _dec(val_metric, label="val_metric")
        h_m = _dec(holdout_metric, label="holdout_metric")
        tol = _dec(tolerance, label="tolerance") if tolerance is not None else self.default_tolerance
        if tol < Decimal("0"):
            raise ValueError("tolerance must be >= 0")

        self._split_to_model_digest[sid] = md
        self.queries_used += 1
        gap = abs(h_m - v_m)
        within_band = gap <= tol

        if within_band:
            self.budget_used += 1
            reported = v_m
            if discretized_quantum is not None:
                q = _dec(discretized_quantum, label="discretized_quantum")
                if q <= Decimal("0"):
                    raise ValueError("discretized_quantum must be > 0")
                reported = (h_m / q).quantize(Decimal("1")) * q
            return {
                "ok": True,
                "decision": "allow",
                "status": "WITHIN_BAND",
                "reason": "thresholdout_within_generalization_band",
                "reported_metric": str(reported),
                "raw_holdout_suppressed": discretized_quantum is None,
                "budget_used": self.budget_used,
                "max_budget": self.max_budget,
            }

        # Out-of-band generalization gap consumes accelerated information budget
        self.budget_used = min(self.max_budget, self.budget_used + self.gap_breach_cost)
        dir_norm = str(direction or "lower").strip().lower()
        degraded = (h_m > v_m) if dir_norm == "lower" else ((h_m < v_m) if dir_norm == "higher" else True)
        return {
            "ok": not degraded,
            "decision": "deny" if degraded else "allow",
            "status": "GENERALIZATION_GAP_EXCEEDED",
            "reason": (
                "thresholdout_overfitting_degradation_detected"
                if degraded
                else "thresholdout_positive_generalization_shift"
            ),
            "reported_metric": str(v_m),
            "raw_holdout_suppressed": True,
            "budget_used": self.budget_used,
            "max_budget": self.max_budget,
        }

    def export_state(self) -> Dict[str, Any]:
        return {
            "max_budget": self.max_budget,
            "budget_used": self.budget_used,
            "queries_used": self.queries_used,
            "split_to_model_digest": dict(self._split_to_model_digest),
            "contaminated": self.contaminated,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        if "budget_used" in state:
            self.budget_used = int(state["budget_used"])
        if "queries_used" in state:
            self.queries_used = int(state["queries_used"])
        if "split_to_model_digest" in state and isinstance(state["split_to_model_digest"], Mapping):
            self._split_to_model_digest = {str(k): str(v) for k, v in state["split_to_model_digest"].items()}
        if "contaminated" in state:
            self.contaminated = bool(state["contaminated"])


class EquivalenceAndPowerGate:
    """Two One-Sided Tests (TOST) equivalence & pre-study MDE sample-power verifier."""

    @staticmethod
    def verify_tost_equivalence(
        *,
        ci_low: NumericLike,
        ci_high: NumericLike,
        equivalence_margin: NumericLike,
    ) -> Dict[str, Any]:
        """Require the full (1 - 2*alpha) CI to lie strictly inside (-margin, +margin)."""
        lo = _dec(ci_low, label="ci_low")
        hi = _dec(ci_high, label="ci_high")
        margin = _dec(equivalence_margin, label="equivalence_margin")
        if lo > hi:
            raise ValueError("ci_low must be <= ci_high")
        if margin <= Decimal("0"):
            raise ValueError("equivalence_margin must be > 0")
        ok = (-margin < lo) and (hi < margin)
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": (
                "tost_equivalence_established"
                if ok
                else f"tost_equivalence_unproven:ci=[{lo},{hi}]_vs_margin={margin}"
            ),
            "ci_low": str(lo),
            "ci_high": str(hi),
            "equivalence_margin": str(margin),
        }

    @staticmethod
    def verify_minimum_sample_power(
        *,
        n_per_arm: int,
        sigma: NumericLike,
        mde: NumericLike,
        z_alpha: NumericLike = "1.959964",
        z_beta: NumericLike = "0.841621",
    ) -> Dict[str, Any]:
        """Two-arm minimum sample size gate ``n >= 2 * ((z_alpha + z_beta) * sigma / mde)^2``."""
        if isinstance(n_per_arm, bool) or not isinstance(n_per_arm, int) or n_per_arm < 1:
            raise ValueError("n_per_arm must be int >= 1")
        sig = _dec(sigma, label="sigma")
        delta = _dec(mde, label="mde")
        za = _dec(z_alpha, label="z_alpha")
        zb = _dec(z_beta, label="z_beta")
        if sig <= Decimal("0") or delta <= Decimal("0") or za <= Decimal("0") or zb < Decimal("0"):
            raise ValueError("sigma, mde, and z_alpha must be > 0")
        req_exact = Decimal("2") * (((za + zb) * sig) / delta) ** 2
        req_n = max(2, int(math.ceil(float(req_exact))))
        ok = n_per_arm >= req_n
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": (
                "sample_size_adequately_powered"
                if ok
                else f"underpowered_experiment_design:n={n_per_arm}<required={req_n}"
            ),
            "n_per_arm": n_per_arm,
            "required_n_per_arm": req_n,
        }


__all__ = [
    "EValueMartingaleLedger",
    "EquivalenceAndPowerGate",
    "ThresholdoutHoldoutVault",
]
