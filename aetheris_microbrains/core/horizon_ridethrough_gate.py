"""Certified Time-to-Boundary Ride-Through & Coupled Asymmetric Regret Gate (pure stdlib).

Extends static point-in-time limits with:
  1. :class:`ForwardEnvelopeRideThrough`: Worst-case Time-to-Boundary vs. response
     lead time for linear-rate or first-order dissipative thermal/pressure/wear
     dynamics, plus irreversible degradation monotonicity checks.
  2. :class:`CoupledSetupRegretEvaluator`: Exact ``Decimal`` multi-unit maintenance
     decision regret with shared visit setup costs, plus asymmetric late-tail risk
     and no-skill baseline dominance checks for prognostic model deployment.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import itertools
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

NumericLike = Union[Decimal, int, float, str]


def _dec(val: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


class ForwardEnvelopeRideThrough:
    """Computes certified worst-case Time-to-Boundary and irreversibility invariants."""

    @staticmethod
    def evaluate_ride_through(
        *,
        x0: NumericLike,
        x_limit: NumericLike,
        lead_time_s: NumericLike,
        max_rate_per_s: Optional[NumericLike] = None,
        tau_s: Optional[NumericLike] = None,
        x_eq_max: Optional[NumericLike] = None,
        safety_margin_s: NumericLike = 0,
    ) -> Dict[str, Any]:
        """Decide whether waiting for crew/intervention stays strictly inside ``x_limit``."""
        x_init = _dec(x0, label="x0")
        x_lim = _dec(x_limit, label="x_limit")
        t_lead = _dec(lead_time_s, label="lead_time_s")
        t_margin = _dec(safety_margin_s, label="safety_margin_s")
        if t_lead < Decimal("0") or t_margin < Decimal("0"):
            raise ValueError("lead_time_s and safety_margin_s must be non-negative")

        required_horizon = t_lead + t_margin
        if x_init >= x_lim:
            return {
                "authority": False,
                "status": "IMMEDIATE_MITIGATION_REQUIRED",
                "decision": "mitigate_now",
                "reason": "limit_already_exceeded",
                "time_to_breach_s": "0",
                "required_horizon_s": str(required_horizon),
            }

        if tau_s is not None and x_eq_max is not None:
            tau = _dec(tau_s, label="tau_s")
            x_eq = _dec(x_eq_max, label="x_eq_max")
            if tau <= Decimal("0"):
                raise ValueError("tau_s must be strictly positive")
            if x_eq <= x_lim:
                return {
                    "authority": False,
                    "status": "RIDE_THROUGH_SAFE",
                    "decision": "safe_to_wait",
                    "reason": "asymptotic_equilibrium_within_limit",
                    "time_to_breach_s": None,
                    "required_horizon_s": str(required_horizon),
                    "equilibrium_max": str(x_eq),
                }
            # Solve x_lim = x_eq + (x0 - x_eq) * exp(-t / tau)
            ratio = float((x_eq - x_lim) / (x_eq - x_init))
            if ratio <= 0.0:
                t_breach = Decimal("0")
            else:
                t_breach = Decimal(str(-float(tau) * math.log(ratio)))
        elif max_rate_per_s is not None:
            rate = _dec(max_rate_per_s, label="max_rate_per_s")
            if rate <= Decimal("0"):
                return {
                    "authority": False,
                    "status": "RIDE_THROUGH_SAFE",
                    "decision": "safe_to_wait",
                    "reason": "non_positive_drift_rate",
                    "time_to_breach_s": None,
                    "required_horizon_s": str(required_horizon),
                }
            t_breach = (x_lim - x_init) / rate
        else:
            raise ValueError("provide either max_rate_per_s or (tau_s, x_eq_max)")

        safe = t_breach > required_horizon
        return {
            "authority": False,
            "status": "RIDE_THROUGH_SAFE" if safe else "IMMEDIATE_MITIGATION_REQUIRED",
            "decision": "safe_to_wait" if safe else "mitigate_now",
            "reason": "time_to_breach_exceeds_lead_time" if safe else "breaches_limit_before_lead_time",
            "time_to_breach_s": str(t_breach.quantize(Decimal("0.001"))),
            "required_horizon_s": str(required_horizon),
        }

    @staticmethod
    def verify_monotone_degradation(
        series: Sequence[Tuple[float, NumericLike]],
        *,
        repair_timestamps: Sequence[float] = (),
        noise_tol: NumericLike = 0,
    ) -> Dict[str, Any]:
        """Reject surrogate or diagnostic trajectories claiming unphysical self-healing."""
        tol = _dec(noise_tol, label="noise_tol")
        if tol < Decimal("0"):
            raise ValueError("noise_tol must be non-negative")
        ordered = sorted(((float(t), _dec(v, label="damage_value")) for t, v in series), key=lambda p: p[0])
        repairs = sorted(float(r) for r in repair_timestamps)
        violations: List[Dict[str, Any]] = []

        for idx in range(1, len(ordered)):
            t_prev, v_prev = ordered[idx - 1]
            t_cur, v_cur = ordered[idx]
            intervening_repair = any(t_prev < r <= t_cur for r in repairs)
            if not intervening_repair and (v_prev - v_cur) > tol:
                violations.append(
                    {
                        "t_prev": t_prev,
                        "t_cur": t_cur,
                        "delta": str(v_cur - v_prev),
                        "reason": "irreversible_damage_decreased_without_repair",
                    }
                )

        ok = len(violations) == 0
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "violations": violations,
        }


class CoupledSetupRegretEvaluator:
    """Computes exact multi-unit setup-cost regret and late-tail prognostic dominance."""

    @staticmethod
    def evaluate_joint_maintenance(
        unit_action_costs: Mapping[str, Mapping[str, NumericLike]],
        *,
        shared_setup_cost: NumericLike,
        proposed_actions: Mapping[str, str],
        visit_actions: Sequence[str] = ("replace", "maintain", "clean", "repair"),
    ) -> Dict[str, Any]:
        """Evaluate joint maintenance regret under a shared dispatch/setup cost."""
        if not isinstance(unit_action_costs, Mapping) or not unit_action_costs:
            raise ValueError("unit_action_costs must be a non-empty mapping")
        setup = _dec(shared_setup_cost, label="shared_setup_cost")
        if setup < Decimal("0"):
            raise ValueError("shared_setup_cost must be non-negative")
        visit_set: Set[str] = {str(a).strip().lower() for a in visit_actions}
        units = sorted(str(u) for u in unit_action_costs.keys())

        def _policy_cost(plan: Mapping[str, str]) -> Decimal:
            total = Decimal("0")
            needs_visit = False
            for u in units:
                act = plan[u]
                if act not in unit_action_costs[u]:
                    raise ValueError(f"unknown action {act!r} for unit {u!r}")
                total += _dec(unit_action_costs[u][act], label=f"cost[{u}][{act}]")
                if act.strip().lower() in visit_set:
                    needs_visit = True
            if needs_visit:
                total += setup
            return total

        for u in units:
            if u not in proposed_actions:
                raise ValueError(f"proposed_actions missing unit {u!r}")
        proposed_cost = _policy_cost(proposed_actions)

        option_lists = [sorted(unit_action_costs[u].keys()) for u in units]
        best_cost: Optional[Decimal] = None
        best_plan: Optional[Dict[str, str]] = None
        for combo in itertools.product(*option_lists):
            cand = dict(zip(units, combo))
            c = _policy_cost(cand)
            if best_cost is None or c < best_cost:
                best_cost = c
                best_plan = cand

        regret = proposed_cost - (best_cost if best_cost is not None else Decimal("0"))
        optimal = regret == Decimal("0")
        return {
            "authority": False,
            "optimal": optimal,
            "decision": "allow" if optimal else "review_suboptimal_regret",
            "proposed_actions": {u: proposed_actions[u] for u in units},
            "optimal_actions": best_plan,
            "proposed_cost": str(proposed_cost),
            "optimal_cost": str(best_cost),
            "regret": str(regret),
            "shared_setup_cost": str(setup),
        }

    @staticmethod
    def audit_prognostic_tail_risk(
        predictions: Sequence[NumericLike],
        actuals: Sequence[NumericLike],
        *,
        late_threshold: NumericLike,
        max_late_rate: NumericLike,
        no_skill_predictions: Optional[Sequence[NumericLike]] = None,
    ) -> Dict[str, Any]:
        """Reject models with excessive late-prediction tail risk or failing to beat no-skill."""
        n = len(predictions)
        if n == 0 or n != len(actuals):
            raise ValueError("predictions and actuals must be non-empty and equal length")
        tau_late = _dec(late_threshold, label="late_threshold")
        cap_rate = _dec(max_late_rate, label="max_late_rate")
        if tau_late < Decimal("0") or not (Decimal("0") <= cap_rate <= Decimal("1")):
            raise ValueError("invalid late_threshold or max_late_rate")

        preds = [_dec(p, label="prediction") for p in predictions]
        trues = [_dec(a, label="actual") for a in actuals]

        abs_errors = [abs(p - t) for p, t in zip(preds, trues)]
        sq_errors = [(p - t) ** 2 for p, t in zip(preds, trues)]
        late_count = sum(1 for p, t in zip(preds, trues) if (p - t) > tau_late)
        mae = sum(abs_errors, Decimal("0")) / Decimal(n)
        rmse = Decimal(str(math.sqrt(float(sum(sq_errors, Decimal("0")) / Decimal(n)))))
        late_rate = Decimal(late_count) / Decimal(n)

        reasons: List[str] = []
        if late_rate > cap_rate:
            reasons.append(f"late_prediction_rate_exceeded:{late_rate.quantize(Decimal('0.0001'))}>{cap_rate}")

        no_skill_mae: Optional[Decimal] = None
        beats_no_skill: Optional[bool] = None
        if no_skill_predictions is not None:
            if len(no_skill_predictions) != n:
                raise ValueError("no_skill_predictions length mismatch")
            ns_preds = [_dec(p, label="no_skill") for p in no_skill_predictions]
            no_skill_mae = sum((abs(p - t) for p, t in zip(ns_preds, trues)), Decimal("0")) / Decimal(n)
            beats_no_skill = mae < no_skill_mae
            if not beats_no_skill:
                reasons.append(f"fails_to_beat_no_skill_baseline:mae={mae.quantize(Decimal('0.001'))}>=baseline={no_skill_mae.quantize(Decimal('0.001'))}")

        ok = len(reasons) == 0
        return {
            "authority": False,
            "deployable": ok,
            "decision": "allow" if ok else "deny",
            "reasons": reasons,
            "count": n,
            "mae": str(mae.quantize(Decimal("0.0001"))),
            "rmse": str(rmse.quantize(Decimal("0.0001"))),
            "late_count": late_count,
            "late_rate": str(late_rate.quantize(Decimal("0.0001"))),
            "no_skill_mae": str(no_skill_mae.quantize(Decimal("0.0001"))) if no_skill_mae is not None else None,
            "beats_no_skill": beats_no_skill,
        }


__all__ = [
    "CoupledSetupRegretEvaluator",
    "ForwardEnvelopeRideThrough",
]
