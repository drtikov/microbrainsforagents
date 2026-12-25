"""Unmeasured-Confounding Sensitivity & Polytope-Safe Active DoE (pure stdlib).

Zero NumPy, zero SciPy, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Provides:

  1. :class:`ConfoundingSensitivityAnalyzer`: VanderWeele-Ding ``E-value`` for
     unmeasured confounding sensitivity from risk ratios or standardized mean
     differences (Cohen's ``d`` -> ``exp(0.91 * d)``).
  2. :class:`PolytopeSafeActiveDoE`: Duplicate-trial resolution blocker, exact
     rational ``Fraction`` design-matrix rank/collinearity guard (reusing
     :func:`_rref_fraction_matrix`), and safety-polytope-filtered space-filling
     next-experiment selector driven through :class:`DomainEnvelopeGateway`.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .symbolic_dimensional_engine import _rref_fraction_matrix

NumericLike = Union[Decimal, int, float, str]


def _to_float(value: NumericLike, *, label: str = "value") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, (int, float)):
        v = float(value)
    elif isinstance(value, Decimal):
        v = float(value)
    elif isinstance(value, str):
        try:
            v = float(Decimal(value.strip()))
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid numeric string: {value!r}") from exc
    else:
        raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")
    if not math.isfinite(v):
        raise ValueError(f"{label} must be finite")
    return v


def _evalue_from_rr(rr: float) -> float:
    if rr <= 0.0:
        raise ValueError("risk_ratio must be > 0")
    rr_star = rr if rr >= 1.0 else (1.0 / rr)
    return rr_star + math.sqrt(rr_star * (rr_star - 1.0))


class ConfoundingSensitivityAnalyzer:
    """VanderWeele-Ding confounding E-value sensitivity gate."""

    @staticmethod
    def compute_vanderweele_evalue(
        *,
        risk_ratio: Optional[NumericLike] = None,
        cohen_d: Optional[NumericLike] = None,
        ci_bound_rr: Optional[NumericLike] = None,
        ci_bound_d: Optional[NumericLike] = None,
        min_required_evalue: NumericLike = "1.5",
        interventional_do: bool = False,
    ) -> Dict[str, Any]:
        if (risk_ratio is None) == (cohen_d is None):
            return {
                "ok": False,
                "decision": "deny",
                "reason": "specify_exactly_one_of_risk_ratio_or_cohen_d",
            }
        try:
            min_req = _to_float(min_required_evalue, label="min_required_evalue")
            if min_req < 1.0:
                raise ValueError("min_required_evalue must be >= 1.0")
            if risk_ratio is not None:
                rr = _to_float(risk_ratio, label="risk_ratio")
                source = "risk_ratio"
            else:
                d_val = _to_float(cohen_d, label="cohen_d")
                rr = math.exp(0.91 * d_val)
                source = "cohen_d"
            e_point = _evalue_from_rr(rr)

            e_ci: Optional[float] = None
            if ci_bound_rr is not None or ci_bound_d is not None:
                if ci_bound_rr is not None and ci_bound_d is not None:
                    raise ValueError("specify_at_most_one_of_ci_bound_rr_or_ci_bound_d")
                b_rr = (
                    _to_float(ci_bound_rr, label="ci_bound_rr")
                    if ci_bound_rr is not None
                    else math.exp(0.91 * _to_float(ci_bound_d, label="ci_bound_d"))
                )
                if b_rr <= 0.0:
                    raise ValueError("ci_bound_rr must be > 0")
                # If CI bound lies on or across the null (1.0), E-value for CI is 1.0
                if (rr >= 1.0 and b_rr <= 1.0) or (rr < 1.0 and b_rr >= 1.0):
                    e_ci = 1.0
                else:
                    e_ci = _evalue_from_rr(b_rr)
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_evalue_input:{exc}"}

        if interventional_do:
            return {
                "ok": True,
                "decision": "allow",
                "reason": "interventional_do_bypasses_confounding_evalue_gate",
                "source": source,
                "risk_ratio_equiv": rr,
                "evalue": e_point,
                "evalue_ci": e_ci,
                "min_required_evalue": min_req,
            }

        reasons: List[str] = []
        if e_point < min_req:
            reasons.append(f"confounding_evalue_below_threshold:{e_point:.4f}<{min_req:.4f}")
        if e_ci is not None and e_ci <= 1.0:
            reasons.append("confounding_evalue_ci_crosses_null")

        ok = len(reasons) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "confounding_evalue_robust" if ok else ";".join(reasons),
            "reasons": reasons,
            "source": source,
            "risk_ratio_equiv": rr,
            "evalue": e_point,
            "evalue_ci": e_ci,
            "min_required_evalue": min_req,
        }


def _extract_numeric_vec(
    point: Mapping[str, Any],
    param_keys: Sequence[str],
    bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> List[float]:
    vec: List[float] = []
    for k in param_keys:
        if k not in point:
            raise ValueError(f"missing_design_parameter:{k}")
        val = _to_float(point[k], label=f"param[{k}]")
        if bounds and k in bounds:
            lo, hi = bounds[k]
            span = hi - lo
            if span <= 0.0:
                raise ValueError(f"invalid_parameter_bound:{k}")
            vec.append((val - lo) / span)
        else:
            vec.append(val)
    return vec


def _l2_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _exact_fraction(val: float) -> Fraction:
    return Fraction(str(val)).limit_denominator(1_000_000)


class PolytopeSafeActiveDoE:
    """Duplicate blocker, exact-rank collinearity guard, and safe Active DoE selector."""

    @classmethod
    def audit_candidate_batch(
        cls,
        candidates: Sequence[Mapping[str, Any]],
        prior_trials: Sequence[Mapping[str, Any]] = (),
        *,
        param_keys: Optional[Sequence[str]] = None,
        parameter_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        dup_eps: NumericLike = "1e-4",
        allow_replication: bool = False,
        check_rank: bool = True,
    ) -> Dict[str, Any]:
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)) or not candidates:
            return {"ok": False, "decision": "deny", "reason": "empty_or_invalid_doe_candidates"}
        try:
            eps = _to_float(dup_eps, label="dup_eps")
            if eps < 0.0:
                raise ValueError("dup_eps must be >= 0")
            keys = list(param_keys) if param_keys else sorted(
                {str(k) for k in candidates[0].keys() if k not in ("id", "cost", "uncertainty_gain", "expected_gain")}
            )
            if not keys:
                raise ValueError("no_design_parameters_found")
            bounds = (
                {str(k): (_to_float(v[0]), _to_float(v[1])) for k, v in parameter_bounds.items()}
                if parameter_bounds
                else None
            )
            prior_vecs = [_extract_numeric_vec(p, keys, bounds) for p in prior_trials]
            cand_vecs = [_extract_numeric_vec(c, keys, bounds) for c in candidates]
        except (ValueError, IndexError, TypeError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_doe_candidate_input:{exc}"}

        # 1. Duplicate resolution check against prior trials & within batch
        if not allow_replication:
            for ci, c_vec in enumerate(cand_vecs):
                for pi, p_vec in enumerate(prior_vecs):
                    if _l2_dist(c_vec, p_vec) < eps:
                        return {
                            "ok": False,
                            "decision": "deny",
                            "reason": f"duplicate_experiment_below_resolution:cand={ci},prior={pi}",
                            "candidate_index": ci,
                        }
                for cj in range(ci):
                    if _l2_dist(c_vec, cand_vecs[cj]) < eps:
                        return {
                            "ok": False,
                            "decision": "deny",
                            "reason": f"duplicate_experiment_below_resolution:cand={ci},cand={cj}",
                            "candidate_index": ci,
                        }

        # 2. Exact rational Fraction augmented design matrix rank check: [1 | x_i]
        all_vecs = [*prior_vecs, *cand_vecs]
        rank = 0
        expected_rank = 0
        if check_rank and len(all_vecs) >= 2:
            aug_mat = [
                [Fraction(1), *(_exact_fraction(v) for v in row)]
                for row in all_vecs
            ]
            _rref, pivots = _rref_fraction_matrix(aug_mat)
            rank = len(pivots)
            expected_rank = min(len(all_vecs), len(keys) + 1)
            if rank < expected_rank:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": f"collinear_experiment_batch_cannot_separate_factors:rank={rank}<{expected_rank}",
                    "rank": rank,
                    "expected_rank": expected_rank,
                }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "doe_batch_valid",
            "num_candidates": len(cand_vecs),
            "num_prior": len(prior_vecs),
            "rank": rank,
            "expected_rank": expected_rank,
            "param_keys": keys,
        }

    @classmethod
    def select_safe_next_experiment(
        cls,
        candidates: Sequence[Mapping[str, Any]],
        *,
        gateway: Any,
        domain: str,
        tool_name: str,
        prior_trials: Sequence[Mapping[str, Any]] = (),
        base_args: Optional[Mapping[str, Any]] = None,
        param_keys: Optional[Sequence[str]] = None,
        parameter_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        cost_key: str = "cost",
        dup_eps: NumericLike = "1e-4",
        allow_replication: bool = False,
    ) -> Dict[str, Any]:
        """Filter candidates via ``gateway.evaluate_tool_call`` and pick highest-value safe point."""
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)) or not candidates:
            return {"ok": False, "decision": "deny", "reason": "empty_or_invalid_doe_candidates"}
        try:
            eps = _to_float(dup_eps, label="dup_eps")
            keys = list(param_keys) if param_keys else sorted(
                {str(k) for k in candidates[0].keys() if k not in ("id", cost_key, "uncertainty_gain", "expected_gain")}
            )
            bounds = (
                {str(k): (_to_float(v[0]), _to_float(v[1])) for k, v in parameter_bounds.items()}
                if parameter_bounds
                else None
            )
            prior_vecs = [_extract_numeric_vec(p, keys, bounds) for p in prior_trials]
        except (ValueError, IndexError, TypeError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_doe_input:{exc}"}

        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, Mapping):
                rejected.append({"index": idx, "reason": "non_mapping_candidate"})
                continue
            try:
                c_vec = _extract_numeric_vec(cand, keys, bounds)
                cost = _to_float(cand.get(cost_key, 1.0), label=f"cand[{idx}].{cost_key}")
                if cost <= 0.0:
                    raise ValueError("cost must be > 0")
            except ValueError as exc:
                rejected.append({"index": idx, "reason": str(exc)})
                continue

            # Duplicate check against prior trials
            if not allow_replication and prior_vecs:
                min_d = min(_l2_dist(c_vec, p_vec) for p_vec in prior_vecs)
                if min_d < eps:
                    rejected.append({"index": idx, "reason": "duplicate_experiment_below_resolution"})
                    continue
            else:
                min_d = min((_l2_dist(c_vec, p_vec) for p_vec in prior_vecs), default=1.0)

            merged_args = dict(base_args or {})
            for k in keys:
                merged_args[k] = cand[k]
            res = gateway.evaluate_tool_call(tool_name, merged_args, domain_override=domain)
            if isinstance(res, Mapping):
                allowed = res.get("allowed", False) is True
                action = str(res.get("action") or "")
                reason = str(res.get("reason") or "gateway_blocked")
            else:
                allowed = getattr(res, "allowed", False) is True
                action = str(getattr(res, "action", ""))
                reason = str(getattr(res, "reason", "gateway_blocked"))
            if not (allowed and action == "allow"):
                rejected.append(
                    {
                        "index": idx,
                        "reason": reason,
                        "action": action or "deny",
                    }
                )
                continue

            # Explicit cone/uncertainty gain multiplied by space-filling distance, normalized by cost
            raw_gain = _to_float(cand.get("expected_gain", cand.get("uncertainty_gain", 1.0)), label="gain")
            score = (max(0.0, raw_gain) * max(min_d, eps)) / cost
            accepted.append(
                {
                    "index": idx,
                    "candidate": dict(cand),
                    "min_dist_to_prior": min_d,
                    "cost": cost,
                    "score": score,
                }
            )

        if not accepted:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "no_safe_doe_candidates_remaining",
                "rejected": rejected,
            }

        # Deterministic selection: highest score, then lowest index
        accepted.sort(key=lambda item: (-item["score"], item["index"]))
        best = accepted[0]
        return {
            "ok": True,
            "decision": "allow",
            "reason": "safe_next_experiment_selected",
            "selected": best["candidate"],
            "selected_index": best["index"],
            "score": best["score"],
            "min_dist_to_prior": best["min_dist_to_prior"],
            "accepted_count": len(accepted),
            "rejected": rejected,
        }


__all__ = [
    "ConfoundingSensitivityAnalyzer",
    "PolytopeSafeActiveDoE",
]
