"""Compositional Simplex Closure, Right-Censored Survival & Winner's Curse Firewalls (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``):
  1. :class:`CompositionalSimplexAuditor`: Validates positive simplex closure,
     blocks spurious raw Pearson/linear correlation on closed compositions, and
     computes exact Centered Log-Ratio (``clr``) vectors & Aitchison distances.
  2. :class:`CensoredSurvivalVerifier`: Exact Kaplan-Meier survival curve,
     Greenwood SE, RMST, and two-arm Mantel-Haenszel log-rank Z/p-value while
     explicitly rejecting analyses that drop right-censored records.
  3. :class:`WinnersCurseShrinkageGate`: Multiplicity-adjusted post-selection
     lower bound auditing top-1 screened effects before replication.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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


def _inv_norm_sf(p_upper: float) -> float:
    """Invert upper-tail standard normal survival function ``P(Z >= z) = p_upper`` via bisection."""
    if not (0.0 < p_upper < 0.5):
        raise ValueError("p_upper must lie in (0, 0.5)")
    lo, hi = 0.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        sf = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if sf > p_upper:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class CompositionalSimplexAuditor:
    """Detects closure-induced spurious correlation and computes exact CLR / Aitchison metrics."""

    @staticmethod
    def clr_transform(row: Sequence[float]) -> List[float]:
        if not row:
            raise ValueError("composition row must be non-empty")
        vals = [float(x) for x in row]
        if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
            raise ValueError("clr requires strictly positive finite components")
        logs = [math.log(v) for v in vals]
        mean_log = sum(logs) / float(len(logs))
        return [round(lv - mean_log, 8) for lv in logs]

    @classmethod
    def aitchison_distance(cls, row_a: Sequence[float], row_b: Sequence[float]) -> float:
        if len(row_a) != len(row_b):
            raise ValueError("compositions must have equal dimension")
        ca = cls.clr_transform(row_a)
        cb = cls.clr_transform(row_b)
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(ca, cb)))

    @classmethod
    def audit_compositional_analysis(
        cls,
        compositions: Sequence[Sequence[float]],
        *,
        closure_sum: NumericLike = "1.0",
        closure_tol: NumericLike = "0.01",
        transform_applied: str = "none",
        analysis_kind: str = "correlation",
    ) -> Dict[str, Any]:
        if not compositions:
            raise ValueError("compositions must be non-empty")
        c_sum = float(_dec(closure_sum, label="closure_sum"))
        c_tol = float(_dec(closure_tol, label="closure_tol"))
        if c_sum <= 0.0 or c_tol < 0.0:
            raise ValueError("invalid closure_sum or closure_tol")

        dim = len(compositions[0])
        if dim < 2:
            raise ValueError("compositions must have at least 2 parts")

        clr_rows: List[List[float]] = []
        for idx, row in enumerate(compositions):
            if len(row) != dim:
                return {"authority": False, "ok": False, "decision": "deny", "reason": "composition_dimension_mismatch"}
            vals = [float(x) for x in row]
            if any(not math.isfinite(v) for v in vals):
                return {"authority": False, "ok": False, "decision": "deny", "reason": "non_finite_composition_component"}
            if any(v <= 0.0 for v in vals):
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "ZERO_OR_NEGATIVE_COMPONENT",
                    "reason": "zero_or_negative_simplex_component_without_imputation",
                    "row_index": idx,
                }
            if abs(sum(vals) - c_sum) > c_tol:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "status": "CLOSURE_SUM_VIOLATION",
                    "reason": "compositional_closure_sum_violation",
                    "row_index": idx,
                    "row_sum": round(sum(vals), 6),
                    "expected_sum": c_sum,
                }
            clr_rows.append(cls.clr_transform(vals))

        tx = str(transform_applied or "none").strip().lower()
        kind = str(analysis_kind or "correlation").strip().lower()
        if kind in ("raw_pearson", "raw_linear_regression", "correlation") and tx in ("none", "raw", ""):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "CLOSURE_BIAS_CORRELATION_BLOCKED",
                "reason": "raw_correlation_on_compositional_simplex_forbidden",
                "recommended_transform": "clr_or_ilr",
                "clr_sample_0": clr_rows[0],
            }
        if tx not in ("clr", "ilr", "alr"):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "UNSUPPORTED_COMPOSITIONAL_TRANSFORM",
                "reason": f"unsupported_compositional_transform:{tx}",
                "transform_claimed": tx,
                "recommended_transform": "clr_or_ilr",
                "clr_sample_0": clr_rows[0],
            }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "COMPOSITIONAL_ANALYSIS_VALID",
            "reason": "log_ratio_transform_claimed",
            "transform_claimed": tx,
            "transform_applied": tx,
            "row_count": len(clr_rows),
            "clr_sample_0": clr_rows[0],
        }


class CensoredSurvivalVerifier:
    """Exact Kaplan-Meier estimator, Greenwood SE, RMST, and two-arm Mantel-Haenszel log-rank test."""

    @staticmethod
    def evaluate_kaplan_meier(
        times: Sequence[float],
        events: Sequence[int],
        *,
        arm_labels: Optional[Sequence[Any]] = None,
        naive_uncensored_only_used: bool = False,
    ) -> Dict[str, Any]:
        if naive_uncensored_only_used:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "CENSORING_DELETION_BIAS",
                "reason": "right_censoring_deletion_bias_blocked",
            }
        n = len(times)
        if n == 0 or n != len(events):
            raise ValueError("times and events must be non-empty and equal length")
        if arm_labels is not None and len(arm_labels) != n:
            raise ValueError("arm_labels length must equal times length")

        pairs: List[Tuple[float, int]] = []
        for idx, (t_raw, e_raw) in enumerate(zip(times, events)):
            if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)) or not math.isfinite(float(t_raw)) or float(t_raw) < 0.0:
                raise ValueError(f"times[{idx}] must be finite >= 0")
            if isinstance(e_raw, bool) or e_raw not in (0, 1):
                raise ValueError(f"events[{idx}] must be 0 (censored) or 1 (event)")
            pairs.append((float(t_raw), int(e_raw)))

        pairs.sort(key=lambda x: x[0])
        unique_event_times = sorted({t for t, e in pairs if e == 1})

        s_hat = 1.0
        greenwood_sum = 0.0
        curve: List[Dict[str, float]] = []
        rmst = 0.0
        prev_t = 0.0
        for t in unique_event_times:
            rmst += s_hat * (t - prev_t)
            at_risk = sum(1 for tt, _ in pairs if tt >= t)
            d_t = sum(1 for tt, ee in pairs if tt == t and ee == 1)
            if at_risk > 0:
                s_hat *= 1.0 - (float(d_t) / float(at_risk))
                if at_risk > d_t:
                    greenwood_sum += float(d_t) / (float(at_risk) * float(at_risk - d_t))
            se = s_hat * math.sqrt(max(0.0, greenwood_sum))
            curve.append({"time": t, "survival": round(s_hat, 6), "se": round(se, 6), "at_risk": at_risk, "events": d_t})
            prev_t = t
        max_t = pairs[-1][0]
        rmst += s_hat * (max_t - prev_t)

        censored_count = sum(1 for _, e in pairs if e == 0)
        out: Dict[str, Any] = {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "KAPLAN_MEIER_VERIFIED",
            "reason": "right_censoring_properly_accounted",
            "n_subjects": n,
            "n_events": n - censored_count,
            "n_censored": censored_count,
            "final_survival": round(s_hat, 6),
            "rmst": round(rmst, 6),
            "curve": curve,
        }

        if arm_labels is not None:
            arms = sorted({str(a) for a in arm_labels})
            if len(arms) != 2:
                raise ValueError("log-rank test requires exactly 2 unique arm_labels")
            a0 = arms[0]
            obs_a0 = 0.0
            exp_a0 = 0.0
            var_sum = 0.0
            for t in unique_event_times:
                n_tot = sum(1 for tt, _ in pairs if tt >= t)
                d_tot = sum(1 for tt, ee in pairs if tt == t and ee == 1)
                n0 = sum(1 for tt, _, arm in ((float(tr), int(er), str(al)) for tr, er, al in zip(times, events, arm_labels)) if tt >= t and arm == a0)
                d0 = sum(1 for tt, ee, arm in ((float(tr), int(er), str(al)) for tr, er, al in zip(times, events, arm_labels)) if tt == t and ee == 1 and arm == a0)
                if n_tot > 0:
                    e0 = float(n0) * float(d_tot) / float(n_tot)
                    obs_a0 += float(d0)
                    exp_a0 += e0
                    if n_tot > 1:
                        var_sum += (float(n0) * float(n_tot - n0) * float(d_tot) * float(n_tot - d_tot)) / (
                            float(n_tot * n_tot) * float(n_tot - 1)
                        )
            if var_sum > 0.0:
                z_stat = (obs_a0 - exp_a0) / math.sqrt(var_sum)
                p_two = math.erfc(abs(z_stat) / math.sqrt(2.0))
                out["logrank"] = {
                    "arm_reference": a0,
                    "status": "ok",
                    "z_stat": round(z_stat, 6),
                    "p_value_two_sided": round(p_two, 8),
                }
            else:
                out["logrank"] = {
                    "arm_reference": a0,
                    "status": "undefined_zero_variance",
                    "z_stat": None,
                    "p_value_two_sided": None,
                }

        return out


class WinnersCurseShrinkageGate:
    """Multiplicity-adjusted post-selection Winner's Curse firewall."""

    @staticmethod
    def audit_top_selected_effect(
        *,
        observed_top_effect: NumericLike,
        standard_error: NumericLike,
        num_candidates_screened: int,
        alpha: NumericLike = "0.05",
        independent_replication_passed: bool = False,
    ) -> Dict[str, Any]:
        eff = float(_dec(observed_top_effect, label="observed_top_effect"))
        se = float(_dec(standard_error, label="standard_error"))
        alp = float(_dec(alpha, label="alpha"))
        if isinstance(num_candidates_screened, bool) or not isinstance(num_candidates_screened, int) or num_candidates_screened < 1:
            raise ValueError("num_candidates_screened must be integer >= 1")
        if se <= 0.0 or not (0.0 < alp < 1.0):
            raise ValueError("standard_error must be > 0 and alpha must lie in (0, 1)")

        p_upper = alp / (2.0 * float(num_candidates_screened))
        z_crit = _inv_norm_sf(p_upper)
        margin = z_crit * se
        shrunk_lower = max(0.0, abs(eff) - margin)
        ok = bool(independent_replication_passed) or (shrunk_lower > 0.0)
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "status": "POST_SELECTION_ROBUST" if ok else "WINNERS_CURSE_UNREPLICATED",
            "reason": (
                "independent_replication_verified"
                if independent_replication_passed
                else ("survives_multiplicity_selection_bound" if ok else "post_selection_winners_curse_unreplicated")
            ),
            "observed_top_effect": eff,
            "z_critical_adjusted": round(z_crit, 4),
            "selection_adjusted_lower_abs": round(shrunk_lower, 6),
            "num_candidates_screened": num_candidates_screened,
        }


__all__ = [
    "CensoredSurvivalVerifier",
    "CompositionalSimplexAuditor",
    "WinnersCurseShrinkageGate",
]
