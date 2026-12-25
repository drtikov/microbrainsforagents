"""Information-Theoretic Predictive Attribution Simplex & Leak Gate (pure stdlib).

Decomposes lagged predictive information of two discrete source histories
``(X_1, X_2)`` about a target state ``Y_{t + lag}`` into strictly non-negative,
conservatively additive components via KL-based specific mutual information:

  * ``redundant_bits`` (``R``): shared predictive information carried by both sources.
  * ``unique_1_bits`` (``U_1``), ``unique_2_bits`` (``U_2``): source-exclusive bits.
  * ``synergistic_bits`` (``S``): joint interaction visible only when combined.
  * ``unexplained_entropy_bits`` (``H(Y | X_1, X_2)``): unobserved causal leak.

Identity guaranteed by construction:
  ``R >= 0, U_1 >= 0, U_2 >= 0, S >= 0`` and ``R + U_1 + U_2 + S == I(Y; X_1, X_2)``.

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``).
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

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


def _entropy(counts: Mapping[Any, int], total: int) -> float:
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / float(total)
            h -= p * math.log2(p)
    return max(0.0, h)


def _specific_mutual_info(
    joint_xy: Mapping[Tuple[Any, Any], int],
    count_x: Mapping[Any, int],
    count_y: Mapping[Any, int],
    total: int,
) -> Dict[Any, float]:
    """Compute non-negative KL-divergence specific mutual information ``I(Y=y; X)``."""
    out: Dict[Any, float] = {}
    for y, cy in count_y.items():
        if cy <= 0:
            out[y] = 0.0
            continue
        p_y = cy / float(total)
        val = 0.0
        for (x, yy), cxy in joint_xy.items():
            if yy != y or cxy <= 0:
                continue
            p_x_given_y = cxy / float(cy)
            p_y_given_x = cxy / float(count_x[x])
            ratio = p_y_given_x / p_y
            if ratio > 0.0:
                val += p_x_given_y * math.log2(ratio)
        # Clamp tiny negative IEEE rounding noise (KL divergence is >= 0 mathematically)
        out[y] = max(0.0, val)
    return out


class LaggedInformationSimplexDecomposer:
    """Exact pure-stdlib discrete lagged predictive-information simplex decomposer."""

    @staticmethod
    def quantize_equal_width(values: Sequence[float], *, bins: int = 4) -> List[int]:
        """Discretize a finite numeric sequence into ``bins`` equal-width integer states."""
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
            raise ValueError("bins must be integer >= 2")
        if not values:
            raise ValueError("values must be non-empty")
        xs = [float(v) for v in values]
        if any(not math.isfinite(x) for x in xs):
            raise ValueError("values must be finite numbers")
        lo = min(xs)
        hi = max(xs)
        if hi == lo:
            return [0] * len(xs)
        span = hi - lo
        out: List[int] = []
        for x in xs:
            idx = int(((x - lo) / span) * bins)
            if idx >= bins:
                idx = bins - 1
            out.append(idx)
        return out

    @staticmethod
    def quantize_tertiles(values: Sequence[float]) -> List[int]:
        """Discretize a finite numeric sequence into 3 quantile-balanced states ``{0, 1, 2}``."""
        if not values:
            raise ValueError("values must be non-empty")
        xs = [float(v) for v in values]
        if any(not math.isfinite(x) for x in xs):
            raise ValueError("values must be finite numbers")
        s = sorted(xs)
        n = len(s)
        q1 = s[n // 3]
        q2 = s[(2 * n) // 3]
        return [0 if x < q1 else (1 if x < q2 else 2) for x in xs]

    @staticmethod
    def decompose_bivariate_lagged(
        source_1: Sequence[Any],
        source_2: Sequence[Any],
        target: Sequence[Any],
        *,
        lag_steps: int = 1,
        min_samples: int = 16,
    ) -> Dict[str, Any]:
        """Decompose ``I(Y_{t+lag}; X_{1,t}, X_{2,t})`` into ``R + U_1 + U_2 + S``."""
        if isinstance(lag_steps, bool) or not isinstance(lag_steps, int) or lag_steps < 0:
            raise ValueError("lag_steps must be int >= 0")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 4:
            raise ValueError("min_samples must be int >= 4")
        if not (len(source_1) == len(source_2) == len(target)):
            raise ValueError("source_1, source_2, and target must have equal length")

        n_aligned = len(target) - lag_steps
        if n_aligned < min_samples:
            raise ValueError(f"aligned sample count {n_aligned} < min_samples {min_samples}")

        c_y: Counter[Any] = Counter()
        c_x1: Counter[Any] = Counter()
        c_x2: Counter[Any] = Counter()
        c_x1x2: Counter[Tuple[Any, Any]] = Counter()
        c_x1y: Counter[Tuple[Any, Any]] = Counter()
        c_x2y: Counter[Tuple[Any, Any]] = Counter()
        c_x1x2y: Counter[Tuple[Tuple[Any, Any], Any]] = Counter()

        for t in range(n_aligned):
            x1 = source_1[t]
            x2 = source_2[t]
            y = target[t + lag_steps]
            if x1 is None or x2 is None or y is None:
                raise ValueError("discrete histories must not contain None")
            pair = (x1, x2)
            c_y[y] += 1
            c_x1[x1] += 1
            c_x2[x2] += 1
            c_x1x2[pair] += 1
            c_x1y[(x1, y)] += 1
            c_x2y[(x2, y)] += 1
            c_x1x2y[(pair, y)] += 1

        h_y = _entropy(c_y, n_aligned)
        h_x1 = _entropy(c_x1, n_aligned)
        h_x2 = _entropy(c_x2, n_aligned)
        h_x1x2 = _entropy(c_x1x2, n_aligned)
        h_x1y = _entropy(c_x1y, n_aligned)
        h_x2y = _entropy(c_x2y, n_aligned)
        h_x1x2y = _entropy(c_x1x2y, n_aligned)

        h_y_given_x1 = max(0.0, h_x1y - h_x1)
        h_y_given_x2 = max(0.0, h_x2y - h_x2)
        h_y_given_joint = max(0.0, h_x1x2y - h_x1x2)

        mi_1 = max(0.0, h_y - h_y_given_x1)
        mi_2 = max(0.0, h_y - h_y_given_x2)
        mi_joint = max(0.0, h_y - h_y_given_joint)

        # Specific mutual informations are exact KL divergences (>= 0 for each y)
        spec_1 = _specific_mutual_info(c_x1y, c_x1, c_y, n_aligned)
        spec_2 = _specific_mutual_info(c_x2y, c_x2, c_y, n_aligned)

        redundant = 0.0
        for y, cy in c_y.items():
            p_y = cy / float(n_aligned)
            redundant += p_y * min(spec_1[y], spec_2[y])
        redundant = max(0.0, min(redundant, mi_1, mi_2))

        unique_1 = max(0.0, mi_1 - redundant)
        unique_2 = max(0.0, mi_2 - redundant)
        synergy = max(0.0, mi_joint - (redundant + unique_1 + unique_2))

        if h_y <= 1e-12:
            unexplained_fraction = 1.0
        else:
            unexplained_fraction = min(1.0, max(0.0, h_y_given_joint / h_y))

        denom_joint = mi_joint if mi_joint > 1e-12 else 0.0
        return {
            "n_aligned": n_aligned,
            "lag_steps": lag_steps,
            "target_entropy_bits": round(h_y, 8),
            "mi_source_1_bits": round(mi_1, 8),
            "mi_source_2_bits": round(mi_2, 8),
            "mi_joint_bits": round(mi_joint, 8),
            "redundant_bits": round(redundant, 8),
            "unique_1_bits": round(unique_1, 8),
            "unique_2_bits": round(unique_2, 8),
            "synergistic_bits": round(synergy, 8),
            "unexplained_entropy_bits": round(h_y_given_joint, 8),
            "unexplained_fraction": round(unexplained_fraction, 8),
            "redundant_share": round(redundant / denom_joint, 8) if denom_joint else 0.0,
            "unique_1_share": round(unique_1 / denom_joint, 8) if denom_joint else 0.0,
            "unique_2_share": round(unique_2 / denom_joint, 8) if denom_joint else 0.0,
            "synergistic_share": round(synergy / denom_joint, 8) if denom_joint else 0.0,
            "conservation_residual_bits": round(
                abs((redundant + unique_1 + unique_2 + synergy) - mi_joint), 12
            ),
        }


class RootCauseAttributionGate:
    """Blocks unidentifiable single-cause claims under synergy, redundancy, or leak."""

    @staticmethod
    def verify_causal_explanation(
        decomposition: Mapping[str, Any],
        *,
        claimed_causes: Sequence[str],
        attribution_mode: str = "single_unique",
        source_names: Tuple[str, str] = ("source_1", "source_2"),
        max_unexplained_fraction: NumericLike = "0.65",
        min_unique_share: NumericLike = "0.25",
        min_synergy_share: NumericLike = "0.30",
    ) -> Dict[str, Any]:
        """Validate a proposed root-cause claim against an information decomposition."""
        mode = str(attribution_mode or "").strip().lower()
        if mode not in ("single_unique", "synergistic_joint", "abstain_unobserved"):
            raise ValueError(f"unsupported attribution_mode: {attribution_mode!r}")

        max_leak = float(_dec(max_unexplained_fraction, label="max_unexplained_fraction"))
        min_uniq = float(_dec(min_unique_share, label="min_unique_share"))
        min_syn = float(_dec(min_synergy_share, label="min_synergy_share"))
        if not (0.0 <= max_leak <= 1.0 and 0.0 <= min_uniq <= 1.0 and 0.0 <= min_syn <= 1.0):
            raise ValueError("thresholds must lie in [0, 1]")

        unexplained_frac = float(decomposition["unexplained_fraction"])
        mi_joint = float(decomposition["mi_joint_bits"])
        u1 = float(decomposition["unique_1_bits"])
        u2 = float(decomposition["unique_2_bits"])
        red = float(decomposition["redundant_bits"])
        syn = float(decomposition["synergistic_bits"])
        red_share = float(decomposition["redundant_share"])
        u1_share = float(decomposition["unique_1_share"])
        u2_share = float(decomposition["unique_2_share"])
        syn_share = float(decomposition["synergistic_share"])

        claims = [str(c).strip() for c in claimed_causes if str(c).strip()]

        # 1. Unobserved causal leak dominates -> must abstain
        if unexplained_frac > max_leak:
            if mode == "abstain_unobserved" and not claims:
                return {
                    "authority": False,
                    "allowed": True,
                    "decision": "allow",
                    "status": "VALID_LEAK_ABSTENTION",
                    "reason": "unexplained_leak_correctly_abstained",
                    "unexplained_fraction": unexplained_frac,
                }
            return {
                "authority": False,
                "allowed": False,
                "decision": "abstain",
                "status": "UNEXPLAINED_INFORMATION_LEAK",
                "reason": "unexplained_information_leak_exceeds_threshold_abstain_required",
                "unexplained_fraction": unexplained_frac,
                "max_unexplained_fraction": max_leak,
            }

        if mode == "abstain_unobserved":
            return {
                "authority": False,
                "allowed": True,
                "decision": "allow",
                "status": "CONSERVATIVE_ABSTENTION",
                "reason": "conservative_abstention_permitted",
                "unexplained_fraction": unexplained_frac,
            }

        if mi_joint <= 1e-12:
            return {
                "authority": False,
                "allowed": False,
                "decision": "abstain",
                "status": "ZERO_PREDICTIVE_INFORMATION",
                "reason": "no_joint_predictive_information_in_sources",
            }

        s1_name, s2_name = str(source_names[0]), str(source_names[1])
        valid_names = {s1_name, s2_name}
        unknown = [c for c in claims if c not in valid_names]
        if unknown:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "UNKNOWN_CAUSE_IDENTIFIER",
                "reason": f"unknown_claimed_cause:{unknown[0]}",
            }

        if mode == "single_unique":
            if len(claims) != 1:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "SINGLE_CAUSE_CARDINALITY_INVALID",
                    "reason": "single_unique_mode_requires_exactly_one_claimed_cause",
                }
            chosen = claims[0]
            u_chosen = u1 if chosen == s1_name else u2
            u_chosen_share = u1_share if chosen == s1_name else u2_share

            if syn_share >= min_syn and u_chosen < syn:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "SYNERGY_NOT_REDUCIBLE",
                    "reason": "synergistic_interaction_cannot_be_reduced_to_single_cause",
                    "claimed_cause": chosen,
                    "synergistic_share": syn_share,
                    "claimed_unique_share": u_chosen_share,
                }
            if u_chosen_share < min_uniq and red_share >= min_uniq:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "REDUNDANT_NON_IDENTIFIABLE",
                    "reason": "redundant_sources_non_identifiable_single_cause",
                    "claimed_cause": chosen,
                    "redundant_share": red_share,
                    "claimed_unique_share": u_chosen_share,
                }
            if u_chosen_share < min_uniq:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "INSUFFICIENT_UNIQUE_ATTRIBUTION",
                    "reason": "claimed_cause_lacks_unique_predictive_information",
                    "claimed_cause": chosen,
                    "claimed_unique_share": u_chosen_share,
                }
            return {
                "authority": False,
                "allowed": True,
                "decision": "allow",
                "status": "UNIQUE_CAUSE_CONFIRMED",
                "reason": "unique_predictive_information_verified",
                "claimed_cause": chosen,
                "claimed_unique_share": u_chosen_share,
                "redundant_bits": red,
                "synergistic_bits": syn,
            }

        # mode == "synergistic_joint"
        if set(claims) != valid_names:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "JOINT_CAUSE_INCOMPLETE",
                "reason": "synergistic_joint_mode_requires_both_sources",
            }
        if (syn + u1 + u2) <= 0.0:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "PURE_REDUNDANCY_ONLY",
                "reason": "no_synergy_or_unique_joint_gain",
            }
        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "JOINT_CAUSE_CONFIRMED",
            "reason": "joint_predictive_attribution_verified",
            "claimed_causes": sorted(valid_names),
            "synergistic_share": syn_share,
        }


__all__ = [
    "LaggedInformationSimplexDecomposer",
    "RootCauseAttributionGate",
]
