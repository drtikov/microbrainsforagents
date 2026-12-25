"""Epistemic Identifiability Cones & Minimal Discriminating Probe Solver (pure stdlib).

Implements Tier-0 structural identifiability verification over exact ``Decimal``
interval arithmetic (zero NumPy, zero bare ``assert`` statements so all invariants
remain enforced under ``python -O``):

  1. :class:`ExactInterval`: Outward-rounded closed ``Decimal`` intervals with
     threshold-straddle classification (``ABOVE`` | ``BELOW`` | ``STRADDLING``).
  2. :class:`ModeSignature` & :func:`standard_confound_modes`: Partitions declared
     operational modes into plant degradation hypotheses and mandatory confound
     hypotheses (transducer bias, regime/curtailment shift, unobserved boundary
     flux, acquisition clock artifact).
  3. :class:`ObservabilityConeVerifier`: Computes the admissible mode set whose
     forward observation cones intersect the bounded measurement box, blocks
     irreversible commitment when conflicting actions remain simultaneously
     admissible, flags straddling credible intervals, and selects the lowest-cost
     discriminating probe that separates colliding hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]


def _to_decimal(value: NumericLike, *, label: str = "value") -> Decimal:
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
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{label} must not be empty string")
        try:
            d = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"{label} is not a valid decimal: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} has unsupported numeric type: {type(value).__name__}")


@dataclass(frozen=True)
class ExactInterval:
    """Closed exact ``Decimal`` interval ``[low, high]`` with ``low <= high``."""

    low: Decimal
    high: Decimal

    def __post_init__(self) -> None:
        lo = _to_decimal(self.low, label="interval.low")
        hi = _to_decimal(self.high, label="interval.high")
        if lo > hi:
            raise ValueError(f"interval low ({lo}) exceeds high ({hi})")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    @classmethod
    def from_any(cls, raw: Union["ExactInterval", Tuple[NumericLike, NumericLike], Sequence[NumericLike], NumericLike]) -> "ExactInterval":
        if isinstance(raw, ExactInterval):
            return raw
        if isinstance(raw, (tuple, list)):
            if len(raw) != 2:
                raise ValueError("interval sequence must have exactly 2 elements")
            return cls(_to_decimal(raw[0], label="interval[0]"), _to_decimal(raw[1], label="interval[1]"))
        pt = _to_decimal(raw, label="interval.point")
        return cls(pt, pt)

    def intersects(self, other: "ExactInterval") -> bool:
        return self.low <= other.high and other.low <= self.high

    def contains(self, value: NumericLike) -> bool:
        d = _to_decimal(value, label="point")
        return self.low <= d <= self.high

    def width(self) -> Decimal:
        return self.high - self.low

    def __add__(self, other: "ExactInterval") -> "ExactInterval":
        if not isinstance(other, ExactInterval):
            return NotImplemented
        return ExactInterval(self.low + other.low, self.high + other.high)

    def classify_against_threshold(
        self,
        threshold: NumericLike,
        *,
        inclusive_upper: bool = False,
    ) -> str:
        """Classify interval relative to ``threshold`` without point-estimate collapse."""
        tau = _to_decimal(threshold, label="threshold")
        if self.low > tau:
            return "ABOVE"
        if inclusive_upper:
            if self.high <= tau:
                return "BELOW"
            return "STRADDLING"
        if self.high < tau:
            return "BELOW"
        return "STRADDLING"

    def to_dict(self) -> Dict[str, str]:
        return {"low": str(self.low), "high": str(self.high)}


@dataclass(frozen=True)
class ModeSignature:
    """Affine interval forward observation cone for a plant or confound mode."""

    mode_id: str
    category: str  # "plant_fault" | "confound"
    action: str
    feature_intervals: Mapping[str, Tuple[Any, Any]]
    probe_signatures: Mapping[str, Tuple[Any, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.mode_id, str) or not self.mode_id.strip():
            raise ValueError("mode_id must be a non-empty string")
        if self.category not in ("plant_fault", "confound"):
            raise ValueError(f"unsupported mode category: {self.category!r}")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("action must be a non-empty string")
        if not isinstance(self.feature_intervals, Mapping):
            raise ValueError("feature_intervals must be a mapping")
        norm_feats: Dict[str, ExactInterval] = {}
        for k, v in self.feature_intervals.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("feature name must be non-empty string")
            norm_feats[k] = ExactInterval.from_any(v)
        norm_probes: Dict[str, ExactInterval] = {}
        if not isinstance(self.probe_signatures, Mapping):
            raise ValueError("probe_signatures must be a mapping")
        for k, v in self.probe_signatures.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("probe feature name must be non-empty string")
            norm_probes[k] = ExactInterval.from_any(v)
        object.__setattr__(self, "feature_intervals", norm_feats)
        object.__setattr__(self, "probe_signatures", norm_probes)


@dataclass(frozen=True)
class ProbeOption:
    """Unqueried diagnostic read probe with explicit acquisition cost."""

    probe_id: str
    cost: Decimal
    features: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.probe_id, str) or not self.probe_id.strip():
            raise ValueError("probe_id must be non-empty string")
        c = _to_decimal(self.cost, label="probe.cost")
        if c <= Decimal("0"):
            raise ValueError("probe cost must be strictly positive")
        if not self.features or not all(isinstance(f, str) and f.strip() for f in self.features):
            raise ValueError("probe features must be a non-empty sequence of strings")
        object.__setattr__(self, "cost", c)
        object.__setattr__(self, "features", tuple(self.features))


def standard_confound_modes(
    *,
    feature_intervals: Mapping[str, Tuple[Any, Any]],
    action: str = "verify_sensor_or_context",
    probe_overrides: Optional[Mapping[str, Mapping[str, Tuple[Any, Any]]]] = None,
) -> Tuple[ModeSignature, ...]:
    """Return the four canonical confound modes covering standard non-identifiability traps."""
    overrides = probe_overrides or {}
    ids = (
        "transducer_bias",
        "regime_or_curtailment_shift",
        "unobserved_boundary_flux",
        "acquisition_clock_artifact",
    )
    return tuple(
        ModeSignature(
            mode_id=mid,
            category="confound",
            action=action,
            feature_intervals=feature_intervals,
            probe_signatures=overrides.get(mid, {}),
        )
        for mid in ids
    )


class ObservabilityConeVerifier:
    """Exact-interval identifiability verifier and minimal discriminating probe selector."""

    @staticmethod
    def _feature_box(
        observations: Mapping[str, NumericLike],
        noise_bounds: Mapping[str, NumericLike],
    ) -> Dict[str, ExactInterval]:
        if not isinstance(observations, Mapping) or not observations:
            raise ValueError("observations must be a non-empty mapping")
        if not isinstance(noise_bounds, Mapping):
            raise ValueError("noise_bounds must be a mapping")
        boxes: Dict[str, ExactInterval] = {}
        for feat, raw_val in observations.items():
            if not isinstance(feat, str) or not feat.strip():
                raise ValueError("observation feature key must be non-empty string")
            val = _to_decimal(raw_val, label=f"observations[{feat!r}]")
            eps = _to_decimal(noise_bounds.get(feat, 0), label=f"noise_bounds[{feat!r}]")
            if eps < Decimal("0"):
                raise ValueError(f"noise bound for {feat!r} must be non-negative")
            boxes[feat] = ExactInterval(val - eps, val + eps)
        return boxes

    @staticmethod
    def _mode_cone_for_feature(mode: ModeSignature, feat: str) -> Optional[ExactInterval]:
        if feat in mode.probe_signatures:
            return mode.probe_signatures[feat]
        return mode.feature_intervals.get(feat)

    @classmethod
    def _rank_probes(
        cls,
        admissible: Sequence[ModeSignature],
        probes: Sequence[ProbeOption],
        observed_features: Mapping[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        conflicting_pairs: List[Tuple[ModeSignature, ModeSignature]] = []
        for i in range(len(admissible)):
            for j in range(i + 1, len(admissible)):
                if admissible[i].action != admissible[j].action:
                    conflicting_pairs.append((admissible[i], admissible[j]))

        ranked: List[Dict[str, Any]] = []
        for probe in probes:
            unqueried_feats = [f for f in probe.features if f not in observed_features]
            if not unqueried_feats:
                continue
            separated = 0
            for ma, mb in conflicting_pairs:
                is_sep = False
                for feat in unqueried_feats:
                    ca = cls._mode_cone_for_feature(ma, feat)
                    cb = cls._mode_cone_for_feature(mb, feat)
                    if ca is not None and cb is not None and not ca.intersects(cb):
                        is_sep = True
                        break
                if is_sep:
                    separated += 1
            score = Decimal(separated) / probe.cost
            ranked.append(
                {
                    "probe_id": probe.probe_id,
                    "cost": str(probe.cost),
                    "features": list(unqueried_feats),
                    "separated_conflict_pairs": separated,
                    "total_conflict_pairs": len(conflicting_pairs),
                    "separation_per_cost": str(score.quantize(Decimal("0.000001"))),
                    "_score_exact": score,
                }
            )
        ranked.sort(
            key=lambda item: (
                -item["_score_exact"],
                -item["separated_conflict_pairs"],
                Decimal(item["cost"]),
                item["probe_id"],
            )
        )
        cleaned: List[Dict[str, Any]] = []
        for item in ranked:
            cleaned.append({k: v for k, v in item.items() if k != "_score_exact"})
        best = cleaned[0] if cleaned and cleaned[0]["separated_conflict_pairs"] > 0 else None
        return best, cleaned

    @classmethod
    def evaluate_identifiability(
        cls,
        observations: Mapping[str, NumericLike],
        noise_bounds: Mapping[str, NumericLike],
        modes: Sequence[ModeSignature],
        *,
        probes: Sequence[ProbeOption] = (),
    ) -> Dict[str, Any]:
        """Determine whether observations uniquely identify an operational action."""
        if not modes:
            raise ValueError("at least one ModeSignature must be supplied")
        obs_boxes = cls._feature_box(observations, noise_bounds)

        admissible: List[ModeSignature] = []
        for mode in modes:
            compatible = True
            for feat, box in obs_boxes.items():
                cone = cls._mode_cone_for_feature(mode, feat)
                if cone is None:
                    continue
                if not box.intersects(cone):
                    compatible = False
                    break
            if compatible:
                admissible.append(mode)

        admissible_ids = [m.mode_id for m in admissible]
        distinct_actions = sorted({m.action for m in admissible})
        categories = sorted({m.category for m in admissible})

        if not admissible:
            return {
                "authority": False,
                "identifiable": False,
                "status": "unexplained_observation",
                "decision": "escalate",
                "reason": "no_admissible_mode_cone_intersects_observation_box",
                "recommended_action": None,
                "admissible_modes": [],
                "admissible_categories": [],
                "conflicting_actions": [],
                "minimal_discriminating_probe": None,
                "ranked_probes": [],
            }

        if len(distinct_actions) == 1:
            return {
                "authority": False,
                "identifiable": True,
                "status": "identifiable",
                "decision": "allow",
                "reason": "all_admissible_modes_agree_on_action",
                "recommended_action": distinct_actions[0],
                "admissible_modes": admissible_ids,
                "admissible_categories": categories,
                "conflicting_actions": [],
                "minimal_discriminating_probe": None,
                "ranked_probes": [],
            }

        best_probe, ranked_probes = cls._rank_probes(admissible, probes, observations)
        return {
            "authority": False,
            "identifiable": False,
            "status": "non_identifiable_mode_collision",
            "decision": "escalate",
            "reason": "conflicting_modes_overlap_within_measurement_uncertainty",
            "recommended_action": None,
            "admissible_modes": admissible_ids,
            "admissible_categories": categories,
            "conflicting_actions": distinct_actions,
            "minimal_discriminating_probe": best_probe,
            "ranked_probes": ranked_probes,
        }

    @classmethod
    def evaluate_interval_thresholds(
        cls,
        intervals: Mapping[str, Union[ExactInterval, Tuple[NumericLike, NumericLike]]],
        thresholds: Mapping[str, NumericLike],
        *,
        inclusive_upper: bool = False,
    ) -> Dict[str, Any]:
        """Classify parameter intervals against thresholds; block point-estimate collapse."""
        if not isinstance(intervals, Mapping) or not isinstance(thresholds, Mapping):
            raise ValueError("intervals and thresholds must be mappings")
        statuses: Dict[str, str] = {}
        details: Dict[str, Dict[str, Any]] = {}
        straddling: List[str] = []
        above: List[str] = []
        below: List[str] = []

        for key in sorted(thresholds):
            if key not in intervals:
                statuses[key] = "UNDETERMINED"
                straddling.append(key)
                details[key] = {"threshold": str(_to_decimal(thresholds[key], label=f"thresholds[{key!r}]")), "status": "UNDETERMINED", "reason": "missing_interval"}
                continue
            iv = ExactInterval.from_any(intervals[key])
            tau = _to_decimal(thresholds[key], label=f"thresholds[{key!r}]")
            st = iv.classify_against_threshold(tau, inclusive_upper=inclusive_upper)
            statuses[key] = st
            details[key] = {
                "low": str(iv.low),
                "high": str(iv.high),
                "threshold": str(tau),
                "status": st,
            }
            if st == "STRADDLING":
                straddling.append(key)
            elif st == "ABOVE":
                above.append(key)
            else:
                below.append(key)

        if straddling:
            decision = "defer_collect_evidence"
            reason = f"straddling_or_missing_intervals:{','.join(straddling)}"
        elif above:
            decision = "inspect_above_threshold"
            reason = f"intervals_strictly_above_threshold:{','.join(above)}"
        else:
            decision = "continue_operation"
            reason = "all_intervals_strictly_below_threshold"

        return {
            "authority": False,
            "decision": decision,
            "reason": reason,
            "statuses": statuses,
            "straddling_parameters": straddling,
            "above_parameters": above,
            "below_parameters": below,
            "details": details,
        }


__all__ = [
    "ExactInterval",
    "ModeSignature",
    "ObservabilityConeVerifier",
    "ProbeOption",
    "standard_confound_modes",
]
