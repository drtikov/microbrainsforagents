"""Fiducial Spatial Permanence, Skew-Interval Overlap & Hysteretic Episode Mirror (pure stdlib).

Separates camera decalibration, world-model revisit hallucination, and genuine
physical state transitions; evaluates hazard/presence window overlap under
bounded or unknown clock skew; and mirrors the ``#![no_std]`` four-phase
hysteretic episode automaton in ``rust/aetheris-rt-core/src/episode_hysteresis.rs``.

Zero NumPy, zero bare ``assert`` statements.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .temporal_evidence import finite


def _euclid(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("pose coordinates must be equal-length non-empty sequences")
    total = 0.0
    for x, y in zip(a, b):
        if not (finite(x) and finite(y)):
            raise ValueError("pose coordinates must be finite numbers")
        total += (float(x) - float(y)) ** 2
    return math.sqrt(total)


class FiducialPermanenceGuard:
    """Distinguishes sensor decalibration, world-model drift, and real state transitions."""

    @staticmethod
    def evaluate_revisit(
        *,
        baseline_fiducials: Mapping[str, Sequence[float]],
        revisit_fiducials: Mapping[str, Sequence[float]],
        baseline_static_states: Mapping[str, Any],
        revisit_static_states: Mapping[str, Any],
        calibration_tol: float = 0.05,
        intervening_actuation: bool = False,
        source_mode: str = "live",
        independent_camera_fiducials_aligned: Optional[bool] = None,
        independent_camera_shows_hazard: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Classify multi-pass inspection changes using fixed fiducial anchors."""
        if not finite(calibration_tol) or calibration_tol < 0:
            raise ValueError("calibration_tol must be finite and >= 0")
        if not baseline_fiducials or not revisit_fiducials:
            return {
                "authority": False,
                "status": "MISSING_FIDUCIAL_ANCHORS",
                "decision": "escalate",
                "safety_zone_clear_allowed": False,
                "shifted_fiducials": [],
                "mutated_static_states": [],
            }

        shifted_fiducials: List[str] = []
        max_shift = 0.0
        for fid, base_pose in sorted(baseline_fiducials.items()):
            rev_pose = revisit_fiducials.get(fid)
            if rev_pose is None:
                shifted_fiducials.append(fid)
                continue
            dist = _euclid(base_pose, rev_pose)
            max_shift = max(max_shift, dist)
            if dist > calibration_tol:
                shifted_fiducials.append(fid)

        mutated_static: List[str] = sorted(
            k
            for k in set(baseline_static_states.keys()) | set(revisit_static_states.keys())
            if baseline_static_states.get(k) != revisit_static_states.get(k)
        )

        # 1. Primary camera fiducials shifted -> calibration fault
        if shifted_fiducials:
            clear_allowed = bool(
                independent_camera_fiducials_aligned is True
                and independent_camera_shows_hazard is False
            )
            return {
                "authority": False,
                "status": "SENSOR_CALIBRATION_FAULT",
                "decision": "flag_recalibration" if clear_allowed else "escalate",
                "safety_zone_clear_allowed": clear_allowed,
                "shifted_fiducials": shifted_fiducials,
                "max_fiducial_shift": round(max_shift, 6),
                "mutated_static_states": mutated_static,
            }

        # 2. Unexplained static mutation in simulated/world-model rollout -> generator drift
        if mutated_static and not intervening_actuation and source_mode != "live":
            return {
                "authority": False,
                "status": "WORLD_MODEL_REVISIT_DRIFT",
                "decision": "deny_invalid_rollout_evidence",
                "safety_zone_clear_allowed": False,
                "shifted_fiducials": [],
                "max_fiducial_shift": round(max_shift, 6),
                "mutated_static_states": mutated_static,
            }

        # 3. Aligned fiducials with static change in live inspection -> genuine physical transition
        if mutated_static:
            return {
                "authority": False,
                "status": "GENUINE_PHYSICAL_STATE_CHANGE",
                "decision": "record_state_transition",
                "safety_zone_clear_allowed": False,
                "shifted_fiducials": [],
                "max_fiducial_shift": round(max_shift, 6),
                "mutated_static_states": mutated_static,
            }

        return {
            "authority": False,
            "status": "REVISIT_PERMANENCE_CONFIRMED",
            "decision": "allow",
            "safety_zone_clear_allowed": True,
            "shifted_fiducials": [],
            "max_fiducial_shift": round(max_shift, 6),
            "mutated_static_states": [],
        }


class SkewIntervalAlgebra:
    """Evaluates half-open temporal overlap under bounded or unknown clock skew."""

    @staticmethod
    def classify_overlap(
        window_a: Tuple[float, float],
        window_b: Tuple[float, float],
        *,
        max_clock_skew_s: Optional[float],
    ) -> Dict[str, Any]:
        """Classify overlap between ``window_a`` (reference) and ``window_b`` (shifted by ``|d| <= max_clock_skew_s``).

        If ``max_clock_skew_s`` is ``None`` or infinite, returns ``CLOCK_SKEW_INDETERMINATE``.
        """
        a1, a2 = float(window_a[0]), float(window_a[1])
        b1, b2 = float(window_b[0]), float(window_b[1])
        if not all(finite(v) for v in (a1, a2, b1, b2)) or a1 >= a2 or b1 >= b2:
            raise ValueError("windows must be finite half-open intervals with start < end")
        if max_clock_skew_s is None or (isinstance(max_clock_skew_s, float) and math.isinf(max_clock_skew_s)):
            return {
                "authority": False,
                "status": "CLOCK_SKEW_INDETERMINATE",
                "decision": "hold_open_for_review",
                "definite_overlap_s": 0.0,
                "possible_overlap": True,
            }
        if not finite(max_clock_skew_s) or max_clock_skew_s < 0:
            raise ValueError("max_clock_skew_s must be non-negative finite float or None")
        skew = float(max_clock_skew_s)

        # Worst-case non-overlap: shifting b by up to +-skew separates it from a
        min_overlap = min(a2, b2 - skew) - max(a1, b1 + skew)
        # Check if shifting b towards a can ever make them overlap:
        # shifted b is [b1 + d, b2 + d] for d in [-skew, +skew] -> union is [b1 - skew, b2 + skew]
        max_possible_overlap = min(a2, b2 + skew) - max(a1, b1 - skew)

        if min_overlap > 0.0:
            # Verify across both extreme shifts that overlap persists strictly > 0
            ov_lo = min(a2, b2 - skew) - max(a1, b1 - skew)
            ov_hi = min(a2, b2 + skew) - max(a1, b1 + skew)
            guaranteed = min(ov_lo, ov_hi)
            if guaranteed > 0.0:
                return {
                    "authority": False,
                    "status": "CERTIFIED_OVERLAP",
                    "decision": "escalate_confirmed_hazard",
                    "definite_overlap_s": round(guaranteed, 6),
                    "possible_overlap": True,
                }
        if max_possible_overlap <= 0.0:
            return {
                "authority": False,
                "status": "CERTIFIED_DISJOINT",
                "decision": "allow_no_overlap",
                "definite_overlap_s": 0.0,
                "possible_overlap": False,
            }
        return {
            "authority": False,
            "status": "CLOCK_SKEW_INDETERMINATE",
            "decision": "hold_open_for_review",
            "definite_overlap_s": 0.0,
            "possible_overlap": True,
        }


@dataclass
class HystereticEpisodeState:
    """Python mirror of ``rust/aetheris-rt-core/src/episode_hysteresis.rs``."""

    link_reachable: bool = True
    episode_active: bool = False
    critical_trip_latched: bool = False
    maintenance_obligation_open: bool = False
    consecutive_normals: int = 0
    consecutive_criticals: int = 0


class HystereticEpisodeAutomaton:
    """Four-phase hysteretic episode state machine separating link, alarm, trip, and repair."""

    def __init__(
        self,
        *,
        required_normals_to_clear: int = 2,
        required_criticals_to_trip: int = 3,
    ) -> None:
        if (
            isinstance(required_normals_to_clear, bool)
            or not isinstance(required_normals_to_clear, int)
            or required_normals_to_clear < 2
        ):
            raise ValueError("required_normals_to_clear must be int >= 2")
        if (
            isinstance(required_criticals_to_trip, bool)
            or not isinstance(required_criticals_to_trip, int)
            or required_criticals_to_trip < 1
        ):
            raise ValueError("required_criticals_to_trip must be int >= 1")
        self.required_normals_to_clear = required_normals_to_clear
        self.required_criticals_to_trip = required_criticals_to_trip
        self.state = HystereticEpisodeState()

    def step(self, event: str) -> HystereticEpisodeState:
        ev = str(event or "").strip().lower()
        st = self.state
        if ev == "disconnect":
            st.link_reachable = False
            st.consecutive_normals = 0
            st.consecutive_criticals = 0
        elif ev == "reconnect":
            st.link_reachable = True
            # Reconnect establishes reachability only; counters stay reset until fresh samples arrive
            st.consecutive_normals = 0
            st.consecutive_criticals = 0
        elif ev == "alarm_sample":
            st.link_reachable = True
            st.episode_active = True
            st.maintenance_obligation_open = True
            st.consecutive_normals = 0
            st.consecutive_criticals = 0
        elif ev == "critical_sample":
            st.link_reachable = True
            st.episode_active = True
            st.maintenance_obligation_open = True
            st.consecutive_normals = 0
            st.consecutive_criticals += 1
            if st.consecutive_criticals >= self.required_criticals_to_trip:
                st.critical_trip_latched = True
        elif ev == "normal_sample":
            st.link_reachable = True
            st.consecutive_criticals = 0
            st.consecutive_normals += 1
            if st.episode_active and st.consecutive_normals >= self.required_normals_to_clear:
                st.episode_active = False
            # Maintenance obligation is NEVER cleared by normal samples alone
        elif ev == "authenticated_repair_receipt":
            st.maintenance_obligation_open = False
            if not st.episode_active:
                st.critical_trip_latched = False
                st.consecutive_criticals = 0
        else:
            raise ValueError(f"unsupported episode event: {event!r}")
        return HystereticEpisodeState(
            link_reachable=st.link_reachable,
            episode_active=st.episode_active,
            critical_trip_latched=st.critical_trip_latched,
            maintenance_obligation_open=st.maintenance_obligation_open,
            consecutive_normals=st.consecutive_normals,
            consecutive_criticals=st.consecutive_criticals,
        )


__all__ = [
    "FiducialPermanenceGuard",
    "HystereticEpisodeAutomaton",
    "HystereticEpisodeState",
    "SkewIntervalAlgebra",
]
