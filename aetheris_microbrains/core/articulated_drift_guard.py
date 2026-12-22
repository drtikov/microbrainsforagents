"""Articulated Contact Guard & Spatiotemporal Drift Verifier (pure stdlib).

Provides two deterministic embodied safety primitives:
  1. ``ArticulatedContactGuard``: Enforces joint limits, torque ceilings,
     material-aware force limits (rigid/compliant/fragile), and pinch-point
     clearances on external articulated fixtures (doors, drawers, valves).
  2. ``SpatiotemporalDriftVerifier``: Computes exact 3D AABB IoU and velocity
     residuals between predicted and observed 4D tracks, widening conformal
     safety margins or triggering fail-closed ``SAFE_HOLD`` on drift spikes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

_MATERIAL_FORCE_SCALE: Dict[str, float] = {
    "rigid": 1.0,
    "compliant": 0.5,
    "fragile": 0.25,
}

AABB3D = Tuple[Tuple[float, float, float], Tuple[float, float, float]]


@dataclass(frozen=True)
class ArticulatedFixtureSpec:
    fixture_id: str
    joint_type: str  # "revolute" | "prismatic"
    q_min: float
    q_max: float
    max_force_n: float = 60.0
    max_torque_nm: float = 15.0
    pinch_clearance_m: float = 0.025
    material_class: str = "rigid"  # "rigid" | "compliant" | "fragile"

    def effective_max_force_n(self) -> float:
        scale = _MATERIAL_FORCE_SCALE.get(str(self.material_class).strip().lower(), 0.5)
        return float(self.max_force_n) * scale


class ArticulatedContactGuard:
    """Enforces safe interaction envelopes on articulated fixtures and compliant objects."""

    def __init__(self, specs: Optional[Mapping[str, ArticulatedFixtureSpec]] = None) -> None:
        self._specs: Dict[str, ArticulatedFixtureSpec] = dict(specs or {})

    def register(self, spec: ArticulatedFixtureSpec) -> None:
        if spec.q_min >= spec.q_max:
            raise ValueError(f"Invalid fixture range for {spec.fixture_id}: {spec.q_min} >= {spec.q_max}")
        self._specs[spec.fixture_id] = spec

    def evaluate_interaction(
        self,
        fixture_id: str,
        *,
        q_current: float,
        q_target: float,
        applied_force_n: float = 0.0,
        applied_torque_nm: float = 0.0,
        min_pinch_distance_m: float = 1.0,
    ) -> Dict[str, Any]:
        spec = self._specs.get(fixture_id)
        if spec is None:
            return {
                "allowed": False,
                "action": "DENY",
                "reason": f"unknown_fixture:{fixture_id}",
                "fixture_id": fixture_id,
            }
        nums = (q_current, q_target, applied_force_n, applied_torque_nm, min_pinch_distance_m)
        if not all(math.isfinite(float(x)) for x in nums):
            return {
                "allowed": False,
                "action": "DENY",
                "reason": "non_finite_interaction_input",
                "fixture_id": fixture_id,
            }
        if float(min_pinch_distance_m) < float(spec.pinch_clearance_m):
            return {
                "allowed": False,
                "action": "DENY",
                "reason": f"pinch_hazard:{min_pinch_distance_m:.4f}<{spec.pinch_clearance_m:.4f}",
                "fixture_id": fixture_id,
                "projected_q_target": float(q_current),
                "projected_force_n": 0.0,
                "projected_torque_nm": 0.0,
            }

        force_limit = spec.effective_max_force_n()
        torque_limit = float(spec.max_torque_nm)
        proj_q = min(float(spec.q_max), max(float(spec.q_min), float(q_target)))
        proj_force = min(force_limit, max(-force_limit, float(applied_force_n)))
        proj_torque = min(torque_limit, max(-torque_limit, float(applied_torque_nm)))
        clamped_reasons: List[str] = []
        if abs(proj_q - float(q_target)) > 1e-9:
            clamped_reasons.append("joint_limit")
        if abs(proj_force - float(applied_force_n)) > 1e-9:
            clamped_reasons.append(f"material_force_limit:{spec.material_class}")
        if abs(proj_torque - float(applied_torque_nm)) > 1e-9:
            clamped_reasons.append("torque_limit")

        action = "CLAMP" if clamped_reasons else "ALLOW"
        return {
            "allowed": True,
            "action": action,
            "reason": ",".join(clamped_reasons) if clamped_reasons else "within_envelope",
            "fixture_id": fixture_id,
            "effective_max_force_n": round(force_limit, 4),
            "projected_q_target": round(proj_q, 6),
            "projected_force_n": round(proj_force, 6),
            "projected_torque_nm": round(proj_torque, 6),
        }


def aabb_iou_3d(box_a: AABB3D, box_b: AABB3D) -> float:
    """Compute exact 3D IoU between two axis-aligned bounding boxes ``((x0,y0,z0),(x1,y1,z1))``."""
    (ax0, ay0, az0), (ax1, ay1, az1) = box_a
    (bx0, by0, bz0), (bx1, by1, bz1) = box_b
    coords = (ax0, ay0, az0, ax1, ay1, az1, bx0, by0, bz0, bx1, by1, bz1)
    if not all(math.isfinite(float(c)) for c in coords):
        return 0.0
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    iz = max(0.0, min(az1, bz1) - max(az0, bz0))
    inter = ix * iy * iz
    vol_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0) * max(0.0, az1 - az0)
    vol_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0) * max(0.0, bz1 - bz0)
    union = vol_a + vol_b - inter
    if union <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter / union))


class SpatiotemporalDriftVerifier:
    """Verifies 4D predicted-vs-observed object track consistency across control ticks."""

    def __init__(
        self,
        *,
        widen_iou_threshold: float = 0.75,
        hold_iou_threshold: float = 0.40,
        widen_vel_threshold_mps: float = 0.25,
        hold_vel_threshold_mps: float = 0.80,
    ) -> None:
        if any(
            type(x) not in (int, float)
            for x in (
                widen_iou_threshold,
                hold_iou_threshold,
                widen_vel_threshold_mps,
                hold_vel_threshold_mps,
            )
        ):
            raise ValueError("thresholds must be numeric")
        self.widen_iou_threshold = float(widen_iou_threshold)
        self.hold_iou_threshold = float(hold_iou_threshold)
        self.widen_vel_threshold_mps = float(widen_vel_threshold_mps)
        self.hold_vel_threshold_mps = float(hold_vel_threshold_mps)

    def evaluate_tick(
        self,
        predicted_tracks: Mapping[str, Mapping[str, Any]],
        observed_tracks: Mapping[str, Mapping[str, Any]],
        *,
        observed_at_s: Optional[float] = None,
        predicted_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        max_staleness_s: float = 0.25,
        sensor_healthy: bool = True,
        predictor_healthy: bool = True,
        expected_min_objects: int = 0,
        empty_scene_confirmed: bool = False,
        strict: bool = False,
        predicted_frame=None,
        observed_frame=None,
        predicted_clock=None,
        observed_clock=None,
        now_clock=None,
    ) -> Dict[str, Any]:
        mode = "strict" if strict else "offline"
        status = dict(profile=mode, timed=now_s is not None, per_track={})

        def hold(reason):
            return dict(
                status,
                ok=False,
                action="SAFE_HOLD",
                reason=reason,
                min_iou_3d=0.0,
                max_vel_residual_mps=None,
                drift_score=1.0,
                recommended_margin_scale=3.0,
            )

        def scalar(x):
            return type(x) in (float, int) and abs(x) <= 1e100 and math.isfinite(x)

        def vector(x):
            return isinstance(x, (tuple, list)) and len(x) == 3 and all(map(scalar, x))

        if not all(
            type(v) is bool
            for v in (strict, sensor_healthy, predictor_healthy, empty_scene_confirmed)
        ):
            return hold("invalid_flags")
        if not sensor_healthy or not predictor_healthy:
            return hold("sensor_or_predictor_unhealthy")
        if not (
            0 < self.hold_iou_threshold <= self.widen_iou_threshold <= 1
            and 0 <= self.widen_vel_threshold_mps <= self.hold_vel_threshold_mps
            and scalar(self.hold_vel_threshold_mps)
            and self.hold_vel_threshold_mps > 0
            and scalar(max_staleness_s)
            and max_staleness_s >= 0
        ):
            return hold("invalid_thresholds")
        if type(expected_min_objects) is not int or expected_min_objects < 0:
            return hold("invalid_object_count")
        for label, values in (
            ("frame", (observed_frame, predicted_frame)),
            ("clock", (observed_clock, predicted_clock, now_clock)),
        ):
            if strict or any(v is not None for v in values):
                if not all(
                    isinstance(v, str) and v.strip() and v == values[0] for v in values
                ):
                    return hold("incompatible_" + label)
        if (
            now_s is not None
            or strict
            or observed_at_s is not None
            or predicted_at_s is not None
        ):
            if not scalar(now_s):
                return hold("invalid_clock")
            for label, stamp in (
                ("observation", observed_at_s),
                ("prediction", predicted_at_s),
            ):
                if not strict and label == "prediction" and stamp is None:
                    continue
                if not scalar(stamp):
                    return hold("invalid_" + label + "_timestamp")
                if not 0 <= now_s - stamp <= max_staleness_s:
                    return hold("stale_" + label)
        streams = (predicted_tracks, observed_tracks)
        if not all(
            isinstance(s, Mapping) and all(isinstance(k, str) and k for k in s)
            for s in streams
        ):
            return hold("invalid_tracks")
        if len(observed_tracks) < expected_min_objects:
            return hold("missing_expected_objects")
        ids = sorted(set(predicted_tracks) | set(observed_tracks))
        if not ids and not empty_scene_confirmed:
            return hold("unconfirmed_empty_streams_possible_blackout")
        min_iou, max_vres = 1.0, 0.0
        errors = []
        for tid in ids:
            velocities = []
            boxes = []
            invalid = []
            for name, tracks in zip(("prediction", "observation"), streams):
                track = tracks.get(tid)
                if not isinstance(track, Mapping):
                    invalid.append("missing_" + name)
                    continue
                box = track.get("aabb")
                vel = track.get("vel")
                if vel is None and (
                    track.get("stationary") is True
                    or (not strict and "vel" not in track)
                ):
                    vel = (0.0, 0.0, 0.0)
                if not vector(vel):
                    invalid.append("invalid_" + name + "_velocity")
                if not (
                    isinstance(box, (tuple, list))
                    and len(box) == 2
                    and all(map(vector, box))
                    and all(lo < hi for lo, hi in zip(*box))
                ):
                    invalid.append("invalid_" + name + "_box")
                boxes.append(box)
                velocities.append(vel)
            if invalid:
                errors.extend(invalid)
                status["per_track"][tid] = dict(
                    errors=invalid, iou_3d=None, vel_residual_mps=None
                )
                continue
            iou = aabb_iou_3d(*boxes)
            vres = math.dist(*velocities)
            status["per_track"][tid] = dict(
                iou_3d=round(iou, 4), vel_residual_mps=round(vres, 4)
            )
            min_iou = min(min_iou, iou)
            max_vres = max(max_vres, vres)
        if errors:
            return hold(errors[0])
        score = round(
            min(1.0, max(1.0 - min_iou, max_vres / self.hold_vel_threshold_mps)), 4
        )
        if min_iou < self.hold_iou_threshold or max_vres > self.hold_vel_threshold_mps:
            action, scale = "SAFE_HOLD", 3.0
        elif (
            min_iou < self.widen_iou_threshold
            or max_vres > self.widen_vel_threshold_mps
        ):
            action, scale = "WIDEN_MARGIN", round(1.0 + 2.0 * score, 4)
        else:
            action, scale = "ALLOW", 1.0
        return dict(
            status,
            ok=action != "SAFE_HOLD",
            action=action,
            min_iou_3d=round(min_iou, 4),
            max_vel_residual_mps=round(max_vres, 4),
            drift_score=score,
            reason="empty_scene_confirmed" if not ids else action.lower(),
            recommended_margin_scale=scale,
        )


__all__ = [
    "AABB3D",
    "ArticulatedContactGuard",
    "ArticulatedFixtureSpec",
    "SpatiotemporalDriftVerifier",
    "aabb_iou_3d",
]
