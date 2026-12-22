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
    ) -> Dict[str, Any]:
        if not sensor_healthy or not predictor_healthy:
            return {
                "ok": False,
                "action": "SAFE_HOLD",
                "reason": "sensor_or_predictor_unhealthy",
                "min_iou_3d": 0.0,
                "max_vel_residual_mps": None,
                "drift_score": 1.0,
                "recommended_margin_scale": 3.0,
                "per_track": {},
            }

        if now_s is not None:
            if not math.isfinite(float(now_s)):
                return {
                    "ok": False,
                    "action": "SAFE_HOLD",
                    "reason": "non_finite_clock",
                    "min_iou_3d": 0.0,
                    "max_vel_residual_mps": None,
                    "drift_score": 1.0,
                    "recommended_margin_scale": 3.0,
                    "per_track": {},
                }
            if observed_at_s is None or not math.isfinite(float(observed_at_s)):
                return {
                    "ok": False,
                    "action": "SAFE_HOLD",
                    "reason": "missing_or_invalid_observation_timestamp",
                    "min_iou_3d": 0.0,
                    "max_vel_residual_mps": None,
                    "drift_score": 1.0,
                    "recommended_margin_scale": 3.0,
                    "per_track": {},
                }
            obs_age = float(now_s) - float(observed_at_s)
            if obs_age > float(max_staleness_s) or obs_age < -1.0:
                return {
                    "ok": False,
                    "action": "SAFE_HOLD",
                    "reason": f"stale_observation:{obs_age:.4f}s",
                    "min_iou_3d": 0.0,
                    "max_vel_residual_mps": None,
                    "drift_score": 1.0,
                    "recommended_margin_scale": 3.0,
                    "per_track": {},
                }
            if predicted_at_s is not None:
                if not math.isfinite(float(predicted_at_s)):
                    return {
                        "ok": False,
                        "action": "SAFE_HOLD",
                        "reason": "invalid_prediction_timestamp",
                        "min_iou_3d": 0.0,
                        "max_vel_residual_mps": None,
                        "drift_score": 1.0,
                        "recommended_margin_scale": 3.0,
                        "per_track": {},
                    }
                pred_age = float(now_s) - float(predicted_at_s)
                if pred_age > float(max_staleness_s) or pred_age < -1.0:
                    return {
                        "ok": False,
                        "action": "SAFE_HOLD",
                        "reason": f"stale_prediction:{pred_age:.4f}s",
                        "min_iou_3d": 0.0,
                        "max_vel_residual_mps": None,
                        "drift_score": 1.0,
                        "recommended_margin_scale": 3.0,
                        "per_track": {},
                    }

        if int(expected_min_objects) > 0 and len(observed_tracks) < int(expected_min_objects):
            return {
                "ok": False,
                "action": "SAFE_HOLD",
                "reason": f"missing_expected_objects:{len(observed_tracks)}<{int(expected_min_objects)}",
                "min_iou_3d": 0.0,
                "max_vel_residual_mps": None,
                "drift_score": 1.0,
                "recommended_margin_scale": 3.0,
                "per_track": {},
            }

        track_ids = sorted(set(predicted_tracks.keys()) | set(observed_tracks.keys()))
        if not track_ids:
            if not empty_scene_confirmed:
                return {
                    "ok": False,
                    "action": "SAFE_HOLD",
                    "reason": "unconfirmed_empty_streams_possible_blackout",
                    "min_iou_3d": 0.0,
                    "max_vel_residual_mps": None,
                    "drift_score": 1.0,
                    "recommended_margin_scale": 3.0,
                    "per_track": {},
                }
            return {
                "ok": True,
                "action": "ALLOW",
                "reason": "empty_scene_confirmed",
                "min_iou_3d": 1.0,
                "max_vel_residual_mps": 0.0,
                "drift_score": 0.0,
                "recommended_margin_scale": 1.0,
                "per_track": {},
            }

        per_track: Dict[str, Dict[str, float]] = {}
        min_iou = 1.0
        max_vres = 0.0
        non_finite = False

        for tid in track_ids:
            pt = predicted_tracks.get(tid)
            ot = observed_tracks.get(tid)
            if pt is None or ot is None:
                per_track[tid] = {"iou_3d": 0.0, "vel_residual_mps": self.hold_vel_threshold_mps + 1.0}
                min_iou = 0.0
                max_vres = max(max_vres, self.hold_vel_threshold_mps + 1.0)
                continue
            pa = pt.get("aabb")
            oa = ot.get("aabb")
            pv = pt.get("vel") or (0.0, 0.0, 0.0)
            ov = ot.get("vel") or (0.0, 0.0, 0.0)
            if not (all(math.isfinite(float(x)) for x in pv) and all(math.isfinite(float(x)) for x in ov)):
                non_finite = True
                per_track[tid] = {"iou_3d": 0.0, "vel_residual_mps": float("inf")}
                min_iou = 0.0
                continue
            iou = aabb_iou_3d(pa, oa) if (pa is not None and oa is not None) else 0.0
            vres = math.sqrt(
                (float(pv[0]) - float(ov[0])) ** 2
                + (float(pv[1]) - float(ov[1])) ** 2
                + (float(pv[2]) - float(ov[2])) ** 2
            )
            per_track[tid] = {"iou_3d": round(iou, 4), "vel_residual_mps": round(vres, 4)}
            min_iou = min(min_iou, iou)
            max_vres = max(max_vres, vres)

        if non_finite:
            return {
                "ok": False,
                "action": "SAFE_HOLD",
                "reason": "non_finite_track_state",
                "min_iou_3d": 0.0,
                "max_vel_residual_mps": None,
                "drift_score": 1.0,
                "recommended_margin_scale": 3.0,
                "per_track": per_track,
            }

        iou_drift = max(0.0, 1.0 - min_iou)
        vel_drift = min(1.0, max_vres / max(1e-6, self.hold_vel_threshold_mps))
        drift_score = round(min(1.0, max(iou_drift, vel_drift)), 4)

        if min_iou < self.hold_iou_threshold or max_vres > self.hold_vel_threshold_mps:
            action = "SAFE_HOLD"
            margin_scale = 3.0
            ok = False
        elif min_iou < self.widen_iou_threshold or max_vres > self.widen_vel_threshold_mps:
            action = "WIDEN_MARGIN"
            margin_scale = round(min(3.0, 1.0 + 2.0 * drift_score), 4)
            ok = True
        else:
            action = "ALLOW"
            margin_scale = 1.0
            ok = True

        return {
            "ok": ok,
            "action": action,
            "min_iou_3d": round(min_iou, 4),
            "max_vel_residual_mps": round(max_vres, 4),
            "drift_score": drift_score,
            "recommended_margin_scale": margin_scale,
            "per_track": per_track,
        }


__all__ = [
    "AABB3D",
    "ArticulatedContactGuard",
    "ArticulatedFixtureSpec",
    "SpatiotemporalDriftVerifier",
    "aabb_iou_3d",
]
