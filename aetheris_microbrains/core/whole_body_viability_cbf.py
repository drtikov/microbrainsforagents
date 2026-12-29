"""Thermal/friction-derated multi-step braking viability CBF & 3D swept-capsule geometry (pure stdlib).

Mirrors `rust/aetheris-rt-core/src/viability_and_capsules.rs`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def evaluate_braking_viability(
    *,
    clearance_m: float,
    epistemic_margin_m: float,
    approach_vel_m_s: float,
    latency_s: float,
    a_nominal_m_s2: float,
    thermal_scale: float = 1.0,
    friction_scale: float = 1.0,
) -> Dict[str, Any]:
    """Check whether guaranteed derated braking stops the robot before breaching epistemic clearance."""
    inputs = (
        clearance_m,
        epistemic_margin_m,
        approach_vel_m_s,
        latency_s,
        a_nominal_m_s2,
        thermal_scale,
        friction_scale,
    )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in inputs):
        return {"viable": False, "stopping_distance_m": math.inf, "margin_m": -1.0, "reason": "nonfinite_input"}

    clr = float(clearance_m)
    epi = float(epistemic_margin_m)
    vel = float(approach_vel_m_s)
    lat = float(latency_s)
    anom = float(a_nominal_m_s2)
    t_s = float(thermal_scale)
    f_s = float(friction_scale)

    if clr <= 0.0 or epi < 0.0 or lat < 0.0 or anom <= 0.0:
        return {"viable": False, "stopping_distance_m": math.inf, "margin_m": -1.0, "reason": "invalid_braking_params"}
    if not (0.0 < t_s <= 1.0) or not (0.0 < f_s <= 1.0):
        return {"viable": False, "stopping_distance_m": math.inf, "margin_m": -1.0, "reason": "invalid_derating_scale"}

    a_eff = anom * t_s * f_s
    if vel <= 0.0:
        margin = clr - epi
        return {
            "viable": margin >= 0.0,
            "a_eff_m_s2": round(a_eff, 6),
            "stopping_distance_m": 0.0,
            "margin_m": round(margin, 6),
            "max_safe_approach_vel_m_s": round(
                max(0.0, -a_eff * lat + math.sqrt((a_eff * lat) ** 2 + 2.0 * a_eff * max(0.0, margin))), 6
            ),
            "reason": "ok" if margin >= 0.0 else "clearance_below_epistemic_margin",
        }

    d_stop = vel * lat + (vel * vel) / (2.0 * a_eff)
    h_viable = clr - epi - d_stop
    avail = max(0.0, clr - epi)
    v_safe = max(0.0, -a_eff * lat + math.sqrt((a_eff * lat) ** 2 + 2.0 * a_eff * avail))
    return {
        "viable": h_viable >= 0.0,
        "a_eff_m_s2": round(a_eff, 6),
        "stopping_distance_m": round(d_stop, 6),
        "margin_m": round(h_viable, 6),
        "max_safe_approach_vel_m_s": round(v_safe, 6),
        "reason": "ok" if h_viable >= 0.0 else "braking_viability_violated",
    }


def _sub3(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def capsule_pair_clearance_m(
    a0: Sequence[float],
    a1: Sequence[float],
    ra: float,
    b0: Sequence[float],
    b1: Sequence[float],
    rb: float,
) -> Optional[Dict[str, Any]]:
    """Exact 3D segment-to-segment capsule clearance and separating unit normal."""
    if len(a0) != 3 or len(a1) != 3 or len(b0) != 3 or len(b1) != 3:
        return None
    flat = [*a0, *a1, *b0, *b1, ra, rb]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in flat):
        return None
    if float(ra) < 0.0 or float(rb) < 0.0:
        return None

    d1 = _sub3(a1, a0)
    d2 = _sub3(b1, b0)
    r = _sub3(a0, b0)
    a = _dot3(d1, d1)
    e = _dot3(d2, d2)
    f = _dot3(d2, r)
    eps = 1e-12

    if a <= eps and e <= eps:
        s, t = 0.0, 0.0
    elif a <= eps:
        s, t = 0.0, _clamp01(f / e)
    else:
        c = _dot3(d1, r)
        if e <= eps:
            s, t = _clamp01(-c / a), 0.0
        else:
            b = _dot3(d1, d2)
            denom = a * e - b * b
            s = _clamp01((b * f - c * e) / denom) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = _clamp01(-c / a)
            elif t > 1.0:
                t = 1.0
                s = _clamp01((b - c) / a)

    c1 = (float(a0[0]) + d1[0] * s, float(a0[1]) + d1[1] * s, float(a0[2]) + d1[2] * s)
    c2 = (float(b0[0]) + d2[0] * t, float(b0[1]) + d2[1] * t, float(b0[2]) + d2[2] * t)
    diff = _sub3(c1, c2)
    dist = math.sqrt(max(0.0, _dot3(diff, diff)))
    normal = (diff[0] / dist, diff[1] / dist, diff[2] / dist) if dist > eps else (0.0, 0.0, 1.0)
    clearance = dist - (float(ra) + float(rb))
    return {
        "clearance_m": round(clearance, 9),
        "center_distance_m": round(dist, 9),
        "normal": [round(n, 9) for n in normal],
        "collision": clearance <= 0.0,
    }


def compute_capsule_cbf_halfspaces(
    pairs: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 4.0,
) -> Dict[str, Any]:
    """Build CBF halfspace constraints `(n^T v >= -alpha * h)` from capsule pairs."""
    constraints: List[Dict[str, Any]] = []
    any_collision = False
    for pair in pairs:
        res = capsule_pair_clearance_m(
            pair["a0"],
            pair["a1"],
            pair["ra"],
            pair["b0"],
            pair["b1"],
            pair["rb"],
        )
        if res is None:
            return {"valid": False, "collision": True, "constraints": [], "reason": "invalid_capsule_geometry"}
        any_collision = any_collision or bool(res["collision"])
        constraints.append(
            {
                "name": str(pair.get("name", "capsule_pair")),
                "normal": res["normal"],
                "clearance_m": res["clearance_m"],
                "rhs_min_normal_vel_m_s": round(-float(alpha) * res["clearance_m"], 9),
                "collision": res["collision"],
            }
        )
    return {
        "valid": True,
        "collision": any_collision,
        "constraints": constraints,
        "reason": "collision_detected" if any_collision else "ok",
    }
