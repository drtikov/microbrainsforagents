"""Tier-0 Contact-Rich Robotics: Exact Convex Support Hull, Friction Pyramid, Bimanual Squeeze & Sloshing (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (all invariants remain active under
``python -O``), failing closed on booleans, NaN, and Inf:
  1. :func:`convex_hull_2d` & :func:`signed_polygon_margin`: Andrew's monotone-chain
     2D convex hull and exact signed inward distance to CCW hull edges.
  2. :class:`ConvexSupportAndWrenchVerifier`: Payload-coupled 3D-LIPM Capture Point
     margin, slope-derated Coulomb friction-pyramid limits, and sole CoP/ZMP
     tipping-moment bounds.
  3. :class:`BimanualClosedChainAndSloshingGuard`: Closed-chain span closure,
     internal squeeze/shear/torsion crush-vs-slip bounds, and open-vessel liquid
     sloshing acceleration cap.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_GRAVITY_MPS2 = 9.81
Point2D = Tuple[float, float]


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _check_finite(val: Any, label: str) -> float:
    if not _is_finite(val):
        raise ValueError(f"{label} must be a finite number")
    return float(val)


def _check_vec(seq: Sequence[Any], dim: int, label: str) -> Tuple[float, ...]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)) or len(seq) != dim:
        raise ValueError(f"{label} must be a sequence of length {dim}")
    return tuple(_check_finite(x, f"{label}[{i}]") for i, x in enumerate(seq))


def _cross2(o: Point2D, a: Point2D, b: Point2D) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_2d(points: Sequence[Sequence[Any]]) -> List[Point2D]:
    """Compute CCW 2D convex hull using Andrew's monotone-chain algorithm."""
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)) or not points:
        raise ValueError("points must be a non-empty sequence of 2D coordinates")
    pts_set = {
        (_check_finite(p[0], f"points[{i}][0]"), _check_finite(p[1], f"points[{i}][1]"))
        for i, p in enumerate(points)
        if isinstance(p, Sequence) and not isinstance(p, (str, bytes)) and len(p) >= 2
    }
    if len(pts_set) != len({(float(p[0]), float(p[1])) for p in points if len(p) >= 2}) or not pts_set:
        raise ValueError("invalid 2D point entries")
    pts = sorted(pts_set)
    if len(pts) <= 2:
        return pts

    lower: List[Point2D] = []
    for p in pts:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: List[Point2D] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def signed_polygon_margin(point_xy: Sequence[Any], hull_vertices: Sequence[Point2D]) -> float:
    """Compute exact signed inward Euclidean distance from ``point_xy`` to a CCW convex hull.

    Returns ``> 0`` strictly inside, ``0`` on boundary, and ``< 0`` outside.
    """
    px, py = _check_finite(point_xy[0], "point_xy[0]"), _check_finite(point_xy[1], "point_xy[1]")
    if not hull_vertices:
        return -math.inf
    if len(hull_vertices) == 1:
        vx, vy = hull_vertices[0]
        return -math.hypot(px - vx, py - vy)
    if len(hull_vertices) == 2:
        (ax, ay), (bx, by) = hull_vertices[0], hull_vertices[1]
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-18:
            return -math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
        return -math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    min_signed_dist = math.inf
    n = len(hull_vertices)
    for i in range(n):
        ax, ay = hull_vertices[i]
        bx, by = hull_vertices[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        # Left-hand inward normal for CCW edge (a -> b) is (-ey, ex) / elen
        d_in = ((px - ax) * (-ey) + (py - ay) * ex) / elen
        if d_in < min_signed_dist:
            min_signed_dist = d_in
    return min_signed_dist if math.isfinite(min_signed_dist) else -math.inf


class ConvexSupportAndWrenchVerifier:
    """Exact convex-hull Capture Point & multi-contact friction-pyramid/CoP wrench verifier."""

    @staticmethod
    def verify_capture_point_and_wrenches(
        *,
        com_xy: Sequence[Any],
        com_vel_xy: Sequence[Any],
        com_z_m: float,
        robot_mass_kg: float,
        contact_vertices_xy: Sequence[Sequence[Any]],
        contact_wrenches: Sequence[Mapping[str, Any]] = (),
        friction_mu: float = 0.6,
        slope_angle_rad: float = 0.0,
        sole_half_length_m: float = 0.09,
        sole_half_width_m: float = 0.045,
        min_normal_force_n: float = 10.0,
        payload_mass_kg: float = 0.0,
        payload_xy: Optional[Sequence[Any]] = None,
        min_dcm_margin_m: float = 0.01,
    ) -> Dict[str, Any]:
        """Verify payload-coupled DCM margin, friction pyramid, and sole CoP moments."""
        try:
            cx, cy = _check_vec(com_xy, 2, "com_xy")
            vx, vy = _check_vec(com_vel_xy, 2, "com_vel_xy")
            z = _check_finite(com_z_m, "com_z_m")
            m_r = _check_finite(robot_mass_kg, "robot_mass_kg")
            mu = _check_finite(friction_mu, "friction_mu")
            slope = _check_finite(slope_angle_rad, "slope_angle_rad")
            dx = _check_finite(sole_half_length_m, "sole_half_length_m")
            dy = _check_finite(sole_half_width_m, "sole_half_width_m")
            fz_min = _check_finite(min_normal_force_n, "min_normal_force_n")
            m_p = _check_finite(payload_mass_kg, "payload_mass_kg")
            min_dcm = _check_finite(min_dcm_margin_m, "min_dcm_margin_m")
            hull = convex_hull_2d(contact_vertices_xy)
        except ValueError as exc:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_CONTACT_INPUT",
                "reason": f"invalid_contact_input:{exc}",
            }

        if z <= 0.05 or m_r <= 0.0 or m_p < 0.0 or mu < 0.0 or dx <= 0.0 or dy <= 0.0 or fz_min <= 0.0:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_CONTACT_BOUNDS",
                "reason": "invalid_physical_contact_bounds",
            }
        if abs(slope) >= math.pi / 2.0:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_SLOPE_ANGLE",
                "reason": "slope_angle_out_of_range",
            }

        # Payload-coupled CoM & Capture Point
        if m_p > 0.0 and payload_xy is not None:
            try:
                px, py = _check_vec(payload_xy, 2, "payload_xy")
            except ValueError as exc:
                return {"authority": False, "allowed": False, "decision": "deny", "reason": str(exc)}
            m_tot = m_r + m_p
            cx_eff = (m_r * cx + m_p * px) / m_tot
            cy_eff = (m_r * cy + m_p * py) / m_tot
        else:
            cx_eff, cy_eff = cx, cy

        omega_0 = math.sqrt(_GRAVITY_MPS2 / z)
        xi_x = cx_eff + vx / omega_0
        xi_y = cy_eff + vy / omega_0
        dcm_margin = signed_polygon_margin((xi_x, xi_y), hull)

        if dcm_margin < min_dcm:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "CAPTURE_POINT_OUTSIDE_SUPPORT",
                "reason": "capture_point_outside_convex_support_polygon",
                "dcm_margin_m": round(dcm_margin, 6),
                "min_dcm_margin_m": min_dcm,
                "capture_point_xy": [round(xi_x, 6), round(xi_y, 6)],
                "hull_vertex_count": len(hull),
            }

        # Slope-derated effective friction & inscribed friction pyramid coefficient
        tan_s = math.tan(abs(slope))
        mu_eff = max(0.0, (mu - tan_s) / (1.0 + mu * tan_s))
        mu_pyr = mu_eff / math.sqrt(2.0)

        for idx, w in enumerate(contact_wrenches):
            if not isinstance(w, Mapping):
                return {"authority": False, "allowed": False, "decision": "deny", "reason": f"invalid_wrench_entry:{idx}"}
            try:
                fx = _check_finite(w.get("fx_n", 0.0), "fx_n")
                fy = _check_finite(w.get("fy_n", 0.0), "fy_n")
                fz = _check_finite(w.get("fz_n", 0.0), "fz_n")
                tx = _check_finite(w.get("tau_x_nm", 0.0), "tau_x_nm")
                ty = _check_finite(w.get("tau_y_nm", 0.0), "tau_y_nm")
            except ValueError as exc:
                return {"authority": False, "allowed": False, "decision": "deny", "reason": str(exc)}

            if fz < fz_min:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "CONTACT_UNLOADING",
                    "reason": "contact_normal_force_unloading_hazard",
                    "contact_index": idx,
                    "fz_n": fz,
                    "min_normal_force_n": fz_min,
                }
            max_shear = mu_pyr * fz
            if abs(fx) > max_shear or abs(fy) > max_shear:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "FRICTION_PYRAMID_VIOLATION",
                    "reason": "coulomb_friction_pyramid_slip_violation",
                    "contact_index": idx,
                    "mu_eff": round(mu_eff, 6),
                    "mu_pyramid": round(mu_pyr, 6),
                    "max_shear_n": round(max_shear, 4),
                    "fx_n": fx,
                    "fy_n": fy,
                }
            if abs(tx) > dy * fz or abs(ty) > dx * fz:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "COP_ZMP_TIPPING",
                    "reason": "contact_cop_zmp_tipping_moment_violation",
                    "contact_index": idx,
                    "max_tau_x_nm": round(dy * fz, 4),
                    "max_tau_y_nm": round(dx * fz, 4),
                    "tau_x_nm": tx,
                    "tau_y_nm": ty,
                }

        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "CONTACT_SUPPORT_VERIFIED",
            "reason": "convex_support_and_wrenches_safe",
            "dcm_margin_m": round(dcm_margin, 6),
            "capture_point_xy": [round(xi_x, 6), round(xi_y, 6)],
            "effective_com_xy": [round(cx_eff, 6), round(cy_eff, 6)],
            "mu_eff": round(mu_eff, 6),
            "mu_pyramid": round(mu_pyr, 6),
            "hull_vertex_count": len(hull),
        }


class BimanualClosedChainAndSloshingGuard:
    """Bimanual internal crush/shear/torsion wrench & open-vessel liquid sloshing verifier."""

    @staticmethod
    def verify_bimanual_wrench_and_sloshing(
        *,
        left_pos_m: Sequence[Any],
        right_pos_m: Sequence[Any],
        nominal_span_m: float,
        left_force_n: Sequence[Any],
        right_force_n: Sequence[Any],
        left_torque_nm: Sequence[Any] = (0.0, 0.0, 0.0),
        right_torque_nm: Sequence[Any] = (0.0, 0.0, 0.0),
        min_squeeze_n: float = 2.0,
        fragile_crush_limit_n: float = 35.0,
        max_internal_shear_n: float = 20.0,
        max_internal_torsion_nm: float = 8.0,
        kinematic_closure_tol_m: float = 0.015,
        horiz_accel_mps2: float = 0.0,
        container_tilt_rad: float = 0.0,
        vessel_freeboard_m: Optional[float] = None,
        vessel_radius_m: Optional[float] = None,
        slosh_safety_factor: float = 1.5,
    ) -> Dict[str, Any]:
        """Verify closed-chain span closure, internal wrench bounds, and sloshing safety."""
        try:
            pl = _check_vec(left_pos_m, 3, "left_pos_m")
            pr = _check_vec(right_pos_m, 3, "right_pos_m")
            fl = _check_vec(left_force_n, 3, "left_force_n")
            fr = _check_vec(right_force_n, 3, "right_force_n")
            tl = _check_vec(left_torque_nm, 3, "left_torque_nm")
            tr = _check_vec(right_torque_nm, 3, "right_torque_nm")
            nom_span = _check_finite(nominal_span_m, "nominal_span_m")
            f_min = _check_finite(min_squeeze_n, "min_squeeze_n")
            f_crush = _check_finite(fragile_crush_limit_n, "fragile_crush_limit_n")
            f_shear_max = _check_finite(max_internal_shear_n, "max_internal_shear_n")
            t_max = _check_finite(max_internal_torsion_nm, "max_internal_torsion_nm")
            tol_span = _check_finite(kinematic_closure_tol_m, "kinematic_closure_tol_m")
            a_horiz = _check_finite(horiz_accel_mps2, "horiz_accel_mps2")
            tilt = _check_finite(container_tilt_rad, "container_tilt_rad")
            sf_slosh = _check_finite(slosh_safety_factor, "slosh_safety_factor")
        except ValueError as exc:
            return {"authority": False, "allowed": False, "decision": "deny", "reason": f"invalid_bimanual_input:{exc}"}

        if nom_span <= 0.0 or tol_span < 0.0 or f_crush < f_min or f_min < 0.0 or sf_slosh < 1.0:
            return {"authority": False, "allowed": False, "decision": "deny", "reason": "invalid_bimanual_bounds"}

        rx, ry, rz = pr[0] - pl[0], pr[1] - pl[1], pr[2] - pl[2]
        span = math.sqrt(rx * rx + ry * ry + rz * rz)
        if span <= 1e-9 or abs(span - nom_span) > tol_span:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "KINEMATIC_CLOSURE_VIOLATION",
                "reason": "bimanual_closed_chain_kinematic_tear",
                "measured_span_m": round(span, 6),
                "nominal_span_m": nom_span,
                "tolerance_m": tol_span,
            }

        ux, uy, uz = rx / span, ry / span, rz / span
        # Internal differential force: positive when pushing inward along u_LR
        fi_x = 0.5 * (fl[0] - fr[0])
        fi_y = 0.5 * (fl[1] - fr[1])
        fi_z = 0.5 * (fl[2] - fr[2])
        internal_squeeze = fi_x * ux + fi_y * uy + fi_z * uz
        sh_x = fi_x - internal_squeeze * ux
        sh_y = fi_y - internal_squeeze * uy
        sh_z = fi_z - internal_squeeze * uz
        internal_shear = math.sqrt(sh_x * sh_x + sh_y * sh_y + sh_z * sh_z)
        ti_x = 0.5 * (tl[0] - tr[0])
        ti_y = 0.5 * (tl[1] - tr[1])
        ti_z = 0.5 * (tl[2] - tr[2])
        internal_torsion = math.sqrt(ti_x * ti_x + ti_y * ti_y + ti_z * ti_z)

        if internal_squeeze > f_crush:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INTERNAL_CRUSH_EXCEEDED",
                "reason": "bimanual_internal_crush_force_exceeded",
                "internal_squeeze_n": round(internal_squeeze, 4),
                "fragile_crush_limit_n": f_crush,
            }
        if internal_squeeze < f_min:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "GRASP_SQUEEZE_UNDER_FLOOR",
                "reason": "bimanual_grasp_slip_under_squeeze_floor",
                "internal_squeeze_n": round(internal_squeeze, 4),
                "min_squeeze_n": f_min,
            }
        if internal_shear > f_shear_max:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INTERNAL_SHEAR_EXCEEDED",
                "reason": "bimanual_internal_shear_exceeded",
                "internal_shear_n": round(internal_shear, 4),
                "max_internal_shear_n": f_shear_max,
            }
        if internal_torsion > t_max:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INTERNAL_TORSION_EXCEEDED",
                "reason": "bimanual_internal_torsion_exceeded",
                "internal_torsion_nm": round(internal_torsion, 4),
                "max_internal_torsion_nm": t_max,
            }

        max_slosh_accel: Optional[float] = None
        if vessel_freeboard_m is not None and vessel_radius_m is not None:
            try:
                h_fb = _check_finite(vessel_freeboard_m, "vessel_freeboard_m")
                r_v = _check_finite(vessel_radius_m, "vessel_radius_m")
            except ValueError as exc:
                return {"authority": False, "allowed": False, "decision": "deny", "reason": str(exc)}
            if h_fb <= 0.0 or r_v <= 0.0 or abs(tilt) >= math.pi / 2.0:
                return {"authority": False, "allowed": False, "decision": "deny", "reason": "invalid_sloshing_vessel_params"}
            max_slosh_accel = _GRAVITY_MPS2 * (h_fb / (r_v * sf_slosh))
            eff_lat = abs(a_horiz - _GRAVITY_MPS2 * math.tan(tilt))
            if eff_lat > max_slosh_accel:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "SLOSHING_SPILL_HAZARD",
                    "reason": "open_vessel_sloshing_spill_hazard",
                    "effective_lateral_accel_mps2": round(eff_lat, 4),
                    "max_slosh_accel_mps2": round(max_slosh_accel, 4),
                }

        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "BIMANUAL_AND_SLOSH_SAFE",
            "reason": "bimanual_closed_chain_and_slosh_safe",
            "measured_span_m": round(span, 6),
            "internal_squeeze_n": round(internal_squeeze, 4),
            "internal_shear_n": round(internal_shear, 4),
            "internal_torsion_nm": round(internal_torsion, 4),
            "max_slosh_accel_mps2": round(max_slosh_accel, 4) if max_slosh_accel is not None else None,
        }


__all__ = [
    "BimanualClosedChainAndSloshingGuard",
    "ConvexSupportAndWrenchVerifier",
    "convex_hull_2d",
    "signed_polygon_margin",
]
