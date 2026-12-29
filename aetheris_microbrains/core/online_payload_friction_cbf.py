"""Certified set-membership payload mass & surface friction interval identifier coupled to CBFs (pure stdlib).

Mirrors `rust/aetheris-rt-core/src/payload_friction_sysid.rs` and invokes native `#![no_std]`
worst-case braking scaling via `NativeRTCoreBridge` when available.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

from .contact_wrench_and_bimanual import signed_polygon_margin
from .native_rt_bridge import get_native_rt_bridge
from .whole_body_viability_cbf import evaluate_braking_viability


class SetMembershipPayloadFrictionIdentifier:
    """Guaranteed interval bounds `[m_lo_kg, m_hi_kg]` and `[mu_lo, mu_hi]` with changepoint reset."""

    def __init__(
        self,
        *,
        m_cap_kg: float = 20.0,
        mu_min_floor: float = 0.05,
        mu_init_hi: float = 0.70,
        com_offset_cap_m: float = 0.25,
    ) -> None:
        if m_cap_kg <= 0.0 or mu_min_floor <= 0.0 or mu_init_hi < mu_min_floor or mu_init_hi > 1.5:
            raise ValueError("invalid set-membership SysID bounds")
        self.m_lo_kg = 0.0
        self.m_hi_kg = float(m_cap_kg)
        self.m_cap_kg = float(m_cap_kg)
        self.mu_min_floor = float(mu_min_floor)
        self.mu_lo = float(mu_init_hi)
        self.mu_hi = float(mu_init_hi)
        self.com_offset_hi_m = float(com_offset_cap_m)

    def observe_payload_force(
        self,
        *,
        net_payload_force_n: float,
        accel_plus_g_m_s2: float,
        force_noise_n: float = 0.5,
        measured_com_offset_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Update certified mass interval; fails closed when vertical excitation is insufficient."""
        if (
            any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (net_payload_force_n, accel_plus_g_m_s2, force_noise_n))
            or float(accel_plus_g_m_s2) <= 0.5
            or float(force_noise_n) < 0.0
        ):
            return {"updated": False, "reason": "insufficient_excitation_or_invalid"}

        a = float(accel_plus_g_m_s2)
        f = float(net_payload_force_n)
        n = float(force_noise_n)
        obs_lo = max(0.0, min(self.m_cap_kg, (f - n) / a))
        obs_hi = max(obs_lo, min(self.m_cap_kg, (f + n) / a))

        inter_lo = max(self.m_lo_kg, obs_lo)
        inter_hi = min(self.m_hi_kg, obs_hi)
        changepoint = False
        if inter_lo <= inter_hi:
            self.m_lo_kg, self.m_hi_kg = inter_lo, inter_hi
        elif obs_hi > self.m_hi_kg:
            changepoint = True
            self.m_lo_kg = obs_lo
            self.m_hi_kg = min(self.m_cap_kg, max(obs_hi, self.m_hi_kg))
        else:
            changepoint = True
            self.m_lo_kg, self.m_hi_kg = obs_lo, obs_hi

        if measured_com_offset_m is not None and math.isfinite(float(measured_com_offset_m)):
            self.com_offset_hi_m = max(0.0, min(1.0, abs(float(measured_com_offset_m))))

        return {
            "updated": True,
            "changepoint_reset": changepoint,
            "m_lo_kg": round(self.m_lo_kg, 6),
            "m_hi_kg": round(self.m_hi_kg, 6),
        }

    def observe_contact_slip(
        self,
        *,
        f_tan_n: float,
        f_norm_n: float,
        slip_speed_m_s: float,
        ratio_margin: float = 0.02,
    ) -> Dict[str, Any]:
        """Immediately lower `mu_lo` conservatively when tangential slip is detected."""
        if (
            any(isinstance(v, bool) or not math.isfinite(float(v)) for v in (f_tan_n, f_norm_n, slip_speed_m_s, ratio_margin))
            or float(slip_speed_m_s) < 0.005
            or float(f_norm_n) < 1.0
        ):
            return {"updated": False, "mu_lo": round(self.mu_lo, 6)}
        obs_mu = max(0.0, float(f_tan_n) / float(f_norm_n))
        conservative = max(self.mu_min_floor, obs_mu - max(0.0, float(ratio_margin)))
        dropped = conservative < self.mu_lo
        if dropped:
            self.mu_lo = conservative
        return {"updated": dropped, "mu_lo": round(self.mu_lo, 6)}

    def worst_case_braking_scale(self, *, robot_base_mass_kg: float, nominal_mu: float) -> float:
        """Compute worst-case combined mass & friction braking derating scale in `(0, 1]`."""
        bridge = get_native_rt_bridge()
        if bridge is not None:
            milli = bridge.worst_case_braking_scale_milli(
                max(0, int(round(float(robot_base_mass_kg) * 1000.0))),
                max(0, int(round(self.m_hi_kg * 1000.0))),
                max(0, int(round(float(nominal_mu) * 1000.0))),
                max(0, int(round(self.mu_lo * 1000.0))),
            )
            return float(milli) / 1000.0 if milli > 0 else 0.0
        if robot_base_mass_kg <= 0.0 or nominal_mu <= 0.0 or self.mu_lo <= 0.0:
            return 0.0
        mass_scale = max(1e-3, min(1.0, float(robot_base_mass_kg) / (float(robot_base_mass_kg) + self.m_hi_kg)))
        mu_scale = max(1e-3, min(1.0, self.mu_lo / float(nominal_mu)))
        return max(1e-3, min(1.0, mass_scale * mu_scale))


def evaluate_payload_friction_coupled_viability(
    *,
    sysid: SetMembershipPayloadFrictionIdentifier,
    robot_base_mass_kg: float,
    nominal_mu: float,
    clearance_m: float,
    epistemic_margin_m: float,
    approach_vel_m_s: float,
    latency_s: float,
    a_nominal_m_s2: float,
    thermal_scale: float = 1.0,
    support_hull_xy: Optional[Sequence[Tuple[float, float]]] = None,
    capture_point_xy: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Couple worst-case `(m_hi_kg, mu_lo)` into braking viability and Capture-Point polygon checks."""
    wc_scale = sysid.worst_case_braking_scale(
        robot_base_mass_kg=robot_base_mass_kg,
        nominal_mu=nominal_mu,
    )
    if wc_scale <= 0.0:
        return {"viable": False, "reason": "invalid_sysid_scale", "worst_case_scale": 0.0}

    viab = evaluate_braking_viability(
        clearance_m=clearance_m,
        epistemic_margin_m=epistemic_margin_m,
        approach_vel_m_s=approach_vel_m_s,
        latency_s=latency_s,
        a_nominal_m_s2=a_nominal_m_s2,
        thermal_scale=thermal_scale,
        friction_scale=wc_scale,
    )
    cp_margin: Optional[float] = None
    cp_ok = True
    if support_hull_xy is not None and capture_point_xy is not None:
        # Shrink inward margin conservatively by eccentric payload CoM shift.
        shift = (sysid.m_hi_kg / max(1e-6, robot_base_mass_kg + sysid.m_hi_kg)) * sysid.com_offset_hi_m
        cp_margin = signed_polygon_margin(capture_point_xy, support_hull_xy) - shift
        cp_ok = cp_margin >= 0.0

    viable = bool(viab["viable"]) and cp_ok
    return {
        "viable": viable,
        "worst_case_scale": round(wc_scale, 6),
        "m_hi_kg": round(sysid.m_hi_kg, 6),
        "mu_lo": round(sysid.mu_lo, 6),
        "braking": viab,
        "capture_point_margin_m": round(cp_margin, 6) if cp_margin is not None else None,
        "reason": "ok" if viable else ("capture_point_breached" if not cp_ok else str(viab["reason"])),
    }
