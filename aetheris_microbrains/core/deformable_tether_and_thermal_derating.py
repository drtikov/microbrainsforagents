"""Tier-0 Deformable-Object Viscoelastic Strain, Tendon/Tether Capstan & Winding I^2R(T) Thermal Derating.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Fails closed on booleans, NaN, and Inf:
  1. :class:`TendonTetherAndCapstanVerifier`: Minimum preload, exponential
     capstan wrap amplification (``T_act * exp(mu * theta)``), slack-to-taut
     snap shock (``v * sqrt(k * m_eff)``), and analytical catenary snag check.
  2. :class:`DeformableViscoelasticContactGuard`: Hunt-Crossley rate-dependent
     viscoelastic contact stress (``k * delta^gamma * (1 + c * delta_dot)``),
     closed-form safe indentation-rate projection, and bimanual tear stretch.
  3. :class:`ActuatorWindingThermalDerater`: Discrete RC copper ``I^2 * R(T)``
     observer with positive thermal feedback (``alpha_Cu = 0.00393 / K``),
     smooth torque projection in the warning band, and ``SAFE_HOLD`` latching
     with cooling hysteresis at ``T_crit``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

ALPHA_COPPER_PER_K = 0.00393


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _req_finite(val: Any, label: str) -> float:
    if not _is_finite(val):
        raise ValueError(f"{label} must be a finite number")
    return float(val)


def _req_nonneg(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f < 0.0:
        raise ValueError(f"{label} must be >= 0")
    return f


def _req_pos(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f <= 0.0:
        raise ValueError(f"{label} must be > 0")
    return f


class TendonTetherAndCapstanVerifier:
    """Enforces tendon/cable preload, capstan friction wrap, snap shock, and catenary snag limits."""

    @staticmethod
    def verify_tether_and_capstan(
        *,
        actuator_tension_n: float,
        wrap_angle_rad: float = 0.0,
        friction_mu: float = 0.15,
        cable_stiffness_n_m: float = 0.0,
        effective_mass_kg: float = 0.0,
        slack_closing_speed_m_s: float = 0.0,
        min_preload_n: float = 0.0,
        break_tension_n: float = 100.0,
        safety_factor: float = 2.0,
        require_taut: bool = True,
    ) -> Dict[str, Any]:
        try:
            t_act = _req_nonneg(actuator_tension_n, "actuator_tension_n")
            theta = _req_nonneg(wrap_angle_rad, "wrap_angle_rad")
            mu = _req_nonneg(friction_mu, "friction_mu")
            k_c = _req_nonneg(cable_stiffness_n_m, "cable_stiffness_n_m")
            m_eff = _req_nonneg(effective_mass_kg, "effective_mass_kg")
            v_snap = _req_nonneg(slack_closing_speed_m_s, "slack_closing_speed_m_s")
            t_min = _req_nonneg(min_preload_n, "min_preload_n")
            t_break = _req_pos(break_tension_n, "break_tension_n")
            sf = _req_pos(safety_factor, "safety_factor")
        except ValueError as exc:
            return {"ok": False, "allowed": False, "action": "deny", "reason": f"invalid_tether_param:{exc}"}

        if sf < 1.0:
            return {"ok": False, "allowed": False, "action": "deny", "reason": "invalid_tether_param:safety_factor<1"}

        if require_taut and t_act < t_min:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "tendon_slack_derailment_hazard",
                "actuator_tension_n": t_act,
                "min_preload_n": t_min,
            }

        exponent = mu * theta
        if exponent > 50.0:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "cable_capstan_or_snap_overload",
                "capstan_factor": math.inf,
            }
        capstan_factor = math.exp(exponent)
        t_distal = t_act * capstan_factor
        snap_impulse_force = v_snap * math.sqrt(k_c * m_eff)
        t_peak = t_distal + snap_impulse_force
        t_allow = t_break / sf

        if not math.isfinite(t_peak) or t_peak > t_allow:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "cable_capstan_or_snap_overload",
                "distal_tension_n": round(t_distal, 6) if math.isfinite(t_distal) else None,
                "snap_force_n": round(snap_impulse_force, 6) if math.isfinite(snap_impulse_force) else None,
                "peak_tension_n": round(t_peak, 6) if math.isfinite(t_peak) else None,
                "allowable_tension_n": round(t_allow, 6),
                "capstan_factor": round(capstan_factor, 6),
            }

        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "tether_capstan_verified",
            "distal_tension_n": round(t_distal, 6),
            "snap_force_n": round(snap_impulse_force, 6),
            "peak_tension_n": round(t_peak, 6),
            "allowable_tension_n": round(t_allow, 6),
            "capstan_factor": round(capstan_factor, 6),
        }

    @staticmethod
    def detect_catenary_snag(
        *,
        measured_tension_n: float,
        horizontal_tension_n: float,
        weight_per_m_n: float,
        span_m: float,
        drag_margin_n: float = 5.0,
    ) -> Dict[str, Any]:
        try:
            t_meas = _req_nonneg(measured_tension_n, "measured_tension_n")
            t_h = _req_pos(horizontal_tension_n, "horizontal_tension_n")
            w = _req_nonneg(weight_per_m_n, "weight_per_m_n")
            x = _req_nonneg(span_m, "span_m")
            margin = _req_nonneg(drag_margin_n, "drag_margin_n")
        except ValueError as exc:
            return {"ok": False, "allowed": False, "action": "deny", "reason": f"invalid_catenary_param:{exc}"}

        arg = (w * x) / t_h
        if arg > 50.0:
            t_cat = math.inf
        else:
            t_cat = t_h * math.cosh(arg)

        if t_meas > t_cat + margin:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "tether_snag_or_entanglement_detected",
                "measured_tension_n": round(t_meas, 6),
                "expected_catenary_tension_n": round(t_cat, 6) if math.isfinite(t_cat) else None,
                "excess_tension_n": round(t_meas - t_cat, 6) if math.isfinite(t_cat) else None,
            }

        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "tether_catenary_nominal",
            "measured_tension_n": round(t_meas, 6),
            "expected_catenary_tension_n": round(t_cat, 6) if math.isfinite(t_cat) else None,
        }


class DeformableViscoelasticContactGuard:
    """Hunt-Crossley rate-dependent viscoelastic stress and bimanual tear-stretch firewall."""

    @staticmethod
    def evaluate_contact(
        *,
        indentation_m: float,
        indentation_rate_m_s: float,
        stiffness_k: float,
        damping_c: float,
        contact_area_m2: float,
        max_stress_pa: float,
        exponent_gamma: float = 1.5,
        stretch_length_m: Optional[float] = None,
        rest_length_m: Optional[float] = None,
        max_stretch_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        try:
            delta = _req_nonneg(indentation_m, "indentation_m")
            delta_dot = _req_finite(indentation_rate_m_s, "indentation_rate_m_s")
            k = _req_nonneg(stiffness_k, "stiffness_k")
            c = _req_nonneg(damping_c, "damping_c")
            area = _req_pos(contact_area_m2, "contact_area_m2")
            sigma_max = _req_pos(max_stress_pa, "max_stress_pa")
            gamma = _req_pos(exponent_gamma, "exponent_gamma")
        except ValueError as exc:
            return {"ok": False, "allowed": False, "action": "deny", "reason": f"invalid_deformable_param:{exc}"}

        # Optional bimanual Green-Lagrange stretch tear check
        stretch_ratio: Optional[float] = None
        if stretch_length_m is not None or rest_length_m is not None or max_stretch_ratio is not None:
            try:
                l_cur = _req_nonneg(stretch_length_m, "stretch_length_m")
                l_0 = _req_pos(rest_length_m, "rest_length_m")
                lam_max = _req_pos(max_stretch_ratio, "max_stretch_ratio")
            except ValueError as exc:
                return {"ok": False, "allowed": False, "action": "deny", "reason": f"invalid_stretch_param:{exc}"}
            stretch_ratio = l_cur / l_0
            if stretch_ratio > lam_max:
                return {
                    "ok": False,
                    "allowed": False,
                    "action": "deny",
                    "reason": "deformable_bimanual_tear_strain",
                    "stretch_ratio": round(stretch_ratio, 6),
                    "max_stretch_ratio": round(lam_max, 6),
                }

        pos_rate = max(0.0, delta_dot)
        f_elastic = k * (delta ** gamma) if delta > 0.0 else 0.0
        f_visco = f_elastic * (1.0 + c * pos_rate)
        sigma_peak = f_visco / area
        sigma_elastic = f_elastic / area

        if not math.isfinite(sigma_peak):
            return {"ok": False, "allowed": False, "action": "deny", "reason": "deformable_viscoelastic_puncture_limit"}

        if sigma_peak > sigma_max:
            safe_rate: Optional[float] = None
            if sigma_elastic <= sigma_max and sigma_elastic > 0.0 and c > 0.0:
                safe_rate = max(0.0, ((sigma_max / sigma_elastic) - 1.0) / c)
                return {
                    "ok": False,
                    "allowed": False,
                    "action": "project",
                    "reason": "deformable_viscoelastic_puncture_limit",
                    "peak_stress_pa": round(sigma_peak, 6),
                    "max_stress_pa": round(sigma_max, 6),
                    "max_safe_indentation_rate_m_s": round(safe_rate, 6),
                    "stretch_ratio": round(stretch_ratio, 6) if stretch_ratio is not None else None,
                }
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "deformable_viscoelastic_puncture_limit",
                "peak_stress_pa": round(sigma_peak, 6),
                "max_stress_pa": round(sigma_max, 6),
                "max_safe_indentation_rate_m_s": 0.0,
                "stretch_ratio": round(stretch_ratio, 6) if stretch_ratio is not None else None,
            }

        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "deformable_contact_verified",
            "force_visco_n": round(f_visco, 6),
            "peak_stress_pa": round(sigma_peak, 6),
            "max_stress_pa": round(sigma_max, 6),
            "stretch_ratio": round(stretch_ratio, 6) if stretch_ratio is not None else None,
        }


class ActuatorWindingThermalDerater:
    """Discrete RC copper I^2*R(T) thermal observer with warning projection & SAFE_HOLD latch."""

    def __init__(
        self,
        *,
        t_amb_c: float = 25.0,
        t_crit_c: float = 120.0,
        hysteresis_c: float = 10.0,
        warn_fraction: float = 0.85,
        r20_ohm: float = 0.5,
        kt_nm_per_a: float = 1.0,
        c_th_j_per_k: float = 150.0,
        r_th_k_per_w: float = 1.5,
        initial_temp_c: Optional[float] = None,
    ) -> None:
        self.t_amb_c = _req_finite(t_amb_c, "t_amb_c")
        self.t_crit_c = _req_finite(t_crit_c, "t_crit_c")
        if self.t_crit_c <= self.t_amb_c:
            raise ValueError("t_crit_c must be > t_amb_c")
        self.hysteresis_c = _req_nonneg(hysteresis_c, "hysteresis_c")
        self.warn_fraction = _req_finite(warn_fraction, "warn_fraction")
        if not (0.0 < self.warn_fraction < 1.0):
            raise ValueError("warn_fraction must lie strictly in (0, 1)")
        self.r20_ohm = _req_pos(r20_ohm, "r20_ohm")
        self.kt_nm_per_a = _req_pos(kt_nm_per_a, "kt_nm_per_a")
        self.c_th_j_per_k = _req_pos(c_th_j_per_k, "c_th_j_per_k")
        self.r_th_k_per_w = _req_pos(r_th_k_per_w, "r_th_k_per_w")
        self.temp_c: float = _req_finite(initial_temp_c, "initial_temp_c") if initial_temp_c is not None else self.t_amb_c
        self.t_warn_c: float = self.t_amb_c + self.warn_fraction * (self.t_crit_c - self.t_amb_c)
        self.latched: bool = self.temp_c >= self.t_crit_c

    def copper_resistance_ohm(self, temp_c: Optional[float] = None) -> float:
        t = self.temp_c if temp_c is None else float(temp_c)
        return max(1e-6, self.r20_ohm * (1.0 + ALPHA_COPPER_PER_K * (t - 20.0)))

    def max_safe_torque_nm(self, dt_s: float, temp_c: Optional[float] = None) -> float:
        t = self.temp_c if temp_c is None else float(temp_c)
        if t >= self.t_crit_c:
            return 0.0
        r_t = self.copper_resistance_ohm(t)
        p_cool = (t - self.t_amb_c) / self.r_th_k_per_w
        p_max = p_cool + (self.c_th_j_per_k * (self.t_crit_c - t)) / dt_s
        if p_max <= 0.0:
            return 0.0
        i_max = math.sqrt(p_max / r_t)
        return i_max * self.kt_nm_per_a

    def step_and_derate(
        self,
        *,
        torque_cmd_nm: float,
        dt_s: float,
        horizon_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        try:
            tau_cmd = _req_finite(torque_cmd_nm, "torque_cmd_nm")
            dt = _req_pos(dt_s, "dt_s")
            h_s = _req_pos(horizon_s, "horizon_s") if horizon_s is not None else dt
        except ValueError as exc:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": f"invalid_thermal_param:{exc}",
                "torque_safe_nm": 0.0,
            }

        # Check latch release hysteresis when temperature cools below T_crit - hysteresis
        if self.latched and self.temp_c <= (self.t_crit_c - self.hysteresis_c):
            self.latched = False

        if self.latched or self.temp_c >= self.t_crit_c:
            self.latched = True
            # Still integrate cooling with 0 applied torque
            p_cool = (self.temp_c - self.t_amb_c) / self.r_th_k_per_w
            self.temp_c = max(self.t_amb_c, self.temp_c - (dt / self.c_th_j_per_k) * p_cool)
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": "winding_thermal_cutoff_latch",
                "torque_safe_nm": 0.0,
                "temp_c": round(self.temp_c, 4),
                "latched": True,
            }

        tau_cap = self.max_safe_torque_nm(h_s, self.temp_c)
        # In the warning band [T_warn, T_crit), apply smooth linear derating taper on continuous ceiling
        if self.temp_c >= self.t_warn_c:
            frac = max(0.0, (self.t_crit_c - self.temp_c) / max(1e-9, self.t_crit_c - self.t_warn_c))
            tau_cap = min(tau_cap, abs(tau_cmd) * frac) if abs(tau_cmd) > 0.0 else 0.0
            projected = True
        else:
            projected = False

        if abs(tau_cmd) > tau_cap:
            tau_safe = math.copysign(tau_cap, tau_cmd)
            projected = True
        else:
            tau_safe = tau_cmd

        # Integrate temperature forward with applied safe torque
        r_t = self.copper_resistance_ohm(self.temp_c)
        p_joule = ((tau_safe / self.kt_nm_per_a) ** 2) * r_t
        p_cool = (self.temp_c - self.t_amb_c) / self.r_th_k_per_w
        self.temp_c = self.temp_c + (dt / self.c_th_j_per_k) * (p_joule - p_cool)
        if self.temp_c >= self.t_crit_c:
            self.latched = True

        if projected:
            return {
                "ok": True,
                "allowed": True,
                "action": "project",
                "reason": "winding_i2r_thermal_derated",
                "torque_safe_nm": round(tau_safe, 6),
                "torque_cap_nm": round(tau_cap, 6),
                "temp_c": round(self.temp_c, 4),
                "latched": self.latched,
            }

        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "winding_thermal_nominal",
            "torque_safe_nm": round(tau_safe, 6),
            "torque_cap_nm": round(tau_cap, 6),
            "temp_c": round(self.temp_c, 4),
            "latched": self.latched,
        }
