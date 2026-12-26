"""Tier-0 Bilateral Time-Delayed Wave-Variable Passivity & Pre-Impact Momentum-Impulse Gate.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Fails closed on booleans, NaN, and Inf:
  1. :class:`WaveVariableTeleopPassivityGate`: Niemeyer-Slotine two-port
     wave-variable scattering transform across variable network delays
     ``T_d(t)``, zeroing bursts when ``dT_d/dt >= 1`` or sequences reorder,
     scaling by ``sqrt(1 - dT_d/dt)``, and maintaining non-negative cumulative
     wave energy ``E_wave >= 0``.
  2. :class:`PreImpactMomentumImpulseGate`: Operational-space effective-mass
     Hertzian peak-force and impulse touchdown envelope across approach distance.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional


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


class WaveVariableTeleopPassivityGate:
    """Two-port wave-variable scattering passivity firewall for time-delayed teleoperation."""

    def __init__(
        self,
        *,
        wave_impedance_b: float = 10.0,
        initial_energy_j: float = 0.0,
    ) -> None:
        self.b = _req_pos(wave_impedance_b, "wave_impedance_b")
        self.sqrt_2b = math.sqrt(2.0 * self.b)
        self.wave_energy_j: float = _req_nonneg(initial_energy_j, "initial_energy_j")
        self.prev_delay_s: Optional[float] = None
        self.last_seq: Optional[int] = None

    def step_wave_channel(
        self,
        *,
        master_vel_m_s: float,
        master_force_n: float,
        slave_vel_m_s: float,
        slave_force_n: float,
        delay_s: float,
        dt_s: float,
        seq: Optional[int] = None,
    ) -> Dict[str, Any]:
        try:
            dx_m = _req_finite(master_vel_m_s, "master_vel_m_s")
            f_m = _req_finite(master_force_n, "master_force_n")
            dx_s = _req_finite(slave_vel_m_s, "slave_vel_m_s")
            f_s = _req_finite(slave_force_n, "slave_force_n")
            td = _req_nonneg(delay_s, "delay_s")
            dt = _req_pos(dt_s, "dt_s")
        except ValueError as exc:
            return {
                "ok": False,
                "allowed": False,
                "action": "deny",
                "reason": f"invalid_wave_param:{exc}",
                "u_transmitted": 0.0,
                "v_reflected": 0.0,
            }

        # Anti-reorder / anti-replay sequence check
        if seq is not None:
            if isinstance(seq, bool) or not isinstance(seq, int):
                return {
                    "ok": False,
                    "allowed": False,
                    "action": "deny",
                    "reason": "wave_delay_burst_or_reorder_clamped",
                    "u_transmitted": 0.0,
                    "v_reflected": 0.0,
                }
            if self.last_seq is not None and seq <= self.last_seq:
                return {
                    "ok": False,
                    "allowed": False,
                    "action": "deny",
                    "reason": "wave_delay_burst_or_reorder_clamped",
                    "u_transmitted": 0.0,
                    "v_reflected": 0.0,
                    "seq": seq,
                    "last_seq": self.last_seq,
                }
            self.last_seq = seq

        u_m = (self.b * dx_m + f_m) / self.sqrt_2b
        v_s = (self.b * dx_s - f_s) / self.sqrt_2b

        if self.prev_delay_s is None:
            delay_rate = 0.0
        else:
            delay_rate = (td - self.prev_delay_s) / dt
        self.prev_delay_s = td

        # Packet-burst / compression condition: dT_d / dt >= 1 injects unbounded energy
        if delay_rate >= 1.0:
            return {
                "ok": False,
                "allowed": False,
                "action": "project",
                "reason": "wave_delay_burst_or_reorder_clamped",
                "delay_rate": round(delay_rate, 6),
                "u_transmitted": 0.0,
                "v_reflected": 0.0,
                "wave_energy_j": round(self.wave_energy_j, 6),
            }

        gain = math.sqrt(max(0.0, 1.0 - delay_rate)) if delay_rate > 0.0 else 1.0
        u_tx = u_m * gain
        v_rx = v_s * gain

        # Exact discrete two-port wave energy ledger: E += 0.5 * dt * (u_in^2 - v_out^2)
        d_energy = 0.5 * dt * (u_m * u_m - v_rx * v_rx)
        next_energy = self.wave_energy_j + d_energy
        if next_energy < 0.0:
            # Clamp outgoing reflected wave so total stored wave energy remains >= 0
            max_v_sq = max(0.0, (2.0 * self.wave_energy_j / dt) + (u_m * u_m))
            v_cap = math.sqrt(max_v_sq)
            v_rx = math.copysign(min(abs(v_rx), v_cap), v_rx)
            self.wave_energy_j = 0.0
            return {
                "ok": False,
                "allowed": False,
                "action": "project",
                "reason": "wave_passivity_energy_deficit_clamped",
                "delay_rate": round(delay_rate, 6),
                "u_transmitted": round(u_tx, 6),
                "v_reflected": round(v_rx, 6),
                "wave_energy_j": 0.0,
            }

        self.wave_energy_j = next_energy
        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "wave_channel_passive",
            "delay_rate": round(delay_rate, 6),
            "u_transmitted": round(u_tx, 6),
            "v_reflected": round(v_rx, 6),
            "wave_energy_j": round(self.wave_energy_j, 6),
        }


class PreImpactMomentumImpulseGate:
    """Bounds pre-contact normal approach speed against Hertzian force & impulse limits."""

    @staticmethod
    def evaluate_approach(
        *,
        distance_m: float,
        approach_speed_m_s: float,
        effective_mass_kg: float,
        contact_stiffness_n_m: float,
        restitution_e: float,
        max_peak_force_n: float,
        max_impulse_ns: float,
        max_brake_decel_m_s2: float,
    ) -> Dict[str, Any]:
        try:
            d_n = _req_nonneg(distance_m, "distance_m")
            v_n = _req_finite(approach_speed_m_s, "approach_speed_m_s")
            m_eff = _req_pos(effective_mass_kg, "effective_mass_kg")
            k_c = _req_pos(contact_stiffness_n_m, "contact_stiffness_n_m")
            e = _req_nonneg(restitution_e, "restitution_e")
            f_max = _req_pos(max_peak_force_n, "max_peak_force_n")
            j_max = _req_pos(max_impulse_ns, "max_impulse_ns")
            a_brk = _req_nonneg(max_brake_decel_m_s2, "max_brake_decel_m_s2")
        except ValueError as exc:
            return {"ok": False, "allowed": False, "action": "deny", "reason": f"invalid_impact_param:{exc}"}

        if e > 1.0:
            return {"ok": False, "allowed": False, "action": "deny", "reason": "invalid_impact_param:restitution_e>1"}

        v_touch_force = f_max / math.sqrt(k_c * m_eff)
        v_touch_impulse = j_max / ((1.0 + e) * m_eff)
        v_touch_max = min(v_touch_force, v_touch_impulse)
        v_safe_ceiling = math.sqrt(v_touch_max * v_touch_max + 2.0 * a_brk * d_n)

        if v_n > v_safe_ceiling:
            return {
                "ok": False,
                "allowed": False,
                "action": "project",
                "reason": "pre_impact_shock_velocity_exceeded",
                "approach_speed_m_s": round(v_n, 6),
                "safe_approach_speed_m_s": round(v_safe_ceiling, 6),
                "touch_speed_limit_m_s": round(v_touch_max, 6),
            }

        return {
            "ok": True,
            "allowed": True,
            "action": "allow",
            "reason": "pre_impact_envelope_verified",
            "approach_speed_m_s": round(v_n, 6),
            "safe_approach_speed_m_s": round(v_safe_ceiling, 6),
            "touch_speed_limit_m_s": round(v_touch_max, 6),
        }
