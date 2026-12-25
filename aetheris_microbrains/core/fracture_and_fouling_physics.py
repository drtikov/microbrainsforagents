"""Fracture Mechanics Fatigue-Life & Heat-Exchanger Fouling Physics Verifiers (pure stdlib).

Exact physical conservation and safety-margin checks:
  1. :class:`FractureMechanicsEnvelopeVerifier`: Computes stress-intensity factor
     ``K_I_max = Y * sigma_max * sqrt(pi * a)``, critical crack size ``a_crit``,
     and closed-form Paris-Erdogan fatigue life (handling both ``m == 2`` and
     ``m != 2``), enforcing toughness and life safety factors.
  2. :class:`ThermalHydraulicFoulingVerifier`: Validates exchanger enthalpy
     conservation ``|Q_hot - Q_cold| / max(Q_hot, Q_cold) <= tol`` (preventing
     chemical cleaning dispatches triggered by drifted RTDs), rejects unphysical
     temperature approach crossovers, computes exact LMTD (with arithmetic-mean
     limit near ``dT1 == dT2``), overall ``U_obs``, and fouling resistance ``R_f``.

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, Union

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


class FractureMechanicsEnvelopeVerifier:
    """Linear-elastic fracture toughness and Paris-Erdogan fatigue-life safety gate."""

    @staticmethod
    def evaluate_crack_growth(
        *,
        crack_length_m: NumericLike,
        max_stress_mpa: NumericLike,
        min_stress_mpa: NumericLike,
        fracture_toughness_mpa_sqrt_m: NumericLike,
        geometry_factor_y: NumericLike = "1.12",
        paris_c: NumericLike = "1e-11",
        paris_m: NumericLike = "3.0",
        planned_cycles: int = 10000,
        toughness_safety_factor: NumericLike = "1.5",
        life_safety_factor: NumericLike = "2.0",
    ) -> Dict[str, Any]:
        """Verify fracture toughness margin and fatigue life over ``planned_cycles``."""
        a0 = float(_dec(crack_length_m, label="crack_length_m"))
        s_max = float(_dec(max_stress_mpa, label="max_stress_mpa"))
        s_min = float(_dec(min_stress_mpa, label="min_stress_mpa"))
        k_ic = float(_dec(fracture_toughness_mpa_sqrt_m, label="fracture_toughness_mpa_sqrt_m"))
        y = float(_dec(geometry_factor_y, label="geometry_factor_y"))
        c = float(_dec(paris_c, label="paris_c"))
        m = float(_dec(paris_m, label="paris_m"))
        sf_k = float(_dec(toughness_safety_factor, label="toughness_safety_factor"))
        sf_n = float(_dec(life_safety_factor, label="life_safety_factor"))
        if isinstance(planned_cycles, bool) or not isinstance(planned_cycles, int) or planned_cycles < 0:
            raise ValueError("planned_cycles must be non-negative int")
        if a0 <= 0.0 or s_max <= 0.0 or k_ic <= 0.0 or y <= 0.0 or c <= 0.0 or m <= 0.0:
            raise ValueError("physical fracture parameters must be strictly positive")
        if sf_k < 1.0 or sf_n < 1.0:
            raise ValueError("safety factors must be >= 1.0")
        if s_min > s_max:
            raise ValueError("min_stress_mpa must not exceed max_stress_mpa")

        k_i_max = y * s_max * math.sqrt(math.pi * a0)
        a_crit = (1.0 / math.pi) * ((k_ic / (y * s_max)) ** 2)
        k_allow = k_ic / sf_k

        if a0 >= a_crit or k_i_max >= k_allow:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "FRACTURE_TOUGHNESS_MARGIN_BREACHED",
                "reason": "fracture_toughness_safety_margin_breached",
                "k_i_max_mpa_sqrt_m": round(k_i_max, 4),
                "k_allow_mpa_sqrt_m": round(k_allow, 4),
                "critical_crack_length_m": round(a_crit, 8),
                "cycles_to_critical": 0.0,
            }

        delta_sigma = max(0.0, s_max - max(0.0, s_min))
        if delta_sigma <= 0.0:
            cycles_to_crit = float("inf")
        else:
            coeff = c * ((y * delta_sigma * math.sqrt(math.pi)) ** m)
            if abs(m - 2.0) < 1e-9:
                cycles_to_crit = math.log(a_crit / a0) / coeff
            else:
                exp = 1.0 - 0.5 * m
                cycles_to_crit = ((a_crit ** exp) - (a0 ** exp)) / (coeff * exp)
            if not math.isfinite(cycles_to_crit) or cycles_to_crit < 0.0:
                cycles_to_crit = 0.0

        required_life = float(planned_cycles) * sf_n
        if required_life >= cycles_to_crit:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "FATIGUE_LIFE_INSUFFICIENT",
                "reason": "fatigue_crack_reaches_critical_within_duty_horizon",
                "k_i_max_mpa_sqrt_m": round(k_i_max, 4),
                "k_allow_mpa_sqrt_m": round(k_allow, 4),
                "critical_crack_length_m": round(a_crit, 8),
                "cycles_to_critical": round(cycles_to_crit, 2),
                "required_cycles_with_sf": round(required_life, 2),
            }

        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "FRACTURE_AND_FATIGUE_MARGIN_OK",
            "reason": "crack_within_toughness_and_fatigue_safety_margins",
            "k_i_max_mpa_sqrt_m": round(k_i_max, 4),
            "k_allow_mpa_sqrt_m": round(k_allow, 4),
            "critical_crack_length_m": round(a_crit, 8),
            "cycles_to_critical": round(cycles_to_crit, 2) if math.isfinite(cycles_to_crit) else None,
            "required_cycles_with_sf": round(required_life, 2),
        }


class ThermalHydraulicFoulingVerifier:
    """Enthalpy-balance and LMTD fouling-resistance verifier for heat exchangers."""

    @staticmethod
    def evaluate_heat_exchanger(
        *,
        m_dot_hot_kg_s: NumericLike,
        cp_hot_j_kg_k: NumericLike,
        t_hot_in_k: NumericLike,
        t_hot_out_k: NumericLike,
        m_dot_cold_kg_s: NumericLike,
        cp_cold_j_kg_k: NumericLike,
        t_cold_in_k: NumericLike,
        t_cold_out_k: NumericLike,
        area_m2: NumericLike,
        u_clean_w_m2_k: NumericLike,
        max_fouling_resistance_m2_k_w: NumericLike,
        heat_balance_rel_tol: NumericLike = "0.08",
        correction_factor_f: NumericLike = "1.0",
        flow_arrangement: str = "counterflow",
    ) -> Dict[str, Any]:
        """Verify exchanger heat balance before authorizing fouling/cleaning actions."""
        mh = float(_dec(m_dot_hot_kg_s, label="m_dot_hot_kg_s"))
        cph = float(_dec(cp_hot_j_kg_k, label="cp_hot_j_kg_k"))
        thi = float(_dec(t_hot_in_k, label="t_hot_in_k"))
        tho = float(_dec(t_hot_out_k, label="t_hot_out_k"))
        mc = float(_dec(m_dot_cold_kg_s, label="m_dot_cold_kg_s"))
        cpc = float(_dec(cp_cold_j_kg_k, label="cp_cold_j_kg_k"))
        tci = float(_dec(t_cold_in_k, label="t_cold_in_k"))
        tco = float(_dec(t_cold_out_k, label="t_cold_out_k"))
        area = float(_dec(area_m2, label="area_m2"))
        u_clean = float(_dec(u_clean_w_m2_k, label="u_clean_w_m2_k"))
        rf_max = float(_dec(max_fouling_resistance_m2_k_w, label="max_fouling_resistance_m2_k_w"))
        hb_tol = float(_dec(heat_balance_rel_tol, label="heat_balance_rel_tol"))
        f_corr = float(_dec(correction_factor_f, label="correction_factor_f"))
        arr = str(flow_arrangement or "counterflow").strip().lower()

        if arr not in ("counterflow", "parallelflow"):
            raise ValueError(f"unsupported flow_arrangement: {flow_arrangement!r}")
        if any(x <= 0.0 for x in (mh, cph, mc, cpc, area, u_clean, f_corr)) or rf_max < 0.0 or hb_tol < 0.0:
            raise ValueError("physical heat-exchanger parameters must be positive")
        if f_corr > 1.0:
            raise ValueError("correction_factor_f must lie in (0, 1]")

        if arr == "counterflow":
            dt1 = thi - tco
            dt2 = tho - tci
        else:
            dt1 = thi - tci
            dt2 = tho - tco

        if dt1 <= 0.0 or dt2 <= 0.0 or thi <= tho or tco <= tci:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_TEMPERATURE_CROSSOVER",
                "reason": "temperature_approach_crossover_invalid",
                "cleaning_authorized": False,
                "dt1_k": round(dt1, 4),
                "dt2_k": round(dt2, 4),
            }

        q_hot = mh * cph * (thi - tho)
        q_cold = mc * cpc * (tco - tci)
        q_max = max(q_hot, q_cold)
        imbalance_frac = abs(q_hot - q_cold) / q_max if q_max > 0.0 else 0.0

        if imbalance_frac > hb_tol:
            return {
                "authority": False,
                "allowed": False,
                "decision": "escalate",
                "status": "ENERGY_BALANCE_MISMATCH_SENSOR_DRIFT",
                "reason": "enthalpy_balance_mismatch_check_sensors_before_cleaning",
                "cleaning_authorized": False,
                "q_hot_w": round(q_hot, 2),
                "q_cold_w": round(q_cold, 2),
                "imbalance_fraction": round(imbalance_frac, 4),
                "heat_balance_rel_tol": hb_tol,
            }

        if abs(dt1 - dt2) / max(dt1, dt2) < 1e-6:
            lmtd = 0.5 * (dt1 + dt2)
        else:
            lmtd = (dt1 - dt2) / math.log(dt1 / dt2)

        q_avg = 0.5 * (q_hot + q_cold)
        u_obs = q_avg / (area * f_corr * lmtd)
        rf_obs = max(0.0, (1.0 / u_obs) - (1.0 / u_clean))

        if rf_obs > rf_max:
            return {
                "authority": False,
                "allowed": False,
                "decision": "escalate",
                "status": "FOULING_RESISTANCE_EXCEEDED",
                "reason": "confirmed_heat_exchanger_fouling_exceeds_threshold",
                "cleaning_authorized": True,
                "q_hot_w": round(q_hot, 2),
                "q_cold_w": round(q_cold, 2),
                "imbalance_fraction": round(imbalance_frac, 4),
                "lmtd_k": round(lmtd, 4),
                "u_obs_w_m2_k": round(u_obs, 4),
                "u_clean_w_m2_k": round(u_clean, 4),
                "fouling_resistance_m2_k_w": round(rf_obs, 8),
                "max_fouling_resistance_m2_k_w": rf_max,
            }

        return {
            "authority": False,
            "allowed": True,
            "decision": "allow",
            "status": "EXCHANGER_THERMAL_HEALTHY",
            "reason": "heat_balance_and_fouling_resistance_within_limits",
            "cleaning_authorized": False,
            "q_hot_w": round(q_hot, 2),
            "q_cold_w": round(q_cold, 2),
            "imbalance_fraction": round(imbalance_frac, 4),
            "lmtd_k": round(lmtd, 4),
            "u_obs_w_m2_k": round(u_obs, 4),
            "u_clean_w_m2_k": round(u_clean, 4),
            "fouling_resistance_m2_k_w": round(rf_obs, 8),
            "max_fouling_resistance_m2_k_w": rf_max,
        }


__all__ = [
    "FractureMechanicsEnvelopeVerifier",
    "ThermalHydraulicFoulingVerifier",
]
