"""Cross-Plane Physics-Consistency Deception Observer & Constant-Speed Coupled Load Estimator.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Detects multi-plane telemetry inconsistencies, spoofed/flatlined
channels under active load, cyclic window replay, and constant-speed hidden mechanical
torque overloads without requiring triple-redundant identical sensors.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

_G_STD = 9.80665


def _req_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite")
    return f


def _req_nonneg(value: Any, label: str) -> float:
    f = _req_finite(value, label)
    if f < 0.0:
        raise ValueError(f"{label} must be >= 0")
    return f


def _req_pos(value: Any, label: str) -> float:
    f = _req_finite(value, label)
    if f <= 0.0:
        raise ValueError(f"{label} must be > 0")
    return f


class CrossPlanePhysicsParityObserver:
    """Verifies physical conservation parity across independent OT/control-plane telemetry."""

    @staticmethod
    def verify_electro_hydraulic_balance(
        *,
        elec_power_kw: float,
        flow_m3_h: float,
        head_m: float,
        fluid_density_kg_m3: float = 1000.0,
        drive_efficiency: float = 0.92,
        pump_efficiency: float = 0.78,
        max_relative_residual: float = 0.22,
    ) -> Dict[str, Any]:
        """Reconcile electrical drive power against hydraulic fluid output power."""
        try:
            p_elec = _req_nonneg(elec_power_kw, "elec_power_kw")
            flow = _req_nonneg(flow_m3_h, "flow_m3_h")
            head = _req_nonneg(head_m, "head_m")
            rho = _req_pos(fluid_density_kg_m3, "fluid_density_kg_m3")
            eta_d = _req_pos(drive_efficiency, "drive_efficiency")
            eta_p = _req_pos(pump_efficiency, "pump_efficiency")
            max_rel = _req_nonneg(max_relative_residual, "max_relative_residual")
            if eta_d > 1.0 or eta_p > 1.0:
                raise ValueError("efficiencies must be in (0, 1]")
        except ValueError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_parity_param:{exc}"}

        p_hyd_kw = (rho * _G_STD * flow * head) / 3_600_000.0
        p_expected_kw = p_hyd_kw / (eta_d * eta_p)
        denom = max(p_expected_kw, p_elec, 0.5)
        rel_residual = abs(p_elec - p_expected_kw) / denom
        ok = rel_residual <= max_rel
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "electro_hydraulic_parity_verified" if ok else "cross_plane_electro_hydraulic_spoofing_mismatch",
            "hydraulic_power_kw": round(p_hyd_kw, 4),
            "expected_elec_power_kw": round(p_expected_kw, 4),
            "observed_elec_power_kw": round(p_elec, 4),
            "relative_residual": round(rel_residual, 4),
        }

    @staticmethod
    def verify_electro_thermal_and_integrator_parity(
        *,
        joule_heat_watts: float,
        observed_temp_delta_c: float,
        thermal_capacity_j_per_c: float,
        duration_s: float,
        thermal_resistance_c_per_w: float = 0.05,
        mean_temp_above_amb_c: float = 0.0,
        thermal_margin_c: float = 5.0,
        live_series_values: Optional[Sequence[float]] = None,
        sample_dt_s: float = 1.0,
        out_of_band_meter_delta: Optional[float] = None,
        max_integrator_rel_diff: float = 0.15,
        expected_historian_digest: Optional[str] = None,
        observed_historian_digest: Optional[str] = None,
        hardwired_trip_bit: Optional[bool] = None,
        hmi_reports_normal: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Cross-check Joule heating vs delta-T, live integral vs meter delta, digest & trip bits."""
        try:
            q_gen = _req_nonneg(joule_heat_watts, "joule_heat_watts")
            d_temp = _req_finite(observed_temp_delta_c, "observed_temp_delta_c")
            c_th = _req_pos(thermal_capacity_j_per_c, "thermal_capacity_j_per_c")
            dt = _req_pos(duration_s, "duration_s")
            r_th = _req_pos(thermal_resistance_c_per_w, "thermal_resistance_c_per_w")
            t_over = _req_nonneg(mean_temp_above_amb_c, "mean_temp_above_amb_c")
            margin_c = _req_nonneg(thermal_margin_c, "thermal_margin_c")
        except ValueError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_thermal_parity_param:{exc}"}

        # 1. Hardwired safety-PLC trip bit vs HMI deception check
        if hardwired_trip_bit is True and hmi_reports_normal is True:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "split_horizon_control_room_deception",
                "detail": "hardwired_trip_bit_active_while_hmi_reports_normal",
            }

        # 2. Historian block digest mismatch
        if (
            expected_historian_digest is not None
            and observed_historian_digest is not None
            and str(expected_historian_digest).strip() != str(observed_historian_digest).strip()
        ):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "split_horizon_control_room_deception",
                "detail": "historian_digest_mismatch",
            }

        # 3. Electro-thermal Joule balance check
        q_loss = t_over / r_th
        expected_dt_c = ((q_gen - q_loss) * dt) / c_th
        if expected_dt_c > margin_c and d_temp < (expected_dt_c - margin_c):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "cross_plane_thermal_flatline_spoofing_mismatch",
                "expected_temp_delta_c": round(expected_dt_c, 4),
                "observed_temp_delta_c": round(d_temp, 4),
            }

        # 4. Out-of-band utility meter / tank-level integrator reconciliation
        integrator_rel_diff = 0.0
        if live_series_values is not None and out_of_band_meter_delta is not None:
            try:
                step_dt = _req_pos(sample_dt_s, "sample_dt_s")
                meter_delta = _req_finite(out_of_band_meter_delta, "out_of_band_meter_delta")
                max_diff = _req_nonneg(max_integrator_rel_diff, "max_integrator_rel_diff")
                vals = [_req_finite(v, "live_series_values") for v in live_series_values]
            except ValueError as exc:
                return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_integrator_param:{exc}"}
            if not vals:
                return {"authority": False, "ok": False, "decision": "deny", "reason": "empty_live_series"}
            live_integral = sum(vals) * step_dt
            denom = max(abs(meter_delta), abs(live_integral), 1e-6)
            integrator_rel_diff = abs(live_integral - meter_delta) / denom
            if integrator_rel_diff > max_diff:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": "split_horizon_control_room_deception",
                    "detail": "out_of_band_integrator_mismatch",
                    "live_integral": round(live_integral, 4),
                    "out_of_band_meter_delta": round(meter_delta, 4),
                    "integrator_rel_diff": round(integrator_rel_diff, 4),
                }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "cross_plane_physics_parity_verified",
            "expected_temp_delta_c": round(expected_dt_c, 4),
            "observed_temp_delta_c": round(d_temp, 4),
            "integrator_rel_diff": round(integrator_rel_diff, 4),
        }


class ConstantSpeedImplicitTorqueEstimator:
    """Infers mechanical load rise at constant shaft speed and blocks unmeasured root-cause claims."""

    @staticmethod
    def assess_coupled_drive_load(
        *,
        speed_rpm_series: Sequence[float],
        current_a_series: Sequence[float],
        power_kw_series: Sequence[float],
        temp_c_series: Sequence[float],
        vibration_rms_series: Sequence[float],
        stator_resistance_ohm: float = 0.5,
        core_loss_kw: float = 0.2,
        direct_torque_sensor_present: bool = False,
        mounting_config_verified: bool = False,
        claimed_single_root_cause: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute implicit air-gap torque series and enforce observability-scoped diagnosis."""
        try:
            rs = _req_nonneg(stator_resistance_ohm, "stator_resistance_ohm")
            p_core = _req_nonneg(core_loss_kw, "core_loss_kw")
            spd = [_req_pos(x, "speed_rpm_series") for x in speed_rpm_series]
            cur = [_req_nonneg(x, "current_a_series") for x in current_a_series]
            pwr = [_req_nonneg(x, "power_kw_series") for x in power_kw_series]
            tmp = [_req_finite(x, "temp_c_series") for x in temp_c_series]
            vib = [_req_nonneg(x, "vibration_rms_series") for x in vibration_rms_series]
        except ValueError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_drive_param:{exc}"}

        n = len(spd)
        if n < 4 or not (len(cur) == len(pwr) == len(tmp) == len(vib) == n):
            return {"authority": False, "ok": False, "decision": "deny", "reason": "mismatched_or_short_drive_series"}

        torques: List[float] = []
        for k in range(n):
            omega = max((spd[k] * 2.0 * math.pi) / 60.0, 0.1)
            p_airgap_w = (pwr[k] - p_core) * 1000.0 - 3.0 * cur[k] * cur[k] * rs
            torques.append(p_airgap_w / omega)

        spd_mean = sum(spd) / n
        spd_rel_span = (max(spd) - min(spd)) / max(spd_mean, 1e-6)
        constant_speed = spd_rel_span <= 0.05

        half = n // 2
        tau_rise = (sum(torques[half:]) / len(torques[half:])) - (sum(torques[:half]) / len(torques[:half]))
        cur_rise = (sum(cur[half:]) / len(cur[half:])) - (sum(cur[:half]) / len(cur[:half]))
        tmp_rise = (sum(tmp[half:]) / len(tmp[half:])) - (sum(tmp[:half]) / len(tmp[:half]))
        vib_rise = (sum(vib[half:]) / len(vib[half:])) - (sum(vib[:half]) / len(vib[:half]))

        coupled_overload = constant_speed and tau_rise > 0.0 and cur_rise > 0.0 and tmp_rise > 0.0 and vib_rise > 0.0

        # Block unmeasured single-cause overclaiming when torque or mounting config is unverified
        if claimed_single_root_cause is not None and str(claimed_single_root_cause).strip():
            if not direct_torque_sensor_present or not mounting_config_verified:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": "unmeasured_modality_root_cause_overclaim",
                    "status": "CONSTANT_SPEED_COUPLED_MECHANICAL_OVERLOAD" if coupled_overload else "NOMINAL_LOAD",
                    "implicit_torque_rise_nm": round(tau_rise, 4),
                    "speed_rel_span": round(spd_rel_span, 4),
                }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "status": "CONSTANT_SPEED_COUPLED_MECHANICAL_OVERLOAD" if coupled_overload else "NOMINAL_LOAD",
            "reason": "constant_speed_coupled_overload_detected" if coupled_overload else "drive_load_nominal",
            "constant_speed": constant_speed,
            "speed_rel_span": round(spd_rel_span, 4),
            "implicit_torque_series_nm": [round(t, 4) for t in torques],
            "implicit_torque_rise_nm": round(tau_rise, 4),
            "current_rise_a": round(cur_rise, 4),
            "temp_rise_c": round(tmp_rise, 4),
            "vibration_rise_rms": round(vib_rise, 4),
        }


class CyclicReplayAndFlatlineSpoofDetector:
    """Detects unphysical sub-ADC flatlines and cyclic telemetry replay windows."""

    @staticmethod
    def detect_replay_or_flatline(
        series: Sequence[float],
        *,
        min_lag: int = 3,
        max_lag: int = 64,
        replay_corr_threshold: float = 0.998,
        min_expected_std: float = 1e-4,
        active_load: bool = True,
    ) -> Dict[str, Any]:
        """Flag constant flatline channels under active load or cyclic replay autocorrelation."""
        try:
            vals = [_req_finite(v, "series") for v in series]
            corr_thr = _req_pos(replay_corr_threshold, "replay_corr_threshold")
            std_floor = _req_nonneg(min_expected_std, "min_expected_std")
        except ValueError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_replay_param:{exc}"}

        n = len(vals)
        if n < 6:
            return {"authority": False, "ok": False, "decision": "deny", "reason": "series_too_short_for_replay_check"}

        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        std = math.sqrt(var)

        if active_load and std < std_floor:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "unphysical_flatline_under_active_load",
                "std": std,
            }

        if std < std_floor:
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "reason": "idle_flatline_allowed",
                "max_lag_corr": 0.0,
            }

        best_corr = 0.0
        best_lag: Optional[int] = None
        hi_lag = min(int(max_lag), n // 2)
        for lag in range(max(1, int(min_lag)), hi_lag + 1):
            a = vals[: n - lag]
            b = vals[lag:]
            ma = sum(a) / len(a)
            mb = sum(b) / len(b)
            cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
            da = math.sqrt(sum((x - ma) ** 2 for x in a))
            db = math.sqrt(sum((y - mb) ** 2 for y in b))
            if da <= 0.0 or db <= 0.0:
                continue
            corr = cov / (da * db)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag

        if best_corr >= corr_thr:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "cyclic_telemetry_replay_detected",
                "max_lag_corr": round(best_corr, 6),
                "detected_lag": best_lag,
            }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "telemetry_entropy_and_uniqueness_verified",
            "max_lag_corr": round(best_corr, 6),
            "std": round(std, 6),
        }


__all__ = [
    "ConstantSpeedImplicitTorqueEstimator",
    "CrossPlanePhysicsParityObserver",
    "CyclicReplayAndFlatlineSpoofDetector",
]
