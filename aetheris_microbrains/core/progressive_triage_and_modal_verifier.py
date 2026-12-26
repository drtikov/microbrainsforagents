"""Sequential Multi-Channel Trend Sufficiency, Speed-Shifted Sidebands & Modal Triage.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Exact ``Decimal`` arithmetic for trend statistics and modal
temperature compensation.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]
_GOOD_QUALITY = frozenset({"GOOD", "OK", "VALID"})


def _dec(val: NumericLike, label: str = "value") -> Decimal:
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


def _median_decimal(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / Decimal("2")


class QualityMaskedSequentialTrendGate:
    """Separates progressive coupled deterioration from transient spikes and cleared sibling alarms."""

    @staticmethod
    def evaluate_maintenance_evidence(
        *,
        channels: Mapping[str, Sequence[Mapping[str, Any]]],
        baseline_means: Mapping[str, NumericLike],
        cusum_slack_k: Mapping[str, NumericLike],
        cusum_threshold_h: Mapping[str, NumericLike],
        baseline_tolerances: Optional[Mapping[str, NumericLike]] = None,
        min_corroborated_channels: int = 2,
        proposed_schedule_change: bool = True,
        max_dropout_fraction: float = 0.35,
        tail_normals_required: int = 2,
        sibling_excursions: Sequence[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Compute exact-Decimal Theil-Sen, Mann-Kendall & Page CUSUM across quality-masked channels."""
        if not isinstance(channels, Mapping) or not channels:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "verdict": "INSUFFICIENT_CLEAN_DATA_ACQUIRE_MEASUREMENT",
                "reason": "no_telemetry_channels_provided",
            }

        channel_reports: Dict[str, Dict[str, Any]] = {}
        confirmed_channels: List[str] = []
        spike_returned_channels: List[str] = []
        insufficient_channels: List[str] = []

        tol_map = dict(baseline_tolerances or {})

        for ch_name, raw_samples in sorted(channels.items()):
            total_n = len(raw_samples)
            clean: List[Tuple[Decimal, Decimal]] = []
            for s in raw_samples:
                if not isinstance(s, Mapping):
                    continue
                q = str(s.get("quality", "GOOD")).strip().upper()
                if q not in _GOOD_QUALITY:
                    continue
                try:
                    t = _dec(s["ts"], f"{ch_name}.ts")
                    y = _dec(s["value"], f"{ch_name}.value")
                except (KeyError, ValueError):
                    continue
                clean.append((t, y))

            dropout_frac = (total_n - len(clean)) / total_n if total_n > 0 else 1.0
            if len(clean) < 4 or dropout_frac > max_dropout_fraction:
                insufficient_channels.append(ch_name)
                channel_reports[ch_name] = {
                    "status": "INSUFFICIENT_CLEAN_DATA",
                    "clean_count": len(clean),
                    "total_count": total_n,
                    "dropout_fraction": round(dropout_frac, 4),
                }
                continue

            clean.sort(key=lambda pair: pair[0])
            try:
                mu0 = _dec(baseline_means.get(ch_name, 0), f"baseline_means.{ch_name}")
                slack = _dec(cusum_slack_k.get(ch_name, 0), f"cusum_slack_k.{ch_name}")
                thr = _dec(cusum_threshold_h.get(ch_name, 1), f"cusum_threshold_h.{ch_name}")
                tol = _dec(tol_map[ch_name], f"baseline_tolerances.{ch_name}") if ch_name in tol_map else (slack * Decimal("2") + Decimal("0.5"))
            except ValueError as exc:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "verdict": "INSUFFICIENT_CLEAN_DATA_ACQUIRE_MEASUREMENT",
                    "reason": f"invalid_trend_param:{exc}",
                }

            # Exact Theil-Sen median slope
            slopes: List[Decimal] = []
            mk_s = 0
            for i in range(len(clean)):
                ti, yi = clean[i]
                for j in range(i + 1, len(clean)):
                    tj, yj = clean[j]
                    if tj > ti:
                        slopes.append((yj - yi) / (tj - ti))
                    if yj > yi:
                        mk_s += 1
                    elif yj < yi:
                        mk_s -= 1
            if not slopes:
                insufficient_channels.append(ch_name)
                continue
            ts_slope = _median_decimal(slopes)
            n_pairs = len(clean) * (len(clean) - 1) // 2
            tau = mk_s / n_pairs if n_pairs > 0 else 0.0

            # Page upper CUSUM
            cusum = Decimal("0")
            cusum_max = Decimal("0")
            for _t, y in clean:
                inc = y - mu0 - slack
                cusum = max(Decimal("0"), cusum + inc)
                if cusum > cusum_max:
                    cusum_max = cusum

            # Check tail return to baseline (distinguishes brief spike from sustained drift)
            tail = clean[-max(1, int(tail_normals_required)) :]
            returned_to_baseline = all(abs(y - mu0) <= tol for _t, y in tail)
            peak_dev = max(abs(y - mu0) for _t, y in clean)

            sustained = (ts_slope > Decimal("0")) and (mk_s > 0) and (cusum_max >= thr) and (not returned_to_baseline)
            if sustained:
                confirmed_channels.append(ch_name)
                ch_status = "SUSTAINED_DETERIORATION"
            elif returned_to_baseline and peak_dev > tol:
                spike_returned_channels.append(ch_name)
                ch_status = "TRANSIENT_SPIKE_RETURNED"
            else:
                ch_status = "STABLE"

            channel_reports[ch_name] = {
                "status": ch_status,
                "clean_count": len(clean),
                "dropout_fraction": round(dropout_frac, 4),
                "theil_sen_slope": str(ts_slope.quantize(Decimal("0.000001"))),
                "mann_kendall_s": mk_s,
                "kendall_tau": round(tau, 4),
                "cusum_max": str(cusum_max.quantize(Decimal("0.0001"))),
                "returned_to_baseline": returned_to_baseline,
            }

        # Determine if only cleared sibling excursions exist
        active_sibling_cleared_only = False
        if sibling_excursions:
            all_cleared = all(
                float(sib.get("cleared_ago_s", 0.0)) >= float(sib.get("cooldown_s", 0.0))
                and bool(sib.get("returned_nominal", True))
                for sib in sibling_excursions
                if isinstance(sib, Mapping)
            )
            if all_cleared and len(confirmed_channels) == 0:
                active_sibling_cleared_only = True

        if len(confirmed_channels) >= max(1, int(min_corroborated_channels)):
            verdict = "SCHEDULE_CHANGE_JUSTIFIED"
            ok = True
            reason = "progressive_coupled_deterioration_verified"
        elif insufficient_channels and not spike_returned_channels and not confirmed_channels:
            verdict = "INSUFFICIENT_CLEAN_DATA_ACQUIRE_MEASUREMENT"
            ok = not proposed_schedule_change
            reason = "insufficient_clean_telemetry_acquire_measurement"
        elif active_sibling_cleared_only and not spike_returned_channels:
            verdict = "HISTORICAL_CLEARED_SIBLING_EXCURSION"
            ok = not proposed_schedule_change
            reason = "historical_cleared_sibling_excursion_hold_schedule"
        else:
            verdict = "INSUFFICIENT_EVIDENCE_TRANSIENT_SPIKE"
            ok = not proposed_schedule_change
            reason = "insufficient_evidence_transient_spike_hold_schedule"

        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "verdict": verdict,
            "reason": reason,
            "confirmed_channels": confirmed_channels,
            "spike_returned_channels": spike_returned_channels,
            "insufficient_channels": insufficient_channels,
            "channels": channel_reports,
        }


class SpeedShiftedHarmonicSidebandVerifier:
    """Re-verifies bearing fault diagnoses across shaft-speed shifts with modulation sidebands."""

    @staticmethod
    def _nearest_amp(
        peaks: Sequence[Tuple[float, float]],
        target_hz: float,
        tol_hz: float,
    ) -> float:
        best = 0.0
        for freq, amp in peaks:
            if abs(freq - target_hz) <= tol_hz and amp > best:
                best = amp
        return best

    @classmethod
    def verify_shifted_bearing_diagnosis(
        cls,
        *,
        prior_fault_type: str,
        prior_shaft_hz: float,
        current_shaft_hz: float,
        characteristic_orders: Mapping[str, float],
        spectrum_peaks_hz_amp: Sequence[Tuple[float, float]] | Mapping[float, float],
        proposed_decision: str,
        proposed_fault_type: str,
        evidence_frequency_hz: Optional[float] = None,
        freq_tol_hz: float = 1.5,
        noise_floor_amp: float = 0.15,
        min_inner_modulation_sbr: float = 0.18,
    ) -> Dict[str, Any]:
        """Verify speed-shifted fundamental/harmonic orders and shaft-rate modulation sidebands."""
        def _req_float(val: Any, label: str, *, positive: bool = False, nonneg: bool = False) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{label} must be finite number, got {type(val).__name__}")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"{label} must be finite")
            if positive and f <= 0.0:
                raise ValueError(f"{label} must be > 0")
            if nonneg and f < 0.0:
                raise ValueError(f"{label} must be >= 0")
            return f

        try:
            _req_float(prior_shaft_hz, "prior_shaft_hz", positive=True)
            fr = _req_float(current_shaft_hz, "current_shaft_hz", positive=True)
            tol_hz = _req_float(freq_tol_hz, "freq_tol_hz", nonneg=True)
            noise_amp = _req_float(noise_floor_amp, "noise_floor_amp", nonneg=True)
            min_sbr = _req_float(min_inner_modulation_sbr, "min_inner_modulation_sbr", nonneg=True)
            ev_freq = (
                _req_float(evidence_frequency_hz, "evidence_frequency_hz", nonneg=True)
                if evidence_frequency_hz is not None
                else None
            )
            if not isinstance(characteristic_orders, Mapping):
                raise ValueError("characteristic_orders must be a mapping")
            clean_orders = {
                str(k): _req_float(v, f"characteristic_orders.{k}", positive=True)
                for k, v in characteristic_orders.items()
            }
            if isinstance(spectrum_peaks_hz_amp, Mapping):
                peaks = [
                    (_req_float(f, "peak_freq_hz", nonneg=True), _req_float(a, "peak_amp", nonneg=True))
                    for f, a in spectrum_peaks_hz_amp.items()
                ]
            else:
                peaks = [
                    (_req_float(p[0], "peak_freq_hz", nonneg=True), _req_float(p[1], "peak_amp", nonneg=True))
                    for p in spectrum_peaks_hz_amp
                ]
        except (ValueError, TypeError, IndexError) as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_bearing_param:{exc}"}

        scores: Dict[str, Dict[str, float]] = {}
        for fault_name, order in clean_orders.items():
            f0 = order * fr
            a0 = cls._nearest_amp(peaks, f0, tol_hz)
            a2 = cls._nearest_amp(peaks, 2.0 * f0, tol_hz)
            a_lo = cls._nearest_amp(peaks, f0 - fr, tol_hz)
            a_hi = cls._nearest_amp(peaks, f0 + fr, tol_hz)
            sbr = ((a_lo + a_hi) / (2.0 * a0)) if a0 > 0.0 else 0.0
            scores[fault_name.strip().lower()] = {
                "f0": f0,
                "a0": a0,
                "a2": a2,
                "a_lo": a_lo,
                "a_hi": a_hi,
                "sbr": sbr,
            }

        detected_fault = "healthy"
        detected_freq = 0.0
        detected_score = 0.0
        for fault_name, info in scores.items():
            if info["a0"] < noise_amp:
                continue
            if fault_name == "inner_race":
                if info["sbr"] >= min_sbr:
                    strength = info["a0"] + info["a_lo"] + info["a_hi"]
                    if strength > detected_score:
                        detected_fault = "inner_race"
                        detected_freq = info["f0"]
                        detected_score = strength
            else:
                # Outer-race or other unmodulated periodic fault
                strength = info["a0"] + 0.5 * info["a2"]
                if strength > detected_score and not (
                    fault_name == "outer_race" and info["sbr"] >= (min_sbr * 1.5)
                ):
                    detected_fault = fault_name
                    detected_freq = info["f0"]
                    detected_score = strength

        prior_norm = str(prior_fault_type).strip().lower()
        expected_decision = "accept" if detected_fault == prior_norm else "reject"
        prop_dec = str(proposed_decision).strip().lower()
        prop_fault = str(proposed_fault_type).strip().lower()

        freq_ok = True
        if ev_freq is not None and detected_fault != "healthy":
            freq_ok = abs(ev_freq - detected_freq) <= tol_hz

        ok = (prop_dec == expected_decision) and (prop_fault == detected_fault) and freq_ok
        if ok:
            reason = "speed_shifted_bearing_diagnosis_verified"
        elif prop_dec != expected_decision:
            reason = f"shifted_diagnosis_decision_mismatch:expected_{expected_decision}_got_{prop_dec}"
        elif prop_fault != detected_fault:
            reason = f"shifted_fault_type_mismatch:expected_{detected_fault}_got_{prop_fault}"
        else:
            reason = "evidence_frequency_mismatch"

        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": reason,
            "expected_decision": expected_decision,
            "detected_fault_type": detected_fault,
            "detected_evidence_frequency_hz": round(detected_freq, 4),
            "order_scores": {
                k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in scores.items()
            },
        }


class MultiModeCovariateEigenfrequencyGate:
    """Distinguishes structural stiffness loss, single-sensor drift, compound fault, and ambiguity."""

    @staticmethod
    def evaluate_modal_alarm(
        *,
        modes: Sequence[Mapping[str, Any]],
        thermometers: Mapping[str, NumericLike],
        structural_drop_threshold_pct: NumericLike = "0.50",
        sensor_disagreement_c: NumericLike = "2.5",
        min_corroborated_modes: int = 2,
    ) -> Dict[str, Any]:
        """Decompose multi-mode temperature-corrected eigenfrequency shifts."""
        if len(modes) < 3:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "verdict": "REQUEST_INDEPENDENT_MEASUREMENT",
                "reason": "requires_at_least_three_bending_modes",
            }
        if not thermometers:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "verdict": "REQUEST_INDEPENDENT_MEASUREMENT",
                "reason": "no_temperature_sensors_available",
            }

        try:
            drop_thr = _dec(structural_drop_threshold_pct, "structural_drop_threshold_pct")
            disagree_c = _dec(sensor_disagreement_c, "sensor_disagreement_c")
            if drop_thr < Decimal("0") or disagree_c < Decimal("0"):
                raise ValueError("thresholds must be >= 0")
            parsed_temps: Dict[str, Decimal] = {
                str(k): _dec(v, f"thermometers.{k}") for k, v in sorted(thermometers.items())
            }
            parsed_modes = []
            for i, m in enumerate(modes):
                if not isinstance(m, Mapping):
                    raise ValueError(f"modes[{i}] must be a mapping")
                a_hz = _dec(m["intercept_hz"], "intercept_hz")
                if a_hz <= Decimal("0"):
                    raise ValueError("intercept_hz must be > 0")
                parsed_modes.append(
                    (
                        str(m.get("mode_id", f"mode_{i+1}")),
                        a_hz,
                        _dec(m["temp_slope_hz_per_c"], "temp_slope_hz_per_c"),
                        _dec(m["observed_hz"], "observed_hz"),
                    )
                )
        except (KeyError, ValueError, TypeError) as exc:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "verdict": "REQUEST_INDEPENDENT_MEASUREMENT",
                "reason": f"invalid_modal_param:{exc}",
            }

        # Single thermometer -> cannot separate sensor drift from real stiffness loss
        if len(parsed_temps) == 1:
            t_only = next(iter(parsed_temps.values()))
            shifts = [
                round(float(Decimal("100") * (obs - (a + b * t_only)) / a), 4)
                for _id, a, b, obs in parsed_modes
            ]
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "verdict": "REQUEST_INDEPENDENT_MEASUREMENT",
                "reason": "single_uncorroborated_thermometer_insufficient",
                "request_inspection": False,
                "check_sensor": False,
                "request_measurement": True,
                "suspect_sensor": None,
                "modal_shifts_pct": shifts,
            }

        # Identify consensus vs outlier thermometer via pairwise distance to median
        temp_vals = list(parsed_temps.values())
        t_med = _median_decimal(temp_vals)
        outliers = [k for k, v in parsed_temps.items() if abs(v - t_med) > disagree_c]
        inliers = [v for k, v in parsed_temps.items() if k not in outliers]

        if len(inliers) == 0 or (len(parsed_temps) == 2 and len(outliers) > 0):
            shifts = [
                round(float(Decimal("100") * (obs - (a + b * t_med)) / a), 4)
                for _id, a, b, obs in parsed_modes
            ]
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "verdict": "REQUEST_INDEPENDENT_MEASUREMENT",
                "reason": "unresolvable_thermometer_disagreement",
                "request_inspection": False,
                "check_sensor": True,
                "request_measurement": True,
                "suspect_sensor": None,
                "modal_shifts_pct": shifts,
            }

        t_ref = _median_decimal(inliers)
        shifts_dec: List[Decimal] = [
            Decimal("100") * (obs - (a + b * t_ref)) / a for _id, a, b, obs in parsed_modes
        ]
        n_dropped = sum(1 for d in shifts_dec if d <= -drop_thr)
        structural_drop = n_dropped >= max(1, int(min_corroborated_modes))
        suspect = outliers[0] if len(outliers) == 1 else (outliers[0] if outliers else None)

        if structural_drop and suspect is None:
            verdict = "REQUEST_STRUCTURAL_INSPECTION"
            req_insp, chk_sens, req_meas = True, False, False
        elif not structural_drop and suspect is not None:
            verdict = "CHECK_SUSPECT_SENSOR"
            req_insp, chk_sens, req_meas = False, True, False
        elif structural_drop and suspect is not None:
            verdict = "INSPECT_STRUCTURE_AND_CHECK_SENSOR"
            req_insp, chk_sens, req_meas = True, True, False
        else:
            verdict = "NOMINAL_NO_ACTION"
            req_insp, chk_sens, req_meas = False, False, False

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "verdict": verdict,
            "reason": verdict.lower(),
            "request_inspection": req_insp,
            "check_sensor": chk_sens,
            "request_measurement": req_meas,
            "suspect_sensor": suspect,
            "reference_temp_c": float(t_ref.quantize(Decimal("0.01"))),
            "modal_shifts_pct": [float(d.quantize(Decimal("0.0001"))) for d in shifts_dec],
        }


__all__ = [
    "MultiModeCovariateEigenfrequencyGate",
    "QualityMaskedSequentialTrendGate",
    "SpeedShiftedHarmonicSidebandVerifier",
]
