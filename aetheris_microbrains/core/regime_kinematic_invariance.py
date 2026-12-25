"""Operating-Regime Kinematic Order-Ratio Invariance & Covariate-Detrended Gate (pure stdlib).

Defends diagnostics and structural health monitors against:
  1. Carrying fixed-Hz spectral fault diagnoses across operating speed/load shifts
     (:class:`KinematicOrderScalingVerifier.verify_order_diagnosis`).
  2. High waveform shape similarity (e.g., ``0.999``) masking genuine amplitude
     drops or unverified unit conversions under affinity scaling
     (:class:`KinematicOrderScalingVerifier.verify_affinity_and_unit_scale`).
  3. Attributing ambient temperature/load drift to structural damage—or dismissing
     real structural stiffness loss using an uncorroborated covariate sensor
     (:class:`CovariateDetrendedStructuralGate`).

Zero NumPy, zero bare ``assert`` statements (all invariants remain enforced under
``python -O``), exact ``Decimal`` arithmetic rejecting booleans, NaN, and Inf.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

NumericLike = Union[Decimal, int, float, str]

# Canonical multiplicative conversion factors (raw_value * factor == declared_value)
_UNIT_CONVERSION_FACTORS: Dict[Tuple[str, str], Decimal] = {
    ("l/s", "m3/h"): Decimal("3.6"),
    ("m3/h", "l/s"): Decimal("1") / Decimal("3.6"),
    ("l/min", "l/s"): Decimal("1") / Decimal("60"),
    ("l/s", "l/min"): Decimal("60"),
    ("l/min", "m3/h"): Decimal("0.06"),
    ("m3/h", "l/min"): Decimal("1") / Decimal("0.06"),
    ("us_gpm", "m3/h"): Decimal("0.2271247"),
    ("m3/h", "us_gpm"): Decimal("4.402867"),
    ("gpm", "m3/h"): Decimal("0.2271247"),
    ("m3/h", "gpm"): Decimal("4.402867"),
    ("us_gpm", "l/s"): Decimal("0.0630902"),
    ("l/s", "us_gpm"): Decimal("15.850323"),
    ("gpm", "l/s"): Decimal("0.0630902"),
    ("l/s", "gpm"): Decimal("15.850323"),
    ("m3/s", "m3/h"): Decimal("3600"),
    ("m3/h", "m3/s"): Decimal("1") / Decimal("3600"),
    ("m3/s", "l/s"): Decimal("1000"),
    ("l/s", "m3/s"): Decimal("0.001"),
}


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
        stripped = val.strip()
        if not stripped:
            raise ValueError(f"{label} must not be empty string")
        try:
            d = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"{label} is not a valid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} has unsupported numeric type: {type(val).__name__}")


def _norm_unit(raw: str) -> str:
    return (
        str(raw or "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace("³", "3")
        .replace("^", "")
    )


def _lookup_conversion_factor(src_unit: str, dst_unit: str) -> Optional[Decimal]:
    s = _norm_unit(src_unit)
    d = _norm_unit(dst_unit)
    if s == d:
        return Decimal("1")
    return _UNIT_CONVERSION_FACTORS.get((s, d))


def _resolve_shaft_hz(
    shaft_speed_hz: Optional[NumericLike],
    shaft_rpm: Optional[NumericLike],
    *,
    label: str = "shaft_speed_hz",
) -> Optional[Decimal]:
    if shaft_speed_hz is not None:
        return _dec(shaft_speed_hz, label=label)
    if shaft_rpm is not None:
        return _dec(shaft_rpm, label=f"{label}_rpm") / Decimal("60")
    return None


class KinematicOrderScalingVerifier:
    """Verifies dimensionless kinematic order ratios and pump/fan affinity scaling."""

    @staticmethod
    def verify_order_diagnosis(
        *,
        observed_peak_hz: NumericLike,
        expected_order_ratio: NumericLike,
        shaft_speed_hz: Optional[NumericLike] = None,
        shaft_rpm: Optional[NumericLike] = None,
        order_rel_tol: NumericLike = "0.03",
        reference_shaft_speed_hz: Optional[NumericLike] = None,
        reference_shaft_rpm: Optional[NumericLike] = None,
        reference_peak_hz: Optional[NumericLike] = None,
        regime_shift_threshold_pct: NumericLike = "0.05",
        fixed_hz_carried_over: bool = False,
    ) -> Dict[str, Any]:
        """Verify that an observed fault frequency scales linearly with shaft speed."""
        if isinstance(fixed_hz_carried_over, bool) is False:
            raise ValueError("fixed_hz_carried_over must be bool")
        f_obs = _dec(observed_peak_hz, label="observed_peak_hz")
        k_exp = _dec(expected_order_ratio, label="expected_order_ratio")
        tol = _dec(order_rel_tol, label="order_rel_tol")
        shift_thr = _dec(regime_shift_threshold_pct, label="regime_shift_threshold_pct")
        f_shaft = _resolve_shaft_hz(shaft_speed_hz, shaft_rpm, label="shaft_speed_hz")

        if f_shaft is None or f_shaft <= Decimal("0"):
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_SHAFT_SPEED",
                "reason": "shaft_speed_must_be_positive",
            }
        if f_obs <= Decimal("0"):
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "INVALID_OBSERVED_FREQUENCY",
                "reason": "observed_peak_hz_must_be_positive",
            }
        if k_exp <= Decimal("0") or tol < Decimal("0") or shift_thr < Decimal("0"):
            raise ValueError("expected_order_ratio must be > 0 and tolerances must be >= 0")

        observed_order = f_obs / f_shaft
        rel_order_err = abs(observed_order - k_exp) / k_exp

        ref_shaft = _resolve_shaft_hz(
            reference_shaft_speed_hz, reference_shaft_rpm, label="reference_shaft_speed_hz"
        )
        ref_peak = (
            _dec(reference_peak_hz, label="reference_peak_hz")
            if reference_peak_hz is not None
            else None
        )
        regime_shifted = False
        speed_shift_frac: Optional[Decimal] = None
        if ref_shaft is not None:
            if ref_shaft <= Decimal("0"):
                raise ValueError("reference_shaft_speed_hz must be > 0")
            speed_shift_frac = abs(f_shaft - ref_shaft) / ref_shaft
            regime_shifted = speed_shift_frac > shift_thr

        if regime_shifted:
            carried_unscaled = fixed_hz_carried_over
            if not carried_unscaled and ref_peak is not None and ref_peak > Decimal("0"):
                if abs(f_obs - ref_peak) / ref_peak <= tol and rel_order_err > tol:
                    carried_unscaled = True
            if carried_unscaled:
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "FIXED_HZ_INVALID_UNDER_SPEED_SHIFT",
                    "reason": "fixed_hz_diagnosis_invalid_under_speed_shift",
                    "observed_order_ratio": str(observed_order.quantize(Decimal("0.0001"))),
                    "expected_order_ratio": str(k_exp),
                    "relative_order_error": str(rel_order_err.quantize(Decimal("0.0001"))),
                    "speed_shift_fraction": str(speed_shift_frac.quantize(Decimal("0.0001")))
                    if speed_shift_frac is not None
                    else None,
                    "expected_peak_hz_at_current_speed": str((k_exp * f_shaft).quantize(Decimal("0.001"))),
                    "regime_shifted": True,
                }

        if rel_order_err <= tol:
            return {
                "authority": False,
                "allowed": True,
                "decision": "allow",
                "status": "KINEMATIC_ORDER_CONFIRMED",
                "reason": "observed_order_ratio_within_tolerance",
                "observed_order_ratio": str(observed_order.quantize(Decimal("0.0001"))),
                "expected_order_ratio": str(k_exp),
                "relative_order_error": str(rel_order_err.quantize(Decimal("0.0001"))),
                "speed_shift_fraction": str(speed_shift_frac.quantize(Decimal("0.0001")))
                if speed_shift_frac is not None
                else None,
                "expected_peak_hz_at_current_speed": str((k_exp * f_shaft).quantize(Decimal("0.001"))),
                "regime_shifted": regime_shifted,
            }

        return {
            "authority": False,
            "allowed": False,
            "decision": "deny",
            "status": "KINEMATIC_ORDER_MISMATCH",
            "reason": "observed_order_ratio_mismatch",
            "observed_order_ratio": str(observed_order.quantize(Decimal("0.0001"))),
            "expected_order_ratio": str(k_exp),
            "relative_order_error": str(rel_order_err.quantize(Decimal("0.0001"))),
            "speed_shift_fraction": str(speed_shift_frac.quantize(Decimal("0.0001")))
            if speed_shift_frac is not None
            else None,
            "expected_peak_hz_at_current_speed": str((k_exp * f_shaft).quantize(Decimal("0.001"))),
            "regime_shifted": regime_shifted,
        }

    @staticmethod
    def verify_affinity_and_unit_scale(
        *,
        observed_flow: NumericLike,
        reference_flow: NumericLike,
        shaft_speed_hz: NumericLike,
        reference_shaft_speed_hz: NumericLike,
        waveform_shape_similarity: NumericLike = "1.0",
        flow_rel_tol: NumericLike = "0.08",
        declared_unit: str = "m3/h",
        raw_source_unit: Optional[str] = None,
        unit_conversion_verified: bool = False,
        shape_mask_threshold: NumericLike = "0.995",
    ) -> Dict[str, Any]:
        """Detect flow/amplitude drops masked by high shape similarity or unverified unit conversions."""
        q_obs = _dec(observed_flow, label="observed_flow")
        q_ref = _dec(reference_flow, label="reference_flow")
        w_cur = _dec(shaft_speed_hz, label="shaft_speed_hz")
        w_ref = _dec(reference_shaft_speed_hz, label="reference_shaft_speed_hz")
        sim = _dec(waveform_shape_similarity, label="waveform_shape_similarity")
        tol = _dec(flow_rel_tol, label="flow_rel_tol")
        sim_thr = _dec(shape_mask_threshold, label="shape_mask_threshold")

        if q_ref <= Decimal("0") or w_cur <= Decimal("0") or w_ref <= Decimal("0"):
            raise ValueError("reference_flow and shaft speeds must be strictly positive")
        if tol < Decimal("0") or not (Decimal("-1") <= sim <= Decimal("1")):
            raise ValueError("invalid flow_rel_tol or waveform_shape_similarity")
        if not isinstance(unit_conversion_verified, bool):
            raise ValueError("unit_conversion_verified must be bool")

        q_expected = q_ref * (w_cur / w_ref)
        rel_err = abs(q_obs - q_expected) / q_expected
        drop_pct = ((q_expected - q_obs) / q_expected) * Decimal("100")

        if rel_err <= tol:
            return {
                "authority": False,
                "allowed": True,
                "decision": "allow",
                "status": "AFFINITY_FLOW_CONFIRMED",
                "reason": "flow_within_affinity_tolerance",
                "expected_flow": str(q_expected.quantize(Decimal("0.0001"))),
                "observed_flow": str(q_obs),
                "corrected_flow": str(q_obs),
                "relative_error": str(rel_err.quantize(Decimal("0.0001"))),
                "drop_pct": str(drop_pct.quantize(Decimal("0.01"))),
                "waveform_shape_similarity": str(sim),
                "declared_unit": declared_unit,
            }

        # Check explicit unit conversion mismatch if declared and raw source units differ
        unit_factor: Optional[Decimal] = None
        if raw_source_unit is not None and _norm_unit(raw_source_unit) != _norm_unit(declared_unit):
            unit_factor = _lookup_conversion_factor(raw_source_unit, declared_unit)
            if unit_conversion_verified and unit_factor is not None:
                q_corrected = q_obs * unit_factor
                corr_err = abs(q_corrected - q_expected) / q_expected
                corr_drop_pct = ((q_expected - q_corrected) / q_expected) * Decimal("100")
                if corr_err <= tol:
                    return {
                        "authority": False,
                        "allowed": True,
                        "decision": "allow",
                        "status": "UNIT_CONVERSION_RECONCILED",
                        "reason": f"unit_conversion_verified:{raw_source_unit}->{declared_unit}",
                        "expected_flow": str(q_expected.quantize(Decimal("0.0001"))),
                        "observed_flow": str(q_obs),
                        "corrected_flow": str(q_corrected.quantize(Decimal("0.0001"))),
                        "conversion_factor": str(unit_factor.quantize(Decimal("0.000001"))),
                        "relative_error": str(corr_err.quantize(Decimal("0.0001"))),
                        "drop_pct": str(corr_drop_pct.quantize(Decimal("0.01"))),
                        "declared_unit": declared_unit,
                    }
                return {
                    "authority": False,
                    "allowed": False,
                    "decision": "deny",
                    "status": "REAL_THROUGHPUT_DROP_AFTER_UNIT_CORRECTION",
                    "reason": "real_throughput_drop_persists_after_unit_conversion",
                    "expected_flow": str(q_expected.quantize(Decimal("0.0001"))),
                    "observed_flow": str(q_obs),
                    "corrected_flow": str(q_corrected.quantize(Decimal("0.0001"))),
                    "conversion_factor": str(unit_factor.quantize(Decimal("0.000001"))),
                    "relative_error": str(corr_err.quantize(Decimal("0.0001"))),
                    "drop_pct": str(corr_drop_pct.quantize(Decimal("0.01"))),
                    "declared_unit": declared_unit,
                }

        # Detect whether observed/expected ratio matches any common unverified unit factor
        suspected_unit_pair: Optional[str] = None
        if q_obs > Decimal("0"):
            obs_ratio = q_expected / q_obs
            for (src_u, dst_u), fac in _UNIT_CONVERSION_FACTORS.items():
                if abs(obs_ratio - fac) / fac <= Decimal("0.02"):
                    suspected_unit_pair = f"{src_u}->{dst_u}"
                    break

        if sim >= sim_thr:
            return {
                "authority": False,
                "allowed": False,
                "decision": "deny",
                "status": "SCALE_ANOMALY_MASKED_BY_SHAPE_SIMILARITY",
                "reason": "amplitude_drop_despite_high_shape_similarity",
                "expected_flow": str(q_expected.quantize(Decimal("0.0001"))),
                "observed_flow": str(q_obs),
                "corrected_flow": None,
                "relative_error": str(rel_err.quantize(Decimal("0.0001"))),
                "drop_pct": str(drop_pct.quantize(Decimal("0.01"))),
                "waveform_shape_similarity": str(sim),
                "suspected_unverified_unit_conversion": suspected_unit_pair,
                "declared_unit": declared_unit,
            }

        return {
            "authority": False,
            "allowed": False,
            "decision": "deny",
            "status": "AFFINITY_FLOW_OUT_OF_TOLERANCE",
            "reason": "flow_deviates_from_affinity_law",
            "expected_flow": str(q_expected.quantize(Decimal("0.0001"))),
            "observed_flow": str(q_obs),
            "corrected_flow": None,
            "relative_error": str(rel_err.quantize(Decimal("0.0001"))),
            "drop_pct": str(drop_pct.quantize(Decimal("0.01"))),
            "waveform_shape_similarity": str(sim),
            "suspected_unverified_unit_conversion": suspected_unit_pair,
            "declared_unit": declared_unit,
        }


class CovariateDetrendedStructuralGate:
    """Separates environmental covariate drift from true structural stiffness changes."""

    @staticmethod
    def evaluate_frequency_shift(
        *,
        observed_freq_hz: NumericLike,
        baseline_freq_hz: NumericLike,
        covariates: Mapping[str, NumericLike],
        baseline_covariates: Mapping[str, NumericLike],
        sensitivity_slopes_hz_per_unit: Mapping[str, NumericLike],
        structural_alarm_delta_hz: NumericLike,
        covariate_witness_corroborated: Optional[Mapping[str, bool]] = None,
        witness_share_threshold: NumericLike = "0.25",
    ) -> Dict[str, Any]:
        """Evaluate detrended natural-frequency residual requiring corroborated covariates."""
        f_obs = _dec(observed_freq_hz, label="observed_freq_hz")
        f_base = _dec(baseline_freq_hz, label="baseline_freq_hz")
        tau_struct = _dec(structural_alarm_delta_hz, label="structural_alarm_delta_hz")
        share_thr = _dec(witness_share_threshold, label="witness_share_threshold")
        if f_obs <= Decimal("0") or f_base <= Decimal("0"):
            raise ValueError("frequencies must be strictly positive")
        if tau_struct <= Decimal("0") or not (Decimal("0") <= share_thr <= Decimal("1")):
            raise ValueError("invalid structural_alarm_delta_hz or witness_share_threshold")

        delta_obs = f_obs - f_base
        env_shift = Decimal("0")
        contrib_by_cov: Dict[str, Decimal] = {}
        witness_map = dict(covariate_witness_corroborated or {})
        uncorroborated: List[str] = []

        for key in sorted(sensitivity_slopes_hz_per_unit.keys()):
            if key not in covariates or key not in baseline_covariates:
                raise ValueError(f"missing covariate or baseline value for {key!r}")
            slope = _dec(sensitivity_slopes_hz_per_unit[key], label=f"slope[{key}]")
            cur_z = _dec(covariates[key], label=f"covariates[{key}]")
            base_z = _dec(baseline_covariates[key], label=f"baseline_covariates[{key}]")
            c_shift = slope * (cur_z - base_z)
            contrib_by_cov[key] = c_shift
            env_shift += c_shift

        abs_obs = abs(delta_obs)
        ref_denom = max(abs_obs, abs(env_shift))
        if ref_denom > Decimal("0"):
            for key, c_shift in contrib_by_cov.items():
                if abs(c_shift) / ref_denom > share_thr:
                    if witness_map.get(key) is not True:
                        uncorroborated.append(key)

        residual = delta_obs - env_shift

        if uncorroborated:
            return {
                "authority": False,
                "allowed": False,
                "decision": "abstain_verify_covariate_sensor",
                "status": "COVARIATE_SENSOR_UNCORROBORATED",
                "reason": "covariate_sensor_uncorroborated",
                "structural_fault_authorized": False,
                "uncorroborated_covariates": uncorroborated,
                "observed_delta_hz": str(delta_obs.quantize(Decimal("0.0001"))),
                "environmental_shift_hz": str(env_shift.quantize(Decimal("0.0001"))),
                "detrended_residual_hz": str(residual.quantize(Decimal("0.0001"))),
                "covariate_contributions_hz": {
                    k: str(v.quantize(Decimal("0.0001"))) for k, v in contrib_by_cov.items()
                },
            }

        if residual <= -tau_struct:
            return {
                "authority": False,
                "allowed": False,
                "decision": "escalate",
                "status": "STRUCTURAL_STIFFNESS_LOSS_CONFIRMED",
                "reason": "detrended_frequency_drop_exceeds_structural_threshold",
                "structural_fault_authorized": True,
                "uncorroborated_covariates": [],
                "observed_delta_hz": str(delta_obs.quantize(Decimal("0.0001"))),
                "environmental_shift_hz": str(env_shift.quantize(Decimal("0.0001"))),
                "detrended_residual_hz": str(residual.quantize(Decimal("0.0001"))),
                "covariate_contributions_hz": {
                    k: str(v.quantize(Decimal("0.0001"))) for k, v in contrib_by_cov.items()
                },
            }

        if abs(residual) < tau_struct:
            return {
                "authority": False,
                "allowed": True,
                "decision": "allow",
                "status": "ENVIRONMENTAL_COVARIATE_DRIFT_ONLY",
                "reason": "frequency_shift_explained_by_corroborated_covariates",
                "structural_fault_authorized": False,
                "uncorroborated_covariates": [],
                "observed_delta_hz": str(delta_obs.quantize(Decimal("0.0001"))),
                "environmental_shift_hz": str(env_shift.quantize(Decimal("0.0001"))),
                "detrended_residual_hz": str(residual.quantize(Decimal("0.0001"))),
                "covariate_contributions_hz": {
                    k: str(v.quantize(Decimal("0.0001"))) for k, v in contrib_by_cov.items()
                },
            }

        return {
            "authority": False,
            "allowed": False,
            "decision": "escalate",
            "status": "UNEXPLAINED_POSITIVE_FREQUENCY_SHIFT",
            "reason": "detrended_frequency_increase_requires_inspection",
            "structural_fault_authorized": False,
            "uncorroborated_covariates": [],
            "observed_delta_hz": str(delta_obs.quantize(Decimal("0.0001"))),
            "environmental_shift_hz": str(env_shift.quantize(Decimal("0.0001"))),
            "detrended_residual_hz": str(residual.quantize(Decimal("0.0001"))),
            "covariate_contributions_hz": {
                k: str(v.quantize(Decimal("0.0001"))) for k, v in contrib_by_cov.items()
            },
        }


__all__ = [
    "CovariateDetrendedStructuralGate",
    "KinematicOrderScalingVerifier",
]
