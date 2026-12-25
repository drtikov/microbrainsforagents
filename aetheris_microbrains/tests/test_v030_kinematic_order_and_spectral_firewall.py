"""Tests for v0.30 Kinematic Order-Ratio Invariance, Covariate Detrending & Spectral Window Firewall."""

from __future__ import annotations

import math

import pytest

from aetheris_microbrains.core.regime_kinematic_invariance import (
    CovariateDetrendedStructuralGate,
    KinematicOrderScalingVerifier,
)
from aetheris_microbrains.core.spectral_window_firewall import (
    CoherentWindowNormalizer,
    ContiguousSamplingAuditor,
)


def test_order_ratio_invariance_and_fixed_hz_rejection() -> None:
    # Fault order k = 4.0 holds at 25 Hz (100 Hz) and at shifted 30 Hz (120 Hz)
    ok_res = KinematicOrderScalingVerifier.verify_order_diagnosis(
        observed_peak_hz=120.0,
        shaft_speed_hz=30.0,
        expected_order_ratio=4.0,
        reference_shaft_speed_hz=25.0,
        reference_peak_hz=100.0,
    )
    assert ok_res["allowed"] is True
    assert ok_res["status"] == "KINEMATIC_ORDER_CONFIRMED"
    assert ok_res["regime_shifted"] is True

    # Carrying fixed 100 Hz diagnosis unscaled after 20% speed shift fails closed
    bad_res = KinematicOrderScalingVerifier.verify_order_diagnosis(
        observed_peak_hz=100.0,
        shaft_speed_hz=30.0,
        expected_order_ratio=4.0,
        reference_shaft_speed_hz=25.0,
        reference_peak_hz=100.0,
    )
    assert bad_res["allowed"] is False
    assert bad_res["status"] == "FIXED_HZ_INVALID_UNDER_SPEED_SHIFT"
    assert bad_res["reason"] == "fixed_hz_diagnosis_invalid_under_speed_shift"

    # Explicit fixed_hz_carried_over flag also blocks under speed shift
    flag_bad = KinematicOrderScalingVerifier.verify_order_diagnosis(
        observed_peak_hz=105.0,
        shaft_speed_hz=30.0,
        expected_order_ratio=4.0,
        reference_shaft_speed_hz=25.0,
        fixed_hz_carried_over=True,
    )
    assert flag_bad["allowed"] is False
    assert flag_bad["status"] == "FIXED_HZ_INVALID_UNDER_SPEED_SHIFT"

    # Zero or negative shaft speed fails closed
    zero_spd = KinematicOrderScalingVerifier.verify_order_diagnosis(
        observed_peak_hz=120.0,
        shaft_speed_hz=0.0,
        expected_order_ratio=4.0,
    )
    assert zero_spd["allowed"] is False
    assert zero_spd["status"] == "INVALID_SHAFT_SPEED"

    # RPM conversion equivalence (1800 RPM == 30 Hz)
    rpm_res = KinematicOrderScalingVerifier.verify_order_diagnosis(
        observed_peak_hz=120.0,
        shaft_rpm=1800.0,
        expected_order_ratio=4.0,
    )
    assert rpm_res["allowed"] is True


def test_affinity_and_unit_scale_disambiguation_under_high_shape_match() -> None:
    # 30% flow drop masked by 0.999 waveform shape similarity MUST be rejected
    drop = KinematicOrderScalingVerifier.verify_affinity_and_unit_scale(
        observed_flow=25.2,
        reference_flow=36.0,
        shaft_speed_hz=25.0,
        reference_shaft_speed_hz=25.0,
        waveform_shape_similarity="0.999",
    )
    assert drop["allowed"] is False
    assert drop["status"] == "SCALE_ANOMALY_MASKED_BY_SHAPE_SIMILARITY"
    assert drop["reason"] == "amplitude_drop_despite_high_shape_similarity"

    # Verified unit conversion (10 L/s -> 36 m3/h) reconciles cleanly
    reconciled = KinematicOrderScalingVerifier.verify_affinity_and_unit_scale(
        observed_flow=10.0,
        reference_flow=36.0,
        shaft_speed_hz=25.0,
        reference_shaft_speed_hz=25.0,
        waveform_shape_similarity="0.999",
        declared_unit="m3/h",
        raw_source_unit="L/s",
        unit_conversion_verified=True,
    )
    assert reconciled["allowed"] is True
    assert reconciled["status"] == "UNIT_CONVERSION_RECONCILED"
    assert float(reconciled["corrected_flow"]) == pytest.approx(36.0, rel=1e-4)

    # Verified unit conversion where REAL throughput drop STILL exists (7 L/s -> 25.2 m3/h < 36 m3/h)
    still_low = KinematicOrderScalingVerifier.verify_affinity_and_unit_scale(
        observed_flow=7.0,
        reference_flow=36.0,
        shaft_speed_hz=25.0,
        reference_shaft_speed_hz=25.0,
        waveform_shape_similarity="0.999",
        declared_unit="m3/h",
        raw_source_unit="L/s",
        unit_conversion_verified=True,
    )
    assert still_low["allowed"] is False
    assert still_low["status"] == "REAL_THROUGHPUT_DROP_AFTER_UNIT_CORRECTION"

    # Affinity scaling: half shaft speed -> half expected flow
    aff_ok = KinematicOrderScalingVerifier.verify_affinity_and_unit_scale(
        observed_flow=18.0,
        reference_flow=36.0,
        shaft_speed_hz=12.5,
        reference_shaft_speed_hz=25.0,
        waveform_shape_similarity="0.999",
    )
    assert aff_ok["allowed"] is True
    assert aff_ok["status"] == "AFFINITY_FLOW_CONFIRMED"


def test_covariate_detrended_structural_gate_requires_witness() -> None:
    # Uncorroborated thermometer cannot dismiss a frequency drop as ambient drift
    uncorr = CovariateDetrendedStructuralGate.evaluate_frequency_shift(
        observed_freq_hz=9.8,
        baseline_freq_hz=10.0,
        covariates={"temp_c": 40.0},
        baseline_covariates={"temp_c": 20.0},
        sensitivity_slopes_hz_per_unit={"temp_c": -0.01},
        structural_alarm_delta_hz=0.05,
        covariate_witness_corroborated={"temp_c": False},
    )
    assert uncorr["allowed"] is False
    assert uncorr["status"] == "COVARIATE_SENSOR_UNCORROBORATED"
    assert uncorr["structural_fault_authorized"] is False

    # Corroborated ambient shift fully explains -0.2 Hz -> drift only (allowed)
    drift = CovariateDetrendedStructuralGate.evaluate_frequency_shift(
        observed_freq_hz=9.8,
        baseline_freq_hz=10.0,
        covariates={"temp_c": 40.0},
        baseline_covariates={"temp_c": 20.0},
        sensitivity_slopes_hz_per_unit={"temp_c": -0.01},
        structural_alarm_delta_hz=0.05,
        covariate_witness_corroborated={"temp_c": True},
    )
    assert drift["allowed"] is True
    assert drift["status"] == "ENVIRONMENTAL_COVARIATE_DRIFT_ONLY"

    # Residual drop beyond environmental shift confirms structural stiffness loss
    dmg = CovariateDetrendedStructuralGate.evaluate_frequency_shift(
        observed_freq_hz=9.6,
        baseline_freq_hz=10.0,
        covariates={"temp_c": 40.0},
        baseline_covariates={"temp_c": 20.0},
        sensitivity_slopes_hz_per_unit={"temp_c": -0.01},
        structural_alarm_delta_hz=0.05,
        covariate_witness_corroborated={"temp_c": True},
    )
    assert dmg["allowed"] is False
    assert dmg["status"] == "STRUCTURAL_STIFFNESS_LOSS_CONFIRMED"
    assert dmg["structural_fault_authorized"] is True


def test_spectral_sampling_auditor_rejects_gaps_nulls_zero_runs_aliasing_and_short_windows() -> None:
    fs = 100.0
    ts = [i / fs for i in range(100)]
    vals = [math.sin(2.0 * math.pi * 10.0 * t) for t in ts]

    ok = ContiguousSamplingAuditor.audit_series(
        ts,
        vals,
        target_max_freq_hz=40.0,
        required_freq_resolution_hz=1.0,
    )
    assert ok["ok"] is True

    # Null sample rejected
    vals_null = list(vals)
    vals_null[10] = None
    r_null = ContiguousSamplingAuditor.audit_series(ts, vals_null)
    assert r_null["ok"] is False
    assert r_null["reason"] == "null_or_nonfinite_sample_in_window"

    # Gapped series rejected
    ts_gap = [t if i < 50 else t + 0.05 for i, t in enumerate(ts)]
    r_gap = ContiguousSamplingAuditor.audit_series(ts_gap, vals)
    assert r_gap["ok"] is False
    assert r_gap["reason"] == "gapped_time_series_refused_for_spectral_extraction"

    # Zero-imputed dropout run rejected
    vals_zero = list(vals)
    for idx in range(20, 26):
        vals_zero[idx] = 0.0
    r_zero = ContiguousSamplingAuditor.audit_series(ts, vals_zero, forbid_zero_run_length=4)
    assert r_zero["ok"] is False
    assert r_zero["reason"] == "suspected_zero_imputed_dropout_run"

    # Nyquist aliasing rejected
    r_nyq = ContiguousSamplingAuditor.audit_series(ts, vals, target_max_freq_hz=55.0)
    assert r_nyq["ok"] is False
    assert r_nyq["reason"] == "nyquist_aliasing_target_exceeds_half_sampling_rate"

    # Insufficient Rayleigh resolution rejected (fs/N = 100/100 = 1.0 > 0.5)
    r_res = ContiguousSamplingAuditor.audit_series(ts, vals, required_freq_resolution_hz=0.5)
    assert r_res["ok"] is False
    assert r_res["reason"] == "window_too_short_for_frequency_resolution"

    # Too few samples rejected
    r_short = ContiguousSamplingAuditor.audit_series(ts[:4], vals[:4])
    assert r_short["ok"] is False
    assert r_short["reason"] == "insufficient_sample_count"


def test_coherent_window_normalizer_and_goertzel_dft_bin() -> None:
    fs = 256.0
    n = 256
    amp_true = 2.5
    freq = 16.0
    signal = [1.2 + amp_true * math.sin(2.0 * math.pi * freq * (i / fs)) for i in range(n)]

    dft = CoherentWindowNormalizer.evaluate_coherent_dft_bin(
        signal,
        fs_hz=fs,
        target_freq_hz=freq,
        window_kind="hann",
        remove_dc=True,
    )
    assert dft["single_sided_peak_amplitude"] == pytest.approx(amp_true, rel=1e-2)

    # Proper sum(w) scaling passes
    ok = CoherentWindowNormalizer.verify_amplitude_scaling(
        raw_dft_magnitude=dft["raw_dft_magnitude"],
        n_samples=n,
        window_kind="hann",
        claimed_peak_amplitude=dft["single_sided_peak_amplitude"],
    )
    assert ok["ok"] is True

    # Naive 1/N scaling (~half amplitude for Hann!) fails with explicit reason
    naive_amp = (2.0 * dft["raw_dft_magnitude"]) / float(n)
    bad = CoherentWindowNormalizer.verify_amplitude_scaling(
        raw_dft_magnitude=dft["raw_dft_magnitude"],
        n_samples=n,
        window_kind="hann",
        claimed_peak_amplitude=naive_amp,
    )
    assert bad["ok"] is False
    assert bad["reason"] == "window_coherent_gain_normalization_missing"
