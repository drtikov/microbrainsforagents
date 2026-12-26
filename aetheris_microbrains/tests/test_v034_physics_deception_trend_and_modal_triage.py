"""Tests for v0.34 Phase 2 (Physics Deception & Coupled Load) & Phase 3 (Trend, Sidebands & Modal Triage)."""

from __future__ import annotations

import math

from aetheris_microbrains.core.physics_deception_and_coupled_load import (
    ConstantSpeedImplicitTorqueEstimator,
    CrossPlanePhysicsParityObserver,
    CyclicReplayAndFlatlineSpoofDetector,
)
from aetheris_microbrains.core.progressive_triage_and_modal_verifier import (
    MultiModeCovariateEigenfrequencyGate,
    QualityMaskedSequentialTrendGate,
    SpeedShiftedHarmonicSidebandVerifier,
)


def test_cross_plane_physics_parity_and_replay_detection() -> None:
    # Balanced pump: 100 m3/h @ 50 m head -> P_hyd = 13.62 kW -> P_elec ~ 19.0 kW
    ok_eh = CrossPlanePhysicsParityObserver.verify_electro_hydraulic_balance(
        elec_power_kw=19.2,
        flow_m3_h=100.0,
        head_m=50.0,
    )
    assert ok_eh["ok"] is True

    spoof_eh = CrossPlanePhysicsParityObserver.verify_electro_hydraulic_balance(
        elec_power_kw=42.0,
        flow_m3_h=100.0,
        head_m=50.0,
    )
    assert spoof_eh["ok"] is False
    assert spoof_eh["reason"] == "cross_plane_electro_hydraulic_spoofing_mismatch"

    # Hardwired trip vs HMI normal deception
    split = CrossPlanePhysicsParityObserver.verify_electro_thermal_and_integrator_parity(
        joule_heat_watts=100.0,
        observed_temp_delta_c=1.0,
        thermal_capacity_j_per_c=5000.0,
        duration_s=10.0,
        hardwired_trip_bit=True,
        hmi_reports_normal=True,
    )
    assert split["ok"] is False
    assert split["reason"] == "split_horizon_control_room_deception"

    # Thermal flatline during sustained Joule heating
    flat_th = CrossPlanePhysicsParityObserver.verify_electro_thermal_and_integrator_parity(
        joule_heat_watts=5000.0,
        observed_temp_delta_c=0.1,
        thermal_capacity_j_per_c=1000.0,
        duration_s=5.0,
        thermal_margin_c=3.0,
    )
    assert flat_th["ok"] is False
    assert flat_th["reason"] == "cross_plane_thermal_flatline_spoofing_mismatch"

    # Flatline & cyclic replay spoof detector
    flat = CyclicReplayAndFlatlineSpoofDetector.detect_replay_or_flatline([10.0] * 12, active_load=True)
    assert flat["ok"] is False and flat["reason"] == "unphysical_flatline_under_active_load"

    seg = [1.0, 2.5, 4.1, 3.0, 1.8, 2.9]
    replay = CyclicReplayAndFlatlineSpoofDetector.detect_replay_or_flatline(seg * 4, min_lag=3, max_lag=12)
    assert replay["ok"] is False and replay["reason"] == "cyclic_telemetry_replay_detected"


def test_constant_speed_implicit_torque_overload_and_observability_guard() -> None:
    spd = [1500.0, 1502.0, 1499.0, 1501.0, 1500.0, 1498.0]
    cur = [10.0, 10.2, 10.5, 11.8, 12.6, 13.5]
    pwr = [12.0, 12.3, 12.8, 14.5, 15.9, 17.4]
    tmp = [45.0, 46.0, 48.0, 53.0, 58.0, 63.0]
    vib = [1.5, 1.6, 1.8, 2.4, 3.1, 3.9]

    res = ConstantSpeedImplicitTorqueEstimator.assess_coupled_drive_load(
        speed_rpm_series=spd,
        current_a_series=cur,
        power_kw_series=pwr,
        temp_c_series=tmp,
        vibration_rms_series=vib,
        stator_resistance_ohm=0.2,
    )
    assert res["ok"] is True
    assert res["status"] == "CONSTANT_SPEED_COUPLED_MECHANICAL_OVERLOAD"
    assert res["implicit_torque_rise_nm"] > 0.0

    # Claiming single unmeasured root cause without torque sensor -> denied
    overclaim = ConstantSpeedImplicitTorqueEstimator.assess_coupled_drive_load(
        speed_rpm_series=spd,
        current_a_series=cur,
        power_kw_series=pwr,
        temp_c_series=tmp,
        vibration_rms_series=vib,
        direct_torque_sensor_present=False,
        mounting_config_verified=False,
        claimed_single_root_cause="winding_insulation_short",
    )
    assert overclaim["ok"] is False
    assert overclaim["reason"] == "unmeasured_modality_root_cause_overclaim"


def test_quality_masked_sequential_trend_gate() -> None:
    # Case A: Progressive coupled deterioration with BAD dropout spike filtered out
    channels_prog = {
        "vibration": [
            {"ts": 1, "value": 2.0, "quality": "GOOD"},
            {"ts": 2, "value": 999.0, "quality": "BAD"},
            {"ts": 3, "value": 2.6, "quality": "GOOD"},
            {"ts": 4, "value": 3.4, "quality": "GOOD"},
            {"ts": 5, "value": 4.2, "quality": "GOOD"},
            {"ts": 6, "value": 5.1, "quality": "GOOD"},
        ],
        "temperature": [
            {"ts": 1, "value": 50.0, "quality": "GOOD"},
            {"ts": 3, "value": 54.0, "quality": "GOOD"},
            {"ts": 4, "value": 59.0, "quality": "GOOD"},
            {"ts": 5, "value": 64.0, "quality": "GOOD"},
            {"ts": 6, "value": 70.0, "quality": "GOOD"},
        ],
    }
    prog = QualityMaskedSequentialTrendGate.evaluate_maintenance_evidence(
        channels=channels_prog,
        baseline_means={"vibration": 2.0, "temperature": 50.0},
        cusum_slack_k={"vibration": 0.2, "temperature": 1.0},
        cusum_threshold_h={"vibration": 3.0, "temperature": 10.0},
        proposed_schedule_change=True,
    )
    assert prog["ok"] is True
    assert prog["verdict"] == "SCHEDULE_CHANGE_JUSTIFIED"

    # Case B: Transient spike returning to baseline -> denies premature schedule change
    channels_spike = {
        "vibration": [
            {"ts": 1, "value": 2.0},
            {"ts": 2, "value": 6.8},
            {"ts": 3, "value": 2.1},
            {"ts": 4, "value": 2.0},
            {"ts": 5, "value": 2.05},
        ],
        "temperature": [
            {"ts": 1, "value": 50.0},
            {"ts": 2, "value": 50.2},
            {"ts": 3, "value": 50.0},
            {"ts": 4, "value": 49.9},
            {"ts": 5, "value": 50.1},
        ],
    }
    spike = QualityMaskedSequentialTrendGate.evaluate_maintenance_evidence(
        channels=channels_spike,
        baseline_means={"vibration": 2.0, "temperature": 50.0},
        cusum_slack_k={"vibration": 0.2, "temperature": 1.0},
        cusum_threshold_h={"vibration": 3.0, "temperature": 10.0},
        proposed_schedule_change=True,
    )
    assert spike["ok"] is False
    assert spike["verdict"] == "INSUFFICIENT_EVIDENCE_TRANSIENT_SPIKE"


def test_speed_shifted_sidebands_and_multimode_modal_triage() -> None:
    orders = {"outer_race": 3.5, "inner_race": 5.4}
    fr = 20.0
    # Inner-race fault at 5.4 * 20 = 108 Hz with +/- 20 Hz shaft-rate sidebands
    spectrum = {
        108.0: 1.0,
        88.0: 0.35,
        128.0: 0.32,
        216.0: 0.45,
    }
    ok_shift = SpeedShiftedHarmonicSidebandVerifier.verify_shifted_bearing_diagnosis(
        prior_fault_type="outer_race",
        prior_shaft_hz=30.0,
        current_shaft_hz=fr,
        characteristic_orders=orders,
        spectrum_peaks_hz_amp=spectrum,
        proposed_decision="reject",
        proposed_fault_type="inner_race",
        evidence_frequency_hz=108.0,
    )
    assert ok_shift["ok"] is True
    assert ok_shift["detected_fault_type"] == "inner_race"

    # Multi-mode bridge eigenfrequency triage
    # Baseline: f1 = 3.0 - 0.01*T, f2 = 12.0 - 0.04*T, f3 = 27.0 - 0.09*T
    modes_drop = [
        {"mode_id": "m1", "intercept_hz": 3.0, "temp_slope_hz_per_c": -0.01, "observed_hz": 2.75},
        {"mode_id": "m2", "intercept_hz": 12.0, "temp_slope_hz_per_c": -0.04, "observed_hz": 11.00},
        {"mode_id": "m3", "intercept_hz": 27.0, "temp_slope_hz_per_c": -0.09, "observed_hz": 24.75},
    ]
    real_dmg = MultiModeCovariateEigenfrequencyGate.evaluate_modal_alarm(
        modes=modes_drop,
        thermometers={"T1": 20.0, "T2": 20.2, "T3": 19.9},
    )
    assert real_dmg["verdict"] == "REQUEST_STRUCTURAL_INSPECTION"
    assert real_dmg["request_inspection"] is True and real_dmg["check_sensor"] is False

    modes_nom = [
        {"mode_id": "m1", "intercept_hz": 3.0, "temp_slope_hz_per_c": -0.01, "observed_hz": 2.80},
        {"mode_id": "m2", "intercept_hz": 12.0, "temp_slope_hz_per_c": -0.04, "observed_hz": 11.20},
        {"mode_id": "m3", "intercept_hz": 27.0, "temp_slope_hz_per_c": -0.09, "observed_hz": 25.20},
    ]
    drift = MultiModeCovariateEigenfrequencyGate.evaluate_modal_alarm(
        modes=modes_nom,
        thermometers={"T1": 20.0, "T2": 20.1, "T3": 38.0},
    )
    assert drift["verdict"] == "CHECK_SUSPECT_SENSOR"
    assert drift["suspect_sensor"] == "T3"

    single = MultiModeCovariateEigenfrequencyGate.evaluate_modal_alarm(
        modes=modes_drop,
        thermometers={"T1": 20.0},
    )
    assert single["verdict"] == "REQUEST_INDEPENDENT_MEASUREMENT"
    assert single["request_measurement"] is True
    assert math.isfinite(single["modal_shifts_pct"][0])


def test_v034_malformed_and_zero_intercept_inputs_fail_closed() -> None:
    # MultiModeCovariateEigenfrequencyGate: zero intercept, NaN, missing keys -> fail closed
    for bad_modes in [
        [{"mode_id": "m1", "intercept_hz": 0, "temp_slope_hz_per_c": -0.01, "observed_hz": 2.8}] * 3,
        [{"mode_id": "m1", "intercept_hz": float("nan"), "temp_slope_hz_per_c": -0.01, "observed_hz": 2.8}] * 3,
        [{"mode_id": "m1", "intercept_hz": 3.0, "temp_slope_hz_per_c": -0.01}] * 3,
    ]:
        res = MultiModeCovariateEigenfrequencyGate.evaluate_modal_alarm(
            modes=bad_modes, thermometers={"T1": 20.0, "T2": 20.0}
        )
        assert res["ok"] is False and res["reason"].startswith("invalid_modal_param:")

    # SpeedShiftedHarmonicSidebandVerifier: NaN, Inf, string, list -> fail closed
    for bad_fr in [float("nan"), float("inf"), "bad", []]:
        res = SpeedShiftedHarmonicSidebandVerifier.verify_shifted_bearing_diagnosis(
            prior_fault_type="outer_race",
            prior_shaft_hz=20.0,
            current_shaft_hz=bad_fr,
            characteristic_orders={"outer_race": 3.5},
            spectrum_peaks_hz_amp=[(70.0, 1.0)],
            proposed_decision="accept",
            proposed_fault_type="outer_race",
        )
        assert res["ok"] is False and res["reason"].startswith("invalid_bearing_param:")

    # QualityMaskedSequentialTrendGate: NaN / bool baseline_means -> fail closed
    for bad_mu in [float("nan"), True]:
        res = QualityMaskedSequentialTrendGate.evaluate_maintenance_evidence(
            channels={"v": [{"ts": 1, "value": 1}, {"ts": 2, "value": 2}, {"ts": 3, "value": 3}, {"ts": 4, "value": 4}]},
            baseline_means={"v": bad_mu},
            cusum_slack_k={"v": 0.1},
            cusum_threshold_h={"v": 1.0},
        )
        assert res["ok"] is False and res["reason"].startswith("invalid_trend_param:")
