"""Tests for v0.33 Deformable Viscoelastic, Tendon/Tether Capstan, Winding I^2R Derating, Wave Passivity & Pre-Impact."""

from __future__ import annotations

import math

from aetheris_microbrains.core.deformable_tether_and_thermal_derating import (
    ActuatorWindingThermalDerater,
    DeformableViscoelasticContactGuard,
    TendonTetherAndCapstanVerifier,
)
from aetheris_microbrains.core.teleop_delay_smith_and_impact_cbf import (
    PreImpactMomentumImpulseGate,
    WaveVariableTeleopPassivityGate,
)


def test_tendon_capstan_snap_and_catenary_snag() -> None:
    ok = TendonTetherAndCapstanVerifier.verify_tether_and_capstan(
        actuator_tension_n=10.0,
        wrap_angle_rad=1.57,
        friction_mu=0.15,
        cable_stiffness_n_m=1000.0,
        effective_mass_kg=1.0,
        slack_closing_speed_m_s=0.1,
        min_preload_n=5.0,
        break_tension_n=100.0,
        safety_factor=2.0,
    )
    assert ok["ok"] is True

    slack = TendonTetherAndCapstanVerifier.verify_tether_and_capstan(
        actuator_tension_n=2.0,
        min_preload_n=5.0,
        break_tension_n=100.0,
    )
    assert slack["ok"] is False
    assert slack["reason"] == "tendon_slack_derailment_hazard"

    overload = TendonTetherAndCapstanVerifier.verify_tether_and_capstan(
        actuator_tension_n=20.0,
        wrap_angle_rad=math.pi,
        friction_mu=0.5,
        break_tension_n=100.0,
        safety_factor=2.0,
    )
    assert overload["ok"] is False
    assert overload["reason"] == "cable_capstan_or_snap_overload"

    # Catenary snag detection
    cat_ok = TendonTetherAndCapstanVerifier.detect_catenary_snag(
        measured_tension_n=22.0,
        horizontal_tension_n=20.0,
        weight_per_m_n=2.0,
        span_m=4.0,
    )
    assert cat_ok["ok"] is True
    cat_snag = TendonTetherAndCapstanVerifier.detect_catenary_snag(
        measured_tension_n=45.0,
        horizontal_tension_n=20.0,
        weight_per_m_n=2.0,
        span_m=4.0,
    )
    assert cat_snag["ok"] is False
    assert cat_snag["reason"] == "tether_snag_or_entanglement_detected"


def test_deformable_viscoelastic_contact_and_bimanual_tear() -> None:
    ok = DeformableViscoelasticContactGuard.evaluate_contact(
        indentation_m=0.01,
        indentation_rate_m_s=0.05,
        stiffness_k=5000.0,
        damping_c=2.0,
        contact_area_m2=0.001,
        max_stress_pa=10000.0,
    )
    assert ok["ok"] is True

    # High indentation rate triggers viscoelastic puncture limit with safe projected rate
    punct = DeformableViscoelasticContactGuard.evaluate_contact(
        indentation_m=0.01,
        indentation_rate_m_s=2.0,
        stiffness_k=5000.0,
        damping_c=2.0,
        contact_area_m2=0.001,
        max_stress_pa=10000.0,
    )
    assert punct["ok"] is False
    assert punct["action"] == "project"
    assert punct["reason"] == "deformable_viscoelastic_puncture_limit"
    assert punct["max_safe_indentation_rate_m_s"] < 2.0

    # Bimanual stretch tear
    tear = DeformableViscoelasticContactGuard.evaluate_contact(
        indentation_m=0.0,
        indentation_rate_m_s=0.0,
        stiffness_k=100.0,
        damping_c=0.0,
        contact_area_m2=0.001,
        max_stress_pa=10000.0,
        stretch_length_m=1.6,
        rest_length_m=1.0,
        max_stretch_ratio=1.3,
    )
    assert tear["ok"] is False
    assert tear["reason"] == "deformable_bimanual_tear_strain"


def test_actuator_winding_i2r_thermal_derating_and_hysteresis_latch() -> None:
    derater = ActuatorWindingThermalDerater(
        t_amb_c=25.0,
        t_crit_c=120.0,
        hysteresis_c=10.0,
        warn_fraction=0.85,
        initial_temp_c=25.0,
    )
    nom = derater.step_and_derate(torque_cmd_nm=5.0, dt_s=0.05)
    assert nom["ok"] is True and nom["action"] == "allow"

    # Jump into warning band [105.75, 120.0) -> smoothly projects torque
    derater.temp_c = 112.0
    warn = derater.step_and_derate(torque_cmd_nm=10.0, dt_s=0.05)
    assert warn["ok"] is True and warn["action"] == "project"
    assert warn["reason"] == "winding_i2r_thermal_derated"
    assert 0.0 < warn["torque_safe_nm"] < 10.0

    # Exceed T_crit -> latches SAFE_HOLD with 0 torque until cooled below 110 C
    derater.temp_c = 121.0
    trip = derater.step_and_derate(torque_cmd_nm=10.0, dt_s=0.1)
    assert trip["ok"] is False and trip["action"] == "deny"
    assert trip["reason"] == "winding_thermal_cutoff_latch"
    assert trip["torque_safe_nm"] == 0.0

    derater.temp_c = 115.0  # still above 110 C release threshold
    still_latched = derater.step_and_derate(torque_cmd_nm=5.0, dt_s=0.1)
    assert still_latched["latched"] is True and still_latched["torque_safe_nm"] == 0.0

    derater.temp_c = 109.0  # cooled below hysteresis threshold -> releases
    released = derater.step_and_derate(torque_cmd_nm=2.0, dt_s=0.1)
    assert released["latched"] is False and released["ok"] is True


def test_wave_variable_passivity_and_pre_impact_impulse_gate() -> None:
    wv = WaveVariableTeleopPassivityGate(wave_impedance_b=10.0, initial_energy_j=0.5)
    r1 = wv.step_wave_channel(
        master_vel_m_s=0.5,
        master_force_n=5.0,
        slave_vel_m_s=0.2,
        slave_force_n=2.0,
        delay_s=0.05,
        dt_s=0.02,
        seq=1,
    )
    assert r1["ok"] is True

    # Out-of-order / replayed seq clamped
    replay = wv.step_wave_channel(
        master_vel_m_s=0.5,
        master_force_n=5.0,
        slave_vel_m_s=0.2,
        slave_force_n=2.0,
        delay_s=0.05,
        dt_s=0.02,
        seq=1,
    )
    assert replay["ok"] is False and replay["reason"] == "wave_delay_burst_or_reorder_clamped"

    # Delay burst dT_d/dt >= 1.0 zeroed
    burst = wv.step_wave_channel(
        master_vel_m_s=0.5,
        master_force_n=5.0,
        slave_vel_m_s=0.2,
        slave_force_n=2.0,
        delay_s=0.10,  # +0.05s in 0.02s -> rate = 2.5 >= 1.0
        dt_s=0.02,
        seq=2,
    )
    assert burst["ok"] is False and burst["u_transmitted"] == 0.0

    # Pre-impact velocity gate
    imp_ok = PreImpactMomentumImpulseGate.evaluate_approach(
        distance_m=0.5,
        approach_speed_m_s=0.5,
        effective_mass_kg=5.0,
        contact_stiffness_n_m=10000.0,
        restitution_e=0.2,
        max_peak_force_n=50.0,
        max_impulse_ns=5.0,
        max_brake_decel_m_s2=2.0,
    )
    assert imp_ok["ok"] is True

    imp_bad = PreImpactMomentumImpulseGate.evaluate_approach(
        distance_m=0.01,
        approach_speed_m_s=3.0,
        effective_mass_kg=5.0,
        contact_stiffness_n_m=10000.0,
        restitution_e=0.2,
        max_peak_force_n=50.0,
        max_impulse_ns=5.0,
        max_brake_decel_m_s2=2.0,
    )
    assert imp_bad["ok"] is False
    assert imp_bad["reason"] == "pre_impact_shock_velocity_exceeded"
    assert imp_bad["safe_approach_speed_m_s"] < 3.0
