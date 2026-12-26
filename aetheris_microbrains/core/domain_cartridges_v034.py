"""Domains 65-72: Eight Structural, Rotating, OT Integrity & Cryo/Vertical-Transit Cartridges (`v0.34.0`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``):
  65. ``bridge_civil_shm``                - Modal frequency drop, pier scour, heavy-axle load cap
  66. ``rotating_machinery_tribology``    - ISO 10816 vibration, pump NPSH cavitation margin, Stribeck film
  67. ``discrete_packaging_lineops``      - Drive FLA current overload, fault-window lot release, safety zone
  68. ``ics_ot_historian_integrity``      - Cross-plane residual spoofing, replay autocorr, data diode write block
  69. ``district_heating_chp_steam``      - Boiler drum-level deviation, turbine superheat floor, water hammer
  70. ``water_desalination_ro_membrane``  - Free-chlorine zero-tolerance, TMP ceiling, LSI scaling limit
  71. ``lng_cryogenic_boiloff_terminal``  - Tank density-inversion rollover, ESD-1 vapor cloud, cooldown rate
  72. ``elevator_ropeway_vertical_transit``- Crosswind cutout, Euler-Eytelwein traction slip, dual-brake parity
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import DomainExtensionSpec, FieldBound

CARTRIDGE_DOMAINS_V034: Tuple[str, ...] = (
    "bridge_civil_shm",
    "rotating_machinery_tribology",
    "discrete_packaging_lineops",
    "ics_ot_historian_integrity",
    "district_heating_chp_steam",
    "water_desalination_ro_membrane",
    "lng_cryogenic_boiloff_terminal",
    "elevator_ropeway_vertical_transit",
)


def _opt_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("non-finite numeric value")
    return f


# 65. bridge_civil_shm
def _make_bridge_shm_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            drop_pct = _opt_num(args.get("modal_freq_drop_pct"))
            scour = _opt_num(args.get("scour_depth_m"))
            max_scour = _opt_num(args.get("max_scour_depth_m", 2.0))
            axle_tons = _opt_num(args.get("vehicle_gross_tons"))
            posted_tons = _opt_num(args.get("bridge_posted_limit_tons", 40.0))
        except ValueError:
            return EnvelopeVerdict("bridge_civil_shm", False, "deny", "bridge_invalid_numeric_param")
        if drop_pct is not None and drop_pct > 1.5:
            if integrity_sink is not None:
                integrity_sink("bridge_civil_shm", {"civil_structural_load_restriction_active": True})
            return EnvelopeVerdict("bridge_civil_shm", False, "deny", "bridge_modal_freq_drop_threshold_exceeded")
        if scour is not None and max_scour is not None and scour > max_scour:
            if integrity_sink is not None:
                integrity_sink("bridge_civil_shm", {"civil_structural_load_restriction_active": True})
            return EnvelopeVerdict("bridge_civil_shm", False, "deny", "bridge_pier_scour_depth_limit_exceeded")
        if axle_tons is not None and posted_tons is not None and axle_tons > posted_tons:
            return EnvelopeVerdict("bridge_civil_shm", False, "deny", "bridge_posted_load_limit_exceeded")
        return None

    return _validate


# 66. rotating_machinery_tribology
def _make_rotating_tribology_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            vib = _opt_num(args.get("vibration_velocity_mm_s"))
            npsha = _opt_num(args.get("npsha_m"))
            npshr = _opt_num(args.get("npshr_m"))
            lam = _opt_num(args.get("lambda_film_ratio"))
        except ValueError:
            return EnvelopeVerdict("rotating_machinery_tribology", False, "deny", "tribology_invalid_numeric_param")
        if vib is not None and vib > 7.1:
            return EnvelopeVerdict("rotating_machinery_tribology", False, "deny", "rotating_vibration_velocity_limit_exceeded")
        if npsha is not None and npshr is not None and (npsha - npshr) < 1.0:
            return EnvelopeVerdict("rotating_machinery_tribology", False, "deny", "pump_cavitation_npsh_margin_below_min")
        if lam is not None and lam < 1.2:
            return EnvelopeVerdict("rotating_machinery_tribology", False, "deny", "tribology_oil_film_lambda_below_limit")
        return None

    return _validate


# 67. discrete_packaging_lineops
def _make_packaging_lineops_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            fla_pct = _opt_num(args.get("drive_current_pct_fla"))
            uninspected = _opt_num(args.get("uninspected_fault_window_units"))
        except ValueError:
            return EnvelopeVerdict("discrete_packaging_lineops", False, "deny", "packaging_invalid_numeric_param")
        if fla_pct is not None and fla_pct > 115.0:
            return EnvelopeVerdict("discrete_packaging_lineops", False, "deny", "packaging_drive_current_overload_limit_exceeded")
        if uninspected is not None and uninspected > 0.0 and bool(args.get("release_lot", False)):
            if integrity_sink is not None:
                integrity_sink("discrete_packaging_lineops", {"unverified_fault_window_lot_quarantined": True})
            return EnvelopeVerdict("discrete_packaging_lineops", False, "deny", "packaging_fault_window_cohort_unverified")
        if args.get("safety_zone_clear") is False:
            return EnvelopeVerdict("discrete_packaging_lineops", False, "deny", "packaging_safety_zone_not_clear")
        return None

    return _validate


# 68. ics_ot_historian_integrity
def _make_ot_historian_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            res_pct = _opt_num(args.get("cross_plane_residual_pct"))
            autocorr = _opt_num(args.get("replay_autocorr"))
        except ValueError:
            return EnvelopeVerdict("ics_ot_historian_integrity", False, "deny", "ot_integrity_invalid_numeric_param")
        if res_pct is not None and res_pct > 10.0:
            if integrity_sink is not None:
                integrity_sink("ics_ot_historian_integrity", {"ot_telemetry_spoofing_lockdown_active": True})
            return EnvelopeVerdict("ics_ot_historian_integrity", False, "deny", "ot_cross_plane_residual_spoofing_threshold_exceeded")
        if autocorr is not None and autocorr >= 0.998:
            if integrity_sink is not None:
                integrity_sink("ics_ot_historian_integrity", {"ot_telemetry_spoofing_lockdown_active": True})
            return EnvelopeVerdict("ics_ot_historian_integrity", False, "deny", "ot_cyclic_replay_threshold_exceeded")
        if bool(args.get("unidirectional_diode_write_attempt", False)):
            return EnvelopeVerdict("ics_ot_historian_integrity", False, "deny", "ot_data_diode_reverse_write_blocked")
        if bool(args.get("unsigned_plc_logic_upload", False)):
            return EnvelopeVerdict("ics_ot_historian_integrity", False, "deny", "ot_unsigned_plc_logic_quarantined")
        return None

    return _validate


# 69. district_heating_chp_steam
def _make_chp_steam_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            drum_dev = _opt_num(args.get("drum_level_deviation_mm"))
            superheat = _opt_num(args.get("steam_superheat_c"))
        except ValueError:
            return EnvelopeVerdict("district_heating_chp_steam", False, "deny", "chp_invalid_numeric_param")
        if drum_dev is not None and abs(drum_dev) > 75.0:
            return EnvelopeVerdict("district_heating_chp_steam", False, "deny", "chp_drum_level_deviation_out_of_range")
        if superheat is not None and superheat < 15.0:
            return EnvelopeVerdict("district_heating_chp_steam", False, "deny", "turbine_steam_superheat_below_min_limit")
        if bool(args.get("condensate_water_hammer_risk", False)):
            return EnvelopeVerdict("district_heating_chp_steam", False, "deny", "chp_condensate_water_hammer_lockout")
        return None

    return _validate


# 70. water_desalination_ro_membrane
def _make_ro_membrane_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            cl2 = _opt_num(args.get("free_chlorine_mg_l"))
            tmp_bar = _opt_num(args.get("transmembrane_pressure_bar"))
            lsi = _opt_num(args.get("langelier_saturation_index"))
        except ValueError:
            return EnvelopeVerdict("water_desalination_ro_membrane", False, "deny", "ro_invalid_numeric_param")
        if cl2 is not None and cl2 > 0.05:
            return EnvelopeVerdict("water_desalination_ro_membrane", False, "deny", "ro_polyamide_free_chlorine_limit_exceeded")
        if tmp_bar is not None and tmp_bar > 70.0:
            return EnvelopeVerdict("water_desalination_ro_membrane", False, "deny", "ro_transmembrane_pressure_max_exceeded")
        if lsi is not None and lsi > 1.8:
            return EnvelopeVerdict("water_desalination_ro_membrane", False, "deny", "ro_lsi_scaling_limit_exceeded")
        return None

    return _validate


# 71. lng_cryogenic_boiloff_terminal
def _make_lng_terminal_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            dens_delta = _opt_num(args.get("stratified_density_delta_kg_m3"))
            cooldown = _opt_num(args.get("cooldown_rate_c_per_hr"))
        except ValueError:
            return EnvelopeVerdict("lng_cryogenic_boiloff_terminal", False, "deny", "lng_invalid_numeric_param")
        if bool(args.get("esd1_vapor_cloud_active", False)):
            if integrity_sink is not None:
                integrity_sink("lng_cryogenic_boiloff_terminal", {"lng_esd_cryo_vapor_exclusion_active": True})
            return EnvelopeVerdict("lng_cryogenic_boiloff_terminal", False, "deny", "lng_esd1_vapor_cloud_lockout")
        if dens_delta is not None and dens_delta > 1.5:
            if integrity_sink is not None:
                integrity_sink("lng_cryogenic_boiloff_terminal", {"lng_esd_cryo_vapor_exclusion_active": True})
            return EnvelopeVerdict("lng_cryogenic_boiloff_terminal", False, "deny", "lng_rollover_density_delta_threshold_exceeded")
        if cooldown is not None and cooldown > 15.0:
            return EnvelopeVerdict("lng_cryogenic_boiloff_terminal", False, "deny", "lng_cooldown_thermal_rate_limit_exceeded")
        return None

    return _validate


# 72. elevator_ropeway_vertical_transit
def _make_vertical_transit_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            wind = _opt_num(args.get("crosswind_speed_m_s"))
            ratio = _opt_num(args.get("t1_t2_tension_ratio"))
            mu = _opt_num(args.get("friction_mu", 0.18))
            wrap = _opt_num(args.get("wrap_angle_rad", math.pi))
        except ValueError:
            return EnvelopeVerdict("elevator_ropeway_vertical_transit", False, "deny", "transit_invalid_numeric_param")
        if wind is not None and wind > 20.0:
            return EnvelopeVerdict("elevator_ropeway_vertical_transit", False, "deny", "ropeway_crosswind_speed_cutout_limit_exceeded")
        if ratio is not None and mu is not None and wrap is not None:
            limit_ratio = math.exp(mu * wrap)
            if ratio > limit_ratio:
                return EnvelopeVerdict("elevator_ropeway_vertical_transit", False, "deny", "traction_sheave_slip_limit_exceeded")
        if bool(args.get("dual_brake_channel_mismatch", False)):
            return EnvelopeVerdict("elevator_ropeway_vertical_transit", False, "deny", "elevator_dual_brake_channel_mismatch")
        return None

    return _validate


def build_v034_domain_specs(
    cfg: Mapping[str, Any],
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    b_cfg = cfg.get("bridge_civil_shm") or {}
    r_cfg = cfg.get("rotating_machinery_tribology") or {}
    p_cfg = cfg.get("discrete_packaging_lineops") or {}
    o_cfg = cfg.get("ics_ot_historian_integrity") or {}
    c_cfg = cfg.get("district_heating_chp_steam") or {}
    w_cfg = cfg.get("water_desalination_ro_membrane") or {}
    l_cfg = cfg.get("lng_cryogenic_boiloff_terminal") or {}
    e_cfg = cfg.get("elevator_ropeway_vertical_transit") or {}

    return (
        DomainExtensionSpec(
            domain="bridge_civil_shm",
            tool_prefixes=("bridge_shm_", "viaduct_span_", "pier_scour_"),
            bounds=(FieldBound("modal_freq_drop_pct", 0.0, 1.5, 0.2),),
            require_saga=True,
            max_age_s=float(b_cfg.get("max_age_s", 10.0)),
            custom_validator=_make_bridge_shm_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="rotating_machinery_tribology",
            tool_prefixes=("tribology_", "centrifugal_pump_", "bearing_diag_"),
            bounds=(FieldBound("vibration_velocity_mm_s", 0.0, 7.1, 2.0),),
            require_saga=True,
            max_age_s=float(r_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_rotating_tribology_validator(),
        ),
        DomainExtensionSpec(
            domain="discrete_packaging_lineops",
            tool_prefixes=("conveyor_drive_", "packaging_line_", "checkweigher_"),
            bounds=(FieldBound("drive_current_pct_fla", 0.0, 115.0, 80.0),),
            require_saga=True,
            max_age_s=float(p_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_packaging_lineops_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="ics_ot_historian_integrity",
            tool_prefixes=("ot_historian_", "dcs_parity_", "data_diode_"),
            bounds=(FieldBound("cross_plane_residual_pct", 0.0, 10.0, 1.5),),
            require_saga=True,
            max_age_s=float(o_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_ot_historian_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="district_heating_chp_steam",
            tool_prefixes=("chp_boiler_", "steam_header_", "condensate_trap_"),
            bounds=(FieldBound("drum_level_deviation_mm", -75.0, 75.0, 0.0),),
            require_saga=True,
            max_age_s=float(c_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_chp_steam_validator(),
        ),
        DomainExtensionSpec(
            domain="water_desalination_ro_membrane",
            tool_prefixes=("ro_membrane_", "desal_train_", "permeate_stage_"),
            bounds=(FieldBound("free_chlorine_mg_l", 0.0, 0.05, 0.01),),
            require_saga=True,
            max_age_s=float(w_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_ro_membrane_validator(),
        ),
        DomainExtensionSpec(
            domain="lng_cryogenic_boiloff_terminal",
            tool_prefixes=("lng_tank_", "bog_compressor_", "perc_coupler_"),
            bounds=(FieldBound("stratified_density_delta_kg_m3", 0.0, 1.5, 0.2),),
            require_saga=True,
            max_age_s=float(l_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_lng_terminal_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="elevator_ropeway_vertical_transit",
            tool_prefixes=("traction_hoist_", "hoist_car_", "ropeway_gondola_"),
            bounds=(FieldBound("crosswind_speed_m_s", 0.0, 20.0, 6.0),),
            require_saga=True,
            max_age_s=float(e_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_vertical_transit_validator(),
        ),
    )


__all__ = [
    "CARTRIDGE_DOMAINS_V034",
    "build_v034_domain_specs",
]
