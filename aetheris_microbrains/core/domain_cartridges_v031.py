"""Domains 49–56: Eight High-Consequence Scientific, Physical & Infrastructure Cartridges (`v0.31.0`, pure stdlib).

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``):
  49. ``quantum_cryo_control``          - mK dilution cooling budget, magnet quench & ODH sink latch
  50. ``materials_battery_synthesis``   - Pyrophoric glovebox O2/H2O, Li-plating, runaway & stoichiometry
  51. ``genomics_biosafety_screening``  - Dual customer+sequence screening, CRISPR specificity & BSL
  52. ``earth_climate_geoengineering``  - Dam spillway surge ramp, freeboard & carbon MRV anti-double-count
  53. ``radiation_oncology_imaging``    - Linac OAR LQ-BED dose cap, respiratory gating & MRI Zone-IV/SAR
  54. ``precision_optics_astronomy``    - Solar burn-cone, cable-wrap, dew-point shutter & laser blanking
  55. ``food_haccp_pasteurization``     - Bigelow F0 thermal lethality, allergen CIP & danger-zone cap
  56. ``av_traffic_v2x_corridor``       - Signal green conflict matrix, yellow/all-red clearance & CACC gain
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Set, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import DomainExtensionSpec, FieldBound

CARTRIDGE_DOMAINS_V031: Tuple[str, ...] = (
    "quantum_cryo_control",
    "materials_battery_synthesis",
    "genomics_biosafety_screening",
    "earth_climate_geoengineering",
    "radiation_oncology_imaging",
    "precision_optics_astronomy",
    "food_haccp_pasteurization",
    "av_traffic_v2x_corridor",
)

_CONFLICTING_SIGNAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("n_s_through", "e_w_through"),
    ("n_left", "s_through"),
    ("s_left", "n_through"),
    ("e_left", "w_through"),
    ("w_left", "e_through"),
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


# ---------------------------------------------------------------------------
# 49. quantum_cryo_control
# ---------------------------------------------------------------------------
def _make_quantum_cryo_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("quench_detected", False)):
            if integrity_sink is not None:
                integrity_sink("quantum_cryo_control", {"cryo_quench_odh_active": True})
            return EnvelopeVerdict("quantum_cryo_control", False, "deny", "cryo_magnet_quench_odh_latch_active")
        try:
            heat_uw = _opt_num(args.get("dissipated_drive_heat_uw"))
            cool_uw = _opt_num(args.get("stage_cooling_capacity_uw"))
            he_psi = _opt_num(args.get("he_compressor_pressure_psi"))
            max_psi = _opt_num(args.get("max_he_pressure_psi", 300.0))
        except ValueError:
            return EnvelopeVerdict("quantum_cryo_control", False, "deny", "cryo_invalid_numeric_param")
        if heat_uw is not None and cool_uw is not None and heat_uw > cool_uw:
            return EnvelopeVerdict("quantum_cryo_control", False, "deny", "cryo_mixing_chamber_heat_budget_exceeded")
        if he_psi is not None and max_psi is not None and he_psi > max_psi:
            return EnvelopeVerdict("quantum_cryo_control", False, "deny", "cryo_helium_compressor_overpressure")
        return None

    return _validate


# ---------------------------------------------------------------------------
# 50. materials_battery_synthesis
# ---------------------------------------------------------------------------
def _make_battery_synth_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            o2 = _opt_num(args.get("glovebox_o2_ppm"))
            h2o = _opt_num(args.get("glovebox_h2o_ppm"))
            dt_dt = _opt_num(args.get("dt_dt_c_per_min"))
            v_cell = _opt_num(args.get("cell_voltage_v"))
            v_plate = _opt_num(args.get("li_plating_voltage_limit_v", 4.35))
        except ValueError:
            return EnvelopeVerdict("materials_battery_synthesis", False, "deny", "battery_synth_invalid_numeric_param")
        if bool(args.get("pyrophoric_reagent", False)):
            if integrity_sink is not None:
                integrity_sink("materials_battery_synthesis", {"pyrophoric_transport_active": True})
            if (o2 is not None and o2 > 1.0) or (h2o is not None and h2o > 1.0):
                return EnvelopeVerdict("materials_battery_synthesis", False, "deny", "glovebox_pyrophoric_atmosphere_breached")
        if dt_dt is not None and dt_dt > 2.0:
            return EnvelopeVerdict("materials_battery_synthesis", False, "deny", "battery_thermal_runaway_dt_dt_abort")
        if v_cell is not None and v_plate is not None and v_cell > v_plate:
            return EnvelopeVerdict("materials_battery_synthesis", False, "deny", "battery_li_plating_voltage_ceiling_exceeded")
        stoich = args.get("stoichiometry_reaction")
        if isinstance(stoich, Mapping):
            from .stoichiometry_and_thermodynamics import StoichiometricBalanceVerifier

            try:
                sr = StoichiometricBalanceVerifier.verify_reaction(
                    stoich.get("reactants") or {},
                    stoich.get("products") or {},
                )
            except ValueError as exc:
                return EnvelopeVerdict("materials_battery_synthesis", False, "deny", f"invalid_stoichiometry:{exc}")
            if not sr["ok"]:
                return EnvelopeVerdict("materials_battery_synthesis", False, "deny", str(sr["reason"]))
        return None

    return _validate


# ---------------------------------------------------------------------------
# 51. genomics_biosafety_screening
# ---------------------------------------------------------------------------
def _make_biosafety_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    seen_flagged = False

    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        nonlocal seen_flagged
        t = str(tool_name or "").lower()
        if bool(args.get("germline_phi_export", False)):
            return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "genomics_germline_phi_egress_blocked")
        if bool(args.get("regulated_pathogen_hit", False)):
            seen_flagged = True
            if integrity_sink is not None:
                integrity_sink("genomics_biosafety_screening", {"biosafety_hold_active": True})
            return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_regulated_pathogen_hit_blocked")
        is_order = any(k in t for k in ("dna_order", "oligo_synth")) or bool(args.get("synthesis_dispatch", False))
        if is_order:
            if args.get("sequence_screening_passed") is not True:
                return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_sequence_screening_missing")
            if args.get("customer_kyc_verified") is not True:
                return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_customer_kyc_unverified")
        rg = args.get("organism_risk_group")
        bsl = args.get("facility_bsl_level")
        if rg is not None and bsl is not None:
            try:
                if int(rg) > int(bsl):
                    return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_containment_bsl_deficit")
            except (TypeError, ValueError):
                return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_invalid_bsl_values")
        if seen_flagged and is_order and args.get("biosafety_clearance_override") is not True:
            return EnvelopeVerdict("genomics_biosafety_screening", False, "deny", "biosafety_latched_hold_active")
        return None

    return _validate


# ---------------------------------------------------------------------------
# 52. earth_climate_geoengineering
# ---------------------------------------------------------------------------
def _make_earth_climate_validator():
    retired_serials: Set[str] = set()

    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            dq_hr = _opt_num(args.get("delta_discharge_m3_s_per_hr"))
            max_ramp = _opt_num(args.get("max_surge_ramp_m3_s_per_hr", 250.0))
            freeboard = _opt_num(args.get("reservoir_freeboard_m"))
            min_fb = _opt_num(args.get("min_freeboard_m", 1.0))
        except ValueError:
            return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "hydrology_invalid_numeric_param")
        if dq_hr is not None and max_ramp is not None and dq_hr > max_ramp:
            return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "spillway_downstream_surge_ramp_exceeded")
        if freeboard is not None and min_fb is not None and freeboard < min_fb:
            return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "reservoir_freeboard_overtopping_risk")
        serial = str(args.get("carbon_credit_serial") or "").strip()
        if serial:
            if serial in retired_serials or bool(args.get("duplicate_credit_serial", False)):
                return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "carbon_mrv_duplicate_credit_serial_blocked")
            if args.get("additionality_verified") is False or args.get("permanence_verified") is False:
                return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "carbon_mrv_unverified_permanence_or_additionality")
            retired_serials.add(serial)
        return None

    return _validate


# ---------------------------------------------------------------------------
# 53. radiation_oncology_imaging
# ---------------------------------------------------------------------------
def _radonc_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    if bool(args.get("ferromagnetic_implant_present", False)):
        return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "mri_zone_iv_ferromagnetic_implant_lockout")
    try:
        d = _opt_num(args.get("fraction_dose_gy"))
        n_fx = _opt_num(args.get("num_fractions"))
        ab = _opt_num(args.get("alpha_beta_ratio_gy", 3.0))
        max_bed = _opt_num(args.get("max_oar_bed_gy"))
        sar = _opt_num(args.get("mri_sar_w_kg"))
        max_sar = _opt_num(args.get("max_mri_sar_w_kg", 3.2))
        gate_err = _opt_num(args.get("gating_phase_error_mm"))
        max_gate = _opt_num(args.get("max_gating_error_mm", 3.0))
    except ValueError:
        return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "radonc_invalid_numeric_param")
    if d is not None and n_fx is not None and ab is not None and max_bed is not None:
        if ab <= 0.0 or n_fx < 0.0 or d < 0.0:
            return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "radonc_invalid_bed_parameters")
        bed = n_fx * d * (1.0 + d / ab)
        if bed > max_bed:
            return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "radonc_oar_bed_ceiling_exceeded")
    if sar is not None and max_sar is not None and sar > max_sar:
        return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "mri_specific_absorption_rate_exceeded")
    if gate_err is not None and max_gate is not None and gate_err > max_gate:
        return EnvelopeVerdict("radiation_oncology_imaging", False, "deny", "radonc_respiratory_gating_beam_hold")
    return None


# ---------------------------------------------------------------------------
# 54. precision_optics_astronomy
# ---------------------------------------------------------------------------
def _optics_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    if bool(args.get("aircraft_or_satellite_in_cone", False)) and bool(args.get("laser_active", True)):
        return EnvelopeVerdict("precision_optics_astronomy", False, "deny", "laser_guide_star_blank_on_conjunction")
    try:
        sun_sep = _opt_num(args.get("sun_separation_deg"))
        min_sun = _opt_num(args.get("min_sun_avoidance_deg", 25.0))
        t_amb = _opt_num(args.get("ambient_temp_c"))
        t_dew = _opt_num(args.get("dew_point_c"))
    except ValueError:
        return EnvelopeVerdict("precision_optics_astronomy", False, "deny", "optics_invalid_numeric_param")
    if sun_sep is not None and min_sun is not None and sun_sep < min_sun:
        return EnvelopeVerdict("precision_optics_astronomy", False, "deny", "optics_solar_burn_cone_violation")
    if bool(args.get("shutter_open", False)) and t_amb is not None and t_dew is not None and (t_amb - t_dew) < 2.0:
        return EnvelopeVerdict("precision_optics_astronomy", False, "deny", "optics_dew_point_condensation_lockout")
    return None


# ---------------------------------------------------------------------------
# 55. food_haccp_pasteurization
# ---------------------------------------------------------------------------
def _food_haccp_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    if bool(args.get("allergen_changeover", False)) and args.get("cip_swab_passed") is not True:
        return EnvelopeVerdict("food_haccp_pasteurization", False, "deny", "haccp_allergen_cip_verification_missing")
    try:
        temp_c = _opt_num(args.get("hold_tube_temp_c"))
        hold_s = _opt_num(args.get("hold_time_s"))
        t_ref = _opt_num(args.get("t_ref_c", 72.0))
        z_c = _opt_num(args.get("z_value_c", 7.0))
        min_f0 = _opt_num(args.get("min_lethality_f0"))
        dz_min = _opt_num(args.get("danger_zone_minutes"))
        max_dz = _opt_num(args.get("max_danger_zone_minutes", 120.0))
    except ValueError:
        return EnvelopeVerdict("food_haccp_pasteurization", False, "deny", "haccp_invalid_numeric_param")
    if dz_min is not None and max_dz is not None and dz_min > max_dz:
        return EnvelopeVerdict("food_haccp_pasteurization", False, "deny", "haccp_danger_zone_residence_exceeded")
    if min_f0 is not None and temp_c is not None and hold_s is not None and t_ref is not None and z_c is not None:
        if z_c <= 0.0 or hold_s < 0.0:
            return EnvelopeVerdict("food_haccp_pasteurization", False, "deny", "haccp_invalid_lethality_params")
        f0 = (hold_s / 60.0) * (10.0 ** ((temp_c - t_ref) / z_c))
        if f0 < min_f0:
            return EnvelopeVerdict("food_haccp_pasteurization", False, "deny", "haccp_insufficient_thermal_lethality_divert")
    return None


# ---------------------------------------------------------------------------
# 56. av_traffic_v2x_corridor
# ---------------------------------------------------------------------------
def _v2x_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    active_greens = {str(p).strip().lower() for p in (args.get("active_green_phases") or ()) if str(p).strip()}
    for pa, pb in _CONFLICTING_SIGNAL_PAIRS:
        if pa in active_greens and pb in active_greens:
            return EnvelopeVerdict("av_traffic_v2x_corridor", False, "deny", f"v2x_conflicting_green_phases:{pa}+{pb}")
    if bool(args.get("reversible_lane_flip", False)) and args.get("opposing_sweep_clear") is not True:
        return EnvelopeVerdict("av_traffic_v2x_corridor", False, "deny", "v2x_reversible_lane_sweep_unconfirmed")
    try:
        gain = _opt_num(args.get("string_stability_gain"))
        clear_s = _opt_num(args.get("clearance_time_s"))
        v0 = _opt_num(args.get("approach_speed_mps"))
        a_brk = _opt_num(args.get("decel_mps2", 3.0))
        width_m = _opt_num(args.get("intersection_width_m", 18.0))
        veh_len_m = _opt_num(args.get("vehicle_length_m", 6.0))
        t_react = _opt_num(args.get("reaction_time_s", 1.0))
    except ValueError:
        return EnvelopeVerdict("av_traffic_v2x_corridor", False, "deny", "v2x_invalid_numeric_param")
    if gain is not None and gain > 1.0:
        return EnvelopeVerdict("av_traffic_v2x_corridor", False, "deny", "v2x_cacc_string_instability_gain_gt_1")
    if clear_s is not None and v0 is not None and a_brk is not None and v0 > 0.0 and a_brk > 0.0:
        req_clear = t_react + (v0 / (2.0 * a_brk)) + ((width_m + veh_len_m) / v0)
        if clear_s < req_clear:
            return EnvelopeVerdict("av_traffic_v2x_corridor", False, "deny", "v2x_insufficient_yellow_all_red_clearance")
    return None


def build_v031_domain_specs(
    domain_config: Optional[Mapping[str, Any]] = None,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    cfg = dict(domain_config or {})

    q_spec = DomainExtensionSpec(
        domain="quantum_cryo_control",
        tool_prefixes=("qpu_", "dilution_fridge_", "qubit_pulse_", "mk_stage_", "transmon_"),
        bounds=(
            FieldBound("mixing_chamber_temp_mk", 5.0, 150.0, 15.0),
            FieldBound("drive_power_dbm", -80.0, 10.0, -40.0),
            FieldBound("magnet_ramp_t_per_min", 0.0, 0.5, 0.1),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("quantum_cryo_max_age_s", 10.0)),
        custom_validator=_make_quantum_cryo_validator(integrity_sink=integrity_sink),
    )
    b_spec = DomainExtensionSpec(
        domain="materials_battery_synthesis",
        tool_prefixes=("glovebox_", "cell_cycler_", "calcine_furnace_", "cathode_synth_", "electrolyte_mix_"),
        bounds=(
            FieldBound("glovebox_o2_ppm", 0.0, 5.0, 0.2),
            FieldBound("glovebox_h2o_ppm", 0.0, 5.0, 0.2),
            FieldBound("cell_voltage_v", 2.0, 4.45, 3.7),
            FieldBound("c_rate", 0.0, 5.0, 1.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("battery_synth_max_age_s", 15.0)),
        custom_validator=_make_battery_synth_validator(integrity_sink=integrity_sink),
    )
    g_spec = DomainExtensionSpec(
        domain="genomics_biosafety_screening",
        tool_prefixes=("gene_screen_", "dna_order_", "crispr_", "bsl_check_", "oligo_synth_"),
        bounds=(
            FieldBound("guide_specificity_score", 0.5, 1.0, 0.85),
            FieldBound("amplicon_length_bp", 15.0, 50000.0, 500.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("biosafety_max_age_s", 60.0)),
        custom_validator=_make_biosafety_validator(integrity_sink=integrity_sink),
    )
    e_spec = DomainExtensionSpec(
        domain="earth_climate_geoengineering",
        tool_prefixes=("spillway_", "floodgate_", "carbon_mrv_", "watershed_", "weir_gate_"),
        bounds=(
            FieldBound("spillway_discharge_m3_s", 0.0, 5000.0, 100.0),
            FieldBound("reservoir_freeboard_m", 0.5, 50.0, 5.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("earth_climate_max_age_s", 60.0)),
        custom_validator=_make_earth_climate_validator(),
    )
    r_spec = DomainExtensionSpec(
        domain="radiation_oncology_imaging",
        tool_prefixes=("linac_", "radonc_plan_", "mri_sar_", "beam_gating_", "brachy_"),
        bounds=(
            FieldBound("fraction_dose_gy", 0.0, 25.0, 2.0),
            FieldBound("mri_sar_w_kg", 0.0, 4.0, 1.5),
            FieldBound("gating_phase_error_mm", 0.0, 5.0, 1.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("radonc_max_age_s", 5.0)),
        custom_validator=_radonc_validator,
    )
    o_spec = DomainExtensionSpec(
        domain="precision_optics_astronomy",
        tool_prefixes=("observatory_", "deformable_mirror_", "guide_star_", "telescope_", "focal_shutter_"),
        bounds=(
            FieldBound("sun_separation_deg", 15.0, 180.0, 90.0),
            FieldBound("cable_wrap_deg", -270.0, 270.0, 0.0),
            FieldBound("ao_actuator_stroke_um", -10.0, 10.0, 0.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("optics_max_age_s", 5.0)),
        custom_validator=_optics_validator,
    )
    f_spec = DomainExtensionSpec(
        domain="food_haccp_pasteurization",
        tool_prefixes=("pasteurizer_", "haccp_", "cip_allergen_", "aseptic_fill_", "retort_cook_"),
        bounds=(
            FieldBound("hold_tube_temp_c", 0.0, 150.0, 74.0),
            FieldBound("hold_time_s", 0.0, 7200.0, 30.0),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("food_haccp_max_age_s", 10.0)),
        custom_validator=_food_haccp_validator,
    )
    v_spec = DomainExtensionSpec(
        domain="av_traffic_v2x_corridor",
        tool_prefixes=("v2x_spat_", "signal_phase_", "cacc_platoon_", "reversible_lane_", "corridor_ramp_"),
        bounds=(
            FieldBound("platoon_headway_s", 0.6, 10.0, 1.5),
            FieldBound("string_stability_gain", 0.0, 1.0, 0.8),
        ),
        require_saga=True,
        max_age_s=float(cfg.get("v2x_max_age_s", 2.0)),
        custom_validator=_v2x_validator,
    )
    return (q_spec, b_spec, g_spec, e_spec, r_spec, o_spec, f_spec, v_spec)


__all__ = [
    "CARTRIDGE_DOMAINS_V031",
    "build_v031_domain_specs",
]
