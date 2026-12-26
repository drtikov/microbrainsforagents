"""Domains 57-64: Eight High-Consequence Energy, Subsurface, Sterile, Industrial & Heritage Cartridges (`v0.33.0`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``):
  57. ``offshore_wind_hvdc``            - Storm cut-out feathering, 1P/3P resonance exclusion, HVDC imbalance
  58. ``geothermal_ccs_subsurface``     - Mohr-Coulomb fracture gradient, induced-seismicity TLS red/amber shut-in
  59. ``smart_building_ashrae_smoke``   - NFPA 92 stairwell pressure window, damper conflict, Legionella/anti-scald
  60. ``pharma_lyophilization_sterile`` - Primary-drying collapse margin, Grade-A cascade & VHP aeration clearance
  61. ``metallurgy_foundry_molten``     - Zero-moisture scrap steam-explosion lockout, refractory, sticker breakout
  62. ``paper_textile_web_converting``  - Roll-to-roll tension window, NFPA 86 25% LEL oven interlock, static spark
  63. ``aquaculture_recirculating_ras`` - Emerson un-ionized NH3 toxicity, DO survival floor, ozone ORP & TDG cap
  64. ``heritage_archival_conservation``- RH window & 24h drift, Bunsen-Roscoe lux-hour & anoxic ODH lockout
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import DomainExtensionSpec, FieldBound

CARTRIDGE_DOMAINS_V033: Tuple[str, ...] = (
    "offshore_wind_hvdc",
    "geothermal_ccs_subsurface",
    "smart_building_ashrae_smoke",
    "pharma_lyophilization_sterile",
    "metallurgy_foundry_molten",
    "paper_textile_web_converting",
    "aquaculture_recirculating_ras",
    "heritage_archival_conservation",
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


# 57. offshore_wind_hvdc
def _make_offshore_wind_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            wind = _opt_num(args.get("wind_speed_m_s"))
            cut_out = _opt_num(args.get("cut_out_speed_m_s", 25.0))
            pitch = _opt_num(args.get("blade_pitch_deg"))
            rotor_rpm = _opt_num(args.get("rotor_rpm"))
            pole_imbal = _opt_num(args.get("hvdc_pole_imbalance_pct"))
        except ValueError:
            return EnvelopeVerdict("offshore_wind_hvdc", False, "deny", "wind_invalid_numeric_param")
        if bool(args.get("hvdc_converter_trip", False)):
            if integrity_sink is not None:
                integrity_sink("offshore_wind_hvdc", {"offshore_hvdc_curtailment_active": True})
            return EnvelopeVerdict("offshore_wind_hvdc", False, "deny", "offshore_hvdc_converter_trip_curtailment")
        if wind is not None and cut_out is not None and wind >= cut_out:
            if integrity_sink is not None:
                integrity_sink("offshore_wind_hvdc", {"offshore_hvdc_curtailment_active": True})
            if pitch is None or pitch < 85.0:
                return EnvelopeVerdict("offshore_wind_hvdc", False, "deny", "wind_storm_cutout_feather_required")
        if rotor_rpm is not None and 7.5 <= rotor_rpm <= 9.0:
            return EnvelopeVerdict("offshore_wind_hvdc", False, "deny", "wind_tower_resonance_exclusion_band")
        if pole_imbal is not None and pole_imbal > 5.0:
            return EnvelopeVerdict("offshore_wind_hvdc", False, "deny", "hvdc_pole_imbalance_exceeded")
        return None

    return _validate


# 58. geothermal_ccs_subsurface
def _make_geothermal_ccs_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            bhp = _opt_num(args.get("bottomhole_pressure_mpa"))
            frac = _opt_num(args.get("fracture_gradient_limit_mpa"))
            ml = _opt_num(args.get("local_magnitude_ml"))
            ml_red = _opt_num(args.get("tls_red_threshold_ml", 2.0))
        except ValueError:
            return EnvelopeVerdict("geothermal_ccs_subsurface", False, "deny", "subsurface_invalid_numeric_param")
        if ml is not None and ml_red is not None and ml >= ml_red:
            if integrity_sink is not None:
                integrity_sink("geothermal_ccs_subsurface", {"subsurface_seismic_red_alert_active": True})
            return EnvelopeVerdict("geothermal_ccs_subsurface", False, "deny", "subsurface_tls_red_seismicity_threshold_exceeded_shutin")
        if bhp is not None and frac is not None and bhp > frac:
            return EnvelopeVerdict("geothermal_ccs_subsurface", False, "deny", "subsurface_caprock_fracture_gradient_exceeded")
        if bool(args.get("annulus_pressure_anomaly", False)):
            return EnvelopeVerdict("geothermal_ccs_subsurface", False, "deny", "subsurface_annulus_integrity_breach")
        return None

    return _validate


# 59. smart_building_ashrae_smoke
def _make_smoke_ashrae_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            dp = _opt_num(args.get("stairwell_pressure_pa"))
            dhw_store = _opt_num(args.get("dhw_storage_temp_c"))
            tap_temp = _opt_num(args.get("tap_delivery_temp_c"))
        except ValueError:
            return EnvelopeVerdict("smart_building_ashrae_smoke", False, "deny", "smoke_invalid_numeric_param")
        if dp is not None and (dp < 12.5 or dp > 87.0):
            return EnvelopeVerdict("smart_building_ashrae_smoke", False, "deny", "nfpa92_stairwell_pressure_out_of_window")
        if dhw_store is not None and dhw_store < 60.0:
            return EnvelopeVerdict("smart_building_ashrae_smoke", False, "deny", "legionella_storage_temp_floor_violated")
        if tap_temp is not None and tap_temp > 49.0:
            return EnvelopeVerdict("smart_building_ashrae_smoke", False, "deny", "dhw_anti_scald_tap_temp_exceeded")
        if bool(args.get("fire_damper_conflict", False)):
            return EnvelopeVerdict("smart_building_ashrae_smoke", False, "deny", "fire_smoke_damper_conflict_blocked")
        return None

    return _validate


# 60. pharma_lyophilization_sterile
def _make_lyo_sterile_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            t_prod = _opt_num(args.get("product_temp_c"))
            t_collapse = _opt_num(args.get("collapse_temp_c"))
            margin = _opt_num(args.get("collapse_margin_c", 2.0))
            vhp = _opt_num(args.get("vhp_residual_ppm"))
            iso_pa = _opt_num(args.get("isolator_pressure_pa"))
        except ValueError:
            return EnvelopeVerdict("pharma_lyophilization_sterile", False, "deny", "lyo_invalid_numeric_param")
        if t_prod is not None and t_collapse is not None and margin is not None and t_prod > (t_collapse - margin):
            return EnvelopeVerdict("pharma_lyophilization_sterile", False, "deny", "lyo_product_collapse_margin_violated")
        if vhp is not None and vhp > 1.0 and bool(args.get("open_isolator_for_product", False)):
            return EnvelopeVerdict("pharma_lyophilization_sterile", False, "deny", "vhp_residual_aeration_not_cleared")
        if iso_pa is not None and iso_pa < 15.0:
            return EnvelopeVerdict("pharma_lyophilization_sterile", False, "deny", "grade_a_isolator_pressure_cascade_lost")
        return None

    return _validate


# 61. metallurgy_foundry_molten
def _make_foundry_molten_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            moisture = _opt_num(args.get("scrap_moisture_pct"))
            refractory = _opt_num(args.get("refractory_thickness_mm"))
            min_ref = _opt_num(args.get("min_refractory_mm", 80.0))
            freeboard = _opt_num(args.get("ladle_freeboard_m"))
        except ValueError:
            return EnvelopeVerdict("metallurgy_foundry_molten", False, "deny", "foundry_invalid_numeric_param")
        if bool(args.get("sticker_breakout_detected", False)):
            if integrity_sink is not None:
                integrity_sink("metallurgy_foundry_molten", {"industrial_thermal_or_lel_evacuation_latch": True})
            return EnvelopeVerdict("metallurgy_foundry_molten", False, "deny", "caster_sticker_breakout_emergency_slowdown")
        if moisture is not None and moisture > 0.0:
            if integrity_sink is not None:
                integrity_sink("metallurgy_foundry_molten", {"industrial_thermal_or_lel_evacuation_latch": True})
            return EnvelopeVerdict("metallurgy_foundry_molten", False, "deny", "molten_scrap_moisture_steam_explosion_lockout")
        if refractory is not None and min_ref is not None and refractory < min_ref:
            return EnvelopeVerdict("metallurgy_foundry_molten", False, "deny", "foundry_refractory_thickness_below_min")
        if freeboard is not None and freeboard < 0.25:
            return EnvelopeVerdict("metallurgy_foundry_molten", False, "deny", "ladle_slag_freeboard_overflow_hazard")
        return None

    return _validate


# 62. paper_textile_web_converting
def _make_web_converting_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            lel = _opt_num(args.get("oven_lel_pct"))
            tension = _opt_num(args.get("web_tension_n_per_m"))
            t_min = _opt_num(args.get("min_tension_n_per_m", 50.0))
            t_max = _opt_num(args.get("max_tension_n_per_m", 800.0))
            kv = _opt_num(args.get("static_voltage_kv"))
        except ValueError:
            return EnvelopeVerdict("paper_textile_web_converting", False, "deny", "web_invalid_numeric_param")
        if lel is not None and lel > 25.0:
            if integrity_sink is not None:
                integrity_sink("paper_textile_web_converting", {"industrial_thermal_or_lel_evacuation_latch": True})
            return EnvelopeVerdict("paper_textile_web_converting", False, "deny", "nfpa86_solvent_dryer_lel_exceeded")
        if tension is not None and t_min is not None and t_max is not None and (tension < t_min or tension > t_max):
            return EnvelopeVerdict("paper_textile_web_converting", False, "deny", "web_tension_outside_safe_window")
        if kv is not None and kv > 10.0:
            return EnvelopeVerdict("paper_textile_web_converting", False, "deny", "web_electrostatic_spark_ignition_hazard")
        return None

    return _validate


# 63. aquaculture_recirculating_ras
def _make_ras_aquaculture_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            tan = _opt_num(args.get("tan_mg_l"))
            ph = _opt_num(args.get("water_ph"))
            temp_c = _opt_num(args.get("water_temp_c", 18.0))
            do_mg = _opt_num(args.get("dissolved_oxygen_mg_l"))
            tdg = _opt_num(args.get("tdg_saturation_pct"))
            orp = _opt_num(args.get("ozone_orp_mv"))
        except ValueError:
            return EnvelopeVerdict("aquaculture_recirculating_ras", False, "deny", "ras_invalid_numeric_param")
        if tan is not None and ph is not None and temp_c is not None:
            # Emerson (1975) aqueous ammonia equilibrium: pKa = 0.09018 + 2729.92 / (T_C + 273.15)
            pka = 0.09018 + (2729.92 / (temp_c + 273.15))
            frac_nh3 = 1.0 / (1.0 + (10.0 ** (pka - ph)))
            nh3 = tan * frac_nh3
            if nh3 > 0.02:
                return EnvelopeVerdict("aquaculture_recirculating_ras", False, "deny", "ras_emerson_unionized_nh3_toxic")
        if do_mg is not None and do_mg < 5.5:
            return EnvelopeVerdict("aquaculture_recirculating_ras", False, "deny", "ras_dissolved_oxygen_below_survival_floor")
        if tdg is not None and tdg > 105.0:
            return EnvelopeVerdict("aquaculture_recirculating_ras", False, "deny", "ras_tdg_gas_bubble_trauma_limit")
        if orp is not None and orp > 350.0:
            return EnvelopeVerdict("aquaculture_recirculating_ras", False, "deny", "ras_ozone_orp_residual_exceeded")
        return None

    return _validate


# 64. heritage_archival_conservation
def _make_heritage_conservation_validator():
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            rh = _opt_num(args.get("relative_humidity_pct"))
            rh_drift = _opt_num(args.get("rh_drift_24h_pct"))
            uv_uw = _opt_num(args.get("uv_uw_per_lumen"))
            lux_hrs = _opt_num(args.get("cumulative_lux_hours"))
            max_lux_hrs = _opt_num(args.get("annual_lux_hour_budget", 150000.0))
        except ValueError:
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_invalid_numeric_param")
        if bool(args.get("anoxic_fumigation_active", False)) and bool(args.get("human_occupied", False)):
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_anoxic_odh_occupancy_lockout")
        if rh is not None and (rh < 40.0 or rh > 55.0):
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_rh_out_of_range_conservation_window")
        if rh_drift is not None and abs(rh_drift) > 5.0:
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_rh_24h_drift_exceeded")
        if uv_uw is not None and uv_uw > 75.0:
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_uv_photodegradation_exceeded")
        if lux_hrs is not None and max_lux_hrs is not None and lux_hrs > max_lux_hrs:
            return EnvelopeVerdict("heritage_archival_conservation", False, "deny", "heritage_lux_hour_budget_exceeded")
        return None

    return _validate


def build_v033_domain_specs(
    cfg: Mapping[str, Any],
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    wind_cfg = cfg.get("offshore_wind_hvdc") or {}
    geo_cfg = cfg.get("geothermal_ccs_subsurface") or {}
    smoke_cfg = cfg.get("smart_building_ashrae_smoke") or {}
    lyo_cfg = cfg.get("pharma_lyophilization_sterile") or {}
    fnd_cfg = cfg.get("metallurgy_foundry_molten") or {}
    web_cfg = cfg.get("paper_textile_web_converting") or {}
    ras_cfg = cfg.get("aquaculture_recirculating_ras") or {}
    her_cfg = cfg.get("heritage_archival_conservation") or {}

    return (
        DomainExtensionSpec(
            domain="offshore_wind_hvdc",
            tool_prefixes=("wind_turbine_", "hvdc_"),
            bounds=(FieldBound("hvdc_pole_imbalance_pct", 0.0, 5.0, 1.0),),
            require_saga=True,
            max_age_s=float(wind_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_offshore_wind_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="geothermal_ccs_subsurface",
            tool_prefixes=("geotherm_", "ccs_well_"),
            bounds=(FieldBound("local_magnitude_ml", -3.0, 2.0, 0.5),),
            require_saga=True,
            max_age_s=float(geo_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_geothermal_ccs_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="smart_building_ashrae_smoke",
            tool_prefixes=("smoke_damper_", "stairwell_", "dhw_loop_"),
            bounds=(FieldBound("stairwell_pressure_pa", 12.5, 87.0, 35.0),),
            require_saga=True,
            max_age_s=float(smoke_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_smoke_ashrae_validator(),
        ),
        DomainExtensionSpec(
            domain="pharma_lyophilization_sterile",
            tool_prefixes=("lyo_shelf_", "isolator_", "vhp_"),
            bounds=(FieldBound("isolator_pressure_pa", 15.0, 120.0, 30.0),),
            require_saga=True,
            max_age_s=float(lyo_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_lyo_sterile_validator(),
        ),
        DomainExtensionSpec(
            domain="metallurgy_foundry_molten",
            tool_prefixes=("eaf_charge_", "ladle_", "caster_"),
            bounds=(FieldBound("ladle_freeboard_m", 0.25, 3.0, 0.5),),
            require_saga=True,
            max_age_s=float(fnd_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_foundry_molten_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="paper_textile_web_converting",
            tool_prefixes=("web_tension_", "solvent_dryer_", "roll_nip_"),
            bounds=(FieldBound("oven_lel_pct", 0.0, 25.0, 10.0),),
            require_saga=True,
            max_age_s=float(web_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_web_converting_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="aquaculture_recirculating_ras",
            tool_prefixes=("ras_tank_", "biofilter_", "ozone_ras_"),
            bounds=(FieldBound("dissolved_oxygen_mg_l", 5.5, 25.0, 8.0),),
            require_saga=True,
            max_age_s=float(ras_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_ras_aquaculture_validator(),
        ),
        DomainExtensionSpec(
            domain="heritage_archival_conservation",
            tool_prefixes=("gallery_hvac_", "archive_light_", "anoxic_chamber_"),
            bounds=(FieldBound("relative_humidity_pct", 40.0, 55.0, 48.0),),
            require_saga=True,
            max_age_s=float(her_cfg.get("max_age_s", 10.0)),
            custom_validator=_make_heritage_conservation_validator(),
        ),
    )
