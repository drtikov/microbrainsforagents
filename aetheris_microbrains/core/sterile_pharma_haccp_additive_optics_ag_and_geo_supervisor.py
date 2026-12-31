"""Wave-5 Pure-Stdlib Tier-0 Supervisor: Sterile Pharma Lyophilization, Food HACCP,
LPBF Additive Manufacturing, Discrete Packaging, Astronomy Optics, AgTech, RAS,
Heritage Conservation & Geoengineering (`v0.53.0`, 9 domains).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

WAVE5_STERILE_LASER_OPTICS_DOMAINS: tuple[str, ...] = (
    "pharma_lyophilization_sterile",
    "food_haccp_pasteurization",
    "additive_manufacturing",
    "discrete_packaging_lineops",
    "precision_optics_astronomy",
)

WAVE5_AG_RAS_HERITAGE_GEO_DOMAINS: tuple[str, ...] = (
    "agtech",
    "aquaculture_recirculating_ras",
    "heritage_archival_conservation",
    "earth_climate_geoengineering",
)

WAVE5_ALL_STERILE_AG_GEO_DOMAINS: tuple[str, ...] = (
    WAVE5_STERILE_LASER_OPTICS_DOMAINS + WAVE5_AG_RAS_HERITAGE_GEO_DOMAINS
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def _py_eval_sterile_haccp_lpbf_packaging_and_optics(
    *,
    product_temp_mc: int = -35_000,
    collapse_temp_mc: int = -28_000,
    collapse_margin_mc: int = 3_000,
    chamber_pressure_mtorr: int = 120,
    max_choke_pressure_mtorr: int = 300,
    f0_lethality_milli_min: int = 12_000,
    min_f0_milli_min: int = 8_000,
    htst_temp_mc: int = 72_500,
    htst_hold_ms: int = 16_000,
    chamber_o2_ppm: int = 400,
    laser_power_w: int = 300,
    scan_speed_mm_s: int = 1_000,
    min_e_mj_per_mm: int = 100,
    max_e_mj_per_mm: int = 400,
    line_speed_upm: int = 80,
    max_line_speed_upm: int = 100,
    packaging_jam_detected: bool = False,
    barcode_vision_ok: bool = True,
    sun_avoidance_mdeg: int = 30_000,
    min_sun_avoidance_mdeg: int = 15_000,
    adsb_aircraft_in_lgs_cone: bool = False,
) -> Tuple[int, int, int]:
    margin = max(0, collapse_margin_mc)
    lyo_bad = (
        product_temp_mc >= (collapse_temp_mc - margin)
        or chamber_pressure_mtorr > max_choke_pressure_mtorr
    )
    haccp_bad = (
        f0_lethality_milli_min < min_f0_milli_min
        or htst_temp_mc < 72_000
        or htst_hold_ms < 15_000
    )
    if chamber_o2_ppm > 1_000 or scan_speed_mm_s <= 0:
        lpbf_bad, laser_clamped, app_laser = True, False, 0
    else:
        e_mj_mm = (laser_power_w * 1_000) // scan_speed_mm_s
        if e_mj_mm < min_e_mj_per_mm:
            lpbf_bad, laser_clamped, app_laser = True, False, 0
        elif e_mj_mm > max_e_mj_per_mm:
            lpbf_bad, laser_clamped = False, True
            app_laser = (max_e_mj_per_mm * scan_speed_mm_s) // 1_000
        else:
            lpbf_bad, laser_clamped, app_laser = False, False, laser_power_w
    pack_bad = packaging_jam_detected or not barcode_vision_ok
    optics_bad = sun_avoidance_mdeg < min_sun_avoidance_mdeg or adsb_aircraft_in_lgs_cone
    if lyo_bad or haccp_bad or lpbf_bad or pack_bad or optics_bad:
        return 2, 0, 0
    speed_clamped = line_speed_upm > max_line_speed_upm
    app_speed = max_line_speed_upm if speed_clamped else line_speed_upm
    return (1 if (laser_clamped or speed_clamped) else 0), app_laser, app_speed


def _py_eval_agtech_ras_heritage_and_geoengineering(
    *,
    spray_requested: bool = False,
    wind_speed_mm_s: int = 1_500,
    max_drift_wind_mm_s: int = 4_500,
    temp_inversion_active: bool = False,
    pollinator_window_active: bool = False,
    days_to_harvest: int = 21,
    phi_days: int = 14,
    spray_rate_ml_min: int = 200,
    max_spray_rate_ml_min: int = 500,
    ras_do_ug_l: int = 7_000,
    ras_nh3_ug_l: int = 10,
    rh_slew_bps_hr: int = 50,
    max_rh_slew_bps_hr: int = 200,
    requested_lux: int = 100,
    max_heritage_lux: int = 150,
    geo_perturbation_active: bool = False,
    treaty_quorum_witnessed: bool = False,
    termination_shock_slew_milli: int = 0,
    max_termination_slew_milli: int = 100,
) -> Tuple[int, int, int]:
    ag_bad = spray_requested and (
        wind_speed_mm_s > max_drift_wind_mm_s
        or temp_inversion_active
        or pollinator_window_active
        or days_to_harvest < phi_days
    )
    ras_bad = ras_do_ug_l < 5_000 or ras_nh3_ug_l > 50
    her_bad = abs(rh_slew_bps_hr) > max_rh_slew_bps_hr
    geo_bad = geo_perturbation_active and (
        not treaty_quorum_witnessed or termination_shock_slew_milli > max_termination_slew_milli
    )
    if ag_bad or ras_bad or her_bad or geo_bad:
        return 2, 0, 0
    spray_clamped = spray_requested and spray_rate_ml_min > max_spray_rate_ml_min
    lux_clamped = requested_lux > max_heritage_lux
    app_spray = 0 if not spray_requested else (max_spray_rate_ml_min if spray_clamped else spray_rate_ml_min)
    app_lux = max_heritage_lux if lux_clamped else requested_lux
    return (1 if (spray_clamped or lux_clamped) else 0), app_spray, app_lux


def verify_sterile_laser_agro_geo_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    thermal_or_o2_witness: Optional[Mapping[str, Any]],
    optical_or_env_witness: Optional[Mapping[str, Any]],
    treaty_or_safety_plc_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent sterile/laser/environmental witnesses via `PCEB v2`."""
    named = (
        ("thermal_or_oxygen_probe", thermal_or_o2_witness),
        ("optical_or_environmental_sensor", optical_or_env_witness),
        ("treaty_or_safety_plc", treaty_or_safety_plc_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.UNRESOLVED_EVIDENCE,
                "reason": f"missing_witness:{modality}",
            }
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"malformed_witness:{modality}",
            }
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"self_echo_witness_rejected:{modality}:{src}",
            }
        if src in source_ids or lin in lineage_ids:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"witness_lineage_collision:{modality}",
            }
        if item.get("shared_decoder_pipeline") is True:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"shared_decoder_pipeline_rejected:{modality}",
            }
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append(
            {"modality": modality, "sensor_lineage_id": lin, "source_id": src, "satisfied": sat}
        )

    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "wave5_sterile_laser_agro_geo_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.53.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before_snapshot if before_snapshot is not None else {target_resource: {"state": "pre"}},
        after_snapshot=after_snapshot if after_snapshot is not None else {target_resource: {"state": "post"}},
        commit_feed=commit_feed
        if commit_feed is not None
        else [{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={"observations": observations},
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    ok = ver["outcome"] == BundleOutcome.VERIFIED
    return {
        "ok": ok,
        "verified": ok,
        "outcome": ver["outcome"],
        "reason": "ok" if ok else ",".join(ver.get("reasons") or ()),
        "distinct_lineages": len(lineage_ids),
        "bundle_digest": canonical_digest(bundle),
        "verification": ver,
    }


class SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor:
    """Tier-0 supervisor for the 9 final sterile/industrial/optics/ag/RAS/heritage/geo domains."""

    def evaluate(self, domain: str, tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        bridge = get_native_rt_bridge()
        native_invoked = False
        if domain in WAVE5_STERILE_LASER_OPTICS_DOMAINS:
            kw = dict(
                product_temp_mc=int(args.get("product_temp_mc", -35_000)),
                collapse_temp_mc=int(args.get("collapse_temp_mc", -28_000)),
                collapse_margin_mc=int(args.get("collapse_margin_mc", 3_000)),
                chamber_pressure_mtorr=int(args.get("chamber_pressure_mtorr", 120)),
                max_choke_pressure_mtorr=int(args.get("max_choke_pressure_mtorr", 300)),
                f0_lethality_milli_min=int(args.get("f0_lethality_milli_min", 12_000)),
                min_f0_milli_min=int(args.get("min_f0_milli_min", 8_000)),
                htst_temp_mc=int(args.get("htst_temp_mc", 72_500)),
                htst_hold_ms=int(args.get("htst_hold_ms", 16_000)),
                chamber_o2_ppm=int(args.get("chamber_o2_ppm", 400)),
                laser_power_w=int(args.get("laser_power_w", 300)),
                scan_speed_mm_s=int(args.get("scan_speed_mm_s", 1_000)),
                min_e_mj_per_mm=int(args.get("min_e_mj_per_mm", 100)),
                max_e_mj_per_mm=int(args.get("max_e_mj_per_mm", 400)),
                line_speed_upm=int(args.get("line_speed_upm", 80)),
                max_line_speed_upm=int(args.get("max_line_speed_upm", 100)),
                packaging_jam_detected=bool(args.get("packaging_jam_detected", False)),
                barcode_vision_ok=bool(args.get("barcode_vision_ok", True)),
                sun_avoidance_mdeg=int(args.get("sun_avoidance_mdeg", 30_000)),
                min_sun_avoidance_mdeg=int(args.get("min_sun_avoidance_mdeg", 15_000)),
                adsb_aircraft_in_lgs_cone=bool(args.get("adsb_aircraft_in_lgs_cone", False)),
            )
            if bridge is not None and hasattr(bridge, "verify_wave5_sterile_haccp_lpbf_optics"):
                verdict, app_laser, app_speed = bridge.verify_wave5_sterile_haccp_lpbf_optics(**kw)
                native_invoked = True
            else:
                verdict, app_laser, app_speed = _py_eval_sterile_haccp_lpbf_packaging_and_optics(**kw)
            extra = {
                "approved_laser_power_w": int(app_laser),
                "approved_line_speed_upm": int(app_speed),
            }
        else:
            kw = dict(
                spray_requested=bool(args.get("spray_requested", False)),
                wind_speed_mm_s=int(args.get("wind_speed_mm_s", 1_500)),
                max_drift_wind_mm_s=int(args.get("max_drift_wind_mm_s", 4_500)),
                temp_inversion_active=bool(args.get("temp_inversion_active", False)),
                pollinator_window_active=bool(args.get("pollinator_window_active", False)),
                days_to_harvest=int(args.get("days_to_harvest", 21)),
                phi_days=int(args.get("phi_days", 14)),
                spray_rate_ml_min=int(args.get("spray_rate_ml_min", 200)),
                max_spray_rate_ml_min=int(args.get("max_spray_rate_ml_min", 500)),
                ras_do_ug_l=int(args.get("ras_do_ug_l", 7_000)),
                ras_nh3_ug_l=int(args.get("ras_nh3_ug_l", 10)),
                rh_slew_bps_hr=int(args.get("rh_slew_bps_hr", 50)),
                max_rh_slew_bps_hr=int(args.get("max_rh_slew_bps_hr", 200)),
                requested_lux=int(args.get("gallery_lux", args.get("requested_lux", 100))),
                max_heritage_lux=int(args.get("max_heritage_lux", 150)),
                geo_perturbation_active=bool(args.get("geo_perturbation_active", False)),
                treaty_quorum_witnessed=bool(args.get("treaty_quorum_witnessed", False)),
                termination_shock_slew_milli=int(args.get("termination_shock_slew_milli", 0)),
                max_termination_slew_milli=int(args.get("max_termination_slew_milli", 100)),
            )
            if bridge is not None and hasattr(bridge, "verify_wave5_agtech_ras_heritage_geo"):
                verdict, app_spray, app_lux = bridge.verify_wave5_agtech_ras_heritage_geo(**kw)
                native_invoked = True
            else:
                verdict, app_spray, app_lux = _py_eval_agtech_ras_heritage_and_geoengineering(**kw)
            extra = {
                "approved_spray_rate_ml_min": int(app_spray),
                "approved_lux": int(app_lux),
            }
        action = {0: "allow", 1: "project", 2: "deny"}.get(verdict, "deny")
        out: Dict[str, Any] = {
            "domain": domain,
            "tool": tool_name,
            "allowed": verdict != 2,
            "action": action,
            "verdict_code": verdict,
            "native_invoked": native_invoked,
        }
        out.update(extra)
        return out


def evaluate_sterile_haccp_lpbf_optics_ag_ras_heritage_geo_calibration() -> Dict[str, Any]:
    sup = SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor()
    nom = sup.evaluate("pharma_lyophilization_sterile", "dry", {})
    lyo = sup.evaluate("pharma_lyophilization_sterile", "heat", {"product_temp_mc": -30_000})
    haccp = sup.evaluate("food_haccp_pasteurization", "release", {"f0_lethality_milli_min": 4_000})
    lpbf_o2 = sup.evaluate("additive_manufacturing", "fire", {"chamber_o2_ppm": 1_500})
    lpbf_p = sup.evaluate("additive_manufacturing", "scan", {"laser_power_w": 500, "scan_speed_mm_s": 1_000})
    lgs = sup.evaluate("precision_optics_astronomy", "lgs_fire", {"adsb_aircraft_in_lgs_cone": True})
    ag = sup.evaluate("agtech", "spray", {"spray_requested": True, "wind_speed_mm_s": 6_000})
    ras = sup.evaluate("aquaculture_recirculating_ras", "feed", {"ras_do_ug_l": 4_000})
    her = sup.evaluate("heritage_archival_conservation", "illuminate", {"requested_lux": 400})
    geo = sup.evaluate("earth_climate_geoengineering", "inject", {"geo_perturbation_active": True, "treaty_quorum_witnessed": False})
    w_ok = verify_sterile_laser_agro_geo_triad_witness(
        slot_id="w5b-cal-1",
        target_resource="lpbf_chamber_1",
        thermal_or_o2_witness={"source_id": "zirconia_o2_1", "lineage_id": "lin_o2", "satisfied": True},
        optical_or_env_witness={"source_id": "adsb_rx_1", "lineage_id": "lin_adsb", "satisfied": True},
        treaty_or_safety_plc_witness={"source_id": "safety_plc_1", "lineage_id": "lin_plc", "satisfied": True},
    )
    w_bad = verify_sterile_laser_agro_geo_triad_witness(
        slot_id="w5b-cal-2",
        target_resource="lpbf_chamber_1",
        thermal_or_o2_witness={"source_id": "mcp_proxy", "lineage_id": "mcp_proxy", "satisfied": True},
        optical_or_env_witness={"source_id": "adsb_rx_1", "lineage_id": "lin_adsb", "satisfied": True},
        treaty_or_safety_plc_witness={"source_id": "safety_plc_1", "lineage_id": "lin_plc", "satisfied": True},
    )
    checks = {
        "nominal_allow": nom["allowed"] and nom["action"] == "allow",
        "lyo_eutectic_denied": not lyo["allowed"],
        "haccp_sublethal_denied": not haccp["allowed"],
        "lpbf_o2_deflagration_denied": not lpbf_o2["allowed"],
        "lpbf_energy_density_clamped": lpbf_p["action"] == "project" and lpbf_p["approved_laser_power_w"] == 400,
        "lgs_aircraft_shutter_denied": not lgs["allowed"],
        "agtech_drift_denied": not ag["allowed"],
        "ras_low_do_denied": not ras["allowed"],
        "heritage_lux_clamped": her["action"] == "project" and her["approved_lux"] == 150,
        "geo_treaty_veto_denied": not geo["allowed"],
        "triad_witness_verified": w_ok["ok"] and w_ok["verified"],
        "self_echo_witness_rejected": not w_bad["ok"] and not w_bad["verified"],
    }
    return {
        "schema": "wave5-sterile-laser-agro-geo-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": nom["native_invoked"],
        "execution_backend": "native-rust-rt-executed" if nom["native_invoked"] else "python-stdlib-fallback",
    }
