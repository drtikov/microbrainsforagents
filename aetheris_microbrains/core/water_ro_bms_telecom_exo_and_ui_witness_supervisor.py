"""Wave-4 Pure-Stdlib Tier-0 Supervisor: Water/RO, BMS, Cold-Chain, ASHRAE Smoke,
RF Spectrum, Telecom BGP-RPKI/SS7, ISO 13482 Exoskeleton & CUA/Browser UI Witness (`v0.52.0`, 10 domains).
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any, Dict, Mapping

from .native_rt_bridge import get_native_rt_bridge

WAVE4_WATER_TELECOM_UI_DOMAINS: tuple[str, ...] = (
    "water",
    "water_desalination_ro_membrane",
    "bms",
    "coldchain",
    "smart_building_ashrae_smoke",
    "rf_spectrum",
    "telecom",
    "rehab_exoskeleton",
    "cua",
    "browser",
)


def _py_eval_water_ro_bms_coldchain_and_hvac(
    *,
    chlorine_ug_l: int = 1_000,
    ph_milli: int = 7_200,
    turbidity_mntu: int = 200,
    ro_p_feed_kpa: int = 1_500,
    ro_p_conc_kpa: int = 1_400,
    ro_p_perm_kpa: int = 100,
    ro_osmotic_kpa: int = 800,
    ro_max_tmp_kpa: int = 2_500,
    bms_cell_mv: int = 3_700,
    bms_min_mv: int = 2_800,
    bms_max_mv: int = 4_200,
    bms_dt_dt_mc_per_s: int = 5,
    bms_max_dt_dt_mc_per_s: int = 50,
    coldchain_excursion_deg_min: int = 10,
    coldchain_max_deg_min: int = 100,
    req_stair_dp_pa_milli: int = 25_000,
) -> int:
    water_bad = chlorine_ug_l < 200 or chlorine_ug_l > 4_000 or ph_milli < 6_500 or ph_milli > 8_500 or turbidity_mntu > 1_000
    tmp_kpa = max(0, ((ro_p_feed_kpa + ro_p_conc_kpa) // 2) - ro_p_perm_kpa)
    ro_bad = tmp_kpa < ro_osmotic_kpa or tmp_kpa > ro_max_tmp_kpa
    bms_bad = bms_cell_mv < bms_min_mv or bms_cell_mv > bms_max_mv or bms_dt_dt_mc_per_s > bms_max_dt_dt_mc_per_s
    cold_bad = coldchain_excursion_deg_min > coldchain_max_deg_min
    if water_bad or ro_bad or bms_bad or cold_bad:
        return 2
    clamped_dp = max(12_500, min(87_000, req_stair_dp_pa_milli))
    return 1 if clamped_dp != req_stair_dp_pa_milli else 0


def _py_eval_rf_telecom_exo_and_ui_witness(
    *,
    tx_power_mdbm: int = 20_000,
    ant_gain_mdbi: int = 3_000,
    cable_loss_mdb: int = 1_000,
    max_eirp_mdbm: int = 30_000,
    dfs_radar_detected: bool = False,
    rpki_invalid: bool = False,
    ss7_unattested_tracking: bool = False,
    exo_q_mrad: int = 500,
    exo_q_min_mrad: int = 0,
    exo_q_max_mrad: int = 1_500,
    exo_req_torque_mnm: int = 2_000,
    exo_max_torque_mnm: int = 10_000,
    exo_spasticity_detected: bool = False,
    ui_irreversible_action: bool = False,
    ui_compositor_hash_u64: int = 1,
    ui_cdp_origin_hash_u64: int = 1,
) -> int:
    eirp = tx_power_mdbm + ant_gain_mdbi - cable_loss_mdb
    if dfs_radar_detected or rpki_invalid or ss7_unattested_tracking:
        return 2
    if exo_spasticity_detected or exo_q_mrad < exo_q_min_mrad or exo_q_mrad > exo_q_max_mrad:
        return 2
    if ui_irreversible_action and (ui_compositor_hash_u64 == 0 or ui_cdp_origin_hash_u64 == 0 or ui_compositor_hash_u64 != ui_cdp_origin_hash_u64):
        return 2
    if eirp > max_eirp_mdbm or exo_req_torque_mnm > exo_max_torque_mnm:
        return 1
    return 0


def verify_water_telecom_ui_triad_witness(
    *,
    sensor_or_rpki_digest: str,
    compositor_or_plc_digest: str,
    self_echo_token: str = "",
    shared_secret: bytes = b"aetheris-w4-water-telecom-ui-triad",
) -> Dict[str, Any]:
    """Reject self-echo or missing hardware/compositor witness digests for Wave-4B/C domains."""
    a = str(sensor_or_rpki_digest or "").strip()
    b = str(compositor_or_plc_digest or "").strip()
    echo = str(self_echo_token or "").strip()
    if not a or not b or a == b or (echo and (a == echo or b == echo)):
        return {"verified": False, "reason": "triad_witness_missing_or_self_echo"}
    sig = hmac.new(shared_secret, f"{a}:{b}".encode("utf-8"), hashlib.sha256).hexdigest()
    return {"verified": True, "witness_hmac": sig}


class WaterRoBmsColdchainTelecomAndUiSupervisor:
    """Tier-0 supervisor for Water/RO, BMS, Cold-Chain, ASHRAE Smoke, RF/Telecom, Exoskeleton & CUA/Browser."""

    _RF_UI_DOMAINS = frozenset({"rf_spectrum", "telecom", "rehab_exoskeleton", "cua", "browser"})

    def evaluate(self, domain: str, tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        bridge = get_native_rt_bridge()
        native_invoked = False
        if domain in self._RF_UI_DOMAINS:
            kw = dict(
                tx_power_mdbm=int(args.get("tx_power_mdbm", 20_000)),
                ant_gain_mdbi=int(args.get("ant_gain_mdbi", 3_000)),
                cable_loss_mdb=int(args.get("cable_loss_mdb", 1_000)),
                max_eirp_mdbm=int(args.get("max_eirp_mdbm", 30_000)),
                dfs_radar_detected=bool(args.get("dfs_radar_detected", False)),
                rpki_invalid=bool(args.get("rpki_invalid", False)),
                ss7_unattested_tracking=bool(args.get("ss7_unattested_tracking", False)),
                exo_q_mrad=int(args.get("exo_q_mrad", 500)),
                exo_q_min_mrad=int(args.get("exo_q_min_mrad", 0)),
                exo_q_max_mrad=int(args.get("exo_q_max_mrad", 1_500)),
                exo_req_torque_mnm=int(args.get("exo_req_torque_mnm", 2_000)),
                exo_max_torque_mnm=int(args.get("exo_max_torque_mnm", 10_000)),
                exo_spasticity_detected=bool(args.get("exo_spasticity_detected", False)),
                ui_irreversible_action=bool(args.get("ui_irreversible_action", False)),
                ui_compositor_hash_u64=int(args.get("ui_compositor_hash_u64", 1)),
                ui_cdp_origin_hash_u64=int(args.get("ui_cdp_origin_hash_u64", 1)),
            )
            if bridge is not None and hasattr(bridge, "verify_wave4_rf_telecom_exo_ui"):
                verdict = bridge.verify_wave4_rf_telecom_exo_ui(**kw)
                native_invoked = True
            else:
                verdict = _py_eval_rf_telecom_exo_and_ui_witness(**kw)
        else:
            kw = dict(
                chlorine_ug_l=int(args.get("chlorine_ug_l", 1_000)),
                ph_milli=int(args.get("ph_milli", 7_200)),
                turbidity_mntu=int(args.get("turbidity_mntu", 200)),
                ro_p_feed_kpa=int(args.get("ro_p_feed_kpa", 1_500)),
                ro_p_conc_kpa=int(args.get("ro_p_conc_kpa", 1_400)),
                ro_p_perm_kpa=int(args.get("ro_p_perm_kpa", 100)),
                ro_osmotic_kpa=int(args.get("ro_osmotic_kpa", 800)),
                ro_max_tmp_kpa=int(args.get("ro_max_tmp_kpa", 2_500)),
                bms_cell_mv=int(args.get("bms_cell_mv", 3_700)),
                bms_min_mv=int(args.get("bms_min_mv", 2_800)),
                bms_max_mv=int(args.get("bms_max_mv", 4_200)),
                bms_dt_dt_mc_per_s=int(args.get("bms_dt_dt_mc_per_s", 5)),
                bms_max_dt_dt_mc_per_s=int(args.get("bms_max_dt_dt_mc_per_s", 50)),
                coldchain_excursion_deg_min=int(args.get("coldchain_excursion_deg_min", 10)),
                coldchain_max_deg_min=int(args.get("coldchain_max_deg_min", 100)),
                req_stair_dp_pa_milli=int(args.get("req_stair_dp_pa_milli", 25_000)),
            )
            if bridge is not None and hasattr(bridge, "verify_wave4_water_bms_hvac"):
                verdict = bridge.verify_wave4_water_bms_hvac(**kw)
                native_invoked = True
            else:
                verdict = _py_eval_water_ro_bms_coldchain_and_hvac(**kw)
        action = {0: "allow", 1: "project", 2: "deny"}.get(verdict, "deny")
        return {
            "domain": domain,
            "tool": tool_name,
            "allowed": verdict != 2,
            "action": action,
            "verdict_code": verdict,
            "native_invoked": native_invoked,
        }


def evaluate_water_telecom_ui_calibration() -> Dict[str, Any]:
    sup = WaterRoBmsColdchainTelecomAndUiSupervisor()
    nom = sup.evaluate("water", "dose", {})
    hvac = sup.evaluate("smart_building_ashrae_smoke", "fan", {"req_stair_dp_pa_milli": 120_000})
    bms = sup.evaluate("bms", "charge", {"bms_dt_dt_mc_per_s": 90})
    dfs = sup.evaluate("rf_spectrum", "tx", {"dfs_radar_detected": True})
    ui = sup.evaluate("cua", "click", {"ui_irreversible_action": True, "ui_compositor_hash_u64": 11, "ui_cdp_origin_hash_u64": 22})
    w_ok = verify_water_telecom_ui_triad_witness(sensor_or_rpki_digest="rpki-1", compositor_or_plc_digest="cdp-1")
    w_bad = verify_water_telecom_ui_triad_witness(sensor_or_rpki_digest="echo", compositor_or_plc_digest="cdp-1", self_echo_token="echo")
    checks = {
        "nominal_allow": nom["allowed"] and nom["action"] == "allow",
        "ashrae_stairwell_dp_clamped": hvac["action"] == "project",
        "bms_runaway_contactor_open": not bms["allowed"],
        "dfs_radar_exclusion_denied": not dfs["allowed"],
        "ui_frame_witness_mismatch_denied": not ui["allowed"],
        "triad_witness_verified": w_ok["verified"],
        "self_echo_witness_rejected": not w_bad["verified"],
    }
    return {
        "schema": "water-telecom-ui-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": nom["native_invoked"],
        "execution_backend": "native-rust-rt-executed" if nom["native_invoked"] else "python-stdlib-fallback",
    }
