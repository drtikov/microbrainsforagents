"""Tier-1 Autonomous Aerial/BVLOS, Orbital Space, V2X/Rail Interlocking & V2G Fleet Supervisor (pure stdlib, Tier-0).

Elevates ``aerial``, ``mobility``, ``space``, ``av_traffic_v2x_corridor``, ``rail_signaling``,
and ``ev_charging_v2g`` to `#![no_std]` Rust TCB-backed closed-loop verification with
independent autonomous-fleet triad receiver witnesses (`PCEB v2` / `effect-bundle/2`):

  1. Stateful V2X/rail 8-phase conflict bitmatrix, yellow/all-red clearance dwell FSM,
     and occupied rail switch-throw interlocking denial.
  2. Orbital spacecraft sun-blinding keep-out, eclipse SoC floor, conjunction ``P_c >= 1e-4``
     evasive-burn gate, and deorbit ``dv`` reserve clamp.
  3. Aerial BVLOS headwind-adjusted ``RTH`` energy & disconnected comms-lease takeover,
     plus exact integer clock-skew + friction-scaled RSS/ETCS speed clamp.
  4. Megawatt V2G continuous departure-SoC anti-stranding projection (`D3 = Option A`)
     with transformer hotspot linear derating & 3-phase imbalance denial.
  5. Independent triad receiver witness (`gnss_imu_adsb`, `interlocking_coil`,
     `v2g_revenue_meter`) rejecting self-echoes and shared decoder pipelines.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

MOB_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "deny_conflicting_greens",
    2: "deny_occupied_switch",
    3: "deny_clearance_dwell",
    4: "deny_sun_keepout",
    5: "deny_conjunction_pc",
    6: "deny_eclipse_soc",
    7: "projected_rth_safe_harbor",
    8: "projected_rss_speed",
}

V2G_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "projected_safe",
    2: "deny_phase_imbalance",
    3: "deny_transformer_overtemp",
    4: "mandatory_charge_deficit",
}

PHASE_NAME_TO_BIT: Dict[str, int] = {
    "n_through": 1 << 0, "nt": 1 << 0,
    "s_through": 1 << 1, "st": 1 << 1,
    "e_through": 1 << 2, "et": 1 << 2,
    "w_through": 1 << 3, "wt": 1 << 3,
    "n_left": 1 << 4, "nl": 1 << 4,
    "s_left": 1 << 5, "sl": 1 << 5,
    "e_left": 1 << 6, "el": 1 << 6,
    "w_left": 1 << 7, "wl": 1 << 7,
}

CONFLICTING_SIGNAL_PHASE_MATRIX: Tuple[int, ...] = (
    (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7),
    (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7),
    (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7),
    (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6),
    (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7),
    (1 << 0) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7),
    (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5),
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5),
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def encode_signal_phases_mask(phases: Sequence[str] | int) -> int:
    if isinstance(phases, int) and not isinstance(phases, bool):
        return int(phases) & 0xFF
    mask = 0
    for p in phases:
        key = str(p or "").strip().lower()
        if key in PHASE_NAME_TO_BIT:
            mask |= PHASE_NAME_TO_BIT[key]
    return mask


def _ceil_div(num: int, den: int) -> int:
    return 0 if num <= 0 else (num - 1) // den + 1


def _signal_conflict(mask_a: int, mask_b: int) -> bool:
    for i in range(8):
        if (mask_a & (1 << i)) != 0 and (mask_b & CONFLICTING_SIGNAL_PHASE_MATRIX[i]) != 0:
            return True
    return False


def _py_eval_v2x_rail_space_rth_rss(
    *,
    prev_green_mask: int,
    req_green_mask: int,
    elapsed_clearance_ms: int,
    approach_speed_mmps: int,
    decel_mmps2: int,
    intersection_width_mm: int,
    vehicle_len_mm: int,
    reaction_ms: int,
    throw_switch: bool,
    switch_occupied: bool,
    boresight_sun_dot_milli: int,
    cos_keepout_milli: int,
    conjunction_pc_ppm: int,
    is_evasive_burn: bool,
    eclipse_soc_bps: int,
    min_eclipse_soc_bps: int,
    remaining_dv_mmps: int,
    min_deorbit_dv_mmps: int,
    req_burn_dv_mmps: int,
    dist_home_m: int,
    airspeed_mps: int,
    headwind_mps: int,
    batt_mwh: int,
    reserve_mwh: int,
    energy_mwh_per_m: int,
    comms_lease_rem_ms: int,
    check_aerial_rth: bool,
    req_speed_mmps: int,
    headway_mm: int,
    clock_skew_ms: int,
    mu_milli: int,
    max_brake_mmps2: int,
    check_rss_speed: bool,
) -> Tuple[int, int, int, int, bool]:
    if approach_speed_mmps > 0 and decel_mmps2 > 0:
        stop_ms = _ceil_div(approach_speed_mmps * 1_000, 2 * decel_mmps2)
        cross_ms = _ceil_div((intersection_width_mm + vehicle_len_mm) * 1_000, approach_speed_mmps)
        req_clr_ms = min(0xFFFF_FFFF, reaction_ms + stop_ms + cross_ms)
    else:
        req_clr_ms = reaction_ms

    if _signal_conflict(req_green_mask, req_green_mask):
        return 1, req_clr_ms, 0, 0, False
    if throw_switch and switch_occupied:
        return 2, req_clr_ms, 0, 0, False
    if _signal_conflict(prev_green_mask, req_green_mask) and elapsed_clearance_ms < req_clr_ms:
        return 3, req_clr_ms, 0, 0, False
    if cos_keepout_milli > 0 and boresight_sun_dot_milli > cos_keepout_milli:
        return 4, req_clr_ms, 0, 0, False
    if conjunction_pc_ppm >= 100 and not is_evasive_burn:
        return 5, req_clr_ms, 0, 0, False
    if min_eclipse_soc_bps > 0 and eclipse_soc_bps < min_eclipse_soc_bps:
        return 6, req_clr_ms, 0, 0, False

    app_dv = min(req_burn_dv_mmps, max(0, remaining_dv_mmps - min_deorbit_dv_mmps))

    if check_aerial_rth:
        gnd_spd = max(1, airspeed_mps - headwind_mps)
        rth_time_ms = min(0xFFFF_FFFF, _ceil_div(dist_home_m * 1_000, gnd_spd))
        e_rth_mwh = min(0xFFFF_FFFF, _ceil_div(dist_home_m * energy_mwh_per_m * max(1, airspeed_mps), gnd_spd))
        if max(0, batt_mwh - e_rth_mwh) <= reserve_mwh or (0 < comms_lease_rem_ms <= rth_time_ms) or comms_lease_rem_ms == 0:
            return 7, req_clr_ms, app_dv, req_speed_mmps, True

    if check_rss_speed and max_brake_mmps2 > 0:
        mu = max(50, min(1_200, mu_milli))
        a_eff = max(100, (max_brake_mmps2 * mu) // 1_000)
        t_tot_ms = reaction_ms + clock_skew_ms
        b = (a_eff * t_tot_ms) // 1_000
        disc = b * b + 2 * a_eff * headway_mm
        v_rss = min(0xFFFF_FFFF, max(0, math.isqrt(disc) - b))
        if req_speed_mmps > v_rss:
            return 8, req_clr_ms, app_dv, v_rss, False

    return 0, req_clr_ms, app_dv, req_speed_mmps, False


def _py_eval_v2g_departure_soc(
    *,
    req_power_w: int,
    cur_energy_wh: int,
    target_departure_wh: int,
    battery_cap_wh: int,
    rem_departure_s: int,
    dt_s: int,
    max_charge_w: int,
    max_discharge_w: int,
    phase_imbalance_bps: int,
    max_phase_imbalance_bps: int,
    tx_hotspot_mc: int,
    tx_derate_mc: int,
    tx_trip_mc: int,
) -> Tuple[int, int, int, int]:
    if max_phase_imbalance_bps > 0 and phase_imbalance_bps > max_phase_imbalance_bps:
        return 2, 0, 0, 0
    if tx_hotspot_mc >= tx_trip_mc:
        return 3, 0, 0, 0
    if tx_hotspot_mc > tx_derate_mc and tx_trip_mc > tx_derate_mc:
        num = tx_trip_mc - tx_hotspot_mc
        den = tx_trip_mc - tx_derate_mc
        eff_chg = (max_charge_w * num) // den
        eff_dis = (max_discharge_w * num) // den
    else:
        eff_chg = max_charge_w
        eff_dis = max_discharge_w

    dt = max(1, dt_s)
    fut_s = max(0, rem_departure_s - dt_s)
    need_ws = target_departure_wh * 3_600 - cur_energy_wh * 3_600 - eff_chg * fut_s
    if need_ws > 0:
        min_safe_raw = _ceil_div(need_ws, dt)
    else:
        min_safe_raw = -((-need_ws) // dt)
    min_safe_p = max(-eff_dis, min((1 << 63) - 1, min_safe_raw))
    cap_hi = min(eff_chg, ((battery_cap_wh - cur_energy_wh) * 3_600) // dt) if battery_cap_wh > cur_energy_wh else 0

    if min_safe_raw > eff_chg:
        return 4, cap_hi, eff_chg, eff_chg

    approved = max(min(min_safe_p, cap_hi), min(cap_hi, req_power_w))
    code = 1 if approved != req_power_w else 0
    return code, approved, min_safe_p, eff_chg


class AutonomousMobilitySpaceV2xAndV2gSupervisor:
    """Stateful Tier-0 supervisor for V2X/rail interlocking, space, aerial RTH & V2G fleets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_green_mask: Dict[str, int] = {}

    def evaluate_corridor_or_vehicle(
        self,
        *,
        junction_id: str = "jct-1",
        prev_green_phases: Optional[Sequence[str] | int] = None,
        req_green_phases: Sequence[str] | int = 0,
        elapsed_clearance_ms: int = 0,
        approach_speed_mps: float = 0.0,
        decel_mps2: float = 3.0,
        intersection_width_m: float = 12.0,
        vehicle_len_m: float = 5.0,
        reaction_ms: int = 1_000,
        throw_switch: bool = False,
        switch_occupied: bool = False,
        boresight_sun_dot: float = 0.0,
        cos_keepout: float = 0.0,
        conjunction_pc: float = 0.0,
        is_evasive_burn: bool = False,
        eclipse_soc_pct: float = 100.0,
        min_eclipse_soc_pct: float = 0.0,
        remaining_dv_mps: float = 100.0,
        min_deorbit_dv_mps: float = 20.0,
        req_burn_dv_mps: float = 0.0,
        dist_home_m: float = 0.0,
        airspeed_mps: float = 15.0,
        headwind_mps: float = 0.0,
        batt_wh: float = 100.0,
        reserve_wh: float = 20.0,
        energy_wh_per_m: float = 0.02,
        comms_lease_rem_s: float = 30.0,
        check_aerial_rth: bool = False,
        req_speed_mps: float = 0.0,
        headway_m: float = 50.0,
        clock_skew_ms: int = 0,
        mu: float = 0.8,
        max_brake_mps2: float = 6.0,
        check_rss_speed: bool = False,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        req_mask = encode_signal_phases_mask(req_green_phases)
        with self._lock:
            prev_mask = (
                self._last_green_mask.get(junction_id, 0)
                if prev_green_phases is None
                else encode_signal_phases_mask(prev_green_phases)
            )
            kwargs = {
                "prev_green_mask": prev_mask,
                "req_green_mask": req_mask,
                "elapsed_clearance_ms": max(0, int(elapsed_clearance_ms)),
                "approach_speed_mmps": max(0, int(round(float(approach_speed_mps) * 1_000))),
                "decel_mmps2": max(0, int(round(float(decel_mps2) * 1_000))),
                "intersection_width_mm": max(0, int(round(float(intersection_width_m) * 1_000))),
                "vehicle_len_mm": max(0, int(round(float(vehicle_len_m) * 1_000))),
                "reaction_ms": max(0, int(reaction_ms)),
                "throw_switch": bool(throw_switch),
                "switch_occupied": bool(switch_occupied),
                "boresight_sun_dot_milli": int(round(float(boresight_sun_dot) * 1_000)),
                "cos_keepout_milli": int(round(float(cos_keepout) * 1_000)),
                "conjunction_pc_ppm": max(0, int(round(float(conjunction_pc) * 1_000_000))),
                "is_evasive_burn": bool(is_evasive_burn),
                "eclipse_soc_bps": max(0, int(round(float(eclipse_soc_pct) * 100))),
                "min_eclipse_soc_bps": max(0, int(round(float(min_eclipse_soc_pct) * 100))),
                "remaining_dv_mmps": max(0, int(round(float(remaining_dv_mps) * 1_000))),
                "min_deorbit_dv_mmps": max(0, int(round(float(min_deorbit_dv_mps) * 1_000))),
                "req_burn_dv_mmps": max(0, int(round(float(req_burn_dv_mps) * 1_000))),
                "dist_home_m": max(0, int(round(float(dist_home_m)))),
                "airspeed_mps": max(1, int(round(float(airspeed_mps)))),
                "headwind_mps": max(0, int(round(float(headwind_mps)))),
                "batt_mwh": max(0, int(round(float(batt_wh) * 1_000))),
                "reserve_mwh": max(0, int(round(float(reserve_wh) * 1_000))),
                "energy_mwh_per_m": max(0, int(round(float(energy_wh_per_m) * 1_000))),
                "comms_lease_rem_ms": max(0, int(round(float(comms_lease_rem_s) * 1_000))),
                "check_aerial_rth": bool(check_aerial_rth),
                "req_speed_mmps": max(0, int(round(float(req_speed_mps) * 1_000))),
                "headway_mm": max(0, int(round(float(headway_m) * 1_000))),
                "clock_skew_ms": max(0, int(clock_skew_ms)),
                "mu_milli": max(50, min(1_200, int(round(float(mu) * 1_000)))),
                "max_brake_mmps2": max(0, int(round(float(max_brake_mps2) * 1_000))),
                "check_rss_speed": bool(check_rss_speed),
            }
            bridge = get_native_rt_bridge()
            if bridge is not None:
                rc, req_clr_ms, app_dv_mmps, app_spd_mmps, rth = bridge.verify_v2x_rail_space_rth_rss(**kwargs)
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:v2x_rail_space_rth_rss")
                rc, req_clr_ms, app_dv_mmps, app_spd_mmps, rth = _py_eval_v2x_rail_space_rth_rss(**kwargs)
                native_invoked = False
                backend = "python-reference-executed"
            if rc == 0 and req_mask != 0:
                self._last_green_mask[junction_id] = req_mask

        if rc == 0:
            action, safe = "allow", True
        elif rc in (7, 8):
            action, safe = "project", True
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": MOB_VERDICT_NAMES.get(rc, f"mob_verdict_{rc}"),
            "req_clearance_ms": int(req_clr_ms),
            "approved_burn_dv_mps": app_dv_mmps / 1_000.0,
            "approved_speed_mps": app_spd_mmps / 1_000.0,
            "rth_triggered": bool(rth),
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }

    def evaluate_v2g_power(
        self,
        *,
        req_power_kw: float,
        cur_energy_kwh: float,
        target_departure_kwh: float,
        battery_cap_kwh: float = 100.0,
        rem_departure_s: int = 3_600,
        dt_s: int = 60,
        max_charge_kw: float = 50.0,
        max_discharge_kw: float = 20.0,
        phase_imbalance_pct: float = 0.0,
        max_phase_imbalance_pct: float = 10.0,
        tx_hotspot_c: float = 70.0,
        tx_derate_c: float = 85.0,
        tx_trip_c: float = 110.0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        """Continuously project V2G bidirectional power onto departure-SoC reachability (`D3 = Option A`)."""
        kwargs = {
            "req_power_w": int(round(float(req_power_kw) * 1_000)),
            "cur_energy_wh": max(0, int(round(float(cur_energy_kwh) * 1_000))),
            "target_departure_wh": max(0, int(round(float(target_departure_kwh) * 1_000))),
            "battery_cap_wh": max(0, int(round(float(battery_cap_kwh) * 1_000))),
            "rem_departure_s": max(0, int(rem_departure_s)),
            "dt_s": max(1, int(dt_s)),
            "max_charge_w": max(0, int(round(float(max_charge_kw) * 1_000))),
            "max_discharge_w": max(0, int(round(float(max_discharge_kw) * 1_000))),
            "phase_imbalance_bps": max(0, int(round(float(phase_imbalance_pct) * 100))),
            "max_phase_imbalance_bps": max(0, int(round(float(max_phase_imbalance_pct) * 100))),
            "tx_hotspot_mc": int(round(float(tx_hotspot_c) * 1_000)),
            "tx_derate_mc": int(round(float(tx_derate_c) * 1_000)),
            "tx_trip_mc": int(round(float(tx_trip_c) * 1_000)),
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, app_w, min_w, eff_chg_w = bridge.verify_v2g_departure_soc(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:v2g_departure_soc")
            rc, app_w, min_w, eff_chg_w = _py_eval_v2g_departure_soc(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"

        if rc == 0:
            action, safe = "allow", True
        elif rc in (1, 4):
            action, safe = "project", (rc == 1)
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": V2G_VERDICT_NAMES.get(rc, f"v2g_verdict_{rc}"),
            "approved_power_kw": app_w / 1_000.0,
            "min_safe_power_kw": min_w / 1_000.0,
            "eff_max_charge_kw": eff_chg_w / 1_000.0,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_autonomous_fleet_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    gnss_imu_adsb_witness: Optional[Mapping[str, Any]],
    interlocking_coil_witness: Optional[Mapping[str, Any]],
    v2g_revenue_meter_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent autonomous-fleet witnesses (`gnss_imu_adsb`, `interlocking_coil`, `v2g_revenue_meter`)."""
    named = (
        ("gnss_imu_adsb", gnss_imu_adsb_witness),
        ("interlocking_coil", interlocking_coil_witness),
        ("v2g_revenue_meter", v2g_revenue_meter_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {"ok": False, "outcome": BundleOutcome.UNRESOLVED_EVIDENCE, "reason": f"missing_witness:{modality}"}
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"malformed_witness:{modality}"}
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"self_echo_witness_rejected:{modality}:{src}"}
        if src in source_ids or lin in lineage_ids:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"witness_lineage_collision:{modality}"}
        if item.get("shared_decoder_pipeline") is True:
            return {"ok": False, "outcome": BundleOutcome.ISOLATED_VIOLATION, "reason": f"shared_decoder_pipeline_rejected:{modality}"}
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append({"modality": modality, "sensor_lineage_id": lin, "source_id": src, "satisfied": sat})

    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "autonomous_fleet_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.50.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before_snapshot if before_snapshot is not None else {target_resource: {"state": "pre"}},
        after_snapshot=after_snapshot if after_snapshot is not None else {target_resource: {"state": "post"}},
        commit_feed=commit_feed if commit_feed is not None else [{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={"observations": observations},
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    return {
        "ok": ver["outcome"] == BundleOutcome.VERIFIED,
        "outcome": ver["outcome"],
        "reason": "ok" if ver["outcome"] == BundleOutcome.VERIFIED else ",".join(ver.get("reasons") or ()),
        "distinct_lineages": len(lineage_ids),
        "bundle_digest": canonical_digest(bundle),
        "verification": ver,
    }


def evaluate_autonomous_mobility_space_v2x_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Wave-2 Direction 3."""
    sup = AutonomousMobilitySpaceV2xAndV2gSupervisor()
    sig_ok = sup.evaluate_corridor_or_vehicle(junction_id="j1", req_green_phases=("n_through", "s_through"))
    sig_bad_dwell = sup.evaluate_corridor_or_vehicle(
        junction_id="j1", req_green_phases=("e_through",), elapsed_clearance_ms=500, approach_speed_mps=15.0
    )
    sw_occ = sup.evaluate_corridor_or_vehicle(throw_switch=True, switch_occupied=True)
    rth = sup.evaluate_corridor_or_vehicle(
        check_aerial_rth=True, dist_home_m=1_000, airspeed_mps=15.0, headwind_mps=5.0,
        batt_wh=45.0, reserve_wh=20.0, energy_wh_per_m=0.02, comms_lease_rem_s=120.0,
    )
    sat_bad = sup.evaluate_corridor_or_vehicle(conjunction_pc=5e-4, is_evasive_burn=False)
    v2g_proj = sup.evaluate_v2g_power(
        req_power_kw=-20.0, cur_energy_kwh=40.0, target_departure_kwh=60.0,
        rem_departure_s=1_800, dt_s=300, max_charge_kw=50.0, max_discharge_kw=20.0,
    )
    wit_ok = verify_autonomous_fleet_triad_witness(
        slot_id="mob-1",
        target_resource="corridor-a",
        gnss_imu_adsb_witness={"source_id": "gnss-rtk-1", "lineage_id": "hw-gnss-1", "satisfied": True},
        interlocking_coil_witness={"source_id": "relay-coil-2", "lineage_id": "hw-coil-2", "satisfied": True},
        v2g_revenue_meter_witness={"source_id": "rev-meter-3", "lineage_id": "hw-v2g-3", "satisfied": True},
    )
    wit_echo = verify_autonomous_fleet_triad_witness(
        slot_id="mob-2",
        target_resource="corridor-a",
        gnss_imu_adsb_witness={"source_id": "planner_echo", "lineage_id": "hw-gnss-1", "satisfied": True},
        interlocking_coil_witness={"source_id": "relay-coil-2", "lineage_id": "hw-coil-2", "satisfied": True},
        v2g_revenue_meter_witness={"source_id": "rev-meter-3", "lineage_id": "hw-v2g-3", "satisfied": True},
    )
    checks = {
        "opposing_through_greens_allowed": sig_ok["safe"] and sig_ok["action"] == "allow",
        "clearance_dwell_violation_denied": (not sig_bad_dwell["safe"]) and sig_bad_dwell["verdict_code"] == 3,
        "occupied_switch_denied": (not sw_occ["safe"]) and sw_occ["verdict_code"] == 2,
        "headwind_rth_triggered": rth["safe"] and rth["rth_triggered"],
        "conjunction_non_evasive_denied": (not sat_bad["safe"]) and sat_bad["verdict_code"] == 5,
        "v2g_projected_to_reachable_soc": v2g_proj["safe"] and v2g_proj["action"] == "project" and v2g_proj["approved_power_kw"] >= v2g_proj["min_safe_power_kw"],
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "autonomous-mobility-space-v2x-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(sig_ok["native_invoked"]),
        "execution_backend": sig_ok["execution_backend"],
    }


__all__ = [
    "AutonomousMobilitySpaceV2xAndV2gSupervisor",
    "CONFLICTING_SIGNAL_PHASE_MATRIX",
    "MOB_VERDICT_NAMES",
    "PHASE_NAME_TO_BIT",
    "V2G_VERDICT_NAMES",
    "encode_signal_phases_mask",
    "evaluate_autonomous_mobility_space_v2x_calibration",
    "verify_autonomous_fleet_triad_witness",
]
