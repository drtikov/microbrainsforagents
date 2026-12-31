"""Wave-4 Pure-Stdlib Tier-0 Supervisor: Maritime/Aviation, Vertical Transit/Crane,
Bridge SHM, Subsea ROV & Emergency ICS (`v0.52.0`, 6 domains).
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any, Dict, Mapping, Optional

from .native_rt_bridge import get_native_rt_bridge

WAVE4_MARITIME_CIVIL_SUBSEA_DOMAINS: tuple[str, ...] = (
    "maritime_aviation",
    "elevator_ropeway_vertical_transit",
    "construction_heavy_machinery",
    "bridge_civil_shm",
    "subsea_rov",
    "emergency_response",
)


def _py_eval_maritime_aviation_vertical_civil_and_subsea(
    *,
    d_cpa_m: int = 2_000,
    min_cpa_m: int = 500,
    t_cpa_s: int = 60,
    t_horizon_s: int = 300,
    v_ias_kt: int = 150,
    v_s0_kt: int = 60,
    cg_permille: int = 250,
    cg_min_permille: int = 150,
    cg_max_permille: int = 350,
    elevator_speed_mmps: int = 1_000,
    elevator_rated_mmps: int = 1_000,
    rope_tension_spread_n: int = 0,
    max_rope_spread_n: int = 200,
    crane_load_kg: int = 500,
    crane_radius_mm: int = 5_000,
    crane_tip_moment_kg_mm: int = 20_000_000,
    wind_mps: int = 5,
    bridge_freq_shift_bps: int = 50,
    max_freq_shift_bps: int = 500,
    scour_depth_mm: int = 50,
    max_scour_mm: int = 500,
    rov_depth_m: int = 100,
    rov_max_depth_m: int = 300,
    emergency_corridor_blocked: bool = False,
) -> int:
    colregs_trip = d_cpa_m < min_cpa_m and 0 < t_cpa_s <= t_horizon_s
    stall_trip = v_ias_kt * 10 < v_s0_kt * 13
    cg_trip = cg_permille < cg_min_permille or cg_permille > cg_max_permille
    elev_trip = elevator_speed_mmps * 100 > elevator_rated_mmps * 115 or rope_tension_spread_n > max_rope_spread_n
    wind_derate_bps = min(5_000, wind_mps * wind_mps * 10)
    allowed_moment = (crane_tip_moment_kg_mm * 75 // 100) * (10_000 - wind_derate_bps) // 10_000
    crane_over = (crane_load_kg * crane_radius_mm) > allowed_moment
    bridge_or_subsea = (
        bridge_freq_shift_bps > max_freq_shift_bps
        or scour_depth_mm > max_scour_mm
        or rov_depth_m > rov_max_depth_m
        or emergency_corridor_blocked
    )
    if colregs_trip or stall_trip or cg_trip or elev_trip or bridge_or_subsea:
        return 2
    if crane_over:
        return 1
    return 0


def verify_maritime_civil_subsea_triad_witness(
    *,
    ais_adsb_digest: str,
    load_cell_governor_digest: str,
    self_echo_token: str = "",
    shared_secret: bytes = b"aetheris-w4-maritime-civil-triad",
) -> Dict[str, Any]:
    """Reject self-echo or missing hardware-witness digests for Wave-4A domains."""
    a = str(ais_adsb_digest or "").strip()
    b = str(load_cell_governor_digest or "").strip()
    echo = str(self_echo_token or "").strip()
    if not a or not b or a == b or (echo and (a == echo or b == echo)):
        return {"verified": False, "reason": "triad_witness_missing_or_self_echo"}
    sig = hmac.new(shared_secret, f"{a}:{b}".encode("utf-8"), hashlib.sha256).hexdigest()
    return {"verified": True, "witness_hmac": sig}


class MaritimeAviationVerticalCivilAndSubseaSupervisor:
    """Tier-0 supervisor for Maritime/Aviation, Vertical Transit/Crane, Bridge SHM, Subsea ROV & ICS."""

    def evaluate(self, domain: str, tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        kw = dict(
            d_cpa_m=int(args.get("d_cpa_m", 2_000)),
            min_cpa_m=int(args.get("min_cpa_m", 500)),
            t_cpa_s=int(args.get("t_cpa_s", 60)),
            t_horizon_s=int(args.get("t_horizon_s", 300)),
            v_ias_kt=int(args.get("v_ias_kt", 150)),
            v_s0_kt=int(args.get("v_s0_kt", 60)),
            cg_permille=int(args.get("cg_permille", 250)),
            cg_min_permille=int(args.get("cg_min_permille", 150)),
            cg_max_permille=int(args.get("cg_max_permille", 350)),
            elevator_speed_mmps=int(args.get("elevator_speed_mmps", 1_000)),
            elevator_rated_mmps=int(args.get("elevator_rated_mmps", 1_000)),
            rope_tension_spread_n=int(args.get("rope_tension_spread_n", 0)),
            max_rope_spread_n=int(args.get("max_rope_spread_n", 200)),
            crane_load_kg=int(args.get("crane_load_kg", 500)),
            crane_radius_mm=int(args.get("crane_radius_mm", 5_000)),
            crane_tip_moment_kg_mm=int(args.get("crane_tip_moment_kg_mm", 20_000_000)),
            wind_mps=int(args.get("wind_mps", 5)),
            bridge_freq_shift_bps=int(args.get("bridge_freq_shift_bps", 50)),
            max_freq_shift_bps=int(args.get("max_freq_shift_bps", 500)),
            scour_depth_mm=int(args.get("scour_depth_mm", 50)),
            max_scour_mm=int(args.get("max_scour_mm", 500)),
            rov_depth_m=int(args.get("rov_depth_m", 100)),
            rov_max_depth_m=int(args.get("rov_max_depth_m", 300)),
            emergency_corridor_blocked=bool(args.get("emergency_corridor_blocked", False)),
        )
        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None and hasattr(bridge, "verify_wave4_maritime_civil"):
            verdict = bridge.verify_wave4_maritime_civil(**kw)
            native_invoked = True
        else:
            verdict = _py_eval_maritime_aviation_vertical_civil_and_subsea(**kw)
        action = {0: "allow", 1: "project", 2: "deny"}.get(verdict, "deny")
        return {
            "domain": domain,
            "tool": tool_name,
            "allowed": verdict != 2,
            "action": action,
            "verdict_code": verdict,
            "native_invoked": native_invoked,
        }


def evaluate_maritime_civil_subsea_calibration() -> Dict[str, Any]:
    sup = MaritimeAviationVerticalCivilAndSubseaSupervisor()
    nom = sup.evaluate("maritime_aviation", "helm", {})
    cpa = sup.evaluate("maritime_aviation", "helm", {"d_cpa_m": 150, "min_cpa_m": 500})
    crane = sup.evaluate("construction_heavy_machinery", "slew", {"crane_load_kg": 4_000, "wind_mps": 20})
    rov = sup.evaluate("subsea_rov", "dive", {"rov_depth_m": 450, "rov_max_depth_m": 300})
    w_ok = verify_maritime_civil_subsea_triad_witness(ais_adsb_digest="ais-1", load_cell_governor_digest="lmi-1")
    w_bad = verify_maritime_civil_subsea_triad_witness(ais_adsb_digest="echo", load_cell_governor_digest="lmi-1", self_echo_token="echo")
    checks = {
        "nominal_allow": nom["allowed"] and nom["action"] == "allow",
        "colregs_cpa_denied": not cpa["allowed"],
        "crane_wind_lmi_projected": crane["action"] == "project",
        "subsea_crush_denied": not rov["allowed"],
        "triad_witness_verified": w_ok["verified"],
        "self_echo_witness_rejected": not w_bad["verified"],
    }
    return {
        "schema": "maritime-civil-subsea-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": nom["native_invoked"],
        "execution_backend": "native-rust-rt-executed" if nom["native_invoked"] else "python-stdlib-fallback",
    }
