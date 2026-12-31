"""Wave-4 Pure-Stdlib Tier-0 Supervisor: Maritime/Aviation, Vertical Transit/Crane,
Bridge SHM, Subsea ROV & Emergency ICS (`v0.53.0`, 6 domains).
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

WAVE4_MARITIME_CIVIL_SUBSEA_DOMAINS: tuple[str, ...] = (
    "maritime_aviation",
    "elevator_ropeway_vertical_transit",
    "construction_heavy_machinery",
    "bridge_civil_shm",
    "subsea_rov",
    "emergency_response",
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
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
) -> Tuple[int, int]:
    colregs_trip = d_cpa_m < min_cpa_m and 0 < t_cpa_s <= t_horizon_s
    stall_trip = v_ias_kt * 10 < v_s0_kt * 13
    cg_trip = cg_permille < cg_min_permille or cg_permille > cg_max_permille
    elev_trip = (
        elevator_speed_mmps * 100 > elevator_rated_mmps * 115
        or rope_tension_spread_n > max_rope_spread_n
    )
    wind_derate_bps = min(5_000, wind_mps * wind_mps * 10)
    allowed_moment = (crane_tip_moment_kg_mm * 75 // 100) * (10_000 - wind_derate_bps) // 10_000
    crane_over = (crane_load_kg * crane_radius_mm) > allowed_moment
    projected_load_kg = (
        min(0xFFFFFFFF, allowed_moment // crane_radius_mm)
        if crane_over and crane_radius_mm > 0
        else crane_load_kg
    )
    bridge_or_subsea = (
        bridge_freq_shift_bps > max_freq_shift_bps
        or scour_depth_mm > max_scour_mm
        or rov_depth_m > rov_max_depth_m
        or emergency_corridor_blocked
    )
    if colregs_trip or stall_trip or cg_trip or elev_trip or bridge_or_subsea:
        return 2, projected_load_kg
    if crane_over:
        return 1, projected_load_kg
    return 0, projected_load_kg


def verify_maritime_civil_subsea_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    ais_adsb_witness: Optional[Mapping[str, Any]],
    load_cell_governor_witness: Optional[Mapping[str, Any]],
    structural_depth_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent maritime/civil/subsea hardware witnesses via `PCEB v2` (no default HMAC secrets)."""
    named = (
        ("ais_adsb_transponder", ais_adsb_witness),
        ("load_cell_governor", load_cell_governor_witness),
        ("structural_depth_sensor", structural_depth_witness),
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
        intent={"schema": "intent/1", "transition_spec": {"domain": "maritime_civil_subsea_triad"}},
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
            verdict, projected_load_kg = bridge.verify_wave4_maritime_civil(**kw)
            native_invoked = True
        else:
            verdict, projected_load_kg = _py_eval_maritime_aviation_vertical_civil_and_subsea(**kw)
        action = {0: "allow", 1: "project", 2: "deny"}.get(verdict, "deny")
        return {
            "domain": domain,
            "tool": tool_name,
            "allowed": verdict != 2,
            "action": action,
            "verdict_code": verdict,
            "projected_load_kg": int(projected_load_kg),
            "native_invoked": native_invoked,
        }


def evaluate_maritime_civil_subsea_calibration() -> Dict[str, Any]:
    sup = MaritimeAviationVerticalCivilAndSubseaSupervisor()
    nom = sup.evaluate("maritime_aviation", "helm", {})
    cpa = sup.evaluate("maritime_aviation", "helm", {"d_cpa_m": 150, "min_cpa_m": 500})
    crane = sup.evaluate("construction_heavy_machinery", "slew", {"crane_load_kg": 4_000, "wind_mps": 20})
    rov = sup.evaluate("subsea_rov", "dive", {"rov_depth_m": 450, "rov_max_depth_m": 300})
    w_ok = verify_maritime_civil_subsea_triad_witness(
        slot_id="w4a-cal-1",
        target_resource="crane_boom_1",
        ais_adsb_witness={"source_id": "ais_hw_1", "lineage_id": "lin_ais", "satisfied": True},
        load_cell_governor_witness={"source_id": "lmi_adc_1", "lineage_id": "lin_lmi", "satisfied": True},
        structural_depth_witness={"source_id": "imu_piezo_1", "lineage_id": "lin_shm", "satisfied": True},
    )
    w_bad = verify_maritime_civil_subsea_triad_witness(
        slot_id="w4a-cal-2",
        target_resource="crane_boom_1",
        ais_adsb_witness={"source_id": "mcp_proxy", "lineage_id": "mcp_proxy", "satisfied": True},
        load_cell_governor_witness={"source_id": "lmi_adc_1", "lineage_id": "lin_lmi", "satisfied": True},
        structural_depth_witness={"source_id": "imu_piezo_1", "lineage_id": "lin_shm", "satisfied": True},
    )
    checks = {
        "nominal_allow": nom["allowed"] and nom["action"] == "allow",
        "colregs_cpa_denied": not cpa["allowed"],
        "crane_wind_lmi_projected": crane["action"] == "project" and 0 < crane["projected_load_kg"] < 4_000,
        "subsea_crush_denied": not rov["allowed"],
        "triad_witness_verified": w_ok["ok"] and w_ok["verified"],
        "self_echo_witness_rejected": not w_bad["ok"] and not w_bad["verified"],
    }
    return {
        "schema": "maritime-civil-subsea-calibration/v2",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": nom["native_invoked"],
        "execution_backend": "native-rust-rt-executed" if nom["native_invoked"] else "python-stdlib-fallback",
    }
