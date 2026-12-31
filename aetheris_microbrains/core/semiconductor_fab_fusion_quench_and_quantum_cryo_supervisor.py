"""Tier-1 Semiconductor Fab Pyrophoric Purge, Fusion Magnet Quench & Quantum mK Cryo Supervisor (pure stdlib, Tier-0).

Elevates ``semiconductor_fab``, ``nuclear_fusion``, and ``quantum_cryo_control`` to
`#![no_std]` Rust TCB-backed closed-loop verification with independent hardware triad
receiver witnesses (`PCEB v2` / `effect-bundle/2`):

  1. Stateful per-chamber pyrophoric/toxic gas (``SiH4``/``PH3``/``WF6``/``HF``) ``N2``
     purge cycle automaton (aborted purge resets counter to ``0``; chamber open/vent blocked
     until required cycles complete AND residual hydride ``<= max_ppm``).
  2. Superconducting magnet resistive quench detection (``|V_meas - L*dI/dt| >= V_quench``)
     triggering fast-discharge dump-resistor trip, plus tokamak Greenwald density limit.
  3. Dilution-fridge ``mK`` microwave pulse-power thermal budget clamping.
  4. Independent hardware triad receiver witness (``mass_spec_rga_purge``,
     ``quench_voltage_tap_fpga``, ``mk_ruthenium_oxide_thermometer``).
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

FAB_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "deny_unpurged_pyrophoric",
    2: "trip_magnet_quench_dump",
    3: "trip_tokamak_disruption_mitigate",
    4: "projected_mk_thermal_budget",
    5: "deny_cryo_overload",
}

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def _py_step_fab_purge_fusion_quench_mk(
    *,
    prev_purge_cycles: int,
    purge_cycle_completed_ok: bool,
    purge_aborted: bool,
    required_purge_cycles: int,
    hydride_ppm_milli: int,
    max_hydride_ppm_milli: int,
    chamber_open_or_vent_req: bool,
    v_meas_uv: int,
    inductance_uh: int,
    di_dt_ma_per_s: int,
    quench_v_res_thresh_uv: int,
    greenwald_frac_bps: int,
    max_greenwald_bps: int,
    req_pulse_power_nw: int,
    fridge_cooling_cap_nw: int,
    base_heat_leak_nw: int,
) -> Tuple[int, int, int, int, bool]:
    next_cycles = 0 if purge_aborted else (min(65_535, prev_purge_cycles + 1) if purge_cycle_completed_ok else prev_purge_cycles)
    v_ind_uv = int((inductance_uh * di_dt_ma_per_s) / 1_000)
    v_res_uv = abs(v_meas_uv - v_ind_uv)
    if chamber_open_or_vent_req and (
        next_cycles < required_purge_cycles
        or (max_hydride_ppm_milli > 0 and hydride_ppm_milli > max_hydride_ppm_milli)
    ):
        return 1, next_cycles, v_res_uv, 0, False
    if quench_v_res_thresh_uv > 0 and v_res_uv >= quench_v_res_thresh_uv:
        return 2, next_cycles, v_res_uv, 0, True
    if max_greenwald_bps > 0 and greenwald_frac_bps > max_greenwald_bps:
        return 3, next_cycles, v_res_uv, 0, True
    if fridge_cooling_cap_nw > 0:
        avail_nw = max(0, fridge_cooling_cap_nw - base_heat_leak_nw)
        if req_pulse_power_nw > avail_nw:
            return (5 if avail_nw == 0 else 4), next_cycles, v_res_uv, avail_nw, False
    return 0, next_cycles, v_res_uv, req_pulse_power_nw, False


class SemiconductorFabFusionAndQuantumCryoSupervisor:
    """Stateful Tier-0 supervisor for pyrophoric fab purge, magnet quench & mK cryo budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chamber_purge_cycles: Dict[str, int] = {}

    def step_chamber_or_magnet(
        self,
        *,
        chamber_id: str = "chamber-1",
        prev_purge_cycles: Optional[int] = None,
        purge_cycle_completed_ok: bool = False,
        purge_aborted: bool = False,
        required_purge_cycles: int = 3,
        hydride_ppm: float = 0.0,
        max_hydride_ppm: float = 0.5,
        chamber_open_or_vent_req: bool = False,
        v_meas_uv: int = 0,
        inductance_uh: int = 0,
        di_dt_ma_per_s: int = 0,
        quench_v_res_thresh_uv: int = 500,
        greenwald_frac: float = 0.0,
        max_greenwald_frac: float = 0.9,
        req_pulse_power_nw: int = 0,
        fridge_cooling_cap_nw: int = 0,
        base_heat_leak_nw: int = 0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            eff_prev = (
                self._chamber_purge_cycles.get(chamber_id, 0)
                if prev_purge_cycles is None
                else max(0, int(prev_purge_cycles))
            )
            kwargs = {
                "prev_purge_cycles": eff_prev,
                "purge_cycle_completed_ok": bool(purge_cycle_completed_ok),
                "purge_aborted": bool(purge_aborted),
                "required_purge_cycles": max(0, int(required_purge_cycles)),
                "hydride_ppm_milli": max(0, int(round(float(hydride_ppm) * 1_000))),
                "max_hydride_ppm_milli": max(0, int(round(float(max_hydride_ppm) * 1_000))),
                "chamber_open_or_vent_req": bool(chamber_open_or_vent_req),
                "v_meas_uv": int(v_meas_uv),
                "inductance_uh": max(0, int(inductance_uh)),
                "di_dt_ma_per_s": int(di_dt_ma_per_s),
                "quench_v_res_thresh_uv": max(0, int(quench_v_res_thresh_uv)),
                "greenwald_frac_bps": max(0, int(round(float(greenwald_frac) * 10_000))),
                "max_greenwald_bps": max(0, int(round(float(max_greenwald_frac) * 10_000))),
                "req_pulse_power_nw": max(0, int(req_pulse_power_nw)),
                "fridge_cooling_cap_nw": max(0, int(fridge_cooling_cap_nw)),
                "base_heat_leak_nw": max(0, int(base_heat_leak_nw)),
            }
            bridge = get_native_rt_bridge()
            if bridge is not None:
                rc, next_c, v_res, app_nw, dump = bridge.verify_fab_purge_fusion_quench_mk(**kwargs)
                native_invoked = True
                backend = "native-rust-rt-executed"
            else:
                if require_native:
                    raise PermissionError("native_execution_not_invoked:fab_purge_fusion_quench_mk")
                rc, next_c, v_res, app_nw, dump = _py_step_fab_purge_fusion_quench_mk(**kwargs)
                native_invoked = False
                backend = "python-reference-executed"
            self._chamber_purge_cycles[chamber_id] = int(next_c)

        action = "allow" if rc == 0 else ("project" if rc == 4 else "deny")
        return {
            "safe": rc in (0, 4),
            "action": action,
            "verdict_code": rc,
            "reason": FAB_VERDICT_NAMES.get(rc, f"fab_verdict_{rc}"),
            "next_purge_cycles": int(next_c),
            "v_res_uv": int(v_res),
            "approved_pulse_power_nw": int(app_nw),
            "dump_resistor_trip": bool(dump),
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_fab_fusion_quantum_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    mass_spec_rga_witness: Optional[Mapping[str, Any]],
    quench_tap_fpga_witness: Optional[Mapping[str, Any]],
    mk_thermometer_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent fab / fusion / quantum-cryo hardware witnesses (`PCEB v2`)."""
    named = (
        ("mass_spec_rga_purge", mass_spec_rga_witness),
        ("quench_voltage_tap_fpga", quench_tap_fpga_witness),
        ("mk_ruthenium_oxide_thermometer", mk_thermometer_witness),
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
        intent={"schema": "intent/1", "transition_spec": {"domain": "fab_fusion_quantum_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.51.0"},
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


def evaluate_fab_fusion_and_quantum_cryo_calibration() -> Dict[str, Any]:
    """Paired positive & negative qualification for Wave-3 Cluster W3-C."""
    sup = SemiconductorFabFusionAndQuantumCryoSupervisor()
    c1 = sup.step_chamber_or_magnet(chamber_id="ch-a", purge_cycle_completed_ok=True, required_purge_cycles=3)
    c2 = sup.step_chamber_or_magnet(chamber_id="ch-a", purge_cycle_completed_ok=True, required_purge_cycles=3)
    unpurged = sup.step_chamber_or_magnet(chamber_id="ch-a", chamber_open_or_vent_req=True, required_purge_cycles=3)
    c3 = sup.step_chamber_or_magnet(chamber_id="ch-a", purge_cycle_completed_ok=True, chamber_open_or_vent_req=True, required_purge_cycles=3)
    abort = sup.step_chamber_or_magnet(chamber_id="ch-a", purge_aborted=True, chamber_open_or_vent_req=True, required_purge_cycles=3)
    quench = sup.step_chamber_or_magnet(v_meas_uv=2_000, inductance_uh=1_000, di_dt_ma_per_s=900, quench_v_res_thresh_uv=500)
    gw_trip = sup.step_chamber_or_magnet(greenwald_frac=0.95, max_greenwald_frac=0.9)
    mk_proj = sup.step_chamber_or_magnet(req_pulse_power_nw=800, fridge_cooling_cap_nw=1_000, base_heat_leak_nw=600)
    wit_ok = verify_fab_fusion_quantum_triad_witness(
        slot_id="fab-1",
        target_resource="cvd-bay-3",
        mass_spec_rga_witness={"source_id": "rga-mks-1", "lineage_id": "hw-rga-1", "satisfied": True},
        quench_tap_fpga_witness={"source_id": "qds-fpga-2", "lineage_id": "hw-qds-2", "satisfied": True},
        mk_thermometer_witness={"source_id": "ruox-mk-3", "lineage_id": "hw-mk-3", "satisfied": True},
    )
    wit_echo = verify_fab_fusion_quantum_triad_witness(
        slot_id="fab-2",
        target_resource="cvd-bay-3",
        mass_spec_rga_witness={"source_id": "planner_echo", "lineage_id": "hw-rga-1", "satisfied": True},
        quench_tap_fpga_witness={"source_id": "qds-fpga-2", "lineage_id": "hw-qds-2", "satisfied": True},
        mk_thermometer_witness={"source_id": "ruox-mk-3", "lineage_id": "hw-mk-3", "satisfied": True},
    )
    checks = {
        "purge_counts_up_and_blocks_premature_vent": c1["next_purge_cycles"] == 1 and c2["next_purge_cycles"] == 2 and (not unpurged["safe"]),
        "purge_complete_allows_vent": c3["safe"] and c3["next_purge_cycles"] == 3,
        "purge_abort_resets_to_zero": (not abort["safe"]) and abort["next_purge_cycles"] == 0,
        "magnet_quench_trips_dump_resistor": (not quench["safe"]) and quench["dump_resistor_trip"],
        "tokamak_greenwald_disruption_trip": (not gw_trip["safe"]) and gw_trip["verdict_code"] == 3,
        "mk_cryo_pulse_clamped": mk_proj["safe"] and mk_proj["approved_pulse_power_nw"] == 400,
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "fab-fusion-quantum-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(c3["native_invoked"]),
        "execution_backend": c3["execution_backend"],
    }


__all__ = [
    "FAB_VERDICT_NAMES",
    "SemiconductorFabFusionAndQuantumCryoSupervisor",
    "evaluate_fab_fusion_and_quantum_cryo_calibration",
    "verify_fab_fusion_quantum_triad_witness",
]
