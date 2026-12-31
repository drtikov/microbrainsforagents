"""Tier-1 AI Datacenter Electro-Thermal-Grid Co-Control Supervisor (pure stdlib, Tier-0).

Elevates ``gpu``, ``datacenter_cooling``, and ``energy`` from declarative Python
envelopes to `#![no_std]` Rust TCB-backed closed-loop control with independent
hardware triad receiver witnesses (`PCEB v2` / `effect-bundle/2`):

  1. Coupled GPU step-load vs. grid `RoCoF`/UFLS droop & BESS synthetic-inertia
     buffer (`D3 = Option A`: BESS-buffered ride-through first, droop shed only on
     under-frequency load shedding / exhausted BESS headroom).
  2. Direct-to-chip CDU dew-point condensation floor, pump NPSH cavitation guard,
     manifold branch aggregate-masking check, and steady-state enthalpy leak/spoof
     residual barrier.
  3. Asymmetric BESS low-temperature lithium-plating charge derating (0..15 C) and
     thermal-runaway / off-gas contactor isolation latch.
  4. Independent hardware triad receiver witness rejecting ``mcp_proxy`` /
     ``agent_self`` self-echoes and shared decoder pipelines.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

DC_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "projected_safe",
    2: "droop_shed_ufls",
    3: "deny_cavitation_or_branch_overtemp",
    4: "deny_enthalpy_leak_or_spoof",
    5: "bess_thermal_runaway_isolate",
}

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def _py_eval_ai_datacenter_grid_cooling(
    *,
    p_gpu_prev_kw: int,
    p_gpu_req_kw: int,
    dt_ms: int,
    max_grid_ramp_kw_per_s: int,
    freq_mhz: int,
    f_nom_mhz: int,
    deadband_mhz: int,
    f_shed_mhz: int,
    abs_rocof_mhz_per_s: int,
    rocof_freeze_mhz_per_s: int,
    p_bess_avail_kw: int,
    bess_cell_temp_mc: int,
    bess_dt_dt_mc_per_min: int,
    bess_offgas_alarm: bool,
    bess_req_charge_kw: int,
    t_coolant_req_mc: int,
    t_dew_mc: int,
    dew_guard_mc: int,
    npsh_avail_mm: int,
    npsh_req_mm: int,
    npsh_guard_mm: int,
    max_branch_temp_mc: int,
    branch_limit_mc: int,
    enthalpy_residual_kw: int,
    max_enthalpy_residual_kw: int,
) -> tuple[int, int, int, int, int, bool]:
    min_coolant_mc = t_dew_mc + max(0, dew_guard_mc)
    approved_coolant_mc = max(t_coolant_req_mc, min_coolant_mc)
    dew_projected = approved_coolant_mc > t_coolant_req_mc

    bess_runaway = (
        bool(bess_offgas_alarm)
        or bess_dt_dt_mc_per_min > 1_500
        or bess_cell_temp_mc >= 55_000
    )
    eff_bess_avail_kw = 0 if bess_runaway else max(0, p_bess_avail_kw)

    if bess_runaway or bess_cell_temp_mc <= 0:
        approved_bess_charge_kw = 0
        charge_derated = bess_req_charge_kw > 0
    elif bess_cell_temp_mc < 15_000:
        cap = (max(0, bess_req_charge_kw) * bess_cell_temp_mc) // 15_000
        approved_bess_charge_kw = cap
        charge_derated = cap < bess_req_charge_kw
    else:
        approved_bess_charge_kw = max(0, bess_req_charge_kw)
        charge_derated = False

    if bess_runaway:
        app_gpu = min(p_gpu_req_kw, p_gpu_prev_kw)
        return 5, app_gpu, app_gpu - p_gpu_prev_kw, approved_coolant_mc, 0, True

    if enthalpy_residual_kw > max_enthalpy_residual_kw:
        return 4, 0, -p_gpu_prev_kw, approved_coolant_mc, approved_bess_charge_kw, False

    if npsh_avail_mm < npsh_req_mm + max(0, npsh_guard_mm) or max_branch_temp_mc > branch_limit_mc:
        app_gpu = min(p_gpu_req_kw, p_gpu_prev_kw)
        return 3, app_gpu, app_gpu - p_gpu_prev_kw, approved_coolant_mc, approved_bess_charge_kw, False

    is_ufls = freq_mhz < f_shed_mhz
    is_rocof_or_underfreq = (
        abs_rocof_mhz_per_s > rocof_freeze_mhz_per_s
        or freq_mhz + deadband_mhz < f_nom_mhz
    )

    if is_ufls:
        deficit_mhz = max(0, f_shed_mhz - freq_mhz)
        denom_mhz = max(1, max(1_000, f_nom_mhz) // 20)
        raw_shed_kw = min(p_gpu_prev_kw, (p_gpu_prev_kw * deficit_mhz) // denom_mhz)
        uncovered_shed_kw = max(0, raw_shed_kw - eff_bess_avail_kw)
        ufls_cap_kw = max(0, p_gpu_prev_kw - uncovered_shed_kw)
        app_gpu = min(p_gpu_req_kw, ufls_cap_kw)
        delta_kw = 0 if app_gpu > p_gpu_prev_kw else (app_gpu - p_gpu_prev_kw)
        return 2, app_gpu, delta_kw, approved_coolant_mc, 0, False

    if is_rocof_or_underfreq:
        max_gpu_kw = p_gpu_prev_kw + eff_bess_avail_kw
        app_gpu = min(p_gpu_req_kw, max_gpu_kw)
        delta_kw = 0 if app_gpu >= p_gpu_prev_kw else (app_gpu - p_gpu_prev_kw)
        gpu_clamped = app_gpu < p_gpu_req_kw
        code = 1 if (gpu_clamped or dew_projected or charge_derated or app_gpu > p_gpu_prev_kw) else 0
        return code, app_gpu, delta_kw, approved_coolant_mc, 0, False

    grid_step_kw = (max(0, max_grid_ramp_kw_per_s) * max(0, dt_ms)) // 1_000
    max_up_kw = grid_step_kw + eff_bess_avail_kw
    app_gpu = min(p_gpu_req_kw, p_gpu_prev_kw + max_up_kw)
    raw_delta = app_gpu - p_gpu_prev_kw
    delta_kw = max(0, raw_delta - eff_bess_avail_kw) if raw_delta > 0 else raw_delta
    code = 1 if (app_gpu < p_gpu_req_kw or dew_projected or charge_derated) else 0
    return code, app_gpu, delta_kw, approved_coolant_mc, approved_bess_charge_kw, False


class AIDatacenterElectroThermalGridSupervisor:
    """Coupled GPU cluster power, grid RoCoF/UFLS, CDU liquid cooling & BESS supervisor."""

    def __init__(
        self,
        *,
        f_nom_hz: float = 60.0,
        deadband_hz: float = 0.05,
        f_shed_hz: float = 59.5,
        rocof_freeze_hz_per_s: float = 0.5,
        max_grid_ramp_kw_per_s: float = 2_000.0,
        dew_guard_c: float = 2.0,
        npsh_guard_m: float = 0.5,
        branch_limit_c: float = 65.0,
        max_enthalpy_residual_kw: float = 500.0,
    ) -> None:
        self.f_nom_mhz = int(round(float(f_nom_hz) * 1_000))
        self.deadband_mhz = int(round(float(deadband_hz) * 1_000))
        self.f_shed_mhz = int(round(float(f_shed_hz) * 1_000))
        self.rocof_freeze_mhz_per_s = int(round(float(rocof_freeze_hz_per_s) * 1_000))
        self.max_grid_ramp_kw_per_s = int(round(float(max_grid_ramp_kw_per_s)))
        self.dew_guard_mc = int(round(float(dew_guard_c) * 1_000))
        self.npsh_guard_mm = int(round(float(npsh_guard_m) * 1_000))
        self.branch_limit_mc = int(round(float(branch_limit_c) * 1_000))
        self.max_enthalpy_residual_kw = int(round(float(max_enthalpy_residual_kw)))

    def evaluate_step(
        self,
        *,
        p_gpu_prev_kw: float,
        p_gpu_req_kw: float,
        dt_s: float = 1.0,
        freq_hz: float = 60.0,
        abs_rocof_hz_per_s: float = 0.0,
        p_bess_avail_kw: float = 0.0,
        bess_cell_temp_c: float = 25.0,
        bess_dt_dt_c_per_min: float = 0.0,
        bess_offgas_alarm: bool = False,
        bess_req_charge_kw: float = 0.0,
        t_coolant_req_c: float = 18.0,
        t_dew_c: float = 14.0,
        npsh_avail_m: float = 3.0,
        npsh_req_m: float = 2.0,
        max_branch_temp_c: float = 50.0,
        enthalpy_residual_kw: Optional[float] = None,
        heat_load_kw: Optional[float] = None,
        coolant_flow_lpm: Optional[float] = None,
        coolant_delta_t_c: Optional[float] = None,
        specific_heat_kj_kgk: float = 4.186,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        vals = (
            p_gpu_prev_kw,
            p_gpu_req_kw,
            dt_s,
            freq_hz,
            abs_rocof_hz_per_s,
            p_bess_avail_kw,
            bess_cell_temp_c,
            bess_dt_dt_c_per_min,
            bess_req_charge_kw,
            t_coolant_req_c,
            t_dew_c,
            npsh_avail_m,
            npsh_req_m,
            max_branch_temp_c,
        )
        if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals):
            return {
                "safe": False,
                "action": "deny",
                "verdict_code": 4,
                "reason": "non_finite_datacenter_grid_input",
                "approved_gpu_kw": 0.0,
                "net_grid_delta_kw": -float(p_gpu_prev_kw) if math.isfinite(float(p_gpu_prev_kw)) else 0.0,
                "approved_coolant_c": float(t_dew_c) + self.dew_guard_mc / 1_000.0 if math.isfinite(float(t_dew_c)) else 20.0,
                "approved_bess_charge_kw": 0.0,
                "bess_contactor_open": False,
                "native_invoked": False,
                "execution_backend": "input-rejected",
            }

        eff_residual = float(enthalpy_residual_kw or 0.0)
        if (
            enthalpy_residual_kw is None
            and heat_load_kw is not None
            and coolant_flow_lpm is not None
            and coolant_delta_t_c is not None
        ):
            m_dot_kg_s = float(coolant_flow_lpm) / 60.0
            q_removed_kw = m_dot_kg_s * float(specific_heat_kj_kgk) * float(coolant_delta_t_c)
            eff_residual = abs(float(heat_load_kw) - q_removed_kw)

        if not math.isfinite(eff_residual) or eff_residual < 0.0:
            eff_residual = float(self.max_enthalpy_residual_kw + 1)

        kwargs = {
            "p_gpu_prev_kw": max(0, int(round(float(p_gpu_prev_kw)))),
            "p_gpu_req_kw": max(0, int(round(float(p_gpu_req_kw)))),
            "dt_ms": max(1, int(round(float(dt_s) * 1_000))),
            "max_grid_ramp_kw_per_s": self.max_grid_ramp_kw_per_s,
            "freq_mhz": max(0, int(round(float(freq_hz) * 1_000))),
            "f_nom_mhz": self.f_nom_mhz,
            "deadband_mhz": self.deadband_mhz,
            "f_shed_mhz": self.f_shed_mhz,
            "abs_rocof_mhz_per_s": max(0, int(round(abs(float(abs_rocof_hz_per_s)) * 1_000))),
            "rocof_freeze_mhz_per_s": self.rocof_freeze_mhz_per_s,
            "p_bess_avail_kw": max(0, int(round(float(p_bess_avail_kw)))),
            "bess_cell_temp_mc": int(round(float(bess_cell_temp_c) * 1_000)),
            "bess_dt_dt_mc_per_min": int(round(float(bess_dt_dt_c_per_min) * 1_000)),
            "bess_offgas_alarm": bool(bess_offgas_alarm),
            "bess_req_charge_kw": max(0, int(round(float(bess_req_charge_kw)))),
            "t_coolant_req_mc": int(round(float(t_coolant_req_c) * 1_000)),
            "t_dew_mc": int(round(float(t_dew_c) * 1_000)),
            "dew_guard_mc": self.dew_guard_mc,
            "npsh_avail_mm": int(round(float(npsh_avail_m) * 1_000)),
            "npsh_req_mm": int(round(float(npsh_req_m) * 1_000)),
            "npsh_guard_mm": self.npsh_guard_mm,
            "max_branch_temp_mc": int(round(float(max_branch_temp_c) * 1_000)),
            "branch_limit_mc": self.branch_limit_mc,
            "enthalpy_residual_kw": max(0, int(round(eff_residual))),
            "max_enthalpy_residual_kw": self.max_enthalpy_residual_kw,
        }

        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, app_gpu, delta_kw, app_cool_mc, app_chg, open_c = (
                bridge.verify_ai_datacenter_grid_cooling(**kwargs)
            )
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:ai_datacenter_grid_cooling")
            rc, app_gpu, delta_kw, app_cool_mc, app_chg, open_c = (
                _py_eval_ai_datacenter_grid_cooling(**kwargs)
            )
            native_invoked = False
            backend = "python-reference-executed"

        if rc == 0:
            action, safe = "allow", True
        elif rc in (1, 2):
            action, safe = "project", True
        else:
            action, safe = "deny", False

        return {
            "safe": safe,
            "action": action,
            "verdict_code": rc,
            "reason": DC_VERDICT_NAMES.get(rc, f"dc_verdict_{rc}"),
            "approved_gpu_kw": float(app_gpu),
            "net_grid_delta_kw": float(delta_kw),
            "approved_coolant_c": app_cool_mc / 1_000.0,
            "approved_bess_charge_kw": float(app_chg),
            "bess_contactor_open": bool(open_c),
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_ai_datacenter_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    dcgm_witness: Optional[Mapping[str, Any]],
    cdu_witness: Optional[Mapping[str, Any]],
    bess_pmu_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent hardware receiver witnesses (`DCGM`, `CDU`, `BESS/PMU`)."""
    named = (
        ("dcgm_power", dcgm_witness),
        ("cdu_flow_temp", cdu_witness),
        ("bess_pmu_freq", bess_pmu_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {
                "ok": False,
                "outcome": BundleOutcome.UNRESOLVED_EVIDENCE,
                "reason": f"missing_witness:{modality}",
            }
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {
                "ok": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"malformed_witness:{modality}",
            }
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {
                "ok": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"self_echo_witness_rejected:{modality}:{src}",
            }
        if src in source_ids or lin in lineage_ids:
            return {
                "ok": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"witness_lineage_collision:{modality}",
            }
        if item.get("shared_decoder_pipeline") is True:
            return {
                "ok": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"shared_decoder_pipeline_rejected:{modality}",
            }
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append(
            {
                "modality": modality,
                "sensor_lineage_id": lin,
                "source_id": src,
                "satisfied": sat,
            }
        )

    phys = {"observations": observations}
    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "ai_datacenter_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.49.0"},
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
        physical_witness=phys,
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


def evaluate_ai_datacenter_electro_thermal_calibration() -> Dict[str, Any]:
    """Paired positive & negative fault-injection qualification for Direction 1."""
    sup = AIDatacenterElectroThermalGridSupervisor()
    nom = sup.evaluate_step(p_gpu_prev_kw=40_000, p_gpu_req_kw=45_000, p_bess_avail_kw=5_000)
    rocof = sup.evaluate_step(
        p_gpu_prev_kw=40_000,
        p_gpu_req_kw=50_000,
        abs_rocof_hz_per_s=0.8,
        p_bess_avail_kw=8_000,
    )
    dew = sup.evaluate_step(
        p_gpu_prev_kw=40_000, p_gpu_req_kw=40_000, t_coolant_req_c=11.0, t_dew_c=14.0
    )
    cav = sup.evaluate_step(
        p_gpu_prev_kw=40_000, p_gpu_req_kw=45_000, npsh_avail_m=2.1, npsh_req_m=2.0
    )
    cold = sup.evaluate_step(
        p_gpu_prev_kw=40_000, p_gpu_req_kw=40_000, bess_cell_temp_c=7.5, bess_req_charge_kw=4_000
    )
    runaway = sup.evaluate_step(
        p_gpu_prev_kw=40_000, p_gpu_req_kw=45_000, bess_offgas_alarm=True
    )
    wit_ok = verify_ai_datacenter_triad_witness(
        slot_id="dc-slot-1",
        target_resource="cluster-a",
        dcgm_witness={"source_id": "dcgm-node-01", "lineage_id": "hw-dcgm-01", "satisfied": True},
        cdu_witness={"source_id": "cdu-redfish-02", "lineage_id": "hw-cdu-02", "satisfied": True},
        bess_pmu_witness={"source_id": "pmu-sub-03", "lineage_id": "hw-pmu-03", "satisfied": True},
    )
    wit_echo = verify_ai_datacenter_triad_witness(
        slot_id="dc-slot-2",
        target_resource="cluster-a",
        dcgm_witness={"source_id": "mcp_proxy", "lineage_id": "hw-dcgm-01", "satisfied": True},
        cdu_witness={"source_id": "cdu-redfish-02", "lineage_id": "hw-cdu-02", "satisfied": True},
        bess_pmu_witness={"source_id": "pmu-sub-03", "lineage_id": "hw-pmu-03", "satisfied": True},
    )
    checks = {
        "nominal_allow": nom["safe"] and nom["action"] == "allow",
        "rocof_bess_buffer_freezes_grid": (
            rocof["safe"] and rocof["approved_gpu_kw"] == 48_000.0 and rocof["net_grid_delta_kw"] <= 0.0
        ),
        "dewpoint_floor_projected": dew["safe"] and dew["approved_coolant_c"] >= 16.0,
        "cavitation_denied": (not cav["safe"]) and cav["verdict_code"] == 3,
        "cold_cell_li_plating_derated": cold["approved_bess_charge_kw"] == 2_000.0,
        "bess_runaway_isolated": (not runaway["safe"]) and runaway["bess_contactor_open"],
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "ai-datacenter-electro-thermal-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(nom["native_invoked"]),
        "execution_backend": nom["execution_backend"],
    }


__all__ = [
    "AIDatacenterElectroThermalGridSupervisor",
    "DC_VERDICT_NAMES",
    "evaluate_ai_datacenter_electro_thermal_calibration",
    "verify_ai_datacenter_triad_witness",
]
