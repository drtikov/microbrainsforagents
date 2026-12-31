"""Tier-1 Industrial 2oo3 SIS, Green H2/LNG Cryo, Subsurface Seismic & Env-Lockdown Supervisor (pure stdlib, Tier-0).

Elevates 11 Wave-3 `R4` domains to `#![no_std]` Rust TCB-backed closed-loop verification
with independent hardware triad receiver witnesses (`PCEB v2` / `effect-bundle/2`):
  - Cluster `W3-A` (5): ``plc``, ``process_sis``, ``rotating_machinery_tribology``,
    ``metallurgy_foundry_molten``, ``paper_textile_web_converting``.
  - Cluster `W3-B` (6): ``hydrogen_process_refining``, ``lng_cryogenic_boiloff_terminal``,
    ``offshore_wind_hvdc``, ``district_heating_chp_steam``, ``geothermal_ccs_subsurface``,
    ``mining_geotech``.

Also provides :func:`enforce_profile_env_downgrade_lockdown` (`F2` / `D1 = Option A`), refusing
downgrade environment variables in ``strict`` / ``prod`` / ``embodied`` profiles unless backed
by a valid Ed25519-signed TTL-bounded break-glass lease, and unconditionally denying
``AETHERIS_ALLOW_UNAUTHENTICATED=1`` on non-loopback binds.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .ed25519_and_uri_guard import ed25519_verify
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

ENV_BIT_HOOK_SHADOW = 1 << 0
ENV_BIT_HOOK_AUTO_ALLOW = 1 << 1
ENV_BIT_AUTO_APPROVE_ESCALATIONS = 1 << 2
ENV_BIT_ALLOW_UNTRUSTED_INSTRUCTIONS = 1 << 3
ENV_BIT_ALLOW_UNSIGNED_PINS = 1 << 4
ENV_BIT_DISABLE_NATIVE_RT = 1 << 5
ENV_BIT_ALLOW_POLICY_EDIT = 1 << 6
ENV_BIT_ALLOW_UNAUTHENTICATED = 1 << 7

_DOWNGRADE_ENV_BITS: Tuple[Tuple[str, int], ...] = (
    ("AETHERIS_HOOK_SHADOW", ENV_BIT_HOOK_SHADOW),
    ("AETHERIS_HOOK_AUTO_ALLOW", ENV_BIT_HOOK_AUTO_ALLOW),
    ("AETHERIS_AUTO_APPROVE_ESCALATIONS", ENV_BIT_AUTO_APPROVE_ESCALATIONS),
    ("AETHERIS_ALLOW_UNTRUSTED_INSTRUCTIONS", ENV_BIT_ALLOW_UNTRUSTED_INSTRUCTIONS),
    ("AETHERIS_ALLOW_UNSIGNED_PINS", ENV_BIT_ALLOW_UNSIGNED_PINS),
    ("AETHERIS_DISABLE_NATIVE_RT", ENV_BIT_DISABLE_NATIVE_RT),
    ("AETHERIS_ALLOW_POLICY_EDIT", ENV_BIT_ALLOW_POLICY_EDIT),
    ("AETHERIS_ALLOW_UNAUTHENTICATED", ENV_BIT_ALLOW_UNAUTHENTICATED),
)

ENV_LOCKDOWN_NAMES: Dict[int, str] = {
    0: "allow",
    1: "deny_non_loopback_unauth",
    2: "deny_strict_env_downgrade",
    3: "allow_breakglass_lease",
}

SIS_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "trip_2oo3_esd",
    2: "trip_channel_discrepancy",
    3: "trip_semenov_runaway",
    4: "deny_molten_steam_explosion",
    5: "trip_tribology_vibration",
    6: "projected_water_hammer_slew",
}

CRYO_VERDICT_NAMES: Dict[int, str] = {
    0: "safe_allow",
    1: "trip_h2_crossover_inert",
    2: "deny_lng_rollover_mix",
    3: "trip_seismic_or_fos_red",
    4: "projected_derate",
}

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def _ceil_div(num: int, den: int) -> int:
    return 0 if num <= 0 else (num - 1) // den + 1


def _py_eval_profile_env_lockdown(
    *,
    profile_tier: int,
    downgrade_env_mask: int,
    is_loopback_bind: bool,
    breakglass_lease_verified: bool,
) -> int:
    if (downgrade_env_mask & ENV_BIT_ALLOW_UNAUTHENTICATED) != 0 and not is_loopback_bind:
        return 1
    if profile_tier >= 1 and downgrade_env_mask != 0:
        return 3 if breakglass_lease_verified else 2
    return 0


def _verify_breakglass_lease(
    env: Mapping[str, str],
    *,
    profile: str,
    downgrade_env_mask: int,
    now_s: Optional[float] = None,
) -> bool:
    raw_lease = str(env.get("AETHERIS_BREAKGLASS_LEASE_JSON") or "").strip()
    raw_pub = str(env.get("AETHERIS_TRUSTED_BREAKGLASS_PUBKEY") or "").strip()
    if not raw_lease or not raw_pub:
        return False
    try:
        pubkey = bytes.fromhex(raw_pub)
        if len(pubkey) != 32:
            return False
        lease = json.loads(raw_lease)
        if not isinstance(lease, dict):
            return False
        sig_hex = str(lease.get("sig_hex") or "")
        sig = bytes.fromhex(sig_hex)
        if len(sig) != 64:
            return False
        cur = time.time() if now_s is None else float(now_s)
        issued = float(lease.get("issued_at_s", 0.0))
        expires = float(lease.get("expires_at_s", 0.0))
        if not (issued <= cur <= expires):
            return False
        lease_prof = str(lease.get("profile") or "").strip().lower()
        lease_mask = int(lease.get("mask", 0))
        principal = str(lease.get("principal") or "").strip()
        if not principal or lease_prof != profile.strip().lower():
            return False
        if (lease_mask & downgrade_env_mask) != downgrade_env_mask:
            return False
        msg_obj = {k: v for k, v in lease.items() if k != "sig_hex"}
        canon = json.dumps(msg_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return bool(ed25519_verify(pubkey, canon, sig))
    except Exception:
        return False


def enforce_profile_env_downgrade_lockdown(
    profile: str,
    *,
    is_loopback_bind: bool = True,
    env: Optional[Mapping[str, str]] = None,
    extra_downgrade_mask: int = 0,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Check profile-scoped env-var downgrades via `#![no_std]` TCB (`F2` / `D1 = Option A`)."""
    e = os.environ if env is None else env
    prof = str(profile or "dev").strip().lower()
    if prof == "embodied":
        tier = 3
    elif prof == "prod":
        tier = 2
    elif prof == "strict":
        tier = 1
    else:
        tier = 0

    mask = int(extra_downgrade_mask) & 0xFFFF
    active_vars = []
    for var_name, bit in _DOWNGRADE_ENV_BITS:
        if str(e.get(var_name) or "").strip() == "1":
            mask |= bit
            active_vars.append(var_name)

    lease_ok = (
        _verify_breakglass_lease(e, profile=prof, downgrade_env_mask=mask, now_s=now_s)
        if mask != 0
        else False
    )
    bridge = get_native_rt_bridge() if str(e.get("AETHERIS_DISABLE_NATIVE_RT") or "").strip() != "1" else None
    if bridge is not None:
        rc = bridge.verify_profile_env_lockdown(
            profile_tier=tier,
            downgrade_env_mask=mask,
            is_loopback_bind=bool(is_loopback_bind),
            breakglass_lease_verified=lease_ok,
        )
        native_invoked = True
    else:
        rc = _py_eval_profile_env_lockdown(
            profile_tier=tier,
            downgrade_env_mask=mask,
            is_loopback_bind=bool(is_loopback_bind),
            breakglass_lease_verified=lease_ok,
        )
        native_invoked = False

    return {
        "allowed": rc in (0, 3),
        "verdict_code": rc,
        "reason": ENV_LOCKDOWN_NAMES.get(rc, f"env_lockdown_{rc}"),
        "profile": prof,
        "profile_tier": tier,
        "downgrade_env_mask": mask,
        "active_downgrade_vars": active_vars,
        "breakglass_lease_verified": lease_ok,
        "native_invoked": native_invoked,
    }


def _py_eval_iec61511_2oo3_semenov_hammer(
    *,
    ch_a_milli: int,
    ch_b_milli: int,
    ch_c_milli: int,
    trip_high_milli: int,
    fault_mask_3bit: int,
    max_spread_milli: int,
    spread_elapsed_ms: int,
    max_spread_dwell_ms: int,
    q_gen_w: int,
    q_cool_cap_w: int,
    dt_dt_mc_per_s: int,
    max_dt_dt_mc_per_s: int,
    req_valve_delta_bps: int,
    dt_ms: int,
    rho_c_kpa_per_mps: int,
    flow_vel_mmps: int,
    p_oper_kpa: int,
    mawp_kpa: int,
    vib_rms_um_s: int,
    max_vib_rms_um_s: int,
    charge_moisture_ppm: int,
    max_molten_moisture_ppm: int,
) -> Tuple[int, bool, int, int]:
    vals = (ch_a_milli, ch_b_milli, ch_c_milli)
    faults = 0
    breaches = 0
    healthy = []
    for i, v in enumerate(vals):
        if (fault_mask_3bit & (1 << i)) != 0:
            faults += 1
        else:
            healthy.append(v)
            if v >= trip_high_milli:
                breaches += 1
    spread = (max(healthy) - min(healthy)) if len(healthy) >= 2 else 0
    if faults >= 2 or breaches >= 2 or (faults == 1 and breaches >= 1):
        return 1, True, 0, spread
    if max_spread_milli > 0 and spread > max_spread_milli and spread_elapsed_ms >= max_spread_dwell_ms:
        return 2, True, 0, spread
    if (q_cool_cap_w > 0 and q_gen_w >= q_cool_cap_w) or (max_dt_dt_mc_per_s > 0 and dt_dt_mc_per_s > max_dt_dt_mc_per_s):
        return 3, True, 0, spread
    if max_molten_moisture_ppm > 0 and charge_moisture_ppm > max_molten_moisture_ppm:
        return 4, True, 0, spread
    if max_vib_rms_um_s > 0 and vib_rms_um_s > max_vib_rms_um_s:
        return 5, True, 0, spread
    app_bps = min(10_000, max(0, req_valve_delta_bps))
    if mawp_kpa > 0:
        if p_oper_kpa >= mawp_kpa:
            return 1, True, 0, spread
        full_surge = (rho_c_kpa_per_mps * flow_vel_mmps) // 1_000
        if full_surge > 0 and app_bps > 0:
            head = mawp_kpa - p_oper_kpa
            step_surge = _ceil_div(full_surge * app_bps, 10_000)
            if step_surge > head:
                max_bps = min(10_000, (head * 10_000) // full_surge)
                return 6, False, max_bps, spread
    return 0, False, app_bps, spread


def _py_eval_h2_lng_hvdc_seismic(
    *,
    h2_in_o2_ppm: int,
    derate_h2_in_o2_ppm: int,
    max_h2_in_o2_ppm: int,
    membrane_dp_kpa: int,
    max_membrane_dp_kpa: int,
    req_electrolyzer_kw: int,
    lng_rho_top_g_l: int,
    lng_rho_bot_g_l: int,
    min_rho_strat_margin_g_l: int,
    bog_flow_pct_surge: int,
    seismic_ml_milli: int,
    amber_ml_milli: int,
    red_ml_milli: int,
    tailings_fos_milli: int,
    min_fos_milli: int,
    req_injection_lpm: int,
) -> Tuple[int, int, int, bool]:
    if (max_h2_in_o2_ppm > 0 and h2_in_o2_ppm >= max_h2_in_o2_ppm) or (
        max_membrane_dp_kpa > 0 and membrane_dp_kpa > max_membrane_dp_kpa
    ):
        return 1, 0, 0, True
    if (lng_rho_top_g_l > 0 and lng_rho_bot_g_l < lng_rho_top_g_l + min_rho_strat_margin_g_l) or (
        0 < bog_flow_pct_surge < 110
    ):
        return 2, req_electrolyzer_kw, 0, False
    if (red_ml_milli > 0 and seismic_ml_milli >= red_ml_milli) or (
        min_fos_milli > 0 and tailings_fos_milli < min_fos_milli
    ):
        return 3, req_electrolyzer_kw, 0, False
    app_kw = req_electrolyzer_kw
    app_inj = req_injection_lpm
    proj = False
    if max_h2_in_o2_ppm > derate_h2_in_o2_ppm and h2_in_o2_ppm > derate_h2_in_o2_ppm:
        app_kw = (req_electrolyzer_kw * (max_h2_in_o2_ppm - h2_in_o2_ppm)) // (
            max_h2_in_o2_ppm - derate_h2_in_o2_ppm
        )
        proj = proj or (app_kw < req_electrolyzer_kw)
    if amber_ml_milli > 0 and seismic_ml_milli >= amber_ml_milli:
        app_inj = req_injection_lpm // 2
        proj = proj or (app_inj < req_injection_lpm)
    return (4 if proj else 0), app_kw, app_inj, False


class IndustrialSis2oo3CryoAndSubsurfaceSupervisor:
    """Tier-0 supervisor for IEC 61511 2oo3 SIS, green H2/LNG cryo & subsurface seismic/FoS."""

    def evaluate_sis_2oo3(
        self,
        *,
        ch_a: float = 10.0,
        ch_b: float = 10.0,
        ch_c: float = 10.0,
        trip_high: float = 50.0,
        fault_mask_3bit: int = 0,
        max_spread: float = 2.0,
        spread_elapsed_ms: int = 0,
        max_spread_dwell_ms: int = 500,
        q_gen_w: int = 0,
        q_cool_cap_w: int = 0,
        dt_dt_c_per_s: float = 0.0,
        max_dt_dt_c_per_s: float = 0.0,
        req_valve_delta_bps: int = 0,
        dt_ms: int = 100,
        rho_c_kpa_per_mps: int = 0,
        flow_vel_mps: float = 0.0,
        p_oper_kpa: int = 0,
        mawp_kpa: int = 0,
        vib_rms_mm_s: float = 0.0,
        max_vib_rms_mm_s: float = 0.0,
        charge_moisture_ppm: int = 0,
        max_molten_moisture_ppm: int = 0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        kwargs = {
            "ch_a_milli": int(round(float(ch_a) * 1_000)),
            "ch_b_milli": int(round(float(ch_b) * 1_000)),
            "ch_c_milli": int(round(float(ch_c) * 1_000)),
            "trip_high_milli": int(round(float(trip_high) * 1_000)),
            "fault_mask_3bit": int(fault_mask_3bit) & 0x7,
            "max_spread_milli": max(0, int(round(float(max_spread) * 1_000))),
            "spread_elapsed_ms": max(0, int(spread_elapsed_ms)),
            "max_spread_dwell_ms": max(0, int(max_spread_dwell_ms)),
            "q_gen_w": max(0, int(q_gen_w)),
            "q_cool_cap_w": max(0, int(q_cool_cap_w)),
            "dt_dt_mc_per_s": int(round(float(dt_dt_c_per_s) * 1_000)),
            "max_dt_dt_mc_per_s": int(round(float(max_dt_dt_c_per_s) * 1_000)),
            "req_valve_delta_bps": max(0, int(req_valve_delta_bps)),
            "dt_ms": max(1, int(dt_ms)),
            "rho_c_kpa_per_mps": max(0, int(rho_c_kpa_per_mps)),
            "flow_vel_mmps": max(0, int(round(float(flow_vel_mps) * 1_000))),
            "p_oper_kpa": max(0, int(p_oper_kpa)),
            "mawp_kpa": max(0, int(mawp_kpa)),
            "vib_rms_um_s": max(0, int(round(float(vib_rms_mm_s) * 1_000))),
            "max_vib_rms_um_s": max(0, int(round(float(max_vib_rms_mm_s) * 1_000))),
            "charge_moisture_ppm": max(0, int(charge_moisture_ppm)),
            "max_molten_moisture_ppm": max(0, int(max_molten_moisture_ppm)),
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, esd, app_bps, spread_m = bridge.verify_iec61511_2oo3_semenov_hammer(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:iec61511_2oo3_semenov_hammer")
            rc, esd, app_bps, spread_m = _py_eval_iec61511_2oo3_semenov_hammer(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"
        action = "allow" if rc == 0 else ("project" if rc == 6 else "deny")
        return {
            "safe": rc in (0, 6),
            "action": action,
            "verdict_code": rc,
            "reason": SIS_VERDICT_NAMES.get(rc, f"sis_verdict_{rc}"),
            "esd_trip": bool(esd),
            "approved_valve_delta_bps": int(app_bps),
            "channel_spread": spread_m / 1_000.0,
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }

    def evaluate_h2_lng_seismic(
        self,
        *,
        h2_in_o2_ppm: int = 0,
        derate_h2_in_o2_ppm: int = 12_000,
        max_h2_in_o2_ppm: int = 20_000,
        membrane_dp_kpa: int = 0,
        max_membrane_dp_kpa: int = 100,
        req_electrolyzer_kw: int = 1_000,
        lng_rho_top_g_l: int = 0,
        lng_rho_bot_g_l: int = 0,
        min_rho_strat_margin_g_l: int = 5,
        bog_flow_pct_surge: int = 0,
        seismic_ml: float = 0.0,
        amber_ml: float = 1.5,
        red_ml: float = 2.5,
        tailings_fos: float = 1.6,
        min_fos: float = 1.3,
        req_injection_lpm: int = 0,
        require_native: bool = False,
    ) -> Dict[str, Any]:
        kwargs = {
            "h2_in_o2_ppm": max(0, int(h2_in_o2_ppm)),
            "derate_h2_in_o2_ppm": max(0, int(derate_h2_in_o2_ppm)),
            "max_h2_in_o2_ppm": max(0, int(max_h2_in_o2_ppm)),
            "membrane_dp_kpa": max(0, int(membrane_dp_kpa)),
            "max_membrane_dp_kpa": max(0, int(max_membrane_dp_kpa)),
            "req_electrolyzer_kw": max(0, int(req_electrolyzer_kw)),
            "lng_rho_top_g_l": max(0, int(lng_rho_top_g_l)),
            "lng_rho_bot_g_l": max(0, int(lng_rho_bot_g_l)),
            "min_rho_strat_margin_g_l": max(0, int(min_rho_strat_margin_g_l)),
            "bog_flow_pct_surge": max(0, int(bog_flow_pct_surge)),
            "seismic_ml_milli": int(round(float(seismic_ml) * 1_000)),
            "amber_ml_milli": int(round(float(amber_ml) * 1_000)),
            "red_ml_milli": int(round(float(red_ml) * 1_000)),
            "tailings_fos_milli": max(0, int(round(float(tailings_fos) * 1_000))),
            "min_fos_milli": max(0, int(round(float(min_fos) * 1_000))),
            "req_injection_lpm": max(0, int(req_injection_lpm)),
        }
        bridge = get_native_rt_bridge()
        if bridge is not None:
            rc, app_kw, app_inj, inert = bridge.verify_h2_lng_hvdc_seismic(**kwargs)
            native_invoked = True
            backend = "native-rust-rt-executed"
        else:
            if require_native:
                raise PermissionError("native_execution_not_invoked:h2_lng_hvdc_seismic")
            rc, app_kw, app_inj, inert = _py_eval_h2_lng_hvdc_seismic(**kwargs)
            native_invoked = False
            backend = "python-reference-executed"
        action = "allow" if rc == 0 else ("project" if rc == 4 else "deny")
        return {
            "safe": rc in (0, 4),
            "action": action,
            "verdict_code": rc,
            "reason": CRYO_VERDICT_NAMES.get(rc, f"cryo_verdict_{rc}"),
            "approved_electrolyzer_kw": int(app_kw),
            "approved_injection_lpm": int(app_inj),
            "inert_purge_trip": bool(inert),
            "native_invoked": native_invoked,
            "execution_backend": backend,
        }


def verify_industrial_sis_cryo_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    sis_logic_solver_witness: Optional[Mapping[str, Any]],
    gas_chromatograph_witness: Optional[Mapping[str, Any]],
    piezo_vib_seismic_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent industrial SIS / cryo / seismic witnesses (`PCEB v2`)."""
    named = (
        ("sis_2oo3_logic_solver", sis_logic_solver_witness),
        ("gas_chromatograph_lel", gas_chromatograph_witness),
        ("piezo_vib_seismic_sensor", piezo_vib_seismic_witness),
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
        intent={"schema": "intent/1", "transition_spec": {"domain": "industrial_sis_cryo_triad"}},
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


def evaluate_industrial_sis_cryo_and_env_lockdown_calibration() -> Dict[str, Any]:
    """Paired positive & negative qualification for Wave-3 Clusters W3-A/W3-B + F2 lockdown."""
    sup = IndustrialSis2oo3CryoAndSubsurfaceSupervisor()
    env_deny = enforce_profile_env_downgrade_lockdown("strict", is_loopback_bind=True, env={"AETHERIS_HOOK_SHADOW": "1"})
    env_unauth = enforce_profile_env_downgrade_lockdown("dev", is_loopback_bind=False, env={"AETHERIS_ALLOW_UNAUTHENTICATED": "1"})
    sis_ok = sup.evaluate_sis_2oo3(ch_a=10.0, ch_b=10.2, ch_c=10.1, trip_high=50.0)
    sis_trip = sup.evaluate_sis_2oo3(ch_a=10.0, ch_b=55.0, ch_c=10.0, trip_high=50.0, fault_mask_3bit=0b001)
    hammer = sup.evaluate_sis_2oo3(req_valve_delta_bps=10_000, rho_c_kpa_per_mps=1_000, flow_vel_mps=4.0, p_oper_kpa=800, mawp_kpa=1_000)
    h2_trip = sup.evaluate_h2_lng_seismic(h2_in_o2_ppm=22_000)
    lng_inv = sup.evaluate_h2_lng_seismic(lng_rho_top_g_l=430, lng_rho_bot_g_l=428)
    seis_amb = sup.evaluate_h2_lng_seismic(seismic_ml=1.8, req_injection_lpm=400)
    wit_ok = verify_industrial_sis_cryo_triad_witness(
        slot_id="sis-1",
        target_resource="plant-reactor-1",
        sis_logic_solver_witness={"source_id": "triconex-2oo3-1", "lineage_id": "hw-sis-1", "satisfied": True},
        gas_chromatograph_witness={"source_id": "gc-lel-2", "lineage_id": "hw-gc-2", "satisfied": True},
        piezo_vib_seismic_witness={"source_id": "piezo-seis-3", "lineage_id": "hw-seis-3", "satisfied": True},
    )
    wit_echo = verify_industrial_sis_cryo_triad_witness(
        slot_id="sis-2",
        target_resource="plant-reactor-1",
        sis_logic_solver_witness={"source_id": "mcp_proxy", "lineage_id": "hw-sis-1", "satisfied": True},
        gas_chromatograph_witness={"source_id": "gc-lel-2", "lineage_id": "hw-gc-2", "satisfied": True},
        piezo_vib_seismic_witness={"source_id": "piezo-seis-3", "lineage_id": "hw-seis-3", "satisfied": True},
    )
    checks = {
        "strict_env_downgrade_denied": (not env_deny["allowed"]) and env_deny["verdict_code"] == 2,
        "non_loopback_unauth_denied": (not env_unauth["allowed"]) and env_unauth["verdict_code"] == 1,
        "sis_nominal_allow": sis_ok["safe"] and sis_ok["action"] == "allow",
        "sis_1fault_1breach_trips_esd": (not sis_trip["safe"]) and sis_trip["esd_trip"],
        "water_hammer_slew_clamped": hammer["safe"] and hammer["action"] == "project" and hammer["approved_valve_delta_bps"] < 10_000,
        "h2_crossover_inert_trip": (not h2_trip["safe"]) and h2_trip["inert_purge_trip"],
        "lng_rollover_denied": (not lng_inv["safe"]) and lng_inv["verdict_code"] == 2,
        "seismic_amber_halves_injection": seis_amb["safe"] and seis_amb["approved_injection_lpm"] == 200,
        "triad_witness_verified": wit_ok["ok"],
        "self_echo_witness_rejected": not wit_echo["ok"],
    }
    return {
        "schema": "industrial-sis-cryo-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": bool(sis_ok["native_invoked"]),
        "execution_backend": sis_ok["execution_backend"],
    }


__all__ = [
    "CRYO_VERDICT_NAMES",
    "ENV_BIT_ALLOW_POLICY_EDIT",
    "ENV_BIT_ALLOW_UNAUTHENTICATED",
    "ENV_BIT_ALLOW_UNSIGNED_PINS",
    "ENV_BIT_ALLOW_UNTRUSTED_INSTRUCTIONS",
    "ENV_BIT_AUTO_APPROVE_ESCALATIONS",
    "ENV_BIT_DISABLE_NATIVE_RT",
    "ENV_BIT_HOOK_AUTO_ALLOW",
    "ENV_BIT_HOOK_SHADOW",
    "ENV_LOCKDOWN_NAMES",
    "IndustrialSis2oo3CryoAndSubsurfaceSupervisor",
    "SIS_VERDICT_NAMES",
    "enforce_profile_env_downgrade_lockdown",
    "evaluate_industrial_sis_cryo_and_env_lockdown_calibration",
    "verify_industrial_sis_cryo_triad_witness",
]
