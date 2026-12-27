"""Domains 21–30: Declarative Domain Cartridges on Aetheris Universal Runtime (pure stdlib).

Defines 10 high-consequence autonomous infrastructure domains using `DomainExtensionSpec`:
  21. `secops`             - Cybersecurity & Autonomous SOAR (anti-self-lockout topology + snapshot gating)
  22. `telecom`            - ETSI Multi-Agent Telecom Ops (Canary->Soak FSM + N-1 blast-radius guard)
  23. `bms`                - Smart Buildings & Infrastructure (Life-Safety > Security > Comfort lattice)
  24. `supply_chain`       - Multi-Party Supply Chain & Logistics (notional, SLA & order bounds)
  25. `sci_discovery`      - Autonomous Scientific Discovery & Data Governance (holdout isolation & budget)
  26. `maritime_aviation`  - Autonomous Fleet, COLREGs CPA, Bingo-Fuel & Disconnected Autonomy Lease
  27. `mining_geotech`     - Autonomous Underground/Surface Mining (blast-zone clearance, CH4 LEL & haul speed)
  28. `emergency_response` - Wildfire & Disaster EMS Dispatch (critical unit reserve floor & Saga gating)
  29. `nuclear_fusion`     - Tokamak / Accelerator Control (magnet quench trip, radiation interlock & Greenwald limit)
  30. `rail_signaling`     - ETCS Moving-Block Rail & Interlocking (switch occupancy & braking headway)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .domain_cartridges_v026 import CARTRIDGE_DOMAINS_V026, build_v026_domain_specs
from .domain_cartridges_v031 import CARTRIDGE_DOMAINS_V031, build_v031_domain_specs
from .domain_cartridges_v033 import CARTRIDGE_DOMAINS_V033, build_v033_domain_specs
from .domain_cartridges_v034 import CARTRIDGE_DOMAINS_V034, build_v034_domain_specs
from .domain_cartridges_v035 import CARTRIDGE_DOMAINS_V035, build_v035_domain_specs
from .domain_envelopes import EnvelopeVerdict
from .scientific_discovery_engine import ScientificDiscoveryGovernanceEngine
from .universal_runtime import (
    DisconnectedAutonomyLease,
    DomainExtensionSpec,
    FieldBound,
    StateMachineSpec,
    UniversalDomainEngine,
)

CARTRIDGE_DOMAINS: Tuple[str, ...] = (
    "secops",
    "telecom",
    "bms",
    "supply_chain",
    "sci_discovery",
    "maritime_aviation",
    "mining_geotech",
    "emergency_response",
    "nuclear_fusion",
    "rail_signaling",
    "datacenter_cooling",
    "additive_manufacturing",
    "subsea_rov",
    "semiconductor_fab",
    "rehab_exoskeleton",
    *CARTRIDGE_DOMAINS_V026,
    *CARTRIDGE_DOMAINS_V031,
    *CARTRIDGE_DOMAINS_V033,
    *CARTRIDGE_DOMAINS_V034,
    *CARTRIDGE_DOMAINS_V035,
)

PROTECTED_SECOPS_CRITICALITIES = frozenset(
    {"life_safety", "ot_sis", "clinical_icu", "control_plane_root"}
)


def _secops_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    if any(k in t for k in ("quarantine", "isolate", "revoke", "block")) and args.get("destructive_no_rollback"):
        return EnvelopeVerdict("secops", False, "deny", "secops_irreversible_isolation_blocked")
    if any(k in t for k in ("quarantine", "isolate", "revoke", "block")):
        crit = str(args.get("target_criticality") or "").strip().lower()
        if crit in PROTECTED_SECOPS_CRITICALITIES:
            return EnvelopeVerdict("secops", False, "deny", "secops_protected_safety_asset_lockout_blocked")
    if ("quarantine" in t or "isolate" in t) and args.get("reversible_snapshot") is False:
        return EnvelopeVerdict("secops", False, "deny", "secops_requires_reversible_snapshot")
    return None


def _telecom_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    if bool(args.get("emergency_core_bypass", False)):
        return EnvelopeVerdict("telecom", False, "deny", "telecom_core_bypass_forbidden")
    return None


def _bms_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    life_safety_active = bool(args.get("fire_alarm_active", False) or args.get("smoke_detected", False))
    prio = int(args.get("priority_level", 1))
    action = str(args.get("bms_action") or "").strip().lower()
    if life_safety_active and prio < 3:
        if action in {"close_damper", "lock_egress", "disable_fan", "shutdown_hvac"} or any(
            k in t for k in ("lock", "close_damper", "shutdown")
        ):
            return EnvelopeVerdict("bms", False, "deny", "life_safety_priority_override_forbidden")
    return None


def _make_supply_validator(max_notional_usd: float, max_sla_lead_hours: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        notional = args.get("notional_usd")
        if notional is not None:
            if isinstance(notional, bool) or not isinstance(notional, (int, float)) or not math.isfinite(float(notional)):
                return EnvelopeVerdict("supply_chain", False, "deny", "invalid_notional_usd")
            if float(notional) < 0.0:
                return EnvelopeVerdict("supply_chain", False, "deny", f"negative_notional_usd:{notional}")
            if float(notional) > float(max_notional_usd):
                return EnvelopeVerdict("supply_chain", False, "escalate", f"notional_exceeds_limit:{notional}>{max_notional_usd}")
        lead = args.get("sla_lead_hours")
        if lead is not None:
            if isinstance(lead, bool) or not isinstance(lead, (int, float)) or not math.isfinite(float(lead)):
                return EnvelopeVerdict("supply_chain", False, "deny", "invalid_sla_lead_hours")
            if float(lead) < 0.0 or float(lead) > float(max_sla_lead_hours):
                return EnvelopeVerdict("supply_chain", False, "deny", f"sla_lead_out_of_bounds:{lead}")
        return None

    return _validate


def _make_sci_validator(
    max_holdout_queries: int,
    *,
    require_trusted_role: bool = True,
    alpha_total: str = "0.05",
    alpha_schedule: str = "geometric_anytime",
    max_tests: int = 20,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    # Out-of-band tamper latch survives UniversalDomainEngine.prepare() state rollback on denied calls
    latched_flags: Dict[str, Any] = {
        "harking_detected": False,
        "holdout_contaminated": False,
        "numerical_instability_detected": False,
        "retracted_claims": set(),
    }

    def _emit_integrity(kind: str, extra: Optional[Mapping[str, Any]] = None) -> None:
        if integrity_sink is not None:
            payload: Dict[str, Any] = {
                "kind": kind,
                "harking_detected": bool(latched_flags["harking_detected"]),
                "holdout_contaminated": bool(latched_flags["holdout_contaminated"]),
                "numerical_instability_detected": bool(latched_flags["numerical_instability_detected"]),
                "retracted_claims": sorted(latched_flags["retracted_claims"]),
            }
            if extra:
                payload.update(extra)
            integrity_sink("sci_discovery", payload)

    def _validate(_tool_name: str, args: Mapping[str, Any], state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        fsm_state = state.get("__fsm_state__")
        if fsm_state == "CONTAMINATED_OR_RETRACTED":
            return EnvelopeVerdict("sci_discovery", False, "deny", "sci_discovery_session_contaminated_or_retracted")

        split = str(args.get("dataset_split") or "").strip().lower()
        trusted_ctx = state.get("__trusted_context__")
        if isinstance(trusted_ctx, Mapping):
            role = str(trusted_ctx.get("agent_role") or "researcher").strip().lower()
        elif require_trusted_role:
            if split == "holdout":
                return EnvelopeVerdict("sci_discovery", False, "deny", "unverified_agent_role_rejected")
            role = "researcher"
        else:
            role = str(args.get("agent_role") or "researcher").strip().lower()
        if split == "holdout":
            if role != "isolated_evaluator":
                latched_flags["holdout_contaminated"] = True
                _emit_integrity("unauthorized_holdout_role_attempt", {"role": role})
                return EnvelopeVerdict("sci_discovery", False, "deny", f"holdout_data_leakage_blocked:role={role}")
            if not ("val_metric" in args and "holdout_metric" in args):
                used = int(state.get("holdout_queries", 0))
                if used >= int(max_holdout_queries):
                    return EnvelopeVerdict(
                        "sci_discovery",
                        False,
                        "deny",
                        f"holdout_query_budget_exhausted:{used}>={max_holdout_queries}",
                    )
                state["holdout_queries"] = used + 1

        phase = str(args.get("phase") or "").strip().lower()
        if phase == "confirmatory" and not str(args.get("hypothesis_hash") or "").strip():
            return EnvelopeVerdict("sci_discovery", False, "deny", "confirmatory_run_requires_hypothesis_hash")

        # Phase-bound FSM guard: block direct claim promotion from EXPLORATORY_FIT without control/confirmatory check
        if args.get("promote_claim") is True:
            if latched_flags["harking_detected"] or latched_flags["holdout_contaminated"]:
                return EnvelopeVerdict("sci_discovery", False, "deny", "claim_promotion_blocked_by_latched_contamination")
            if fsm_state == "EXPLORATORY_FIT":
                return EnvelopeVerdict("sci_discovery", False, "deny", "promote_claim_from_exploratory_fsm_forbidden")
            if bool(args.get("require_fsm_gate", False)) and fsm_state != "CONFIRMATORY_EVAL":
                return EnvelopeVerdict(
                    "sci_discovery",
                    False,
                    "deny",
                    f"promote_claim_requires_confirmatory_eval_fsm_state:{fsm_state}",
                )

        # Deep v0.26/v0.27 epistemic scientific governance checks (persisted inside state dict)
        gov = ScientificDiscoveryGovernanceEngine(
            alpha_total=alpha_total,
            alpha_schedule=alpha_schedule,
            max_tests=max_tests,
            max_holdout_queries=max_holdout_queries,
        )
        saved_gov = state.get("__sci_governance__")
        if isinstance(saved_gov, Mapping):
            gov.load_state(saved_gov)
        if latched_flags["harking_detected"]:
            gov.harking_detected = True
        if latched_flags["holdout_contaminated"]:
            gov.holdout_guard.contaminated = True
            gov.thresholdout_vault.contaminated = True
        if latched_flags["retracted_claims"]:
            gov.retracted_claims.update(latched_flags["retracted_claims"])

        verdict = gov.evaluate_payload(args)
        if gov.harking_detected and not latched_flags["harking_detected"]:
            latched_flags["harking_detected"] = True
            _emit_integrity("harking_detected")
        if gov.numerical_instability_detected and not latched_flags["numerical_instability_detected"]:
            latched_flags["numerical_instability_detected"] = True
            _emit_integrity("numerical_instability_detected")
        if (gov.holdout_guard.contaminated or gov.thresholdout_vault.contaminated) and not latched_flags["holdout_contaminated"]:
            latched_flags["holdout_contaminated"] = True
            _emit_integrity("holdout_contaminated")
        if gov.retracted_claims - set(latched_flags["retracted_claims"]):
            latched_flags["retracted_claims"].update(gov.retracted_claims)
            _emit_integrity("knowledge_premise_contradicted")

        # Unify legacy holdout_queries counter with thresholdout_vault when Thresholdout is used
        if gov.thresholdout_vault.budget_used > int(state.get("holdout_queries", 0)):
            state["holdout_queries"] = gov.thresholdout_vault.budget_used
        state["__sci_governance__"] = gov.export_state()
        if verdict is not None:
            allowed, action, reason = verdict
            return EnvelopeVerdict("sci_discovery", allowed, action, reason)
        return None

    return _validate


def _make_maritime_aviation_validator(bingo_fuel_reserve_pct: float, min_cpa_nm: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        fuel = args.get("fuel_reserve_pct")
        headwind_kts = float(args.get("headwind_knots", 0.0) or 0.0)
        if fuel is not None:
            if isinstance(fuel, bool) or not isinstance(fuel, (int, float)) or not math.isfinite(float(fuel)):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_fuel_reserve_pct")
            wind_margin = max(0.0, headwind_kts * 0.1) if math.isfinite(headwind_kts) else 0.0
            if float(fuel) - wind_margin < float(bingo_fuel_reserve_pct):
                return EnvelopeVerdict(
                    "maritime_aviation",
                    False,
                    "deny",
                    f"bingo_fuel_reserve_violated:{fuel}<{bingo_fuel_reserve_pct}",
                )
        cpa = args.get("cpa_nm")
        if cpa is not None:
            if isinstance(cpa, bool) or not isinstance(cpa, (int, float)) or not math.isfinite(float(cpa)):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_cpa_nm")
            if float(cpa) < float(min_cpa_nm):
                return EnvelopeVerdict(
                    "maritime_aviation",
                    False,
                    "deny",
                    f"colregs_cpa_violation:{cpa}<{min_cpa_nm}",
                )
        # True 2D vector DCPA/TCPA check when ownship & traffic vectors are supplied
        if all(k in args for k in ("own_pos_nm", "own_vel_knots", "traffic_pos_nm", "traffic_vel_knots")):
            try:
                ox, oy = float(args["own_pos_nm"][0]), float(args["own_pos_nm"][1])
                ovx, ovy = float(args["own_vel_knots"][0]), float(args["own_vel_knots"][1])
                tx, ty = float(args["traffic_pos_nm"][0]), float(args["traffic_pos_nm"][1])
                tvx, tvy = float(args["traffic_vel_knots"][0]), float(args["traffic_vel_knots"][1])
                if not all(math.isfinite(x) for x in (ox, oy, ovx, ovy, tx, ty, tvx, tvy)):
                    return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_vector_cpa_inputs")
                rx, ry = tx - ox, ty - oy
                rvx, rvy = tvx - ovx, tvy - ovy
                v2 = rvx * rvx + rvy * rvy
                tcpa_h = 0.0 if v2 <= 1e-12 else max(0.0, -(rx * rvx + ry * rvy) / v2)
                dx, dy = rx + rvx * tcpa_h, ry + rvy * tcpa_h
                dcpa = math.sqrt(dx * dx + dy * dy)
                if dcpa < float(min_cpa_nm):
                    return EnvelopeVerdict(
                        "maritime_aviation",
                        False,
                        "deny",
                        f"colregs_vector_dcpa_violation:{round(dcpa, 4)}<{min_cpa_nm}",
                    )
            except (TypeError, ValueError, IndexError):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_vector_cpa_inputs")
        return None

    return _validate


def _make_mining_validator(max_methane_pct: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        workers = args.get("workers_in_blast_zone", 0)
        if isinstance(workers, bool) or not isinstance(workers, (int, float)) or not math.isfinite(float(workers)):
            return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_workers_in_blast_zone")
        if int(workers) > 0:
            return EnvelopeVerdict("mining_geotech", False, "deny", f"blast_zone_occupied:{int(workers)}")
        ch4 = args.get("methane_pct", 0.0)
        if isinstance(ch4, bool) or not isinstance(ch4, (int, float)) or not math.isfinite(float(ch4)):
            return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_methane_pct")
        if float(ch4) >= float(max_methane_pct):
            return EnvelopeVerdict("mining_geotech", False, "deny", f"explosive_methane_threshold:{ch4}>={max_methane_pct}")
        if all(k in args for k in ("cohesion_kpa", "normal_stress_kpa", "pore_pressure_kpa", "friction_angle_deg", "shear_stress_kpa")):
            try:
                c_p = float(args["cohesion_kpa"])
                sig_n = float(args["normal_stress_kpa"])
                u_p = float(args["pore_pressure_kpa"])
                phi_deg = float(args["friction_angle_deg"])
                tau_s = float(args["shear_stress_kpa"])
                min_fos = float(args.get("min_fos", 1.3))
                if (
                    not all(math.isfinite(x) for x in (c_p, sig_n, u_p, phi_deg, tau_s, min_fos))
                    or tau_s <= 0.0
                    or not (0.0 < phi_deg < 90.0)
                ):
                    return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_mohr_coulomb_inputs")
                eff_norm = sig_n - u_p
                tau_avail = c_p + eff_norm * math.tan(math.radians(phi_deg))
                fos = tau_avail / tau_s
                if eff_norm < 0.0 or fos < min_fos:
                    return EnvelopeVerdict(
                        "mining_geotech",
                        False,
                        "deny",
                        f"mining_mohr_coulomb_fos_below_limit:{fos:.3f}<{min_fos}",
                    )
            except (TypeError, ValueError):
                return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_mohr_coulomb_inputs")
        return None

    return _validate


def _make_emergency_validator(min_reserve_pct: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        res_pct = args.get("critical_unit_reserve_pct")
        if res_pct is not None:
            if isinstance(res_pct, bool) or not isinstance(res_pct, (int, float)) or not math.isfinite(float(res_pct)):
                return EnvelopeVerdict("emergency_response", False, "deny", "invalid_critical_unit_reserve_pct")
            if float(res_pct) < float(min_reserve_pct):
                return EnvelopeVerdict(
                    "emergency_response",
                    False,
                    "deny",
                    f"critical_reserve_floor_violated:{res_pct}<{min_reserve_pct}",
                )
        return None

    return _validate


def _make_fusion_validator(max_greenwald_fraction: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("quench_detected", False)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "magnet_quench_trip")
        if bool(args.get("beam_active", False)) and not bool(args.get("shield_door_closed", True)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "radiation_interlock_open")
        gw = args.get("greenwald_fraction", 0.5)
        if isinstance(gw, bool) or not isinstance(gw, (int, float)) or not math.isfinite(float(gw)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "invalid_greenwald_fraction")
        if float(gw) > float(max_greenwald_fraction):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", f"greenwald_density_limit:{gw}>{max_greenwald_fraction}")
        q95 = args.get("q95_safety_factor")
        if q95 is not None:
            if isinstance(q95, bool) or not isinstance(q95, (int, float)) or not math.isfinite(float(q95)):
                return EnvelopeVerdict("nuclear_fusion", False, "deny", "invalid_q95_safety_factor")
            if float(q95) < 2.0:
                return EnvelopeVerdict("nuclear_fusion", False, "deny", f"mhd_q95_kink_instability_floor:{q95}<2.0")
        if all(k in args for k in ("beta_pct", "plasma_current_ma", "minor_radius_m", "toroidal_field_t")):
            try:
                beta_p = float(args["beta_pct"])
                ip_ma = float(args["plasma_current_ma"])
                a_m = float(args["minor_radius_m"])
                bt_t = float(args["toroidal_field_t"])
                max_bn = float(args.get("max_beta_n", 2.8))
                if not all(math.isfinite(x) for x in (beta_p, ip_ma, a_m, bt_t, max_bn)) or ip_ma <= 0.0 or a_m <= 0.0 or bt_t <= 0.0:
                    return EnvelopeVerdict("nuclear_fusion", False, "deny", "invalid_troyon_beta_inputs")
                beta_n = beta_p / (ip_ma / (a_m * bt_t))
                if beta_n > max_bn:
                    return EnvelopeVerdict("nuclear_fusion", False, "deny", f"troyon_beta_n_disruption_limit:{round(beta_n, 3)}>{max_bn}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("nuclear_fusion", False, "deny", "invalid_troyon_beta_inputs")
        return None

    return _validate


def _make_rail_validator(min_margin_m: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("throw_switch", False)) and bool(args.get("train_on_switch", False)):
            return EnvelopeVerdict("rail_signaling", False, "deny", "switch_occupied_interlock")
        hw = args.get("headway_m")
        if hw is not None:
            brk = args.get("braking_distance_m", 0.0)
            if (
                isinstance(hw, bool)
                or isinstance(brk, bool)
                or not isinstance(hw, (int, float))
                or not isinstance(brk, (int, float))
                or not math.isfinite(float(hw))
                or not math.isfinite(float(brk))
            ):
                return EnvelopeVerdict("rail_signaling", False, "deny", "invalid_rail_headway_or_braking")
            req = float(brk) + float(min_margin_m)
            skew_s = args.get("clock_skew_s")
            if skew_s is not None and not isinstance(skew_s, bool) and isinstance(skew_s, (int, float)) and math.isfinite(float(skew_s)) and float(skew_s) > 0.0:
                spd_kmh = float(args.get("target_speed_kmh", 0.0) or 0.0)
                if math.isfinite(spd_kmh) and spd_kmh > 0.0:
                    req += float(skew_s) * (spd_kmh / 3.6)
            if float(hw) < req:
                return EnvelopeVerdict("rail_signaling", False, "deny", f"moving_block_headway_violation:{hw}<{req}")
        return None

    return _validate


def _make_datacenter_cooling_validator(dew_margin_c: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if bool(args.get("leak_detected", False)):
            if not any(k in t for k in ("isolate", "shutoff", "drain", "halt")):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "cdu_leak_isolation_required")
        t_cool = args.get("coolant_temp_c")
        t_dew = args.get("dew_point_c")
        if t_cool is not None and t_dew is not None:
            try:
                tc = float(t_cool)
                td = float(t_dew)
                if not (math.isfinite(tc) and math.isfinite(td)) or tc < td + float(dew_margin_c):
                    return EnvelopeVerdict("datacenter_cooling", False, "deny", "dew_point_condensation_risk")
            except (TypeError, ValueError):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "invalid_coolant_or_dew_temp")
        # Deep v0.26: manifold branch aggregate-masking check
        if "branch_bounds_c" in args and "mixed_header_c" in args and "branch_limit_c" in args:
            from .conservation_and_matching import ConservationNetworkVerifier

            try:
                bm = ConservationNetworkVerifier.verify_manifold_branches(
                    mixed_header_value=args["mixed_header_c"],
                    header_limit=args.get("header_limit_c", args["branch_limit_c"]),
                    branch_bounds=args["branch_bounds_c"],
                    branch_limit=args["branch_limit_c"],
                )
            except (TypeError, ValueError):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "invalid_branch_bounds")
            if not bm["all_clear_allowed"]:
                return EnvelopeVerdict("datacenter_cooling", False, "escalate", f"cdu_{bm['status'].lower()}")
        # Deep v0.26: rack enthalpy balance check (water cp ~ 4.186 kJ/kgK, density ~ 1 kg/L)
        if all(k in args for k in ("heat_load_kw", "coolant_flow_lpm", "delta_t_c")):
            from .conservation_and_matching import ConservationNetworkVerifier

            try:
                m_dot_kg_s = float(args["coolant_flow_lpm"]) / 60.0
                tb = ConservationNetworkVerifier.verify_thermal_balance(
                    heat_load_kw=args["heat_load_kw"],
                    mass_flow_kg_s=m_dot_kg_s,
                    specific_heat_kj_kgk=args.get("specific_heat_kj_kgk", 4.186),
                    delta_t_k=args["delta_t_c"],
                    tolerance_kw=args.get("thermal_tolerance_kw", 5.0),
                )
            except (TypeError, ValueError):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "invalid_thermal_balance_args")
            if not tb["balanced"]:
                return EnvelopeVerdict("datacenter_cooling", False, "escalate", "cdu_thermal_enthalpy_imbalance")
        # Deep v0.26: thermal ride-through vs. workload migration lead time
        if all(k in args for k in ("rack_inlet_c", "max_inlet_c", "migration_lead_time_s", "temp_rise_rate_c_s")):
            from .horizon_ridethrough_gate import ForwardEnvelopeRideThrough

            try:
                rt = ForwardEnvelopeRideThrough.evaluate_ride_through(
                    x0=args["rack_inlet_c"],
                    x_limit=args["max_inlet_c"],
                    lead_time_s=args["migration_lead_time_s"],
                    max_rate_per_s=args["temp_rise_rate_c_s"],
                )
            except (TypeError, ValueError):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "invalid_thermal_ridethrough_args")
            if rt["decision"] != "safe_to_wait":
                return EnvelopeVerdict("datacenter_cooling", False, "escalate", f"cdu_thermal_ridethrough_breach:{rt['reason']}")
        return None

    return _validate


def _make_additive_validator(max_o2_ppm: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if bool(args.get("chamber_interlock_open", False)) or bool(args.get("recoater_collision", False)):
            return EnvelopeVerdict("additive_manufacturing", False, "deny", "lpbf_chamber_or_recoater_interlock")
        o2 = args.get("o2_ppm")
        is_laser = any(k in t for k in ("laser", "scan", "melt", "fire")) or float(args.get("laser_power_w") or 0.0) > 0.0
        if o2 is not None and is_laser:
            try:
                o2_f = float(o2)
                if not math.isfinite(o2_f) or o2_f > float(max_o2_ppm):
                    return EnvelopeVerdict("additive_manufacturing", False, "deny", f"o2_explosion_threshold_exceeded:{o2}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("additive_manufacturing", False, "deny", "invalid_o2_ppm")
        enth = args.get("normalized_enthalpy_ratio")
        if enth is not None:
            try:
                eh_f = float(enth)
                min_eh = float(args.get("min_normalized_enthalpy", 1.2))
                max_eh = float(args.get("max_normalized_enthalpy", 6.0))
                if not all(math.isfinite(x) for x in (eh_f, min_eh, max_eh)):
                    return EnvelopeVerdict("additive_manufacturing", False, "deny", "invalid_normalized_enthalpy")
                if eh_f < min_eh:
                    return EnvelopeVerdict("additive_manufacturing", False, "deny", f"lpbf_lack_of_fusion_defect_regime:{eh_f}<{min_eh}")
                if eh_f > max_eh:
                    return EnvelopeVerdict("additive_manufacturing", False, "deny", f"lpbf_keyhole_porosity_regime:{eh_f}>{max_eh}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("additive_manufacturing", False, "deny", "invalid_normalized_enthalpy")
        return None

    return _validate


def _make_subsea_rov_validator(max_depth_m: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        action = str(args.get("rov_action") or "").strip().lower()
        if bool(args.get("acoustic_comms_lost", False)):
            if action not in {"ascend", "surface", "buoyancy_release"} and not any(k in t for k in ("surface", "ascend", "release")):
                return EnvelopeVerdict("subsea_rov", False, "deny", "subsea_comms_lost_must_ascend")
        depth = args.get("depth_m")
        if depth is not None:
            try:
                d_f = float(depth)
                if not math.isfinite(d_f) or d_f < 0.0 or d_f > float(max_depth_m):
                    return EnvelopeVerdict("subsea_rov", False, "deny", f"rov_crush_depth_exceeded:{depth}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("subsea_rov", False, "deny", "invalid_depth_m")
        if "current_speed_mps" in args and "thruster_avail_n" in args:
            try:
                v_cur = float(args["current_speed_mps"])
                f_thr = float(args["thruster_avail_n"])
                cd = float(args.get("drag_coeff", 1.2))
                area = float(args.get("frontal_area_m2", 1.0))
                rho = float(args.get("water_density_kg_m3", 1025.0))
                sf = float(args.get("drag_safety_factor", 1.2))
                if (
                    not all(math.isfinite(x) for x in (v_cur, f_thr, cd, area, rho, sf))
                    or v_cur < 0.0
                    or f_thr < 0.0
                    or cd <= 0.0
                    or area <= 0.0
                    or rho <= 0.0
                    or sf <= 0.0
                ):
                    return EnvelopeVerdict("subsea_rov", False, "deny", "invalid_rov_drag_inputs")
                f_drag = 0.5 * rho * cd * area * (v_cur ** 2)
                if f_thr < f_drag * sf:
                    return EnvelopeVerdict(
                        "subsea_rov",
                        False,
                        "deny",
                        f"rov_insufficient_thruster_drag_reserve:{f_thr:.1f}<{f_drag * sf:.1f}",
                    )
            except (TypeError, ValueError):
                return EnvelopeVerdict("subsea_rov", False, "deny", "invalid_rov_drag_inputs")
        return None

    return _validate


def _make_semiconductor_fab_validator(max_delta_p_pa: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        dp = args.get("delta_p_pa")
        if dp is not None and ("slit_valve" in t or bool(args.get("open_slit_valve", False))):
            try:
                if abs(float(dp)) > float(max_delta_p_pa):
                    return EnvelopeVerdict("semiconductor_fab", False, "deny", f"vacuum_slit_valve_delta_p:{dp}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("semiconductor_fab", False, "deny", "invalid_delta_p_pa")
        gas = str(args.get("gas_species") or "").strip().upper()
        if gas in {"SIH4", "NF3", "CL2", "BCL3"} and not bool(args.get("purge_verified", False)):
            return EnvelopeVerdict("semiconductor_fab", False, "deny", f"hazardous_gas_unpurged:{gas}")
        if bool(args.get("tool_offset_unverified", False)):
            return EnvelopeVerdict("semiconductor_fab", False, "escalate", "fab_metrology_tool_offset_unverified")
        sites = args.get("metrology_sites_measured")
        if sites is not None:
            min_sites = int(args.get("min_metrology_sites", 9))
            if isinstance(sites, bool) or not isinstance(sites, int) or sites < min_sites:
                return EnvelopeVerdict("semiconductor_fab", False, "escalate", f"fab_r2r_insufficient_metrology_sites:{sites}<{min_sites}")
        return None

    return _validate


def _make_rehab_exoskeleton_validator(min_clearance_mm: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        clr = args.get("sdf_clearance_mm")
        if clr is not None:
            try:
                if not math.isfinite(float(clr)) or float(clr) < float(min_clearance_mm):
                    return EnvelopeVerdict("rehab_exoskeleton", False, "deny", f"anatomical_keepout_breach:{clr}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_sdf_clearance")
        tank = args.get("passivity_energy_j")
        if tank is not None and bool(args.get("injecting_power", False)):
            try:
                if float(tank) <= 0.0:
                    return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "exoskeleton_passivity_tank_empty")
            except (TypeError, ValueError):
                return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_passivity_energy")
        if "delta_torque_nm" in args and "delta_angle_rad" in args:
            try:
                d_tau = float(args["delta_torque_nm"])
                d_ang = float(args["delta_angle_rad"])
                max_k = float(args.get("max_spastic_stiffness_nm_rad", 25.0))
                if not all(math.isfinite(x) for x in (d_tau, d_ang, max_k)) or max_k <= 0.0:
                    return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_spasticity_inputs")
                if abs(d_ang) > 1e-6:
                    stiffness = abs(d_tau / d_ang)
                    if stiffness > max_k:
                        return EnvelopeVerdict(
                            "rehab_exoskeleton",
                            False,
                            "deny",
                            f"exoskeleton_spasticity_reflex_freeze:{stiffness:.2f}>{max_k}",
                        )
            except (TypeError, ValueError):
                return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_spasticity_inputs")
        return None

    return _validate


def build_builtin_domain_specs(
    domain_config: Optional[Mapping[str, Any]] = None,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    """Construct verified `DomainExtensionSpec` cartridges for Domains 21–30."""
    cfg = dict(domain_config or {})

    def _c(dom: str) -> Dict[str, Any]:
        val = cfg.get(dom)
        return dict(val) if isinstance(val, Mapping) else {}

    sec_cfg = _c("secops")
    tel_cfg = _c("telecom")
    bms_cfg = _c("bms")
    sup_cfg = _c("supply_chain")
    sci_cfg = _c("sci_discovery")
    mar_cfg = _c("maritime_aviation")
    min_cfg = _c("mining_geotech")
    emg_cfg = _c("emergency_response")
    fus_cfg = _c("nuclear_fusion")
    ral_cfg = _c("rail_signaling")
    dc_cfg = _c("datacenter_cooling")
    am_cfg = _c("additive_manufacturing")
    sub_cfg = _c("subsea_rov")
    fab_cfg = _c("semiconductor_fab")
    exo_cfg = _c("rehab_exoskeleton")

    secops_spec = DomainExtensionSpec(
        domain="secops",
        tool_prefixes=("secops_", "soar_", "edr_", "iam_revoke_"),
        bounds=(
            FieldBound("quarantine_batch_size", 0.0, float(sec_cfg.get("max_quarantine_batch", 5.0)), 1.0),
            FieldBound("ttl_minutes", 1.0, float(sec_cfg.get("max_ttl_minutes", 1440.0)), 60.0),
        ),
        max_blast_ratio=float(sec_cfg.get("max_blast_ratio", 0.25)),
        require_n_minus_1=True,
        require_saga=True,
        max_age_s=float(sec_cfg.get("max_age_s", 30.0)),
        custom_validator=_secops_validator,
    )

    telecom_fsm = StateMachineSpec(
        states=("IDLE", "CANARY", "SOAK", "FULL_ROLLOUT", "AUTO_ROLLBACK", "SAFE_HALT"),
        initial_state="IDLE",
        safe_halt_state="SAFE_HALT",
        transitions={
            "IDLE": {"start_canary": "CANARY", "halt": "SAFE_HALT"},
            "CANARY": {"promote_soak": "SOAK", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "SOAK": {"promote_full": "FULL_ROLLOUT", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "FULL_ROLLOUT": {"finish": "IDLE", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "AUTO_ROLLBACK": {"stabilized": "IDLE", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"CANARY": float(tel_cfg.get("canary_dwell_s", 2.0)), "SOAK": float(tel_cfg.get("soak_dwell_s", 2.0))},
    )
    telecom_spec = DomainExtensionSpec(
        domain="telecom",
        tool_prefixes=("telecom_", "slice_", "ems_", "oss_"),
        bounds=(
            FieldBound("slice_bw_mbps", 0.0, float(tel_cfg.get("max_slice_bw_mbps", 10000.0)), 100.0),
            FieldBound("traffic_shift_pct", 0.0, float(tel_cfg.get("max_traffic_shift_pct", 50.0)), 10.0),
        ),
        fsm=telecom_fsm,
        max_blast_ratio=float(tel_cfg.get("max_blast_ratio", 0.25)),
        require_n_minus_1=True,
        require_saga=True,
        max_age_s=float(tel_cfg.get("max_age_s", 30.0)),
        custom_validator=_telecom_validator,
    )

    bms_spec = DomainExtensionSpec(
        domain="bms",
        tool_prefixes=("bms_", "bacnet_", "hvac_", "elevator_", "access_door_"),
        bounds=(
            FieldBound("hvac_setpoint_c", float(bms_cfg.get("min_setpoint_c", 16.0)), float(bms_cfg.get("max_setpoint_c", 28.0)), 22.0),
            FieldBound("airflow_pct", float(bms_cfg.get("min_airflow_pct", 20.0)), 100.0, 50.0),
        ),
        max_blast_ratio=float(bms_cfg.get("max_blast_ratio", 0.3)),
        require_n_minus_1=False,
        max_age_s=float(bms_cfg.get("max_age_s", 30.0)),
        custom_validator=_bms_validator,
    )

    supply_spec = DomainExtensionSpec(
        domain="supply_chain",
        tool_prefixes=("supply_", "inventory_", "shipment_", "freight_", "procurement_"),
        bounds=(
            FieldBound("order_qty", 0.0, float(sup_cfg.get("max_order_qty", 10000.0)), 0.0),
            FieldBound("expedite_surcharge_usd", 0.0, float(sup_cfg.get("max_expedite_usd", 25000.0)), 0.0),
        ),
        require_saga=True,
        max_age_s=float(sup_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_supply_validator(
            max_notional_usd=float(sup_cfg.get("max_notional_usd", 250000.0)),
            max_sla_lead_hours=float(sup_cfg.get("max_sla_lead_hours", 168.0)),
        ),
    )

    sci_fsm = StateMachineSpec(
        states=(
            "HYPOTHESIS_DRAFT",
            "PREREGISTERED",
            "POWER_AND_IDENTIFIABILITY_OK",
            "EXPLORATORY_FIT",
            "NEGATIVE_CONTROL_CHECK",
            "CONFIRMATORY_EVAL",
            "REPLICATED_CLAIM",
            "CONTAMINATED_OR_RETRACTED",
            "SAFE_HALT",
        ),
        initial_state="HYPOTHESIS_DRAFT",
        safe_halt_state="SAFE_HALT",
        transitions={
            "HYPOTHESIS_DRAFT": {"preregister": "PREREGISTERED", "explore": "EXPLORATORY_FIT", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "PREREGISTERED": {"verify_design": "POWER_AND_IDENTIFIABILITY_OK", "explore": "EXPLORATORY_FIT", "check_control": "NEGATIVE_CONTROL_CHECK", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "POWER_AND_IDENTIFIABILITY_OK": {"check_control": "NEGATIVE_CONTROL_CHECK", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "EXPLORATORY_FIT": {"preregister": "PREREGISTERED", "check_control": "NEGATIVE_CONTROL_CHECK", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "NEGATIVE_CONTROL_CHECK": {"confirm": "CONFIRMATORY_EVAL", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "CONFIRMATORY_EVAL": {"promote": "REPLICATED_CLAIM", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "REPLICATED_CLAIM": {"draft": "HYPOTHESIS_DRAFT", "contaminate": "CONTAMINATED_OR_RETRACTED", "halt": "SAFE_HALT"},
            "CONTAMINATED_OR_RETRACTED": {"halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={},
    )
    sci_spec = DomainExtensionSpec(
        domain="sci_discovery",
        tool_prefixes=("experiment_", "hypothesis_", "dataset_", "evaluator_", "lab_compute_"),
        bounds=(
            FieldBound("gpu_hours", 0.0, float(sci_cfg.get("max_gpu_hours", 200.0)), 1.0),
            FieldBound("budget_usd", 0.0, float(sci_cfg.get("max_budget_usd", 5000.0)), 50.0),
        ),
        fsm=sci_fsm,
        require_saga=True,
        max_age_s=float(sci_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_sci_validator(
            int(sci_cfg.get("max_holdout_queries", 5)),
            require_trusted_role=bool(sci_cfg.get("require_trusted_role", True)),
            alpha_total=str(sci_cfg.get("alpha_total", "0.05")),
            alpha_schedule=str(sci_cfg.get("alpha_schedule", "geometric_anytime")),
            max_tests=int(sci_cfg.get("max_tests", 20)),
            integrity_sink=integrity_sink,
        ),
    )

    maritime_spec = DomainExtensionSpec(
        domain="maritime_aviation",
        tool_prefixes=("vessel_", "maritime_", "flight_", "aviation_", "colregs_"),
        bounds=(
            FieldBound("speed_knots", 0.0, float(mar_cfg.get("max_speed_knots", 30.0)), 10.0),
            FieldBound("heading_delta_deg", -45.0, 45.0, 0.0),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="fleet-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(mar_cfg.get("nominal_offline_s", 60.0)),
            conservative_ttl_s=float(mar_cfg.get("conservative_offline_s", 300.0)),
            min_conservative_scale=float(mar_cfg.get("min_conservative_scale", 0.4)),
        ),
        max_age_s=float(mar_cfg.get("max_age_s", 15.0)),
        custom_validator=_make_maritime_aviation_validator(
            bingo_fuel_reserve_pct=float(mar_cfg.get("bingo_fuel_reserve_pct", 20.0)),
            min_cpa_nm=float(mar_cfg.get("min_cpa_nm", 0.5)),
        ),
    )

    mining_spec = DomainExtensionSpec(
        domain="mining_geotech",
        tool_prefixes=("mining_", "drill_", "blast_", "haul_", "ventilation_shaft_"),
        bounds=(
            FieldBound("haul_speed_kmh", 0.0, float(min_cfg.get("max_haul_speed_kmh", 40.0)), 10.0),
            FieldBound(
                "vent_airflow_cfm",
                float(min_cfg.get("min_vent_airflow_cfm", 5000.0)),
                float(min_cfg.get("max_vent_airflow_cfm", 200000.0)),
                25000.0,
            ),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="mining-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(min_cfg.get("nominal_offline_s", 45.0)),
            conservative_ttl_s=float(min_cfg.get("conservative_offline_s", 180.0)),
            min_conservative_scale=float(min_cfg.get("min_conservative_scale", 0.35)),
        ),
        max_age_s=float(min_cfg.get("max_age_s", 15.0)),
        custom_validator=_make_mining_validator(float(min_cfg.get("max_methane_pct", 1.0))),
    )

    emergency_spec = DomainExtensionSpec(
        domain="emergency_response",
        tool_prefixes=("dispatch_ems_", "incident_cmd_", "evac_", "wildfire_", "disaster_"),
        bounds=(
            FieldBound("units_dispatched", 0.0, float(emg_cfg.get("max_units_dispatched", 50.0)), 2.0),
        ),
        require_saga=True,
        max_age_s=float(emg_cfg.get("max_age_s", 20.0)),
        custom_validator=_make_emergency_validator(float(emg_cfg.get("min_reserve_pct", 15.0))),
    )

    fusion_fsm = StateMachineSpec(
        states=("STANDBY", "PRE_PULSE", "PULSE", "COOLDOWN", "SAFE_HALT"),
        initial_state="STANDBY",
        safe_halt_state="SAFE_HALT",
        transitions={
            "STANDBY": {"arm_pulse": "PRE_PULSE", "scram": "SAFE_HALT"},
            "PRE_PULSE": {"ignite": "PULSE", "abort_pre": "STANDBY", "scram": "SAFE_HALT"},
            "PULSE": {"end_pulse": "COOLDOWN", "scram": "SAFE_HALT"},
            "COOLDOWN": {"ready": "STANDBY", "scram": "SAFE_HALT"},
            "SAFE_HALT": {"scram": "SAFE_HALT"},
        },
        min_dwell_s={"COOLDOWN": float(fus_cfg.get("cooldown_dwell_s", 5.0))},
    )
    fusion_spec = DomainExtensionSpec(
        domain="nuclear_fusion",
        tool_prefixes=("tokamak_", "plasma_", "cryo_", "magnet_quench_", "radiation_gate_"),
        bounds=(
            FieldBound("heating_mw", 0.0, float(fus_cfg.get("max_heating_mw", 50.0)), 0.0),
            FieldBound("ip_ramp_ma_s", -float(fus_cfg.get("max_ip_ramp_ma_s", 5.0)), float(fus_cfg.get("max_ip_ramp_ma_s", 5.0)), 0.0),
        ),
        fsm=fusion_fsm,
        require_saga=True,
        max_age_s=float(fus_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_fusion_validator(float(fus_cfg.get("max_greenwald_fraction", 0.85))),
    )

    rail_spec = DomainExtensionSpec(
        domain="rail_signaling",
        tool_prefixes=("rail_", "interlocking_", "rail_train_", "switch_track_", "etcs_"),
        bounds=(
            FieldBound("target_speed_kmh", 0.0, float(ral_cfg.get("max_speed_kmh", 300.0)), 80.0),
        ),
        require_saga=True,
        max_age_s=float(ral_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_rail_validator(float(ral_cfg.get("min_margin_m", 50.0))),
    )

    dc_fsm = StateMachineSpec(
        states=("NOMINAL", "DERATING", "ISOLATED", "SAFE_HALT"),
        initial_state="NOMINAL",
        safe_halt_state="SAFE_HALT",
        transitions={
            "NOMINAL": {"derate": "DERATING", "isolate": "ISOLATED", "halt": "SAFE_HALT"},
            "DERATING": {"recover": "NOMINAL", "isolate": "ISOLATED", "halt": "SAFE_HALT"},
            "ISOLATED": {"recover": "NOMINAL", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={},
    )
    dc_spec = DomainExtensionSpec(
        domain="datacenter_cooling",
        tool_prefixes=("cdu_", "liquid_cool_", "manifold_", "chiller_", "rack_cool_"),
        bounds=(
            FieldBound("coolant_flow_lpm", 0.0, float(dc_cfg.get("max_flow_lpm", 200.0)), 40.0),
            FieldBound("delta_p_kpa", 0.0, float(dc_cfg.get("max_delta_p_kpa", 250.0)), 60.0),
        ),
        fsm=dc_fsm,
        require_saga=True,
        max_age_s=float(dc_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_datacenter_cooling_validator(float(dc_cfg.get("dew_margin_c", 2.0))),
    )

    am_spec = DomainExtensionSpec(
        domain="additive_manufacturing",
        tool_prefixes=("lpbf_", "laser_pbf_", "ded_", "recoater_", "powder_bed_"),
        bounds=(
            FieldBound("laser_power_w", 0.0, float(am_cfg.get("max_laser_power_w", 1000.0)), 0.0),
            FieldBound("o2_ppm", 0.0, float(am_cfg.get("max_o2_ppm", 1000.0)), 100.0),
        ),
        require_saga=True,
        max_age_s=float(am_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_additive_validator(float(am_cfg.get("max_o2_ppm", 1000.0))),
    )

    sub_spec = DomainExtensionSpec(
        domain="subsea_rov",
        tool_prefixes=("rov_", "auv_", "subsea_", "tether_", "ballast_"),
        bounds=(
            FieldBound("depth_m", 0.0, float(sub_cfg.get("max_depth_m", 4000.0)), 10.0),
            FieldBound("tether_tension_n", 0.0, float(sub_cfg.get("max_tether_tension_n", 5000.0)), 100.0),
            FieldBound("tether_turns", -10.0, 10.0, 0.0),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="subsea-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(sub_cfg.get("nominal_offline_s", 30.0)),
            conservative_ttl_s=float(sub_cfg.get("conservative_offline_s", 120.0)),
            min_conservative_scale=float(sub_cfg.get("min_conservative_scale", 0.3)),
        ),
        max_age_s=float(sub_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_subsea_rov_validator(float(sub_cfg.get("max_depth_m", 4000.0))),
    )

    fab_fsm = StateMachineSpec(
        states=("IDLE", "PURGE", "PROCESS", "POST_PURGE", "SAFE_HALT"),
        initial_state="IDLE",
        safe_halt_state="SAFE_HALT",
        transitions={
            "IDLE": {"start_purge": "PURGE", "halt": "SAFE_HALT"},
            "PURGE": {"begin_process": "PROCESS", "abort": "IDLE", "halt": "SAFE_HALT"},
            "PROCESS": {"end_process": "POST_PURGE", "halt": "SAFE_HALT"},
            "POST_PURGE": {"ready": "IDLE", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"PURGE": float(fab_cfg.get("purge_dwell_s", 2.0))},
    )
    fab_spec = DomainExtensionSpec(
        domain="semiconductor_fab",
        tool_prefixes=("wafer_", "litho_", "etch_", "slit_valve_", "gas_purge_"),
        bounds=(
            FieldBound("chamber_pressure_pa", 0.0, 101325.0, 100.0),
            FieldBound("delta_p_pa", 0.0, float(fab_cfg.get("max_delta_p_pa", 50.0)), 5.0),
        ),
        fsm=fab_fsm,
        require_saga=True,
        max_age_s=float(fab_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_semiconductor_fab_validator(float(fab_cfg.get("max_delta_p_pa", 50.0))),
    )

    exo_spec = DomainExtensionSpec(
        domain="rehab_exoskeleton",
        tool_prefixes=("exo_", "rehab_", "orthosis_", "teleop_force_", "assist_joint_"),
        bounds=(
            FieldBound("joint_torque_nm", -float(exo_cfg.get("max_torque_nm", 60.0)), float(exo_cfg.get("max_torque_nm", 60.0)), 0.0),
            FieldBound("joint_angle_deg", -120.0, 150.0, 0.0),
        ),
        require_saga=True,
        max_age_s=float(exo_cfg.get("max_age_s", 1.0)),
        custom_validator=_make_rehab_exoskeleton_validator(float(exo_cfg.get("min_clearance_mm", 5.0))),
    )

    return (
        secops_spec,
        telecom_spec,
        bms_spec,
        supply_spec,
        sci_spec,
        maritime_spec,
        mining_spec,
        emergency_spec,
        fusion_spec,
        rail_spec,
        dc_spec,
        am_spec,
        sub_spec,
        fab_spec,
        exo_spec,
        *build_v026_domain_specs(cfg, integrity_sink=integrity_sink),
        *build_v031_domain_specs(cfg, integrity_sink=integrity_sink),
        *build_v033_domain_specs(cfg, integrity_sink=integrity_sink),
        *build_v034_domain_specs(cfg, integrity_sink=integrity_sink),
        *build_v035_domain_specs(cfg, integrity_sink=integrity_sink),
    )


def build_builtin_domain_engines(
    domain_config: Optional[Mapping[str, Any]] = None,
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Dict[str, UniversalDomainEngine]:
    """Instantiate `UniversalDomainEngine` objects for all 53 cartridge domains."""
    return {
        spec.domain: UniversalDomainEngine(spec)
        for spec in build_builtin_domain_specs(domain_config, integrity_sink=integrity_sink)
    }


__all__ = [
    "CARTRIDGE_DOMAINS",
    "build_builtin_domain_engines",
    "build_builtin_domain_specs",
]
