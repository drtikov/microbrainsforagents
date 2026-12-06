"""Domains 21–26: Declarative Domain Cartridges on Aetheris Universal Runtime (pure stdlib).

Defines 6 new high-consequence autonomous infrastructure domains using `DomainExtensionSpec`:
  21. `secops`            - Cybersecurity & Autonomous SOAR (anti-self-lockout topology + snapshot gating)
  22. `telecom`           - ETSI Multi-Agent Telecom Ops (Canary->Soak FSM + N-1 blast-radius guard)
  23. `bms`               - Smart Buildings & Infrastructure (Life-Safety > Security > Comfort lattice)
  24. `supply_chain`      - Multi-Party Supply Chain & Logistics (notional, SLA & order bounds)
  25. `sci_discovery`     - Autonomous Scientific Discovery & Data Governance (holdout isolation & budget)
  26. `maritime_aviation` - Autonomous Fleet, COLREGs CPA, Bingo-Fuel & Disconnected Autonomy Lease
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

from .domain_envelopes import EnvelopeVerdict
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
)


def _secops_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    if any(k in t for k in ("quarantine", "isolate", "revoke", "block")) and args.get("destructive_no_rollback"):
        return EnvelopeVerdict("secops", False, "deny", "secops_irreversible_isolation_blocked")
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


def _make_sci_validator(max_holdout_queries: int):
    def _validate(_tool_name: str, args: Mapping[str, Any], state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        split = str(args.get("dataset_split") or "").strip().lower()
        role = str(args.get("agent_role") or "researcher").strip().lower()
        if split == "holdout":
            if role != "isolated_evaluator":
                return EnvelopeVerdict("sci_discovery", False, "deny", f"holdout_data_leakage_blocked:role={role}")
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
        return None

    return _validate


def _make_maritime_aviation_validator(bingo_fuel_reserve_pct: float, min_cpa_nm: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        fuel = args.get("fuel_reserve_pct")
        if fuel is not None:
            if isinstance(fuel, bool) or not isinstance(fuel, (int, float)) or not math.isfinite(float(fuel)):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_fuel_reserve_pct")
            if float(fuel) < float(bingo_fuel_reserve_pct):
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
        return None

    return _validate


def build_builtin_domain_specs(domain_config: Optional[Mapping[str, Any]] = None) -> Tuple[DomainExtensionSpec, ...]:
    """Construct verified `DomainExtensionSpec` cartridges for Domains 21–26."""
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

    sci_spec = DomainExtensionSpec(
        domain="sci_discovery",
        tool_prefixes=("experiment_", "hypothesis_", "dataset_", "evaluator_", "lab_compute_"),
        bounds=(
            FieldBound("gpu_hours", 0.0, float(sci_cfg.get("max_gpu_hours", 200.0)), 1.0),
            FieldBound("budget_usd", 0.0, float(sci_cfg.get("max_budget_usd", 5000.0)), 50.0),
        ),
        require_saga=True,
        max_age_s=float(sci_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_sci_validator(int(sci_cfg.get("max_holdout_queries", 5))),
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

    return (secops_spec, telecom_spec, bms_spec, supply_spec, sci_spec, maritime_spec)


def build_builtin_domain_engines(domain_config: Optional[Mapping[str, Any]] = None) -> Dict[str, UniversalDomainEngine]:
    """Instantiate `UniversalDomainEngine` objects for all 6 cartridge domains."""
    return {spec.domain: UniversalDomainEngine(spec) for spec in build_builtin_domain_specs(domain_config)}


__all__ = [
    "CARTRIDGE_DOMAINS",
    "build_builtin_domain_engines",
    "build_builtin_domain_specs",
]
