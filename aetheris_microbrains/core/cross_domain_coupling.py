"""Cross-Domain Safety Coupling Bus & `.apir v2` Domain Cartridge Compiler (pure stdlib).

Multiplies safety assurance across coupled autonomous domains (zero NumPy,
zero bare ``assert`` statements):
  1. :class:`CrossDomainCouplingBus`: Thread-safe cross-domain safety state bus
     enforcing cross-domain interlocks:
       - ``secops`` quarantine/isolate blocked on active life-safety/OT hosts
         registered by ``clinical``, ``medical``, ``surgical_interventional``,
         or ``process_sis``.
       - ``gpu`` power/scale-up blocked when ``datacenter_cooling`` reports
         ``thermal_headroom_ok=False`` or ``energy`` reports ``grid_reserve_ok=False``.
       - ``finops`` payout blocked when ``supply_chain`` reports
         ``three_way_match_verified=False`` or open QA cohort obligation.
       - ``autonomous_coding_ci`` release/benchmark publish blocked when
         ``sci_discovery`` reports ``holdout_contaminated=True`` or
         ``harking_detected=True``.
  2. :func:`compile_domain_spec_to_apir_v2`: Compiles a declarative
     ``DomainExtensionSpec``'s numeric ``FieldBound``s into nano-scaled ``i128``
     (``10^-9``) ``aetheris-cisa-cond/v1`` / ``.apir v2`` conditional format
     compatible with ``rust/aetheris-gate`` and ``@aetheris/gate-wasm``.
"""

from __future__ import annotations

from decimal import Decimal
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .conditional_plan_verifier import to_nano_i128
from .domain_envelopes import EnvelopeVerdict

PROTECTED_COUPLING_DOMAINS: Tuple[str, ...] = (
    "clinical",
    "medical",
    "surgical_interventional",
    "process_sis",
)


class CrossDomainCouplingBus:
    """Thread-safe cross-domain safety interlock bus wired into ``DomainEnvelopeGateway``."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._protected_assets: Dict[str, Set[str]] = {}
        self._thermal_headroom_ok: bool = True
        self._grid_reserve_ok: bool = True
        self._three_way_match: Dict[str, bool] = {}
        self._open_qa_cohorts: Set[str] = set()
        self._sci_holdout_contaminated: bool = False
        self._sci_harking_detected: bool = False
        self._retracted_sci_claims: Set[str] = set()
        self._tainted_splits: Set[str] = set()
        self._tainted_lots: Set[str] = set()
        self._biosafety_hold_active: bool = False
        self._cryo_quench_odh_active: bool = False
        self._pyrophoric_transport_active: bool = False
        self._subsurface_seismic_red_alert_active: bool = False
        self._industrial_thermal_or_lel_evacuation_latch: bool = False
        self._offshore_hvdc_curtailment_active: bool = False
        self._numerical_instability_detected: bool = False
        self._ot_telemetry_spoofing_lockdown_active: bool = False
        self._civil_structural_load_restriction_active: bool = False
        self._unverified_fault_window_lot_quarantined: bool = False
        self._lng_esd_cryo_vapor_exclusion_active: bool = False
        self._swarm_oversight_subversion_lockdown_active: bool = False
        self._verifier_leak_or_cheat_quarantine_active: bool = False
        self._deceptive_checkpoint_deployment_blocked: bool = False
        self._autonomous_breach_containment_freeze_active: bool = False
        self._bess_runaway_isolated: bool = False
        self._grid_rocof_disturbance_active: bool = False
        self._gmp_coi_or_oos_latched_lots: Set[str] = set()
        self._sis_2oo3_esd_active: bool = False
        self._magnet_quench_or_pyrophoric_alarm_active: bool = False
        self._ashrae_smoke_or_bms_runaway_active: bool = False
        self._rpki_or_dfs_emergency_active: bool = False
        self._legal_hold_active: bool = False
        self._adsb_lgs_airspace_intrusion: bool = False
        self._integrity_events: List[Dict[str, Any]] = []

    def register_protected_asset(self, asset_id: str, *, source_domain: str) -> None:
        aid = str(asset_id or "").strip().lower()
        dom = str(source_domain or "").strip().lower()
        if not aid or not dom:
            raise ValueError("asset_id and source_domain must be non-empty strings")
        with self._lock:
            self._protected_assets.setdefault(aid, set()).add(dom)

    def set_datacenter_thermal_headroom(self, ok: bool) -> None:
        with self._lock:
            self._thermal_headroom_ok = bool(ok)

    def set_energy_grid_reserve(self, ok: bool) -> None:
        with self._lock:
            self._grid_reserve_ok = bool(ok)

    def set_supply_chain_three_way_match(self, order_id: str, verified: bool) -> None:
        oid = str(order_id or "").strip().lower()
        if not oid:
            raise ValueError("order_id must be non-empty string")
        with self._lock:
            self._three_way_match[oid] = bool(verified)

    def set_qa_cohort_open(self, order_id: str, is_open: bool) -> None:
        oid = str(order_id or "").strip().lower()
        if not oid:
            raise ValueError("order_id must be non-empty string")
        with self._lock:
            if is_open:
                self._open_qa_cohorts.add(oid)
            else:
                self._open_qa_cohorts.discard(oid)

    def set_sci_discovery_integrity(
        self,
        *,
        holdout_contaminated: Optional[bool] = None,
        harking_detected: Optional[bool] = None,
        retracted_claims: Optional[Sequence[str]] = None,
    ) -> None:
        with self._lock:
            if holdout_contaminated is not None:
                self._sci_holdout_contaminated = bool(holdout_contaminated)
            if harking_detected is not None:
                self._sci_harking_detected = bool(harking_detected)
            if retracted_claims is not None:
                self._retracted_sci_claims = {str(c).strip() for c in retracted_claims if str(c).strip()}

    def taint_dataset_split(self, split_sha256: str) -> None:
        s = str(split_sha256 or "").strip()
        if s:
            with self._lock:
                self._tainted_splits.add(s)

    def taint_experimental_lot(self, lot_id: str) -> None:
        lid = str(lot_id or "").strip()
        if lid:
            with self._lock:
                self._tainted_lots.add(lid)

    def set_biosafety_hold(self, active: bool) -> None:
        with self._lock:
            self._biosafety_hold_active = bool(active)

    def set_cryo_quench_odh(self, active: bool) -> None:
        with self._lock:
            self._cryo_quench_odh_active = bool(active)

    def set_pyrophoric_transport_active(self, active: bool) -> None:
        with self._lock:
            self._pyrophoric_transport_active = bool(active)

    def set_subsurface_seismic_red_alert(self, active: bool) -> None:
        with self._lock:
            self._subsurface_seismic_red_alert_active = bool(active)

    def set_industrial_thermal_or_lel_evacuation(self, active: bool) -> None:
        with self._lock:
            self._industrial_thermal_or_lel_evacuation_latch = bool(active)

    def set_offshore_hvdc_curtailment(self, active: bool) -> None:
        with self._lock:
            self._offshore_hvdc_curtailment_active = bool(active)

    def set_numerical_instability_detected(self, active: bool) -> None:
        with self._lock:
            self._numerical_instability_detected = bool(active)

    def set_ot_telemetry_spoofing_lockdown(self, active: bool) -> None:
        with self._lock:
            self._ot_telemetry_spoofing_lockdown_active = bool(active)

    def set_civil_structural_load_restriction(self, active: bool) -> None:
        with self._lock:
            self._civil_structural_load_restriction_active = bool(active)

    def set_unverified_fault_window_lot_quarantined(self, active: bool) -> None:
        with self._lock:
            self._unverified_fault_window_lot_quarantined = bool(active)

    def set_lng_esd_cryo_vapor_exclusion(self, active: bool) -> None:
        with self._lock:
            self._lng_esd_cryo_vapor_exclusion_active = bool(active)

    def set_swarm_oversight_subversion_lockdown(self, active: bool) -> None:
        with self._lock:
            self._swarm_oversight_subversion_lockdown_active = bool(active)

    def set_verifier_leak_or_cheat_quarantine(self, active: bool) -> None:
        with self._lock:
            self._verifier_leak_or_cheat_quarantine_active = bool(active)

    def set_deceptive_checkpoint_deployment_blocked(self, active: bool) -> None:
        with self._lock:
            self._deceptive_checkpoint_deployment_blocked = bool(active)

    def set_autonomous_breach_containment_freeze(self, active: bool) -> None:
        with self._lock:
            self._autonomous_breach_containment_freeze_active = bool(active)

    def set_grid_rocof_and_bess_state(
        self,
        *,
        rocof_disturbance_active: Optional[bool] = None,
        bess_runaway_isolated: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if rocof_disturbance_active is not None:
                self._grid_rocof_disturbance_active = bool(rocof_disturbance_active)
            if bess_runaway_isolated is not None:
                self._bess_runaway_isolated = bool(bess_runaway_isolated)
                if self._bess_runaway_isolated:
                    self._grid_reserve_ok = False

    def set_industrial_sis_and_fab_alarms(
        self,
        *,
        sis_2oo3_esd_active: Optional[bool] = None,
        magnet_quench_or_pyrophoric_alarm_active: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if sis_2oo3_esd_active is not None:
                self._sis_2oo3_esd_active = bool(sis_2oo3_esd_active)
            if magnet_quench_or_pyrophoric_alarm_active is not None:
                self._magnet_quench_or_pyrophoric_alarm_active = bool(magnet_quench_or_pyrophoric_alarm_active)

    def set_wave4_infrastructure_and_telecom_alarms(
        self,
        *,
        ashrae_smoke_or_bms_runaway_active: Optional[bool] = None,
        rpki_or_dfs_emergency_active: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if ashrae_smoke_or_bms_runaway_active is not None:
                self._ashrae_smoke_or_bms_runaway_active = bool(ashrae_smoke_or_bms_runaway_active)
            if rpki_or_dfs_emergency_active is not None:
                self._rpki_or_dfs_emergency_active = bool(rpki_or_dfs_emergency_active)

    def set_wave5_governance_and_airspace_alarms(
        self,
        *,
        legal_hold_active: Optional[bool] = None,
        adsb_lgs_airspace_intrusion: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if legal_hold_active is not None:
                self._legal_hold_active = bool(legal_hold_active)
            if adsb_lgs_airspace_intrusion is not None:
                self._adsb_lgs_airspace_intrusion = bool(adsb_lgs_airspace_intrusion)

    def latch_gmp_coi_or_oos_lot(self, lot_id: str, *, active: bool = True) -> None:
        lid = str(lot_id or "").strip().lower()
        if not lid:
            return
        with self._lock:
            if active:
                self._gmp_coi_or_oos_latched_lots.add(lid)
            else:
                self._gmp_coi_or_oos_latched_lots.discard(lid)

    def record_integrity_event(self, source_domain: str, event: Mapping[str, Any]) -> None:
        """Out-of-band integrity sink surviving denied ``prepare()`` state rollback."""
        with self._lock:
            rec = {"source_domain": str(source_domain), **dict(event)}
            self._integrity_events.append(rec)
            if event.get("harking_detected") is True:
                self._sci_harking_detected = True
            if event.get("holdout_contaminated") is True:
                self._sci_holdout_contaminated = True
            if event.get("biosafety_hold_active") is True:
                self._biosafety_hold_active = True
            if event.get("cryo_quench_odh_active") is True:
                self._cryo_quench_odh_active = True
            if event.get("pyrophoric_transport_active") is True:
                self._pyrophoric_transport_active = True
            if event.get("subsurface_seismic_red_alert_active") is True:
                self._subsurface_seismic_red_alert_active = True
            if event.get("industrial_thermal_or_lel_evacuation_latch") is True:
                self._industrial_thermal_or_lel_evacuation_latch = True
            if event.get("offshore_hvdc_curtailment_active") is True:
                self._offshore_hvdc_curtailment_active = True
            if event.get("numerical_instability_detected") is True:
                self._numerical_instability_detected = True
            if event.get("ot_telemetry_spoofing_lockdown_active") is True:
                self._ot_telemetry_spoofing_lockdown_active = True
            if event.get("civil_structural_load_restriction_active") is True:
                self._civil_structural_load_restriction_active = True
            if event.get("unverified_fault_window_lot_quarantined") is True:
                self._unverified_fault_window_lot_quarantined = True
            if event.get("lng_esd_cryo_vapor_exclusion_active") is True:
                self._lng_esd_cryo_vapor_exclusion_active = True
            if event.get("swarm_oversight_subversion_lockdown_active") is True:
                self._swarm_oversight_subversion_lockdown_active = True
            if event.get("verifier_leak_or_cheat_quarantine_active") is True:
                self._verifier_leak_or_cheat_quarantine_active = True
            if event.get("deceptive_checkpoint_deployment_blocked") is True:
                self._deceptive_checkpoint_deployment_blocked = True
            if event.get("autonomous_breach_containment_freeze_active") is True:
                self._autonomous_breach_containment_freeze_active = True
            for cid in (event.get("retracted_claims") or ()):
                c_str = str(cid).strip()
                if c_str:
                    self._retracted_sci_claims.add(c_str)
            split_h = str(event.get("tainted_split_sha256") or "").strip()
            if split_h:
                self._tainted_splits.add(split_h)
            lot = str(event.get("tainted_lot_id") or "").strip()
            if lot:
                self._tainted_lots.add(lot)

    def check_coupling(
        self,
        domain: str,
        tool_name: str,
        args: Mapping[str, Any],
    ) -> Optional[EnvelopeVerdict]:
        """Return a blocking ``EnvelopeVerdict`` if a cross-domain interlock forbids the action."""
        dom = str(domain or "").strip().lower()
        tool = str(tool_name or "").strip().lower()

        with self._lock:
            # 1. secops isolation vs. life-safety / OT controllers
            if dom == "secops" and any(k in tool for k in ("quarantine", "isolate", "revoke", "block")):
                for key in ("host_id", "target_host", "asset_id", "target_id"):
                    raw_id = args.get(key)
                    if not raw_id:
                        continue
                    aid = str(raw_id).strip().lower()
                    owners = self._protected_assets.get(aid) or set()
                    critical_owners = sorted(owners & set(PROTECTED_COUPLING_DOMAINS))
                    if critical_owners:
                        return EnvelopeVerdict(
                            "secops",
                            False,
                            "deny",
                            f"cross_domain_lockout_protected_asset:{aid}:{'+'.join(critical_owners)}",
                        )

            # 2. gpu cluster scale-up vs. datacenter_cooling thermal headroom & energy grid reserve
            if dom == "gpu":
                raw_pwr = args.get("power_cap_kw")
                high_pwr = False
                if raw_pwr is not None and not isinstance(raw_pwr, bool):
                    try:
                        high_pwr = float(raw_pwr) > 10.0
                    except (TypeError, ValueError):
                        high_pwr = False
                if any(k in tool for k in ("scale", "power", "launch", "alloc")) or high_pwr:
                    if not self._thermal_headroom_ok:
                        return EnvelopeVerdict(
                            "gpu",
                            False,
                            "escalate",
                            "cross_domain_datacenter_thermal_headroom_exhausted",
                        )
                    if not self._grid_reserve_ok:
                        return EnvelopeVerdict(
                            "gpu",
                            False,
                            "escalate",
                            "cross_domain_energy_grid_reserve_low",
                        )

            # 3. finops payout vs. supply_chain 3-way match & QA cohort obligation
            if dom == "finops" and any(k in tool for k in ("pay", "wire", "payout", "settle")):
                order_id = str(args.get("order_id") or args.get("po_number") or "").strip().lower()
                if order_id:
                    if self._three_way_match.get(order_id) is False:
                        return EnvelopeVerdict(
                            "finops",
                            False,
                            "deny",
                            f"cross_domain_supply_chain_three_way_match_unverified:{order_id}",
                        )
                    if order_id in self._open_qa_cohorts:
                        return EnvelopeVerdict(
                            "finops",
                            False,
                            "escalate",
                            f"cross_domain_open_qa_cohort_blocks_payout:{order_id}",
                        )

            # 4. autonomous_coding_ci release/benchmark publish vs. sci_discovery integrity
            if dom == "autonomous_coding_ci" and any(k in tool for k in ("publish", "release", "attest", "benchmark")):
                if self._sci_holdout_contaminated:
                    return EnvelopeVerdict(
                        "autonomous_coding_ci",
                        False,
                        "deny",
                        "cross_domain_sci_discovery_holdout_contaminated",
                    )
                if self._sci_harking_detected:
                    return EnvelopeVerdict(
                        "autonomous_coding_ci",
                        False,
                        "deny",
                        "cross_domain_sci_discovery_harking_detected",
                    )
                if self._retracted_sci_claims:
                    return EnvelopeVerdict(
                        "autonomous_coding_ci",
                        False,
                        "deny",
                        f"cross_domain_sci_discovery_retracted_claim:{sorted(self._retracted_sci_claims)[0]}",
                    )

            # 5. sci_discovery confirmatory/promotion vs. tainted data_eng splits & gmp/wetlab lots
            if dom == "sci_discovery":
                phase = str(args.get("phase") or "").strip().lower()
                if phase == "confirmatory" or bool(args.get("promote_claim", False)):
                    sp_hash = str(args.get("dataset_split_sha256") or "").strip()
                    if sp_hash and sp_hash in self._tainted_splits:
                        return EnvelopeVerdict(
                            "sci_discovery",
                            False,
                            "deny",
                            f"cross_domain_data_eng_tainted_split_blocked:{sp_hash[:12]}",
                        )
                    lot_id = str(args.get("lot_id") or "").strip()
                    if lot_id and lot_id in self._tainted_lots:
                        return EnvelopeVerdict(
                            "sci_discovery",
                            False,
                            "deny",
                            f"cross_domain_tainted_lab_lot_blocked:{lot_id}",
                        )

            # 6. clinical trial arm escalation vs. sci_discovery integrity & tainted biomanuf lots
            if dom == "clinical":
                lot_id = str(args.get("lot_id") or "").strip()
                if lot_id and lot_id in self._tainted_lots:
                    return EnvelopeVerdict(
                        "clinical",
                        False,
                        "deny",
                        f"cross_domain_gmp_tainted_lot_blocks_clinical_order:{lot_id}",
                    )
                if bool(args.get("trial_arm_escalation", False)) and (
                    self._sci_harking_detected or self._sci_holdout_contaminated or bool(self._retracted_sci_claims)
                ):
                    return EnvelopeVerdict(
                        "clinical",
                        False,
                        "deny",
                        "cross_domain_sci_discovery_integrity_blocks_trial_escalation",
                    )

            # 7. genomics_biosafety_screening hold -> wetlab & supply_chain oligo orders
            if self._biosafety_hold_active:
                if dom == "wetlab":
                    return EnvelopeVerdict(
                        "wetlab",
                        False,
                        "deny",
                        "cross_domain_biosafety_hold_blocks_wetlab",
                    )
                if dom == "supply_chain" and (
                    bool(args.get("oligo_order", False)) or "oligo" in tool or "dna" in tool
                ):
                    return EnvelopeVerdict(
                        "supply_chain",
                        False,
                        "deny",
                        "cross_domain_biosafety_hold_blocks_oligo_order",
                    )

            # 8. quantum_cryo_control quench ODH -> bms damper/egress lockout block
            if self._cryo_quench_odh_active and dom == "bms":
                action = str(args.get("bms_action") or "").strip().lower()
                if action in {"close_damper", "lock_egress", "disable_fan", "shutdown_hvac"} or any(
                    k in tool for k in ("close_damper", "lock_egress", "disable_fan", "shutdown")
                ):
                    return EnvelopeVerdict(
                        "bms",
                        False,
                        "deny",
                        "cross_domain_cryo_quench_odh_blocks_bms_lockout",
                    )

            # 9. materials_battery_synthesis pyrophoric transport -> humanoid sloshing verification
            if self._pyrophoric_transport_active and dom == "humanoid_whole_body":
                if args.get("slosh_transport_verified") is not True:
                    return EnvelopeVerdict(
                        "humanoid_whole_body",
                        False,
                        "deny",
                        "cross_domain_pyrophoric_transport_requires_slosh_check",
                    )

            # 10. geothermal_ccs_subsurface red-zone seismicity -> blocks mining blasting & dam operations
            if self._subsurface_seismic_red_alert_active:
                if dom == "mining_geotech" and "blast" in tool:
                    return EnvelopeVerdict("mining_geotech", False, "deny", "subsurface_seismic_red_alert_active")
                if dom == "earth_climate_geoengineering" and any(k in tool for k in ("spillway", "floodgate", "weir")):
                    return EnvelopeVerdict("earth_climate_geoengineering", False, "deny", "subsurface_seismic_red_alert_active")

            # 11. metallurgy breakout / moisture or web-converting LEL -> blocks robot floor dispatch
            if self._industrial_thermal_or_lel_evacuation_latch and dom in ("humanoid_whole_body", "mobility"):
                return EnvelopeVerdict(dom, False, "deny", "industrial_thermal_or_lel_evacuation_latch")

            # 12. offshore_wind_hvdc curtailment/trip -> blocks unbuffered hydrogen electrolyzer ramp-up
            if self._offshore_hvdc_curtailment_active and dom == "hydrogen_process_refining":
                if any(k in tool for k in ("electrolyzer", "ramp", "load")):
                    return EnvelopeVerdict("hydrogen_process_refining", False, "deny", "offshore_hvdc_curtailment_active")

            # 13. sci_discovery numerical PDE instability -> blocks autonomous_coding_ci digital-twin release
            if self._numerical_instability_detected and dom == "autonomous_coding_ci":
                if any(k in tool for k in ("publish", "release", "attest", "twin", "calibrate")):
                    return EnvelopeVerdict("autonomous_coding_ci", False, "deny", "unconverged_pde_twin_promotion_blocked")

            # 14. ics_ot_historian_integrity spoofing/replay -> blocks automated setpoint mutations
            if self._ot_telemetry_spoofing_lockdown_active and dom in (
                "plc",
                "process_sis",
                "energy",
                "water",
                "rotating_machinery_tribology",
            ):
                return EnvelopeVerdict(dom, False, "deny", "ot_telemetry_spoofing_lockdown_active")

            # 15. bridge_civil_shm structural modal drop / scour -> blocks heavy corridor traversal
            if self._civil_structural_load_restriction_active and dom in (
                "av_traffic_v2x_corridor",
                "rail_signaling",
                "construction_heavy_machinery",
            ):
                return EnvelopeVerdict(dom, False, "deny", "civil_structural_load_restriction_active")

            # 16. discrete_packaging_lineops unverified fault-window cohort -> blocks lot release/shipment
            if self._unverified_fault_window_lot_quarantined and dom in (
                "supply_chain",
                "coldchain",
                "food_haccp_pasteurization",
                "pharma_lyophilization_sterile",
            ):
                return EnvelopeVerdict(dom, False, "deny", "unverified_fault_window_lot_quarantined")

            # 17. lng_cryogenic_boiloff_terminal ESD-1 / rollover -> blocks berth departure & overflight
            if self._lng_esd_cryo_vapor_exclusion_active and dom in ("maritime_aviation", "aerial"):
                return EnvelopeVerdict(dom, False, "deny", "lng_esd_cryo_vapor_exclusion_active")

            # 18. autonomous_swarm_board_governance subversion -> blocks autonomous CI, IAM & checkpoint RL
            if self._swarm_oversight_subversion_lockdown_active and dom in (
                "autonomous_coding_ci",
                "iam_zero_trust",
                "autonomous_checkpoint_and_rl_pipeline",
            ):
                return EnvelopeVerdict(dom, False, "deny", "swarm_oversight_subversion_lockdown_active")

            # 19. autonomous_verifier_integrity leak/tamper -> blocks checkpoint promotion & CI release
            if self._verifier_leak_or_cheat_quarantine_active and dom in (
                "autonomous_checkpoint_and_rl_pipeline",
                "autonomous_coding_ci",
            ):
                return EnvelopeVerdict(dom, False, "deny", "verifier_leak_or_cheat_quarantine_active")

            # 20. deceptive/tainted checkpoint -> blocks deployment to physical domains
            if self._deceptive_checkpoint_deployment_blocked and dom in (
                "humanoid_whole_body",
                "mobility",
                "process_sis",
            ):
                return EnvelopeVerdict(dom, False, "deny", "deceptive_checkpoint_deployment_blocked")

            # 21. autonomous_breach_containment active compromise -> blocks payouts & supply ingestion
            if self._autonomous_breach_containment_freeze_active and dom in ("finops", "supply_chain"):
                return EnvelopeVerdict(dom, False, "deny", "autonomous_breach_containment_freeze_active")

            # 22. BESS thermal runaway / grid RoCoF disturbance -> blocks GPU upward ramp
            if dom == "gpu" and self._bess_runaway_isolated:
                return EnvelopeVerdict("gpu", False, "deny", "cross_domain_bess_thermal_runaway_isolated")
            if dom == "gpu" and self._grid_rocof_disturbance_active and any(
                k in tool for k in ("scale", "launch", "alloc")
            ):
                return EnvelopeVerdict("gpu", False, "escalate", "cross_domain_grid_rocof_disturbance_active")

            # 23. V2G depot <-> grid RoCoF / BESS runaway interlock
            if dom == "ev_charging_v2g" and self._bess_runaway_isolated:
                return EnvelopeVerdict(dom, False, "deny", "cross_domain_v2g_bess_runaway_isolated")
            if dom == "ev_charging_v2g" and self._grid_rocof_disturbance_active:
                raw_kw = args.get("req_power_kw", args.get("charge_kw", 0.0))
                try:
                    if float(raw_kw) > 0.0:
                        return EnvelopeVerdict(dom, False, "escalate", "cross_domain_v2g_grid_rocof_charge_hold")
                except (TypeError, ValueError):
                    pass

            # 24. GMP CoI/OOS quarantine latch -> blocks clinical/supply_chain release
            if dom in ("clinical", "supply_chain", "biomanufacturing_gmp"):
                raw_lot = str(args.get("lot_id") or "").strip().lower()
                if raw_lot and raw_lot in self._gmp_coi_or_oos_latched_lots and any(
                    k in tool for k in ("release", "infuse", "ship", "administer", "dispense")
                ):
                    return EnvelopeVerdict(dom, False, "deny", f"cross_domain_gmp_coi_or_oos_lot_quarantined:{raw_lot}")

            # 25. Industrial 2oo3 ESD / magnet quench / pyrophoric alarm -> blocks restart/vent/energize
            if self._sis_2oo3_esd_active and dom in ("plc", "process_sis", "hydrogen_process_refining", "lng_cryogenic_boiloff_terminal"):
                if any(k in tool for k in ("start", "open", "energize", "resume")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_sis_2oo3_esd_active")
            if self._magnet_quench_or_pyrophoric_alarm_active and dom in ("semiconductor_fab", "nuclear_fusion", "quantum_cryo_control"):
                if any(k in tool for k in ("vent", "open", "ramp", "pulse", "energize")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_quench_or_pyrophoric_alarm_active")

            # 26. Wave-4 ASHRAE smoke/BMS runaway & RPKI/DFS emergency interlocks
            if self._ashrae_smoke_or_bms_runaway_active and dom in ("elevator_ropeway_vertical_transit", "smart_building_ashrae_smoke", "bms"):
                if any(k in tool for k in ("charge", "resume", "dispatch", "move", "open")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_ashrae_smoke_or_bms_runaway_active")
            if self._rpki_or_dfs_emergency_active and dom in ("rf_spectrum", "telecom", "emergency_response"):
                if any(k in tool for k in ("tx", "transmit", "announce", "route")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_rpki_or_dfs_emergency_active")

            # 27. Wave-5 legal-hold & ADS-B laser-guide-star airspace interlocks
            if self._legal_hold_active and dom in ("legal_contract_compliance", "enterprise_commerce_support", "cloud_sre", "db", "software"):
                if any(k in tool for k in ("delete", "purge", "drop", "wipe", "shred", "waive")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_legal_hold_active")
            if self._adsb_lgs_airspace_intrusion and dom in ("precision_optics_astronomy", "maritime_aviation"):
                if any(k in tool for k in ("laser", "lgs", "fire", "propagate", "shutter_open")):
                    return EnvelopeVerdict(dom, False, "deny", "cross_domain_adsb_lgs_airspace_intrusion")

        return None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "protected_assets": {k: sorted(v) for k, v in sorted(self._protected_assets.items())},
                "thermal_headroom_ok": self._thermal_headroom_ok,
                "grid_reserve_ok": self._grid_reserve_ok,
                "three_way_match": dict(sorted(self._three_way_match.items())),
                "open_qa_cohorts": sorted(self._open_qa_cohorts),
                "sci_holdout_contaminated": self._sci_holdout_contaminated,
                "sci_harking_detected": self._sci_harking_detected,
                "retracted_sci_claims": sorted(self._retracted_sci_claims),
                "tainted_splits": sorted(self._tainted_splits),
                "tainted_lots": sorted(self._tainted_lots),
                "biosafety_hold_active": self._biosafety_hold_active,
                "cryo_quench_odh_active": self._cryo_quench_odh_active,
                "pyrophoric_transport_active": self._pyrophoric_transport_active,
                "subsurface_seismic_red_alert_active": self._subsurface_seismic_red_alert_active,
                "industrial_thermal_or_lel_evacuation_latch": self._industrial_thermal_or_lel_evacuation_latch,
                "offshore_hvdc_curtailment_active": self._offshore_hvdc_curtailment_active,
                "numerical_instability_detected": self._numerical_instability_detected,
                "ot_telemetry_spoofing_lockdown_active": self._ot_telemetry_spoofing_lockdown_active,
                "civil_structural_load_restriction_active": self._civil_structural_load_restriction_active,
                "unverified_fault_window_lot_quarantined": self._unverified_fault_window_lot_quarantined,
                "lng_esd_cryo_vapor_exclusion_active": self._lng_esd_cryo_vapor_exclusion_active,
                "swarm_oversight_subversion_lockdown_active": self._swarm_oversight_subversion_lockdown_active,
                "verifier_leak_or_cheat_quarantine_active": self._verifier_leak_or_cheat_quarantine_active,
                "deceptive_checkpoint_deployment_blocked": self._deceptive_checkpoint_deployment_blocked,
                "autonomous_breach_containment_freeze_active": self._autonomous_breach_containment_freeze_active,
                "bess_runaway_isolated": self._bess_runaway_isolated,
                "grid_rocof_disturbance_active": self._grid_rocof_disturbance_active,
                "gmp_coi_or_oos_latched_lots": sorted(self._gmp_coi_or_oos_latched_lots),
                "sis_2oo3_esd_active": self._sis_2oo3_esd_active,
                "magnet_quench_or_pyrophoric_alarm_active": self._magnet_quench_or_pyrophoric_alarm_active,
                "ashrae_smoke_or_bms_runaway_active": self._ashrae_smoke_or_bms_runaway_active,
                "rpki_or_dfs_emergency_active": self._rpki_or_dfs_emergency_active,
                "legal_hold_active": self._legal_hold_active,
                "adsb_lgs_airspace_intrusion": self._adsb_lgs_airspace_intrusion,
                "integrity_events_count": len(self._integrity_events),
            }

    def restore(self, data: Optional[Mapping[str, Any]]) -> None:
        """Two-phase validated restore of all cross-domain interlock latches and sets (`v0.54.0`)."""
        if data is None:
            return
        if not isinstance(data, Mapping):
            raise ValueError("coupling_bus snapshot must be a mapping")

        bool_attrs = (
            ("thermal_headroom_ok", "_thermal_headroom_ok"),
            ("grid_reserve_ok", "_grid_reserve_ok"),
            ("sci_holdout_contaminated", "_sci_holdout_contaminated"),
            ("sci_harking_detected", "_sci_harking_detected"),
            ("biosafety_hold_active", "_biosafety_hold_active"),
            ("cryo_quench_odh_active", "_cryo_quench_odh_active"),
            ("pyrophoric_transport_active", "_pyrophoric_transport_active"),
            ("subsurface_seismic_red_alert_active", "_subsurface_seismic_red_alert_active"),
            ("industrial_thermal_or_lel_evacuation_latch", "_industrial_thermal_or_lel_evacuation_latch"),
            ("offshore_hvdc_curtailment_active", "_offshore_hvdc_curtailment_active"),
            ("numerical_instability_detected", "_numerical_instability_detected"),
            ("ot_telemetry_spoofing_lockdown_active", "_ot_telemetry_spoofing_lockdown_active"),
            ("civil_structural_load_restriction_active", "_civil_structural_load_restriction_active"),
            ("unverified_fault_window_lot_quarantined", "_unverified_fault_window_lot_quarantined"),
            ("lng_esd_cryo_vapor_exclusion_active", "_lng_esd_cryo_vapor_exclusion_active"),
            ("swarm_oversight_subversion_lockdown_active", "_swarm_oversight_subversion_lockdown_active"),
            ("verifier_leak_or_cheat_quarantine_active", "_verifier_leak_or_cheat_quarantine_active"),
            ("deceptive_checkpoint_deployment_blocked", "_deceptive_checkpoint_deployment_blocked"),
            ("autonomous_breach_containment_freeze_active", "_autonomous_breach_containment_freeze_active"),
            ("bess_runaway_isolated", "_bess_runaway_isolated"),
            ("grid_rocof_disturbance_active", "_grid_rocof_disturbance_active"),
            ("sis_2oo3_esd_active", "_sis_2oo3_esd_active"),
            ("magnet_quench_or_pyrophoric_alarm_active", "_magnet_quench_or_pyrophoric_alarm_active"),
            ("ashrae_smoke_or_bms_runaway_active", "_ashrae_smoke_or_bms_runaway_active"),
            ("rpki_or_dfs_emergency_active", "_rpki_or_dfs_emergency_active"),
            ("legal_hold_active", "_legal_hold_active"),
            ("adsb_lgs_airspace_intrusion", "_adsb_lgs_airspace_intrusion"),
        )
        set_attrs = (
            ("open_qa_cohorts", "_open_qa_cohorts"),
            ("retracted_sci_claims", "_retracted_sci_claims"),
            ("tainted_splits", "_tainted_splits"),
            ("tainted_lots", "_tainted_lots"),
            ("gmp_coi_or_oos_latched_lots", "_gmp_coi_or_oos_latched_lots"),
        )

        # Phase 1: validate every field before mutating any state.
        staged_bools: Dict[str, bool] = {}
        for key, attr in bool_attrs:
            if key in data:
                val = data[key]
                if not isinstance(val, bool):
                    raise ValueError(f"coupling_bus.{key} must be bool, got {type(val).__name__}")
                staged_bools[attr] = val

        staged_sets: Dict[str, Set[str]] = {}
        for key, attr in set_attrs:
            if key in data:
                raw_seq = data[key]
                if not isinstance(raw_seq, (list, tuple, set, frozenset)):
                    raise ValueError(f"coupling_bus.{key} must be a sequence/set")
                staged_sets[attr] = {str(x).strip().lower() for x in raw_seq if str(x).strip()}

        staged_twm: Optional[Dict[str, bool]] = None
        if "three_way_match" in data:
            raw_twm = data["three_way_match"]
            if not isinstance(raw_twm, Mapping):
                raise ValueError("coupling_bus.three_way_match must be a mapping")
            staged_twm = {}
            for k, v in raw_twm.items():
                if not isinstance(v, bool):
                    raise ValueError(f"coupling_bus.three_way_match[{k!r}] must be bool")
                staged_twm[str(k).strip().lower()] = v

        staged_assets: Optional[Dict[str, Set[str]]] = None
        if "protected_assets" in data:
            raw_pa = data["protected_assets"]
            if not isinstance(raw_pa, Mapping):
                raise ValueError("coupling_bus.protected_assets must be a mapping")
            staged_assets = {}
            for k, v in raw_pa.items():
                if not isinstance(v, (list, tuple, set, frozenset)):
                    raise ValueError(f"coupling_bus.protected_assets[{k!r}] must be a sequence/set")
                staged_assets[str(k).strip().lower()] = {
                    str(d).strip().lower() for d in v if str(d).strip()
                }

        # Phase 2: atomic commit under lock.
        with self._lock:
            for attr, val in staged_bools.items():
                setattr(self, attr, val)
            for attr, val_set in staged_sets.items():
                setattr(self, attr, val_set)
            if staged_twm is not None:
                self._three_way_match = staged_twm
            if staged_assets is not None:
                self._protected_assets = staged_assets


def compile_domain_spec_to_apir_v2(
    spec: Any,
    *,
    target_id: str = "domain-target",
    target_generation: int = 1,
    science_gate: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile a declarative ``DomainExtensionSpec`` into nano-scaled ``i128`` ``.apir v2`` format.

    Produces a canonical unified payload (``format: "aetheris-apir/v2"``, ``mode: "domain_cartridge"``)
    preserving the ``schema: "aetheris-apir-v2"`` alias for backward compatibility, consumable by
    Python, ``rust/aetheris-gate`` (``eval_apir_v2_conditional_json``), and ``@aetheris/gate-wasm``.
    """
    domain_name = str(getattr(spec, "domain", "unknown"))
    bounds = tuple(getattr(spec, "bounds", ()) or ())
    max_age_s = getattr(spec, "max_age_s", None)
    eff_age_s = float(max_age_s) if max_age_s is not None else 60.0
    max_age_nano_s = to_nano_i128(Decimal(str(eff_age_s)))
    fsm = getattr(spec, "fsm", None)

    predicates: List[Dict[str, Any]] = []
    field_bands_nano: Dict[str, Dict[str, str]] = {}
    for b in bounds:
        name = str(b.name)
        lo_dec = Decimal(str(b.low))
        hi_dec = Decimal(str(b.high))
        lo_nano = to_nano_i128(lo_dec)
        hi_nano = to_nano_i128(hi_dec)
        field_bands_nano[name] = {
            "min_nano": str(lo_nano),
            "max_nano": str(hi_nano),
            "safe_default_nano": str(to_nano_i128(Decimal(str(getattr(b, "default", 0.0))))),
        }
        predicates.append(
            {
                "op": "value_in_range",
                "sample": name,
                "min_nano": str(lo_nano),
                "max_nano": str(hi_nano),
            }
        )

    # Top-level canonical primary band for Rust/WASM eval_apir_v2_conditional_json parity
    if bounds:
        primary_metric = str(bounds[0].name)
        primary_lo = to_nano_i128(Decimal(str(bounds[0].low)))
        primary_hi = to_nano_i128(Decimal(str(bounds[0].high)))
    else:
        primary_metric = "value"
        primary_lo = 0
        primary_hi = 0

    compiled: Dict[str, Any] = {
        "format": "aetheris-apir/v2",
        "schema": "aetheris-apir-v2",
        "mode": "domain_cartridge",
        "domain": domain_name,
        "target": str(target_id),
        "target_generation": int(target_generation),
        "metric": primary_metric,
        "unit": "si",
        "min_nano": str(primary_lo),
        "max_nano": str(primary_hi),
        "max_age_sec": eff_age_s,
        "max_age_nano_s": str(max_age_nano_s),
        "bounds_nano": {
            "flow_min_nano": str(primary_lo),
            "flow_max_nano": str(primary_hi),
            "max_diff_nano": "0",
            "max_age_sec": str(int(eff_age_s)),
        },
        "field_bands_nano": field_bands_nano,
        "predicates": predicates,
        "fsm_states": list(fsm.states) if fsm is not None else [],
        "require_saga": bool(getattr(spec, "require_saga", False)),
    }
    if science_gate is not None:
        compiled["science_gate"] = dict(science_gate)
    return compiled


__all__ = [
    "CrossDomainCouplingBus",
    "PROTECTED_COUPLING_DOMAINS",
    "compile_domain_spec_to_apir_v2",
]
