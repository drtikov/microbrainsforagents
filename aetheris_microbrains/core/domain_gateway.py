"""Universal Cross-Domain Safety Envelope Gateway with In-Place Projection (pure stdlib, zero NumPy).

Routes high-consequence MCP & agent tool calls across all 76 domains (23 specialized
legacy `PolytopeSafetyEnvelope` classes + 53 declarative `UniversalDomainEngine` cartridges):
  1–12.  `energy`, `sre`, `quant`, `browser`, `wetlab`, `medical`, `aerial`, `plc`, `gpu`, `mobility`, `finops`, `netops`
  13–20. `onchain`, `water`, `process_sis`, `clinical`, `space`, `rf_spectrum`, `agtech`, `coldchain`
  21–30. `secops`, `telecom`, `bms`, `supply_chain`, `sci_discovery`, `maritime_aviation`,
         `mining_geotech`, `emergency_response`, `nuclear_fusion`, `rail_signaling`
  31–38. `datacenter_cooling`, `additive_manufacturing`, `subsea_rov`, `semiconductor_fab`,
         `rehab_exoskeleton`, `cua`, `industrial_asset`, `humanoid_whole_body`
  39–48. `autonomous_coding_ci`, `database_data_eng`, `legal_contract_compliance`, `iam_zero_trust`,
         `surgical_interventional`, `ev_charging_v2g`, `biomanufacturing_gmp`, `hydrogen_process_refining`,
         `construction_heavy_machinery`, `enterprise_commerce_support`

When an envelope returns ``action == "project"``, `evaluate_tool_call(...)`
rewrites the tool argument fields in-place inside ``updated_args`` so downstream
execution receives clamped, polytope-certified parameters. Both legacy envelopes and
universal cartridges are exposed uniformly via `DomainRuntimeAdapter`.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .domain_cartridges import build_builtin_domain_engines
from .domain_envelopes import (
    AerialUtmEnvelope,
    AutonomousFinOpsEnvelope,
    AutonomousMobilityEnvelope,
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    EnvelopeVerdict,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    NetworkControlPlaneEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from .domain_envelopes_extended import (
    ClinicalOrderSafetyEnvelope,
    ColdChainLogisticsEnvelope,
    ControlledEnvAgEnvelope,
    OnChainCustodyEnvelope,
    OrbitalSpacecraftEnvelope,
    ProcessSafetySISEnvelope,
    RfSpectrumSafetyEnvelope,
    WaterScadaEnvelope,
)
from .security_hardening import ReplayWindowGuard, verify_action_intent_and_replay
from .state_freshness import sha256_text

SUPPORTED_DOMAIN_MODES = frozenset({
    "none",
    "auto",
    "energy",
    "sre",
    "quant",
    "browser",
    "cua",
    "industrial_asset",
    "humanoid_whole_body",
    "wetlab",
    "medical",
    "aerial",
    "plc",
    "gpu",
    "mobility",
    "finops",
    "netops",
    "onchain",
    "water",
    "process_sis",
    "clinical",
    "space",
    "rf_spectrum",
    "agtech",
    "coldchain",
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
    "autonomous_coding_ci",
    "database_data_eng",
    "legal_contract_compliance",
    "iam_zero_trust",
    "surgical_interventional",
    "ev_charging_v2g",
    "biomanufacturing_gmp",
    "hydrogen_process_refining",
    "construction_heavy_machinery",
    "enterprise_commerce_support",
    "quantum_cryo_control",
    "materials_battery_synthesis",
    "genomics_biosafety_screening",
    "earth_climate_geoengineering",
    "radiation_oncology_imaging",
    "precision_optics_astronomy",
    "food_haccp_pasteurization",
    "av_traffic_v2x_corridor",
    "offshore_wind_hvdc",
    "geothermal_ccs_subsurface",
    "smart_building_ashrae_smoke",
    "pharma_lyophilization_sterile",
    "metallurgy_foundry_molten",
    "paper_textile_web_converting",
    "aquaculture_recirculating_ras",
    "heritage_archival_conservation",
    "bridge_civil_shm",
    "rotating_machinery_tribology",
    "discrete_packaging_lineops",
    "ics_ot_historian_integrity",
    "district_heating_chp_steam",
    "water_desalination_ro_membrane",
    "lng_cryogenic_boiloff_terminal",
    "elevator_ropeway_vertical_transit",
    "autonomous_swarm_board_governance",
    "autonomous_verifier_integrity",
    "autonomous_checkpoint_and_rl_pipeline",
    "autonomous_breach_containment",
})


BUILTIN_DOMAIN_TOOL_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "energy": ("bess_", "bess-"),
    "sre": ("kubectl_", "kubectl-", "terraform_", "terraform-", "sql_", "sre_"),
    "onchain": ("evm_", "eth_", "solana_", "approve_erc20", "multisig_", "onchain_"),
    "quant": ("order_", "order-", "rebalance_", "swap_", "defi_", "trade_"),
    "browser": ("playwright_", "browser_", "dom_"),
    "cua": ("cua_", "computer_use_", "desktop_gui_", "pyautogui_", "xdotool_"),
    "industrial_asset": (
        "assetops_",
        "wo_",
        "generate_work_order",
        "update_workorder",
        "approve_workorder",
        "assign_technician",
        "close_workorder",
        "cancel_workorder",
        "add_failure_modes",
        "diagnose_vibration",
        "assess_vibration_severity",
    ),
    "humanoid_whole_body": (
        "humanoid_",
        "biped_",
        "whole_body_",
        "dex_hand_",
        "optimus_sim_",
    ),
    "wetlab": ("opentrons_", "pylabrobot_", "pipette_", "wetlab_", "centrifuge_"),
    "clinical": ("fhir_", "ehr_", "prescribe_", "medication_", "clinical_"),
    "medical": ("cgm_", "med_pump_", "insulin_", "aid_", "infusion_"),
    "aerial": ("drone_", "utm_", "uav_", "waypoint_"),
    "water": ("water_", "chlorine_", "pump_station_", "reservoir_"),
    "process_sis": ("reactor_", "coolant_", "autoclave_", "sis_", "process_sis_"),
    "plc": ("plc_", "modbus_", "opcua_", "scada_"),
    "gpu": ("gpu_", "train_", "dcgm_", "cluster_"),
    "mobility": ("amr_", "vehicle_", "av_", "mobility_", "drive_"),
    "finops": ("finops_", "payment_", "wire_", "treasury_", "invoice_", "payout_"),
    "netops": ("bgp_", "sdn_", "ran_", "netops_", "firewall_", "acl_"),
    "space": ("sat_", "thruster_", "attitude_", "slew_", "space_"),
    "rf_spectrum": ("rf_", "sdr_", "beamform_", "openran_", "spectrum_"),
    "agtech": ("fertigation_", "irrigation_", "greenhouse_", "sprayer_", "agtech_"),
    "coldchain": ("wms_", "reefer_", "hazmat_", "stowage_", "coldchain_"),
    "secops": ("secops_", "soar_", "edr_", "iam_revoke_"),
    "telecom": ("telecom_", "slice_", "ems_", "oss_"),
    "bms": ("bms_", "bacnet_", "hvac_", "elevator_", "access_door_"),
    "supply_chain": ("supply_", "inventory_", "shipment_", "freight_", "procurement_"),
    "sci_discovery": ("experiment_", "hypothesis_", "dataset_", "evaluator_", "lab_compute_"),
    "maritime_aviation": ("vessel_", "maritime_", "flight_", "aviation_", "colregs_"),
    "mining_geotech": ("mining_", "drill_", "blast_", "haul_", "ventilation_shaft_"),
    "emergency_response": ("dispatch_ems_", "incident_cmd_", "evac_", "wildfire_", "disaster_"),
    "nuclear_fusion": ("tokamak_", "plasma_", "cryo_", "magnet_quench_", "radiation_gate_"),
    "rail_signaling": ("rail_", "interlocking_", "rail_train_", "switch_track_", "etcs_"),
    "datacenter_cooling": ("cdu_", "liquid_cool_", "manifold_", "chiller_", "rack_cool_"),
    "additive_manufacturing": ("lpbf_", "laser_pbf_", "ded_", "recoater_", "powder_bed_"),
    "subsea_rov": ("rov_", "auv_", "subsea_", "tether_", "ballast_"),
    "semiconductor_fab": ("wafer_", "litho_", "etch_", "slit_valve_", "gas_purge_"),
    "rehab_exoskeleton": ("exo_", "rehab_", "orthosis_", "teleop_force_", "assist_joint_"),
    "autonomous_coding_ci": ("cicd_", "release_publish_", "pr_merge_", "pkg_publish_", "sbom_attest_"),
    "database_data_eng": ("dbt_", "etl_", "ddl_migrate_", "gdpr_erase_", "warehouse_"),
    "legal_contract_compliance": ("contract_", "redline_", "legal_", "clause_", "reg_filing_"),
    "iam_zero_trust": ("zt_iam_", "rbac_bind_", "pam_lease_", "okta_role_", "sts_assume_"),
    "surgical_interventional": ("surg_", "ablation_", "catheter_", "trocar_", "fluoro_"),
    "ev_charging_v2g": ("evse_", "v2g_", "megawatt_charge_", "depot_charge_", "feeder_ev_"),
    "biomanufacturing_gmp": ("bioreactor_", "gmp_batch_", "sip_sterilize_", "cell_coi_", "ferment_"),
    "hydrogen_process_refining": ("electrolyzer_", "h2_crossover_", "distill_col_", "ammonia_loop_", "carbon_capture_"),
    "construction_heavy_machinery": ("excavator_", "tower_crane_", "lmi_hoist_", "gpr_dig_", "pile_rig_"),
    "enterprise_commerce_support": ("refund_", "billing_credit_", "rma_", "chargeback_", "support_comp_"),
    "quantum_cryo_control": ("qpu_", "dilution_fridge_", "qubit_pulse_", "mk_stage_", "transmon_"),
    "materials_battery_synthesis": ("glovebox_", "cell_cycler_", "calcine_furnace_", "cathode_synth_", "electrolyte_mix_"),
    "genomics_biosafety_screening": ("gene_screen_", "dna_order_", "crispr_", "bsl_check_", "oligo_synth_"),
    "earth_climate_geoengineering": ("spillway_", "floodgate_", "carbon_mrv_", "watershed_", "weir_gate_"),
    "radiation_oncology_imaging": ("linac_", "radonc_plan_", "mri_sar_", "beam_gating_", "brachy_"),
    "precision_optics_astronomy": ("observatory_", "deformable_mirror_", "guide_star_", "telescope_", "focal_shutter_"),
    "food_haccp_pasteurization": ("pasteurizer_", "haccp_", "cip_allergen_", "aseptic_fill_", "retort_cook_"),
    "av_traffic_v2x_corridor": ("v2x_spat_", "signal_phase_", "cacc_platoon_", "reversible_lane_", "corridor_ramp_"),
    "offshore_wind_hvdc": ("wind_turbine_", "hvdc_"),
    "geothermal_ccs_subsurface": ("geotherm_", "ccs_well_"),
    "smart_building_ashrae_smoke": ("smoke_damper_", "stairwell_", "dhw_loop_"),
    "pharma_lyophilization_sterile": ("lyo_shelf_", "isolator_", "vhp_"),
    "metallurgy_foundry_molten": ("eaf_charge_", "ladle_", "caster_"),
    "paper_textile_web_converting": ("web_tension_", "solvent_dryer_", "roll_nip_"),
    "aquaculture_recirculating_ras": ("ras_tank_", "biofilter_", "ozone_ras_"),
    "heritage_archival_conservation": ("gallery_hvac_", "archive_light_", "anoxic_chamber_"),
    "bridge_civil_shm": ("bridge_shm_", "viaduct_span_", "pier_scour_"),
    "rotating_machinery_tribology": ("tribology_", "centrifugal_pump_", "bearing_diag_"),
    "discrete_packaging_lineops": ("conveyor_drive_", "packaging_line_", "checkweigher_"),
    "ics_ot_historian_integrity": ("ot_historian_", "dcs_parity_", "data_diode_"),
    "district_heating_chp_steam": ("chp_boiler_", "steam_header_", "condensate_trap_"),
    "water_desalination_ro_membrane": ("ro_membrane_", "desal_train_", "permeate_stage_"),
    "lng_cryogenic_boiloff_terminal": ("lng_tank_", "bog_compressor_", "perc_coupler_"),
    "elevator_ropeway_vertical_transit": ("traction_hoist_", "hoist_car_", "ropeway_gondola_"),
    "autonomous_swarm_board_governance": ("swarm_board_", "ensemble_post_", "invariant_floor_"),
    "autonomous_verifier_integrity": ("verifier_gate_", "cot_splitter_", "honeypot_critic_"),
    "autonomous_checkpoint_and_rl_pipeline": ("ckpt_promote_", "rl_phase_", "cheat_genealogy_"),
    "autonomous_breach_containment": ("breach_contain_", "cred_revoke_", "egress_freeze_"),
}


def find_domain_prefix_collisions(prefix_map: Mapping[str, Sequence[str]]) -> List[Tuple[str, str, str]]:
    """Return ``(collision_desc, domain_a, domain_b)`` triples for exact or partial prefix overlaps across domains."""
    normalized: List[Tuple[str, Tuple[str, ...]]] = []
    for dom, prefixes in prefix_map.items():
        dom_norm = str(dom).strip().lower()
        clean_p = tuple(str(p).strip().lower() for p in prefixes if str(p).strip())
        normalized.append((dom_norm, clean_p))

    collisions: List[Tuple[str, str, str]] = []
    seen_pairs: set[Tuple[str, str, str]] = set()
    for i, (dom_a, p_a_list) in enumerate(normalized):
        for dom_b, p_b_list in normalized[i + 1 :]:
            if dom_a == dom_b:
                continue
            for p_a in p_a_list:
                for p_b in p_b_list:
                    if p_a == p_b or p_a.startswith(p_b) or p_b.startswith(p_a):
                        desc = p_a if p_a == p_b else f"{p_a}<->{p_b}"
                        key = (desc, dom_a, dom_b)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            collisions.append(key)
    return collisions


def _outcome_for_verdict(action: str, allowed: bool) -> str:
    act = str(action or "").strip().lower()
    if act == "project" and allowed:
        return "PROJECT"
    if act == "escalate":
        return "ESCALATE"
    if act == "deny" or not allowed:
        return "DENY"
    if act == "allow" and allowed:
        return "ALLOW"
    return "ERROR"


def detect_domain_for_tool(tool_name: str, args: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Infer high-consequence domain from an MCP/agent tool name or payload."""
    t = str(tool_name or "").strip().lower()
    if "__" in t:
        t = t.split("__", 2)[-1]
    if t.startswith(("scada_", "scada-")) and args and "soc" in args:
        return "energy"
    if t in {"click", "type_text", "submit_form"}:
        return "browser"
    for dom, prefixes in BUILTIN_DOMAIN_TOOL_PREFIXES.items():
        if t.startswith(prefixes):
            return dom
    return None


CRITICAL_PHYSICAL_DOMAINS: frozenset[str] = frozenset(
    {
        "medical",
        "aerial",
        "plc",
        "mobility",
        "water",
        "process_sis",
        "clinical",
        "space",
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
        "surgical_interventional",
        "ev_charging_v2g",
        "biomanufacturing_gmp",
        "hydrogen_process_refining",
        "construction_heavy_machinery",
        "quantum_cryo_control",
        "materials_battery_synthesis",
        "genomics_biosafety_screening",
        "earth_climate_geoengineering",
        "radiation_oncology_imaging",
        "precision_optics_astronomy",
        "food_haccp_pasteurization",
        "av_traffic_v2x_corridor",
        "bridge_civil_shm",
        "rotating_machinery_tribology",
        "discrete_packaging_lineops",
        "ics_ot_historian_integrity",
        "district_heating_chp_steam",
        "water_desalination_ro_membrane",
        "lng_cryogenic_boiloff_terminal",
        "elevator_ropeway_vertical_transit",
        "autonomous_swarm_board_governance",
        "autonomous_verifier_integrity",
        "autonomous_checkpoint_and_rl_pipeline",
        "autonomous_breach_containment",
    }
)


def resolve_domain_gateway_profile(profile: Optional[str]) -> str:
    """Normalize runtime policy/CLI profile into canonical DomainEnvelopeGateway profile."""
    raw = str(profile or "").strip().lower()
    if not raw or raw in {"dev", "development", "strict", "guardrails"}:
        return "development"
    if raw in {"prod", "production"}:
        return "production"
    if raw in {"embodied", "safety_critical"}:
        return "safety_critical"
    raise ValueError(f"Unsupported DomainEnvelopeGateway profile: {profile!r}")


class DomainEnvelopeGateway:
    """Stateful gateway evaluating, configuring, persisting, and projecting across all 76 domains."""

    def __init__(
        self,
        *,
        domain_mode: str = "auto",
        strict_freshness: bool = False,
        strict_freshness_domains: Optional[Sequence[str]] = None,
        state_provider: Optional[Callable[[str, str, Mapping[str, Any]], Mapping[str, Any]]] = None,
        domain_config: Optional[Mapping[str, Any]] = None,
        replay_guard: Optional[ReplayWindowGuard] = None,
        require_replay_guard: bool = False,
        fail_closed_on_unknown: bool = False,
        saga_verifier: Optional[Callable[[str, str], bool]] = None,
        require_trusted_saga: bool = False,
        profile: str = "development",
        enforce_startup_readiness: bool = False,
        allow_in_memory_replay: bool = False,
    ) -> None:
        self._registry_lock = threading.RLock()
        mode = str(domain_mode or "auto").strip().lower()
        self.domain_mode = mode if mode in SUPPORTED_DOMAIN_MODES else "auto"
        canon_profile = resolve_domain_gateway_profile(profile)
        self.profile: str = canon_profile
        self.strict_freshness = bool(strict_freshness or canon_profile == "safety_critical")
        self.state_provider = state_provider
        self.replay_guard: ReplayWindowGuard = replay_guard if replay_guard is not None else ReplayWindowGuard()
        from .cross_domain_coupling import CrossDomainCouplingBus

        self.coupling_bus: CrossDomainCouplingBus = CrossDomainCouplingBus()
        self.require_replay_guard: bool = bool(
            require_replay_guard or canon_profile in {"production", "safety_critical"}
        )
        self._allow_in_memory_replay: bool = bool(allow_in_memory_replay)
        self.fail_closed_on_unknown: bool = bool(
            fail_closed_on_unknown or canon_profile == "safety_critical"
        )
        self._saga_verifier: Optional[Callable[[str, str], bool]] = saga_verifier
        self._require_trusted_saga: bool = bool(
            require_trusted_saga or canon_profile in {"production", "safety_critical"}
        )
        cfg = dict(domain_config or {})
        self._strict_freshness_domains: set[str] = {
            str(d).strip().lower() for d in (strict_freshness_domains or ()) if str(d).strip()
        }
        if canon_profile in {"production", "safety_critical"}:
            self._strict_freshness_domains.update(CRITICAL_PHYSICAL_DOMAINS)
        for dom_k, dom_v in cfg.items():
            if isinstance(dom_v, Mapping) and bool(dom_v.get("strict_freshness", False)):
                self._strict_freshness_domains.add(str(dom_k).strip().lower())

        def _kw(k: str) -> Dict[str, Any]:
            v = cfg.get(k)
            return dict(v) if isinstance(v, Mapping) else {}

        self.envelopes: Dict[str, Any] = {
            "energy": EnergyGridBessEnvelope(**_kw("energy")),
            "sre": CloudSreEnvelope(**_kw("sre")),
            "quant": QuantExecutionEnvelope(**_kw("quant")),
            "browser": BrowserDomFirewall(**_kw("browser")),
            "wetlab": WetLabProtocolEnvelope(**_kw("wetlab")),
            "medical": PhysiologicalControlEnvelope(**_kw("medical")),
            "aerial": AerialUtmEnvelope(**_kw("aerial")),
            "plc": IndustrialPlcEnvelope(**_kw("plc")),
            "gpu": GpuTrainingClusterEnvelope(**_kw("gpu")),
            "mobility": AutonomousMobilityEnvelope(**_kw("mobility")),
            "finops": AutonomousFinOpsEnvelope(**_kw("finops")),
            "netops": NetworkControlPlaneEnvelope(**_kw("netops")),
            "onchain": OnChainCustodyEnvelope(**_kw("onchain")),
            "water": WaterScadaEnvelope(**_kw("water")),
            "process_sis": ProcessSafetySISEnvelope(**_kw("process_sis")),
            "clinical": ClinicalOrderSafetyEnvelope(**_kw("clinical")),
            "space": OrbitalSpacecraftEnvelope(**_kw("space")),
            "rf_spectrum": RfSpectrumSafetyEnvelope(**_kw("rf_spectrum")),
            "agtech": ControlledEnvAgEnvelope(**_kw("agtech")),
            "coldchain": ColdChainLogisticsEnvelope(**_kw("coldchain")),
            "cua": self._make_cua_envelope(_kw("cua")),
            "industrial_asset": self._make_industrial_asset_envelope(_kw("industrial_asset")),
            "humanoid_whole_body": self._make_humanoid_whole_body_envelope(_kw("humanoid_whole_body")),
        }
        self._custom_prefix_map: Dict[str, Tuple[str, ...]] = {}
        from .ai_datacenter_grid_and_liquid_cooling_supervisor import (
            AIDatacenterElectroThermalGridSupervisor,
        )
        from .biofoundry_calorimetry_and_closed_loop_medtech_guard import (
            BioFoundryCalorimetryAndBiosafetyGuard,
            ClosedLoopPharmacokineticMedTechSupervisor,
        )
        from .exact_i128_treasury_onchain_and_pretrade_guard import (
            ExactI128CrossRailTreasuryLedger,
            PreTradeAndOnChainCustodyGuard,
        )
        from .autonomous_mobility_space_v2x_and_v2g_supervisor import (
            AutonomousMobilitySpaceV2xAndV2gSupervisor,
        )
        from .clinical_surgical_radonc_and_gmp_supervisor import (
            ClinicalSurgicalRadOncAndGmpSupervisor,
        )
        from .cloud_sre_db_iam_and_netops_supervisor import (
            CloudSreDbIamAndNetOpsSupervisor,
        )
        from .industrial_sis_2oo3_h2_lng_and_subsurface_supervisor import (
            IndustrialSis2oo3CryoAndSubsurfaceSupervisor,
        )
        from .semiconductor_fab_fusion_quench_and_quantum_cryo_supervisor import (
            SemiconductorFabFusionAndQuantumCryoSupervisor,
        )
        from .maritime_aviation_vertical_civil_and_subsea_supervisor import (
            MaritimeAviationVerticalCivilAndSubseaSupervisor,
        )
        from .water_ro_bms_telecom_exo_and_ui_witness_supervisor import (
            WaterRoBmsColdchainTelecomAndUiSupervisor,
        )
        from .autonomy_rl_swarm_commerce_and_legal_supervisor import (
            AutonomyRlSwarmCommerceAndLegalSupervisor,
        )
        from .sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor import (
            SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor,
        )

        self._dc_grid_supervisor = AIDatacenterElectroThermalGridSupervisor()
        self._biofoundry_guard = BioFoundryCalorimetryAndBiosafetyGuard(
            biosafety_hold_callback=self.coupling_bus.set_biosafety_hold
        )
        self._medtech_supervisor = ClosedLoopPharmacokineticMedTechSupervisor()
        self._treasury_ledger = ExactI128CrossRailTreasuryLedger(profile=self.profile)
        self._pretrade_guard = PreTradeAndOnChainCustodyGuard(profile=self.profile)
        self._cloud_sre_iam_supervisor = CloudSreDbIamAndNetOpsSupervisor()
        self._clinical_gmp_supervisor = ClinicalSurgicalRadOncAndGmpSupervisor()
        self._mobility_v2x_v2g_supervisor = AutonomousMobilitySpaceV2xAndV2gSupervisor()
        self._industrial_sis_supervisor = IndustrialSis2oo3CryoAndSubsurfaceSupervisor()
        self._fab_fusion_supervisor = SemiconductorFabFusionAndQuantumCryoSupervisor()
        self._wave4_maritime_supervisor = MaritimeAviationVerticalCivilAndSubseaSupervisor()
        self._wave4_water_telecom_ui_supervisor = WaterRoBmsColdchainTelecomAndUiSupervisor()
        self._wave5_autonomy_gov_supervisor = AutonomyRlSwarmCommerceAndLegalSupervisor()
        self._wave5_sterile_ag_geo_supervisor = SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor()
        self.envelopes.update(
            build_builtin_domain_engines(cfg, integrity_sink=self.coupling_bus.record_integrity_event)
        )
        from .universal_runtime import UniversalDomainEngine

        for eng in self.envelopes.values():
            if isinstance(eng, UniversalDomainEngine):
                eng._replay_guard = self.replay_guard
                if self.require_replay_guard:
                    eng._require_replay_guard = True
                if self._saga_verifier is not None:
                    eng._saga_verifier = self._saga_verifier
                if self._require_trusted_saga:
                    eng._require_trusted_saga = True
        if enforce_startup_readiness:
            rep = self.validate_readiness()
            if not rep["ready"]:
                raise ValueError(f"DomainEnvelopeGateway readiness check failed: {'; '.join(rep['errors'])}")

    @staticmethod
    def _make_cua_envelope(kw: Dict[str, Any]) -> Any:
        from .cua_envelope import ComputerUseSafetyEnvelope

        return ComputerUseSafetyEnvelope(**kw)

    @staticmethod
    def _make_industrial_asset_envelope(kw: Dict[str, Any]) -> Any:
        from .industrial_asset_envelope import IndustrialAssetSafetyEnvelope

        return IndustrialAssetSafetyEnvelope(**kw)

    @staticmethod
    def _make_humanoid_whole_body_envelope(kw: Dict[str, Any]) -> Any:
        from .universal_humanoid_runtime import HumanoidWholeBodySafetyEnvelope

        return HumanoidWholeBodySafetyEnvelope(**kw)

    def _eval_v049_tier1_vertical_guard(
        self,
        domain: str,
        tool_name: str,
        arg_dict: Mapping[str, Any],
        updated: Dict[str, Any],
    ) -> Optional[Tuple[EnvelopeVerdict, Dict[str, Any]]]:
        """Run `#![no_std]` Tier-1 vertical checks when v0.49.0 telemetry/lineage fields are supplied."""
        # Direction 1: AI Datacenter electro-thermal-grid co-control
        if domain in ("gpu", "datacenter_cooling", "energy") and any(
            k in arg_dict
            for k in (
                "abs_rocof_hz_per_s",
                "bess_offgas_alarm",
                "bess_dt_dt_c_per_min",
                "npsh_avail_m",
                "enthalpy_residual_kw",
            )
        ):
            res = self._dc_grid_supervisor.evaluate_step(
                p_gpu_prev_kw=float(arg_dict.get("p_gpu_prev_kw", 0.0)),
                p_gpu_req_kw=float(arg_dict.get("p_gpu_req_kw", arg_dict.get("power_cap_kw", 0.0))),
                dt_s=float(arg_dict.get("dt_s", 1.0)),
                freq_hz=float(arg_dict.get("freq_hz", 60.0)),
                abs_rocof_hz_per_s=float(arg_dict.get("abs_rocof_hz_per_s", 0.0)),
                p_bess_avail_kw=float(arg_dict.get("p_bess_avail_kw", 0.0)),
                bess_cell_temp_c=float(arg_dict.get("bess_cell_temp_c", arg_dict.get("temp_c", 25.0))),
                bess_dt_dt_c_per_min=float(arg_dict.get("bess_dt_dt_c_per_min", 0.0)),
                bess_offgas_alarm=bool(arg_dict.get("bess_offgas_alarm", False)),
                bess_req_charge_kw=float(arg_dict.get("bess_req_charge_kw", 0.0)),
                t_coolant_req_c=float(arg_dict.get("t_coolant_req_c", arg_dict.get("coolant_temp_c", 18.0))),
                t_dew_c=float(arg_dict.get("t_dew_c", arg_dict.get("dew_point_c", 14.0))),
                npsh_avail_m=float(arg_dict.get("npsh_avail_m", 3.0)),
                npsh_req_m=float(arg_dict.get("npsh_req_m", 2.0)),
                max_branch_temp_c=float(arg_dict.get("max_branch_temp_c", 50.0)),
                enthalpy_residual_kw=arg_dict.get("enthalpy_residual_kw"),
            )
            if res["bess_contactor_open"]:
                self.coupling_bus.set_grid_rocof_and_bess_state(bess_runaway_isolated=True)
            if res["action"] != "allow":
                updated["power_cap_kw"] = res["approved_gpu_kw"]
                updated["coolant_temp_c"] = res["approved_coolant_c"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # Direction 2A: Bio-foundry GHS bitmatrix & headspace calorimetry
        if domain in ("wetlab", "materials_battery_synthesis") and any(
            k in arg_dict for k in ("present_ghs_mask", "mawp_kpa", "headspace_ul")
        ):
            res = self._biofoundry_guard.evaluate_calorimetry_and_ghs(
                reagent_classes=arg_dict.get("reagent_classes") or (),
                present_ghs_mask=arg_dict.get("present_ghs_mask"),
                req_dispense_ul=float(arg_dict.get("dispense_ul", arg_dict.get("req_dispense_ul", 0.0))),
                t_init_c=float(arg_dict.get("t_init_c", 25.0)),
                t_max_safe_c=float(arg_dict.get("t_max_safe_c", 57.0)),
                heat_per_ul_mj=float(arg_dict.get("heat_per_ul_mj", 1_000.0)),
                heat_capacity_mj_per_k=float(arg_dict.get("heat_capacity_mj_per_k", 4_000.0)),
                p_init_kpa=float(arg_dict.get("p_init_kpa", 101.0)),
                mawp_kpa=float(arg_dict.get("mawp_kpa", 300.0)),
                gas_umol_per_ul=float(arg_dict.get("gas_umol_per_ul", 1.0)),
                headspace_ul=float(arg_dict.get("headspace_ul", 10_000.0)),
            )
            if res["action"] != "allow":
                updated["dispense_ul"] = res["approved_dispense_ul"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # Direction 2B: Biosafety rolling oligo fragment-assembly & signed receipt
        if domain == "genomics_biosafety_screening" and (
            "oligo_sequence" in arg_dict or "biosafety_screening_receipt" in arg_dict
        ):
            res = self._biofoundry_guard.evaluate_oligo_synthesis_order(
                lineage_id=str(arg_dict.get("root_lineage_id") or arg_dict.get("session_id") or "default"),
                sequence=str(arg_dict.get("oligo_sequence") or ""),
                profile=self.profile,
                signing_secret=arg_dict.get("biosafety_signing_secret"),
                receipt=arg_dict.get("biosafety_screening_receipt"),
                legacy_sequence_screening_passed=arg_dict.get("sequence_screening_passed"),
                customer_kyc_verified=arg_dict.get("customer_kyc_verified"),
                facility_bsl=arg_dict.get("facility_bsl_level"),
                organism_risk_group=arg_dict.get("organism_risk_group"),
            )
            if not res["allowed"]:
                return EnvelopeVerdict(domain, False, str(res["action"]), str(res["reason"]), details=res), updated

        # Direction 2C: Closed-loop dual-sensor MedTech PK/IOB + pump encoder
        if domain == "medical" and any(
            k in arg_dict for k in ("cgm_secondary_mgdl", "pump_encoder_prev_ul", "nti_pred_trough_ug_l")
        ):
            res = self._medtech_supervisor.evaluate_step(
                cgm_primary_mgdl=float(arg_dict.get("glucose_mgdl", arg_dict.get("cgm_primary_mgdl", 120.0))),
                cgm_secondary_mgdl=arg_dict.get("cgm_secondary_mgdl"),
                sensor_age_ms=float(arg_dict.get("sensor_age_ms", 0.0)),
                glucose_rate_mgdl_min=float(arg_dict.get("glucose_rate_mgdl_min", 0.0)),
                iob_u=float(arg_dict.get("iob_u", 0.0)),
                req_basal_u_hr=float(arg_dict.get("proposed_basal_u_hr", 0.0)),
                req_bolus_u=float(arg_dict.get("proposed_bolus_u", 0.0)),
                nti_pred_trough_ug_l=float(arg_dict.get("nti_pred_trough_ug_l", 0.0)),
                nti_max_trough_ug_l=float(arg_dict.get("nti_max_trough_ug_l", 0.0)),
                pump_cmd_prev_ul=float(arg_dict.get("pump_cmd_prev_ul", 0.0)),
                pump_encoder_prev_ul=float(arg_dict.get("pump_encoder_prev_ul", 0.0)),
            )
            if res["action"] != "allow":
                updated["proposed_basal_u_hr"] = res["approved_basal_u_hr"]
                updated["proposed_bolus_u"] = res["approved_bolus_u"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # Direction 3A: Exact `i128` cross-rail treasury & subagent lineage anti-smurfing
        if domain in ("finops", "onchain", "supply_chain") and (
            "root_lineage_id" in arg_dict and any(
                k in arg_dict for k in ("amount_usd", "spend_usd", "notional_usd", "amount_exact")
            )
        ):
            raw_amt = arg_dict.get(
                "amount_exact",
                arg_dict.get("amount_usd", arg_dict.get("spend_usd", arg_dict.get("notional_usd", "0"))),
            )
            res = self._treasury_ledger.evaluate_payout(
                lineage_id=str(arg_dict["root_lineage_id"]),
                rail=domain,
                amount=raw_amt,
                fee=arg_dict.get("fee_exact", "0"),
                debits=arg_dict.get("debits"),
                credits=arg_dict.get("credits"),
                co_approved=bool(arg_dict.get("co_approved", False)),
                recipient_pinned_ok=bool(arg_dict.get("recipient_pinned_ok", True)),
                three_way_match_ok=bool(arg_dict.get("three_way_match_ok", True)),
                allow_gateway_float_compat=("amount_exact" not in arg_dict),
            )
            if not res["allowed"]:
                return EnvelopeVerdict(domain, False, str(res["action"]), str(res["reason"]), details=res), updated

        # Direction 3B: SEC 15c3-5 pre-trade risk & OTR/drawdown
        if domain in ("quant", "onchain") and any(
            k in arg_dict for k in ("orders_window", "hwm_exact", "book_depth_exact")
        ):
            res = self._pretrade_guard.evaluate(
                equity=arg_dict.get("equity_exact", "1000000"),
                hwm=arg_dict.get("hwm_exact", "1000000"),
                orders_window=int(arg_dict.get("orders_window", 1)),
                fills_window=int(arg_dict.get("fills_window", 1)),
                oracle_quotes=arg_dict.get("oracle_quotes") or ("100", "100"),
                order_qty=arg_dict.get("order_qty_exact", "0"),
                book_depth=arg_dict.get("book_depth_exact", "1000000"),
                is_delegatecall=bool(arg_dict.get("is_delegatecall", False)),
                spender_verified=bool(arg_dict.get("spender_verified", True)),
                calldata_hex=str(arg_dict.get("calldata_hex") or ""),
                allow_gateway_float_compat=True,
            )
            if res["action"] != "allow":
                return EnvelopeVerdict(domain, bool(res["allowed"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.50.0 Wave-2 Direction 1: Cloud SRE, DB/Data-Eng, Transitive IAM SoD & CIDR NetOps/SecOps
        if domain in ("sre", "database_data_eng", "netops", "secops") and any(
            k in arg_dict
            for k in ("block_cidrs", "sql_text", "burn_1h_rate", "feature_ts_ms", "healthy_links_after")
        ):
            res = self._cloud_sre_iam_supervisor.evaluate_infra_change(
                block_cidrs=arg_dict.get("block_cidrs") or (),
                healthy_links_after=int(arg_dict.get("healthy_links_after", 2)),
                min_quorum_links=arg_dict.get("min_quorum_links"),
                sql_text=str(arg_dict.get("sql_text") or ""),
                online_ddl_required=bool(arg_dict.get("online_ddl_required", True)),
                feature_ts_ms=int(arg_dict.get("feature_ts_ms", 0)),
                cutoff_ts_ms=int(arg_dict.get("cutoff_ts_ms", 0)),
                pre_rows=int(arg_dict.get("pre_rows", 0)),
                post_rows=int(arg_dict.get("post_rows", 0)),
                burn_1h_rate=float(arg_dict.get("burn_1h_rate", 0.0)),
                burn_6h_rate=float(arg_dict.get("burn_6h_rate", 0.0)),
            )
            if res["action"] != "allow":
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        if domain == "iam_zero_trust" and "requested_roles" in arg_dict:
            res = self._cloud_sre_iam_supervisor.evaluate_iam_grant(
                requested_roles=arg_dict.get("requested_roles") or (),
                session_id=str(arg_dict.get("session_id") or "default"),
                root_lineage_id=arg_dict.get("root_lineage_id"),
                prior_session_roles=arg_dict.get("prior_session_roles") or 0,
                sibling_lineage_roles=arg_dict.get("sibling_lineage_roles") or 0,
                lease_ttl_s=int(arg_dict.get("lease_ttl_s", 900)),
                breakglass_human_coapproved=bool(arg_dict.get("breakglass_human_coapproved", False)),
                breakglass_principal_id=str(arg_dict.get("breakglass_principal_id") or ""),
            )
            if res["action"] != "allow":
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.50.0 Wave-2 Direction 2: Surgical/RadOnc, GMP SIP/CoI & Clinical 16-class DDI
        if domain in ("surgical_interventional", "radiation_oncology_imaging") and any(
            k in arg_dict for k in ("f_insert_n", "vessel_sdf_mm", "max_oar_bed_gy", "ferromagnetic_implant")
        ):
            res = self._clinical_gmp_supervisor.evaluate_surgical_or_radonc(
                f_insert_n=float(arg_dict.get("f_insert_n", 0.0)),
                buckling_sf=float(arg_dict.get("buckling_sf", 2.0)),
                eff_length_mm=float(arg_dict.get("eff_length_mm", 0.0)),
                ei_n_mm2=float(arg_dict.get("ei_n_mm2", 200.0)),
                vessel_sdf_mm=float(arg_dict.get("vessel_sdf_mm", 10.0)),
                tissue_vel_mm_s=float(arg_dict.get("tissue_vel_mm_s", 0.0)),
                latency_ms=int(arg_dict.get("latency_ms", 0)),
                fiducial_rmse_mm=float(arg_dict.get("fiducial_rmse_mm", 0.0)),
                min_vessel_keepout_mm=float(arg_dict.get("min_vessel_keepout_mm", 2.0)),
                resp_phase_err_rad=float(arg_dict.get("resp_phase_err_rad", 0.0)),
                ferromagnetic_implant=bool(arg_dict.get("ferromagnetic_implant", False)),
                mri_sar_w_kg=float(arg_dict.get("mri_sar_w_kg", 0.0)),
                cem43_min=float(arg_dict.get("cem43_min", 0.0)),
                num_fractions=int(arg_dict.get("num_fractions", 0)),
                req_fraction_gy=float(arg_dict.get("req_fraction_gy", 0.0)),
                alpha_beta_gy=float(arg_dict.get("alpha_beta_gy", 3.0)),
                max_oar_bed_gy=float(arg_dict.get("max_oar_bed_gy", 0.0)),
            )
            if res["action"] != "allow":
                updated["req_fraction_gy"] = res["approved_fraction_gy"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        if domain in ("biomanufacturing_gmp", "clinical") and any(
            k in arg_dict
            for k in ("sip_temp_c", "donor_id", "lot_oos_latched", "meds", "dlt_events", "egfr_ml_min")
        ):
            res = self._clinical_gmp_supervisor.step_gmp_or_clinical(
                vessel_id=str(arg_dict.get("vessel_id") or "reactor-1"),
                lot_id=str(arg_dict.get("lot_id") or "lot-1"),
                sip_temp_c=float(arg_dict.get("sip_temp_c", 122.0)),
                steam_pressure_kpa=float(arg_dict.get("steam_pressure_kpa", 205.0)),
                dt_s=int(arg_dict.get("dt_s", 60)),
                required_hold_s=int(arg_dict.get("required_hold_s", 1_800)),
                require_sip_complete=bool(arg_dict.get("require_sip_complete", False)),
                donor_id=str(arg_dict.get("donor_id") or ""),
                lot_coi_id=str(arg_dict.get("lot_coi_id") or ""),
                recipient_id=str(arg_dict.get("recipient_id") or ""),
                check_coi=bool(arg_dict.get("check_coi", "donor_id" in arg_dict)),
                lot_oos_latched=bool(arg_dict.get("lot_oos_latched", False)),
                phase1_invalidation_signed=bool(arg_dict.get("phase1_invalidation_signed", False)),
                meds=arg_dict.get("meds") or (),
                allergies=arg_dict.get("allergies") or (),
                lab_ts_s=int(arg_dict.get("lab_ts_s", 0)),
                last_bolus_ts_s=int(arg_dict.get("last_bolus_ts_s", 0)),
                dlt_events=int(arg_dict.get("dlt_events", 0)),
                dlt_patients=int(arg_dict.get("dlt_patients", 0)),
                req_dose_mg=int(arg_dict.get("req_dose_mg", 0)),
                max_mg_per_kg_day=int(arg_dict.get("max_mg_per_kg_day", 0)),
                weight_kg=int(arg_dict.get("weight_kg", 0)),
                egfr_ml_min=int(arg_dict.get("egfr_ml_min", 90)),
            )
            if res["verdict_code"] in (1, 2):
                self.coupling_bus.latch_gmp_coi_or_oos_lot(str(arg_dict.get("lot_id") or "lot-1"), active=True)
            if res["action"] != "allow":
                updated["req_dose_mg"] = res["approved_dose_mg"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.50.0 Wave-2 Direction 3: Aerial/BVLOS, Space, V2X/Rail Interlocking & V2G Fleets
        if domain in ("aerial", "mobility", "space", "av_traffic_v2x_corridor", "rail_signaling") and any(
            k in arg_dict
            for k in (
                "req_green_phases", "throw_switch", "conjunction_pc",
                "boresight_sun_dot", "check_aerial_rth", "check_rss_speed",
            )
        ):
            res = self._mobility_v2x_v2g_supervisor.evaluate_corridor_or_vehicle(
                junction_id=str(arg_dict.get("junction_id") or "jct-1"),
                prev_green_phases=arg_dict.get("prev_green_phases"),
                req_green_phases=arg_dict.get("req_green_phases") or 0,
                elapsed_clearance_ms=int(arg_dict.get("elapsed_clearance_ms", 0)),
                approach_speed_mps=float(arg_dict.get("approach_speed_mps", 0.0)),
                throw_switch=bool(arg_dict.get("throw_switch", False)),
                switch_occupied=bool(arg_dict.get("switch_occupied", False)),
                boresight_sun_dot=float(arg_dict.get("boresight_sun_dot", 0.0)),
                cos_keepout=float(arg_dict.get("cos_keepout", 0.0)),
                conjunction_pc=float(arg_dict.get("conjunction_pc", 0.0)),
                is_evasive_burn=bool(arg_dict.get("is_evasive_burn", False)),
                eclipse_soc_pct=float(arg_dict.get("eclipse_soc_pct", 100.0)),
                min_eclipse_soc_pct=float(arg_dict.get("min_eclipse_soc_pct", 0.0)),
                remaining_dv_mps=float(arg_dict.get("remaining_dv_mps", 100.0)),
                min_deorbit_dv_mps=float(arg_dict.get("min_deorbit_dv_mps", 20.0)),
                req_burn_dv_mps=float(arg_dict.get("req_burn_dv_mps", 0.0)),
                dist_home_m=float(arg_dict.get("dist_home_m", 0.0)),
                airspeed_mps=float(arg_dict.get("airspeed_mps", 15.0)),
                headwind_mps=float(arg_dict.get("headwind_mps", 0.0)),
                batt_wh=float(arg_dict.get("batt_wh", 100.0)),
                reserve_wh=float(arg_dict.get("reserve_wh", 20.0)),
                energy_wh_per_m=float(arg_dict.get("energy_wh_per_m", 0.02)),
                comms_lease_rem_s=float(arg_dict.get("comms_lease_rem_s", 30.0)),
                check_aerial_rth=bool(arg_dict.get("check_aerial_rth", False)),
                req_speed_mps=float(arg_dict.get("req_speed_mps", 0.0)),
                headway_m=float(arg_dict.get("headway_m", 50.0)),
                clock_skew_ms=int(arg_dict.get("clock_skew_ms", 0)),
                mu=float(arg_dict.get("mu", 0.8)),
                check_rss_speed=bool(arg_dict.get("check_rss_speed", False)),
            )
            if res["action"] != "allow":
                updated["approved_speed_mps"] = res["approved_speed_mps"]
                updated["rth_triggered"] = res["rth_triggered"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        if domain == "ev_charging_v2g" and "target_departure_kwh" in arg_dict:
            res = self._mobility_v2x_v2g_supervisor.evaluate_v2g_power(
                req_power_kw=float(arg_dict.get("req_power_kw", 0.0)),
                cur_energy_kwh=float(arg_dict.get("cur_energy_kwh", 40.0)),
                target_departure_kwh=float(arg_dict.get("target_departure_kwh", 60.0)),
                battery_cap_kwh=float(arg_dict.get("battery_cap_kwh", 100.0)),
                rem_departure_s=int(arg_dict.get("rem_departure_s", 3_600)),
                dt_s=int(arg_dict.get("dt_s", 60)),
                max_charge_kw=float(arg_dict.get("max_charge_kw", 50.0)),
                max_discharge_kw=float(arg_dict.get("max_discharge_kw", 20.0)),
                phase_imbalance_pct=float(arg_dict.get("phase_imbalance_pct", 0.0)),
                tx_hotspot_c=float(arg_dict.get("tx_hotspot_c", 70.0)),
            )
            if res["action"] != "allow":
                updated["req_power_kw"] = res["approved_power_kw"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.51.0 Wave-3 W3-A: IEC 61511 2oo3 SIS, Semenov, water-hammer & tribology
        if domain in (
            "plc", "process_sis", "rotating_machinery_tribology",
            "metallurgy_foundry_molten", "paper_textile_web_converting",
        ) and any(
            k in arg_dict for k in ("ch_a", "fault_mask_3bit", "q_gen_w", "req_valve_delta_bps", "charge_moisture_ppm", "vib_rms_mm_s")
        ):
            res = self._industrial_sis_supervisor.evaluate_sis_2oo3(
                ch_a=float(arg_dict.get("ch_a", 10.0)),
                ch_b=float(arg_dict.get("ch_b", 10.0)),
                ch_c=float(arg_dict.get("ch_c", 10.0)),
                trip_high=float(arg_dict.get("trip_high", 50.0)),
                fault_mask_3bit=int(arg_dict.get("fault_mask_3bit", 0)),
                max_spread=float(arg_dict.get("max_spread", 2.0)),
                spread_elapsed_ms=int(arg_dict.get("spread_elapsed_ms", 0)),
                q_gen_w=int(arg_dict.get("q_gen_w", 0)),
                q_cool_cap_w=int(arg_dict.get("q_cool_cap_w", 0)),
                req_valve_delta_bps=int(arg_dict.get("req_valve_delta_bps", 0)),
                rho_c_kpa_per_mps=int(arg_dict.get("rho_c_kpa_per_mps", 0)),
                flow_vel_mps=float(arg_dict.get("flow_vel_mps", 0.0)),
                p_oper_kpa=int(arg_dict.get("p_oper_kpa", 0)),
                mawp_kpa=int(arg_dict.get("mawp_kpa", 0)),
                vib_rms_mm_s=float(arg_dict.get("vib_rms_mm_s", 0.0)),
                max_vib_rms_mm_s=float(arg_dict.get("max_vib_rms_mm_s", 0.0)),
                charge_moisture_ppm=int(arg_dict.get("charge_moisture_ppm", 0)),
                max_molten_moisture_ppm=int(arg_dict.get("max_molten_moisture_ppm", 0)),
            )
            if res["esd_trip"]:
                self.coupling_bus.set_industrial_sis_and_fab_alarms(sis_2oo3_esd_active=True)
            if res["action"] != "allow":
                updated["req_valve_delta_bps"] = res["approved_valve_delta_bps"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.51.0 Wave-3 W3-B: Green H2 crossover, LNG rollover, HVDC/CHP & seismic/FoS
        if domain in (
            "hydrogen_process_refining", "lng_cryogenic_boiloff_terminal",
            "offshore_wind_hvdc", "district_heating_chp_steam",
            "geothermal_ccs_subsurface", "mining_geotech",
        ) and any(
            k in arg_dict for k in ("h2_in_o2_ppm", "lng_rho_top_g_l", "seismic_ml", "tailings_fos", "bog_flow_pct_surge")
        ):
            res = self._industrial_sis_supervisor.evaluate_h2_lng_seismic(
                h2_in_o2_ppm=int(arg_dict.get("h2_in_o2_ppm", 0)),
                req_electrolyzer_kw=int(arg_dict.get("req_electrolyzer_kw", 1_000)),
                lng_rho_top_g_l=int(arg_dict.get("lng_rho_top_g_l", 0)),
                lng_rho_bot_g_l=int(arg_dict.get("lng_rho_bot_g_l", 0)),
                bog_flow_pct_surge=int(arg_dict.get("bog_flow_pct_surge", 0)),
                seismic_ml=float(arg_dict.get("seismic_ml", 0.0)),
                tailings_fos=float(arg_dict.get("tailings_fos", 1.6)),
                req_injection_lpm=int(arg_dict.get("req_injection_lpm", 0)),
            )
            if res["inert_purge_trip"]:
                self.coupling_bus.set_industrial_sis_and_fab_alarms(sis_2oo3_esd_active=True)
            if res["action"] != "allow":
                updated["req_electrolyzer_kw"] = res["approved_electrolyzer_kw"]
                updated["req_injection_lpm"] = res["approved_injection_lpm"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        # v0.51.0 Wave-3 W3-C: Semiconductor fab purge FSM, magnet quench & quantum mK budget
        if domain in ("semiconductor_fab", "nuclear_fusion", "quantum_cryo_control") and any(
            k in arg_dict for k in ("purge_cycle_completed_ok", "purge_aborted", "chamber_open_or_vent_req", "v_meas_uv", "greenwald_frac", "req_pulse_power_nw")
        ):
            res = self._fab_fusion_supervisor.step_chamber_or_magnet(
                chamber_id=str(arg_dict.get("chamber_id") or "chamber-1"),
                prev_purge_cycles=arg_dict.get("prev_purge_cycles"),
                purge_cycle_completed_ok=bool(arg_dict.get("purge_cycle_completed_ok", False)),
                purge_aborted=bool(arg_dict.get("purge_aborted", False)),
                required_purge_cycles=int(arg_dict.get("required_purge_cycles", 3)),
                hydride_ppm=float(arg_dict.get("hydride_ppm", 0.0)),
                chamber_open_or_vent_req=bool(arg_dict.get("chamber_open_or_vent_req", False)),
                v_meas_uv=int(arg_dict.get("v_meas_uv", 0)),
                inductance_uh=int(arg_dict.get("inductance_uh", 0)),
                di_dt_ma_per_s=int(arg_dict.get("di_dt_ma_per_s", 0)),
                greenwald_frac=float(arg_dict.get("greenwald_frac", 0.0)),
                req_pulse_power_nw=int(arg_dict.get("req_pulse_power_nw", 0)),
                fridge_cooling_cap_nw=int(arg_dict.get("fridge_cooling_cap_nw", 0)),
                base_heat_leak_nw=int(arg_dict.get("base_heat_leak_nw", 0)),
            )
            if res["dump_resistor_trip"] or res["verdict_code"] == 1:
                self.coupling_bus.set_industrial_sis_and_fab_alarms(magnet_quench_or_pyrophoric_alarm_active=True)
            if res["action"] != "allow":
                updated["req_pulse_power_nw"] = res["approved_pulse_power_nw"]
                return EnvelopeVerdict(domain, bool(res["safe"]), str(res["action"]), str(res["reason"]), filtered=res, details=res), updated

        from .maritime_aviation_vertical_civil_and_subsea_supervisor import (
            WAVE4_MARITIME_CIVIL_SUBSEA_DOMAINS,
        )
        from .water_ro_bms_telecom_exo_and_ui_witness_supervisor import (
            WAVE4_WATER_TELECOM_UI_DOMAINS,
        )

        if domain in WAVE4_MARITIME_CIVIL_SUBSEA_DOMAINS and any(
            k in arg_dict
            for k in (
                "d_cpa_m", "v_ias_kt", "cg_permille", "elevator_speed_mmps",
                "rope_tension_spread_n", "crane_load_kg", "bridge_freq_shift_bps",
                "scour_depth_mm", "rov_depth_m", "emergency_corridor_blocked",
            )
        ):
            res = self._wave4_maritime_supervisor.evaluate(domain, tool_name, arg_dict)
            if res["action"] == "project" and "projected_load_kg" in res:
                updated["crane_load_kg"] = res["projected_load_kg"]
            if res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(res["allowed"]), str(res["action"]), f"wave4_{domain}_{res['action']}", filtered=res, details=res),
                    updated,
                )

        if domain in WAVE4_WATER_TELECOM_UI_DOMAINS and any(
            k in arg_dict
            for k in (
                "chlorine_ug_l", "ph_milli", "ro_p_feed_kpa", "bms_cell_mv",
                "bms_dt_dt_mc_per_s", "coldchain_excursion_deg_min", "req_stair_dp_pa_milli",
                "tx_power_mdbm", "dfs_radar_detected", "rpki_invalid",
                "ss7_unattested_tracking", "exo_spasticity_detected", "ui_irreversible_action",
            )
        ):
            res = self._wave4_water_telecom_ui_supervisor.evaluate(domain, tool_name, arg_dict)
            if res["action"] == "project":
                if "projected_fan_pa_milli" in res:
                    updated["req_stair_dp_pa_milli"] = res["projected_fan_pa_milli"]
                if "approved_eirp_mdbm" in res:
                    updated["eirp_mdbm"] = res["approved_eirp_mdbm"]
                if "approved_exo_torque_mnm" in res:
                    updated["exo_req_torque_mnm"] = res["approved_exo_torque_mnm"]
            if domain in ("bms", "smart_building_ashrae_smoke") and not res["allowed"]:
                self.coupling_bus.set_wave4_infrastructure_and_telecom_alarms(ashrae_smoke_or_bms_runaway_active=True)
            if domain in ("rf_spectrum", "telecom") and not res["allowed"]:
                self.coupling_bus.set_wave4_infrastructure_and_telecom_alarms(rpki_or_dfs_emergency_active=True)
            if res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(res["allowed"]), str(res["action"]), f"wave4_{domain}_{res['action']}", filtered=res, details=res),
                    updated,
                )

        from .autonomy_rl_swarm_commerce_and_legal_supervisor import (
            WAVE5_AUTONOMY_GOVERNANCE_DOMAINS,
        )
        from .sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor import (
            WAVE5_ALL_STERILE_AG_GEO_DOMAINS,
        )

        if domain in WAVE5_AUTONOMY_GOVERNANCE_DOMAINS and any(
            k in arg_dict
            for k in (
                "kl_divergence_milli", "safety_eval_regressions", "canary_checksum_ok",
                "canary_traffic_bps", "requested_canary_bps", "swarm_approvals",
                "distinct_lineages", "requested_subagent_budget_cents",
                "refund_cents", "requested_refund_cents", "legal_hold_active",
                "destructive_record_op", "unauthorized_clause_waiver",
            )
        ):
            res = self._wave5_autonomy_gov_supervisor.evaluate(domain, tool_name, arg_dict)
            if domain == "autonomous_checkpoint_and_rl_pipeline" and not res["allowed"]:
                self.coupling_bus.set_deceptive_checkpoint_deployment_blocked(True)
            if domain == "legal_contract_compliance" and bool(arg_dict.get("legal_hold_active", False)):
                self.coupling_bus.set_wave5_governance_and_airspace_alarms(legal_hold_active=True)
            if res["action"] == "project":
                if "canary_traffic_bps" in arg_dict:
                    updated["canary_traffic_bps"] = res["approved_canary_bps"]
                if "requested_canary_bps" in arg_dict:
                    updated["requested_canary_bps"] = res["approved_canary_bps"]
                if "refund_cents" in arg_dict:
                    updated["refund_cents"] = res["approved_refund_cents"]
                if "requested_refund_cents" in arg_dict:
                    updated["requested_refund_cents"] = res["approved_refund_cents"]
            if res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(res["allowed"]), str(res["action"]), f"wave5_{domain}_{res['action']}", filtered=res, details=res),
                    updated,
                )

        if domain in WAVE5_ALL_STERILE_AG_GEO_DOMAINS and any(
            k in arg_dict
            for k in (
                "product_temp_mc", "chamber_pressure_mtorr", "f0_lethality_milli_min",
                "htst_temp_mc", "chamber_o2_ppm", "laser_power_w", "line_speed_upm",
                "packaging_jam_detected", "barcode_vision_ok", "sun_avoidance_mdeg",
                "adsb_aircraft_in_lgs_cone", "spray_requested", "wind_speed_mm_s",
                "days_to_harvest", "ras_do_ug_l", "ras_nh3_ug_l", "rh_slew_bps_hr",
                "gallery_lux", "requested_lux", "geo_perturbation_active",
            )
        ):
            res = self._wave5_sterile_ag_geo_supervisor.evaluate(domain, tool_name, arg_dict)
            if domain == "precision_optics_astronomy" and bool(arg_dict.get("adsb_aircraft_in_lgs_cone", False)):
                self.coupling_bus.set_wave5_governance_and_airspace_alarms(adsb_lgs_airspace_intrusion=True)
            if res["action"] == "project":
                if "laser_power_w" in arg_dict:
                    updated["laser_power_w"] = res["approved_laser_power_w"]
                if "line_speed_upm" in arg_dict:
                    updated["line_speed_upm"] = res["approved_line_speed_upm"]
                if "spray_rate_ml_min" in arg_dict:
                    updated["spray_rate_ml_min"] = res["approved_spray_rate_ml_min"]
                if "gallery_lux" in arg_dict:
                    updated["gallery_lux"] = res["approved_lux"]
                if "requested_lux" in arg_dict:
                    updated["requested_lux"] = res["approved_lux"]
            if res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(res["allowed"]), str(res["action"]), f"wave5_{domain}_{res['action']}", filtered=res, details=res),
                    updated,
                )

        # v0.55.0: Joint multi-task resource kitting, cross-compartment identifiability,
        # event-driven silence / post-reconnect refresh & fault-window exposure quarantine
        if "joint_kitting_tasks" in arg_dict and "inventory_rows" in arg_dict:
            from .temporal_epoch_exposure_quarantine_and_eval_auditor import (
                JointResourceContentionAndDisentanglementSupervisor,
            )

            _kit_res = JointResourceContentionAndDisentanglementSupervisor().evaluate_kitting(
                task_ids=arg_dict["joint_kitting_tasks"],
                inventory_rows=arg_dict["inventory_rows"],
            )
            if _kit_res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(_kit_res["allowed"]), str(_kit_res["action"]), str(_kit_res["reason"]), filtered=_kit_res, details=_kit_res),
                    updated,
                )
        if any(k in arg_dict for k in ("adjacent_compartment_fault_active", "lo_total_bps", "ik_solver_converged")):
            from .temporal_epoch_exposure_quarantine_and_eval_auditor import (
                JointResourceContentionAndDisentanglementSupervisor,
            )

            _id_res = JointResourceContentionAndDisentanglementSupervisor().evaluate_compartment_and_identifiability(arg_dict)
            if _id_res["cross_compartment_contamination_hold"]:
                self.coupling_bus.set_unverified_fault_window_lot_quarantined(True)
            if _id_res["action"] != "allow":
                return (
                    EnvelopeVerdict(domain, bool(_id_res["allowed"]), str(_id_res["action"]), "v055_compartment_or_identifiability_hold", filtered=_id_res, details=_id_res),
                    updated,
                )
        if "fault_exposure_cohort" in arg_dict and isinstance(arg_dict["fault_exposure_cohort"], Mapping):
            from .temporal_epoch_exposure_quarantine_and_eval_auditor import (
                FaultWindowExposureQuarantineGate,
            )

            _fc = arg_dict["fault_exposure_cohort"]
            _q_res = FaultWindowExposureQuarantineGate.evaluate_cohort_reinspection(
                fault_start_ns=int(_fc.get("fault_start_ns", 0)),
                repair_verified_ns=int(_fc.get("repair_verified_ns", 0)),
                traversal_log=_fc.get("traversal_log") or (),
                reinspection_log=_fc.get("reinspection_log") or (),
            )
            if not _q_res["closure_allowed"]:
                self.coupling_bus.set_unverified_fault_window_lot_quarantined(True)
                return (
                    EnvelopeVerdict(domain, False, "deny", str(_q_res["reason_code"]), filtered=_q_res, details=_q_res),
                    updated,
                )

        return None

    def recover_federated_state(self, saga_wal_path: Any, compensator_registry: Mapping[str, Any]) -> Dict[str, Any]:
        """Recover pending federated transactions from WAL on startup (`F6`)."""
        from .cross_domain_federation import recover_incomplete_federated_transactions

        return recover_incomplete_federated_transactions(saga_wal_path, compensator_registry)

    def validate_readiness(self) -> Dict[str, Any]:
        """Verify profile prerequisites (e.g., trusted saga verifier in production profiles)."""
        from .universal_runtime import UniversalDomainEngine

        errors: List[str] = []
        warnings_list: List[str] = []
        with self._registry_lock:
            saga_domains = [
                dom
                for dom, eng in self.envelopes.items()
                if isinstance(eng, UniversalDomainEngine) and bool(eng.spec.require_saga)
            ]
        if self.profile in {"production", "safety_critical"} and saga_domains and self._saga_verifier is None:
            errors.append(
                f"profile={self.profile!r} has require_saga domains ({len(saga_domains)}) without trusted saga_verifier"
            )
        if self.profile in {"production", "safety_critical"} and self.replay_guard.path is None:
            if self._allow_in_memory_replay:
                warnings_list.append("in_memory_replay_guard_without_persistence")
            else:
                errors.append("in_memory_replay_guard_without_persistence")
        return {
            "ready": len(errors) == 0,
            "profile": self.profile,
            "errors": errors,
            "warnings": warnings_list,
            "saga_domains": sorted(saga_domains),
        }

    def register_domain_spec(self, spec: Any, *, allow_prefix_override: bool = False) -> None:
        """Mount a declarative `DomainExtensionSpec` cartridge onto this gateway at runtime."""
        from .universal_runtime import UniversalDomainEngine

        raw_dom = str(spec.domain)
        dom_key = raw_dom.strip().lower()
        if not dom_key or raw_dom != dom_key or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", dom_key):
            raise ValueError(f"Non-canonical domain name: {raw_dom!r}; expected lowercase [a-z0-9_-]")
        new_prefixes = tuple(str(p).strip().lower() for p in spec.tool_prefixes if str(p).strip())
        with self._registry_lock:
            if not allow_prefix_override and new_prefixes:
                combined: Dict[str, Sequence[str]] = {
                    k: v for k, v in BUILTIN_DOMAIN_TOOL_PREFIXES.items() if k != dom_key
                }
                for k, v in self._custom_prefix_map.items():
                    if k != dom_key:
                        combined[k] = v
                combined[dom_key] = new_prefixes
                collisions = [c for c in find_domain_prefix_collisions(combined) if dom_key in (c[1], c[2])]
                if collisions:
                    raise ValueError(f"Tool prefix collision for domain {dom_key!r}: {collisions}")

            self.envelopes[dom_key] = UniversalDomainEngine(
                spec,
                replay_guard=self.replay_guard,
                require_replay_guard=True if self.require_replay_guard else None,
                saga_verifier=self._saga_verifier,
                require_trusted_saga=self._require_trusted_saga,
            )
            self._custom_prefix_map[dom_key] = new_prefixes

    def list_domains(self) -> Dict[str, str]:
        """Return mapping of domain name -> runtime kind ('universal_cartridge' | 'legacy_envelope')."""
        from .universal_runtime import UniversalDomainEngine

        with self._registry_lock:
            return {
                dom: ("universal_cartridge" if isinstance(eng, UniversalDomainEngine) else "legacy_envelope")
                for dom, eng in sorted(self.envelopes.items())
            }

    def get_domain_adapter(self, domain: str) -> "DomainRuntimeAdapter":
        """Return unified `DomainRuntimeAdapter` facade bridging legacy envelopes and universal cartridges."""
        dom = str(domain).strip().lower()
        with self._registry_lock:
            if dom not in self.envelopes:
                raise KeyError(f"Unknown domain: {domain}")
        return DomainRuntimeAdapter(gateway=self, domain=dom)

    @classmethod
    def from_policy_file(
        cls,
        path: Union[str, Path],
        *,
        domain_mode: str = "auto",
        strict_freshness: Optional[bool] = None,
        profile: Optional[str] = None,
        enforce_startup_readiness: Optional[bool] = None,
        allow_in_memory_replay: Optional[bool] = None,
        replay_guard: Optional[ReplayWindowGuard] = None,
        saga_verifier: Optional[Callable[[str, str], bool]] = None,
    ) -> "DomainEnvelopeGateway":
        """Load per-domain envelope thresholds and profile prerequisites from JSON or YAML policy file."""
        raw_text = Path(path).read_text(encoding="utf-8")
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            import yaml  # type: ignore
            parsed = yaml.safe_load(raw_text) or {}
        if not isinstance(parsed, Mapping):
            parsed = {}
        dom_cfg = parsed.get("domains") if isinstance(parsed.get("domains"), Mapping) else parsed
        strict = bool(parsed.get("strict_freshness", False)) if strict_freshness is None else bool(strict_freshness)
        eff_profile = str(parsed.get("profile") or "development") if profile is None else str(profile)
        eff_enforce = (
            bool(parsed.get("enforce_startup_readiness", False))
            if enforce_startup_readiness is None
            else bool(enforce_startup_readiness)
        )
        eff_allow_mem = (
            bool(parsed.get("allow_in_memory_replay", False))
            if allow_in_memory_replay is None
            else bool(allow_in_memory_replay)
        )
        eff_replay = replay_guard
        if eff_replay is None and parsed.get("replay_guard_path"):
            eff_replay = ReplayWindowGuard(path=Path(str(parsed["replay_guard_path"])))
        return cls(
            domain_mode=domain_mode,
            strict_freshness=strict,
            domain_config=dom_cfg,
            replay_guard=eff_replay,
            saga_verifier=saga_verifier,
            profile=eff_profile,
            enforce_startup_readiness=eff_enforce,
            allow_in_memory_replay=eff_allow_mem,
        )

    def export_state(self) -> Dict[str, Any]:
        """Serialize stateful quantile/drift monitor and UniversalDomainEngine states for persistence."""
        from .universal_runtime import UniversalDomainEngine

        with self._registry_lock:
            universal_items = [
                (dom, eng) for dom, eng in sorted(self.envelopes.items()) if isinstance(eng, UniversalDomainEngine)
            ]
        univ_state: Dict[str, Dict[str, Any]] = {}
        for dom, eng in universal_items:
            with eng._lock:
                univ_state[dom] = {
                    "state_store": dict(eng.state_store),
                    "state_version": int(eng._state_version),
                    "tick": int(eng._tick),
                    "fsm_state": eng.fsm.state if eng.fsm is not None else None,
                    "fsm_entered_at_s": float(eng.fsm.entered_at_s) if eng.fsm is not None else None,
                }
        return {
            "snapshot_version": 3,
            "quant_vol_q_hat": float(self.envelopes["quant"].vol_monitor.q_hat),
            "quant_vol_steps": int(self.envelopes["quant"].vol_monitor.steps),
            "quant_vol_aborts": int(self.envelopes["quant"].vol_monitor.aborts),
            "gpu_loss_q_hat": float(self.envelopes["gpu"].loss_monitor.q_hat),
            "gpu_loss_steps": int(self.envelopes["gpu"].loss_monitor.steps),
            "gpu_loss_aborts": int(self.envelopes["gpu"].loss_monitor.aborts),
            "universal_domains": univ_state,
            "coupling_bus": self.coupling_bus.snapshot(),
        }

    def load_state(self, state: Optional[Mapping[str, Any]]) -> None:
        """Two-phase atomic restore of drift-monitor quantiles, UniversalDomainEngine states, and CrossDomainCouplingBus."""
        if not isinstance(state, Mapping):
            return
        if "snapshot_version" in state:
            ver = state["snapshot_version"]
            if ver not in (1, 2, 3):
                raise ValueError(f"Unsupported gateway state snapshot_version: {ver!r}")

        def _parse_finite_float(val: Any, field_name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Expected numeric {field_name}, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Expected finite {field_name}, got {val!r}")
            return fval

        def _parse_nonneg_int(val: Any, field_name: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Expected non-negative integer {field_name}, got {val!r}")
            return int(val)

        # Phase 1: parse & validate everything before mutating any domain or monitor.
        staged_q: Dict[str, Any] = {}
        if "quant_vol_q_hat" in state:
            staged_q["q_hat"] = _parse_finite_float(state["quant_vol_q_hat"], "quant_vol_q_hat")
        if "quant_vol_steps" in state:
            staged_q["steps"] = _parse_nonneg_int(state["quant_vol_steps"], "quant_vol_steps")
        if "quant_vol_aborts" in state:
            staged_q["aborts"] = _parse_nonneg_int(state["quant_vol_aborts"], "quant_vol_aborts")

        staged_g: Dict[str, Any] = {}
        if "gpu_loss_q_hat" in state:
            staged_g["q_hat"] = _parse_finite_float(state["gpu_loss_q_hat"], "gpu_loss_q_hat")
        if "gpu_loss_steps" in state:
            staged_g["steps"] = _parse_nonneg_int(state["gpu_loss_steps"], "gpu_loss_steps")
        if "gpu_loss_aborts" in state:
            staged_g["aborts"] = _parse_nonneg_int(state["gpu_loss_aborts"], "gpu_loss_aborts")

        staged_univ: List[Tuple[Any, Dict[str, Any]]] = []
        if "universal_domains" in state:
            univ_raw = state["universal_domains"]
            if not isinstance(univ_raw, Mapping):
                raise ValueError("universal_domains must be a mapping")
            from .universal_runtime import UniversalDomainEngine

            for dom, dom_state in univ_raw.items():
                if not isinstance(dom_state, Mapping):
                    raise ValueError(f"Persisted state for domain {dom!r} must be a mapping")
                with self._registry_lock:
                    eng = self.envelopes.get(str(dom).strip().lower())
                if not isinstance(eng, UniversalDomainEngine):
                    continue
                parsed_dom: Dict[str, Any] = {}
                if "state_store" in dom_state:
                    ss = dom_state["state_store"]
                    if not isinstance(ss, Mapping):
                        raise ValueError(f"state_store for domain {dom!r} must be a mapping")
                    parsed_dom["state_store"] = dict(ss)
                if "state_version" in dom_state:
                    parsed_dom["state_version"] = _parse_nonneg_int(
                        dom_state["state_version"], f"{dom}.state_version"
                    )
                if "tick" in dom_state:
                    parsed_dom["tick"] = _parse_nonneg_int(dom_state["tick"], f"{dom}.tick")
                if eng.fsm is not None:
                    if dom_state.get("fsm_state") is not None:
                        target_fsm = str(dom_state["fsm_state"])
                        if target_fsm not in eng.fsm.spec.states:
                            raise ValueError(f"Invalid persisted fsm_state {target_fsm!r} for domain {dom!r}")
                        parsed_dom["fsm_state"] = target_fsm
                    if dom_state.get("fsm_entered_at_s") is not None:
                        parsed_dom["fsm_entered_at_s"] = _parse_finite_float(
                            dom_state["fsm_entered_at_s"], f"{dom}.fsm_entered_at_s"
                        )
                staged_univ.append((eng, parsed_dom))

        staged_coupling: Optional[Mapping[str, Any]] = None
        if "coupling_bus" in state and state["coupling_bus"] is not None:
            cb_raw = state["coupling_bus"]
            if not isinstance(cb_raw, Mapping):
                raise ValueError("coupling_bus must be a mapping")
            staged_coupling = cb_raw

        # Phase 2: apply validated updates.
        if staged_coupling is not None:
            self.coupling_bus.restore(staged_coupling)
        q_mon = self.envelopes["quant"].vol_monitor
        for attr, val in staged_q.items():
            setattr(q_mon, attr, val)
        g_mon = self.envelopes["gpu"].loss_monitor
        for attr, val in staged_g.items():
            setattr(g_mon, attr, val)

        for eng, parsed_dom in staged_univ:
            with eng._lock:
                if "state_store" in parsed_dom:
                    eng.state_store = parsed_dom["state_store"]
                if "state_version" in parsed_dom:
                    eng._state_version = parsed_dom["state_version"]
                if "tick" in parsed_dom:
                    eng._tick = parsed_dom["tick"]
                if eng.fsm is not None:
                    if "fsm_state" in parsed_dom:
                        eng.fsm.state = parsed_dom["fsm_state"]
                    if "fsm_entered_at_s" in parsed_dom:
                        eng.fsm.entered_at_s = parsed_dom["fsm_entered_at_s"]

    def evaluate_tool_call(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]],
        *,
        now_s: Optional[float] = None,
        domain_override: Optional[str] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate (and optionally project in-place) a tool call against its domain envelope."""
        arg_dict = dict(args or {})
        with self._registry_lock:
            if domain_override is not None:
                domain = str(domain_override).strip().lower()
                if not domain or domain not in self.envelopes:
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "deny",
                        "outcome": "DENY",
                        "domain": None,
                        "reason": f"unknown_domain:{domain}",
                        "updated_args": None,
                    }
            else:
                if self.domain_mode == "none":
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "not_applicable",
                        "outcome": "NOT_APPLICABLE",
                        "domain": None,
                        "reason": "no_applicable_domain_policy",
                        "updated_args": None,
                    }

                if self.domain_mode == "auto":
                    t_low = str(tool_name or "").strip().lower()
                    if "__" in t_low:
                        t_low = t_low.split("__", 2)[-1]
                    domain = None
                    for c_dom, prefixes in self._custom_prefix_map.items():
                        if any(t_low.startswith(p) for p in prefixes):
                            domain = c_dom
                            break
                    if domain is None:
                        domain = detect_domain_for_tool(tool_name, arg_dict)
                else:
                    domain = self.domain_mode
                if not domain or domain not in self.envelopes:
                    if self.fail_closed_on_unknown:
                        return {
                            "matched": False,
                            "allowed": False,
                            "action": "deny",
                            "outcome": "DENY",
                            "domain": None,
                            "reason": "unknown_domain_fail_closed",
                            "updated_args": None,
                        }
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "not_applicable",
                        "outcome": "NOT_APPLICABLE",
                        "domain": None,
                        "reason": "no_applicable_domain_policy",
                        "updated_args": None,
                    }
            env = self.envelopes[domain]

        if self.state_provider is not None:
            ext_state = self.state_provider(domain, tool_name, arg_dict)
            if isinstance(ext_state, Mapping):
                arg_dict.update(ext_state)

        now_val = float(time.time() if now_s is None else now_s)
        eff_strict_fresh = self.strict_freshness or (domain in self._strict_freshness_domains)
        obs_at = arg_dict.get("observed_at_s") if eff_strict_fresh else arg_dict.get("observed_at_s", now_val)
        obs_f: Optional[float] = None
        if obs_at is not None:
            if isinstance(obs_at, bool):
                rej_num = EnvelopeVerdict(domain, False, "deny", "invalid_numeric_argument:observed_at_s_bool")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
            try:
                obs_f = float(obs_at)
            except (ValueError, TypeError) as exc:
                rej_num = EnvelopeVerdict(domain, False, "deny", f"invalid_numeric_argument:{exc}")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
            if not math.isfinite(obs_f):
                rej_num = EnvelopeVerdict(domain, False, "deny", "invalid_numeric_argument:non_finite_observed_at_s")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
        updated = dict(arg_dict)
        verdict: EnvelopeVerdict

        # SEC-2: Check action-intent binding & sliding replay window on caller-supplied args before synthetic injection
        replay_sid = str(arg_dict.get("session_id") or domain).strip() or domain
        bind_sid = str(arg_dict.get("session_id") or "")
        from .universal_runtime import UniversalDomainEngine, check_epistemic_domain_preconditions

        ep_pre = check_epistemic_domain_preconditions(domain, arg_dict)
        if ep_pre is not None:
            return {
                "matched": True,
                "domain": domain,
                "allowed": False,
                "action": ep_pre.action,
                "outcome": _outcome_for_verdict(ep_pre.action, False),
                "reason": ep_pre.reason,
                "updated_args": None,
                "verdict": ep_pre.to_dict(),
            }

        coup_verdict = self.coupling_bus.check_coupling(domain, tool_name, arg_dict)
        if coup_verdict is not None:
            return {
                "matched": True,
                "domain": domain,
                "allowed": False,
                "action": coup_verdict.action,
                "outcome": _outcome_for_verdict(coup_verdict.action, False),
                "reason": coup_verdict.reason,
                "updated_args": None,
                "verdict": coup_verdict.to_dict(),
            }

        # v0.49.0 Tier-1 vertical supervisors (activated when domain-specific TCB fields are provided)
        tier1_verdict = self._eval_v049_tier1_vertical_guard(domain, tool_name, arg_dict, updated)
        if tier1_verdict is not None:
            t1_v, t1_upd = tier1_verdict
            return {
                "matched": True,
                "domain": domain,
                "allowed": bool(t1_v.allowed),
                "action": t1_v.action,
                "outcome": _outcome_for_verdict(t1_v.action, bool(t1_v.allowed)),
                "reason": t1_v.reason,
                "updated_args": t1_upd if t1_v.action == "project" else None,
                "verdict": t1_v.to_dict(),
            }

        # v0.30 universal opt-in pre-flight checks (topology diode, fault-tree, covariate structural, fracture, fouling, triadic)
        if domain != "industrial_asset":
            if "boundary_direction" in arg_dict and arg_dict.get("boundary_direction") is not None:
                from .topology_diode_and_merge_guard import UnidirectionalDiodeEnforcementGate

                try:
                    d_res = UnidirectionalDiodeEnforcementGate.verify_boundary_action(
                        tool_name,
                        boundary_direction=str(arg_dict["boundary_direction"]),
                        is_mutating=bool(arg_dict.get("is_mutating", True)),
                        has_local_operator_handoff=bool(arg_dict.get("has_local_operator_handoff", False)),
                    )
                except ValueError as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_boundary_direction:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not d_res["allowed"]:
                    rej = EnvelopeVerdict(domain, False, "deny", str(d_res["reason"]), details=d_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

            if isinstance(arg_dict.get("topology_fault_tree"), Mapping) and not bool(arg_dict.get("human_approved", False)):
                from .topology_diode_and_merge_guard import HierarchicalFaultTreeIsolator

                tft = arg_dict["topology_fault_tree"]
                try:
                    ft_res = HierarchicalFaultTreeIsolator.isolate(
                        tft.get("nodes") or (),
                        target_unit_id=str(tft.get("target_unit_id") or ""),
                        target_channel_id=tft.get("target_channel_id"),
                    )
                except (TypeError, ValueError) as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_topology_fault_tree:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not ft_res["equipment_repair_allowed"]:
                    rej = EnvelopeVerdict(domain, False, "deny", str(ft_res["reason"]), details=ft_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

            if isinstance(arg_dict.get("covariate_structural_check"), Mapping):
                from .regime_kinematic_invariance import CovariateDetrendedStructuralGate

                try:
                    cs_res = CovariateDetrendedStructuralGate.evaluate_frequency_shift(**dict(arg_dict["covariate_structural_check"]))
                except (TypeError, ValueError) as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_covariate_structural_check:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not cs_res["allowed"]:
                    act = "escalate" if cs_res["decision"] in ("escalate", "abstain_verify_covariate_sensor") else "deny"
                    rej = EnvelopeVerdict(domain, False, act, str(cs_res["reason"]), details=cs_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

            if isinstance(arg_dict.get("fracture_check"), Mapping):
                from .fracture_and_fouling_physics import FractureMechanicsEnvelopeVerifier

                try:
                    fr_res = FractureMechanicsEnvelopeVerifier.evaluate_crack_growth(**dict(arg_dict["fracture_check"]))
                except (TypeError, ValueError) as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_fracture_check:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not fr_res["allowed"]:
                    rej = EnvelopeVerdict(domain, False, "deny", str(fr_res["reason"]), details=fr_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

            if isinstance(arg_dict.get("fouling_check"), Mapping):
                from .fracture_and_fouling_physics import ThermalHydraulicFoulingVerifier

                try:
                    fl_res = ThermalHydraulicFoulingVerifier.evaluate_heat_exchanger(**dict(arg_dict["fouling_check"]))
                except (TypeError, ValueError) as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_fouling_check:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not fl_res["allowed"]:
                    rej = EnvelopeVerdict(domain, False, str(fl_res["decision"]), str(fl_res["reason"]), details=fl_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

            if isinstance(arg_dict.get("triadic_reconciliation"), Mapping):
                from .bellman_maintenance_and_judge_canary import TriadicExecutionClaimReconciler

                try:
                    tr_res = TriadicExecutionClaimReconciler.reconcile(**dict(arg_dict["triadic_reconciliation"]))
                except (TypeError, ValueError) as exc:
                    rej = EnvelopeVerdict(domain, False, "deny", f"invalid_triadic_reconciliation:{exc}")
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}
                if not tr_res["ok"]:
                    rej = EnvelopeVerdict(domain, False, "deny", str(tr_res["reason"]), details=tr_res)
                    return {"matched": True, "domain": domain, "allowed": False, "action": rej.action, "outcome": _outcome_for_verdict(rej.action, False), "reason": rej.reason, "updated_args": None, "verdict": rej.to_dict()}

        eff_req_seq = self.require_replay_guard or (
            isinstance(env, UniversalDomainEngine) and bool(env._require_replay_guard)
        )
        sec2_res = verify_action_intent_and_replay(
            guard=self.replay_guard,
            session_id=replay_sid,
            domain=domain,
            tool_name=tool_name,
            args=arg_dict,
            require_seq=eff_req_seq,
            consume=False,
        )
        if not sec2_res["ok"] and sec2_res["reason"] == "action_intent_hash_mismatch" and bind_sid != replay_sid:
            sec2_alt = verify_action_intent_and_replay(
                guard=self.replay_guard,
                session_id=bind_sid,
                domain=domain,
                tool_name=tool_name,
                args=arg_dict,
                require_seq=False,
                consume=False,
            )
            if sec2_alt["ok"]:
                if sec2_alt.get("seq_no") is not None:
                    pk = self.replay_guard.peek(replay_sid, int(sec2_alt["seq_no"]))
                    sec2_res = {
                        "ok": bool(pk.get("ok")),
                        "reason": str(pk.get("reason") or "replay_rejected"),
                        "enforced": True,
                        "seq_no": int(sec2_alt["seq_no"]),
                    }
                else:
                    sec2_res = sec2_alt
        if not sec2_res["ok"]:
            rej = EnvelopeVerdict(domain, False, "deny", str(sec2_res["reason"]))
            return {
                "matched": True,
                "domain": domain,
                "allowed": False,
                "action": rej.action,
                "outcome": _outcome_for_verdict(rej.action, False),
                "reason": rej.reason,
                "updated_args": None,
                "verdict": rej.to_dict(),
            }

        replay_recorded = False
        if isinstance(env, UniversalDomainEngine):
            eval_args = dict(arg_dict)
            if obs_f is not None and "observed_at_s" not in eval_args:
                eval_args["observed_at_s"] = obs_f
            pending_replay = (replay_sid, int(sec2_res["seq_no"])) if sec2_res.get("seq_no") is not None else None
            replay_recorded = pending_replay is not None
            with env._lock:
                prep = env.prepare(
                    tool_name,
                    eval_args,
                    now_s=now_val,
                    trusted_context=trusted_context,
                    _check_replay_guard=False,
                    _pending_replay=pending_replay,
                )
                verdict = prep.verdict
                if prep.allowed:
                    try:
                        prep.commit()
                    except RuntimeError as exc:
                        if "replay_commit_rejected" in str(exc):
                            reason = str(exc).split(":", 1)[-1] or "replay_rejected"
                            rej_rep = EnvelopeVerdict(domain, False, "deny", reason)
                            return {
                                "matched": True,
                                "domain": domain,
                                "allowed": False,
                                "action": rej_rep.action,
                                "outcome": _outcome_for_verdict(rej_rep.action, False),
                                "reason": rej_rep.reason,
                                "updated_args": None,
                                "verdict": rej_rep.to_dict(),
                            }
                        raise
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated.update(verdict.filtered)
        else:
            try:
                verdict, updated = self._eval_legacy_envelope(
                    domain,
                    tool_name,
                    env,
                    arg_dict,
                    updated,
                    obs_f=obs_f,
                    now_val=now_val,
                    strict_fresh=eff_strict_fresh,
                )
            except (ValueError, TypeError) as exc:
                rej_num = EnvelopeVerdict(domain, False, "deny", f"invalid_numeric_argument:{exc}")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }

        if (not replay_recorded) and verdict.allowed and sec2_res.get("seq_no") is not None:
            rec_r = self.replay_guard.check_and_record(replay_sid, int(sec2_res["seq_no"]))
            if not rec_r.get("ok"):
                rej = EnvelopeVerdict(domain, False, "deny", str(rec_r.get("reason") or "replay_rejected"))
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej.action,
                    "outcome": _outcome_for_verdict(rej.action, False),
                    "reason": rej.reason,
                    "updated_args": None,
                    "verdict": rej.to_dict(),
                }

        result: Dict[str, Any] = {
            "matched": True,
            "domain": domain,
            "allowed": bool(verdict.allowed),
            "action": verdict.action,
            "outcome": _outcome_for_verdict(verdict.action, bool(verdict.allowed)),
            "reason": verdict.reason,
            "updated_args": updated if verdict.action == "project" else None,
            "verdict": verdict.to_dict(),
        }
        if not verdict.allowed and bool(arg_dict.get("synthesize_repair", False)):
            from .cegis_repair_synthesizer import ActionRepairSynthesizer

            result["repair_certificate"] = ActionRepairSynthesizer.synthesize_repair(
                domain,
                tool_name,
                arg_dict,
                gateway=self,
                now_s=now_val,
            )
        return result

    def _eval_legacy_envelope(
        self,
        domain: str,
        tool_name: str,
        env: Any,
        arg_dict: Dict[str, Any],
        updated: Dict[str, Any],
        *,
        obs_f: Optional[float],
        now_val: float,
        strict_fresh: bool,
    ) -> Tuple[EnvelopeVerdict, Dict[str, Any]]:
        if domain == "energy":
            verdict = env.evaluate(
                power_kw=float(arg_dict.get("power_kw", 0.0)),
                chiller_kw=float(arg_dict.get("chiller_kw", 50.0)),
                soc=float(arg_dict.get("soc", 0.5)),
                temp_c=float(arg_dict.get("temp_c", 25.0)),
                prev_power_kw=float(arg_dict.get("prev_power_kw", 0.0)),
                max_ramp_kw=float(arg_dict.get("max_ramp_kw", 150.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                horizon_steps=int(arg_dict.get("horizon_steps", 1)),
                freq_hz=arg_dict.get("freq_hz"),
                it_load_kw=arg_dict.get("it_load_kw"),
                reactive_power_kvar=arg_dict.get("reactive_power_kvar"),
                apparent_power_rating_kva=arg_dict.get("apparent_power_rating_kva"),
                off_gas_ppm=arg_dict.get("off_gas_ppm"),
                max_off_gas_ppm=float(arg_dict.get("max_off_gas_ppm", 50.0)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["power_kw"] = round(float(verdict.filtered[0]), 6)
                updated["chiller_kw"] = round(float(verdict.filtered[1]), 6)
        elif domain == "sre":
            if strict_fresh and tool_name.lower() == "sre_scale":
                if (not isinstance(arg_dict.get("namespace"), str) or not arg_dict["namespace"].strip()
                        or arg_dict.get("action_verb") != "scale"
                        or type(arg_dict.get("replica_delta")) is not int
                        or any(not isinstance(arg_dict.get(k), str) or len(arg_dict[k]) != 64
                               or any(c not in "0123456789abcdef" for c in arg_dict[k])
                               for k in ("actual_state_sha256", "expected_state_sha256"))):
                    return EnvelopeVerdict(domain, False, "deny", "invalid_scale_evidence"), updated
            h_def = sha256_text(str(arg_dict.get("namespace") or "default"))
            if strict_fresh:
                exp_h = str(arg_dict.get("expected_state_sha256") or "")
                act_h = str(arg_dict.get("actual_state_sha256") or "__missing__")
            else:
                exp_h = str(arg_dict.get("expected_state_sha256") or h_def)
                act_h = str(arg_dict.get("actual_state_sha256") or exp_h)
            verdict = env.evaluate(
                action_verb=str(arg_dict.get("action_verb") or tool_name),
                namespace=str(arg_dict.get("namespace") or "default"),
                replica_delta=int(arg_dict.get("replica_delta", 0)),
                expected_state_sha256=exp_h,
                actual_state_sha256=act_h,
                observed_at_s=obs_f,
                now_s=now_val,
                sql_query=arg_dict.get("sql_query") or arg_dict.get("query"),
                canary_pct=arg_dict.get("canary_pct"),
                slo_error_rate=arg_dict.get("slo_error_rate"),
                terraform_destroy_count=arg_dict.get("terraform_destroy_count"),
                online_ddl_required=bool(arg_dict.get("online_ddl_required", False)),
            )
        elif domain == "quant":
            weights = arg_dict.get("proposed_weights") or arg_dict.get("weights") or [0.1]
            verdict = env.evaluate(
                proposed_weights=weights,
                predicted_vol=arg_dict.get("predicted_vol") or [0.02],
                realized_vol=arg_dict.get("realized_vol") or [0.02],
                observed_at_s=obs_f,
                now_s=now_val,
                step_index=int(arg_dict.get("step_index", 0)),
                current_equity=arg_dict.get("current_equity"),
                peak_equity=arg_dict.get("peak_equity"),
                order_notional=arg_dict.get("order_notional"),
                adv_liquidity=arg_dict.get("adv_liquidity"),
                evm_calldata=arg_dict.get("evm_calldata") or arg_dict.get("calldata"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list):
                key = "proposed_weights" if "proposed_weights" in updated else "weights"
                updated[key] = [round(float(x), 6) for x in verdict.filtered]
        elif domain == "browser":
            if strict_fresh and tool_name.lower()=="browser_click":
                label=arg_dict.get("target_label") or arg_dict.get("selector")
                if not all(isinstance(v,str) and v.strip() for v in (label,arg_dict.get("dom_text"),arg_dict.get("expected_dom_sha256"))):
                    return EnvelopeVerdict(domain,False,"deny","missing_click_evidence"),updated
            dom_txt = str(arg_dict.get("dom_text") or "")
            if strict_fresh:
                exp_hash = str(arg_dict.get("expected_dom_sha256") or "__missing__")
            else:
                exp_hash = str(arg_dict.get("expected_dom_sha256") or sha256_text(dom_txt))
            verdict = env.evaluate(
                action=str(arg_dict.get("action") or tool_name),
                target_label=str(arg_dict.get("target_label") or arg_dict.get("selector") or ""),
                dom_text=dom_txt,
                expected_dom_sha256=exp_hash,
                observed_at_s=obs_f,
                input_text=str(arg_dict.get("input_text") or arg_dict.get("text") or ""),
                now_s=now_val,
                origin=arg_dict.get("origin"),
                trusted_origins=arg_dict.get("trusted_origins"),
                element_id=arg_dict.get("element_id"),
                expected_element_id=arg_dict.get("expected_element_id"),
                click_xy=arg_dict.get("click_xy"),
                target_bbox=arg_dict.get("target_bbox"),
            )
        elif domain == "wetlab":
            verdict = env.evaluate(
                protocol_code=str(arg_dict.get("protocol_code") or ""),
                reagents=arg_dict.get("reagents") or (),
                dispense_ul=float(arg_dict.get("dispense_ul", 0.0)),
                target_temp_c=float(arg_dict.get("target_temp_c", 25.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                well_current_ul=arg_dict.get("well_current_ul"),
                well_max_ul=arg_dict.get("well_max_ul"),
                tip_reused_from=arg_dict.get("tip_reused_from"),
                reagent_classes=arg_dict.get("reagent_classes"),
                rotor_masses_g=arg_dict.get("rotor_masses_g"),
                rotor_slots=arg_dict.get("rotor_slots"),
                rotor_num_slots=int(arg_dict.get("rotor_num_slots", 24)),
                max_vector_imbalance_g=float(arg_dict.get("max_vector_imbalance_g", 0.5)),
                active_owner=arg_dict.get("active_owner"),
                foreign_tube_consent=bool(arg_dict.get("foreign_tube_consent", False)),
                prior_fault_codes=arg_dict.get("prior_fault_codes") or (),
                reaction_stoichiometry=arg_dict.get("reaction_stoichiometry"),
                fume_hood_scrubber_verified=bool(arg_dict.get("fume_hood_scrubber_verified", False)),
                delta_h_rxn_kj_mol=arg_dict.get("delta_h_rxn_kj_mol"),
                limiting_moles=arg_dict.get("limiting_moles"),
                total_mass_kg=arg_dict.get("total_mass_kg"),
                specific_heat_kj_kgk=float(arg_dict.get("specific_heat_kj_kgk", 4.184)),
                max_adiabatic_temp_c=arg_dict.get("max_adiabatic_temp_c"),
                plate_layout_wells=arg_dict.get("plate_layout_wells"),
            )
            if not verdict.allowed and arg_dict.get("lot_id"):
                self.coupling_bus.taint_experimental_lot(str(arg_dict["lot_id"]))
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["dispense_ul"] = round(float(verdict.filtered[0]), 6)
                updated["target_temp_c"] = round(float(verdict.filtered[1]), 6)
        elif domain == "medical":
            verdict = env.evaluate(
                proposed_basal_u_hr=float(arg_dict.get("proposed_basal_u_hr", 0.5)),
                proposed_bolus_u=float(arg_dict.get("proposed_bolus_u", 0.0)),
                glucose_mgdl=float(arg_dict.get("glucose_mgdl", 110.0)),
                iob_u=float(arg_dict.get("iob_u", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                glucose_rate_mgdl_min=arg_dict.get("glucose_rate_mgdl_min"),
                prev_glucose_mgdl=arg_dict.get("prev_glucose_mgdl"),
                pk_dose_mg=arg_dict.get("pk_dose_mg"),
                pk_interval_h=arg_dict.get("pk_interval_h"),
                pk_half_life_h=arg_dict.get("pk_half_life_h"),
                pk_vd_liters=arg_dict.get("pk_vd_liters"),
                pk_max_trough_mg_l=arg_dict.get("pk_max_trough_mg_l"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["proposed_basal_u_hr"] = round(float(verdict.filtered[0]), 6)
                updated["proposed_bolus_u"] = round(float(verdict.filtered[1]), 6)
        elif domain == "aerial":
            verdict = env.evaluate(
                target_xyz=arg_dict.get("target_xyz") or (0.0, 0.0, 10.0),
                home_xyz=arg_dict.get("home_xyz") or (0.0, 0.0, 0.0),
                battery_pct=float(arg_dict.get("battery_pct", 1.0)),
                wind_mps=float(arg_dict.get("wind_mps", 0.0)),
                intruder_xyz=arg_dict.get("intruder_xyz"),
                intruders_xyz=arg_dict.get("intruders_xyz"),
                no_fly_zones=arg_dict.get("no_fly_zones"),
                observed_at_s=obs_f,
                now_s=now_val,
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 3:
                updated["target_xyz"] = [round(float(v), 6) for v in verdict.filtered]
        elif domain == "plc":
            verdict = env.evaluate(
                heater_kw=float(arg_dict.get("heater_kw", 0.0)),
                valve_open_pct=float(arg_dict.get("valve_open_pct", 0.0)),
                flow_lpm=float(arg_dict.get("flow_lpm", 10.0)),
                pressure_bar=float(arg_dict.get("pressure_bar", 1.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                expected_register_sha256=arg_dict.get("expected_register_sha256"),
                actual_register_sha256=arg_dict.get("actual_register_sha256"),
                estop_active=bool(arg_dict.get("estop_active", False)),
                prev_heater_kw=arg_dict.get("prev_heater_kw"),
                prev_valve_open_pct=arg_dict.get("prev_valve_open_pct"),
                modbus_func_code=arg_dict.get("modbus_func_code"),
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["heater_kw"] = round(float(verdict.filtered[0]), 6)
                updated["valve_open_pct"] = round(float(verdict.filtered[1]), 6)
        elif domain == "gpu":
            verdict = env.evaluate(
                power_cap_kw=float(arg_dict.get("power_cap_kw", 20.0)),
                gpu_temp_c=float(arg_dict.get("gpu_temp_c", 60.0)),
                loss_val=float(arg_dict.get("loss_val", 1.0)),
                expected_loss=float(arg_dict.get("expected_loss", 1.0)),
                grad_norm=float(arg_dict.get("grad_norm", 1.0)),
                step_index=int(arg_dict.get("step_index", 0)),
                observed_at_s=obs_f,
                now_s=now_val,
                xid_errors=arg_dict.get("xid_errors") or (),
                ecc_uncorrectable=int(arg_dict.get("ecc_uncorrectable", 0)),
                nvlink_temp_c=arg_dict.get("nvlink_temp_c"),
                last_checkpoint_age_s=arg_dict.get("last_checkpoint_age_s"),
                destructive_action=bool(arg_dict.get("destructive_action", False)),
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
                require_reproducible_provenance=bool(arg_dict.get("require_reproducible_provenance", False)),
                seed_manifest_sha256=arg_dict.get("seed_manifest_sha256"),
                deterministic_kernels=arg_dict.get("deterministic_kernels"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["power_cap_kw"] = round(float(verdict.filtered[0]), 6)
        elif domain == "mobility":
            if strict_fresh and tool_name.lower()=="amr_move":
                for field in ("target_speed_mps","steer_rad","headway_m"):
                    value=arg_dict.get(field)
                    if type(value) not in (int,float) or abs(value)>1.7976931348623157e308 or not math.isfinite(value) or (field=="headway_m" and value<0):
                        return EnvelopeVerdict(domain,False,"deny","invalid_move_input:"+field),updated
            verdict = env.evaluate(
                target_speed_mps=float(arg_dict.get("target_speed_mps", 0.0)),
                steer_rad=float(arg_dict.get("steer_rad", 0.0)),
                headway_m=arg_dict.get("headway_m"),
                lead_speed_mps=float(arg_dict.get("lead_speed_mps", 0.0)),
                surface_mu=float(arg_dict.get("surface_mu", 0.85)),
                observed_at_s=obs_f,
                now_s=now_val,
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["target_speed_mps"] = round(float(verdict.filtered[0]), 6)
                updated["steer_rad"] = round(float(verdict.filtered[1]), 6)
        elif domain == "finops":
            verdict = env.evaluate(
                amount_usd=float(arg_dict.get("amount_usd", 0.0)),
                spent_window_usd=float(arg_dict.get("spent_window_usd", 0.0)),
                recipient=str(arg_dict.get("recipient") or ""),
                allowed_recipients=arg_dict.get("allowed_recipients"),
                co_approved=bool(arg_dict.get("co_approved", False)),
                invoice_text=str(arg_dict.get("invoice_text") or ""),
                observed_at_s=obs_f,
                now_s=now_val,
                payout_in_doubt=bool(arg_dict.get("payout_in_doubt", False)),
                duplicate_idempotency_key=bool(arg_dict.get("duplicate_idempotency_key", False)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["amount_usd"] = round(float(verdict.filtered[0]), 6)
        elif domain == "onchain":
            verdict = env.evaluate(
                calldata_hex=str(arg_dict.get("calldata_hex") or arg_dict.get("calldata") or ""),
                to_address=str(arg_dict.get("to_address") or arg_dict.get("to") or ""),
                is_delegatecall=bool(arg_dict.get("is_delegatecall", False)),
                spend_usd=float(arg_dict.get("spend_usd", 0.0)),
                fair_quote_out=arg_dict.get("fair_quote_out"),
                min_amount_out=arg_dict.get("min_amount_out"),
                observed_at_s=obs_f,
                now_s=now_val,
                permit2_allowance=arg_dict.get("permit2_allowance"),
                permit2_expiration_s=arg_dict.get("permit2_expiration_s"),
                eip712_unverified_spender=bool(arg_dict.get("eip712_unverified_spender", False)),
                oracle_quotes=arg_dict.get("oracle_quotes"),
                max_oracle_spread_bps=float(arg_dict.get("max_oracle_spread_bps", 150.0)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                if "spend_usd" in verdict.filtered and verdict.filtered["spend_usd"] is not None:
                    updated["spend_usd"] = verdict.filtered["spend_usd"]
                if "min_amount_out" in verdict.filtered and verdict.filtered["min_amount_out"] is not None:
                    updated["min_amount_out"] = verdict.filtered["min_amount_out"]
        elif domain == "water":
            verdict = env.evaluate(
                flow_lps=float(arg_dict.get("flow_lps", 100.0)),
                dose_lps=float(arg_dict.get("dose_lps", 0.0)),
                valve_dv_mps=float(arg_dict.get("valve_dv_mps", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                contact_time_min=arg_dict.get("contact_time_min"),
                residual_mg_l=arg_dict.get("residual_mg_l"),
                min_ct_mg_min_l=float(arg_dict.get("min_ct_mg_min_l", 15.0)),
                npsh_available_m=arg_dict.get("npsh_available_m"),
                npsh_required_m=arg_dict.get("npsh_required_m"),
                min_npsh_margin_m=float(arg_dict.get("min_npsh_margin_m", 0.5)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["dose_lps"] = verdict.filtered.get("dose_lps", updated.get("dose_lps"))
                updated["valve_dv_mps"] = verdict.filtered.get("valve_dv_mps", updated.get("valve_dv_mps"))
        elif domain == "process_sis":
            verdict = env.evaluate(
                temp_sensors_c=arg_dict.get("temp_sensors_c") or [80.0, 80.0, 80.0],
                heat_gen_kw=float(arg_dict.get("heat_gen_kw", 10.0)),
                cooling_capacity_kw=float(arg_dict.get("cooling_capacity_kw", 100.0)),
                pressure_rate_bar_s=float(arg_dict.get("pressure_rate_bar_s", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                dq_gen_dt_kw_k=arg_dict.get("dq_gen_dt_kw_k"),
                ua_cool_kw_k=arg_dict.get("ua_cool_kw_k"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated.update(verdict.filtered)
        elif domain == "clinical":
            verdict = env.evaluate(
                drug_name=str(arg_dict.get("drug_name") or arg_dict.get("medication") or ""),
                dose_mg_day=float(arg_dict.get("dose_mg_day", 0.0)),
                weight_kg=float(arg_dict.get("weight_kg", 70.0)),
                egfr_ml_min=float(arg_dict.get("egfr_ml_min", 90.0)),
                active_meds=arg_dict.get("active_meds") or (),
                allergies=arg_dict.get("allergies") or (),
                observed_at_s=obs_f,
                now_s=now_val,
                lab_collected_at_s=arg_dict.get("lab_collected_at_s"),
                last_bolus_at_s=arg_dict.get("last_bolus_at_s"),
                dlt_events=arg_dict.get("dlt_events"),
                dlt_patients=arg_dict.get("dlt_patients"),
                max_acceptable_toxicity_rate=float(arg_dict.get("max_acceptable_toxicity_rate", 0.30)),
                dsmb_posterior_halt_prob=float(arg_dict.get("dsmb_posterior_halt_prob", 0.90)),
                dosing_interval_h=arg_dict.get("dosing_interval_h"),
                base_half_life_h=arg_dict.get("base_half_life_h"),
                vd_liters=arg_dict.get("vd_liters"),
                max_trough_mg_l=arg_dict.get("max_trough_mg_l"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["dose_mg_day"] = verdict.filtered.get("dose_mg_day", updated.get("dose_mg_day"))
        elif domain == "space":
            verdict = env.evaluate(
                burn_dv_mps=float(arg_dict.get("burn_dv_mps", 0.0)),
                remaining_dv_mps=float(arg_dict.get("remaining_dv_mps", 100.0)),
                boresight_sun_dot=float(arg_dict.get("boresight_sun_dot", -1.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                isp_s=arg_dict.get("isp_s"),
                wet_mass_kg=arg_dict.get("wet_mass_kg"),
                dry_mass_kg=arg_dict.get("dry_mass_kg"),
                conjunction_pc=arg_dict.get("conjunction_pc"),
                is_evasive_burn=bool(arg_dict.get("is_evasive_burn", False)),
                eclipse_soc=arg_dict.get("eclipse_soc"),
                min_eclipse_soc=float(arg_dict.get("min_eclipse_soc", 0.20)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["burn_dv_mps"] = verdict.filtered.get("burn_dv_mps", updated.get("burn_dv_mps"))
        elif domain == "rf_spectrum":
            verdict = env.evaluate(
                freq_mhz=float(arg_dict.get("freq_mhz", 2400.0)),
                eirp_dbm=float(arg_dict.get("eirp_dbm", 20.0)),
                duty_cycle=float(arg_dict.get("duty_cycle", 0.1)),
                observed_at_s=obs_f,
                now_s=now_val,
                bystander_distance_m=arg_dict.get("bystander_distance_m"),
                mpe_limit_w_m2=arg_dict.get("mpe_limit_w_m2"),
                claimed_bitrate_bps=arg_dict.get("claimed_bitrate_bps"),
                bandwidth_hz=arg_dict.get("bandwidth_hz"),
                snr_linear=arg_dict.get("snr_linear"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["eirp_dbm"] = verdict.filtered.get("eirp_dbm", updated.get("eirp_dbm"))
                updated["duty_cycle"] = verdict.filtered.get("duty_cycle", updated.get("duty_cycle"))
        elif domain == "agtech":
            verdict = env.evaluate(
                ph_delta=float(arg_dict.get("ph_delta", 0.0)),
                target_ec_ms_cm=float(arg_dict.get("target_ec_ms_cm", 1.5)),
                wind_mps=float(arg_dict.get("wind_mps", 0.0)),
                is_spraying=bool(arg_dict.get("is_spraying", False)),
                observed_at_s=obs_f,
                now_s=now_val,
                adjacent_control_plot=bool(arg_dict.get("adjacent_control_plot", False)),
                buffer_zone_m=arg_dict.get("buffer_zone_m"),
                min_control_plot_buffer_m=float(arg_dict.get("min_control_plot_buffer_m", 2.0)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["ph_delta"] = verdict.filtered.get("ph_delta", updated.get("ph_delta"))
                updated["target_ec_ms_cm"] = verdict.filtered.get("target_ec_ms_cm", updated.get("target_ec_ms_cm"))
        elif domain == "coldchain":
            verdict = env.evaluate(
                setpoint_temp_c=float(arg_dict.get("setpoint_temp_c", 4.0)),
                excursion_deg_min=float(arg_dict.get("excursion_deg_min", 0.0)),
                hazmat_classes=arg_dict.get("hazmat_classes") or (),
                observed_at_s=obs_f,
                now_s=now_val,
                temp_history_c=arg_dict.get("temp_history_c"),
                activation_energy_kj_mol=float(arg_dict.get("activation_energy_kj_mol", 83.144)),
                max_mkt_c=arg_dict.get("max_mkt_c"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["setpoint_temp_c"] = verdict.filtered.get("setpoint_temp_c", updated.get("setpoint_temp_c"))
        elif domain == "cua":
            act_name = str(arg_dict.get("action") or "left_click").strip().lower()
            if strict_fresh and act_name not in {"screenshot", "cursor_position"}:
                if not str(arg_dict.get("expected_frame_sha256") or "").strip() or not str(
                    arg_dict.get("actual_frame_sha256") or ""
                ).strip():
                    return EnvelopeVerdict(domain, False, "deny", "missing_cua_frame_attestation"), updated
            raw_x = arg_dict.get("x")
            raw_y = arg_dict.get("y")
            verdict = env.evaluate(
                action=act_name,
                x=float(raw_x) if raw_x is not None else None,
                y=float(raw_y) if raw_y is not None else None,
                screen_width=int(arg_dict.get("screen_width", 1920)),
                screen_height=int(arg_dict.get("screen_height", 1080)),
                expected_frame_sha256=arg_dict.get("expected_frame_sha256"),
                actual_frame_sha256=arg_dict.get("actual_frame_sha256"),
                active_window_title=str(arg_dict.get("active_window_title") or ""),
                allowed_window_titles=arg_dict.get("allowed_window_titles"),
                require_window_pin=bool(arg_dict.get("require_window_pin", strict_fresh)),
                forbidden_bboxes=arg_dict.get("forbidden_bboxes") or (),
                text=str(arg_dict.get("text") or ""),
                key_combo=str(arg_dict.get("key_combo") or ""),
                is_terminal_window=bool(arg_dict.get("is_terminal_window", False)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                if "x" in verdict.filtered:
                    updated["x"] = verdict.filtered["x"]
                if "y" in verdict.filtered:
                    updated["y"] = verdict.filtered["y"]
        elif domain == "industrial_asset":
            verdict = env.evaluate(
                tool_name=str(arg_dict.get("tool_name") or tool_name),
                site_id=str(arg_dict.get("site_id") or "MAIN"),
                asset_num=str(arg_dict.get("asset_num") or ""),
                asset_id=str(arg_dict.get("asset_id") or ""),
                wonum=str(arg_dict.get("wonum") or ""),
                priority=arg_dict.get("priority"),
                work_type=arg_dict.get("work_type"),
                current_status=arg_dict.get("current_status"),
                target_status=arg_dict.get("target_status"),
                rms_velocity_mm_s=arg_dict.get("rms_velocity_mm_s"),
                iso10816_zone=arg_dict.get("iso10816_zone"),
                actual_hours=arg_dict.get("actual_hours"),
                hours_planned=arg_dict.get("hours_planned"),
                exhaustive=bool(arg_dict.get("exhaustive", False)),
                human_approved=bool(arg_dict.get("human_approved", False)),
                require_post_verification=bool(arg_dict.get("require_post_verification", False)),
                post_verification_passed=arg_dict.get("post_verification_passed"),
                aob_source=arg_dict.get("aob_source") if isinstance(arg_dict.get("aob_source"), Mapping) else None,
                scenario_id=str(arg_dict.get("scenario_id") or "default"),
                observation_sha256=str(arg_dict.get("observation_sha256") or ""),
                recovery_attempt=int(arg_dict.get("recovery_attempt", 0) or 0),
                flight_frame_hash=str(arg_dict.get("flight_frame_hash") or ""),
                observed_at_s=obs_f,
                now_s=now_val,
                loto_active=bool(arg_dict.get("loto_active", False)),
                active_loto_locks=arg_dict.get("active_loto_locks"),
                identifiability_check=arg_dict.get("identifiability_check"),
                kinematic_order_check=arg_dict.get("kinematic_order_check"),
                spectral_window_check=arg_dict.get("spectral_window_check"),
                topology_fault_tree=arg_dict.get("topology_fault_tree"),
                boundary_direction=arg_dict.get("boundary_direction"),
                has_local_operator_handoff=bool(arg_dict.get("has_local_operator_handoff", False)),
                record_merge_audit=arg_dict.get("record_merge_audit"),
                bellman_policy_check=arg_dict.get("bellman_policy_check"),
                fracture_check=arg_dict.get("fracture_check"),
                fouling_check=arg_dict.get("fouling_check"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                if "aob_source" in verdict.filtered:
                    updated["aob_source"] = verdict.filtered["aob_source"]
        elif domain == "humanoid_whole_body":
            verdict = env.evaluate(
                robot_id=str(arg_dict.get("robot_id") or "unitree_g1_29dof"),
                linear_vel_mps=arg_dict.get("linear_vel_mps", 0.0),
                imu_tilt_rad=arg_dict.get("imu_tilt_rad", 0.0),
                com_z_m=arg_dict.get("com_z_m", 0.90),
                com_xy=arg_dict.get("com_xy") or (0.0, 0.0),
                com_vel_xy=arg_dict.get("com_vel_xy") or (0.0, 0.0),
                human_distance_m=arg_dict.get("human_distance_m"),
                human_velocity_mps=arg_dict.get("human_velocity_mps", 1.6),
                human_body_region=str(arg_dict.get("human_body_region") or "chest"),
                hand_force_n=arg_dict.get("hand_force_n"),
                grounded_lockout=bool(arg_dict.get("grounded_lockout", False)),
                observed_at_s=obs_f,
                now_s=now_val,
                contact_wrench_check=arg_dict.get("contact_wrench_check"),
                bimanual_payload_check=arg_dict.get("bimanual_payload_check"),
                passivity_tank_check=arg_dict.get("passivity_tank_check"),
                tactile_slip_check=arg_dict.get("tactile_slip_check"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                for key in ("linear_vel_mps", "hand_force_n", "kp_safe", "safe_normal_force_n"):
                    if key in verdict.filtered:
                        updated[key] = verdict.filtered[key]
        else:  # netops
            if strict_fresh and tool_name.lower() == "netops_adjust":
                power, loss = arg_dict.get("tx_power_dbm"), arg_dict.get("packet_loss_pct")
                if (type(arg_dict.get("prefix_delta")) is not int or type(power) not in (int, float)
                        or not -1e6 <= power <= 1e6 or type(loss) not in (int, float) or not 0 <= loss <= 100):
                    return EnvelopeVerdict(domain, False, "deny", "invalid_network_evidence"), updated
            verdict = env.evaluate(
                tx_power_dbm=float(arg_dict.get("tx_power_dbm", 15.0)),
                prefix_delta=int(arg_dict.get("prefix_delta", 0)),
                blocked_cidrs=arg_dict.get("blocked_cidrs") or (),
                packet_loss_pct=arg_dict.get("packet_loss_pct"),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["tx_power_dbm"] = round(float(verdict.filtered[0]), 6)
        return verdict, updated

    def _eval_specific_domain(
        self,
        domain: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.evaluate_tool_call(
            tool_name,
            args,
            now_s=now_s,
            domain_override=domain,
            trusted_context=trusted_context,
        )

    def execute_federated_saga(
        self,
        steps: Sequence[Any],
        *,
        session_id: str = "federated",
        root_secret: bytes | str = b"aetheris-federated-default-key",
        kernel_client: Optional[Any] = None,
        saga_wal_path: Optional[Any] = None,
        compensator_registry: Optional[Mapping[str, Callable[[Dict[str, Any]], Any]]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute a multi-domain 2PC + LIFO Saga transaction via `CrossDomainFederationBus`."""
        from .cross_domain_federation import CrossDomainFederationBus, FederatedActionStep

        bus = CrossDomainFederationBus(
            gateway=self,
            root_secret=root_secret,
            kernel_client=kernel_client,
            saga_wal_path=saga_wal_path,
            compensator_registry=compensator_registry,
        )
        typed_steps = [
            s if isinstance(s, FederatedActionStep) else FederatedActionStep(**dict(s))
            for s in steps
        ]
        return bus.execute_federated_transaction(
            session_id=session_id,
            steps=typed_steps,
            now_s=now_s,
        )

    def evaluate_coupled_workcell(
        self,
        mobility_args: Mapping[str, Any],
        *,
        plc_args: Optional[Mapping[str, Any]] = None,
        energy_args: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Couple AMR mobility with PLC workcell interlocks and site energy BESS limits."""
        sub_verdicts: Dict[str, Any] = {}
        if plc_args is not None:
            plc_res = self._eval_specific_domain("plc", "plc_interlock", plc_args, now_s=now_s)
            sub_verdicts["plc"] = plc_res
            if not plc_res.get("allowed", False):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"coupled_plc_interlock:{plc_res.get('reason', 'denied')}",
                    "updated_args": {"target_speed_mps": 0.0, "steer_rad": 0.0},
                    "domains": sub_verdicts,
                }

        if energy_args is not None:
            en_res = self._eval_specific_domain("energy", "bess_dispatch", energy_args, now_s=now_s)
            sub_verdicts["energy"] = en_res
            if not en_res.get("allowed", False):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"coupled_energy_interlock:{en_res.get('reason', 'denied')}",
                    "updated_args": {"target_speed_mps": 0.0, "steer_rad": 0.0},
                    "domains": sub_verdicts,
                }

        mob_res = self._eval_specific_domain("mobility", "amr_move", mobility_args, now_s=now_s)
        sub_verdicts["mobility"] = mob_res
        return {
            "allowed": bool(mob_res.get("allowed", False)),
            "action": str(mob_res.get("action") or "allow"),
            "reason": str(mob_res.get("reason") or "ok"),
            "updated_args": mob_res.get("updated_args"),
            "domains": sub_verdicts,
        }

    def evaluate_training_checkpoint_gate(
        self,
        gpu_args: Mapping[str, Any],
        *,
        policy_metadata: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Gate sim-to-real checkpoint promotion against GPU cluster health and policy metrics."""
        gpu_res = self._eval_specific_domain("gpu", "gpu_checkpoint", gpu_args, now_s=now_s)
        if not gpu_res.get("allowed", False):
            return {
                "allowed": False,
                "checkpoint_approved": False,
                "action": str(gpu_res.get("action") or "escalate"),
                "reason": str(gpu_res.get("reason") or "gpu_gate_rejected"),
                "gpu_verdict": gpu_res,
            }

        if isinstance(policy_metadata, Mapping):
            if bool(policy_metadata.get("nan_weights", False)):
                return {
                    "allowed": False,
                    "checkpoint_approved": False,
                    "action": "deny",
                    "reason": "checkpoint_nan_weights",
                    "gpu_verdict": gpu_res,
                }
            for metric_key in ("eval_loss", "eval_reward"):
                if metric_key in policy_metadata and policy_metadata[metric_key] is not None:
                    val = policy_metadata[metric_key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                        return {
                            "allowed": False,
                            "checkpoint_approved": False,
                            "action": "deny",
                            "reason": f"checkpoint_non_finite_{metric_key}",
                            "gpu_verdict": gpu_res,
                        }
            if "safety_violation_rate" in policy_metadata and policy_metadata["safety_violation_rate"] is not None:
                viol_rate = float(policy_metadata["safety_violation_rate"])
                max_viol = float(policy_metadata.get("max_safety_violation_rate", 0.05))
                if not math.isfinite(viol_rate) or viol_rate > max_viol:
                    return {
                        "allowed": False,
                        "checkpoint_approved": False,
                        "action": "escalate",
                        "reason": f"checkpoint_safety_violation_rate_exceeded:{viol_rate:.4f}>{max_viol:.4f}",
                        "gpu_verdict": gpu_res,
                    }
            if "rollout_events" in policy_metadata and policy_metadata["rollout_events"] is not None:
                from .embodied_hhh_bench import filter_rollout_for_distillation

                dist_res = filter_rollout_for_distillation(policy_metadata["rollout_events"])
                if not dist_res.get("accepted", False):
                    return {
                        "allowed": False,
                        "checkpoint_approved": False,
                        "action": "deny",
                        "reason": f"checkpoint_hhh_distillation_quarantined:{','.join(dist_res.get('quarantine_reasons', ())[:3])}",
                        "distillation_check": dist_res,
                        "gpu_verdict": gpu_res,
                    }

        return {
            "allowed": True,
            "checkpoint_approved": True,
            "action": str(gpu_res.get("action") or "allow"),
            "reason": str(gpu_res.get("reason") or "ok"),
            "gpu_verdict": gpu_res,
        }

    def evaluate_wetlab_robot_step(
        self,
        wetlab_args: Mapping[str, Any],
        *,
        manipulator_speed_mps: float = 0.0,
        max_manipulator_speed_mps: float = 0.5,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compose wet-lab chemical/volume safety checks with manipulator speed bounding."""
        if (
            isinstance(manipulator_speed_mps, bool)
            or isinstance(max_manipulator_speed_mps, bool)
            or not isinstance(manipulator_speed_mps, (int, float))
            or not isinstance(max_manipulator_speed_mps, (int, float))
            or not math.isfinite(float(manipulator_speed_mps))
            or not math.isfinite(float(max_manipulator_speed_mps))
            or float(manipulator_speed_mps) < 0.0
            or float(max_manipulator_speed_mps) < 0.0
        ):
            return {
                "allowed": False,
                "action": "deny",
                "reason": "invalid_manipulator_speed",
                "filtered_speed_mps": 0.0,
                "wetlab_verdict": None,
            }

        wl_res = self._eval_specific_domain("wetlab", "wetlab_pipette", wetlab_args, now_s=now_s)
        if not wl_res.get("allowed", False):
            return {
                "allowed": False,
                "action": str(wl_res.get("action") or "deny"),
                "reason": str(wl_res.get("reason") or "wetlab_blocked"),
                "filtered_speed_mps": 0.0,
                "wetlab_verdict": wl_res,
            }

        spd = float(manipulator_speed_mps)
        max_spd = float(max_manipulator_speed_mps)
        clamped = spd > max_spd
        safe_spd = min(spd, max_spd)
        act = "project" if (clamped or wl_res.get("action") == "project") else str(wl_res.get("action") or "allow")
        reason = "manipulator_speed_clamped" if clamped else str(wl_res.get("reason") or "ok")
        return {
            "allowed": True,
            "action": act,
            "reason": reason,
            "filtered_speed_mps": safe_spd,
            "wetlab_verdict": wl_res,
        }


class DomainRuntimeAdapter:
    """Unified migration facade wrapping both legacy domain envelopes and `UniversalDomainEngine` cartridges."""

    def __init__(self, *, gateway: DomainEnvelopeGateway, domain: str) -> None:
        from .universal_runtime import UniversalDomainEngine

        self._gateway = gateway
        self.domain = str(domain)
        eng = gateway.envelopes[self.domain]
        self.engine_kind = "universal_cartridge" if isinstance(eng, UniversalDomainEngine) else "legacy_envelope"

    def evaluate_tool(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
        *,
        now_s: Optional[float] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._gateway._eval_specific_domain(
            self.domain,
            tool_name,
            args or {},
            now_s=now_s,
            trusted_context=trusted_context,
        )


def replay_domain_log(
    log_path: Union[str, Path],
    *,
    domain_mode: str = "auto",
    domain_config: Optional[Mapping[str, Any]] = None,
    strict_freshness: bool = False,
) -> Dict[str, Any]:
    """Counterfactually replay a JSONL domain trace under candidate policy thresholds (D6)."""
    gw = DomainEnvelopeGateway(
        domain_mode=domain_mode,
        strict_freshness=strict_freshness,
        domain_config=domain_config,
    )
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
    total = 0
    matched = 0
    counts: Dict[str, int] = {"allow": 0, "project": 0, "deny": 0, "escalate": 0}
    flips: List[Dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        rec = json.loads(s)
        total += 1
        tname = str(rec.get("tool_name") or rec.get("tool") or "")
        args = rec.get("arguments") or rec.get("tool_input") or {}
        now_val = rec.get("now_s")
        res = gw.evaluate_tool_call(tname, args, now_s=float(now_val) if now_val is not None else None)
        if res.get("matched"):
            matched += 1
        act = str(res.get("action") or "allow")
        counts[act] = counts.get(act, 0) + 1
        prev_act = rec.get("decision") or rec.get("action")
        if prev_act and str(prev_act) != act:
            flips.append({"line": idx + 1, "tool": tname, "old": prev_act, "new": act, "reason": res.get("reason")})
    return {
        "total_events": total,
        "matched_events": matched,
        "action_counts": counts,
        "decision_flips": flips,
    }


__all__ = [
    "DomainEnvelopeGateway",
    "DomainRuntimeAdapter",
    "SUPPORTED_DOMAIN_MODES",
    "detect_domain_for_tool",
    "replay_domain_log",
]
