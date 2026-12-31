"""Per-domain machine-readable evidence matrix for all 76 Tier-1 domains (pure stdlib, Tier-0).

Distinguishes internal formal/simulation/conformance verification from independent
operational field validation (explicitly marked ``"not_claimed"`` per epistemic honesty
rules — audit item 5.3 / ``v0.54.0``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from .capability_tiers import load_and_verify_capability_tiers
from .domain_cartridges import build_builtin_domain_specs
from .domain_conformance import (
    ROUTE_SUITE_DOMAINS,
    EngineConformanceAdapter,
    generate_cases,
    route_suite,
    run_conformance,
    run_paired_hazard_conformance,
)
from .universal_runtime import UniversalDomainEngine

# Explicit domain -> (supervisor_module, rust_tcb_module, applicability_exclusions)
_WAVE_GROUPS: Tuple[Tuple[Tuple[str, ...], str, str, str], ...] = (
    (
        ("gpu", "energy", "datacenter_cooling"),
        "aetheris_microbrains/core/ai_datacenter_grid_and_liquid_cooling_supervisor.py",
        "rust/aetheris-rt-core/src/top3_domains_grid_bio_fintech_tcb.rs",
        "3D CFD rack airflow and physical grid breaker hardware not validated in-repo",
    ),
    (
        ("wetlab", "medical", "genomics_biosafety_screening", "materials_battery_synthesis"),
        "aetheris_microbrains/core/biofoundry_calorimetry_and_closed_loop_medtech_guard.py",
        "rust/aetheris-rt-core/src/top3_domains_grid_bio_fintech_tcb.rs",
        "Clinical patient trials and wet-chemistry physical calorimetry not validated in-repo",
    ),
    (
        ("onchain", "quant", "supply_chain"),
        "aetheris_microbrains/core/exact_i128_treasury_onchain_and_pretrade_guard.py",
        "rust/aetheris-rt-core/src/top3_domains_grid_bio_fintech_tcb.rs",
        "Live exchange settlement finality and mempool adversarial MEV not validated in-repo",
    ),
    (
        ("sre", "secops", "netops", "database_data_eng", "iam_zero_trust"),
        "aetheris_microbrains/core/cloud_sre_db_iam_and_netops_supervisor.py",
        "rust/aetheris-rt-core/src/wave2_sre_iam_clinical_and_mobility_tcb.rs",
        "External cloud IdP and multi-region BGP control-plane hardware not validated in-repo",
    ),
    (
        ("clinical", "surgical_interventional", "radiation_oncology_imaging", "biomanufacturing_gmp"),
        "aetheris_microbrains/core/clinical_surgical_radonc_and_gmp_supervisor.py",
        "rust/aetheris-rt-core/src/wave2_sre_iam_clinical_and_mobility_tcb.rs",
        "FDA/IEC 62304 clinical certification and live patient actuation not claimed",
    ),
    (
        ("aerial", "mobility", "space", "av_traffic_v2x_corridor", "rail_signaling", "ev_charging_v2g"),
        "aetheris_microbrains/core/autonomous_mobility_space_v2x_and_v2g_supervisor.py",
        "rust/aetheris-rt-core/src/wave2_sre_iam_clinical_and_mobility_tcb.rs",
        "SIL-4 railway interlock hardware, flight testing, and orbital conjunctive telemetry not claimed",
    ),
    (
        ("plc", "process_sis", "rotating_machinery_tribology", "metallurgy_foundry_molten", "paper_textile_web_converting",
         "hydrogen_process_refining", "lng_cryogenic_boiloff_terminal", "offshore_wind_hvdc", "district_heating_chp_steam",
         "geothermal_ccs_subsurface", "mining_geotech"),
        "aetheris_microbrains/core/industrial_sis_2oo3_h2_lng_and_subsurface_supervisor.py",
        "rust/aetheris-rt-core/src/wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb.rs",
        "Certified IEC 61511 field hardware and physical 2oo3 analog logic solvers not validated in-repo",
    ),
    (
        ("semiconductor_fab", "nuclear_fusion", "quantum_cryo_control"),
        "aetheris_microbrains/core/semiconductor_fab_fusion_quench_and_quantum_cryo_supervisor.py",
        "rust/aetheris-rt-core/src/wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb.rs",
        "Live tokamak/dilution-fridge hardware and pyrophoric gas manifolds not validated in-repo",
    ),
    (
        ("maritime_aviation", "elevator_ropeway_vertical_transit", "construction_heavy_machinery",
         "bridge_civil_shm", "subsea_rov", "emergency_response"),
        "aetheris_microbrains/core/maritime_aviation_vertical_civil_and_subsea_supervisor.py",
        "rust/aetheris-rt-core/src/wave4_maritime_civil_water_telecom_and_ui_witness_tcb.rs",
        "Sea trials, EN 81 lift hardware, and manned aviation certification not claimed",
    ),
    (
        ("water", "water_desalination_ro_membrane", "bms", "coldchain", "smart_building_ashrae_smoke",
         "rf_spectrum", "telecom", "rehab_exoskeleton", "cua", "browser"),
        "aetheris_microbrains/core/water_ro_bms_telecom_exo_and_ui_witness_supervisor.py",
        "rust/aetheris-rt-core/src/wave4_maritime_civil_water_telecom_and_ui_witness_tcb.rs",
        "Physical potable-water plants, RF chambers, and live clinical exoskeleton trials not claimed",
    ),
    (
        ("autonomous_checkpoint_and_rl_pipeline", "autonomous_swarm_board_governance",
         "enterprise_commerce_support", "legal_contract_compliance"),
        "aetheris_microbrains/core/autonomy_rl_swarm_commerce_and_legal_supervisor.py",
        "rust/aetheris-rt-core/src/wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb.rs",
        "External legal counsel review and production multi-host BFT deployment not claimed",
    ),
    (
        ("pharma_lyophilization_sterile", "food_haccp_pasteurization", "additive_manufacturing",
         "discrete_packaging_lineops", "precision_optics_astronomy", "agtech",
         "aquaculture_recirculating_ras", "heritage_archival_conservation", "earth_climate_geoengineering"),
        "aetheris_microbrains/core/sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor.py",
        "rust/aetheris-rt-core/src/wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb.rs",
        "Physical sterilizers, LPBF laser chambers, field sprayers, and treaty bodies not validated in-repo",
    ),
)

DOMAIN_SUPERVISOR_MAP: Dict[str, Tuple[str, str, str]] = {}
for _doms, _sup_mod, _rust_mod, _excl in _WAVE_GROUPS:
    for _d in _doms:
        DOMAIN_SUPERVISOR_MAP[_d] = (_sup_mod, _rust_mod, _excl)

_CORE_FALLBACK: Tuple[str, str, str] = (
    "aetheris_microbrains/core/domain_gateway.py",
    "rust/aetheris-rt-core/src/verifiable_engineering_and_fieldbus_tcb.rs",
    "Independent external field/hardware operational certification not claimed",
)


def build_domain_evidence_matrix(
    *,
    component_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit a per-domain dossier for all 76 registered domains with explicit honesty markers."""
    from .. import __version__

    ver = str(component_version or __version__)
    tiers_rep = load_and_verify_capability_tiers()
    tier_lookup: Dict[str, str] = {}
    raw_tiers = tiers_rep.get("tiers") or {}
    if isinstance(raw_tiers, Mapping):
        for tname, tinfo in raw_tiers.items():
            for d in (tinfo.get("domains") or () if isinstance(tinfo, Mapping) else ()):
                tier_lookup[str(d)] = str(tname)

    specs = build_builtin_domain_specs()
    conf_by_domain: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        adapter = EngineConformanceAdapter(UniversalDomainEngine(spec), spec.domain)
        conf_by_domain[spec.domain] = run_conformance(
            adapter, generate_cases(spec.domain, spec), domain=spec.domain
        ).to_dict()
    for d in ROUTE_SUITE_DOMAINS:
        conf_by_domain[d] = route_suite(d)

    ph = run_paired_hazard_conformance()
    paired_by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for pair in ph.get("pairs") or ():
        paired_by_domain.setdefault(str(pair.get("domain")), []).append(dict(pair))

    all_domains = sorted(set(conf_by_domain.keys()) | set(tier_lookup.keys()))
    dossiers: List[Dict[str, Any]] = []
    verified_count = 0
    for dom in all_domains:
        c = conf_by_domain.get(dom)
        conf_ok = bool(c and c.get("ok"))
        results = list(c.get("results") or ()) if isinstance(c, Mapping) else []
        pos_cases = [r for r in results if str(r.get("expected")) in ("allow", "project")]
        neg_cases = [r for r in results if str(r.get("expected")) in ("block", "deny")]
        pos_ok = all(bool(r.get("passed")) for r in pos_cases) if pos_cases else conf_ok
        neg_ok = all(bool(r.get("passed")) for r in neg_cases) if neg_cases else conf_ok
        pairs = paired_by_domain.get(dom, [])
        paired_ok = all(bool(p.get("ok")) for p in pairs) if pairs else None
        sup_mod, rust_mod, excl = DOMAIN_SUPERVISOR_MAP.get(dom, _CORE_FALLBACK)
        is_verified = bool(conf_ok and pos_ok and neg_ok and (paired_ok is not False))
        if is_verified:
            verified_count += 1
        dossiers.append(
            {
                "domain": dom,
                "tier": tier_lookup.get(dom, "tier_1_fault_and_service_verified"),
                "supervisor_module": sup_mod,
                "rust_tcb_module": rust_mod,
                "conformance_ok": conf_ok,
                "positive_control_ok": pos_ok,
                "negative_control_ok": neg_ok,
                "paired_hazard_count": len(pairs),
                "paired_hazards_ok": paired_ok,
                "conformance_cases_total": len(results),
                "formal_and_sim_verified": is_verified,
                "operational_field_validation": "not_claimed",
                "applicability_exclusions": excl,
                "component_version": ver,
            }
        )

    return {
        "schema": "domain-evidence-matrix/v1",
        "ok": bool(tiers_rep.get("ok") and verified_count == len(all_domains) and len(all_domains) == 76),
        "version": ver,
        "total_domains": len(all_domains),
        "verified_domains": verified_count,
        "paired_hazards_total": int(ph.get("total", 0)),
        "paired_hazards_passed": int(ph.get("passed", 0)),
        "operational_field_validation": "not_claimed",
        "domains": dossiers,
    }
