"""CI Gate: TCB Import Firewall, ``python -O`` Assert-Free Security Core, & Cross-Manifest Version Parity.

Verifies three structural invariants across the repository:
  1. Zero bare ``assert`` statements inside all ``CORE_SECURITY_MODULES`` (preventing
     silent removal of security/epistemic checks under ``python -O``).
  2. Strict Tier-0 Security & Epistemic TCB import firewall: core security and epistemic
     kernel modules must never import from ``experimental/``, ``trials/``, ``world/``,
     ``recall/``, ``evolution/``, or top-level lab scripts.
  3. Exact version synchronization across ``pyproject.toml``, ``aetheris_microbrains/__init__.py``,
     ``rust/aetheris-gate/Cargo.toml``, ``rust/aetheris-rt-core/Cargo.toml``,
     ``wasm-sdk/package.json``, and all host plugin manifests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import aetheris_microbrains as mb  # noqa: E402
from aetheris_microbrains.core.packaging_manifest import (  # noqa: E402
    CORE_SECURITY_MODULES,
    LAB_RESEARCH_MODULES,
    MINIMAL_TCB_MODULES,
)

TIER0_STRICT_FIREWALL_MODULES: Set[str] = set(MINIMAL_TCB_MODULES) | {
    "core/conditional_plan_verifier",
    "core/epistemic_runtime",
    "core/epistemic_cbf_bridge",
    "core/identifiability_gate",
    "core/telemetry_channel_calculus",
    "core/mutation_outcome_guard",
    "core/conservation_and_matching",
    "core/horizon_ridethrough_gate",
    "core/catalog_stability_guard",
    "core/spatial_permanence_guard",
    "core/eval_integrity_auditor",
    "core/claim_evidence_verifier",
    "core/measurement_contract",
    "core/cisa",
    "core/capability_tokens",
    "core/capability_enforcer",
    "core/mcp_security",
    "core/security_hardening",
    "core/ed25519_and_uri_guard",
    "core/scientific_discovery_engine",
    "core/symbolic_dimensional_engine",
    "core/differential_operator_calculus",
    "core/metrology_and_meta_analysis",
    "core/active_experimental_design",
    "core/scientific_artifact_exporter",
    "core/sequential_science_stats",
    "core/causal_discovery_verifier",
    "core/domain_cartridges_v026",
    "core/cross_domain_coupling",
    "core/temporal_ltl_monitor",
    "core/provenance_flow_ledger",
    "core/cegis_repair_synthesizer",
    "core/byzantine_quorum_arbiter",
    "core/streaming_prefix_interceptor",
    "core/conformal_shift_detector",
    "core/regime_kinematic_invariance",
    "core/spectral_window_firewall",
    "core/predictive_information_decomposer",
    "core/topology_diode_and_merge_guard",
    "core/bellman_maintenance_and_judge_canary",
    "core/fracture_and_fouling_physics",
    "core/contact_wrench_and_bimanual",
    "core/passivity_and_chunk_splicer",
    "core/stoichiometry_and_thermodynamics",
    "core/symbolic_law_identifiability",
    "core/compositional_and_censoring_stats",
    "core/domain_cartridges_v031",
    "core/net_canonical_authority",
    "core/safe_fs_and_vault_quarantine",
    "core/crypto_key_hierarchy",
    "core/verified_reflex_sentinel",
    "core/skill_capsule_orchestrator",
    "core/morphology_and_vault",
    "core/cross_modal_scope_shield",
    "core/deformable_tether_and_thermal_derating",
    "core/teleop_delay_smith_and_impact_cbf",
    "core/numerical_pde_and_conservation_auditor",
    "core/chemical_kinetics_and_equivalence_stats",
    "core/domain_cartridges_v033",
    "core/trajectory_frame_invariance",
    "core/physics_deception_and_coupled_load",
    "core/progressive_triage_and_modal_verifier",
    "core/observed_constraint_and_omission_gate",
    "core/durable_epistemic_memory_and_ab_eval",
    "core/domain_cartridges_v034",
    "core/autonomous_memetic_and_invariant_guard",
    "core/autonomous_monitor_and_cot_isolation",
    "core/verifier_isolation_and_cheat_genealogy",
    "core/autonomous_counterfactual_and_remediation",
    "core/domain_cartridges_v035",
    "core/native_rt_bridge",
    "core/vla_chunk_horizon",
    "core/contact_mode_automaton",
    "core/online_payload_friction_cbf",
    "core/closed_loop_robotics_qualification",
    "core/covert_exfil_firewall",
    "core/web_dom_and_phishing_shield",
    "core/dpop_and_webhook_auth",
    "core/package_supply_chain_firewall",
    "core/localhost_daemon_shield",
    "core/tls_spki_and_http_sig",
    "core/polyglot_and_active_content_shield",
    "core/http_smuggling_oauth_and_git_shield",
    "core/transparency_merkle_and_slsa",
    "core/websocket_and_browser_cdp_firewall",
    "core/json_desync_and_protocol_downgrade_shield",
    "core/resultant_manifest_cicd_and_tunnel_firewall",
    "core/agent_lineage_memory_and_spotlighting_guard",
    "core/intent_action_lock_and_value_flow",
    "core/transactional_execution_and_rollback_supervisor",
    "core/distributed_trust_fabric_and_quarantine_gossip",
    "core/anti_reward_hacking_and_test_integrity",
    "core/agent_commit_provenance_and_slsa_ledger",
    "core/physics_residual_and_fieldbus_supervisor",
    "core/policy_supply_chain_and_sandbox_closure",
    "core/cooperative_manipulation_and_wave_teleop",
    "core/cua_visual_and_mcp_sampling_firewall",
    "core/os_capability_boundary_and_toctou_guard",
    "core/dexterous_thermal_and_fleet_cbf_supervisor",
    "core/cemcs_policy_synthesizer_and_killchain_capacity",
    "core/nonrigid_slosh_snag_and_traversability_cbf",
    "core/ai_datacenter_grid_and_liquid_cooling_supervisor",
    "core/cloud_sre_db_iam_and_netops_supervisor",
    "core/clinical_surgical_radonc_and_gmp_supervisor",
    "core/autonomous_mobility_space_v2x_and_v2g_supervisor",
    "core/industrial_sis_2oo3_h2_lng_and_subsurface_supervisor",
    "core/semiconductor_fab_fusion_quench_and_quantum_cryo_supervisor",
    "core/shared_security_state",
    "core/maritime_aviation_vertical_civil_and_subsea_supervisor",
    "core/water_ro_bms_telecom_exo_and_ui_witness_supervisor",
    "core/autonomy_rl_swarm_commerce_and_legal_supervisor",
    "core/sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor",
    "core/domain_evidence_matrix",
    "core/biofoundry_calorimetry_and_closed_loop_medtech_guard",
    "core/exact_i128_treasury_onchain_and_pretrade_guard",
    "core/indoubt_mutation_lifecycle_and_deferral_firewall",
    "core/temporal_epoch_exposure_quarantine_and_eval_auditor",
    "core/evidence_provenance_kernel",
    "core/causal_effect_dag",
    "core/physical_transition_witness",
    "core/hook_coexistence",
    "core/clawmetry_bridge",
    "core/approval_bound_escalation",
    "core/semantic_video_bottleneck_guard",
    "core/high_dim_action_token_arbiter",
    "core/vector_space_contract",
    "core/action_token_session",
    "core/opaque_dataflow_handles",
    "core/split_anchor_eprocess",
    "core/latent_cbf_and_capture_point",
    "core/counterfactual_memory_firewall",
    "core/agent_traffic_benchmark",
    "core/atif_v2_engine",
    "core/atif_attestation",
    "core/atif_canonical_replay",
    "core/atif_cyber_physical_extensions",
}

FORBIDDEN_TIER0_PREFIXES = (
    "aetheris_microbrains.experimental",
    "aetheris_microbrains.trials",
    "aetheris_microbrains.world",
    "aetheris_microbrains.recall",
    "aetheris_microbrains.evolution",
    "aetheris_microbrains.tools",
    "numpy",
    "torch",
    "scipy",
)

LAB_TOP_LEVEL = {
    f"aetheris_microbrains.{m.replace('/', '.')}"
    for m in LAB_RESEARCH_MODULES
}

# Pre-existing optional `[router]` Layer-2 MoE lazy fallbacks inside `core/layered_decision_engine.py`
# (must never appear at module top-level; verified zero-numpy at import by `verify-core --strict`).
KNOWN_LAZY_ROUTER_IMPORTS: Dict[str, Set[str]] = {
    "core/layered_decision_engine": {
        "aetheris_microbrains.core.analytical_micro_transformer",
        "aetheris_microbrains.core.tool_routing_moe",
    }
}

# DSH / Cordis host bundle uses fixed Cordis package schema version 1.0.0.
FIXED_SCHEMA_MANIFEST_VERSIONS: Dict[str, str] = {
    "aetheris_microbrains/host_bundles/dsh-aetheris-microbrains-bundle/package.json": "1.0.0",
}


def _resolve_module_imports(pkg_root: Path, mod_rel: str, tree: ast.AST) -> Set[str]:
    parts = ["aetheris_microbrains"] + [p for p in mod_rel.split("/")[:-1] if p]
    resolved: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = parts[: len(parts) - (node.level - 1)] if node.level > 1 else list(parts)
                sub = node.module.split(".") if node.module else []
                target = ".".join(base + sub)
            else:
                target = node.module or ""
            if target:
                resolved.add(target)
            for alias in node.names:
                if alias.name and alias.name != "*":
                    cand = f"{target}.{alias.name}" if target else alias.name
                    rel_path = cand.removeprefix("aetheris_microbrains.").replace(".", "/")
                    if (pkg_root / f"{rel_path}.py").is_file() or (pkg_root / rel_path / "__init__.py").is_file():
                        resolved.add(cand)
    return resolved


def _extract_toml_version(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if not m:
        raise ValueError(f"missing version in {path}")
    return m.group(1)


def _extract_json_version(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "version" in data:
        return str(data["version"])
    plugins = data.get("plugins")
    if isinstance(plugins, list) and plugins and "version" in plugins[0]:
        return str(plugins[0]["version"])
    raise ValueError(f"missing version in {path}")


def main() -> int:
    pkg_root = REPO_ROOT / "aetheris_microbrains"
    errors: List[str] = []

    # 1. Zero bare `assert` statements across all CORE_SECURITY_MODULES
    for mod in CORE_SECURITY_MODULES:
        fpath = pkg_root / f"{mod}.py"
        if not fpath.is_file():
            errors.append(f"missing core module: {mod}.py")
            continue
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                errors.append(f"bare assert in core module {mod}.py:{node.lineno} (unsafe under python -O)")

        # 2. Tier-0 TCB strict import firewall
        if mod in TIER0_STRICT_FIREWALL_MODULES:
            top_only_nodes = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
            top_imports = _resolve_module_imports(pkg_root, mod, ast.Module(body=top_only_nodes, type_ignores=[]))
            all_imports = _resolve_module_imports(pkg_root, mod, tree)
            allowed_lazy = KNOWN_LAZY_ROUTER_IMPORTS.get(mod, set())
            for imp in sorted(all_imports):
                if imp.startswith(FORBIDDEN_TIER0_PREFIXES) or imp in LAB_TOP_LEVEL:
                    if imp in allowed_lazy and imp not in top_imports:
                        continue
                    errors.append(f"Tier-0 TCB firewall violation: {mod}.py imports {imp!r}")

    # 3. Cross-manifest version synchronization
    canonical = mb.__version__
    manifest_versions: Dict[str, str] = {
        "pyproject.toml": _extract_toml_version(REPO_ROOT / "pyproject.toml"),
        "rust/aetheris-gate/Cargo.toml": _extract_toml_version(REPO_ROOT / "rust" / "aetheris-gate" / "Cargo.toml"),
        "rust/aetheris-rt-core/Cargo.toml": _extract_toml_version(REPO_ROOT / "rust" / "aetheris-rt-core" / "Cargo.toml"),
        "wasm-sdk/package.json": _extract_json_version(REPO_ROOT / "wasm-sdk" / "package.json"),
        ".antigravity-plugin/plugin.json": _extract_json_version(REPO_ROOT / ".antigravity-plugin" / "plugin.json"),
        ".codex-plugin/plugin.json": _extract_json_version(REPO_ROOT / ".codex-plugin" / "plugin.json"),
        ".zcode-plugin/plugin.json": _extract_json_version(REPO_ROOT / ".zcode-plugin" / "plugin.json"),
        "kimi.plugin.json": _extract_json_version(REPO_ROOT / "kimi.plugin.json"),
        "marketplace.json": _extract_json_version(REPO_ROOT / "marketplace.json"),
    }
    for bundle_manifest in sorted((pkg_root / "host_bundles").rglob("*.json")):
        if bundle_manifest.name not in {"package.json", "plugin.json", "openclaw.plugin.json"}:
            continue
        rel = bundle_manifest.relative_to(REPO_ROOT).as_posix()
        manifest_versions[rel] = _extract_json_version(bundle_manifest)

    for label, ver in sorted(manifest_versions.items()):
        expected_ver = FIXED_SCHEMA_MANIFEST_VERSIONS.get(label, canonical)
        if ver != expected_ver:
            errors.append(f"version drift in {label}: {ver!r} != {expected_ver!r}")

    # Permanent CI collection hygiene: forbid unguarded top-level optional-extra imports in tests/
    optional_pkgs = {"yaml", "fastapi", "starlette", "uvicorn", "pydantic", "mcp", "fastmcp", "mujoco", "torch", "scipy", "tree_sitter"}
    for test_file in sorted((pkg_root / "tests").glob("test_*.py")):
        src = test_file.read_text(encoding="utf-8", errors="ignore")
        if "importorskip" in src:
            continue
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in optional_pkgs:
                        errors.append(f"unguarded top-level optional import {alias.name!r} in {test_file.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in optional_pkgs or "microbrain_server" in node.module:
                    errors.append(f"unguarded top-level optional import {node.module!r} in {test_file.name}:{node.lineno}")

    if errors:
        for err in errors:
            print(f"[TCB-BOUNDARY-FAIL] {err}", file=sys.stderr)
        return 1

    print(
        f"TCB boundary & version parity verified: {len(CORE_SECURITY_MODULES)} assert-free core modules, "
        f"{len(TIER0_STRICT_FIREWALL_MODULES)} Tier-0 firewall modules, version={canonical}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
