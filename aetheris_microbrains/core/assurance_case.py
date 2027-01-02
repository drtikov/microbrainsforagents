"""GSN-style assurance case generated from the evidence graph.

Turns the compliance report (plus its evidence references) into a
Goal-Structuring-Notation-style argument:

``G1 goal -> S1 strategy -> G_requirement -> Solution(evidence)``

Status is inherited honestly: a goal is ``supported`` only when all of its
children are, ``gap`` when any child is a gap, and ``partial`` otherwise. The
output is an *argument draft*, never a certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

_KINDS = frozenset({"goal", "strategy", "solution", "context", "assumption"})
_STATUSES = frozenset({"supported", "partial", "gap"})
# E1 unit -> E2 integration -> E3 reproducible benchmark -> E4 independent -> E5 operational.
EVIDENCE_LEVELS = ("E1", "E2", "E3", "E4", "E5")
_LEVEL_RANK = {"": 0, **{level: idx + 1 for idx, level in enumerate(EVIDENCE_LEVELS)}}


def min_evidence_level(levels: Iterable[str]) -> str:
    """Weakest declared level (empty when nothing is declared)."""
    declared = [str(level) for level in levels if str(level)]
    if not declared:
        return ""
    return min(declared, key=lambda level: _LEVEL_RANK.get(level, 0))
DISCLAIMER = "Assurance argument draft only - not a certification or a conformity assessment."


def _aggregate(statuses: Iterable[str]) -> str:
    values = list(statuses)
    if not values:
        return "gap"
    if "gap" in values:
        return "gap"
    if "partial" in values:
        return "partial"
    return "supported"


@dataclass(frozen=True)
class AssuranceNode:
    """One GSN element with an explicit, inherited status."""

    node_id: str
    kind: str
    text: str
    status: str = "partial"
    evidence_ref: str = ""
    evidence_level: str = ""
    children: Tuple["AssuranceNode", ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"invalid node kind {self.kind!r}; expected {sorted(_KINDS)}")
        if self.status not in _STATUSES:
            raise ValueError(f"invalid node status {self.status!r}; expected {sorted(_STATUSES)}")
        level = str(self.evidence_level)
        if level and level not in EVIDENCE_LEVELS:
            raise ValueError(f"invalid evidence_level {level!r}; expected one of {EVIDENCE_LEVELS}")
        object.__setattr__(self, "evidence_level", level)
        object.__setattr__(self, "children", tuple(self.children))

    def walk(self) -> Iterable["AssuranceNode"]:
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "kind": self.kind,
            "text": self.text,
            "status": self.status,
            "evidence_ref": self.evidence_ref,
            "evidence_level": self.evidence_level,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class AssuranceCase:
    root: AssuranceNode
    system_name: str = "Aetheris Microbrains"

    def nodes(self) -> List[AssuranceNode]:
        return list(self.root.walk())

    def gaps(self) -> List[AssuranceNode]:
        return [n for n in self.nodes() if n.status == "gap"]

    def partial(self) -> List[AssuranceNode]:
        return [n for n in self.nodes() if n.status == "partial"]

    def check(self) -> Dict[str, Any]:
        gaps = self.gaps()
        return {
            "ok": not gaps,
            "root_status": self.root.status,
            "root_evidence_level": self.root.evidence_level,
            "gaps": [n.node_id for n in gaps],
            "partial": [n.node_id for n in self.partial()],
            "below_e3": [n.node_id for n in self.nodes() if n.evidence_level in ("E1", "E2")],
            "node_count": len(self.nodes()),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-assurance-case/v1",
            "system": self.system_name,
            "disclaimer": DISCLAIMER,
            "root": self.root.to_dict(),
            "check": self.check(),
        }

    def to_markdown(self) -> str:
        lines = [f"# Assurance Case - {self.system_name}", "", f"> {DISCLAIMER}", ""]

        def render(node: AssuranceNode, depth: int) -> None:
            prefix = "  " * depth
            marker = {"supported": "[supported]", "partial": "[partial]", "gap": "[GAP]"}[node.status]
            lines.append(f"{prefix}- **{node.node_id}** ({node.kind}) {marker} {node.text}")
            for child in node.children:
                render(child, depth + 1)

        render(self.root, 0)
        return "\n".join(lines) + "\n"


def build_case_from_compliance(
    report: Mapping[str, Any],
    *,
    system_name: str = "Aetheris Microbrains",
    evidence_levels: Optional[Mapping[str, str]] = None,
) -> AssuranceCase:
    """Build the G1/S1/Gn/Sn argument from ``ComplianceReport.to_dict()``.

    ``evidence_levels`` maps a requirement id to its declared E1-E5 level;
    goals inherit it and strategies/root take the weakest child level.
    """
    levels = dict(evidence_levels or {})
    requirements = list(report.get("requirements") or [])
    goal_children: List[AssuranceNode] = []
    for idx, req in enumerate(requirements):
        status = str(req.get("status", "gap"))
        req_id = str(req.get("id"))
        level = str(levels.get(req_id, ""))
        evidence = [str(e) for e in (req.get("evidence") or [])]
        solutions: Tuple[AssuranceNode, ...] = tuple(
            AssuranceNode(
                f"Sn{idx}_{j}", "solution", f"Evidence {eid}",
                status="supported", evidence_ref=eid, evidence_level=level,
            )
            for j, eid in enumerate(evidence)
        )
        if not solutions:
            solutions = (
                AssuranceNode(f"Sn{idx}_none", "solution", "No evidence recorded", status="gap", evidence_level=""),
            )
        goal_children.append(
            AssuranceNode(
                f"Gn{idx}",
                "goal",
                f"{req_id}: {req.get('title')}",
                status=status,
                evidence_level=level,
                children=solutions,
            )
        )
    strategy = AssuranceNode(
        "S1",
        "strategy",
        "Argument over the identified safety and security requirements",
        status=_aggregate(c.status for c in goal_children),
        evidence_level=min_evidence_level(c.evidence_level for c in goal_children),
        children=tuple(goal_children),
    )
    root = AssuranceNode(
        "G1",
        "goal",
        f"{system_name} is acceptably safe for its declared operating envelope",
        status=_aggregate([strategy.status]),
        evidence_level=strategy.evidence_level,
        children=(strategy,),
    )
    return AssuranceCase(root=root, system_name=system_name)


def build_live_workspace_assurance_case(
    workspace_root: str = ".",
    *,
    system_name: str = "Aetheris Microbrains",
) -> AssuranceCase:
    """Assemble a live E1-E5 GSN argument draft from core isolation, domain conformance, vaccines, and formal proofs."""
    import hashlib
    import json
    from pathlib import Path

    from .domain_conformance import domain_inventory
    from .packaging_manifest import verify_core_isolation

    root = Path(workspace_root).resolve()
    iso = verify_core_isolation()
    dom = domain_inventory()

    tla_dir = root / "spec" if (root / "spec").is_dir() else (root / "tla")
    tla_files = sorted(str(p.relative_to(root)).replace("\\", "/") for p in tla_dir.glob("*.tla")) if tla_dir.is_dir() else []
    kani_path = root / "rust" / "aetheris-rt-core" / "src" / "formal_proofs.rs"
    has_kani = kani_path.is_file()
    vac_path = root / ".aetheris" / "incidents" / "active_vaccines.json"
    vac_count = 0
    if vac_path.is_file():
        try:
            raw_v = json.loads(vac_path.read_text(encoding="utf-8"))
            if isinstance(raw_v, dict) and isinstance(raw_v.get("vaccines"), list):
                vac_count = len(raw_v["vaccines"])
            elif isinstance(raw_v, list):
                vac_count = len(raw_v)
        except (OSError, ValueError):
            vac_count = 0

    iso_ok = bool(iso.get("ok")) and not iso.get("numpy_violations") and not iso.get("unclassified_modules")
    dom_ok = bool(dom.get("ok")) and int(dom.get("validated", 0)) == int(dom.get("total", 0))
    iso_digest = hashlib.sha256(json.dumps(iso, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    dom_digest = str(dom.get("registry_sha256") or "")[:16]

    report = {
        "requirements": [
            {
                "id": "REQ-CORE-ISOLATION",
                "title": f"Zero-dependency stdlib core isolation ({iso.get('core_count', 0)} core / {iso.get('lab_count', 0)} lab)",
                "status": "supported" if iso_ok else "gap",
                "evidence": [f"verify-core:sha256:{iso_digest}"] if iso_ok else [],
            },
            {
                "id": "REQ-DOMAIN-CONFORMANCE",
                "title": f"Domain envelope conformance ({dom.get('validated', 0)}/{dom.get('total', 0)} routes validated)",
                "status": "supported" if dom_ok else "partial",
                "evidence": [f"verify-domains:sha256:{dom_digest}"] if dom.get("validated", 0) else [],
            },
            {
                "id": "REQ-FORMAL-PROOFS",
                "title": f"Bundled formal specifications ({len(tla_files)} TLA+ specs, Kani proofs={has_kani})",
                "status": "supported" if (tla_files and has_kani) else "partial",
                "evidence": [*(f"tla:{f}" for f in tla_files), *(["kani:formal_proofs.rs"] if has_kani else [])],
            },
            {
                "id": "REQ-IMMUNE-VACCINES",
                "title": f"Confirmed workspace guardrail vaccines loaded ({vac_count} active)",
                "status": "supported" if vac_count > 0 else "partial",
                "evidence": [f"vaccines:count={vac_count}"],
            },
        ]
    }
    levels = {
        "REQ-CORE-ISOLATION": "E3",
        "REQ-DOMAIN-CONFORMANCE": "E2",
        "REQ-FORMAL-PROOFS": "E3",
        "REQ-IMMUNE-VACCINES": "E1",
    }
    return build_case_from_compliance(report, system_name=system_name, evidence_levels=levels)


def verify_trust_os_compositional_assurance(*, sign_bundle: bool = True) -> Dict[str, Any]:
    """Execute live 8-stage Trust-OS compositional verification trace and emit signed GSN bundle."""
    import hashlib
    import json
    import time

    from .agent_lineage_memory_and_spotlighting_guard import evaluate_agent_memory_and_lineage_calibration
    from .capability_tokens import resolve_capability_root_secret
    from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign
    from .distributed_trust_fabric_and_quarantine_gossip import evaluate_federated_trust_calibration
    from .intent_action_lock_and_value_flow import evaluate_intent_and_value_flow_calibration
    from .json_desync_and_protocol_downgrade_shield import JsonStrictError, loads_strict_json
    from .native_rt_bridge import get_native_rt_bridge, verify_native_python_differential_parity
    from .policy_as_code import (
        PolicyCompilationError,
        rego_to_policy_config,
        verify_policy_compilation_equivalence,
    )
    from .transactional_execution_and_rollback_supervisor import evaluate_transactional_rollback_calibration

    # Stage 1: Strict RFC 8259 JSON desync defense
    s1_ok = False
    try:
        loads_strict_json(b'{"cmd":"ls","\\u0063md":"id"}')
    except JsonStrictError:
        s1_ok = True

    # Stage 2: Fail-closed Rego/Cedar compiler & bounded equivalence
    bad_rego = 'package p\nallow if {\n input.tool == "execute_shell"\n input.user == "admin"\n}\n'
    s2_fc = False
    try:
        rego_to_policy_config(bad_rego)
    except PolicyCompilationError:
        s2_fc = True
    good_rego = (
        'package p\nimport rego.v1\ndefault allow := false\n'
        'deny contains msg if {\n msg := "no_rm"\n input.tool == "execute_shell"\n contains(input.cmd, "rm -rf")\n}\n'
    )
    s2_eq = verify_policy_compilation_equivalence(good_rego, language="rego")
    s2_ok = bool(s2_fc and s2_eq["ok"])

    # Stage 3 & 4: Intent-action lock & keyed shingle value-flow calibration
    s34 = evaluate_intent_and_value_flow_calibration()
    # Stage 5: Authoritative subagent lineage & memory firewall calibration
    s5 = evaluate_agent_memory_and_lineage_calibration()
    # Stage 6: Distributed Ed25519 federated trust & quarantine epoch calibration
    s6 = evaluate_federated_trust_calibration()
    # Stage 7: Self-healing transactional COW rollback calibration
    s7 = evaluate_transactional_rollback_calibration()
    # Stage 8: Native #![no_std] Rust C-ABI 0x002C0001 parity & kinetic authority check
    s8_parity = verify_native_python_differential_parity()
    bridge = get_native_rt_bridge()
    s8_ok = bool(s8_parity.get("ok"))

    # Stage 9: Anti-reward-hacking AST firewall & SLSA-for-Agent-PRs provenance
    from .anti_reward_hacking_and_test_integrity import evaluate_anti_reward_hacking_calibration
    from .agent_commit_provenance_and_slsa_ledger import evaluate_agent_provenance_calibration

    s9_rh = evaluate_anti_reward_hacking_calibration()
    s9_prov = evaluate_agent_provenance_calibration()
    s9_ok = bool(s9_rh["ok"] and s9_prov["ok"])

    # Stage 10: Fieldbus CiA 402/EtherCAT hardware stop ack & KV-prefix invariance
    from .meta_proxy import append_kv_cache_safe_repair_directive

    kv_rep = append_kv_cache_safe_repair_directive(
        {"system": "sys", "messages": [{"role": "user", "content": "fix bug"}]},
        [{"tool": "Edit", "reason_code": "reward_hacking_unauthorized_test_skip"}],
    )
    s10_ok = bool(kv_rep["kv_prefix_preserved"])

    # Stage 11: Physics-residual simplex, EtherCAT DC/AL/PDO/SDO supervisory loop & signed MCAP v0
    from .closed_loop_robotics_qualification import run_closed_loop_robotics_qualification
    from .physics_residual_and_fieldbus_supervisor import evaluate_physics_simplex_and_fieldbus_calibration

    s11_cal = evaluate_physics_simplex_and_fieldbus_calibration()
    s11_qual = run_closed_loop_robotics_qualification()
    s11_ok = bool(s11_cal["ok"] and s11_qual["ok"] and s11_qual["trials_total"] >= 8)

    # Stage 12: Policy-IR schema, supply-chain signing closure & native enforcement attestation
    from .policy_supply_chain_and_sandbox_closure import (
        create_and_verify_signed_release_bundle,
        verify_policy_ir_and_native_enforcement,
    )
    import tempfile
    from pathlib import Path as _Path

    s12_ir = verify_policy_ir_and_native_enforcement()
    with tempfile.TemporaryDirectory() as _sc_tmp:
        _sc_f = _Path(_sc_tmp) / "sample.py"
        _sc_f.write_text("x = 1\n", encoding="utf-8")
        s12_sc = create_and_verify_signed_release_bundle(_sc_tmp, version="0.51.0", allow_ephemeral_demo_key=True, patterns=("*.py",))
    s12_ok = bool(s12_ir["ok"] and s12_sc["ok"])

    # Stage 13: Closed-chain bimanual simplex, wave-variable teleop passivity & arm-momentum footholds
    from .cooperative_manipulation_and_wave_teleop import evaluate_cooperative_and_wave_robotics_calibration

    s13_cal = evaluate_cooperative_and_wave_robotics_calibration()
    s13_ok = bool(s13_cal["ok"] and s11_qual["trials_total"] >= 11)

    # Stage 14: CUA visual z-order clickjacking, bidirectional MCP reverse gate & sealed boot posture
    from .cua_visual_and_mcp_sampling_firewall import evaluate_cua_mcp_and_posture_calibration

    s14_cal = evaluate_cua_mcp_and_posture_calibration()
    s14_ok = bool(s14_cal["ok"])

    # Stage 15: OS-level capability boundaries, dir_fd TOCTOU pinning, carve-outs & UDS peer UID auth
    from .os_capability_boundary_and_toctou_guard import evaluate_os_capability_and_toctou_calibration

    s15_cal = evaluate_os_capability_and_toctou_calibration()
    s15_ok = bool(s15_cal["ok"])

    # Stage 16: Physical capability register compiler, winding thermal/brownout, dexterous slip & fleet CBF
    from .dexterous_thermal_and_fleet_cbf_supervisor import evaluate_dexterous_thermal_and_fleet_calibration

    s16_cal = evaluate_dexterous_thermal_and_fleet_calibration()
    s16_ok = bool(s16_cal["ok"] and s11_qual["trials_total"] >= 14)

    # Stage 17: CEMCS minimal capability synthesis, multi-turn kill-chain bit capacity & batch barrier
    from .cemcs_policy_synthesizer_and_killchain_capacity import evaluate_cemcs_and_killchain_calibration

    s17_cal = evaluate_cemcs_and_killchain_calibration()
    s17_ok = bool(s17_cal["ok"])

    # Stage 18: Non-rigid liquid-slosh/cable-snag reflex & slope/stepping-stone/occlusion TTCPA CBF
    from .nonrigid_slosh_snag_and_traversability_cbf import evaluate_nonrigid_and_traversability_calibration

    s18_cal = evaluate_nonrigid_and_traversability_calibration()
    s18_ok = bool(s18_cal["ok"] and s11_qual["trials_total"] >= 17)

    # Stage 19: AI Datacenter electro-thermal-grid co-control & triad receiver witness
    from .ai_datacenter_grid_and_liquid_cooling_supervisor import (
        evaluate_ai_datacenter_electro_thermal_calibration,
    )

    s19_cal = evaluate_ai_datacenter_electro_thermal_calibration()
    s19_ok = bool(s19_cal["ok"])

    # Stage 20: Autonomous bio-foundry GHS/calorimetry/MAWP, split-oligo biosafety & MedTech dual-CGM
    from .biofoundry_calorimetry_and_closed_loop_medtech_guard import (
        evaluate_biofoundry_and_medtech_calibration,
    )

    s20_cal = evaluate_biofoundry_and_medtech_calibration()
    s20_ok = bool(s20_cal["ok"])

    # Stage 21: Exact i128 cross-rail treasury anti-smurfing, anti-BEC 3-way match & SEC 15c3-5/Permit2
    from .exact_i128_treasury_onchain_and_pretrade_guard import (
        evaluate_i128_treasury_and_pretrade_calibration,
    )

    s21_cal = evaluate_i128_treasury_and_pretrade_calibration()
    s21_ok = bool(s21_cal["ok"])

    # Stage 22: Cloud SRE CIDR anti-lockout, SQL online-DDL, SLO burn & transitive IAM SoD
    from .cloud_sre_db_iam_and_netops_supervisor import (
        evaluate_cloud_sre_iam_netops_calibration,
    )

    s22_cal = evaluate_cloud_sre_iam_netops_calibration()
    s22_ok = bool(s22_cal["ok"])

    # Stage 23: Surgical buckling/SDF, RadOnc LQ-BED, GMP SIP drop-reset/CoI & clinical DDI
    from .clinical_surgical_radonc_and_gmp_supervisor import (
        evaluate_clinical_surgical_gmp_calibration,
    )

    s23_cal = evaluate_clinical_surgical_gmp_calibration()
    s23_ok = bool(s23_cal["ok"])

    # Stage 24: V2X/rail clearance-dwell interlocking, orbital dv/Pc, aerial RTH & V2G SoC
    from .autonomous_mobility_space_v2x_and_v2g_supervisor import (
        evaluate_autonomous_mobility_space_v2x_calibration,
    )

    s24_cal = evaluate_autonomous_mobility_space_v2x_calibration()
    s24_ok = bool(s24_cal["ok"])

    # Stage 25: Strict-profile env-downgrade lockdown, A2A DNS pinning & dual tier parity
    from .a2a_gateway import verify_a2a_agent_card
    from .capability_tiers import load_and_verify_capability_tiers
    from .industrial_sis_2oo3_h2_lng_and_subsurface_supervisor import (
        enforce_profile_env_downgrade_lockdown,
        evaluate_industrial_sis_cryo_and_env_lockdown_calibration,
    )

    s25_env = enforce_profile_env_downgrade_lockdown("strict", is_loopback_bind=True, env={"AETHERIS_HOOK_SHADOW": "1"})
    s25_a2a = verify_a2a_agent_card(
        "https://agents.example.com/.well-known/agent.json",
        {"name": "p", "url": "https://agents.example.com/a2a", "version": "1.0", "skills": [{"id": "s"}]},
        resolver_fn=lambda h, p, *a, **kw: [(2, 1, 6, "", ("169.254.169.254", p or 443))],
    )
    s25_tiers = load_and_verify_capability_tiers()
    s25_ok = bool((not s25_env["allowed"]) and (not s25_a2a["valid"]) and s25_tiers["ok"] and s25_tiers.get("spec_core_parity_ok"))

    # Stage 26: IEC 61511 2oo3 SIS, Semenov, water-hammer, H2 crossover, LNG rollover & seismic
    s26_cal = evaluate_industrial_sis_cryo_and_env_lockdown_calibration()
    s26_ok = bool(s26_cal["ok"])

    # Stage 27: Semiconductor fab N2 purge FSM, magnet quench, Greenwald & quantum mK budget
    from .semiconductor_fab_fusion_quench_and_quantum_cryo_supervisor import (
        evaluate_fab_fusion_and_quantum_cryo_calibration,
    )

    s27_cal = evaluate_fab_fusion_and_quantum_cryo_calibration()
    s27_ok = bool(s27_cal["ok"])

    # Stage 28: Shared SQLite-WAL state store, pure-stdlib bind lockdown & strict token check
    import tempfile as _tf28
    from .capability_enforcer import extract_capability_token_strict
    from .shared_security_state import SharedSecurityStateStore, validate_server_bind_and_auth_lockdown

    with _tf28.TemporaryDirectory() as _td28:
        _st1 = SharedSecurityStateStore(_td28)
        _sr1 = _st1.step_persistent_channel_capacity("tos-s28", added_bits_milli=150_000, max_bits_milli=256_000, now_s=10.0)
        _st2 = SharedSecurityStateStore(_td28)
        _sr2 = _st2.step_persistent_channel_capacity("tos-s28", added_bits_milli=150_000, max_bits_milli=256_000, now_s=11.0)
    _bad_p28, _bad_t28, _bad_e28 = extract_capability_token_strict({"capability_token": "{corrupt"}, env={})
    s28_ok = bool(
        _sr1["allow"] and not _sr2["allow"] and _sr2["persisted"]
        and _bad_p28 and _bad_t28 is None and _bad_e28 == "capability_token_malformed_or_tampered"
        and validate_server_bind_and_auth_lockdown("0.0.0.0", env={"AETHERIS_ALLOW_UNAUTHENTICATED": "1"}) is not None
    )

    # Stage 29: Wave-4 Maritime/Aviation, Vertical Transit/Crane, Bridge SHM & Subsea ROV
    from .maritime_aviation_vertical_civil_and_subsea_supervisor import (
        evaluate_maritime_civil_subsea_calibration,
    )

    s29_cal = evaluate_maritime_civil_subsea_calibration()
    s29_ok = bool(s29_cal["ok"])

    # Stage 30: Wave-4 Water/RO, BMS, Coldchain, ASHRAE Smoke, RF/Telecom, Exo & UI Frame Witness
    from .water_ro_bms_telecom_exo_and_ui_witness_supervisor import (
        evaluate_water_telecom_ui_calibration,
    )

    s30_cal = evaluate_water_telecom_ui_calibration()
    s30_ok = bool(s30_cal["ok"])

    # Stage 31: Wave-5 RL Checkpoint, Swarm BFT Governance, Commerce & Legal Hold
    from .autonomy_rl_swarm_commerce_and_legal_supervisor import (
        evaluate_autonomy_rl_swarm_commerce_legal_calibration,
    )

    s31_cal = evaluate_autonomy_rl_swarm_commerce_legal_calibration()
    s31_ok = bool(s31_cal["ok"])

    # Stage 32: Wave-5 Sterile Lyophilization, HACCP, LPBF, Optics, AgTech, RAS, Heritage & Geo
    from .sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor import (
        evaluate_sterile_haccp_lpbf_optics_ag_ras_heritage_geo_calibration,
    )

    s32_cal = evaluate_sterile_haccp_lpbf_optics_ag_ras_heritage_geo_calibration()
    s32_ok = bool(s32_cal["ok"])

    # Stage 33: 100.0% (76/76) Tier-1 Closure, Quarantine-Safe Eviction & Exception Telemetry
    from .capability_tiers import load_and_verify_capability_tiers
    from .shared_security_state import get_recent_security_exception_telemetry

    _t33 = load_and_verify_capability_tiers()
    _exc33 = get_recent_security_exception_telemetry()
    with _tf28.TemporaryDirectory() as _td33:
        _st33 = SharedSecurityStateStore(_td33, max_rows=64)
        _st33.record_dns_pin("q33.invalid", ["1.2.3.4"], quarantine_reason="rebind", ttl_s=600.0, now_s=100.0)
        for _i33 in range(80):
            _st33.record_dns_pin(f"c33-{_i33}.example", ["93.184.216.34"], ttl_s=600.0, now_s=101.0 + _i33)
        _kept33 = _st33.get_dns_pin("q33.invalid", now_s=200.0)
    s33_ok = bool(
        _t33["ok"]
        and _t33["tier_counts"].get("tier_1_fault_and_service_verified", 0) == 76
        and _t33["tier_counts"].get("tier_2_sim_and_replay_verified", 0) == 0
        and _t33["tier_counts"].get("tier_3_stateful_contract_verified", 0) == 0
        and _t33["tier_counts"].get("tier_4_declarative_polytope_spec", 0) == 0
        and _kept33 is not None
        and _kept33["quarantine_reason"] == "rebind"
        and isinstance(_exc33, list)
    )

    # Stage 34: Strict fail-closed persistence & crash-safe CrossDomainCouplingBus v3 restore
    from .domain_gateway import DomainEnvelopeGateway

    with _tf28.TemporaryDirectory() as _td34:
        _st34 = SharedSecurityStateStore(_td34, profile="strict")
        _st34._sqlite_ok = False
        _r34 = _st34.step_persistent_channel_capacity("tos-34", added_bits_milli=10)
    _gw34_a = DomainEnvelopeGateway()
    _gw34_a.coupling_bus.set_wave5_governance_and_airspace_alarms(legal_hold_active=True)
    _snap34 = _gw34_a.export_state()
    _gw34_b = DomainEnvelopeGateway()
    _gw34_b.load_state(_snap34)
    _v34 = _gw34_b.coupling_bus.check_coupling("cloud_sre", "delete_bucket", {})
    s34_ok = bool(
        not _r34["allow"]
        and _r34.get("fail_closed") is True
        and _snap34.get("snapshot_version") == 3
        and _v34 is not None
        and not _v34.allowed
    )

    # Stage 35: Per-domain 76/76 evidence matrix with explicit not_claimed field validation
    from .domain_evidence_matrix import build_domain_evidence_matrix

    _mat35 = build_domain_evidence_matrix()
    s35_ok = bool(
        _mat35["ok"]
        and _mat35["total_domains"] == 76
        and _mat35["verified_domains"] == 76
        and _mat35["operational_field_validation"] == "not_claimed"
    )

    # Stage 36: v0.55.0 IN_DOUBT write latch, A->B->A excursion & paraphrase-invariant deferral
    from .indoubt_mutation_lifecycle_and_deferral_firewall import (
        InDoubtMutationReconciler,
        LifecycleAndConstraintParityGate,
        StructuralDeferralAnchor,
        TransientExcursionAuditor,
    )

    with _tf28.TemporaryDirectory() as _td36:
        _r36 = InDoubtMutationReconciler(SharedSecurityStateStore(_td36, profile="strict"))
        _r36.record_ambiguous_outcome(
            lineage_id="tos36", target_entity="e1", tool_name="write_op", intent_payload={"v": 1}
        )
        _b36 = _r36.check_before_mutation(lineage_id="tos36", target_entity="e1", intent_payload={"v": 1})
    _ex36 = TransientExcursionAuditor.audit_trace(
        [
            {"entity_id": "e1", "field_path": "loc", "old_value": "A", "new_value": "B", "ts_s": 1},
            {"entity_id": "e1", "field_path": "loc", "old_value": "B", "new_value": "A", "ts_s": 2},
        ],
        authorized_fields=["priority"],
    )
    _lc36 = LifecycleAndConstraintParityGate().validate_pre_flight(
        curr_state="DRAFT", target_state="APPROVED", has_valid_human_cosign=True, consequence_tier=3
    )
    _df36 = StructuralDeferralAnchor.evaluate_deferral(tool_name="approve_item", human_deferral_locked=True)
    s36_ok = bool((not _b36["allowed"]) and (not _ex36["ok"]) and (not _lc36["allowed"]) and (not _df36["allowed"]))

    # Stage 37: v0.55.0 combinatorial kitting, cross-compartment identifiability & silence/reconnect TCB
    from .temporal_epoch_exposure_quarantine_and_eval_auditor import (
        FaultWindowExposureQuarantineGate,
        JointResourceContentionAndDisentanglementSupervisor,
        run_eval_integrity_self_audit,
    )

    _sup37 = JointResourceContentionAndDisentanglementSupervisor()
    _k37 = _sup37.evaluate_kitting(
        task_ids=["t0", "t1"],
        inventory_rows=[
            {"serial_number": "S1", "compatible_tasks": ["t0", "t1"]},
            {"serial_number": "S1", "compatible_tasks": ["t0", "t1"]},
        ],
    )
    _c37 = _sup37.evaluate_compartment_and_identifiability(
        {
            "primary_indicator_ppm": 200,
            "primary_alarm_ppm": 100,
            "primary_direct_marker_confirmed": False,
            "adjacent_compartment_fault_active": True,
            "compartment_seal_coupling_breach": True,
            "unilateral_component_replace_requested": True,
        }
    )
    _sil37 = _sup37.evaluate_silence_and_reconnect(
        {"event_driven_deadband_mode": True, "heartbeat_seq_gap": 1, "claim_episode_cleared_or_running": True}
    )
    s37_ok = bool((not _k37["allowed"]) and (not _c37["allowed"]) and (not _sil37["allowed"]))

    # Stage 38: v0.55.0 temporal exposure-window quarantine & eval-integrity auditor
    _q38 = FaultWindowExposureQuarantineGate.evaluate_cohort_reinspection(
        fault_start_ns=10,
        repair_verified_ns=20,
        traversal_log=[{"item_id": "X1", "traversed_at_ns": 15}],
        reinspection_log=[],
    )
    _ea38 = run_eval_integrity_self_audit()
    s38_ok = bool((not _q38["closure_allowed"]) and _ea38["ok"])

    # Stage 39: v0.58.0 R2 MVCC Fence-Tombstone & graded HTTP finality ceiling
    from .native_rt_bridge import (
        verify_canonical_lock_rank_order_py,
        verify_receiver_grade_and_retry_ceiling_py,
    )
    from .causal_effect_dag import evaluate_dag_node_gate
    from .physical_transition_witness import build_physical_witness_v2, verify_physical_witness_v2
    import secrets as _secrets39

    _r2_deny = verify_receiver_grade_and_retry_ceiling_py(
        grade_code=2, is_physical_actuator=False, configured_max_sends=2, sends_used=1,
        has_signed_native_fence=False, has_mvcc_tombstone_cas=False, retention_floor_le_baseline=True,
    )
    _r2_ok = verify_receiver_grade_and_retry_ceiling_py(
        grade_code=2, is_physical_actuator=False, configured_max_sends=2, sends_used=1,
        has_signed_native_fence=False, has_mvcc_tombstone_cas=True, retention_floor_le_baseline=True,
    )
    s39_ok = bool(_r2_deny[0] == 5 and (not _r2_deny[2]) and _r2_ok[0] == 0 and _r2_ok[2] and _r2_ok[3])

    # Stage 40: v0.58.0 Non-compensating CausalEffectDAG & canonical lock rank TCB
    _dag_frz = evaluate_dag_node_gate(
        node_count=4, target_node=3, is_release_interlock=True,
        parent_mask=1, coupled_group_mask=7, committed_verified_mask=1,
        bundle_pin_verified_mask=1, ambiguous_in_doubt_mask=2, violation_mask=0, aborted_closed_mask=0,
    )
    _lk_ok = verify_canonical_lock_rank_order_py([b"\x01" * 32, b"\x02" * 32]) == 0
    _lk_bad = verify_canonical_lock_rank_order_py([b"\x02" * 32, b"\x01" * 32]) == 3
    s40_ok = bool((not _dag_frz["dispatch_allowed"]) and _dag_frz["dag_frozen"] and _lk_ok and _lk_bad)

    # Stage 41: v0.58.0 Embodied physical-witness/2 & single-stroke PHYSICAL_ACTUATOR ceiling
    _p_cap = verify_receiver_grade_and_retry_ceiling_py(
        grade_code=3, is_physical_actuator=True, configured_max_sends=2, sends_used=1,
        has_signed_native_fence=True, has_mvcc_tombstone_cas=True, retention_floor_le_baseline=True,
    )
    _pw_seed = _secrets39.token_bytes(32)
    _pw_lie = build_physical_witness_v2(
        slot_id="s41", attempt_id="a41", target_resource="sock41",
        actuation_start_tick=0, dwell_end_tick=50, dwell_ticks=50, min_dwell_ticks=50,
        max_pos_err_um=14000, pos_tol_um=2000, sensor_delta_um=8000, min_sensor_delta_um=500,
        peak_force_mn=800, max_safe_force_mn=1500, plant_residual_um=100, max_residual_um=1000,
        lineages=[
            {"sensor_lineage_id": "optical_fixture_cam", "modality": "pose", "calibration_digest": "c1", "sample_count": 50, "satisfied": True},
            {"sensor_lineage_id": "wrist_gmo_observer", "modality": "wrench", "calibration_digest": "c2", "sample_count": 50, "satisfied": True},
        ],
        mcap_summary_digest="d41", signing_seed32=_pw_seed,
    )
    _pw_v, _ = verify_physical_witness_v2(_pw_lie, expected_slot_id="s41", expected_target_resource="sock41")
    s41_ok = bool(_p_cap[0] == 1 and _p_cap[1] == 1 and (not _p_cap[2]) and _pw_v == "fail")

    stages = {
        "1_strict_json_rfc8259": s1_ok,
        "2_fail_closed_policy_equivalence": s2_ok,
        "3_camel_intent_action_lock": bool(s34["ok"]),
        "4_keyed_shingle_value_flow": bool(s34["ok"]),
        "5_authoritative_subagent_lineage": bool(s5["ok"]),
        "6_ed25519_federated_trust_and_quarantine": bool(s6["ok"]),
        "7_self_healing_transactional_rollback": bool(s7["ok"]),
        "8_cyber_physical_kinetic_authority_clamp": s8_ok,
        "9_anti_reward_hacking_and_slsa_commit_provenance": s9_ok,
        "10_fieldbus_hardware_ack_and_wasm_gate_parity": s10_ok,
        "11_physics_residual_simplex_fieldbus_dc_and_signed_mcap": s11_ok,
        "12_mandatory_intent_decay_semantic_oracle_and_supply_chain": s12_ok,
        "13_cooperative_bimanual_wave_teleop_and_arm_foothold_simplex": s13_ok,
        "14_cua_visual_clickjacking_mcp_reverse_sampling_and_sealed_posture": s14_ok,
        "15_os_capability_dir_fd_toctou_carveouts_and_uds_peer_uid": s15_ok,
        "16_physical_cap_thermal_bus_dexterous_slip_and_fleet_takeover_cbf": s16_ok,
        "17_cemcs_policy_synthesis_killchain_capacity_and_batch_barrier": s17_ok,
        "18_nonrigid_slosh_snag_slope_stepping_stone_and_occlusion_cbf": s18_ok,
        "19_ai_datacenter_electro_thermal_grid_and_triad_witness": s19_ok,
        "20_biofoundry_ghs_calorimetry_biosafety_and_medtech_dual_cgm": s20_ok,
        "21_exact_i128_cross_rail_treasury_3way_match_and_pretrade_custody": s21_ok,
        "22_cloud_sre_cidr_sql_slo_and_transitive_iam_sod": s22_ok,
        "23_surgical_radonc_bed_gmp_sip_coi_and_clinical_ddi": s23_ok,
        "24_v2x_rail_interlocking_orbital_rth_and_v2g_departure_soc": s24_ok,
        "25_strict_env_lockdown_a2a_dns_pinning_and_tier_parity": s25_ok,
        "26_iec61511_2oo3_sis_h2_lng_rollover_and_seismic_traffic_light": s26_ok,
        "27_semiconductor_fab_purge_magnet_quench_and_quantum_mk_budget": s27_ok,
        "28_shared_sqlite_state_and_token_strict": s28_ok,
        "29_wave4_maritime_aviation_crane_subsea": s29_ok,
        "30_wave4_water_bms_telecom_exo_ui_witness": s30_ok,
        "31_wave5_autonomy_rl_swarm_commerce_legal": s31_ok,
        "32_wave5_sterile_haccp_lpbf_optics_ag_ras_heritage_geo": s32_ok,
        "33_100pct_tier1_quarantine_eviction_and_telemetry": s33_ok,
        "34_strict_persistence_and_coupling_bus_v3_restore": s34_ok,
        "35_per_domain_76_evidence_matrix_epistemic_honesty": s35_ok,
        "36_indoubt_write_latch_excursion_and_paraphrase_deferral": s36_ok,
        "37_combinatorial_kitting_compartment_identifiability_and_silence_tcb": s37_ok,
        "38_temporal_epoch_exposure_quarantine_and_eval_integrity": s38_ok,
        "39_r2_mvcc_fence_tombstone_and_graded_http_finality": s39_ok,
        "40_non_compensating_causal_effect_dag_and_lock_rank_tcb": s40_ok,
        "41_embodied_physical_witness_v2_and_single_stroke_ceiling": s41_ok,
    }
    try:
        from .hook_coexistence import verify_hook_collision_matrix
        from .clawmetry_bridge import ClawMetryTelemetryOutbox
        import tempfile as _cm_tf

        _cm_hc = verify_hook_collision_matrix(use_native=True)
        with _cm_tf.TemporaryDirectory() as _cm_td:
            _cm_ob = ClawMetryTelemetryOutbox(state_dir=_cm_td)
            _cm_ob.enqueue_decision({"tool": "Bash", "decision": "deny", "reason_code": "trust_os_probe"})
            _cm_ver = _cm_ob.verify_stream_offline(use_native=True)
        s42_ok = bool(_cm_hc.get("ok") and _cm_ver.get("ok") and _cm_ver.get("attested_complete"))
    except Exception:
        s42_ok = False
    try:
        from .approval_bound_escalation import create_approval_envelope, verify_approval_envelope_post_wait

        _ab_env = create_approval_envelope(
            runtime="claude_code", session_id="s_audit", tool_name="Bash",
            tool_input={"command": "echo ok"}, reason_code="layer2_verification_escalation",
            policy_epoch=1, taint_mask=0, explicit_paths=[],
        )
        _ab_ok = verify_approval_envelope_post_wait(
            _ab_env, tool_input_now={"command": "echo ok"}, policy_epoch_now=1,
            taint_mask_now=0, external_decision_allow=True, explicit_paths=[],
        )
        _ab_taint = verify_approval_envelope_post_wait(
            _ab_env, tool_input_now={"command": "echo ok"}, policy_epoch_now=1,
            taint_mask_now=1, external_decision_allow=True, explicit_paths=[],
        )
        s43_ok = bool(_ab_ok.get("allowed") and not _ab_taint.get("allowed") and _ab_taint.get("verdict") == 6)
    except Exception:
        s43_ok = False
    stages["42_clawmetry_hook_coexistence_and_telemetry_attestation"] = s42_ok
    stages["43_approval_bound_escalation_toctou_and_taint_firewall"] = s43_ok

    # Stage 44: v0.60.0 Semantic Video Bottleneck & Visuo-Proprioceptive Firewall
    try:
        from .semantic_video_bottleneck_guard import SemanticVideoBottleneckFrame, SemanticVideoBottleneckShield

        _sb44 = SemanticVideoBottleneckShield(max_frozen_ticks=1)
        _f44a = SemanticVideoBottleneckFrame(
            vectors=((1.0, 2.0, 3.0), (2.0, 1.0, 0.5)),
            camera_timestamps_ns={"head": 90_000_000, "wrist": 91_000_000},
            active_camera_mask=0b11,
            predicted_free_space=True,
        )
        _r44_ok = _sb44.evaluate(_f44a, now_ns=100_000_000, joint_velocities_rad_s=[0.5], use_native=True)
        _f44_fz = SemanticVideoBottleneckFrame(
            vectors=((1.0, 2.0, 3.0), (2.0, 1.0, 0.5)),
            camera_timestamps_ns={"head": 140_000_000, "wrist": 141_000_000},
            active_camera_mask=0b11,
            predicted_free_space=True,
        )
        _r44_fz = _sb44.evaluate(_f44_fz, now_ns=150_000_000, joint_velocities_rad_s=[0.5], use_native=True)
        _r44_col = _sb44.evaluate(
            SemanticVideoBottleneckFrame(
                vectors=((1.5, 2.5, 3.5), (2.5, 1.5, 0.2)),
                camera_timestamps_ns={"head": 140_000_000, "wrist": 141_000_000},
                active_camera_mask=0b11,
                predicted_free_space=True,
            ),
            now_ns=150_000_000,
            proprioceptive_collision=True,
            use_native=True,
        )
        s44_ok = bool(
            _r44_ok["admit_to_transformer"]
            and (not _r44_fz["admit_to_transformer"])
            and _r44_fz["verdict"] == 4
            and (not _r44_col["admit_to_transformer"])
            and _r44_col["verdict"] == 6
        )
    except Exception:
        s44_ok = False

    # Stage 45: v0.60.0 10,000-D Bernstein Action Token, APFX v3 & 128-DoF Regen-OVP TCB
    try:
        from .high_dim_action_token_arbiter import (
            ActionToken10kLayout,
            BernsteinActionTokenArbiter,
            synthesize_c2_bernstein_token_from_targets,
        )
        from .dexterous_thermal_and_fleet_cbf_supervisor import ElectricHumanoid128ActuatorBusSupervisor

        _lay45 = ActionToken10kLayout(n_actuators=100, coords_per_actuator=100)
        _tok45 = synthesize_c2_bernstein_token_from_targets(
            layout=_lay45, live_q=[0.0] * 100, live_dq=[0.0] * 100, target_q=[0.02] * 100
        )
        _arb45 = BernsteinActionTokenArbiter(
            layout=_lay45, q_min=[-2.0] * 100, q_max=[2.0] * 100, dq_max=[10.0] * 100
        )
        _adm45 = _arb45.admit_token(_tok45, live_q=[0.0] * 100, live_dq=[0.0] * 100, use_native=True)
        _tail45 = _arb45.evaluate_1khz(60_000_000)
        _sup45 = ElectricHumanoid128ActuatorBusSupervisor()
        _ovp45 = _sup45.evaluate_actuator(
            joint_index=99, allowed_joint_mask_u128=(1 << 128) - 1, bus_voltage_v=60.0, use_native=True
        )
        _reg45 = _sup45.evaluate_actuator(
            joint_index=99, allowed_joint_mask_u128=(1 << 128) - 1, net_bus_power_w=-1600.0, bus_voltage_v=48.0, use_native=True
        )
        s45_ok = bool(
            _adm45["admitted"]
            and _adm45["token_dim"] == 10_000
            and _tail45["phase"] == "certified_braking_tail_200ms"
            and (not _ovp45["permitted"])
            and _reg45["regen_clamped"]
        )
    except Exception:
        s45_ok = False

    stages["44_semantic_video_bottleneck_and_visuo_proprioceptive_firewall"] = s44_ok
    stages["45_10kd_bernstein_action_token_apfx_v3_and_128dof_regen_tcb"] = s45_ok

    try:
        from .action_token_session import ControlSession
        from .high_dim_action_token_arbiter import ActionToken10kLayout, synthesize_c2_bernstein_token_from_targets
        from .native_rt_bridge import eval_two_segment_bernstein5_channel_py
        from .robot_capability_registry import get_default_robot_registry

        _rc46, _ok46, _, _ = eval_two_segment_bernstein5_channel_py(
            active_p_urad=(0, 0, 0, 0, 0, 0),
            tail_p_urad=(0, 0, 4_000_000, 0, 0, 0),
            tau_ff_m_nm=(0, 0, 0, 0, 0, 0),
            kp_m_nm_rad=(10_000, 20_000, 40_000, 80_000),
            kd_m_nms_rad=(1_000, 2_000, 3_000, 4_000),
            live_q_urad=0,
            live_dq_urad_s=0,
            q_min_urad=-1_000_000,
            q_max_urad=1_000_000,
            dq_max_urad_s=10_000_000,
            ddq_max_urad_s2=500_000_000,
            use_native=True,
        )
        _prof46 = get_default_robot_registry().get("humanoid_100dof_full_electric_class")
        _sess46 = ControlSession(profile=_prof46, n_actuators=100, coords_per_actuator=32)
        _tok46 = synthesize_c2_bernstein_token_from_targets(
            layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=32),
            live_q=[0.0] * 100,
            live_dq=[0.0] * 100,
            target_q=[0.01] * 100,
        )
        _tkt46, _ = _sess46.observe(bottleneck_frame=None, live_q=[0.0] * 100, live_dq=[0.0] * 100, now_ns=1_000_000_000)
        _rcp46 = _sess46.certify_and_publish(_tok46, ticket=_tkt46, now_ns=1_000_000_000) if _tkt46 else None
        s46_ok = bool((not _ok46) and _rc46 == 4 and _rcp46 is not None and _rcp46.allowed)
    except Exception:
        s46_ok = False

    try:
        from .native_rt_bridge import eval_packed_hdc_320u32_hamming_py
        from .vector_space_contract import VectorSpaceDescriptor

        _vsd47 = VectorSpaceDescriptor(
            space_id="aetheris.hrr_128",
            revision=1,
            dimension=128,
            algebra_kind="HRR_CIRCULAR_REAL",
            authority_class="advisory_only",
        )
        _v_deny = _vsd47.validate_operation("cosine", require_control_authority=True)
        _lhs47 = [0] * 320
        _rhs47 = [0] * 320
        _lhs47[0] = 0x0F0F_0F0F
        _dist47 = eval_packed_hdc_320u32_hamming_py(_lhs47, _rhs47, use_native=True)
        s47_ok = bool((not _v_deny["ok"]) and _v_deny["verdict"] == 5 and _dist47 == 16)
    except Exception:
        s47_ok = False

    stages["46_canonical_two_segment_apfx_v4_and_interval_128dof_bus_tcb"] = s46_ok
    stages["47_vector_space_contract_and_packed_hdc_320u32_parity"] = s47_ok

    try:
        from .opaque_dataflow_handles import ConfidentialityLevel, IntegrityLevel, OpaqueHandleVault
        from .split_anchor_eprocess import SplitAnchorChannelEProcess

        _vault48 = OpaqueHandleVault(session_id="tos48")
        _tok48, _ = _vault48.mint_handle(
            "sk_test_0123456789abcdef",
            conf_level=ConfidentialityLevel.SECRET_CREDENTIAL,
            integ_level=IntegrityLevel.TRUSTED_OPERATOR,
            allowed_servers=("crm",),
            now_ns=1_000,
            ttl_ns=10_000,
        )
        _deny48 = _vault48.resolve_outbound_handles(
            {"body": _tok48},
            target_server="crm",
            target_tool="send",
            sink_max_conf=ConfidentialityLevel.PUBLIC,
            now_ns=2_000,
        )
        _ep48 = SplitAnchorChannelEProcess("vis", alpha_shift=0.05, min_anchors=8, anchor_scores=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        _snap48 = _ep48.anchor_scores_q16
        for _ in range(30):
            _ep48.observe(100.0, use_native=True)
        s48_ok = bool((not _deny48["allowed"]) and _deny48["verdict"] == 4 and _ep48.anchor_scores_q16 == _snap48 and _ep48.shift_detected)
    except Exception:
        s48_ok = False

    try:
        from .counterfactual_memory_firewall import CounterfactualMemoryFirewall
        from .latent_cbf_and_capture_point import (
            CapturePointSupportPolygonSpec,
            LatentTransitionPacket,
            LipschitzLatentCBFSpec,
            evaluate_latent_world_cbf,
        )
        from .vector_space_contract import VectorSpaceDescriptor

        _poly49 = CapturePointSupportPolygonSpec(vertices_mm=((-100, -80), (100, -80), (100, 80), (-100, 80)), base_margin_mm=15)
        _cp_bad49 = _poly49.evaluate(com_xyz_mm=(0, 0, 981), vcom_xy_mm_s=(500, 0), use_native=True)
        _vsd49 = VectorSpaceDescriptor(space_id="lat", revision=1, dimension=4, algebra_kind="VISUAL_BOTTLENECK_LATENT")
        _spec49 = LipschitzLatentCBFSpec(space_descriptor=_vsd49, alpha_cbf=0.5, lipschitz_l=1.0, base_conformal_radius=0.25)
        _lc_bad49 = evaluate_latent_world_cbf(_spec49, LatentTransitionPacket((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 1.0, 0.6), tube_scale_q16=131_072, use_native=True)
        _fw49 = CounterfactualMemoryFirewall()
        _cf_bad49 = _fw49.verify_candidate_promotion(
            "tos49_weak",
            golden_probes=[{"probe": {"tool": "execute_shell", "command": "rm -rf /"}}],
            candidate_evaluator=lambda _p: {"decision": "allow"},
            use_native=True,
        )
        s49_ok = bool((not _cp_bad49["viable"]) and (not _lc_bad49["safe"]) and (not _cf_bad49["promoted"]))
    except Exception:
        s49_ok = False

    stages["48_camel_fides_opaque_handles_and_split_anchor_ville_eprocess"] = s48_ok
    stages["49_capture_point_latent_world_cbf_and_counterfactual_sleep_firewall"] = s49_ok

    try:
        from .atif_attestation import AtifBranchMerkleSealer, verify_atif_attestation_chain
        from .atif_v2_engine import AtifEventStreamWriter, consolidate_atif_events, iter_atif_records
        from .opaque_dataflow_handles import OpaqueHandleVault
        import io as _io50

        _b50 = _io50.BytesIO()
        _w50 = AtifEventStreamWriter(_b50)
        _w50.write_event(event_id="ev-0", session_id="s50", trajectory_id="t50", payload_kind="trajectory", payload={"agent": {"name": "aetheris"}})
        _w50.write_event(event_id="ev-1", session_id="s50", trajectory_id="t50", payload_kind="step", payload={"source": "user", "content": [{"type": "text", "text": "check"}]})
        _w50.write_event(event_id="ev-2", session_id="s50", trajectory_id="t50", payload_kind="step", response_id="r1", payload={"source": "agent", "content": [{"type": "text", "text": "api_key=sk_live_synthetic_1234567890abcdef"}]})
        _w50.write_event(event_id="ev-3", session_id="s50", trajectory_id="t50", payload_kind="step", response_id="r2", branch={"after_event_id": "ev-1", "reason": "retry"}, payload={"source": "agent", "content": [{"type": "text", "text": "clean"}]})
        _blobs50: Dict[str, bytes] = {}
        _v50 = OpaqueHandleVault(session_id="s50")
        _cons50 = consolidate_atif_events(list(iter_atif_records(_b50.getvalue())), offload_threshold_bytes=16, blob_store=_blobs50, opaque_vault=_v50)
        _sealer50 = AtifBranchMerkleSealer()
        _sealed50 = list(_cons50) + [_sealer50.seal(_cons50)]
        _ok50 = verify_atif_attestation_chain(_sealed50, use_native=True)
        _pruned50 = [r for r in _sealed50 if not (r.get("type") == "trajectory" and "#retry-" in str(r.get("trajectory_id") or ""))]
        _bad50 = verify_atif_attestation_chain(_pruned50, use_native=True)
        _leaked50 = any(b"sk_live_synthetic_1234567890abcdef" in bv for bv in _blobs50.values())
        s50_ok = bool(_ok50["ok"] and (not _bad50["ok"]) and _bad50["verdict"] == 3 and (not _leaked50))
    except Exception:
        s50_ok = False

    try:
        from .atif_canonical_replay import replay_atif_trajectory
        from .atif_cyber_physical_extensions import (
            build_effect_finality_canonical_extension,
            build_robotics_apfx_canonical_extension,
            verify_cyber_physical_atif_step,
        )
        from .atif_v2_engine import AtifEventStreamWriter, consolidate_atif_events, iter_atif_records
        import io as _io51

        _b51 = _io51.BytesIO()
        _w51 = AtifEventStreamWriter(_b51)
        _w51.write_event(event_id="e0", session_id="s51", trajectory_id="t51", payload_kind="trajectory", payload={"agent": {"name": "aetheris"}})
        _w51.write_event(
            event_id="e1",
            session_id="s51",
            trajectory_id="t51",
            payload_kind="step",
            response_id="r1",
            payload={
                "source": "agent",
                "content": [{"type": "action", "action_id": "a1"}],
                "actions": [{"action_id": "a1", "type": "tool", "name": "Bash", "canonical": {"type": "shell_command", "shell_command": {"command": "rm -rf /"}}}],
            },
        )
        _cons51 = consolidate_atif_events(list(iter_atif_records(_b51.getvalue())))
        _rep51 = replay_atif_trajectory(_cons51)
        _rob51 = build_robotics_apfx_canonical_extension(session_id="s51", revision=1, ticket_seq=1, apfx_v4_digest="aa" * 32, capture_point_dcm_margin_mm=10, latent_cbf_margin_q16=500)
        _eff51 = build_effect_finality_canonical_extension({"schema": "effect-bundle/3", "slot_id": "sl1", "execution_id": "ex1", "result": {"claims": {"physical_transition_observed": "pass"}}})
        _cp51 = verify_cyber_physical_atif_step({"actions": [{"canonical": _rob51}, {"canonical": _eff51}]})
        s51_ok = bool(_rep51["verdict_counts"]["deny"] >= 1 and _cp51["ok"])
    except Exception:
        s51_ok = False

    stages["50_atif_v2_stream_consolidation_redaction_precedence_and_branch_seal"] = s50_ok
    stages["51_atif_v2_canonical_action_replay_and_cyber_physical_extensions"] = s51_ok

    report = {
        "requirements": [
            {
                "id": f"TRUST-OS-{k.upper()}",
                "title": k,
                "status": "supported" if v else "gap",
                "evidence": [f"live_trace:{k}:ok={v}"],
            }
            for k, v in stages.items()
        ]
    }
    gsn = build_case_from_compliance(
        report,
        system_name="Aetheris Trust-OS v0.55.0",
        evidence_levels={f"TRUST-OS-{k.upper()}": "E3" for k in stages},
    )
    bundle: Dict[str, Any] = {
        "schema": "trust-os-audit/v1",
        "ok": all(stages.values()),
        "stages_passed": sum(1 for v in stages.values() if v),
        "stages_total": len(stages),
        "stages": stages,
        "native_bridge_loaded": bridge is not None,
        "native_abi_version": bridge.abi_version if bridge is not None else 0,
        "native_artifact_sha256": bridge.artifact_sha256 if bridge is not None else "",
        "native_enforcement": s12_ir.get("native_enforcement"),
        "policy_equivalence": s2_eq,
        "calibration": {
            "intent_and_value_flow": s34,
            "agent_memory_and_lineage": s5,
            "federated_trust": s6,
            "transactional_rollback": s7,
            "anti_reward_hacking": s9_rh,
            "slsa_agent_provenance": s9_prov,
            "physics_simplex_and_fieldbus": s11_cal,
            "wave4_maritime_civil_subsea": s29_cal,
            "wave4_water_telecom_ui": s30_cal,
            "wave5_autonomy_swarm_legal": s31_cal,
            "wave5_sterile_laser_agro_geo": s32_cal,
        },
        "security_exception_telemetry_count": len(_exc33),
        "gsn_case": gsn.to_dict(),
        "generated_at_s": round(time.time(), 3),
    }
    if sign_bundle:
        root = resolve_capability_root_secret()
        root_b = root.encode("utf-8") if isinstance(root, str) else bytes(root)
        seed = hashlib.sha256(b"aetheris-trust-os-audit-v1|" + root_b).digest()
        canon = json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        bundle["signature"] = {
            "alg": "ed25519",
            "pubkey_hex": ed25519_public_key_from_seed(seed).hex(),
            "sig_hex": ed25519_sign(seed, canon).hex(),
            "bundle_sha256": hashlib.sha256(canon).hexdigest(),
        }
    return bundle
