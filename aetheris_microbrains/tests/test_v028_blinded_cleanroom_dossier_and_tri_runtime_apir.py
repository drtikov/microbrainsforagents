"""Tests for v0.28 Blinded Clean-Rooms, Ed25519 Dossiers, MCP Science Tools, TaskView & Tri-Runtime .apir v2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from aetheris_microbrains.core.a2a_gateway import prepare_outbound_a2a_task
from aetheris_microbrains.core.cross_domain_coupling import compile_domain_spec_to_apir_v2
from aetheris_microbrains.core.domain_cartridges import build_builtin_domain_specs
from aetheris_microbrains.core.epistemic_lifecycle import EpistemicState, KnowledgeObject, KnowledgeStore
from aetheris_microbrains.core.epistemic_runtime import compile_working_view
from aetheris_microbrains.core.ifc_journal import IFCTaintLattice, TAINT_HOLDOUT_RAW
from aetheris_microbrains.core.scientific_artifact_exporter import (
    BlindedArmVault,
    DiscoveryDossierExporter,
    SCIENCE_MCP_TOOLS,
    invoke_science_mcp_tool,
)
from aetheris_microbrains.mcp_server import MANUS_STATELESS_TOOLS, build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_taint_holdout_raw_blocks_a2a_egress_until_thresholdout_sanitized() -> None:
    lattice = IFCTaintLattice()
    lattice.add_taint("eval-sess-1", TAINT_HOLDOUT_RAW)

    blocked = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "raw holdout score 0.91"}]}},
        session_id="eval-sess-1",
        target_agent_id="proposer-agent",
        target_agent_role="proposer",
        thresholdout_sanitized=False,
        ifc_lattice=lattice,
    )
    assert blocked["allowed"] is False
    assert blocked["reason"] == "a2a_ifc_holdout_raw_egress_blocked"

    allowed = prepare_outbound_a2a_task(
        {"message": {"role": "agent", "parts": [{"type": "text", "text": "WITHIN_BAND"}]}},
        session_id="eval-sess-1",
        target_agent_id="proposer-agent",
        target_agent_role="proposer",
        thresholdout_sanitized=True,
        ifc_lattice=lattice,
    )
    assert allowed["allowed"] is True


def test_blinded_arm_vault_requires_committed_pipeline_before_unblinding() -> None:
    vault = BlindedArmVault(study_id="study-001", salt=b"0123456789abcdef0123456789abcdef")
    sealed = vault.seal_arms(["control", "treatment"])
    assert sealed["blinded_labels"] == ["ARM_A", "ARM_B"]

    pipe_sha = hashlib.sha256(b"analysis_v1.py").hexdigest()
    premature = vault.unblind(analysis_pipeline_sha256=pipe_sha)
    assert premature["ok"] is False
    assert premature["reason"] == "unblind_requires_committed_analysis_pipeline"

    assert vault.commit_analysis_pipeline(pipe_sha)["ok"] is True
    bad_pipe = vault.unblind(analysis_pipeline_sha256=hashlib.sha256(b"tampered.py").hexdigest())
    assert bad_pipe["ok"] is False
    assert bad_pipe["reason"] == "analysis_pipeline_sha256_mismatch"

    ok = vault.unblind(analysis_pipeline_sha256=pipe_sha)
    assert ok["ok"] is True
    assert ok["arm_map"] == {"ARM_A": "control", "ARM_B": "treatment"}


def test_discovery_dossier_ed25519_signing_and_tamper_detection() -> None:
    seed = bytes(range(32))
    ks = KnowledgeStore()
    ks.add(KnowledgeObject("e1", "Reproducible assay", EpistemicState.EVIDENCE, evidence_refs=("sha256:abc",)))
    ks.add(KnowledgeObject("c1", "Effect confirmed", EpistemicState.INFERENCE, depends_on=frozenset({"e1"})))
    ks.transition("c1", EpistemicState.VERIFIED, evidence_refs=("sha256:def",))

    dossier = DiscoveryDossierExporter.build_dossier(
        study_id="sci-42",
        title="Arrhenius Kinetics Verification",
        equation_certificate={"ok": True, "lhs_dim": "1/s"},
        gum_budget={"u_combined": 0.012},
        knowledge_store=ks,
        signing_seed32=seed,
    )
    assert dossier["ro_crate"]["@context"] == "https://w3id.org/ro/crate/1.1/context"
    ver = DiscoveryDossierExporter.verify_dossier(dossier, require_signature=True)
    assert ver["ok"] is True
    assert ver["reason"] == "dossier_ed25519_verified"

    tampered = json.loads(json.dumps(dossier))
    tampered["title"] = "Tampered Title"
    bad_ver = DiscoveryDossierExporter.verify_dossier(tampered, require_signature=True)
    assert bad_ver["ok"] is False


def test_mcp_science_tools_registration() -> None:
    pytest.importorskip("mcp")
    # Remote manus profile keeps exact 5 MANUS_STATELESS_TOOLS unchanged
    srv_manus = build_mcp_server(profile="manus")
    manus_tools = set(getattr(getattr(srv_manus, "_tool_manager", None), "_tools", {}).keys())
    assert manus_tools == set(MANUS_STATELESS_TOOLS)

    # Local or enable_science_tools=True exposes all 5 science tools
    srv_sci = build_mcp_server(profile="manus", enable_science_tools=True)
    sci_tools = set(getattr(getattr(srv_sci, "_tool_manager", None), "_tools", {}).keys())
    assert set(SCIENCE_MCP_TOOLS).issubset(sci_tools)


def test_science_mcp_dispatcher_and_taskview_science_protocol_pinning() -> None:
    # Direct dispatcher check (pure stdlib, runs in test-minimal without mcp installed)
    eq_res = invoke_science_mcp_tool(
        "microbrain_sci_verify_equation",
        {
            "lhs_expr": "pdiff(C, t, 1)",
            "rhs_expr": "D * laplacian(C, x)",
            "symbol_units": {"C": "mol/m^3", "t": "s", "D": "m^2/s", "x": "m"},
        },
    )
    assert eq_res["ok"] is True

    # TaskView pins science_protocol into non-evictable constraints
    view = compile_working_view(
        state={
            "goal": "Run confirmatory trial",
            "now": 100.0,
            "deadline": 500.0,
            "constraints": ["base_rule"],
            "science_protocol": {"hypothesis_hash": "abc123", "alpha_remaining": "0.025"},
        },
        observations=[],
        tools=["microbrain_sci_gum_uncertainty"],
        capacity=4096,
        reserve=256,
    )
    assert view["status"] == "ready"
    assert "sci_protocol:" in view["request"]["state"]
    assert "abc123" in view["request"]["state"]


def test_tri_runtime_apir_v2_domain_cartridge_and_science_gate_wasm_parity() -> None:
    wasm_path = REPO_ROOT / "rust" / "aetheris-gate" / "target" / "wasm32-unknown-unknown" / "release" / "aetheris_gate.wasm"
    if not wasm_path.is_file():
        pytest.skip(f"WASM binary not built yet: {wasm_path}")

    specs = {s.domain: s for s in build_builtin_domain_specs()}
    sci_spec = specs["sci_discovery"]
    compiled = compile_domain_spec_to_apir_v2(
        sci_spec,
        target_id="sci-lab-1",
        target_generation=7,
        science_gate={"alpha_total_nano": "50000000", "transcendental_dim7": [0, 0, 0, 0, 0, 0, 0]},
    )
    assert compiled["format"] == "aetheris-apir/v2"
    assert compiled["schema"] == "aetheris-apir-v2"
    assert compiled["mode"] == "domain_cartridge"

    probes = [
        ("ok", {"expected_generation": 7, "actual_generation": 7, "probe": {"age_s": "1.0", "fsm_state": "PREREGISTERED"}, "p_value_nano": "10000000"}),
        ("bad_fsm", {"expected_generation": 7, "actual_generation": 7, "probe": {"age_s": "1.0", "fsm_state": "preregistered"}}),
        ("gen_mismatch", {"expected_generation": 7, "actual_generation": 8, "probe": {"age_s": "1.0"}}),
        ("affine_blocked", {"expected_generation": 7, "actual_generation": 7, "transcendental_dim7": [0, 0, 0, 0, 1, 0, 0], "transcendental_affine": True}),
        ("ville_reject_fail", {"expected_generation": 7, "actual_generation": 7, "e_wealth_nano": "1000000000"}),
        ("ville_reject_ok", {"expected_generation": 7, "actual_generation": 7, "e_wealth_nano": "25000000000"}),
    ]
    script = (
        "import { loadAetherisWasm } from './wasm-sdk/index.mjs';\n"
        f"const mod = await loadAetherisWasm({json.dumps(str(wasm_path))});\n"
        f"const spec = {json.dumps(compiled)};\n"
        f"const probes = {json.dumps(probes)};\n"
        "const out = {};\n"
        "for (const [name, p] of probes) { out[name] = mod.evalApirV2(spec, p); }\n"
        "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    res = json.loads(proc.stdout.strip())
    assert res["ok"]["allowed"] is True and res["ok"]["branch"] == "allow"
    assert res["bad_fsm"]["allowed"] is False and res["bad_fsm"]["reason"] == "fsm_state_not_allowed"
    assert res["gen_mismatch"]["allowed"] is False and res["gen_mismatch"]["reason"] == "generation_mismatch"
    assert res["affine_blocked"]["allowed"] is False and res["affine_blocked"]["reason"] == "affine_offset_unit_in_multiplicative_law"
    assert res["ville_reject_fail"]["allowed"] is False and res["ville_reject_fail"]["reason"] == "evalue_below_ville_rejection_threshold"
    assert res["ville_reject_ok"]["allowed"] is True
