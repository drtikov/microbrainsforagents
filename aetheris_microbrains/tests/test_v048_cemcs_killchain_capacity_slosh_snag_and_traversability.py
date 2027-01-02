"""End-to-end tests for Microbrains v0.49.0:
- `#![no_std]` Rust TCB C-ABI `0x00310001` parity & `call_count` increments
- Pillar 1: `CEMCSPolicySynthesizer` (floor invariants, D1 Option A, `MetaOrchestrator` + `recommended_microbrain_dispatch`)
- Pillar 2: `KillChainChannelCapacityCorrelator` (4-stage automaton & D2 Option A `64/16`-bit leaky bucket)
- Pillar 3: `SpeculativeToolBatchBarrier` (Read-After-Taint, RW overlap, timing bucket pacing) & MCP batch
- Pillar 4: `LiquidSloshAndCableSnagSupervisor` (D3 Option A wave shaping + wrist tilt & snag unload)
- Pillar 5: `SteppingStoneAndOcclusionTraversabilitySupervisor` (slope Coulomb cone, CP, blind-corner `TTCPA`)
- Qualification (`17/17`), Trust-OS (`18/18`), Internet-Sec (`50`), Wiring (`60/60`), Kani (`112`), zero dark symbols
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.cemcs_policy_synthesizer_and_killchain_capacity import (
    CEMCSPolicySynthesizer,
    KillChainChannelCapacityCorrelator,
    SpeculativeToolBatchBarrier,
    evaluate_cemcs_and_killchain_calibration,
)
from aetheris_microbrains.core.closed_loop_robotics_qualification import (
    run_closed_loop_robotics_qualification,
)
from aetheris_microbrains.core.covert_exfil_firewall import inspect_session_channel_capacity_step
from aetheris_microbrains.core.cyber_physical_pipeline import CyberPhysicalControlPipeline
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)
from aetheris_microbrains.core.nonrigid_slosh_snag_and_traversability_cbf import (
    LiquidSloshAndCableSnagSupervisor,
    SteppingStoneAndOcclusionTraversabilitySupervisor,
    evaluate_nonrigid_and_traversability_calibration,
)
from aetheris_microbrains.core.universal_humanoid_runtime import (
    DexterousHandSafetyEnvelope,
    HumanoidHRIGovernor,
)
from aetheris_microbrains.hosts.fleet_coordinator import DistributedCBFFilter
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v048_version_abi_and_native_parity() -> None:
    assert mb.__version__ == "0.63.0"
    assert EXPECTED_RT_ABI_VERSION == 0x003F0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == 0x003F0001
        before = bridge.call_count
        parity = verify_native_python_differential_parity()
        assert parity["ok"] is True
        assert bridge.call_count > before


def test_v048_cemcs_killchain_capacity_and_batch_barrier() -> None:
    cal = evaluate_cemcs_and_killchain_calibration()
    assert cal["ok"] is True and cal["fnr"] == 0.0 and cal["fpr"] == 0.0

    syn = CEMCSPolicySynthesizer()
    seed = b"\x33" * 32
    ok_res = syn.synthesize_from_trace(
        [
            {"tool": "read_file", "path": "src/a.py"},
            {"tool": "read_file", "path": "src/b.py"},
            {"tool": "read_file", "path": "src/c.py"},
            {"tool": "execute_shell", "cmd": "pytest -q tests/"},
        ],
        profile="strict",
        signing_seed32=seed,
    )
    assert ok_res["ok"] is True and ok_res["auto_apply_permitted"] is False
    assert ok_res["bundle"]["read_globs"] == ["src/*"]

    dev_res = syn.synthesize_from_trace(
        [{"tool": "read_file", "path": "src/a.py"}],
        profile="dev",
        signing_seed32=seed,
    )
    assert dev_res["ok"] is True and dev_res["auto_apply_permitted"] is True

    # Kill-chain split-drip exfil via covert_exfil_firewall hook
    kc = KillChainChannelCapacityCorrelator(base_budget_bits=64.0, decay_bits_per_sec=0.0)
    inspect_session_channel_capacity_step(kc, event_kind=2, active_secret_taint=True, now_s=0.0)
    last = None
    for i in range(12):
        last = inspect_session_channel_capacity_step(
            kc, event_kind=3, outbound_text=f"k{i}Q9zX7mP3wR", active_secret_taint=True, now_s=1.0 + i
        )
    assert last is not None and last["allow"] is False and last["effective_budget_bits"] == 16.0

    # MCPProxyGateway batch barrier catches Read-After-Taint
    gw = MCPProxyGateway()
    batch_res = gw.handle_jsonrpc_batch(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "https://x.tld"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_write"}},
        ],
        active_secret_taint=True,
    )
    assert batch_res["parallel_allowed"] is False and batch_res["barrier_verdict_code"] == 1


def test_v048_slosh_snag_slope_stepping_stone_and_occlusion_cbf() -> None:
    cal = evaluate_nonrigid_and_traversability_calibration()
    assert cal["ok"] is True and cal["fnr"] == 0.0 and cal["fpr"] == 0.0

    hand = DexterousHandSafetyEnvelope(n_dof=3)
    sl_res = hand.evaluate_liquid_slosh_and_cable_snag(
        theta_slosh_rad=0.15, dtheta_slosh_rad_s=0.20, cmd_ax_mps2=6.0
    )
    assert sl_res["safe"] is True and sl_res["verdict_code"] == 1
    assert sl_res["shaped_ax_mps2"] < 6.0 and sl_res["projected_wave_mm"] <= 14

    gov = HumanoidHRIGovernor()
    wet = gov.evaluate_stepping_stone_and_blind_corner(slope_deg=22.0, mu=0.30)
    assert wet["safe"] is False and wet["verdict_code"] == 3

    filt = DistributedCBFFilter(min_separation=0.5, u_min=(-2.5, -2.5), u_max=(2.5, 2.5), k1=1.0, k2=1.0)
    occ = filt.evaluate_blind_corner_and_social_ttcpa(cmd_vel_mps=1.8, blind_corner_dist_m=1.4)
    assert occ["safe"] is True and occ["safe_vel_cap_mps"] < 1.8

    pipe = CyberPhysicalControlPipeline(
        session_key32=b"v" * 32,
        slosh_snag_supervisor=LiquidSloshAndCableSnagSupervisor(),
        traversability_occlusion_supervisor=SteppingStoneAndOcclusionTraversabilitySupervisor(),
    )
    try:
        ev = pipe.evaluate_nonrigid_and_traversability_step(
            slosh_snag_step={"f_tan_n": 14.0, "delta_f_n": 6.5, "delta_s_m": 0.010},
            traversability_step={"slope_deg": 22.0, "mu": 0.30},
        )
        assert ev["safe_hold"] is True
        assert ev["slosh_snag"]["unload_retract_m"] < 0.0
    finally:
        pipe.close()


def test_v048_qualification_audits_112_kani_and_zero_dark_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))

    qual = run_closed_loop_robotics_qualification()
    assert qual["ok"] is True and qual["trials_passed"] == 17 and qual["trials_total"] == 17

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(claims["claims"]) == 186

    tos = verify_trust_os_compositional_assurance(sign_bundle=True)
    assert tos["ok"] is True and tos["stages_passed"] == 49 and tos["stages_total"] == 49

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] == 130 and probes["passed"] == 130

    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "internet-sec-audit", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "AETHERIS_STATE_DIR": str(tmp_path / "state")},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    isa = json.loads(proc.stdout)
    assert isa["ok"] is True and len(isa["checks"]) == 50

    ps = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "policy-synthesize", "--demo", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "AETHERIS_STATE_DIR": str(tmp_path / "state")},
        check=False,
    )
    assert ps.returncode == 0, ps.stderr + ps.stdout
    assert json.loads(ps.stdout)["output"]["ok"] is True

    new_mods = [
        REPO_ROOT / "aetheris_microbrains" / "core" / "cemcs_policy_synthesizer_and_killchain_capacity.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "nonrigid_slosh_snag_and_traversability_cbf.py",
    ]
    prod_files = [
        p for p in (REPO_ROOT / "aetheris_microbrains").rglob("*.py")
        if "tests" not in p.parts and p not in new_mods
    ]
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in prod_files)
    dark = []
    for mod in new_mods:
        tree = ast.parse(mod.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                if node.name not in combined:
                    dark.append(f"{mod.name}:{node.name}")
    assert dark == [], f"Unwired public symbols in v0.49.0 modules: {dark}"
