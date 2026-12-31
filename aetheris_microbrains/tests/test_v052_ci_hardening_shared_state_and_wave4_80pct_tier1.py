"""Comprehensive v0.52.0 tests: F1 CI collection immunity, F2 SharedSecurityStateStore,
F3/F4 lockdown & strict token/vault hardening, F5 slsa-verify CLI, and Wave-4 82.9% Tier-1 (47 -> 63).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_enforcer import extract_capability_token_strict
from aetheris_microbrains.core.capability_tiers import load_and_verify_capability_tiers
from aetheris_microbrains.core.directive_vault import DirectiveVault
from aetheris_microbrains.core.maritime_aviation_vertical_civil_and_subsea_supervisor import (
    MaritimeAviationVerticalCivilAndSubseaSupervisor,
    evaluate_maritime_civil_subsea_calibration,
    verify_maritime_civil_subsea_triad_witness,
)
from aetheris_microbrains.core.native_rt_bridge import EXPECTED_RT_ABI_VERSION, get_native_rt_bridge
from aetheris_microbrains.core.shared_security_state import (
    SharedSecurityStateStore,
    get_recent_security_exception_telemetry,
    validate_server_bind_and_auth_lockdown,
)
from aetheris_microbrains.core.water_ro_bms_telecom_exo_and_ui_witness_supervisor import (
    WaterRoBmsColdchainTelecomAndUiSupervisor,
    evaluate_water_telecom_ui_calibration,
    verify_water_telecom_ui_triad_witness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_f1_f2_f4_shared_state_bind_validator_and_strict_token(tmp_path: Path) -> None:
    assert validate_server_bind_and_auth_lockdown("0.0.0.0", env={"AETHERIS_ALLOW_UNAUTHENTICATED": "1"}) is not None
    assert validate_server_bind_and_auth_lockdown("127.0.0.1", env={"AETHERIS_ALLOW_UNAUTHENTICATED": "1"}) is None

    s1 = SharedSecurityStateStore(tmp_path)
    r1 = s1.step_persistent_channel_capacity("sess-1", added_bits_milli=150_000, max_bits_milli=256_000, now_s=100.0)
    assert r1["allow"] is True and r1["persisted"] is True
    s2 = SharedSecurityStateStore(tmp_path)
    r2 = s2.step_persistent_channel_capacity("sess-1", added_bits_milli=150_000, max_bits_milli=256_000, now_s=105.0)
    assert r2["allow"] is False and r2["persisted"] is True

    absent_p, absent_tok, absent_err = extract_capability_token_strict({}, env={})
    assert not absent_p and absent_tok is None and absent_err is None
    bad_p, bad_tok, bad_err = extract_capability_token_strict({"capability_token": "{corrupt"}, env={})
    assert bad_p and bad_tok is None and bad_err == "capability_token_malformed_or_tampered"

    vpath = tmp_path / "directives.json"
    vpath.write_text("{corrupt-json", encoding="utf-8")
    dv = DirectiveVault(vpath)
    assert dv._load_unlocked() == {} and dv.corrupted is True
    assert any(e["component"] == "directive_vault" for e in get_recent_security_exception_telemetry())


def test_f5_slsa_verify_cli_demo() -> None:
    cp = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "slsa-verify", "--demo", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert cp.returncode == 0, cp.stderr + cp.stdout
    rep = json.loads(cp.stdout)
    assert rep["valid"] is True and rep["demo"] is True


def test_wave4_maritime_water_bms_rf_exo_ui_and_native_parity() -> None:
    assert evaluate_maritime_civil_subsea_calibration()["ok"] is True
    assert evaluate_water_telecom_ui_calibration()["ok"] is True

    bridge = get_native_rt_bridge()
    if bridge is None:
        pytest.skip("Native aetheris_gate cdylib not built")
    assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x00340001

    sup_a = MaritimeAviationVerticalCivilAndSubseaSupervisor()
    assert sup_a.evaluate("maritime_aviation", "helm", {"d_cpa_m": 150, "min_cpa_m": 500})["allowed"] is False
    assert sup_a.evaluate("construction_heavy_machinery", "slew", {"crane_load_kg": 4_000, "wind_mps": 20})["action"] == "project"

    sup_b = WaterRoBmsColdchainTelecomAndUiSupervisor()
    assert sup_b.evaluate("smart_building_ashrae_smoke", "fan", {"req_stair_dp_pa_milli": 120_000})["action"] == "project"
    assert sup_b.evaluate("rehab_exoskeleton", "assist", {"exo_spasticity_detected": True})["allowed"] is False
    assert sup_b.evaluate("cua", "click", {"ui_irreversible_action": True, "ui_compositor_hash_u64": 1, "ui_cdp_origin_hash_u64": 2})["allowed"] is False

    assert verify_maritime_civil_subsea_triad_witness(ais_adsb_digest="a", load_cell_governor_digest="b")["verified"] is True
    assert verify_water_telecom_ui_triad_witness(sensor_or_rpki_digest="a", compositor_or_plc_digest="b")["verified"] is True


def test_v052_tiers_82pct_probes_trust_os_kani_and_zero_dark_symbols() -> None:
    assert __version__ == "0.52.0"
    tiers = load_and_verify_capability_tiers()
    assert tiers["ok"] is True and tiers["spec_core_parity_ok"] is True
    assert tiers["tier_counts"]["tier_1_fault_and_service_verified"] == 63
    assert tiers["tier_counts"]["tier_2_sim_and_replay_verified"] == 3
    assert tiers["tier_counts"]["tier_3_stateful_contract_verified"] == 1
    assert tiers["tier_counts"]["tier_4_declarative_polytope_spec"] == 9
    assert sum(tiers["tier_counts"].values()) == 76

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and (probes["passed"], probes["total"]) == (88, 88)

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and (tos["stages_passed"], tos["stages_total"]) == (30, 30)

    kani = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(kani["claims"]) == 136

    new_mods = (
        REPO_ROOT / "aetheris_microbrains" / "core" / "shared_security_state.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "maritime_aviation_vertical_civil_and_subsea_supervisor.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "water_ro_bms_telecom_exo_and_ui_witness_supervisor.py",
    )
    corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (REPO_ROOT / "aetheris_microbrains").rglob("*.py")
        if p not in new_mods
    )
    for mp in new_mods:
        tree = ast.parse(mp.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                assert node.name in corpus, f"Public symbol {node.name} in {mp.name} has no external reference"
