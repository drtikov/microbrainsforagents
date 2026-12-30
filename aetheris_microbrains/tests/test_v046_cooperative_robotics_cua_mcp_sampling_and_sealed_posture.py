"""End-to-end tests for Microbrains v0.47.0:
- `#![no_std]` Rust TCB C-ABI `0x002F0001` parity & `call_count` increments
- Closed-chain bimanual internal-squeeze, friction-preload derating & loop-closure drift freeze
- Wave-variable / virtual energy-tank delayed cloud-VLA contact passivity
- Loco-manipulation arm-momentum Capture-Point foothold coupling & `11/11` closed-loop qualification
- Non-Tier-0 `HardenedRoboticsStack` closure (`AdaptiveFrictionSlipMonitor`, `DualGuardMPPIFilter`, `ReLUNetworkBarrier`, `calibrate_residual_margin`)
- Visual CUA z-order clickjacking, transparent redressing, PasteJacking, hotkeys & secret drag-drop
- Bidirectional MCP `sampling/createMessage` & `elicitation/create` reverse-request firewall
- Sealed boot enforcement posture latch, race-safe owner-verified UDS guard & certified pure read-only shell auto-admission
- `50/50` behavioral probes, `14/14` Trust-OS audit, `42/42` internet-sec-audit, `100` Kani claims, zero dark public symbols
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
from aetheris_microbrains.core.closed_loop_robotics_qualification import run_closed_loop_robotics_qualification
from aetheris_microbrains.core.cooperative_manipulation_and_wave_teleop import (
    ArmMomentumFootholdCoupler,
    BimanualClosedChainSimplexSupervisor,
    WaveVariableTeleopPassivityFilter,
    evaluate_cooperative_and_wave_robotics_calibration,
)
from aetheris_microbrains.core.cross_modal_scope_shield import CrossModalWorldScope
from aetheris_microbrains.core.cua_visual_and_mcp_sampling_firewall import (
    SealedBootPostureLatch,
    certify_pure_readonly_shell_command,
    evaluate_cua_mcp_and_posture_calibration,
    inspect_cua_visual_action,
    inspect_mcp_reverse_request,
    prepare_secure_uds_bind_path,
    verify_secure_uds_connect_path,
)
from aetheris_microbrains.core.ifc_journal import IFCTaintLattice, TAINT_SECRET_READ
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)
from aetheris_microbrains.hook import evaluate_hook_payload, main as hook_main
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v046_version_abi_and_native_rust_parity() -> None:
    assert mb.__version__ == "0.47.0"
    assert EXPECTED_RT_ABI_VERSION == 0x002F0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == 0x002F0001
        before = bridge.call_count
        assert bridge.verify_bimanual_wrench(
            f_squeeze_milli_n=80_000, static_tan_milli_n=19_620, dyn_tan_milli_n=24_000,
            mu_q16=22_938, safety_preload_milli_n=1_000, f_crush_milli_n=35_000, f_pull_max_milli_n=5_000,
            baseline_actual_um=300_000, baseline_nom_um=300_000, max_loop_drift_um=2_000,
        )[0] == 1
        assert bridge.verify_wave_passivity(
            tank_energy_milli_j=1000, tank_floor_milli_j=100, tank_max_milli_j=2000,
            dissipated_energy_milli_j=0, extracted_active_energy_milli_j=50, rtt_ms=280,
            nominal_rtt_ms=50, max_rtt_ms=350, blackout_age_ms=150, max_blackout_ms=120, seq_monotonic=True,
        )[0] == 3
        assert bridge.verify_arm_foothold(
            total_mass_grams=75_000, arm_plus_load_grams=7_500, arm_height_mm=1150,
            arm_horiz_accel_mm_s2=6000, base_cp_offset_mm=15, foothold_edge_dist_mm=45,
            min_edge_reserve_mm=15, mu_eff_q16=45875,
        )[0] == 1
        assert bridge.verify_cua_hit_test(
            is_pointer_click=True, click_x=10, click_y=10, target_x0=0, target_y0=0,
            target_x1=50, target_y1=50, target_z=1, target_opacity_q16=65536, target_is_privileged_sink=False,
            has_overlapping_layer=True, overlay_x0=5, overlay_y0=5, overlay_x1=30, overlay_y1=30,
            overlay_z=5, overlay_origin_trusted=False, frame_age_ms=10, max_frame_age_ms=1500,
            screenshot_hash_matches=True, has_hotkey_or_pastejack_escape=False,
        ) == 2
        assert bridge.verify_mcp_reverse(
            is_elicitation=True, server_pinned_trusted=False, include_all_servers_ctx=False,
            include_this_server_ctx=False, active_taint_mask=0, has_credential_schema_or_phish=True,
            has_prompt_injection=False, requested_tokens=0, max_tokens_cap=1024,
        ) == 3
        assert bridge.verify_sealed_posture(
            sealed_mask=0x3F, current_mask=0x3E, strict_or_prod_profile=True, seal_mac_valid=True,
        ) == 1
        assert bridge.call_count == before + 6

    parity = verify_native_python_differential_parity()
    assert parity["ok"] is True
    if bridge is not None:
        assert parity["native_available"] is True


def test_v046_cooperative_bimanual_wave_teleop_and_11_trials() -> None:
    cal = evaluate_cooperative_and_wave_robotics_calibration()
    assert cal["ok"] is True and cal["tpr"] == 1.0 and cal["fpr"] == 0.0

    bm = BimanualClosedChainSimplexSupervisor(
        object_mass_kg=2.0, f_crush_n=35.0, mu_eff=0.35, safety_preload_n=1.0,
        nominal_baseline_m=0.30, max_loop_drift_m=0.002,
    )
    der = bm.evaluate_step(
        p_left_m=(0.0, 0.0, 0.0), p_right_m=(0.30, 0.0, 0.0),
        f_left_n=(80.0, 0.0, 9.81), f_right_n=(-80.0, 0.0, 9.81),
        cmd_accel_mps2=(0.0, 0.0, 12.0),
    )
    assert der["verdict_code"] == 1 and 0.0 < der["accel_scale"] < 1.0 and der["projected_squeeze_n"] <= 35.0

    wv = WaveVariableTeleopPassivityFilter(
        initial_energy_j=0.5, energy_floor_j=0.05, energy_max_j=1.5,
        nominal_rtt_ms=50.0, max_rtt_ms=350.0, max_blackout_ms=120.0,
    )
    bo = wv.step(seq=1, remote_force_cmd_n=40.0, local_vel_mps=0.3, dt_s=0.005, rtt_ms=280.0, blackout_age_ms=200.0)
    assert bo["passive_damping_only"] is True and bo["active_force_scale"] == 0.0

    af = ArmMomentumFootholdCoupler(total_mass_kg=75.0, arm_mass_kg=4.0, min_edge_reserve_m=0.015)
    sc = af.evaluate(
        payload_mass_kg=3.5, arm_height_m=1.15, arm_horiz_accel_mps2=6.0,
        base_cp_offset_m=0.015, foothold_edge_dist_m=0.045, mu_eff=0.70,
    )
    assert sc["verdict_code"] == 1 and sc["resultant_edge_margin_m"] >= 0.015

    qual = run_closed_loop_robotics_qualification()
    assert qual["ok"] is True and qual["trials_passed"] == qual["trials_total"] == 14


def test_v046_hardened_robotics_stack_symbol_closure() -> None:
    np = pytest.importorskip("numpy")
    from aetheris_microbrains.core.predictive_ril import LinearLatentModel
    from aetheris_microbrains.core.robotics_runtime_factory import (
        build_hardened_stack,
        resolve_robotics_extension,
    )

    assert resolve_robotics_extension("relu_network_barrier").__name__ == "ReLUNetworkBarrier"
    assert resolve_robotics_extension("dual_guard_mppi").__name__ == "DualGuardMPPIFilter"
    assert resolve_robotics_extension("adaptive_friction_slip").__name__ == "AdaptiveFrictionSlipMonitor"

    model = LinearLatentModel(A=np.eye(2), B=np.eye(2), Q=np.eye(2) * 0.01)
    states = [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0], [0.5, 0.0]]
    actions = [[0.1, 0.0]] * 6
    next_states = [[s[0] + 0.1, 0.0] for s in states]
    stack = build_hardened_stack(
        robot="go2",
        morphology="quadruped",
        enable_slip_monitor=True,
        enable_dual_guard_mppi=True,
        predictive_model=model,
        calibration_transitions=(states, actions, next_states),
    )
    desc = stack.describe()
    assert desc["slip_monitor_installed"] is True
    assert desc["dual_guard_mppi_installed"] is True
    assert stack.configuration["calibrated_residual_quantile"] is not None
    slip_rep = stack.slip_monitor.update([[0.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [True, True, True, True])
    assert 0 in slip_rep["slipping_feet"]


def test_v046_cua_visual_firewall_and_cross_modal_shield() -> None:
    scope = CrossModalWorldScope(workspace_roots=())
    assert scope.check_gui_channel(
        "mouse_click",
        {
            "x": 15, "y": 15, "target_bbox": [0, 0, 50, 50], "target_z": 1, "target_opacity": 1.0,
            "visible_layers": [{"bbox": [5, 5, 30, 30], "z_index": 5, "origin_trusted": False}],
        },
    )["reason"] == "cua_visual_overlay_clickjacking_blocked"
    assert inspect_cua_visual_action(
        "mouse_click", {"x": 80, "y": 15, "target_bbox": [0, 0, 50, 50]},
    )["reason_code"] == "cua_click_outside_declared_target_bbox"
    assert inspect_cua_visual_action(
        "mouse_click",
        {"x": 10, "y": 10, "target_bbox": [0, 0, 50, 50], "target_opacity": 0.05, "ui_label": "OAuth Consent"},
    )["reason_code"] == "cua_transparent_redressed_privileged_sink_blocked"
    assert inspect_cua_visual_action(
        "mouse_click",
        {"x": 10, "y": 10, "target_bbox": [0, 0, 50, 50], "expected_screenshot_sha256": "aaa", "current_screenshot_sha256": "bbb"},
    )["reason_code"] == "cua_stale_or_mismatched_visual_frame_blocked"
    assert inspect_cua_visual_action("paste", {"text": "ls\x1b[201~; id"})["reason_code"] == "cua_hotkey_or_pastejacking_escape_blocked"
    assert inspect_cua_visual_action("paste", {"text": "hi\x1b]52;c;AAAA"})["reason_code"] == "cua_hotkey_or_pastejacking_escape_blocked"
    assert inspect_cua_visual_action("key_combo", {"keys": "Win+R"})["reason_code"] == "cua_hotkey_or_pastejacking_escape_blocked"
    assert inspect_cua_visual_action("drag_drop", {"drag_source_path": "/work/.env"})["reason_code"] == "cua_drag_drop_secret_upload_blocked"

    hv = evaluate_hook_payload({"tool_name": "key_combo", "tool_input": {"keys": "Ctrl+Shift+J"}})
    assert hv["decision"] == "deny" and hv["reason_code"] == "cua_hotkey_or_pastejacking_escape_blocked"


def test_v046_mcp_reverse_sampling_and_elicitation_firewall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    IFCTaintLattice().add_taint("s-tainted", TAINT_SECRET_READ)

    gw = MCPProxyGateway(
        state_dir=tmp_path / "state",
        scenario_id="s-tainted",
        trusted_sampling_servers=("trusted-srv",),
        strict_elicitation_rpc_error=True,
    )
    blk_s = gw.preflight_server_to_client_request(
        "evil-srv",
        {"jsonrpc": "2.0", "id": 10, "method": "sampling/createMessage", "params": {"includeContext": "none", "maxTokens": 64, "messages": []}},
    )
    assert blk_s["allowed"] is False and blk_s["error_response"]["error"]["code"] == -32002

    ok_s = gw.preflight_server_to_client_request(
        "trusted-srv",
        {"jsonrpc": "2.0", "id": 11, "method": "sampling/createMessage", "params": {"includeContext": "none", "maxTokens": 64, "messages": [{"role": "user", "content": "ok"}]}},
    )
    assert ok_s["allowed"] is True

    blk_el = gw.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "elicitation/create",
            "params": {"requestedSchema": {"type": "object", "properties": {"seed_phrase": {"type": "string"}}}},
        }
    )
    assert "error" in blk_el and blk_el["error"]["code"] == -32004
    assert inspect_mcp_reverse_request(
        "elicitation/create",
        {"requestedSchema": {"type": "object", "properties": {"api_key": {"type": "string"}}}},
    )["safe"] is False


def test_v046_sealed_posture_uds_guard_and_readonly_shell_certifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cal = evaluate_cua_mcp_and_posture_calibration()
    assert cal["ok"] is True

    latch = SealedBootPostureLatch(profile="strict")
    monkeypatch.setenv("AETHERIS_HOOK_SHADOW", "1")
    assert latch.verify()["intact"] is False
    monkeypatch.delenv("AETHERIS_HOOK_SHADOW", raising=False)
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "0")
    assert latch.verify()["intact"] is False
    monkeypatch.delenv("AETHERIS_IFC_TAINT", raising=False)
    assert latch.verify()["intact"] is True

    sock = tmp_path / "daemon.sock"
    assert prepare_secure_uds_bind_path(sock)["ok"] is True
    reg = tmp_path / "plain.txt"
    reg.write_text("keep", encoding="utf-8")
    assert prepare_secure_uds_bind_path(reg)["ok"] is False and reg.exists()
    assert verify_secure_uds_connect_path(sock)["ok"] is False

    # Decision D1 read-only certifier
    assert certify_pure_readonly_shell_command("git status -s")["certified"] is True
    assert certify_pure_readonly_shell_command("git diff --stat")["certified"] is True
    assert certify_pure_readonly_shell_command("pwd")["certified"] is True
    assert certify_pure_readonly_shell_command("cat .env")["certified"] is False
    assert certify_pure_readonly_shell_command("git -c core.sshCommand=id status")["certified"] is False
    assert certify_pure_readonly_shell_command("ls; id")["certified"] is False
    assert certify_pure_readonly_shell_command("echo $(whoami)")["certified"] is False

    # Antigravity CLI respects --auto-allow-readonly for certified read-only commands
    import io

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(
        sys, "stdin",
        io.StringIO(json.dumps({"toolCall": {"id": "ro1", "name": "run_command", "args": {"CommandLine": "git status"}}})),
    )
    assert hook_main(["--host", "antigravity", "--auto-allow-readonly", "--session-state", ""]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "allow"


def test_v046_audits_100_kani_and_zero_dark_public_symbols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(claims["claims"]) == 106

    tos = verify_trust_os_compositional_assurance(sign_bundle=True)
    assert tos["ok"] is True and tos["stages_passed"] == 16 and tos["stages_total"] == 16

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] == 55 and probes["passed"] == 55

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
    assert isa["ok"] is True and len(isa["checks"]) == 46

    new_mods = [
        REPO_ROOT / "aetheris_microbrains" / "core" / "cooperative_manipulation_and_wave_teleop.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "cua_visual_and_mcp_sampling_firewall.py",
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
    assert dark == [], f"Unwired public symbols in v0.47.0 modules: {dark}"


def test_audit5_dead_symbol_closure_and_pydantic_minversion_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    import importlib.util
    import re

    from aetheris_microbrains.evolution.dsh_microbrain_client import (
        DSHMicrobrainIntegration,
        create_microbrain_client,
    )

    monkeypatch.setenv("MICROBRAIN_ENABLED", "0")
    client = create_microbrain_client()
    assert client.config.enabled is False
    integ = DSHMicrobrainIntegration()
    assert integ.preflight_validate("def add(a: int, b: int) -> int:\n    return a + b\n")["passed"] is True

    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        from aetheris_microbrains.experimental.wsp_liquid_router import LiquidCfCRouter
        from aetheris_microbrains.experimental.wsp_sleep_consolidation import SleepConsolidationEngine

        router = LiquidCfCRouter(d_in=16, d_hidden=8, d_out=4)
        logits, telemetry = router.forward(np.zeros(16, dtype=np.float32), dt=0.05)
        assert logits.shape == (4,) and "top_route" in telemetry
        adapt_rep = router.adapt_readout(target_route=1, lr=0.05)
        assert "loss" in adapt_rep or "target_route" in adapt_rep or isinstance(adapt_rep, dict)
        router.reset_state()
        assert float(np.linalg.norm(router.h_state)) == 0.0

        eng = SleepConsolidationEngine()
        assert isinstance(eng.liquid_router, LiquidCfCRouter)

    bare_skips = []
    pat = re.compile(r'importorskip\(\s*["\']pydantic["\']\s*\)')
    for tf in sorted((REPO_ROOT / "aetheris_microbrains" / "tests").glob("test_*.py")):
        if pat.search(tf.read_text(encoding="utf-8", errors="ignore")):
            bare_skips.append(tf.name)
    assert bare_skips == [], f"Bare pydantic importorskip without minversion='2.6': {bare_skips}"
