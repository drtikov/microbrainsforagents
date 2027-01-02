"""End-to-end tests for Microbrains v0.49.0:
- `#![no_std]` Rust TCB C-ABI `0x00310001` parity & `call_count` increments
- Pillar 1: `PinnedDirectoryCapabilityHandle` (`dir_fd` / reparse-point walk, inode & preimage seal)
- Pillar 2: Kernel sandbox carve-outs, Decision D1 Option A, `verify_uds_peer_credentials` & Win32 64-bit `HDC`
- Pillar 3: Physical capability register compiler, `I^2 R` winding thermal & Decision D2 Option A bus-sag priority
- Pillar 4: 3-finger dexterous tactile micro-slip preload & elastic crush-work barrier
- Pillar 5: Responsibility-sensitive fleet CBF with Decision D3 Option A fault takeover & right-hand deflection
- Closed-loop robotics qualification (`14/14`), Trust-OS (`16/16`), Internet-Sec (`46/46`), Wiring (`55/55`), Kani (`106`)
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_enforcer import build_capability_sandbox_command
from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.closed_loop_robotics_qualification import (
    run_closed_loop_robotics_qualification,
)
from aetheris_microbrains.core.cyber_physical_pipeline import CyberPhysicalControlPipeline
from aetheris_microbrains.core.dexterous_thermal_and_fleet_cbf_supervisor import (
    DexterousTactileSlipAndCrushSupervisor,
    PhysicalCapabilityThermalBusSupervisor,
    ResponsibilitySensitiveFleetSupervisor,
    evaluate_dexterous_thermal_and_fleet_calibration,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)
from aetheris_microbrains.core.os_capability_boundary_and_toctou_guard import (
    ConfinedPathError,
    PinnedDirectoryCapabilityHandle,
    compile_capability_kernel_carveouts,
    evaluate_os_capability_and_toctou_calibration,
    verify_uds_peer_credentials,
)
from aetheris_microbrains.core.os_sandbox import build_os_sandbox_command
from aetheris_microbrains.core.safe_fs_and_vault_quarantine import (
    UnsafeFileReadError,
    read_regular_file_confined,
)
from aetheris_microbrains.core.transactional_execution_and_rollback_supervisor import (
    TransactionalMutationSupervisor,
)
from aetheris_microbrains.core.universal_humanoid_runtime import DexterousHandSafetyEnvelope
from aetheris_microbrains.hosts.fleet_coordinator import DistributedCBFFilter

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v047_version_abi_and_native_parity() -> None:
    assert mb.__version__ == "0.61.0"
    assert EXPECTED_RT_ABI_VERSION == 0x003D0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == 0x003D0001
        before = bridge.call_count
        parity = verify_native_python_differential_parity()
        assert parity["ok"] is True
        assert bridge.call_count > before


def test_v047_pinned_dir_fd_toctou_and_safe_rollback(tmp_path: Path) -> None:
    cal = evaluate_os_capability_and_toctou_calibration()
    assert cal["ok"] is True and cal["fnr"] == 0.0 and cal["fpr"] == 0.0

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    handle = PinnedDirectoryCapabilityHandle(ws)
    meta = handle.atomic_write_bytes_pinned("pkg/app.py", b"print('v1')\n")
    assert read_regular_file_confined(ws, "pkg/app.py") == b"print('v1')\n"

    # Preimage SHA-256 mismatch and traversal MUST fail closed
    with pytest.raises(ConfinedPathError):
        handle.atomic_write_bytes_pinned(
            "pkg/app.py", b"print('v2')\n", expected_preimage_sha256="0" * 64
        )
    with pytest.raises(UnsafeFileReadError):
        read_regular_file_confined(ws, "../escape.py")
    with pytest.raises(ConfinedPathError):
        handle.read_bytes_pinned("CON")

    # Transactional rollback uses pinned writer & restores exact bytes
    sup = TransactionalMutationSupervisor(tmp_path / "state")
    tgt = ws / "pkg" / "app.py"
    sup.capture_pre_mutation_snapshot("s1", tgt, expected_post_sha256="f" * 64)
    tgt.write_bytes(b"corrupted\n")
    ver = sup.verify_post_mutation_or_rollback("s1", tgt)
    assert ver.rolled_back is True
    assert tgt.read_bytes() == b"print('v1')\n"


def test_v047_kernel_carveouts_d1_policy_and_uds_peercred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "proj"
    (ws / ".git" / "hooks").mkdir(parents=True)
    (ws / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (ws / "CLAUDE.md").write_text("# rules\n", encoding="utf-8")

    # Carve-out rejects writable overlap on secret blackhole or control-plane shield
    bad_sec = compile_capability_kernel_carveouts(
        ws, profile="strict", writable_globs=(".env",), resolved_backend="bwrap"
    )
    assert not bad_sec["ok"] and bad_sec["verdict_code"] == 3
    bad_cp = compile_capability_kernel_carveouts(
        ws, profile="strict", writable_globs=("CLAUDE.md",), resolved_backend="bwrap"
    )
    assert not bad_cp["ok"] and bad_cp["verdict_code"] == 4

    # Decision D1 Option A: strict fails closed when missing kernel sandbox, dev degrades w/ warning
    d1_strict = compile_capability_kernel_carveouts(
        ws, profile="strict", require_kernel_sandbox=True, resolved_backend=None
    )
    assert not d1_strict["ok"] and d1_strict["reason_code"] == "kernel_sandbox_required_unavailable"
    d1_dev = compile_capability_kernel_carveouts(
        ws, profile="dev", require_kernel_sandbox=True, resolved_backend=None
    )
    assert d1_dev["ok"] is True and d1_dev["degraded_warning"] is True

    # Seatbelt trailing rules MUST appear after allow file-write* for last-match-wins semantics
    import aetheris_microbrains.core.os_sandbox as os_sandbox

    monkeypatch.setattr(os_sandbox.sys, "platform", "darwin")
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda n: "/usr/bin/sandbox-exec" if n == "sandbox-exec" else None)
    sb_cmd = build_os_sandbox_command(
        "echo ok",
        "seatbelt",
        str(ws),
        deny_net=True,
        harden_workspace_carveouts=True,
        profile="strict",
    )
    assert sb_cmd is not None
    allow_idx = sb_cmd.index("(allow file-write*")
    deny_cp_idx = sb_cmd.index("CLAUDE.md")
    assert deny_cp_idx > allow_idx

    # Linux bwrap masks existing .env with /dev/null and mounts CLAUDE.md read-only after --bind proj proj
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda n: "/usr/bin/bwrap" if n == "bwrap" else None)
    bw_cmd = build_os_sandbox_command(
        "echo ok",
        "bwrap",
        str(ws),
        deny_net=True,
        harden_workspace_carveouts=True,
        profile="strict",
    )
    assert bw_cmd is not None
    assert "--ro-bind /dev/null" in bw_cmd
    assert bw_cmd.index("CLAUDE.md") > bw_cmd.index(f"--bind")

    tok = mint_root_capability(
        b"s" * 32,
        subject="agent",
        caveat=CapabilityCaveat(allowed_tools=("execute_shell",), allow_shell=True),
    )
    cap_res = build_capability_sandbox_command(
        "echo ok", tok, sandbox_mode="bwrap", project_dir=str(ws), profile="strict"
    )
    assert cap_res["allowed"] is True and "--ro-bind /dev/null" in cap_res["command"]

    sa, sb = socket.socketpair()
    try:
        peer_ok = verify_uds_peer_credentials(sa, require_unix_peercred=False)
        assert peer_ok["ok"] is True
        peer_strict = verify_uds_peer_credentials(sa, require_unix_peercred=True)
        if not peer_strict["checked"]:
            assert peer_strict["ok"] is False
    finally:
        sa.close()
        sb.close()


def test_v047_physical_cap_thermal_bus_dexterous_and_fleet_cbf() -> None:
    cal = evaluate_dexterous_thermal_and_fleet_calibration()
    assert cal["ok"] is True and cal["fnr"] == 0.0 and cal["fpr"] == 0.0

    # D2 Option A: balance leg preserves full torque under DC-bus sag while arm scales down
    cap = PhysicalCapabilityThermalBusSupervisor()
    leg = cap.step_joint(
        joint_index=0, allowed_joint_mask=0xFF, lease_remaining_ms=500,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=True,
    )
    arm = cap.step_joint(
        joint_index=4, allowed_joint_mask=0xFF, lease_remaining_ms=500,
        e_max_j=5.0, f_max_n=80.0, bus_voltage_v=39.0,
        total_power_budget_w=400.0, balance_power_req_w=300.0, manip_power_req_w=200.0,
        is_balance_joint=False,
    )
    assert leg["allow_motion"] and arm["tau_cap_nm"] < leg["tau_cap_nm"]

    # Dexterous hand wrapper & CyberPhysicalControlPipeline integration
    hand = DexterousHandSafetyEnvelope(n_dof=3, f_fragile_max_n=18.0, friction_mu=0.70)
    h_res = hand.evaluate_tactile_slip_and_crush_work(
        fn_n=[10.0, 10.0, 10.0], ft_n=[7.0, 7.0, 7.0],
        indent_m=[0.004, 0.004, 0.004], e_deform_max_j=0.065,
    )
    assert h_res["safe"] is True and h_res["projected_deform_uj"] <= 65_000
    assert 0.0 < h_res["lift_accel_scale"] < 1.0

    pipe = CyberPhysicalControlPipeline(
        session_key32=b"k" * 32,
        physical_cap_thermal_supervisor=cap,
        dexterous_tactile_supervisor=DexterousTactileSlipAndCrushSupervisor(),
    )
    try:
        ev = pipe.evaluate_physical_capability_and_dexterous_step(
            joint_step={
                "joint_index": 4, "allowed_joint_mask": 0xFF, "lease_remaining_ms": 0,
                "e_max_j": 5.0, "f_max_n": 80.0,
            },
            dexterous_step={
                "fn_n": [10.0, 10.0, 10.0], "ft_n": [6.0, 2.0, 2.0],
                "indent_m": [0.001, 0.001, 0.001],
            },
        )
        assert ev["safe_hold"] is True
        assert ev["physical_cap_thermal"]["tau_cap_nm"] == 0.0
    finally:
        pipe.close()

    # D3 Option A via DistributedCBFFilter
    filt = DistributedCBFFilter(min_separation=0.5, u_min=(-2.5, -2.5), u_max=(2.5, 2.5), k1=1.0, k2=1.0)
    tk = filt.evaluate_responsibility_sensitive_pair(
        ego_id=1, neighbor_id=2, clearance_m=2.5, closing_speed_mps=1.2,
        peer_telemetry_age_ms=250, peer_measured_decel_mps2=0.1,
    )
    assert tk["fault_takeover_active"] is True and tk["responsibility_share"] == 1.0
    assert tk["lateral_deflect_mps"] > 0.0


def test_v047_qualification_audits_106_kani_and_zero_dark_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))

    qual = run_closed_loop_robotics_qualification()
    assert qual["ok"] is True and qual["trials_passed"] == 17 and qual["trials_total"] == 17

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(claims["claims"]) == 178

    tos = verify_trust_os_compositional_assurance(sign_bundle=True)
    assert tos["ok"] is True and tos["stages_passed"] == 47 and tos["stages_total"] == 47

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] == 126 and probes["passed"] == 126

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

    new_mods = [
        REPO_ROOT / "aetheris_microbrains" / "core" / "os_capability_boundary_and_toctou_guard.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "dexterous_thermal_and_fleet_cbf_supervisor.py",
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


def test_v047_audit_hardening_5tier_native_cua_witness_and_os_toctou_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aetheris_microbrains.core.cua_visual_and_mcp_sampling_firewall import inspect_cua_visual_action
    from aetheris_microbrains.core.policy_supply_chain_and_sandbox_closure import (
        verify_policy_ir_and_native_enforcement,
    )

    # 1. Five-tier native enforcement attestation
    rep = verify_policy_ir_and_native_enforcement()
    tiers = rep["native_attestation_tiers"]
    assert set(tiers.keys()) == {
        "artifact_present",
        "library_loaded",
        "abi_verified",
        "execution_proven",
        "result_verified",
    }
    if tiers["library_loaded"]:
        assert tiers["abi_verified"] and tiers["execution_proven"] and tiers["result_verified"]
        assert rep["native_enforcement_status"] == "verified"
        assert rep["native_execution_calls"] > 0

    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    rep_off = verify_policy_ir_and_native_enforcement(require_native_enforcement=True)
    assert rep_off["ok"] is False
    assert rep_off["native_enforcement_status"] in {"artifact_only", "not_verified"}
    assert rep_off["native_attestation_tiers"]["execution_proven"] is False
    monkeypatch.delenv("AETHERIS_DISABLE_NATIVE_RT", raising=False)

    # 2. CUA visual witness status & fail-closed independent OS verification
    base_click = {
        "x": 20, "y": 20, "target_bbox": [0, 0, 50, 50],
        "target_z": 1, "target_opacity": 1.0, "active_window_title": "Editor",
    }
    no_wit = inspect_cua_visual_action("mouse_click", base_click)
    assert no_wit["visual_witness_status"] == "missing_visual_witness"
    assert no_wit["visual_witness_verified"] is False

    strict_no_wit = inspect_cua_visual_action(
        "mouse_click", base_click, require_independent_visual_witness=True
    )
    assert strict_no_wit["safe"] is False
    assert strict_no_wit["visual_witness_verified"] is False

    caller_only = {
        **base_click,
        "expected_screenshot_sha256": "a" * 64,
        "current_screenshot_sha256": "a" * 64,
    }
    c_meta = inspect_cua_visual_action("mouse_click", caller_only)
    assert c_meta["visual_witness_status"] == "caller_metadata_only"
    assert c_meta["visual_witness_verified"] is False
    c_strict = inspect_cua_visual_action(
        "mouse_click", caller_only, require_independent_visual_witness=True
    )
    assert c_strict["safe"] is False
    assert c_strict["visual_witness_status"] == "missing_independent_os_witness"

    os_snap_ok = {
        "frame_capture_available": True,
        "actual_frame_sha256": "a" * 64,
        "screen_width": 1920,
        "screen_height": 1080,
        "active_window_title": "Editor - main.py",
    }
    ind_ok = inspect_cua_visual_action(
        "mouse_click", caller_only,
        os_gui_snapshot=os_snap_ok,
        require_independent_visual_witness=True,
    )
    assert ind_ok["safe"] is True
    assert ind_ok["visual_witness_status"] == "independent_os_verified"
    assert ind_ok["visual_witness_verified"] is True

    os_snap_bad_hash = {**os_snap_ok, "actual_frame_sha256": "b" * 64}
    ind_bad = inspect_cua_visual_action(
        "mouse_click", caller_only,
        os_gui_snapshot=os_snap_bad_hash,
        require_independent_visual_witness=True,
    )
    assert ind_bad["safe"] is False and ind_bad["visual_witness_status"] == "failed"

    os_snap_oob = {**os_snap_ok, "screen_width": 10, "screen_height": 10}
    ind_oob = inspect_cua_visual_action(
        "mouse_click", caller_only,
        os_gui_snapshot=os_snap_oob,
        require_independent_visual_witness=True,
    )
    assert ind_oob["safe"] is False and ind_oob["visual_witness_status"] == "failed"

    # 3. OS TOCTOU guarantee tiers & Win32 open-handle confinement
    ws = tmp_path / "toctou_ws"
    ws.mkdir()
    handle = PinnedDirectoryCapabilityHandle(ws)
    meta = handle.atomic_write_bytes_pinned("data.txt", b"confined-ok")
    st = handle.stat_pinned("data.txt")
    assert handle.read_bytes_pinned("data.txt") == b"confined-ok"
    if sys.platform == "win32":
        assert meta["kernel_dir_fd_active"] is False
        assert meta["toctou_guarantee_tier"] == "windows_reparse_checked_narrow_toctou_window"
        assert st["toctou_guarantee_tier"] == "windows_reparse_checked_narrow_toctou_window"
        with pytest.raises(ConfinedPathError):
            PinnedDirectoryCapabilityHandle(ws, require_kernel_dir_fd=True)
    else:
        assert meta["toctou_guarantee_tier"] == "kernel_dir_fd_pinned"
