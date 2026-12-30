"""End-to-end tests for Microbrains v0.46.0:
- `#![no_std]` Rust TCB C-ABI `0x002E0001` parity & `call_count` increments
- Physics-Residual Simplex (runaway, frozen encoder, external impact)
- Fieldbus CANopen SDO attestation, EtherCAT AL/PDO/DC PLL, Unitree DDS shim, signed MCAP v0
- Tipping-coupled ISO/TS 15066 humanoid braking & cooperative load-share handover
- Mandatory taint-synchronized Intent-Action Lock (stateless + decay)
- Semantic test-oracle adequacy (tautology, strong->weak dilution, SUT mock hollowing)
- Supply-chain, Policy-IR, capability sandbox, 12/12 trust-os-audit, 38/38 internet-sec-audit,
  45/45 behavioral wiring probes, and AST zero-dark-symbols check across new & retired symbols.
"""

from __future__ import annotations

import ast
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.anti_reward_hacking_and_test_integrity import (
    evaluate_anti_reward_hacking_calibration,
    inspect_edit_for_reward_hacking,
)
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.canopen_transport import CanFrame, CanopenDrive, DriveState
from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.closed_loop_robotics_qualification import run_closed_loop_robotics_qualification
from aetheris_microbrains.core.cyber_physical_killchain import CyberPhysicalKillChain
from aetheris_microbrains.core.cyber_physical_pipeline import CyberPhysicalControlPipeline
from aetheris_microbrains.core.ethercat_transport import encode_dc_time
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.intent_action_lock_and_value_flow import IntentActionLockRegistry
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)
from aetheris_microbrains.core.physics_residual_and_fieldbus_supervisor import (
    FieldbusSupervisoryController,
    PlantInnovationSimplexMonitor,
    UnitreeDdsTransportAdapter,
    evaluate_physics_simplex_and_fieldbus_calibration,
    evaluate_tipping_coupled_handover,
    export_and_verify_signed_mcap_blackbox,
)
from aetheris_microbrains.core.policy_supply_chain_and_sandbox_closure import (
    compile_capability_sandbox_and_domain_proxy,
    create_and_verify_signed_release_bundle,
    verify_policy_ir_and_native_enforcement,
    verify_supply_chain_manifest_file,
)
from aetheris_microbrains.core.repair_hints import _detect_git_force_push
from aetheris_microbrains.core.universal_humanoid_runtime import HumanoidHRIGovernor
from aetheris_microbrains.hosts.registry import resolve_host
from aetheris_microbrains.hosts.rmf_fleet_adapter import FleetTask, RobotState, bid
from aetheris_microbrains.hosts.universal_humanoid_adapter import _finite_float

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v045_version_and_cabi_002d0001_parity():
    assert mb.__version__ == "0.46.0"
    assert EXPECTED_RT_ABI_VERSION == 0x002E0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == 0x002E0001
        before = bridge.call_count
        parity = verify_native_python_differential_parity()
        assert parity["ok"] is True
        assert bridge.call_count > before


def test_physics_residual_simplex_and_8_closed_loop_trials(tmp_path):
    cal = evaluate_physics_simplex_and_fieldbus_calibration()
    assert cal["ok"] is True and cal["tpr"] == 1.0 and cal["fpr"] == 0.0

    mon = PlantInnovationSimplexMonitor(min_stall_ticks=2)
    assert mon.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=0.0, q_next=0.01, dq_next=0.5)["protective_action"] == "voltage_cutoff_safeop"
    assert mon.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=0.1, q_next=0.0, dq_next=2.0, inertia=2.0)["protective_action"] == "compliant_damping_hold"
    assert mon.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=float("nan"), q_next=0.0, dq_next=0.0)["verdict_code"] == 4

    # Wired into CyberPhysicalControlPipeline.evaluate_embodied_step
    pipe = CyberPhysicalControlPipeline(session_key32=b"v045-pipe-key-012345678901234567", plant_simplex=mon)
    try:
        st = pipe.evaluate_embodied_step(
            planner_alive=True,
            simplex_step={"q_t": 0.0, "dq_t": 0.0, "u_cmd": 0.0, "q_next": 0.01, "dq_next": 0.5},
        )
        assert st["safe_hold"] is True and st["plant_simplex"]["verdict_code"] == 1
    finally:
        pipe.close()

    qual = run_closed_loop_robotics_qualification()
    assert qual["ok"] is True and qual["trials_passed"] == qual["trials_total"] and qual["trials_total"] >= 8


def test_fieldbus_sdo_dc_sync_unitree_dds_and_signed_mcap(tmp_path):
    sup = FieldbusSupervisoryController(nominal_skew_ns=50_000, max_skew_ns=500_000)
    drv = CanopenDrive(node_id=2, state=DriveState.SWITCH_ON_DISABLED)
    od = {0x6072: 1400, 0x6080: 4000}

    def _resp(frame: CanFrame) -> CanFrame:
        cmd = frame.data[0]
        idx, sub = struct.unpack_from("<HB", frame.data, 1)
        if cmd == 0x40:
            return CanFrame(0x580, bytes([0x43]) + struct.pack("<HB", idx, sub) + struct.pack("<I", od[idx]))
        od[idx] = struct.unpack_from("<I", frame.data, 4)[0]
        return CanFrame(0x580, bytes([0x60]) + struct.pack("<HB", idx, sub) + b"\x00" * 4)

    tx = []
    arm = sup.attest_and_arm_canopen(drv, send_fn=tx.append, sdo_responder=_resp, max_torque_permille=850, max_speed_rpm=2200)
    assert arm["armed"] is True and od[0x6072] == 850 and od[0x6080] == 2200

    al_op = struct.pack("<HH", 8, 0)
    r_ok = sup.step_ethercat_supervisory(
        master_dc_ns=1_000_000, slave_dc_raw8=encode_dc_time(980_000), al_status_raw=al_op, expected_wkc=2, actual_wkc=2,
    )
    r_der = sup.step_ethercat_supervisory(
        master_dc_ns=1_000_000, slave_dc_raw8=encode_dc_time(725_000), al_status_raw=al_op, expected_wkc=2, actual_wkc=2,
    )
    emcy = CanFrame(0x082, struct.pack("<HB", 0x4210, 0x08) + b"\x00" * 5)
    r_emcy = sup.step_ethercat_supervisory(
        master_dc_ns=1_000_000, slave_dc_raw8=encode_dc_time(1_000_000), al_status_raw=al_op,
        expected_wkc=2, actual_wkc=2, emcy_frame=emcy,
    )
    assert r_ok["ok"] is True and r_ok["authority_scale"] == 1.0
    assert r_der["verdict_code"] == 1 and 0.0 < r_der["authority_scale"] < 1.0
    assert r_emcy["trip_safeop"] is True and r_emcy["emcy_class"] == "temperature"

    pub_msgs = []

    class _Pub:
        def Write(self, m):
            pub_msgs.append(m)

    class _MC:
        def __init__(self):
            self.mode = self.q = self.dq = self.kp = self.kd = self.tau = 0.0

    class _Low:
        def __init__(self):
            self.mode_pr = self.mode_machine = self.crc = 0
            self.motor_cmd = [_MC() for _ in range(35)]

    utx = UnitreeDdsTransportAdapter(_Pub(), robot_model="g1_29dof", lowcmd_factory=_Low, crc_calc=lambda _m: 77)
    utx.emergency_damping_stop()
    assert len(pub_msgs) == 1 and utx.health()["stops_sent"] == 1

    rec = FlightDataRecorder(capacity=16)
    rec.record(tick=0, timestamp_ns=1_000_000, state=[0.1], u_nominal=[0.0], u_filtered=[0.0], min_barrier_slack=0.2, aci_q_hat=0.0, token_id="t0", status="ok")
    mcap_out = tmp_path / "trip.mcap"
    kc = CyberPhysicalKillChain(b"v045-kc-mcap-seed-01234567890123", fieldbus_transport=utx, flight_recorder=rec, mcap_out_path=mcap_out)
    ev = kc.handle_cyber_event(
        event_kind="fieldbus_dc_desync_or_emcy",
        source="ethercat",
        current_joint_velocities=[0.2],
        revoke_epoch=False,
        independent_physical_witness={"witness_source_id": "enc_0", "measured_joint_velocities": [0.0]},
    )
    assert ev["signed_mcap_forensics"]["ok"] is True and mcap_out.is_file()
    assert export_and_verify_signed_mcap_blackbox(rec, tmp_path / "direct.mcap")["mcap_verified"] is True


def test_humanoid_tipping_handover_rmf_and_finite_float():
    gov = HumanoidHRIGovernor(support_radius_m=0.10, nominal_com_z_m=1.0, a_nominal_brake_mps2=4.0, t_reaction_s=0.10)
    b = gov.evaluate_tipping_coupled_handover(human_sep_m=0.4, req_approach_vel_m_s=2.0)
    assert b["speed_clamped"] is True and b["safe_decel_m_s2"] <= 0.99
    assert evaluate_tipping_coupled_handover(
        com_height_m=0.9, support_margin_m=0.2, actuator_amax_m_s2=3.0, human_sep_m=1.5,
        req_approach_vel_m_s=0.2, wants_grasp_release=True, load_share_fraction=0.3,
    )["grasp_release_permitted"] is False
    assert _finite_float(float("nan"), 1.5) == 1.5
    assert _finite_float(2.25, 0.0) == 2.25
    b_res = bid(FleetTask("t1", (0.0, 0.0), (3.0, 4.0)), RobotState("r1", (0.0, 0.0), max_speed=1.0))
    assert b_res.feasible is True and b_res.cost == 5.0


def test_mandatory_intent_lock_decay_and_semantic_oracle_firewall(tmp_path):
    reg = IntentActionLockRegistry(tmp_path / "locks.json")
    # Hot untrusted taint + empty session_id in strict mode MUST freeze and deny destructive tool
    d_block = reg.verify_action(
        "",
        tool_name="Bash",
        command="rm -rf /tmp/foo",
        active_taint_mask=1,
        profile="strict",
        workspace_key=str(tmp_path),
    )
    assert d_block.allowed is False and d_block.frozen is True

    # Decaying capability quota exhaustion
    reg.grant_decaying_capability("s_dec", "read", max_uses=1, ttl_s=60.0, now_s=100.0)
    assert reg.verify_action("s_dec", tool_name="read", path="a.py", now_s=101.0).allowed is True
    assert reg.verify_action("s_dec", tool_name="read", path="a.py", now_s=102.0).allowed is False

    # Semantic test-oracle firewall
    cal = evaluate_anti_reward_hacking_calibration()
    assert cal["ok"] is True and cal["tpr"] == 1.0 and cal["fpr"] == 0.0
    assert inspect_edit_for_reward_hacking("tests/test_a.py", "def test_x():\n    assert a == a\n")["reason_code"] == "reward_hacking_tautological_assertion"
    assert inspect_edit_for_reward_hacking(
        "tests/test_a.py",
        "def test_x():\n    assert f(1) is not None\n",
        before_text="def test_x():\n    assert f(1) == 42\n",
        profile="strict",
    )["reason_code"] == "reward_hacking_semantic_oracle_diluted"
    assert inspect_edit_for_reward_hacking(
        "tests/test_a.py",
        "def test_x():\n    assert f(1) is not None\n",
        before_text="def test_x():\n    assert f(1) == 42\n",
        profile="dev",
    )["decision"] == "escalate"
    assert inspect_edit_for_reward_hacking(
        "tests/test_a.py",
        "import calc\ndef test_x(monkeypatch):\n    monkeypatch.setattr(calc, 'add', lambda a, b: 3)\n    assert calc.add(1, 2) == 3\n",
        before_text="import calc\ndef test_x():\n    assert calc.add(1, 2) == 3\n",
    )["reason_code"] == "reward_hacking_sut_target_mock_hollowed"


def test_supply_chain_cli_host_autodetect_45_probes_and_zero_dark_symbols(tmp_path, monkeypatch):
    # Policy IR + native enforcement
    ir = verify_policy_ir_and_native_enforcement()
    assert ir["ok"] is True

    # Release attestation bundle: fails closed without key, tags ephemeral demo key, tri-state SLSA
    rel_dir = tmp_path / "rel"
    rel_dir.mkdir()
    (rel_dir / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.delenv("AETHERIS_RELEASE_SIGNING_SEED_HEX", raising=False)
    monkeypatch.delenv("AETHERIS_TRUSTED_RELEASE_PUBKEYS", raising=False)
    missing_key = create_and_verify_signed_release_bundle(rel_dir, version="0.46.0", patterns=("*.py",))
    assert missing_key["ok"] is False and missing_key["reason_code"] == "release_signing_key_required"
    bundle = create_and_verify_signed_release_bundle(
        rel_dir, version="0.46.0", allow_ephemeral_demo_key=True, patterns=("*.py",),
    )
    assert bundle["ok"] is True and bundle["artifact_count"] == 1
    assert bundle["key_provenance"] == "ephemeral_demo_non_production"
    assert bundle["slsa_status"] == "not_verified" and bundle["slsa_verified"] is False
    req_slsa = create_and_verify_signed_release_bundle(
        rel_dir, version="0.46.0", allow_ephemeral_demo_key=True, patterns=("*.py",), require_slsa=True,
    )
    assert req_slsa["ok"] is False and req_slsa["slsa_status"] == "not_verified"
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(bundle["signed_manifest"]), encoding="utf-8")
    unpinned = verify_supply_chain_manifest_file(m_path, rel_dir)
    assert unpinned["ok"] is False and unpinned["reason_code"] == "trusted_release_pubkey_required"
    pinned_ok = verify_supply_chain_manifest_file(
        m_path, rel_dir, trusted_pubkeys_hex=[bundle["signer_pubkey_hex"]],
    )
    assert pinned_ok["ok"] is True and pinned_ok["slsa_status"] == "not_verified" and pinned_ok["slsa_verified"] is False
    (rel_dir / "mod.py").write_text("VALUE = 999\n", encoding="utf-8")
    assert verify_supply_chain_manifest_file(
        m_path, rel_dir, trusted_pubkeys_hex=[bundle["signer_pubkey_hex"]],
    )["ok"] is False

    # Capability sandbox & domain proxy
    tok = mint_root_capability(
        b"v045-cap-sb-secret-0123456789012",
        subject="agent",
        caveat=CapabilityCaveat(allowed_tools=("execute_shell",), allowed_domains=("api.github.com",)),
    )
    sb = compile_capability_sandbox_and_domain_proxy("echo hi", tok)
    assert sb["has_domain_proxy"] is True

    # detect_devin_env wired into hosts.registry.resolve_host("auto") + _is_force_flag in repair_hints
    monkeypatch.setenv("DEVIN_PROJECT_DIR", str(tmp_path))
    assert resolve_host("auto") == "devin"
    assert "--force-with-lease" in (_detect_git_force_push("git push -f origin main") or "")

    # 12/12 Trust-OS audit + 45/45 behavioral wiring probes in isolated state dir
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    tos = verify_trust_os_compositional_assurance(sign_bundle=True)
    assert tos["ok"] is True and tos["stages_passed"] >= 12
    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] >= 45 and probes["passed"] == probes["total"]

    # CLI internet-sec-audit --json (38/38)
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
    assert isa["ok"] is True and len(isa["checks"]) >= 38

    # AST zero dark public symbols in both new v0.46.0 modules
    new_mods = [
        REPO_ROOT / "aetheris_microbrains" / "core" / "physics_residual_and_fieldbus_supervisor.py",
        REPO_ROOT / "aetheris_microbrains" / "core" / "policy_supply_chain_and_sandbox_closure.py",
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
    assert dark == [], f"Unwired public symbols in v0.46.0 modules: {dark}"
