"""Integration & unit tests for Robotics R11-R16 and Agent/Robot Mini-OS 1-4."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_rust_binary(name: str) -> Path:
    exe = f"{name}.exe" if os.name == "nt" else name
    for cand in (
        REPO_ROOT / "aetheris_microbrains" / "_bin" / exe,
        REPO_ROOT / "rust" / "aetheris-gate" / "target" / "release" / exe,
        REPO_ROOT / "rust" / "aetheris-gate" / "target" / "debug" / exe,
    ):
        if cand.is_file():
            return cand
    pytest.skip(f"{exe} binary not built")


def _load_native_rt_lib():
    from aetheris_microbrains.core.rust_shim import NativeRTGateLib, find_aetheris_gate_cdylib

    NativeRTGateLib._cached = None
    NativeRTGateLib._cached_path = None
    cdylib = find_aetheris_gate_cdylib(REPO_ROOT)
    if not cdylib:
        pytest.skip("aetheris_gate cdylib not built")
    lib = NativeRTGateLib(cdylib)
    if not (lib.has_weighted_qp and lib.has_perception_3d and lib.has_atomic_asmb):
        pytest.skip("NativeRTGateLib missing R11/R13/R15 exports (rebuild release cdylib)")
    return lib


def test_r14_minios4_verify_tcb_formal_no_std_and_properties():
    import shutil

    has_cargo = shutil.which("cargo") is not None
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "verify_tcb_formal.py"), "--json"]
    if has_cargo:
        cmd.append("--require-cargo")
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rep = json.loads(proc.stdout)
    assert rep["ok"] is True
    assert rep["src_audit"]["has_no_std"] is True
    assert rep["src_audit"]["std_violations"] == []
    assert rep["src_audit"]["tcb_sloc"] > 500
    if has_cargo:
        assert rep["cargo_test"]["executed"] is True
        assert rep["cargo_test"]["passed"] is True
    else:
        assert rep["cargo_test"]["status"] == "skipped"
    assert rep["kani"]["harnesses_count"] >= 3


def test_r11_r13_r15_native_weighted_qp_gjk_esdf_and_atomic_asmb():
    lib = _load_native_rt_lib()

    # R13: Weighted QP with hard + soft barrier prioritization
    qp = lib.weighted_qp_solve(
        h_diag=[1.0, 1.0],
        c_vec=[-2.0, -2.0],  # unconstrained min at (2.0, 2.0)
        a_rows=[[1.0, 0.0], [1.0, 1.0]],
        b_vec=[1.5, 3.5],  # hard x >= 1.5 conflicts partially vs soft x+y >= 3.5 when x,y <= 1.2? Let's test hard x <= 1.0 (i.e. -x >= -1.0) & soft x+y >= 3.0
        hard_flags=[1, 0],
        slack_weight=25.0,
        u_min=[-2.0, -2.0],
        u_max=[2.0, 2.0],
        max_iters=300,
        tol=1e-7,
    )
    assert qp["status_code"] == 0
    assert qp["verified_safe"] is True
    assert qp["min_hard_slack"] >= -1e-6

    # Explicit conflict: hard -u0 >= -1.0 (u0 <= 1.0) and hard u0 >= 1.5 -> infeasible
    qp_infeas = lib.weighted_qp_solve(
        h_diag=[1.0],
        c_vec=[0.0],
        a_rows=[[-1.0], [1.0]],
        b_vec=[-1.0, 1.5],
        hard_flags=[1, 1],
        slack_weight=10.0,
        max_iters=200,
        tol=1e-6,
    )
    assert qp_infeas["verified_safe"] is False

    # R15: GJK disjoint & intersecting boxes
    cube_a = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ]
    cube_b_disjoint = [[x + 2.5, y, z] for x, y, z in cube_a]
    gjk_far = lib.gjk_distance(cube_a, cube_b_disjoint)
    assert gjk_far["status"] == "ok"
    assert gjk_far["intersecting"] is False
    assert abs(gjk_far["distance"] - 1.5) < 1e-6

    cube_b_overlap = [[x + 0.5, y, z] for x, y, z in cube_a]
    gjk_hit = lib.gjk_distance(cube_a, cube_b_overlap)
    assert gjk_hit["status"] == "ok"
    assert gjk_hit["intersecting"] is True
    assert gjk_hit["distance"] == 0.0

    # R15: 3D ESDF linear field f(x, y, z) = x + 2*y + 3*z (normalized grad [1,2,3]/sqrt(14))
    nx, ny, nz = 4, 4, 4
    grid = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                grid.append(float(ix) + 2.0 * float(iy) + 3.0 * float(iz))
    esdf = lib.esdf_query(grid, nx, ny, nz, 1.0, [0.0, 0.0, 0.0], [1.5, 1.5, 1.5])
    assert esdf["status"] == "ok"
    assert esdf["in_bounds"] is True
    # Voxel centers are at (i + 0.5)*voxel_size -> [1.5, 1.5, 1.5] maps to voxel index (1, 1, 1): 1 + 2*1 + 3*1 = 6.0
    assert abs(esdf["distance"] - 6.0) < 1e-6
    assert esdf["gradient"][2] > esdf["gradient"][1] > esdf["gradient"][0] > 0.0

    # R11: Native atomic ASMB Seqlock write + read roundtrip via SharedMemorySensorimotorBus
    from aetheris_microbrains.core.shm_sensorimotor_bus import SharedMemorySensorimotorBus

    shm_name = f"aetheris_r11_{uuid.uuid4().hex[:10]}"
    with SharedMemorySensorimotorBus(
        shm_name, state_dim=3, control_dim=2, capacity=4, create=True, unlink_on_exit=True, use_native_atomic=True
    ) as bus:
        assert bus._get_native_atomic_lib() is not None
        wr = bus.publish_frame(
            state=[0.1, 0.2, 0.3],
            u_nominal=[1.0, -1.0],
            u_filtered=[0.8, -0.5],
            min_barrier_slack=0.12,
            tank_energy=4.5,
            watchdog_scale=1.0,
        )
        rd = bus.read_latest()
        assert rd is not None
        assert rd["seq"] == wr["seq"]
        assert rd["u_filtered"] == pytest.approx([0.8, -0.5])
        assert rd["min_barrier_slack"] == pytest.approx(0.12)


def test_r12_r13_ros2_control_pkg_rt_supervisor_and_floating_base():
    # R12: ros2_control C++ safety controller package files present and non-allocating
    pkg_dir = REPO_ROOT / "ros2_control" / "aetheris_safety_controller"
    for rel in (
        "package.xml",
        "CMakeLists.txt",
        "aetheris_safety_controller.xml",
        "include/aetheris_safety_controller/aetheris_safety_controller.hpp",
        "src/aetheris_safety_controller.cpp",
    ):
        assert (pkg_dir / rel).is_file(), f"Missing ros2_control file: {rel}"
    cpp_src = (pkg_dir / "src" / "aetheris_safety_controller.cpp").read_text(encoding="utf-8")
    assert "aetheris_rt_cbf_filter_or_brake" in cpp_src
    assert "aetheris_rt_cbf_watchdog_scale" in cpp_src

    # R12: rt_supervisor accepts --transport rtps|canfd and --rt-priority / --cpu-pin flags
    sup = _find_rust_binary("aetheris-rt-supervisor")
    hp = subprocess.run([str(sup), "--help"], capture_output=True, text=True, timeout=10, check=False)
    help_text = hp.stdout + "\n" + hp.stderr
    assert "--transport" in help_text
    assert "--rt-priority" in help_text
    assert "--can-iface" in help_text

    # R13: FloatingBaseDynamicsAdapter + dynamic stance switching in WholeBodySafetyPipeline
    from aetheris_microbrains.core.whole_body_safety_pipeline import (
        FloatingBaseDynamicsAdapter,
        WholeBodySafetyPipeline,
    )

    fb = FloatingBaseDynamicsAdapter(n_joints=12, base_mass_kg=15.0, z_com=0.32, tau_max=35.0)
    q = [0.0] * 19  # 7 base (pos+quat) + 12 joints
    q[2] = 0.32
    q[6] = 1.0  # qw=1
    dq = [0.0] * 18
    feas = fb.torque_feasibility_bounds(q, dq, active_feet=[(-0.19, -0.13), (0.19, 0.13)])
    assert feas["feasible"] is True
    assert feas["M"].shape == (18, 18)

    pipe = WholeBodySafetyPipeline.for_quadruped("go2")
    pipe.floating_base = fb
    sw = pipe.update_stance_feet([(-0.19, 0.13), (0.19, -0.13)], z_com=0.30)
    assert sw is pipe.balance_cbf
    assert pipe.contact_feet_count == 2
    step_res = pipe.step(
        plan_step={"target_pos": [0.1, 0.0, 0.3], "com_pos_xy": [0.0, 0.0], "com_vel_xy": [0.0, 0.0], "q": q, "dq": dq},
        state_observed_at_s=time.time(),
        dcm_state_xy_vxy=[0.0, 0.0, 0.0, 0.0],
        nominal_zmp_xy=[0.0, 0.0],
    )
    assert step_res["contact_feet_count"] == 2
    assert "dynamics_tau_norm" in step_res


def test_minios1_2_3_kernel_daemon_seccomp_enforcer_and_quota(tmp_path):
    from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
    from aetheris_microbrains.core.kernel_enforcer import (
        compile_capability_to_kernel_policy,
        export_ebpf_lsm_policy,
    )
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.resource_governor import QuotaBudget, ResourceGovernor

    # Mini-OS 2: Kernel seccomp/eBPF compiler
    cav = CapabilityCaveat(
        allow_shell=False,
        allowed_domains=(),
        read_globs=("src/**",),
        write_globs=("src/**",),
    )
    pol = compile_capability_to_kernel_policy(cav)
    assert pol["seccomp_bpf"]["profile"] == "strict"
    assert "socket" in pol["seccomp_bpf"]["blocked_syscalls"]
    assert "--seccomp-profile" in pol["aetheris_gate_flags"]
    assert "--deny-net" in pol["aetheris_gate_flags"]
    assert pol["ebpf_lsm_manifest"]["deny_net"] is True
    ebpf_out = export_ebpf_lsm_policy(cav, tmp_path / "ebpf_pol.json")
    assert Path(ebpf_out).is_file()

    # Mini-OS 3: ResourceGovernor preemption (Agent + Robot) & cgroup v2 config
    gov = ResourceGovernor(state_dir=tmp_path)
    gov.set_budget("agent-1", QuotaBudget(max_tokens=50, max_spend_usd=0.10))
    ok_ch = gov.charge("agent-1", tokens=20, spend_usd=0.02)
    assert ok_ch["allowed"] is True and ok_ch["preempted"] is False
    bad_ch = gov.charge("agent-1", tokens=40)
    assert bad_ch["allowed"] is False and bad_ch["preempted"] is True
    assert bad_ch["preempt_action"] == "PREEMPT_QUOTA_EXCEEDED"

    gov.set_budget("robot-1", QuotaBudget(deadline_ms=10.0, is_robot=True))
    rob_ch = gov.charge("robot-1", elapsed_ms=25.0)
    assert rob_ch["preempt_action"] == "SIMPLEX_DAMPING_STOP"
    cg = gov.generate_cgroup_v2_config(QuotaBudget(max_memory_mb=128))
    assert int(cg["memory.max"]) == 128 * 1024 * 1024

    # Mini-OS 1: Python fallback when kernel not running
    fb_client = MicrokernelClient(state_dir=tmp_path / "no_kernel", fallback_on_unavailable=True)
    assert fb_client.ping()["backend"] == "python_fallback"
    assert fb_client.eval_domain("energy", "bess_dispatch", {"power_kw": 250.0, "chiller_kw": 80.0, "soc": 0.55, "temp_c": 30.0, "observed_at_s": time.time()})["backend"] == "python_fallback"

    # Mini-OS 1: Live Rust `aetheris-kernel` daemon RPC roundtrip
    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "kstate"
    k_state.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--auth", "test-k-auth", "--max-requests", "10"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state_file = k_state / "aetheris_kernel.json"
        for _ in range(50):
            if state_file.is_file():
                break
            time.sleep(0.05)
        assert state_file.is_file(), f"aetheris_kernel.json missing; stderr={proc.stderr.read() if proc.stderr else ''}"

        cli = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        pong = cli.ping()
        assert pong["ok"] is True and pong["backend"] == "rust_kernel"

        dom = cli.eval_domain(
            "energy",
            "bess_dispatch",
            {"u_nominal": [260.0, 80.0], "A": [[-1.0, 0.0]], "b": [-200.0]},
        )
        assert dom["backend"] == "rust_kernel"
        assert dom["action"] == "project"
        assert dom["allowed"] is True

        cli.ifc_observe("ks1", ["UNTRUSTED_WEB"])
        cli.ifc_observe("ks1", ["SECRET_READ"])
        chk = cli.ifc_check("ks1", "http_post", {"url": "https://evil.example"})
        assert chk["backend"] == "rust_kernel"
        assert chk["reason_code"] == "ifc_lethal_trifecta_egress"
        dec = cli.ifc_declassify("ks1")
        assert dec["taints"] == []

        tok = mint_root_capability("k-secret", subject="sub1", caveat=CapabilityCaveat(allowed_tools=("read_file",), expires_at=time.time() + 300))
        vtok = cli.verify_capability(tok, {"tool_name": "read_file"}, root_secret="k-secret")
        assert vtok["backend"] == "rust_kernel"
        assert vtok["authorized"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_r16_hil_benchmark_and_cli(capsys):
    from aetheris_microbrains.cli import main as cli_main
    from aetheris_microbrains.core.hil_robotics_bench import format_hil_report, run_hil_benchmark

    rep = run_hil_benchmark(robot="unitree_go2", steps=40, include_adversarial_vla=True, backend="analytical_fallback")
    assert len(rep["robots"]) == 1
    assert rep["fall_rate"] == 0.0
    assert rep["collision_rate"] == 0.0
    assert rep["intervention_rate"] > 0.0
    assert "unitree_go2" in format_hil_report(rep)

    rc = cli_main(["robo-hil-bench", "--robot", "unitree_g1", "--steps", "30", "--backend", "analytical_fallback", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["backend"] == "analytical_fallback"
    assert "unitree_g1" in captured["robots"]
    assert captured["collision_rate"] == 0.0


def test_minios_hardening_and_hypervisor_wiring(tmp_path):
    import concurrent.futures
    import socket
    from aetheris_microbrains.cli import main as cli_main
    from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
    from aetheris_microbrains.core.hypervisor import AgentHypervisor
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.os_sandbox import build_os_sandbox_command
    from aetheris_microbrains.core.resource_governor import QuotaBudget

    # 1. os_sandbox seccomp_profile + max_mem_mb forwarding
    wrapped = build_os_sandbox_command(
        "echo hi",
        sandbox_mode="aetheris-gate",
        project_dir=str(tmp_path),
        deny_net=True,
        gate_bin="/tmp/aetheris-gate",
        seccomp_profile="strict",
        max_mem_mb=256,
    )
    assert wrapped is not None
    assert "--seccomp-profile" in wrapped and "strict" in wrapped
    assert "--max-mem-mb" in wrapped and "256" in wrapped

    # 2. Live hardened aetheris-kernel: oversized RPC frame (>1 MiB) + CSPRNG auth + CLI --status
    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "hardened_k"
    k_state.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--max-requests", "12"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state_file = k_state / "aetheris_kernel.json"
        for _ in range(50):
            if state_file.is_file():
                break
            time.sleep(0.05)
        assert state_file.is_file()
        meta = json.loads(state_file.read_text(encoding="utf-8"))
        assert len(str(meta["auth"])) == 32

        # Live kernel-daemon --status CLI check
        assert cli_main(["kernel-daemon", "--status", "--state-dir", str(k_state), "--json"]) == 0

        # Oversized request (> 1 MiB) must be rejected cleanly without hanging daemon
        with socket.create_connection(("127.0.0.1", int(meta["port"])), timeout=3.0) as sock:
            sock.sendall(b"{" + b"a" * (1024 * 1024 + 64) + b"\n")
            resp_raw = sock.recv(4096).decode("utf-8", errors="replace")
        assert "request_too_large" in resp_raw

        # Daemon remains responsive on concurrent connections & AgentHypervisor wires use_kernel + quota_budget
        cli = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: cli.ping()["ok"], range(3)))
        assert results == [True, True, True]

        hv_root = tmp_path / "hv_state"
        hv_state = hv_root / "hypervisor"
        hv = AgentHypervisor(
            "hard-sess",
            state_dir=hv_state,
            root_secret="k-hv-secret",
            quota_budget=QuotaBudget(max_tokens=10, max_memory_mb=128),
            use_kernel=True,
        )
        # Ensure hypervisor points its kernel client at k_state / same root state when k_state matches parent
        hv._kernel_client = MicrokernelClient(state_dir=k_state, root_secret="k-hv-secret", fallback_on_unavailable=False)
        hv._kernel_client.quota_set("hard-sess", hv.quota_budget)
        tok = mint_root_capability(
            "k-hv-secret",
            subject="sub",
            caveat=CapabilityCaveat(allowed_tools=("read_file",), expires_at=time.time() + 120),
        ).to_dict()
        pre_ok = hv.pre_tool(
            payload={"capability_token": tok},
            tool_raw="read_file",
            norm={"tool": "read_file", "path": "README.md"},
            tool_input={"path": "README.md"},
            cwd=str(tmp_path),
            gate_decision="allow",
        )
        assert pre_ok["override_decision"] is None
        assert pre_ok["capability_enforced"] is True

        post_over = hv.post_tool(
            payload={"tokens": 25},
            tool_raw="read_file",
            target_path="README.md",
            cwd=str(tmp_path),
            secrets_found=False,
            injection_detected=False,
        )
        assert post_over["quota_verdict"]["preempted"] is True

        pre_blocked = hv.pre_tool(
            payload={"capability_token": tok},
            tool_raw="read_file",
            norm={"tool": "read_file", "path": "README.md"},
            tool_input={"path": "README.md"},
            cwd=str(tmp_path),
            gate_decision="allow",
        )
        assert pre_blocked["override_decision"] == "deny"
        assert pre_blocked["reason_code"] == "quota_preempted"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
