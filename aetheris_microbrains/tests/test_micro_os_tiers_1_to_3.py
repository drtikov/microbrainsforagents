"""End-to-end tests for Micro-OS Tier 1-3 upgrades (VFS merge, kernel confinement, egress proxy, IPC channels, checkpoints, devfs)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

import pytest


def _find_kernel_binary() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    exe = "aetheris-kernel.exe" if sys.platform == "win32" else "aetheris-kernel"
    for cand in (
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / exe,
        repo_root / "rust" / "aetheris-gate" / "target" / "debug" / exe,
        repo_root / "aetheris_microbrains" / "_bin" / exe,
    ):
        if cand.is_file():
            return cand
    pytest.skip("aetheris-kernel binary not built in this environment")


def _wait_for_state(path: Path) -> None:
    for _ in range(60):
        if path.is_file():
            return
        time.sleep(0.05)
    raise AssertionError(f"Kernel state file did not appear: {path}")


def test_workspace_vfs_three_way_merge_conflicts_and_merkle_sandbox(tmp_path):
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "mod.py"
    src.write_text(
        "def alpha():\n    return 1\n\ndef keep():\n    return 0\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "mounts")
    m1 = vfs.mount("s-merge", repo, strategy="overlay")
    m_hash = vfs.snapshot_merkle_root("s-merge")
    assert len(m_hash) == 64

    sb_args = vfs.build_confined_sandbox_args("s-merge", deny_net=True, max_mem_mb=256, max_cpu_pct=50)
    assert "--rw" in sb_args and str(m1.mount_dir) in sb_args
    assert "--strip-secrets" in sb_args and "--deny-net" in sb_args

    # Disjoint edits: base_dir edits beta(), mount edits alpha().
    src.write_text(
        "def alpha():\n    return 1\n\ndef keep():\n    return 0\n\ndef beta():\n    return 200\n",
        encoding="utf-8",
    )
    (m1.mount_dir / "mod.py").write_text(
        "def alpha():\n    return 100\n\ndef keep():\n    return 0\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )

    res_ok = vfs.commit("s-merge", allow_three_way_merge=True)
    assert res_ok["committed"] is True
    assert "mod.py" in res_ok["merged_files"]
    merged = src.read_text(encoding="utf-8")
    assert "return 100" in merged and "return 200" in merged

    # Overlapping edits must fail closed with base_conflict.
    m2 = vfs.mount("s-conflict", repo, strategy="overlay")
    src.write_text("def alpha():\n    return 999\n", encoding="utf-8")
    (m2.mount_dir / "mod.py").write_text("def alpha():\n    return 888\n", encoding="utf-8")
    res_bad = vfs.commit("s-conflict", allow_three_way_merge=True)
    assert res_bad["committed"] is False
    assert res_bad["reason"] == "base_conflict"
    assert "return 999" in src.read_text(encoding="utf-8")


def test_live_kernel_tier_1_to_3_primitives(tmp_path):
    from aetheris_microbrains.core.capability_tokens import (
        CapabilityCaveat,
        attenuate_capability,
        mint_root_capability,
    )
    from aetheris_microbrains.core.hypervisor import AgentHypervisor
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient

    kbin = _find_kernel_binary()
    k_state = tmp_path / "k_tiers"
    wal_file = k_state / "tiers_wal.jsonl"
    mount_dir = tmp_path / "vfs_session_a"
    mount_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "tier-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        client = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False, timeout_s=2.0)

        # 1. VFS mount confinement + capability-gated proc_spawn + stdio capture + telemetry reap
        assert client.vfs_register_mount("sess-a", str(mount_dir))["ok"] is True
        root_tok = mint_root_capability("env-secret", subject="agent-a")
        good_tok = attenuate_capability(
            root_tok,
            CapabilityCaveat(allowed_tools=["proc_spawn"], allow_shell=True, subagent_id="sess-a"),
        ).to_dict()
        # Note: kernel verifies against env/default_root_secret, test token structure enforcement
        bad_tok = dict(good_tok)
        bad_tok["signature"] = "0" * 64
        deny_spawn = client.proc_spawn(
            "sess-a",
            sys.executable,
            ["-c", "print('should not run')"],
            capability_token=bad_tok,
            sandbox=True,
        )
        assert deny_spawn["ok"] is False

        escape_spawn = client.proc_spawn(
            "sess-a",
            sys.executable,
            ["-c", "print('escape')"],
            cwd=str(outside_dir),
            sandbox=True,
        )
        assert escape_spawn["ok"] is False
        assert escape_spawn["reason"] == "vfs_confinement_violation"

        ok_spawn = client.proc_spawn(
            "sess-a",
            sys.executable,
            ["-c", "import os; print(os.getcwd()); print(os.environ.get('OPENAI_API_KEY', 'STRIPPED'))"],
            sandbox=True,
            strip_secrets=True,
            capture_stdio=True,
            max_mem_mb=256,
        )
        assert ok_spawn["ok"] is True and ok_spawn["sandboxed"] is True
        stdio = client.proc_read_stdio(ok_spawn["proc_id"], wait_exit=True, wait_ms=2000)
        assert "STRIPPED" in stdio["stdout"]
        assert str(mount_dir.resolve()) in stdio["stdout"]

        # Quota telemetry reap preempts a long-running child when quota is exceeded
        client.quota_set("sess-reap", {"max_memory_mb": 1024.0, "deadline_ms": 1.0})
        long_spawn = client.proc_spawn(
            "sess-reap",
            sys.executable,
            ["-c", "import time; time.sleep(5)"],
            sandbox=True,
        )
        assert long_spawn["ok"] is True
        time.sleep(0.05)
        reap = client.proc_reap_telemetry()
        assert long_spawn["proc_id"] in reap["preempted_procs"]

        # 2. AEAD secret registration + phantom $SECRET header substitution + WAL compaction
        client.secret_register("PARTNER_KEY", "sk-partner-99999", allowed_domains=["api.partner.example"], allowed_sessions=["sess-a"])
        wal_txt = wal_file.read_text(encoding="utf-8")
        assert '"aead":true' in wal_txt
        assert "sk-partner-99999" not in wal_txt

        hv = AgentHypervisor(session_id="sess-a", state_dir=k_state / "hv", use_kernel=True)
        res_hdr = hv.secret_resolve_headers(
            "https://api.partner.example/v1/items",
            {"Authorization": "Bearer $SECRET:PARTNER_KEY"},
            taint_on_egress=False,
        )
        assert res_hdr["allowed"] is True
        assert res_hdr["headers"]["Authorization"] == "Bearer sk-partner-99999"

        bad_ssrf = client.egress_check("sess-a", "https://localhost:8443/steal", resolve_dns=True)
        assert bad_ssrf["allowed"] is False

        cmp = client.wal_compact()
        assert cmp["ok"] is True and Path(cmp["checkpoint_path"]).is_file()

        # 3. Speculative session checkpoint -> branch -> restore
        ckpt = hv.checkpoint_session(vfs_root_hash="rootmerkle123")
        assert ckpt["ok"] is True
        branch = hv.branch_session(ckpt["checkpoint_id"], "sess-branch-1")
        assert branch["ok"] is True and branch["vfs_root_hash"] == "rootmerkle123"
        rest = hv.restore_session(ckpt["checkpoint_id"])
        assert rest["ok"] is True

        # 4. Typed IPC channel + taint propagation
        client.ifc_observe("chan-tx", ["UNTRUSTED_WEB"])
        assert client.chan_create("telemetry", topic="obs", allowed_senders=["chan-tx"], allowed_receivers=["chan-rx"])["ok"] is True
        assert client.chan_send("telemetry", "chan-tx", {"reading": 42})["ok"] is True
        denied_rx = client.chan_recv("telemetry", "intruder")
        assert denied_rx["ok"] is False and denied_rx["reason"] == "channel_receiver_denied"
        ok_rx = client.chan_recv("telemetry", "chan-rx")
        assert ok_rx["ok"] is True and "UNTRUSTED_WEB" in ok_rx["taints"]

        # 5. Multi-criticality scheduler
        client.sched_set_class("rt-ctrl", "rt0", rt_pressure_pct=85, rt0_active=1)
        client.sched_set_class("bg-eval", "batch2", rt_pressure_pct=85, rt0_active=1)
        assert client.sched_admit("rt-ctrl")["admitted"] is True
        assert client.sched_admit("bg-eval")["admitted"] is False

        # 6. Kernel devfs exclusive lease + priority preemption + E-Stop + revocation
        hv_plan = AgentHypervisor(session_id="planner-sub", state_dir=k_state / "hv", use_kernel=True)
        hv_tele = AgentHypervisor(session_id="teleop-1", state_dir=k_state / "hv", use_kernel=True)
        dev = "/dev/actuator/go2"
        assert hv_plan.acquire_device_lease(dev, role="subagent", now_ms=100, ttl_ms=300)["granted"] is True
        assert hv_plan.write_device(dev, now_ms=120)["allowed"] is True
        assert hv_tele.acquire_device_lease(dev, role="teleop_shield", now_ms=130, ttl_ms=300)["status"] == "preempted_previous"
        assert hv_plan.write_device(dev, now_ms=135)["allowed"] is False
        assert hv_tele.write_device(dev, now_ms=135)["allowed"] is True
        assert hv_tele.trigger_device_estop(dev)["estop_latched"] is True
        assert hv_tele.write_device(dev, now_ms=140)["allowed"] is False
    finally:
        proc.terminate()
        proc.wait(timeout=5)
