"""Verification tests for Mini-OS 11–15 (CapHandle, mmap SyscallRing, 2PC+Saga, sys_inspect/replay, Boot Manifest, M-8/M-9)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_rust_binary(stem: str) -> Path:
    exe = f"{stem}.exe" if sys.platform == "win32" else stem
    for cand in (
        REPO_ROOT / "rust" / "aetheris-gate" / "target" / "release" / exe,
        REPO_ROOT / "aetheris_microbrains" / "_bin" / exe,
    ):
        if cand.is_file():
            return cand
    pytest.skip(f"Rust binary {stem!r} not built in this environment")


def _wait_for_state(path: Path) -> None:
    for _ in range(60):
        if path.is_file():
            return
        time.sleep(0.05)
    raise AssertionError(f"Kernel state file did not appear: {path}")


def test_minios_11_13_14_kernel_caphandle_2pc_and_replay(tmp_path):
    """Test CapHandle mint/check/revoke, 2PC tx commit & rollback, sys_inspect, and deterministic WAL replay."""
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.minios_runtime import (
        SagaJournal,
        TwoPhaseTransactionCoordinator,
        replay_kernel_wal_deterministic,
    )
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "k11"
    wal_file = k_state / "k11_wal.jsonl"

    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "auth11"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        client = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)

        # Mini-OS 11: CapHandle mint, bitmask check, and revocation
        minted = client.cap_mint_handle("sess-11", 0b0101, ttl_ms=10_000, now_ms=1000)
        assert minted["ok"] is True
        hid = minted["handle_id"]
        assert client.cap_check_handle(hid, 0b0001, now_ms=1500)["authorized"] is True
        assert client.cap_check_handle(hid, 0b0010, now_ms=1500)["reason"] == "insufficient_rights_mask"
        assert client.cap_check_handle(hid, 0b0001, now_ms=20_000)["reason"] == "cap_handle_expired"
        assert client.cap_revoke_handle(hid)["revoked"] is True
        assert client.cap_check_handle(hid, 0b0001, now_ms=1500)["reason"] == "cap_handle_revoked"

        # Mini-OS 13: 2PC atomic commit across VFS + Kernel
        base = tmp_path / "repo"
        base.mkdir()
        (base / "f.py").write_text("x = 1\n", encoding="utf-8")
        vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "vfs")
        m_ok = vfs.mount("s-tx-ok", base, strategy="overlay")
        (m_ok.mount_dir / "f.py").write_text("x = 2\n", encoding="utf-8")

        saga_ok = SagaJournal()
        undone: list[str] = []
        saga_ok.record("notify_external", lambda: undone.append("compensated"))
        coord_ok = TwoPhaseTransactionCoordinator(kernel_client=client, vfs=vfs, session_id="s-tx-ok", saga=saga_ok)
        assert coord_ok.begin()["state"] == "open"
        prep = coord_ok.prepare()
        assert prep["state"] == "prepared"
        cm = coord_ok.commit()
        assert cm["committed"] is True
        assert (base / "f.py").read_text(encoding="utf-8") == "x = 2\n"
        assert undone == []

        # 2PC conflict -> LIFO Saga compensations + kernel tx_rollback
        m_a = vfs.mount("s-a", base, strategy="overlay")
        m_b = vfs.mount("s-b", base, strategy="overlay")
        (m_a.mount_dir / "f.py").write_text("x = 10\n", encoding="utf-8")
        (m_b.mount_dir / "f.py").write_text("x = 20\n", encoding="utf-8")
        assert vfs.commit("s-a")["committed"] is True

        saga_bad = SagaJournal()
        lifo: list[str] = []
        saga_bad.record("step1", lambda: lifo.append("step1"))
        saga_bad.record("step2", lambda: lifo.append("step2"))
        coord_bad = TwoPhaseTransactionCoordinator(kernel_client=client, vfs=vfs, session_id="s-b", saga=saga_bad)
        coord_bad.begin()
        coord_bad.prepare()
        cm_bad = coord_bad.commit(allow_three_way_merge=True)
        assert cm_bad["committed"] is False
        assert lifo == ["step2", "step1"]
        assert cm_bad["rollback"]["kernel"]["state"] == "aborted"

        # Mini-OS 14: /proc sys_inspect + deterministic WAL replay
        insp = client.sys_inspect()
        assert insp["ok"] is True
        assert int(insp["cap_handles_count"]) >= 1
        assert int(insp["transactions_count"]) >= 2

        rep = replay_kernel_wal_deterministic(wal_file)
        assert rep["integrity_ok"] is True
        assert hid in rep["cap_handles"] and rep["cap_handles"][hid]["revoked"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_minios12_shared_syscall_ring_and_minios15_boot_manifest_and_m8_m9(tmp_path, monkeypatch):
    """Test mmap SharedSyscallRing, signed boot manifest, M-8 plugin-block args, and M-9 signed pin default."""
    import time as _time
    from aetheris_microbrains.core.mcp_security import MCPManifestPinner
    from aetheris_microbrains.core.minios_runtime import sign_boot_manifest, verify_boot_manifest
    from aetheris_microbrains.core.syscall_ring_shm import SharedSyscallRing, SyscallFrameRecord
    from aetheris_microbrains.hook import evaluate_hook_payload

    # Mini-OS 12: mmap SyscallRing roundtrip
    shm_path = tmp_path / "syscall.shm"
    with SharedSyscallRing.create_or_open(shm_path, n_slots=4) as ring:
        fr = SyscallFrameRecord(op=42, flags=1, sched_class=0, session_hash=0xCAFE, arg0=10, arg1=20, result=-1, seq_tag=7)
        seq = ring.write_frame(1, fr)
        assert (seq & 1) == 0
        read_res = ring.read_frame(1)
        assert read_res is not None
        rseq, decoded = read_res
        assert rseq == seq and decoded == fr

    # Mini-OS 15: Boot manifest signing & CLI verification
    bm = sign_boot_manifest(policy={"profile": "strict"}, domain_config={"onchain": {}}, root_secret="boot-sec")
    assert verify_boot_manifest(bm, "boot-sec")["ok"] is True
    bm["policy"]["profile"] = "dev"
    assert verify_boot_manifest(bm, "boot-sec")["ok"] is False

    # M-8: Plugin-block hosts (opencode) receive domain-clamped arguments in hookSpecificOutput["args"]
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    now_s = _time.time()
    m8_res = evaluate_hook_payload(
        {
            "tool_name": "reefer_setpoint",
            "tool_input": {"setpoint_temp_c": 15.0, "observed_at_s": now_s},
            "session_id": "m8-test",
            "domain_mode": "auto",
        },
        host="opencode",
        profile="dev",
        hypervisor=True,
        log_decisions=False,
    )
    assert m8_res["decision"] == "allow"
    assert m8_res["hookSpecificOutput"]["args"]["setpoint_temp_c"] == 8.0

    # M-9: Unsigned pin files rejected by default unless AETHERIS_ALLOW_UNSIGNED_PINS=1
    pin_file = tmp_path / "unsigned_pins.json"
    pin_file.write_text(json.dumps({"srv": {"tool_hashes": {"a": "deadbeef"}}}), encoding="utf-8")
    monkeypatch.delenv("AETHERIS_ALLOW_UNSIGNED_PINS", raising=False)
    pinner_strict = MCPManifestPinner(pin_path=pin_file)
    assert pinner_strict._load() == {}
    assert pinner_strict.corrupted is True
    monkeypatch.setenv("AETHERIS_ALLOW_UNSIGNED_PINS", "1")
    pinner_legacy = MCPManifestPinner(pin_path=pin_file)
    loaded = pinner_legacy._load()
    assert "srv" in loaded
    assert pinner_legacy.corrupted is False

    # CLI kernel-replay smoke
    cli = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "kernel-replay" in cli.stdout and "boot-manifest-verify" in cli.stdout
