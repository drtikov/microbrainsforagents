"""Comprehensive verification tests for Mini-OS 5 through Mini-OS 10."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time


def _find_rust_binary(stem: str) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    exe = f"{stem}.exe" if sys.platform == "win32" else stem
    for cand in (
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / exe,
        repo_root / "aetheris_microbrains" / "_bin" / exe,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Rust binary {stem!r} not found")


def _wait_for_state(path: Path) -> None:
    for _ in range(60):
        if path.is_file():
            return
        time.sleep(0.05)
    raise AssertionError(f"Kernel state file did not appear: {path}")


def test_minios5_wal_persistence_and_autospawn(tmp_path):
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient

    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "wal_k"
    wal_file = k_state / "kernel_wal.jsonl"

    # 1. Start kernel #1, write taint + quota + revocation, then stop cleanly.
    p1 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "wal-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c1 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        c1.ifc_observe("persist-s1", ["UNTRUSTED_WEB"])
        c1.quota_set("persist-s1", {"max_tokens": 100})
        c1.quota_charge("persist-s1", tokens=70)
        c1.revoke_capability("revoked-tok-1")
        wstat = c1.wal_status()
        assert wstat["enabled"] is True
        assert int(wstat["entries"]) >= 4
    finally:
        p1.terminate()
        p1.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # 2. Restart kernel #2 on same WAL -> revoked token, taints, and quota spend MUST survive restart.
    p2 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "wal-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c2 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w2 = c2.wal_status()
        assert int(w2["entries"]) >= 4
        # 70 already spent + 40 = 110 > 100 -> preempted!
        qv = c2.quota_charge("persist-s1", tokens=40)
        assert qv["preempted"] is True
        # Revoked token stays revoked after restart!
        rv = c2.verify_capability({"token_id": "revoked-tok-1", "caveats": []}, "read_file", root_secret="s")
        assert rv["authorized"] is False
        assert rv["reason"] == "token_revoked"
        # Existing UNTRUSTED_WEB + new SECRET_READ -> lethal trifecta
        c2.ifc_observe("persist-s1", ["SECRET_READ"])
        chk = c2.ifc_check("persist-s1", "http_post", {"url": "https://example.com"})
        assert chk["reason_code"] == "ifc_lethal_trifecta_egress"
    finally:
        p2.terminate()
        p2.wait(timeout=5)

    # 3. auto_spawn=True starts aetheris-kernel automatically when state file is absent
    auto_dir = tmp_path / "autospawn_k"
    c_auto = MicrokernelClient(state_dir=auto_dir, fallback_on_unavailable=False, auto_spawn=True)
    try:
        pong = c_auto.ping()
        assert pong["ok"] is True and pong["backend"] == "rust_kernel"
    finally:
        if c_auto._spawned_proc is not None:
            c_auto._spawned_proc.terminate()
            c_auto._spawned_proc.wait(timeout=5)


def test_minios6_7_8_proc_preempt_hierarchy_ipc_secret_egress_and_sandbox(tmp_path):
    from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, attenuate_capability, mint_root_capability
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.os_sandbox import build_os_sandbox_command
    from aetheris_microbrains.core.resource_governor import QuotaBudget, ResourceGovernor
    from aetheris_microbrains.mcp_proxy import StdioMCPDownstreamClient

    # Mini-OS 6 + 8 sandbox flags & MCP downstream wrapping
    wrapped = build_os_sandbox_command(
        "echo ok",
        sandbox_mode="aetheris-gate",
        project_dir=str(tmp_path),
        gate_bin="/tmp/aetheris-gate",
        max_mem_mb=128,
        max_cpu_pct=40,
        allow_domains=["api.openai.com", "github.com"],
        unshare=True,
    )
    assert wrapped is not None
    assert "--max-cpu-pct" in wrapped and "40" in wrapped
    assert "--allow-domain" in wrapped and "api.openai.com" in wrapped
    assert "--unshare" in wrapped

    mcp_cl = StdioMCPDownstreamClient(["python", "-c", "print('hi')"], sandbox_mode="aetheris-gate", deny_net=True, project_dir=tmp_path)
    eff_cmd = mcp_cl.effective_command()
    assert "sandbox" in eff_cmd and "--deny-net" in eff_cmd

    cg_res = ResourceGovernor.attach_pid_to_cgroup("sess-cg", 999999, QuotaBudget(max_memory_mb=64))
    assert "config" in cg_res and int(cg_res["config"]["memory.max"]) == 64 * 1024 * 1024

    # Live kernel tests for Mini-OS 6, 7, 8
    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "minios678"
    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--auth", "m-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        cli = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)

        # Mini-OS 7: session_fork hierarchical budget roll-up
        cli.quota_set("parent-1", QuotaBudget(max_tokens=100))
        fk = cli.session_fork("parent-1", "child-1", budget=QuotaBudget(max_tokens=80))
        assert fk["ok"] is True
        ch1 = cli.quota_charge("child-1", tokens=60)
        assert ch1["allowed"] is True
        # Charging another 50 on child-1 stays <= 80*2? No, child=110>80 AND parent=110>100!
        # Test specifically ancestor limit with a second child:
        cli.session_fork("parent-1", "child-2", budget=QuotaBudget(max_tokens=90))
        ch2 = cli.quota_charge("child-2", tokens=50)  # child-2 = 50 <= 90, but parent-1 = 60+50 = 110 > 100!
        assert ch2["preempted"] is True
        assert any("ancestor:" in str(d) for d in ch2["exceeded_dimensions"])

        # Mini-OS 7: ipc_send / ipc_recv propagates IFC taint
        cli.ifc_observe("sender-s", ["UNTRUSTED_WEB"])
        cli.ipc_send("sender-s", "recv-s", {"msg": "hello"})
        recv = cli.ipc_recv("recv-s")
        assert len(recv["messages"]) == 1
        assert "UNTRUSTED_WEB" in recv["taints"]

        # Mini-OS 7: cascading Macaroon ancestor revocation via subagent_id
        root = mint_root_capability(
            "sec-1",
            subject="root",
            caveat=CapabilityCaveat(allowed_tools=("read_file",), expires_at=time.time() + 120),
        )
        child_tok = attenuate_capability(
            root,
            CapabilityCaveat(allowed_tools=("read_file",), subagent_id="sub-branch-42", expires_at=time.time() + 60),
        ).to_dict()
        assert cli.verify_capability(child_tok, "read_file", root_secret="sec-1")["authorized"] is True
        cli.revoke_capability("sub-branch-42")
        rev_res = cli.verify_capability(child_tok, "read_file", root_secret="sec-1")
        assert rev_res["authorized"] is False
        assert rev_res["reason"] == "token_ancestor_revoked"

        # Mini-OS 8: kernel secret_register + secret_scrub + egress_check
        cli.secret_register("MY_API", "sk-supersecret-99999", allowed_domains=["api.openai.com"])
        scr = cli.secret_scrub("leaked token sk-supersecret-99999 here")
        assert "sk-supersecret-99999" not in scr["text"]
        assert scr["redacted_count"] == 1
        assert cli.egress_check("clean-s", "http://169.254.169.254/latest")["allowed"] is False
        assert cli.egress_check("clean-s", "https://evil.example/api", allowed_domains=["api.openai.com"])["allowed"] is False
        assert cli.egress_check("clean-s", "https://api.openai.com/v1/responses", allowed_domains=["api.openai.com"])["allowed"] is True

        # Mini-OS 6: proc_spawn + active preemption kills live child process when quota exceeded
        cli.quota_set("proc-sess", QuotaBudget(max_tokens=10))
        sp = cli.proc_spawn("proc-sess", sys.executable, ["-c", "import time; time.sleep(30)"])
        assert sp["ok"] is True
        pid_key = sp["proc_id"]
        assert cli.proc_poll(pid_key)["running"] is True
        # Exceed quota -> kernel kills running child process automatically!
        pre = cli.quota_charge("proc-sess", tokens=50)
        assert pre["preempted"] is True
        polled = cli.proc_poll(pid_key)
        assert polled["running"] is False
        assert polled["killed_reason"] == "quota_preempted"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_minios9_transactional_workspace_vfs_and_minios10_tcb_audit(tmp_path):
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    base = tmp_path / "repo"
    base.mkdir()
    target_py = base / "app.py"
    target_py.write_text("x = 1\n", encoding="utf-8")

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "mounts")

    # 1. Secret leak aborts commit and leaves base_dir untouched
    m_bad = vfs.mount("s-secret", base, strategy="overlay")
    (m_bad.mount_dir / "app.py").write_text("API_KEY = 'sk-" + "A" * 32 + "'\n", encoding="utf-8")
    res_bad = vfs.commit("s-secret")
    assert res_bad["committed"] is False
    assert "secret_leak" in res_bad["reason"]
    assert target_py.read_text(encoding="utf-8") == "x = 1\n"

    # 2. Syntax error aborts commit and leaves base_dir untouched
    m_syn = vfs.mount("s-syn", base, strategy="overlay")
    (m_syn.mount_dir / "app.py").write_text("def broken(:\n", encoding="utf-8")
    res_syn = vfs.commit("s-syn")
    assert res_syn["committed"] is False
    assert "python_syntax_error" in res_syn["reason"]
    assert target_py.read_text(encoding="utf-8") == "x = 1\n"

    # 3. Clean commit applies atomically
    m_ok = vfs.mount("s-ok", base, strategy="overlay")
    (m_ok.mount_dir / "app.py").write_text("x = 2\n", encoding="utf-8")
    (m_ok.mount_dir / "new_mod.py").write_text("y = 3\n", encoding="utf-8")
    res_ok = vfs.commit("s-ok")
    assert res_ok["committed"] is True
    assert target_py.read_text(encoding="utf-8") == "x = 2\n"
    assert (base / "new_mod.py").read_text(encoding="utf-8") == "y = 3\n"

    # 4. Mini-OS 10: Formal TCB audit passes with security_tcb + >= 5 Kani harnesses
    repo_root = Path(__file__).resolve().parents[2]
    tcb = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "verify_tcb_formal.py"), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(tcb.stdout)
    assert rep["ok"] is True
    src_audit = rep["src_audit"]
    assert src_audit["has_no_std"] is True
    assert len(src_audit["std_violations"]) == 0
    assert len(src_audit["kani_harnesses"]) >= 5
