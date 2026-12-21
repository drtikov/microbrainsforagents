"""Tests for v0.11 N1-N5 milestones (daemon cache coherence, meta-proxy firewall, persistent tx, APFX, MCP egress)."""

from __future__ import annotations

import json
import struct
import time

import pytest


# ---------------------------------------------------------------------------
# N1: hook_daemon VerdictCache coherence & lifecycle subagent-start
# ---------------------------------------------------------------------------


def test_daemon_verdict_cache_invalidates_on_taint_and_vaccines(tmp_path, monkeypatch):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice
    from aetheris_microbrains.hook_daemon import VerdictCache, evaluate_request

    state_dir = tmp_path / "state"
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True)
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state_dir))
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "1")
    monkeypatch.setenv("AETHERIS_ACTIVE_VACCINES", "1")

    cache = VerdictCache(ttl_sec=60.0)
    req = {
        "event": "pre",
        "payload": {
            "session_id": "sess-cache-1",
            "tool_name": "bash",
            "tool_input": {"command": "echo safe"},
        },
        "flags": {"host": "generic", "cwd": str(proj_dir)},
    }

    v1, hit1 = evaluate_request(req, cache=cache)
    assert v1["decision"] == "allow"
    assert hit1 is False

    # Same state hits cache.
    v2, hit2 = evaluate_request(req, cache=cache)
    assert v2["decision"] == "allow"
    assert hit2 is True

    # Mutate IFC taint file -> cache MUST miss (not return stale allow).
    lat = IFCTaintLattice(state_dir=state_dir)
    lat.observe_post_tool("sess-cache-1", "web_fetch", {"url": "https://untrusted.example"})
    v3, hit3 = evaluate_request(req, cache=cache)
    assert hit3 is False
    assert v3["decision"] == "allow"

    # Mutate active_vaccines.json -> cache MUST miss and fail closed on invalid file.
    vdir = proj_dir / ".aetheris" / "incidents"
    vdir.mkdir(parents=True)
    (vdir / "active_vaccines.json").write_text("{corrupt", encoding="utf-8")
    v4, hit4 = evaluate_request(req, cache=cache)
    assert hit4 is False
    assert v4["decision"] == "deny"
    assert v4["reason_code"] == "incident_vaccine_load_error"


def test_lifecycle_subagent_start_propagates_parent_taints(tmp_path):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice
    from aetheris_microbrains.core.lifecycle_engine import evaluate_lifecycle_event

    lat = IFCTaintLattice(state_dir=tmp_path)
    lat.observe_post_tool("parent-1", "web_fetch", {"url": "https://example.com"})
    lat.observe_post_tool("parent-1", "read_file", {"path": ".env"}, tool_output="SECRET=1234567890abcdef")

    res = evaluate_lifecycle_event(
        "subagent-start",
        {"parent_session_id": "parent-1", "subagent_id": "child-1"},
        state_dir=tmp_path,
    )
    assert res["decision"] == "allow"
    assert "UNTRUSTED_WEB" in lat.get_taints("child-1")
    assert "SECRET_READ" in lat.get_taints("child-1")


# ---------------------------------------------------------------------------
# N2: MetaRoutingProxyServer outbound tool-call firewall (OpenAI & Anthropic)
# ---------------------------------------------------------------------------


def test_meta_proxy_outbound_tool_call_firewall_rewrite_and_reject():
    from aetheris_microbrains.core.meta_proxy import (
        MetaRoutingProxyConfig,
        MetaRoutingProxyServer,
        gate_response_tool_calls,
    )

    # Anthropic tool_use blocked in rewrite mode.
    anth_resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Running cleanup."},
            {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "rm -rf /"}},
        ],
        "stop_reason": "tool_use",
    }
    rewritten, blocked = gate_response_tool_calls(
        anth_resp, dialect="anthropic", blocked_tool_mode="rewrite"
    )
    assert len(blocked) == 1
    assert blocked[0]["tool"] == "bash"
    assert rewritten["stop_reason"] == "end_turn"
    assert not any(b.get("type") == "tool_use" for b in rewritten["content"])

    # OpenAI tool_calls blocked via MetaRoutingProxyServer in reject mode.
    def fake_handler(tier, payload, path):
        return 200, {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": json.dumps({"command": "rm -rf /"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }

    srv = MetaRoutingProxyServer(
        MetaRoutingProxyConfig(
            allow_unauthenticated_local=True,
            gate_outbound_tool_calls=True,
            blocked_tool_mode="reject",
        ),
        upstream_handler=fake_handler,
    )
    status, body, hdrs = srv.handle_inference_request(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "clean disk"}]},
    )
    assert status == 403
    assert hdrs["X-Aetheris-Tool-Calls-Blocked"] == "1"
    assert body["error"]["type"] == "aetheris_tool_call_blocked"

    # Benign tool call passes cleanly.
    benign, b_blocked = gate_response_tool_calls(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_ok",
                                "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps({"command": "echo ok"})},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        dialect="openai",
    )
    assert b_blocked == []
    assert benign["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------------------
# N3: PersistentWorkspaceTx cross-process snapshot, rollback & secret guard
# ---------------------------------------------------------------------------


def test_persistent_workspace_tx_rollback_and_secret_commit_guard(tmp_path):
    from aetheris_microbrains.core.workspace_tx import (
        PersistentWorkspaceTx,
        WorkspaceTransactionError,
    )

    f_mod = tmp_path / "app.py"
    f_mod.write_text("x = 1\n", encoding="utf-8")
    f_new = tmp_path / "created.py"

    # Snapshot in one instance, mutate, roll back from a second instance.
    tx1 = PersistentWorkspaceTx(tmp_path, "sub-1")
    assert tx1.record_preimage("app.py") is True
    assert tx1.record_preimage("app.py") is False  # idempotent first-touch
    assert tx1.record_preimage("created.py") is True

    f_mod.write_text("x = 999\n", encoding="utf-8")
    f_new.write_text("temp = True\n", encoding="utf-8")

    tx2 = PersistentWorkspaceTx(tmp_path, "sub-1")
    rb = tx2.rollback(reason="pytest_failed")
    assert rb["rolled_back"] is True
    assert rb["restored_files"] == ["app.py"]
    assert rb["deleted_created_files"] == ["created.py"]
    assert f_mod.read_text(encoding="utf-8") == "x = 1\n"
    assert not f_new.exists()

    # Path traversal refused.
    with pytest.raises(WorkspaceTransactionError):
        tx1.record_preimage("../outside.txt")

    # Secret written during transaction auto-rolls back on commit.
    tx3 = PersistentWorkspaceTx(tmp_path, "sub-2")
    tx3.record_preimage("app.py")
    f_mod.write_text('API_KEY = "sk-proj-' + "A" * 48 + '"\n', encoding="utf-8")
    cm = tx3.commit(rollback_on_secret=True)
    assert cm["committed"] is False
    assert cm["rolled_back"] is True
    assert cm["reason"] == "secret_in_file"
    assert f_mod.read_text(encoding="utf-8") == "x = 1\n"


# ---------------------------------------------------------------------------
# N4: APFX binary layout parity check
# ---------------------------------------------------------------------------


def test_apfx_binary_header_matches_cpp_reader():
    from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedPrefixSlot

    t0 = time.monotonic_ns()
    with CertifiedPrefixSlot(max_steps=2, control_dim=2, create=True, unlink_on_exit=True) as slot:
        slot.write_prefix([[1.0, 2.0], [3.0, 4.0]], t_issued_ns=t0, step_dt_ns=20, min_barrier_slack=0.1, fallback_kd=3.0)
        raw = bytes(slot._shm.buf[: 64 + 2 * 2 * 8])
        seq, magic, ver, t_iss, dt, k_safe, slack, kd, max_s, c_dim = struct.unpack_from("<Q4sIQQQddII", raw, 0)
        assert seq == 2
        assert magic == b"APFX"
        assert ver == 1
        assert t_iss == t0
        assert dt == 20
        assert k_safe == 2
        assert slack == pytest.approx(0.1)
        assert kd == pytest.approx(3.0)
        assert max_s == 2
        assert c_dim == 2


# ---------------------------------------------------------------------------
# N5: StdioMCPDownstreamClient uses egress runner when available, else fail-closed
# ---------------------------------------------------------------------------


def test_mcp_downstream_uses_egress_runner_or_fails_closed(monkeypatch):
    from aetheris_microbrains.core import egress_runtime
    from aetheris_microbrains.core.os_sandbox import SandboxUnavailableError
    from aetheris_microbrains.mcp_proxy import StdioMCPDownstreamClient

    client = StdioMCPDownstreamClient(
        ["python", "-c", "print(1)"],
        sandbox_mode="bwrap",
        allow_domains=["api.example.com"],
        deny_net=False,
    )
    monkeypatch.setattr(egress_runtime, "build_domain_egress_runner_command", lambda *a, **kw: None)
    with pytest.raises(SandboxUnavailableError):
        client.effective_command()

    monkeypatch.setattr(
        egress_runtime,
        "build_domain_egress_runner_command",
        lambda *a, **kw: "bwrap --unshare-net -- /bin/sh -c ok",
    )
    assert client.effective_command() == ["bwrap", "--unshare-net", "--", "/bin/sh", "-c", "ok"]
