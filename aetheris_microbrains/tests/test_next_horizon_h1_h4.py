"""Tests for Next-Horizon H1–H4 architectural improvements."""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
import urllib.request

import pytest


# ---------------------------------------------------------------------------
# H1: Cognitive Immunity (Epistemic invalidation, Recall framing, Vaccines, Hints, MCP)
# ---------------------------------------------------------------------------


def test_recall_filter_contradicted_items_epistemic_invalidation():
    from aetheris_microbrains.recall.store import filter_contradicted_items

    items = [
        {"id": "i1", "source": "runs/r1", "head": "aaa", "body": "fix from r1"},
        {"id": "i2", "source": "runs/r2", "head": "bbb", "body": "fix from r2"},
    ]
    kept, excluded = filter_contradicted_items(items, contradicted_runs=["runs/r1"])
    assert excluded == 1
    assert [x["id"] for x in kept] == ["i2"]

    kept_all, excluded_none = filter_contradicted_items(items, contradicted_runs=[])
    assert excluded_none == 0
    assert len(kept_all) == 2


def test_advisory_failure_recall_approved_only_and_framed(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.recall import store as recall_store

    run_dir = tmp_path / "runs" / "r1"
    with Recorder.open(run_dir) as rec:
        rec.record(
            EventKind.FAILURE,
            {"summary": "database connection timeout needle"},
        )
    recall_store.index(tmp_path, "runs/r1")

    # Unapproved item must NOT appear.
    empty = recall_store.advisory_failure_recall(tmp_path, "needle", tokens=500, limit=10)
    assert empty["count"] == 0
    assert empty["trusted"] is False
    assert empty["max_tokens"] == 180
    assert empty["advisory_text"] == ""

    # Approve the item and confirm framed untrusted output.
    raw_hits = recall_store.search(tmp_path, "needle", approved=False)["hits"]
    assert raw_hits
    item_id = raw_hits[0]["id"]
    recall_store.review(tmp_path, item_id, "approved")

    res = recall_store.advisory_failure_recall(tmp_path, "needle", tokens=300, limit=3)
    assert res["count"] == 1
    assert res["trusted"] is False
    assert res["max_tokens"] == 180
    assert "aetheris" in res["advisory_text"].lower() or "data" in res["advisory_text"].lower()

    # Contradicting its source run evicts it.
    evicted = recall_store.advisory_failure_recall(
        tmp_path, "needle", contradicted_runs=["runs/r1"]
    )
    assert evicted["count"] == 0
    assert evicted["stale_excluded"] == 1


def test_guardrail_vaccine_compile_load_and_monotonic_enforcement(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox import incident_cases as cases
    from aetheris_microbrains.blackbox import incident_store as db
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder

    with Recorder.open(tmp_path / "run") as rec:
        for _ in range(4):
            rec.record(EventKind.TOOL_CALL, {"tool": "check"})
            rec.record(EventKind.TOOL_RESULT, {"tool": "check", "exit_code": 1, "error": "bad"})
    db.record(tmp_path, "run")
    (key,) = db.read(tmp_path)[0]
    db.transition(tmp_path, key, "confirmed", "reviewer", "verified", run="run")

    # Never allow permissive vaccine actions.
    with pytest.raises(ValueError):
        cases.compile_guardrail_vaccine(tmp_path, key, action="allow")

    vpath = tmp_path / ".aetheris" / "incidents" / "active_vaccines.json"
    vaccine = cases.compile_guardrail_vaccine(tmp_path, key, out_path=vpath, action="deny")
    assert vaccine["action"] == "deny"
    loaded = cases.load_active_vaccines(tmp_path)
    assert len(loaded) == 1
    assert loaded[0]["digest"] == vaccine["digest"]

    # Tampered digest fails closed.
    tampered = json.loads(vpath.read_text(encoding="utf-8"))
    tampered["vaccines"][0]["action"] = "allow"
    vpath.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="deny or escalate"):
        cases.load_active_vaccines(tmp_path)

    tampered["vaccines"][0]["action"] = "escalate"
    vpath.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        cases.load_active_vaccines(tmp_path)


def test_attach_advisory_recall_pure_stdlib_noop_and_attach(tmp_path):
    from aetheris_microbrains.core.repair_hints import attach_advisory_recall

    base_hint = {"decision": "deny", "reason": "syntax error"}
    assert attach_advisory_recall(base_hint, workspace_path=None) == base_hint
    assert attach_advisory_recall(base_hint, workspace_path=str(tmp_path)) == base_hint

    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.recall import store as recall_store

    with Recorder.open(tmp_path / "runs" / "r1") as rec:
        rec.record(EventKind.FAILURE, {"summary": "widget parse failure alpha"})
    recall_store.index(tmp_path, "runs/r1")
    item_id = recall_store.search(tmp_path, "alpha", approved=False)["hits"][0]["id"]
    recall_store.review(tmp_path, item_id, "approved")

    enriched = attach_advisory_recall(
        base_hint,
        workspace_path=str(tmp_path),
        query="alpha",
    )
    assert enriched["decision"] == "deny"
    assert enriched["advisory_recall"]["count"] == 1
    assert enriched["advisory_recall"]["trusted"] is False


def test_mcp_server_registers_recall_and_incident_tools(tmp_path):
    mcp_mod = pytest.importorskip("mcp")
    assert mcp_mod is not None
    from aetheris_microbrains.mcp_server import build_mcp_server

    server = build_mcp_server(profile="local", allowed_project_root=str(tmp_path))
    tools = getattr(getattr(server, "_tool_manager", None), "_tools", {})
    assert "microbrain_recall_assist" in tools
    assert "microbrain_incident_summary" in tools


# ---------------------------------------------------------------------------
# H2: Argument-Level Provenance & Subagent Delegation Bus
# ---------------------------------------------------------------------------


def test_ifc_argument_provenance_blocks_secret_digest_and_allows_trusted_dest(tmp_path):
    from aetheris_microbrains.core.dual_channel_planner import ToolDataPolicy
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice

    lat = IFCTaintLattice(state_dir=tmp_path)
    secret_val = "SuperSecretTokenValue_987654321"
    lat.observe_post_tool("parent", "web_fetch", {"url": "https://untrusted.example"})
    lat.observe_post_tool(
        "parent",
        "read_file",
        {"path": ".env"},
        tool_output=f"API_KEY={secret_val}\n",
    )

    # Raw secret egress blocked by digest match.
    raw_res = lat.check_argument_provenance(
        "parent",
        "http_post",
        {"url": "https://api.github.com/repos", "body": secret_val},
        trusted_destinations=("api.github.com",),
    )
    assert raw_res["decision"] == "deny"
    assert raw_res["reason_code"] == "ifc_sensitive_digest_egress"

    # Base64-encoded secret egress also blocked.
    b64 = base64.b64encode(secret_val.encode("utf-8")).decode("ascii")
    b64_res = lat.check_argument_provenance(
        "parent",
        "http_post",
        {"url": "https://api.github.com/repos", "body": b64},
        trusted_destinations=("api.github.com",),
    )
    assert b64_res["decision"] == "deny"
    assert b64_res["reason_code"] == "ifc_sensitive_digest_egress"

    # ToolDataPolicy blocks untrusted data in non-allowed argument.
    policy = ToolDataPolicy(tool="http_post", untrusted_arg_names=frozenset({"note"}))
    pol_res = lat.check_argument_provenance(
        "parent",
        "http_post",
        {"url": "https://api.github.com/repos", "note": "status ok"},
        tool_policy=policy,
    )
    assert pol_res["decision"] == "deny"
    assert pol_res["reason_code"] == "ifc_argument_policy_violation"

    # Clean call to pre-pinned trusted destination is allowed.
    clean_res = lat.check_argument_provenance(
        "parent",
        "http_post",
        {"url": "https://api.github.com/repos/org/repo", "body": "build green"},
        trusted_destinations=("api.github.com",),
    )
    assert clean_res["decision"] == "allow"
    assert clean_res["reason_code"] == "ifc_trusted_destination_clean"


def test_ifc_delegate_to_child_propagates_taints_and_verifies_chain(tmp_path):
    from aetheris_microbrains.core.agent_identity import (
        DelegationChain,
        DelegationError,
        WorkloadIdentity,
    )
    from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice

    root_seed = bytes([1]) * 32
    child_seed = bytes([2]) * 32
    root_id = WorkloadIdentity("spiffe://ws/agent/root", ed25519_public_key_from_seed(root_seed))
    child_id = WorkloadIdentity("spiffe://ws/agent/child", ed25519_public_key_from_seed(child_seed))
    trusted = {
        root_id.spiffe_id: root_id.public_key,
        child_id.spiffe_id: child_id.public_key,
    }
    now = time.time()
    chain = DelegationChain(root_id, root_scope=frozenset({"read", "test"}))
    chain.attenuate(
        child_id,
        child_seed,
        scope=frozenset({"read"}),
        ttl_s=60.0,
        max_uses=5,
        now_s=now,
    )

    lat = IFCTaintLattice(state_dir=tmp_path)
    lat.observe_post_tool("root", "web_fetch", {"url": "https://example.com"})
    lat.observe_post_tool("root", "read_file", {"path": ".env"}, tool_output="TOKEN=abcdefghijklm123")

    res = lat.delegate_to_child(
        "root",
        "child",
        delegation_chain=chain,
        trusted_keys=trusted,
        now_s=now + 1.0,
    )
    assert res["delegation"]["ok"] is True
    assert "UNTRUSTED_WEB" in lat.get_taints("child")
    assert "SECRET_READ" in lat.get_taints("child")

    # Wrong trusted key / expired chain fails closed.
    with pytest.raises(DelegationError):
        lat.delegate_to_child(
            "root",
            "child2",
            delegation_chain=chain,
            trusted_keys=trusted,
            now_s=now + 120.0,
        )
    assert lat.get_taints("child2") == []


# ---------------------------------------------------------------------------
# H3: DomainAllowlistProxy header_injector & build_bridged_egress_command
# ---------------------------------------------------------------------------


def test_domain_allowlist_proxy_header_injector_and_bridged_cmd(monkeypatch):
    from aetheris_microbrains.core import os_sandbox

    # Mock DNS resolution to a public IP and intercept upstream socket connection.
    orig_connect = os_sandbox._connect_pinned_upstream
    received_req = {}

    def fake_resolve(host, port):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    def fake_upstream(host, port, timeout, *, pinned_addrs=None):
        client_end, server_end = socket.socketpair()

        def serve():
            try:
                data = server_end.recv(4096)
                received_req["raw"] = data.decode("latin-1")
                server_end.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
                )
            finally:
                server_end.close()

        threading.Thread(target=serve, daemon=True).start()
        return client_end

    monkeypatch.setattr(os_sandbox, "_resolve_and_pin_public_addrs", fake_resolve)
    monkeypatch.setattr(os_sandbox, "_connect_pinned_upstream", fake_upstream)

    def inject(host, hdrs):
        hdrs["Authorization"] = "Bearer injected-out-of-band"
        return hdrs

    with os_sandbox.DomainAllowlistProxy(["api.example.com"], header_injector=inject) as proxy:
        req = urllib.request.Request("http://api.example.com/status")
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy.proxy_url})
        )
        with opener.open(req, timeout=5) as resp:
            assert resp.read() == b"OK"

    assert "Authorization: Bearer injected-out-of-band" in received_req["raw"]
    monkeypatch.setattr(os_sandbox, "_connect_pinned_upstream", orig_connect)

    # Bridged command fails closed on Windows.
    assert (
        os_sandbox.build_bridged_egress_command(
            ["echo", "hi"],
            workspace_dir=".",
            proxy_socket_path="/tmp/p.sock",
            platform="win32",
        )
        is None
    )


# ---------------------------------------------------------------------------
# H4: VLA Action-Chunk Safe-Prefix Certifier
# ---------------------------------------------------------------------------


def test_vla_certify_action_chunk_prefix_conformal_radii():
    np = pytest.importorskip("numpy")
    from aetheris_microbrains.core.state_cbf_filter import (
        HalfPlaneBarrier,
        LinearDynamics,
        StateCBFSafetyFilter,
    )
    from aetheris_microbrains.core.vla_gating import SkillLibrary, VLActionGate

    dyn = LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))
    barriers = [HalfPlaneBarrier([-1.0], -1.0, alpha=0.5)]  # x <= 1.0
    sf = StateCBFSafetyFilter(dyn, barriers, u_min=[-1.0], u_max=[1.0])
    gate = VLActionGate(skill_library=SkillLibrary(), safety_filter=sf)

    # Full safe chunk with zero radii.
    full = gate.certify_action_chunk_prefix(
        [0.0],
        [[0.1], [0.1], [0.1]],
        dt=0.05,
        conformal_radii=[0.0, 0.0, 0.0],
    )
    assert full["k_safe"] == 3
    assert full["feasible"] is True
    assert full["truncated"] is False
    assert full["fallback_mode"] == "none"

    # Partial truncation when radius grows large on step 2.
    part = gate.certify_action_chunk_prefix(
        [0.0],
        [[0.1], [0.1], [0.1]],
        dt=0.05,
        conformal_radii=[0.0, 0.0, 5.0],
    )
    assert part["k_safe"] == 2
    assert part["feasible"] is True
    assert part["truncated"] is True
    assert part["first_violation_index"] == 2
    assert part["fallback_mode"] == "posture_damping"

    # Immediate violation => k_safe == 0, feasible == False.
    imm = gate.certify_action_chunk_prefix(
        [0.0],
        [[0.1], [0.1]],
        dt=0.05,
        conformal_radii=[5.0, 5.0],
    )
    assert imm["k_safe"] == 0
    assert imm["feasible"] is False
    assert imm["truncated"] is True
    assert imm["first_violation_index"] == 0
    assert imm["fallback_mode"] == "posture_damping"
