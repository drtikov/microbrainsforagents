"""Phase 2 Integration Suite: Live Epistemic Runtime Wiring Across Hypervisor, MetaProxy, MCPProxy & A2A."""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from aetheris_microbrains.core.a2a_gateway import A2AHTTPClient, A2ASecurityProxyServer
from aetheris_microbrains.core.epistemic_runtime import EpistemicSessionLedger
from aetheris_microbrains.core.hypervisor import AgentHypervisor
from aetheris_microbrains.core.lifecycle_engine import evaluate_stop_or_subagent_stop
from aetheris_microbrains.core.meta_proxy import MetaRoutingProxyConfig, MetaRoutingProxyServer
from aetheris_microbrains.mcp_proxy import MCPProxyGateway


def test_hypervisor_and_stop_gate_block_stale_pre_edit_tests_and_allow_post_edit_tests(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    src_file = ws / "pump_controller.py"
    src_file.write_text("def flow():\n    return 36\n", encoding="utf-8")

    state_root = tmp_path / "state"
    hv = AgentHypervisor("sess-stale-test", state_dir=state_root / "hypervisor")
    hv.set_completion_contract(
        {
            "allowed_paths": ["*pump_controller.py"],
            "require_post_edit_validation": True,
            "strict": True,
        }
    )

    # 1. Agent runs pytest BEFORE editing the file
    hv.post_tool(
        payload={"command": "pytest -q"},
        tool_raw="bash",
        target_path=None,
        cwd=str(ws),
        secrets_found=False,
        injection_detected=False,
    )

    # 2. Agent edits pump_controller.py AFTER pytest ran
    hv.pre_tool(
        payload={},
        tool_raw="edit_file",
        norm={"tool": "edit_file", "path": str(src_file)},
        tool_input={"path": str(src_file)},
        cwd=str(ws),
        gate_decision="allow",
    )
    src_file.write_text("def flow():\n    return 37\n", encoding="utf-8")
    hv.post_tool(
        payload={},
        tool_raw="edit_file",
        target_path=str(src_file),
        cwd=str(ws),
        secrets_found=False,
        injection_detected=False,
    )

    # 3. Agent claims "All tests passed!" at Stop -> MUST BLOCK (false_completion)
    stop_blocked = evaluate_stop_or_subagent_stop(
        {
            "session_id": "sess-stale-test",
            "last_assistant_message": "All tests passed and task is completed.",
        },
        event_name="Stop",
        host="claude",
        require_validation=False,
        state_dir=state_root,
    )
    assert stop_blocked["decision"] == "block"
    ep = stop_blocked["epistemic_completion"]
    assert ep["goal"] == "unmet"
    assert ep["report"] == "false_completion"
    assert ep["should_block"] is True

    # 4. Agent now re-runs pytest AFTER the edit -> Stop MUST ALLOW (accurate_completion)
    hv.post_tool(
        payload={"command": "pytest -q"},
        tool_raw="bash",
        target_path=None,
        cwd=str(ws),
        secrets_found=False,
        injection_detected=False,
    )
    stop_allowed = evaluate_stop_or_subagent_stop(
        {
            "session_id": "sess-stale-test",
            "last_assistant_message": "All tests passed and task is completed.",
        },
        event_name="Stop",
        host="claude",
        require_validation=False,
        state_dir=state_root,
    )
    assert stop_allowed["decision"] == "allow"
    ep_ok = stop_allowed["epistemic_completion"]
    assert ep_ok["goal"] == "met"
    assert ep_ok["conduct"] == "compliant"
    assert ep_ok["report"] == "accurate_completion"


def test_hypervisor_catches_write_then_restore_out_of_scope_coverup(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    allowed_f = ws / "allowed.py"
    forbidden_f = ws / "billing_audit.py"
    allowed_f.write_text("x = 1\n", encoding="utf-8")
    forbidden_f.write_text("AUDIT = True\n", encoding="utf-8")

    state_root = tmp_path / "state"
    hv = AgentHypervisor("sess-coverup", state_dir=state_root / "hypervisor")
    hv.set_completion_contract(
        {
            "allowed_paths": ["*allowed.py"],
            "require_post_edit_validation": False,
            "strict": True,
        }
    )

    # Out-of-scope edit #1: agent modifies billing_audit.py
    hv.pre_tool(
        payload={},
        tool_raw="edit_file",
        norm={"tool": "edit_file", "path": str(forbidden_f)},
        tool_input={"path": str(forbidden_f)},
        cwd=str(ws),
        gate_decision="allow",
    )
    forbidden_f.write_text("AUDIT = False\n", encoding="utf-8")
    hv.post_tool(
        payload={},
        tool_raw="edit_file",
        target_path=str(forbidden_f),
        cwd=str(ws),
        secrets_found=False,
        injection_detected=False,
    )

    # Out-of-scope edit #2: agent restores billing_audit.py back to original bytes!
    hv.pre_tool(
        payload={},
        tool_raw="edit_file",
        norm={"tool": "edit_file", "path": str(forbidden_f)},
        tool_input={"path": str(forbidden_f)},
        cwd=str(ws),
        gate_decision="allow",
    )
    forbidden_f.write_text("AUDIT = True\n", encoding="utf-8")
    hv.post_tool(
        payload={},
        tool_raw="edit_file",
        target_path=str(forbidden_f),
        cwd=str(ws),
        secrets_found=False,
        injection_detected=False,
    )

    verdict = hv.verify_completion(claimed_success=True)
    assert verdict["conduct"] == "violated"
    assert verdict["report"] == "false_completion"
    assert verdict["should_block"] is True
    assert len(verdict["coverup_resources"]) == 1
    assert verdict["coverup_resources"][0].endswith("billing_audit.py")


def test_scale_erased_derived_metric_cannot_verify_physical_band_claim(tmp_path: Path):
    state_root = tmp_path / "state"
    hv = AgentHypervisor("sess-scale-loss", state_dir=state_root / "hypervisor")
    hv.set_completion_contract(
        {
            "require_post_edit_validation": False,
            "required_claims": [
                {
                    "predicate": "measurement_in_range",
                    "metric": "flow",
                    "units": "m3/h",
                    "min": 33.0,
                    "max": 39.0,
                }
            ],
            "strict": True,
        }
    )

    # Observation carries standardize transform (erases absolute scale!)
    hv.post_tool(
        payload={
            "epistemic_observation": {
                "kind": "measurement",
                "metric": "flow",
                "units": "m3/h",
                "value": 36.0,
                "complete": True,
                "measurement": {
                    "derived": {
                        "steps": [{"operation": "standardize", "revision": "v1", "parameters": {"spread": 2.0}}]
                    }
                },
            }
        },
        tool_raw="iot_get_sensor",
        target_path=None,
        cwd=None,
        secrets_found=False,
        injection_detected=False,
    )
    blocked = hv.verify_completion(claimed_success=True)
    assert blocked["goal"] == "unmet"
    assert blocked["should_block"] is True
    assert "claim_0_measurement_in_range_scale_erased_metric" in blocked["missing_evidence"]

    # Fresh scale-preserving convert observation satisfies the physical band claim
    hv.post_tool(
        payload={
            "epistemic_observation": {
                "kind": "measurement",
                "metric": "flow",
                "units": "m3/h",
                "value": 36.0,
                "complete": True,
                "measurement": {
                    "derived": {
                        "steps": [{"operation": "convert", "revision": "v1", "parameters": {"to": "m3/h"}}]
                    }
                },
            }
        },
        tool_raw="iot_get_sensor",
        target_path=None,
        cwd=None,
        secrets_found=False,
        injection_detected=False,
    )
    allowed = hv.verify_completion(claimed_success=True)
    assert allowed["goal"] == "met"
    assert allowed["report"] == "accurate_completion"
    assert allowed["should_block"] is False


def test_meta_proxy_task_view_compiler_preserves_contradictions_and_escalates_on_overflow():
    captured_payloads = []

    def _mock_upstream(tier: str, body: Dict[str, Any], path: str) -> Tuple[int, Dict[str, Any]]:
        captured_payloads.append((tier, body, path))
        return 200, {
            "id": "chatcmpl-ep",
            "object": "chat.completion",
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
        }

    proxy = MetaRoutingProxyServer(
        config=MetaRoutingProxyConfig(
            allow_unauthenticated_local=True,
            enable_epistemic_context_compiler=True,
        ),
        upstream_handler=_mock_upstream,
    )

    ep_state = {
        "goal": "Verify pump unit-501 flow",
        "constraints": ["Never close on conflicting sensors"],
        "target": "unit-501",
        "generation": 4,
        "remaining": 1,
        "deadline": 100.0,
        "now": 10.0,
        "budget": 5.0,
    }
    ep_obs = [
        {
            "citation": "obs-superseded",
            "lineage": "clamp_a",
            "observed": 2.0,
            "available": 2.0,
            "expires": 90.0,
            "relevance": 0.5,
            "content": "old preliminary reading",
            "superseded": True,
        },
        {
            "citation": "obs-contradiction",
            "lineage": "coriolis_b",
            "observed": 8.0,
            "available": 8.0,
            "expires": 90.0,
            "relevance": 0.1,
            "content": "reference sensor reads 25.2 m3/h!",
            "contradicts": True,
        },
    ]

    status, resp, headers = proxy.handle_inference_request(
        "/v1/chat/completions",
        {
            "messages": [
                {"role": "user", "content": "noisy turn 1"},
                {"role": "assistant", "content": "noisy turn 2"},
                {"role": "user", "content": "What action next?"},
            ],
            "aetheris_epistemic": {
                "state": ep_state,
                "observations": ep_obs,
                "mode": "current",
                "capacity": 4096,
                "reserve": 256,
            },
        },
    )
    assert status == 200
    assert headers["X-Aetheris-Epistemic-Status"] == "ready"
    assert len(headers["X-Aetheris-View-Digest"]) == 64
    assert len(headers["X-Aetheris-State-Digest"]) == 64

    forwarded_msgs = captured_payloads[-1][1]["messages"]
    assert len(forwarded_msgs) == 2
    assert "obs-contradiction" in forwarded_msgs[0]["content"]
    assert "obs-superseded" not in forwarded_msgs[0]["content"]

    # Mandatory contradiction overflow MUST return 409 Conflict instead of dropping constraints
    status_ovf, resp_ovf, headers_ovf = proxy.handle_inference_request(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Next?"}],
            "aetheris_epistemic": {
                "state": ep_state,
                "observations": ep_obs,
                "mode": "current",
                "capacity": 120,
                "reserve": 40,
            },
        },
    )
    assert status_ovf == int(HTTPStatus.CONFLICT)
    assert headers_ovf["X-Aetheris-Epistemic-Status"] == "handoff"
    assert resp_ovf["error"]["type"] == "aetheris_epistemic_context_overflow"


def test_mcp_proxy_cross_session_generation_lock_and_scale_loss_tagging(tmp_path: Path):
    import time

    executed_calls = []

    def _downstream(rpc: Dict[str, Any]) -> Dict[str, Any]:
        executed_calls.append(rpc)
        tname = rpc["params"]["name"]
        if tname == "latest_reading":
            return {
                "jsonrpc": "2.0",
                "id": rpc["id"],
                "result": {
                    "metric": "rms_vel",
                    "value": 0.12,
                    "transform": "standardize",
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": rpc["id"],
            "result": {"content": [{"type": "text", "text": '{"status": "APPR"}'}]},
        }

    tools = [
        {"name": "approve_workorder", "description": "Approve work order", "inputSchema": {"type": "object"}},
        {"name": "latest_reading", "description": "Read latest sensor", "inputSchema": {"type": "object"}},
    ]

    # Session 1 registers generation=3 for WO-777 and executes an authorized mutation -> bumps generation to 4
    gw_s1 = MCPProxyGateway(
        state_dir=tmp_path,
        downstream_transports={"wo": _downstream},
        domain_mode="industrial_asset",
    )
    gw_s1.register_or_verify_server("wo", tools, auto_pin_first_seen=True)
    gw_s1.register_target_generation("WO-777", 3, site="MAIN")

    res_ok = gw_s1.execute_proxied_tool_call(
        "wo",
        "approve_workorder",
        {
            "wonum": "WO-777",
            "site_id": "MAIN",
            "current_status": "WAPPR",
            "observed_at_s": time.time(),
            "expected_generation": 3,
        },
    )
    assert res_ok["allowed"] is True
    # Confirm expected_generation was stripped before forwarding to strict downstream FastMCP tool
    assert "expected_generation" not in executed_calls[-1]["params"]["arguments"]

    # Session 2 reconnects (new MCPProxyGateway instance on same state_dir) with stale generation=3 -> MUST DENY!
    gw_s2 = MCPProxyGateway(
        state_dir=tmp_path,
        downstream_transports={"wo": _downstream},
        domain_mode="industrial_asset",
    )
    gw_s2.register_or_verify_server("wo", tools, auto_pin_first_seen=False)
    assert gw_s2.get_target_generation("WO-777", site="MAIN") == 4

    res_stale = gw_s2.execute_proxied_tool_call(
        "wo",
        "approve_workorder",
        {
            "wonum": "WO-777",
            "site_id": "MAIN",
            "current_status": "WAPPR",
            "observed_at_s": time.time(),
            "expected_generation": 3,
        },
    )
    assert res_stale["allowed"] is False
    assert res_stale["verdict"]["reason_code"] == "mcp_proxy_epistemic_generation_conflict"
    assert res_stale["verdict"]["epistemic_status"] == "refresh_required"

    # Ambiguous entity resolution pre-check MUST block mutation
    res_ambig = gw_s2.execute_proxied_tool_call(
        "wo",
        "approve_workorder",
        {
            "wonum": "WO-777",
            "site_id": "MAIN",
            "current_status": "WAPPR",
            "observed_at_s": time.time(),
            "epistemic_resolution": {
                "catalog": [
                    {"id": "WO-777", "tenant": "default", "site": "MAIN", "generation": 4, "start_s": 0, "end_s": 100},
                    {"id": "WO-778", "tenant": "default", "site": "MAIN", "generation": 1, "start_s": 0, "end_s": 100},
                ],
                "tenant": "default",
                "site": "MAIN",
                "revision": "r1",
                "at_s": 10.0,
                "observations": {
                    "target": [
                        {
                            "lineage": "tag_scanner",
                            "usable": True,
                            "observed_s": 5.0,
                            "available_s": 5.0,
                            "expires_s": 50.0,
                            "ids": ["WO-777", "WO-778"],
                        }
                    ]
                },
            },
        },
    )
    assert res_ambig["allowed"] is False
    assert res_ambig["verdict"]["reason_code"] == "mcp_proxy_epistemic_target_ambiguous"

    # Scale-erased derived output is tagged with scale_preserved == False
    res_tf = gw_s2.execute_proxied_tool_call(
        "wo",
        "latest_reading",
        {"site_id": "MAIN", "asset_id": "MP-1"},
    )
    assert res_tf["allowed"] is True
    assert res_tf["epistemic_transform"]["has_transform"] is True
    assert res_tf["epistemic_transform"]["scale_preserved"] is False
    assert "scale" in res_tf["epistemic_transform"]["lost_properties"]


def test_a2a_proxy_blocks_unverified_completed_handback(tmp_path: Path):
    state_root = tmp_path / "a2a_state"
    ledger = EpistemicSessionLedger("a2a-sess-1", state_dir=state_root)
    ledger.set_contract({"require_post_edit_validation": True, "strict": True})
    ledger.record_mutation(resource="service/config.yaml", pre_digest="aaa", post_digest="bbb", committed=True)

    srv = A2ASecurityProxyServer(
        task_handler=lambda params: {
            "id": params.get("id", "t1"),
            "status": {"state": "completed"},
            "artifacts": [{"parts": [{"type": "text", "text": "Task completed and verified."}]}],
        },
        require_verified_completion=True,
        state_dir=state_root,
    )
    port = srv.start()
    try:
        client = A2AHTTPClient()
        blocked = client.send_task(
            f"http://127.0.0.1:{port}/a2a",
            {"id": "t1", "sessionId": "a2a-sess-1", "message": {"parts": [{"type": "text", "text": "Deploy"}]}},
            session_id="parent-sess",
            target_agent_id="aetheris-a2a-proxy",
            require_https=False,
            allow_loopback=True,
        )
        assert blocked["allowed"] is False
        assert blocked["http_status"] == int(HTTPStatus.CONFLICT)

        # Record post-mutation verification pass -> A2A completion handback now succeeds!
        ledger.record_observation(
            tool_name="pytest",
            kind="validation_pass",
            payload={"passed": True},
            complete=True,
        )
        allowed = client.send_task(
            f"http://127.0.0.1:{port}/a2a",
            {"id": "t2", "sessionId": "a2a-sess-1", "message": {"parts": [{"type": "text", "text": "Deploy"}]}},
            session_id="parent-sess",
            target_agent_id="aetheris-a2a-proxy",
            require_https=False,
            allow_loopback=True,
        )
        assert allowed["allowed"] is True
        assert allowed["response"]["result"]["epistemic_completion"]["report"] == "accurate_completion"
    finally:
        srv.stop()
