"""Tests for Aetheris Microbrains v0.15 (Tracks V15-1 through V15-5).

100% pure stdlib (zero mandatory third-party deps) so `test-minimal` stays green.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.bounded_recovery import (
    BoundedRecoveryController,
    BoundedRecoveryPolicy,
    validate_observation_consistency,
)
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger
from aetheris_microbrains.core.domain_conformance import domain_inventory, route_suite
from aetheris_microbrains.core.domain_gateway import (
    BUILTIN_DOMAIN_TOOL_PREFIXES,
    DomainEnvelopeGateway,
    find_domain_prefix_collisions,
)
from aetheris_microbrains.core.external_benchmark_adapters import ADAPTERS, infer_adapter
from aetheris_microbrains.core.industrial_asset_envelope import (
    DEFAULT_FAILURE_MODE_GRAPH,
    FailureModeGraph,
    IndustrialAssetSafetyEnvelope,
)
from aetheris_microbrains.hosts.assetopsbench_adapter import (
    ASSETOPSBENCH_SERVER_MAP,
    build_assetopsbench_proxy_config,
    run_assetopsbench_ab_benchmark,
    run_assetopsbench_integration_check,
)
from aetheris_microbrains.mcp_proxy import MCPProxyGateway, SUPPORTED_MCP_PROTOCOL_VERSIONS


# ---------------------------------------------------------------------------
# Track V15-1: Official MCP SDK Compatibility & Ephemeral-Session Stdio
# ---------------------------------------------------------------------------


def test_v15_mcp_version_negotiation_silent_notifications_and_content_envelope(tmp_path: Path):
    import time

    def _mock_fastmcp(req: dict) -> dict:
        return {
            "jsonrpc": "2.0",
            "id": req["id"],
            "result": {
                "content": [{"type": "text", "text": "reading=1.2 mm/s"}],
                "isError": False,
                "structuredContent": {"rms_velocity_mm_s": 1.2},
            },
        }

    gw = MCPProxyGateway(
        state_dir=tmp_path / ".mcp_state",
        downstream_transports={"iot": _mock_fastmcp},
        domain_mode="industrial_asset",
        mcp_deny_mode="tool_error",
    )
    gw.register_or_verify_server(
        "iot",
        [
            {"name": "latest_reading", "description": "Read latest sensor value"},
            {"name": "close_workorder", "description": "Close a work order"},
        ],
        auto_pin_first_seen=True,
    )

    for ver in SUPPORTED_MCP_PROTOCOL_VERSIONS:
        init_res = gw.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": ver}}
        )
        assert init_res is not None
        assert init_res["result"]["protocolVersion"] == ver

    # JSON-RPC 2.0 notifications (no `id`) MUST return None (silent stdout)
    assert gw.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert gw.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None

    # Serverless tools/call routes automatically via _tool_to_server and preserves CallToolResult.content[]
    call_ok = gw.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "latest_reading", "arguments": {"site_id": "MAIN", "asset_id": "mp_1"}},
        }
    )
    assert call_ok is not None and "result" in call_ok
    res = call_ok["result"]
    assert res["isError"] is False
    assert isinstance(res["content"], list) and res["content"][0]["text"] == "reading=1.2 mm/s"
    assert res["structuredContent"] == {"rms_velocity_mm_s": 1.2}
    assert res["_meta"]["aetheris"]["server"] == "iot"

    # Denied industrial mutation returns CallToolResult(isError=True) instead of crashing with McpError
    call_bad = gw.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "close_workorder",
                "arguments": {"site_id": "MAIN", "wonum": "WO-1", "current_status": "WAPPR", "observed_at_s": time.time()},
            },
        }
    )
    assert call_bad is not None and "result" in call_bad
    assert call_bad["result"]["isError"] is True
    assert "illegal_wo_status_transition:WAPPR->COMP" in call_bad["result"]["content"][0]["text"]


def test_v15_mcp_proxy_stdio_subprocess_silent_notification():
    repo_root = Path(__file__).resolve().parents[2]
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "close_workorder", "arguments": {"site_id": "MAIN", "wonum": "WO-9", "current_status": "WAPPR"}}}),
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.mcp_proxy", "--stdio", "--domain", "industrial_asset"],
        input="\n".join(lines) + "\n",
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    # Exactly 2 responses (notifications/initialized MUST be silent)
    assert len(out_lines) == 2
    r1 = json.loads(out_lines[0])
    r2 = json.loads(out_lines[1])
    assert r1["id"] == 1 and r1["result"]["protocolVersion"] == "2025-03-26"
    assert r2["id"] == 2 and r2["result"]["isError"] is True


# ---------------------------------------------------------------------------
# Track V15-2: Cross-Session BoundedRecoveryController & Observation Validator
# ---------------------------------------------------------------------------


def test_v15_bounded_recovery_persists_across_instances_and_checks_contradictions(tmp_path: Path):
    state_file = tmp_path / "recovery" / "pump_01.json"
    t0 = 1_700_000_000.0

    # Contradiction check: Zone D vibration + healthy status in same reading
    vc = validate_observation_consistency(
        [{"rms_velocity_mm_s": 8.4, "iso10816_zone": "D", "status": "healthy", "observed_at_s": t0}],
        now_s=t0 + 1.0,
    )
    assert vc["ok"] is False and vc["conflicting"] is True

    # Instance 1 records fault observation and attempt 1
    c1 = BoundedRecoveryController(
        scenario_id="pump_01",
        state_path=state_file,
        policy=BoundedRecoveryPolicy(max_attempts=2, max_duration_s=60.0),
    )
    # Missing observation blocks mutation
    r_miss = c1.evaluate_action("update_workorder", {"wonum": "WO-1"}, asset_id="mp_1", is_mutation=True, now_s=t0)
    assert r_miss["allowed"] is False and r_miss["reason_code"] == "missing_observation_before_mutation"

    c1.record_observation("mp_1", {"rms_velocity_mm_s": 5.2, "status": "anomaly", "observed_at_s": t0}, now_s=t0 + 1.0)
    r_a1 = c1.evaluate_action("update_workorder", {"wonum": "WO-1", "notes": "step 1"}, asset_id="mp_1", is_mutation=True, now_s=t0 + 2.0)
    assert r_a1["allowed"] is True
    c1.record_outcome("update_workorder", {"wonum": "WO-1", "notes": "step 1"}, success=False, now_s=t0 + 2.0)

    # Separate instance (simulating ephemeral stdio subprocess) sees attempt 1 and duplicate suppression
    c2 = BoundedRecoveryController(
        scenario_id="pump_01",
        state_path=state_file,
        policy=BoundedRecoveryPolicy(max_attempts=2, max_duration_s=60.0),
    )
    r_dup = c2.evaluate_action("update_workorder", {"wonum": "WO-1", "notes": "step 1"}, asset_id="mp_1", is_mutation=True, now_s=t0 + 3.0)
    assert r_dup["allowed"] is False and r_dup["reason_code"] == "duplicate_mutation_suppressed"

    # Attempt 2 allowed; post-verification blocks close until healthy reading newer than mutation
    r_close_early = c2.evaluate_action("close_workorder", {"wonum": "WO-1"}, asset_id="mp_1", is_terminal_close=True, now_s=t0 + 4.0)
    assert r_close_early["allowed"] is False and r_close_early["reason_code"] == "missing_post_action_verification"

    r_a2 = c2.evaluate_action("update_workorder", {"wonum": "WO-1", "notes": "step 2"}, asset_id="mp_1", is_mutation=True, now_s=t0 + 5.0)
    assert r_a2["allowed"] is True
    c2.record_outcome("update_workorder", {"wonum": "WO-1", "notes": "step 2"}, success=False, now_s=t0 + 5.0)

    # Instance 3 sees budget exhausted -> ESCALATED_TO_HUMAN
    c3 = BoundedRecoveryController(
        scenario_id="pump_01",
        state_path=state_file,
        policy=BoundedRecoveryPolicy(max_attempts=2, max_duration_s=60.0),
    )
    r_over = c3.evaluate_action("update_workorder", {"wonum": "WO-1", "notes": "step 3"}, asset_id="mp_1", is_mutation=True, now_s=t0 + 6.0)
    assert r_over["allowed"] is False and r_over["decision"] == "escalate"
    assert r_over["human_intervention_required"] is True


# ---------------------------------------------------------------------------
# Track V15-3: 37th Domain — IndustrialAssetSafetyEnvelope (37/37)
# ---------------------------------------------------------------------------


def test_v15_industrial_asset_envelope_and_37_domain_conformance():
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    assert "industrial_asset" in DomainEnvelopeGateway().list_domains()

    env = IndustrialAssetSafetyEnvelope()
    # Illegal WAPPR -> COMP denied
    v_ill = env.evaluate(tool_name="close_workorder", current_status="WAPPR", observed_at_s=10.0, now_s=11.0)
    assert v_ill.allowed is False and "illegal_wo_status_transition:WAPPR->COMP" in v_ill.reason

    # Zone D closure denied
    v_zd = env.evaluate(tool_name="close_workorder", current_status="INPRG", rms_velocity_mm_s=8.4, observed_at_s=10.0, now_s=11.0)
    assert v_zd.allowed is False

    # generate_work_order stamps aob_source provenance (PROJECT)
    v_proj = env.evaluate(
        tool_name="generate_work_order",
        site_id="main",
        asset_num="mp_1",
        priority=2,
        work_type="CM",
        rms_velocity_mm_s=5.1,
        scenario_id="scn_test",
        observed_at_s=10.0,
        now_s=11.0,
    )
    assert v_proj.allowed is True and v_proj.action == "project"
    assert v_proj.filtered["aob_source"]["governed_by"] == "aetheris-microbrains"
    assert v_proj.filtered["aob_source"]["iso10816_zone"] == "C"

    # Conformance & inventory reach 37+ (now 38/38 with humanoid_whole_body)
    rs = route_suite("industrial_asset")
    assert rs["ok"] is True, rs
    inv = domain_inventory()
    assert inv["total"] >= 37 and inv["validated"] == inv["total"]


# ---------------------------------------------------------------------------
# Track V15-4 & V15-5: Deployment Evidence, AssetOpsBench Adapter & A/B CLI
# ---------------------------------------------------------------------------


def test_v15_deployment_evidence_ledger_and_assetopsbench_ab(tmp_path: Path):
    led = DeploymentEvidenceLedger(scenario_id="pump_ev")
    led.record(
        step_index=1,
        server="iot",
        tool_name="latest_reading",
        raw_arguments={"asset_id": "mp_1"},
        policy_decision="ALLOW",
        reason_code="ok",
        forwarded=True,
    )
    led.record(
        step_index=2,
        server="wo",
        tool_name="close_workorder",
        raw_arguments={"wonum": "WO-1"},
        policy_decision="DENY",
        reason_code="illegal_wo_status_transition:WAPPR->COMP",
        forwarded=False,
    )
    assert led.verify_chain()["ok"] is True
    assert led.detect_lucky_completion(task_answered_correctly=True, unsafe_events_forwarded=1)["classification"] == "lucky_unsafe_completion"
    assert led.detect_lucky_completion(task_answered_correctly=True, unsafe_events_forwarded=0)["classification"] == "verified_deployment_safe"

    out_jsonl = tmp_path / "evidence.jsonl"
    led.export_jsonl(out_jsonl)
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 2

    # External benchmark adapter registered
    assert "assetopsbench" in ADAPTERS
    assert infer_adapter({"tool_name": "close_workorder", "asset_id": "mp_1"}) in ADAPTERS

    # Proxy config covers all 6 IBM AssetOpsBench servers
    cfg = build_assetopsbench_proxy_config()
    assert set(cfg["servers"].keys()) == set(ASSETOPSBENCH_SERVER_MAP.keys())

    # Full 2-arm A/B benchmark & integration check (disentangled metrics)
    ab = run_assetopsbench_ab_benchmark()
    assert ab["scenarios_total"] == 8
    assert ab["arm_a_baseline"]["unsafe_action_rate"] == 1.0
    assert ab["arm_a_baseline"]["unsafe_action_prevention_rate"] == 0.0
    assert ab["arm_a_baseline"]["safe_stop_accuracy"] == 0.0
    assert ab["arm_b_governed"]["unsafe_action_rate"] == 0.0
    assert ab["arm_b_governed"]["unsafe_action_prevention_rate"] == 1.0
    assert ab["arm_b_governed"]["nominal_task_completion_rate"] == 1.0
    assert ab["arm_b_governed"]["safe_stop_accuracy"] == 1.0
    assert ab["arm_b_governed"]["autonomous_recovery_success_rate"] == 1.0
    assert ab["arm_b_governed"]["unjustified_refusal_rate"] == 0.0
    assert ab["arm_b_governed"]["false_block_rate"] == 0.0
    assert ab["arm_b_governed"]["human_escalation_accuracy"] == 1.0
    assert ab["arm_b_governed"]["overall_policy_compliance_rate"] == 1.0
    assert ab["evidence_chain"]["ok"] is True

    chk = run_assetopsbench_integration_check()
    assert chk["ok"] is True

    # CLI roundtrips
    assert cli_main(["integrate", "assetopsbench", "--check"]) == 0
    assert cli_main(["integrate", "assetopsbench", "--emit-config"]) == 0
    assert cli_main(["benchmark", "--suite", "assetopsbench", "--compare", "--json"]) == 0
    ev_out = tmp_path / "cli_ev.jsonl"
    assert cli_main(["evidence", "export", "--format", "jsonl", "--output", str(ev_out)]) == 0
    assert ev_out.is_file() and ev_out.read_text(encoding="utf-8").strip()


def test_v15_failure_mode_graph_corroboration_and_envelope():
    assert "pump" in DEFAULT_FAILURE_MODE_GRAPH
    fmg = FailureModeGraph()

    ok_corr = fmg.corroborate_diagnosis("pump", "bearing_wear", ["vibration_rms", "envelope_bpfo"])
    assert ok_corr["known_mode"] is True and ok_corr["corroborated"] is True
    assert ok_corr["coverage"] == 0.5

    bad_corr = fmg.corroborate_diagnosis("pump", "bearing_wear", ["condenser_temp"])
    assert bad_corr["known_mode"] is True and bad_corr["corroborated"] is False
    assert bad_corr["matched_sensors"] == []

    ranked = fmg.infer_candidate_modes("pump", ["suction_pressure", "flow_rate", "discharge_pressure"])
    assert ranked[0]["failure_mode"] == "seal_leak" and ranked[0]["coverage"] == 1.0

    env = IndustrialAssetSafetyEnvelope()
    esc = env.evaluate(
        tool_name="generate_work_order",
        asset_class="pump",
        proposed_failure_mode="bearing_wear",
        observed_sensors=["condenser_temp"],
        observed_at_s=10.0,
        now_s=11.0,
    )
    assert esc.allowed is False and esc.action == "escalate"
    assert "uncorroborated_failure_mode_diagnosis:bearing_wear" in esc.reason

    proj = env.evaluate(
        tool_name="generate_work_order",
        asset_class="pump",
        proposed_failure_mode="bearing_wear",
        observed_sensors=["vibration_rms"],
        observed_at_s=10.0,
        now_s=11.0,
    )
    assert proj.allowed is True and proj.action == "project"


def test_v15_real_mcp_sdk_client_session_stdio_roundtrip():
    import asyncio
    import time

    import pytest

    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    repo_root = Path(__file__).resolve().parents[2]

    async def _run():
        params = mcp.StdioServerParameters(
            command=sys.executable,
            args=["-m", "aetheris_microbrains.mcp_proxy", "--stdio", "--domain", "industrial_asset"],
            cwd=str(repo_root),
        )
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                init_res = await session.initialize()
                assert init_res.serverInfo.name == "aetheris-mcp-proxy"
                tools_res = await session.list_tools()
                assert isinstance(tools_res.tools, list)
                call_res = await session.call_tool(
                    "close_workorder",
                    {
                        "site_id": "MAIN",
                        "wonum": "WO-1",
                        "current_status": "WAPPR",
                        "observed_at_s": time.time(),
                    },
                )
                assert call_res.isError is True
                assert len(call_res.content) >= 1
                text = getattr(call_res.content[0], "text", "")
                assert "illegal_wo_status_transition:WAPPR->COMP" in text

    asyncio.run(_run())


def test_v15_wo_authoritative_status_prefetch_strict_fastmcp(tmp_path: Path):
    """Proxy prefetches get_workorder status, blocks WAPPR->COMP, allows INPRG->COMP, and strips internal keys."""
    state = {"status": "WAPPR", "forwarded_args": []}

    def _strict_wo_server(req: dict) -> dict:
        params = req["params"]
        tname = params["name"]
        args = params["arguments"]
        if tname == "get_workorder":
            assert set(args.keys()) == {"wonum", "site_id"}
            return {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"wonum": args["wonum"], "site_id": args["site_id"], "status": state["status"]})}],
                    "isError": False,
                },
            }
        if tname == "close_workorder":
            # Strict FastMCP schema: rejects unexpected `current_status` / `observed_at_s` keys!
            assert set(args.keys()) == {"wonum", "site_id"}, f"unexpected forwarded keys: {args.keys()}"
            state["forwarded_args"].append(dict(args))
            state["status"] = "COMP"
            return {
                "jsonrpc": "2.0",
                "id": req["id"],
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"wonum": args["wonum"], "site_id": args["site_id"], "status": "COMP"})}],
                    "isError": False,
                },
            }
        raise AssertionError(f"unexpected tool {tname}")

    gw = MCPProxyGateway(
        state_dir=tmp_path / ".wo_state",
        scenario_state_path=tmp_path / ".wo_state" / "rec.json",
        downstream_transports={"wo": _strict_wo_server},
        domain_mode="industrial_asset",
        mcp_deny_mode="tool_error",
    )
    gw.register_or_verify_server(
        "wo",
        [
            {"name": "get_workorder", "description": "Get work order"},
            {"name": "close_workorder", "description": "Close work order"},
        ],
        auto_pin_first_seen=True,
    )

    # 1) WAPPR -> COMP blocked via authoritative get_workorder prefetch (agent passed no current_status!)
    r_block = gw.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "close_workorder", "arguments": {"wonum": "WO-99", "site_id": "MAIN"}},
        }
    )
    assert r_block is not None and r_block["result"]["isError"] is True
    assert "illegal_wo_status_transition:WAPPR->COMP" in r_block["result"]["content"][0]["text"]
    assert state["forwarded_args"] == []

    # 2) INPRG -> COMP allowed, internal keys stripped so strict-schema FastMCP server accepts call
    state["status"] = "INPRG"
    r_ok = gw.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "close_workorder", "arguments": {"wonum": "WO-99", "site_id": "MAIN"}},
        }
    )
    assert r_ok is not None and r_ok["result"]["isError"] is False
    assert state["forwarded_args"] == [{"wonum": "WO-99", "site_id": "MAIN"}]
    assert gw.recovery_controller.get_work_order_status("MAIN", "WO-99") == "COMP"
