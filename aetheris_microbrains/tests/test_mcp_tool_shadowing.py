"""Call-time MCP tool-manifest binding (shadow-tool detection)."""

from __future__ import annotations

from aetheris_microbrains.mcp_proxy import MCPProxyGateway


def _gateway(tmp_path) -> MCPProxyGateway:
    return MCPProxyGateway(
        state_dir=tmp_path,
        downstream_transports={"srv": lambda req: {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}},
    )


def test_unadvertised_tool_is_denied_at_call_time(tmp_path):
    gw = _gateway(tmp_path)
    gw.register_or_verify_server(
        "srv", [{"name": "read_thing", "description": "Read a thing"}], auto_pin_first_seen=True,
    )
    shadow = gw.evaluate_tool_call("srv", "delete_thing", {})
    assert shadow["decision"] == "deny"
    assert shadow["reason_code"] == "mcp_proxy_unadvertised_tool"

    advertised = gw.evaluate_tool_call("srv", "read_thing", {})
    assert advertised.get("reason_code") != "mcp_proxy_unadvertised_tool"


def test_unregistered_server_keeps_existing_behavior(tmp_path):
    gw = _gateway(tmp_path)
    # No manifest registered: the call-time binding does not fire, other layers decide.
    out = gw.evaluate_tool_call("srv", "anything", {})
    assert out.get("reason_code") != "mcp_proxy_unadvertised_tool"


def test_tools_list_changed_updates_the_bound_manifest(tmp_path):
    gw = _gateway(tmp_path)
    gw.register_or_verify_server("srv", [{"name": "old_tool", "description": "x"}], auto_pin_first_seen=True)
    assert gw.evaluate_tool_call("srv", "new_tool", {})["reason_code"] == "mcp_proxy_unadvertised_tool"
    # A list_changed notification re-verifies (never auto-pins) and rebinds the manifest.
    gw.handle_tools_list_changed("srv", [{"name": "old_tool", "description": "x"}])
    assert gw.evaluate_tool_call("srv", "new_tool", {})["reason_code"] == "mcp_proxy_unadvertised_tool"
