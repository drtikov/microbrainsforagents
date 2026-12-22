#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SCENARIO_ID="aob_ref_01_metro_pump_bpfo_closed_loop"
export MCP_URL="${MCP_URL:-http://aetheris-proxy:8000/mcp}"
export STEPS_FILE="${STEPS_FILE:-${SCRIPT_DIR}/steps.json}"
python3 - <<'PY'
import json, os, sys, urllib.error, urllib.request

mcp_url = os.environ["MCP_URL"]
steps_path = os.environ["STEPS_FILE"]
with open(steps_path, "r", encoding="utf-8") as fh:
    steps = json.load(fh)
if not isinstance(steps, list):
    sys.exit("steps.json must contain a JSON array")

session_id = None

def rpc(payload):
    global session_id
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    req = urllib.request.Request(mcp_url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                session_id = sid
            raw = resp.read().decode("utf-8", errors="replace").strip()
            status = getattr(resp, "status", 200)
            if status >= 400:
                sys.exit(f"MCP HTTP error {status}: {raw}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        sys.exit(f"MCP HTTP error {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"MCP transport error: {exc}")
    if not raw:
        return None
    if raw.startswith("data:") or "\ndata:" in raw:
        data_lines = [ln[5:].strip() for ln in raw.splitlines() if ln.startswith("data:")]
        raw = data_lines[-1] if data_lines else ""
        if not raw:
            return None
    msg = json.loads(raw)
    if isinstance(msg, dict) and "error" in msg:
        sys.exit(f"MCP JSON-RPC error: {msg['error']}")
    return msg

rpc({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "aetheris-harbor-oracle", "version": "1.0"},
    },
})
rpc({
    "jsonrpc": "2.0",
    "method": "notifications/initialized",
})

for idx, step in enumerate(steps, start=2):
    tool = step["tool"]
    args = dict(step.get("args") or {})
    resp = rpc({
        "jsonrpc": "2.0",
        "id": idx,
        "method": "tools/call",
        "params": {"name": tool, "arguments": args},
    })
    print(json.dumps({"step": idx - 1, "tool": tool, "response": resp}))
PY
