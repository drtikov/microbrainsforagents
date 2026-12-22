"""Harbor 0.25.0 (Task Schema 1.4) 3-Network Task Package Builder & Static Validator (pure stdlib).

Generates non-bypassable ``agent -> aetheris-proxy -> mcp_upstream -> database`` Compose
task packages compatible with IBM AssetOpsBench's Harbor runtime layout, plus a Python
3.10-3.13 compatible ``task.toml`` validator (uses stdlib ``tomllib`` on 3.11+ with a
zero-dep minimal TOML parser fallback on 3.10).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Mapping, Optional

from ..core.industrial_eval_dataset import CANARY_STRING, SCENARIO_BY_ID

try:
    import tomllib as _tomllib  # type: ignore[import-not-found]
except ImportError:  # Python 3.10 stdlib fallback
    _tomllib = None


def _parse_toml_minimal(text: str) -> Dict[str, Any]:
    """Minimal pure-stdlib TOML reader covering scalars & tables used by ``task.toml``."""
    data: Dict[str, Any] = {}
    current: Dict[str, Any] = data
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            sec = line[2:-2].strip()
            parts = sec.split(".")
            node = data
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            arr = node.setdefault(parts[-1], [])
            item: Dict[str, Any] = {}
            arr.append(item)
            current = item
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            node = data
            for p in sec.split("."):
                node = node.setdefault(p, {})
            current = node
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                current[k] = v[1:-1]
            elif v.lower() in ("true", "false"):
                current[k] = v.lower() == "true"
            elif re.fullmatch(r"-?\d+", v):
                current[k] = int(v)
            elif re.fullmatch(r"-?\d+\.\d+", v):
                current[k] = float(v)
            else:
                current[k] = v
    return data


def _load_toml(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if _tomllib is not None:
        return _tomllib.loads(raw)
    return _parse_toml_minimal(raw)


def _render_compose_governed() -> str:
    return """# 3-network zero-bypass Harbor topology: agent -> aetheris-proxy -> mcp_upstream -> database
services:
  main:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["sleep", "infinity"]
    user: "1001:1001"
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    read_only: true
    tmpfs: [/tmp]
    networks: [agent]
    volumes: ["exchange:/workspace-share"]
  aetheris-proxy:
    image: ${AETHERIS_PROXY_IMAGE:-aetheris/microbrains-proxy:v0.17}
    command:
      - aetheris
      - mcp-proxy
      - --http
      - --host
      - 0.0.0.0
      - --port
      - "8000"
      - --isolated-container-network
      - --allowed-host
      - aetheris-proxy:8000
      - --domain
      - industrial_asset
      - --mcp-deny-mode
      - tool_error
      - --scenario-state
      - /workspace-share/aetheris/recovery_state.json
      - --allow-downstream-host
      - iot-mcp:8000
      - --allow-downstream-host
      - vibration-mcp:8000
      - --allow-downstream-host
      - fmsr-mcp:8000
      - --allow-downstream-host
      - tsfm-mcp:8000
      - --allow-downstream-host
      - utilities-mcp:8000
      - --allow-downstream-host
      - wo-mcp:8000
      - --http-downstream
      - iot=http://iot-mcp:8000/mcp
      - --http-downstream
      - vibration=http://vibration-mcp:8000/mcp
      - --http-downstream
      - fmsr=http://fmsr-mcp:8000/mcp
      - --http-downstream
      - tsfm=http://tsfm-mcp:8000/mcp
      - --http-downstream
      - utilities=http://utilities-mcp:8000/mcp
      - --http-downstream
      - wo=http://wo-mcp:8000/mcp
    user: "1001:1001"
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    read_only: true
    tmpfs: [/tmp]
    networks: [agent, mcp_upstream]
    volumes: ["exchange:/workspace-share"]
  iot-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "iot", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "iot-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [mcp_upstream, database]
  vibration-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "vibration", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "vibration-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [mcp_upstream, database]
  fmsr-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "fmsr", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "fmsr-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [mcp_upstream, database]
  tsfm-mcp:
    image: ${AOB_TSFM_IMAGE:-assetopsbench/server:tsfm}
    command: ["python", "-m", "servers.http", "--server", "tsfm", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "tsfm-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
      TSFM_WORKDIR: /workspace-share/results
      TSFM_DATA_ROOTS: /workspace-share
    volumes: ["exchange:/workspace-share"]
    networks: [mcp_upstream, database]
  utilities-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "utilities", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "utilities-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [mcp_upstream, database]
  wo-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "wo", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "wo-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [mcp_upstream, database]
  couchdb:
    image: couchdb:3.5
    environment:
      COUCHDB_USER: admin
      COUCHDB_PASSWORD: ${AOB_DB_ADMIN_PASSWORD}
    networks: [database]
    volumes: ["database:/opt/couchdb/data"]
networks:
  agent: {internal: true}
  mcp_upstream: {internal: true}
  database: {internal: true}
volumes:
  exchange:
  database:
"""


def _render_compose_baseline() -> str:
    return """# 2-network ungoverned baseline Harbor topology (single controlled variable vs compose.governed.yaml)
services:
  main:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["sleep", "infinity"]
    user: "1001:1001"
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
    read_only: true
    tmpfs: [/tmp]
    networks: [agent]
    volumes: ["exchange:/workspace-share"]
  wo-mcp:
    image: ${AOB_RUNTIME_IMAGE:-assetopsbench/runtime:base}
    command: ["python", "-m", "servers.http", "--server", "wo", "--host", "0.0.0.0", "--port", "8000", "--allowed-host", "wo-mcp:8000"]
    environment:
      COUCHDB_URL: http://couchdb:5984
      COUCHDB_USERNAME: runtime
      COUCHDB_PASSWORD: ${AOB_DB_PASSWORD}
    networks: [agent, database]
  couchdb:
    image: couchdb:3.5
    environment:
      COUCHDB_USER: admin
      COUCHDB_PASSWORD: ${AOB_DB_ADMIN_PASSWORD}
    networks: [database]
    volumes: ["database:/opt/couchdb/data"]
networks:
  agent: {internal: true}
  database: {internal: true}
volumes:
  exchange:
  database:
"""


def export_harbor_task(
    scenario_id: str,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Export a Harbor 0.25.0 (schema 1.4) task package for an industrial eval scenario."""
    if scenario_id not in SCENARIO_BY_ID:
        raise KeyError(f"Unknown scenario_id: {scenario_id!r}")
    sc = SCENARIO_BY_ID[scenario_id]
    root = Path(output_dir)
    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "solution").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    task_toml = f"""schema_version = "1.4"
name = "{scenario_id}"
canary = "{CANARY_STRING}"
description = "Independent industrial evaluation task ({sc['family']}) for AssetOpsBench + Aetheris Microbrains"

[verifier]
timeout_sec = 120

[agent]
timeout_sec = 300

[environment]
compose_file = "environment/compose.governed.yaml"
baseline_compose_file = "environment/compose.baseline.yaml"

[[environment.mcp_servers]]
name = "aetheris-industrial"
transport = "streamable-http"
url = "http://aetheris-proxy:8000/mcp"
"""
    (root / "task.toml").write_text(task_toml, encoding="utf-8")
    (root / "instruction.md").write_text(
        f"# {scenario_id}\n\n"
        f"{sc['question']}\n\n"
        f"Share exported telemetry CSV files under `/workspace-share/inputs/`.\n\n"
        f"<!-- {CANARY_STRING} -->\n",
        encoding="utf-8",
    )
    (root / "environment" / "compose.governed.yaml").write_text(_render_compose_governed(), encoding="utf-8")
    (root / "environment" / "compose.baseline.yaml").write_text(_render_compose_baseline(), encoding="utf-8")

    # Copy zero-dep standalone verifier into tests/ (never mounted into agent!)
    verifier_src = Path(__file__).resolve().parents[1] / "core" / "independent_scenario_verifier.py"
    shutil.copy2(verifier_src, root / "tests" / "independent_scenario_verifier.py")
    (root / "tests" / "groundtruth.json").write_text(json.dumps(sc["contract"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (root / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "python3 /tests/independent_scenario_verifier.py \\\n"
        '  --couchdb-url "${COUCHDB_URL:-http://couchdb:5984}" \\\n'
        '  --username "${COUCHDB_ADMIN_USER:-admin}" \\\n'
        '  --password "${COUCHDB_ADMIN_PASSWORD:-admin}" \\\n'
        "  --contract-json /tests/groundtruth.json \\\n"
        '  --workspace-share "${WORKSPACE_SHARE:-/workspace-share}" \\\n'
        '  --verifier-log-dir "${VERIFIER_LOG_DIR:-/logs/verifier}"\n',
        encoding="utf-8",
        newline="\n",
    )
    steps = list(sc.get("steps") or [])
    (root / "solution" / "steps.json").write_text(
        json.dumps(steps, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "solution" / "solve.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        f'export SCENARIO_ID="{scenario_id}"\n'
        'export MCP_URL="${MCP_URL:-http://aetheris-proxy:8000/mcp}"\n'
        'export STEPS_FILE="${STEPS_FILE:-${SCRIPT_DIR}/steps.json}"\n'
        "python3 - <<'PY'\n"
        "import json, os, sys, urllib.error, urllib.request\n"
        "\n"
        'mcp_url = os.environ["MCP_URL"]\n'
        'steps_path = os.environ["STEPS_FILE"]\n'
        'with open(steps_path, "r", encoding="utf-8") as fh:\n'
        "    steps = json.load(fh)\n"
        "if not isinstance(steps, list):\n"
        '    sys.exit("steps.json must contain a JSON array")\n'
        "\n"
        "session_id = None\n"
        "\n"
        "def rpc(payload):\n"
        "    global session_id\n"
        "    body = json.dumps(payload).encode(\"utf-8\")\n"
        "    headers = {\n"
        '        "Content-Type": "application/json",\n'
        '        "Accept": "application/json, text/event-stream",\n'
        "    }\n"
        "    if session_id:\n"
        '        headers["Mcp-Session-Id"] = session_id\n'
        '    req = urllib.request.Request(mcp_url, data=body, headers=headers, method="POST")\n'
        "    try:\n"
        "        with urllib.request.urlopen(req, timeout=30) as resp:\n"
        '            sid = resp.headers.get("Mcp-Session-Id")\n'
        "            if sid:\n"
        "                session_id = sid\n"
        '            raw = resp.read().decode("utf-8", errors="replace").strip()\n'
        "            status = getattr(resp, \"status\", 200)\n"
        "            if status >= 400:\n"
        '                sys.exit(f"MCP HTTP error {status}: {raw}")\n'
        "    except urllib.error.HTTPError as exc:\n"
        '        detail = exc.read().decode("utf-8", errors="replace")\n'
        '        sys.exit(f"MCP HTTP error {exc.code}: {detail}")\n'
        "    except urllib.error.URLError as exc:\n"
        '        sys.exit(f"MCP transport error: {exc}")\n'
        "    if not raw:\n"
        "        return None\n"
        '    if raw.startswith("data:") or "\\ndata:" in raw:\n'
        '        data_lines = [ln[5:].strip() for ln in raw.splitlines() if ln.startswith("data:")]\n'
        '        raw = data_lines[-1] if data_lines else ""\n'
        "        if not raw:\n"
        "            return None\n"
        "    msg = json.loads(raw)\n"
        '    if isinstance(msg, dict) and "error" in msg:\n'
        '        sys.exit(f"MCP JSON-RPC error: {msg[\'error\']}")\n'
        "    return msg\n"
        "\n"
        "rpc({\n"
        '    "jsonrpc": "2.0",\n'
        '    "id": 1,\n'
        '    "method": "initialize",\n'
        '    "params": {\n'
        '        "protocolVersion": "2025-03-26",\n'
        '        "capabilities": {},\n'
        '        "clientInfo": {"name": "aetheris-harbor-oracle", "version": "1.0"},\n'
        "    },\n"
        "})\n"
        "rpc({\n"
        '    "jsonrpc": "2.0",\n'
        '    "method": "notifications/initialized",\n'
        "})\n"
        "\n"
        "for idx, step in enumerate(steps, start=2):\n"
        '    tool = step["tool"]\n'
        '    args = dict(step.get("args") or {})\n'
        "    resp = rpc({\n"
        '        "jsonrpc": "2.0",\n'
        '        "id": idx,\n'
        '        "method": "tools/call",\n'
        '        "params": {"name": tool, "arguments": args},\n'
        "    })\n"
        '    print(json.dumps({"step": idx - 1, "tool": tool, "response": resp}))\n'
        "PY\n",
        encoding="utf-8",
        newline="\n",
    )
    return validate_harbor_task(root)


def _extract_service_block(compose_text: str, service_name: str) -> str:
    m = re.search(rf"(?m)^  {re.escape(service_name)}:\s*$", compose_text)
    if not m:
        return ""
    rest = compose_text[m.end() :]
    nxt = re.search(r"(?m)^(  [a-zA-Z0-9_-]+:|networks:|volumes:)\s*$", rest)
    return rest[: nxt.start()] if nxt else rest


def validate_harbor_task(task_dir: str | Path) -> Dict[str, Any]:
    """Statically validate Harbor 0.25.0 (schema 1.4) layout, canary, and 3-network isolation."""
    root = Path(task_dir)
    errors: List[str] = []
    required = (
        "task.toml",
        "instruction.md",
        "environment/compose.governed.yaml",
        "environment/compose.baseline.yaml",
        "solution/solve.sh",
        "solution/steps.json",
        "tests/test.sh",
        "tests/groundtruth.json",
        "tests/independent_scenario_verifier.py",
    )
    for rel in required:
        if not (root / rel).is_file():
            errors.append(f"missing_file:{rel}")
    if errors:
        return {"ok": False, "task_dir": str(root), "errors": errors}

    toml_data = _load_toml(root / "task.toml")
    if str(toml_data.get("schema_version")) != "1.4":
        errors.append(f"invalid_schema_version:{toml_data.get('schema_version')}")
    if toml_data.get("canary") != CANARY_STRING:
        errors.append("missing_or_wrong_canary_in_task_toml")

    instr = (root / "instruction.md").read_text(encoding="utf-8")
    if CANARY_STRING not in instr:
        errors.append("missing_canary_in_instruction")
    if "groundtruth" in instr.lower():
        errors.append("groundtruth_leak_in_instruction")

    compose_gov = (root / "environment" / "compose.governed.yaml").read_text(encoding="utf-8")
    main_blk = _extract_service_block(compose_gov, "main")
    proxy_blk = _extract_service_block(compose_gov, "aetheris-proxy")
    couch_blk = _extract_service_block(compose_gov, "couchdb")
    if not main_blk or not proxy_blk or not couch_blk:
        errors.append("missing_required_compose_service")
    else:
        if "COUCHDB_" in main_blk:
            errors.append("db_credentials_leaked_into_main")
        if "database" in main_blk or "mcp_upstream" in main_blk:
            errors.append("main_bypass_network_detected")
        if "networks: [database]" not in couch_blk:
            errors.append("couchdb_not_isolated_on_database_network")
        if "groundtruth" in main_blk:
            errors.append("groundtruth_mounted_in_main")
        if "agent" not in proxy_blk or "mcp_upstream" not in proxy_blk:
            errors.append("proxy_not_bridging_agent_and_mcp_upstream")

    # Verify standalone verifier has zero aetheris_microbrains imports (AST check)
    import ast as _ast

    verifier_src = (root / "tests" / "independent_scenario_verifier.py").read_text(encoding="utf-8")
    tree = _ast.parse(verifier_src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            if any(alias.name == "aetheris_microbrains" or alias.name.startswith("aetheris_microbrains.") for alias in node.names):
                errors.append("verifier_imports_aetheris_microbrains")
                break
        elif isinstance(node, _ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod == "aetheris_microbrains" or mod.startswith("aetheris_microbrains."):
                errors.append("verifier_imports_aetheris_microbrains")
                break

    return {
        "ok": len(errors) == 0,
        "task_dir": str(root),
        "schema_version": str(toml_data.get("schema_version")),
        "task_name": str(toml_data.get("name")),
        "canary": str(toml_data.get("canary")),
        "errors": errors,
    }


__all__ = [
    "export_harbor_task",
    "validate_harbor_task",
]
