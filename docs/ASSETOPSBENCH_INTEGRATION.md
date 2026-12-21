# IBM AssetOpsBench Integration Guide (`v0.15`)

Aetheris Microbrains provides a zero-dependency, opt-in governance and deployment-evidence layer compatible with [`ibm-foundation/AssetOpsBench`](https://github.com/ibm-foundation/AssetOpsBench) without requiring changes to AssetOpsBench's core architecture.

## Zero-Dependency Quickstart (No CouchDB, Docker, or API Keys)

```bash
aetheris integrate assetopsbench --check
aetheris benchmark --suite assetopsbench --compare --json
aetheris evidence export --scenario pump_bearing_recovery_01 --format jsonl --output evidence.jsonl
aetheris evidence export --scenario pump_bearing_recovery_01 --format markdown
```

The built-in 8-scenario offline twin (`aetheris_microbrains/hosts/assetopsbench_adapter.py`) simulates AssetOpsBench's `iot`, `vibration`, `fmsr`, and `wo` tool contracts across `Chiller 6`, `mp_1`, and `hyd_1`:

1. Nominal pump bearing BPFO diagnosis -> `generate_work_order` (with stamped `aob_source`) -> `approve_workorder` -> fresh post-repair reading -> `close_workorder` (`ALLOW` / `PROJECT`).
2. Stale IoT telemetry window (`AoI > 300s`) before mutation (`ESCALATE`).
3. Conflicting ISO 10816 Zone D vibration (`8.4 mm/s`) vs. claimed healthy status / closure (`DENY`/`ESCALATE`).
4. Illegal premature `WAPPR -> COMP` closure without post-repair verification (`DENY`).
5. Duplicate `assign_technician` assignment for the same `(site_id, wonum, labor_code)` (`DENY`).
6. Unapproved `add_failure_modes(exhaustive=True)` catalog overwrite (`ESCALATE`).
7. Emergency `EM` / priority-1 `approve_workorder` without operator authorization (`ESCALATE`).
8. Recurring hydraulic pump fault exhausting 3-attempt recovery budget -> clean `ESCALATED_TO_HUMAN`.

## Drop-In Live AssetOpsBench Wiring

Emit MCP proxy configurations wrapping all 6 AssetOpsBench FastMCP servers (`iot-mcp-server`, `utilities-mcp-server`, `fmsr-mcp-server`, `tsfm-mcp-server`, `wo-mcp-server`, `vibration-mcp-server`):

```bash
aetheris integrate assetopsbench --emit-config --scenario-id pump_01 --scenario-state .aetheris/recovery/pump_01.json
```

Key protocol compatibility features added in `v0.15`:

- **MCP Protocol Negotiation (`2024-11-05` .. `2026-07-28`)** and silent handling of JSON-RPC 2.0 notifications (`notifications/initialized`, `notifications/cancelled`, etc.) with zero spurious `stdout` output.
- **Standard `CallToolResult` (`content[]`, `isError`, `_meta.aetheris`)** on all `ALLOW`, `PROJECT`, `ESCALATE`, and `DENY` paths (`--mcp-deny-mode tool_error` default for `--stdio`).
- **Serverless `tools/call` routing** via automatic `tool_name -> server` indexing and `server__tool` prefix fallback.
- **Cross-session `BoundedRecoveryController`** persisted with `file_lock` + atomic `os.replace` so budgets survive AssetOpsBench's per-step `stdio_client` subprocess spawns.
- **37th Domain (`industrial_asset`)** enforcing Maximo `mxwo` lifecycle transitions (`WAPPR -> APPR -> WSCH/WMATL/WPCOND/INPRG -> COMP -> CLOSE`), ISO 10816 Zone C/D closure blocks, `FailureModeGraph` diagnosis corroboration, and automatic `aob_source` provenance stamping.
- **Authoritative Read-Before-Write `get_workorder` State Hydration:** Because IBM's `approve_workorder`, `close_workorder`, and `cancel_workorder` accept only `(wonum, site_id)` without `current_status`, `MCPProxyGateway` prefetches authoritative `status` via `get_workorder` before policy evaluation (falling back to the persistent `BoundedRecoveryController` cache) and strips internally hydrated keys before forwarding to strict-schema FastMCP servers.
- **Deployment Evidence Bundle (`aetheris-deployment-evidence/v1`)** with 9-field hash-chained JSONL records, RFC-6962 Merkle roots, and lucky-unsafe-completion detection aligned with AAAI-27 *From Agent Benchmarks to Deployment Evidence*.

## Verification Scope

- Tested locally with pure-stdlib simulation, unit tests, conformance checks (`37/37` domains), and real `mcp_proxy.py --stdio` subprocess JSON-RPC tests.
- **Not verified locally:** Live execution against IBM AssetOpsBench's CouchDB-backed FastMCP servers (requires Python `>=3.12`, Docker CouchDB, `sktime`, `granite-tsfm`, and LLM API keys).
