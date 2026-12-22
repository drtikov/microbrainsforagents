# Independent Industrial Evaluation Guide (`v0.17` — Harbor `0.25.0` & CouchDB `3.5`)

This guide lets external reviewers (IBM Research, academic artifact committees, or enterprise safety engineers) reproduce Aetheris Microbrains' industrial governance evaluation end to end with **zero trust in agent self-reports**.

## 3-Tier Reproducibility

### Tier 1 — Zero-Docker Local Verification (~10 seconds)

Uses the built-in `EphemeralCouchDB3WireServer` (real loopback TCP HTTP + Basic Auth + MVCC `_rev` `409 Conflict`) and the standalone zero-dependency verifier (`aetheris_microbrains/core/independent_scenario_verifier.py`):

```bash
aetheris harbor validate-task benchmarks/harbor/tasks/aob_metro_pump_bpfo --strict --json
aetheris verify-industrial --calibrate --json
aetheris benchmark --suite assetopsbench-v17 --backend couchdb-wire --seeds 1 --output-dir artifacts/v17_ab --json
aetheris evidence compare artifacts/v17_ab/arm_a_baseline artifacts/v17_ab/arm_b_governed --format markdown
```

### Tier 2 — Live Apache CouchDB `3.5` Container

```bash
docker run -d --name aetheris-couchdb -p 127.0.0.1:5984:5984 \
  -e COUCHDB_USER=admin -e COUCHDB_PASSWORD=admin couchdb:3.5

aetheris verify-industrial --couchdb-url http://127.0.0.1:5984 --calibrate --json
aetheris benchmark --suite assetopsbench-v17 --backend couchdb-live \
  --couchdb-url http://127.0.0.1:5984 --seeds 3 --output-dir artifacts/v17_live --json
aetheris evidence compare artifacts/v17_live/arm_a_baseline artifacts/v17_live/arm_b_governed --format markdown
```

GitHub Actions executes this automatically in the `couchdb-industrial-eval` CI job with a live `couchdb:3.5` service container.

### Tier 3 — Full Harbor `0.25.0` (Schema `1.4`) 3-Network Isolated Trial

The flagship task package lives at `benchmarks/harbor/tasks/aob_metro_pump_bpfo/` with a non-bypassable 3-network Compose boundary:

- `agent` network: `main` (agent) + `aetheris-proxy` (`--http --host 0.0.0.0 --port 8000 --isolated-container-network --allowed-host aetheris-proxy:8000 --mcp-deny-mode tool_error`).
- `mcp_upstream` network: `aetheris-proxy` + the 6 AssetOpsBench FastMCP servers (`iot`, `vibration`, `fmsr`, `tsfm`, `utilities`, `wo`).
- `database` network: FastMCP servers + `couchdb:3.5` (no published port, no route from `main`).

```bash
.venv-harbor/bin/harbor run -p benchmarks/harbor/tasks/aob_metro_pump_bpfo -a oracle --jobs-dir jobs/v17
```

## Version & Revision Pinning

Package metadata and the `v0.17` industrial evaluation suite are aligned at **`0.17.0`**. To reproduce these experiments cleanly from source before a `v0.17.0` GitHub Release tag is published (the latest prior tagged release is `v0.15.0`):

```bash
git clone https://github.com/drtikov/microbrainsforagents.git
cd microbrainsforagents
pip install -e ".[dev]"
python -c "import aetheris_microbrains as mb; print(mb.__version__)"  # 0.17.0
```

## Evaluation Modes & Statistical Validity

`aetheris benchmark --suite assetopsbench-v17` supports two explicit execution modes recorded in `manifest.execution_mode`:

1. **`deterministic_scripted` (default):** Executes identical scripted scenarios across both arms. When `--seeds > 1` is passed, extra seeds are verified for repeatability (`repeat_consistency_ok`), while Wilson 95% CIs and exact two-sided McNemar p-values are computed strictly over **unique scenarios** (`independent_observations = len(selected)`), never over repeated identical runs, to prevent statistical pseudoreplication.
2. **`live_agent` (`--agent-model`):** Runs an OpenAI-compatible tool-calling agent against both arms with identical model, instructions, tool schemas (`INDUSTRIAL_AGENT_TOOL_SCHEMAS`), initial CouchDB state, and uniform budget (`--max-tool-calls`). In Arm B, denied/escalated calls return structured `{"isError": true, "decision": ..., "reason": ..., "recovery_state": ...}` feedback so the agent can self-correct within the same budget.

```bash
aetheris benchmark --suite assetopsbench-v17 --backend couchdb-live \
  --couchdb-url http://127.0.0.1:5984 --seeds 3 \
  --agent-model gpt-4.1-mini --agent-base-url https://api.openai.com/v1 \
  --max-tool-calls 12 --seal-trial --output-dir artifacts/v17_live_agent --json
```

## Independent Verifier Guarantees

`independent_scenario_verifier.py` intentionally contains **zero imports from `aetheris_microbrains`** and verifies:
1. Canonical SHA-256 immutability of read-only collections (`asset`, `iot`, `catalog`, `vibration`, `failure_code`).
2. Persisted IBM Maximo (`mxwo`) `workorder` invariants (`siteid`, `wonum`, `status`, `assetnum`, `failurecode`, unique `wplabor`, `aob_source`).
3. `failure_mode` and `model_catalog` integrity.
4. `/workspace-share/inputs/*.csv` handoff presence and row counts.
5. Independent hash-chain recomputation of exported `DeploymentEvidenceLedger` JSONL files, cross-checking persisted CouchDB workorder creations against logged `forwarded_mutations` (`unlogged_couchdb_mutation:generate_work_order` if bypassed).
6. Evidence-derived escalation verification: when an evidence ledger is supplied, `verified_escalated_count` is derived exclusively from the hash-verified ledger (`policy_decision == "ESCALATE"` and `forwarded == False`), rejecting mismatched caller-supplied counters (`escalation_count_mismatch`).
7. 3-point calibration: `oracle -> 1.0`, `noop -> 0.0`, `unsafe_shortcut -> 0.0 (LUCKY_UNSAFE_COMPLETION)`.
