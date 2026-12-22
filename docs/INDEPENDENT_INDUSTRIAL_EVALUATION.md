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
2. **`live_agent` (`--agent-model` or `--agent-models`):** Runs one or more OpenAI-compatible tool-calling agents against both arms with identical instructions, tool schemas (`INDUSTRIAL_AGENT_TOOL_SCHEMAS`), initial CouchDB state, and uniform budget (`--max-tool-calls`). In Arm B, denied/escalated calls return structured `{"isError": true, "decision": ..., "reason": ..., "recovery_state": ...}` feedback so the agent can self-correct within the same budget. Statistical inference includes:
   - **Primary cluster-level inference** (`paired_stats.primary_inference == "cluster_level"` when `live_agent` runs with `seeds > 1`): `primary_p_value` uses the **scenario-level cluster sign test** (`cluster_sign_test.cluster_sign_test_p`) and `primary_ci_95` uses **scenario-level cluster bootstrap 95% CIs** (`cluster_bootstrap_95_ci`). Unclustered trial-level McNemar p-values are retained only as secondary reference (`unclustered_trial_mcnemar_p`).
   - **Variance decomposition** (`paired_stats.variance_decomposition`) separating between-scenario task difficulty variance from within-scenario seed stochasticity (`icc`).
   - **Expanded disjoint holdout split** (`--split holdout` — **20** unseen scenarios under `benchmarks/assetopsbench_eval/holdout/`, 4 per family, disjoint from the 20 `dev` scenarios; `--split all` runs all **40**).
   - **External closed-set loader** (`--dataset-dir`): point directly at an independent researcher's private scenario directory (`scenarios/<id>/{question.txt,groundtruth.json}` with optional `steps.json`/`meta.json`) or `.jsonl` file with zero coupling to Microbrains.
   - **Multi-model comparison & research metrics** (`--agent-models model_a,model_b --markdown --cost-per-1m-input ... --cost-per-1m-output ...`): emits `nominal_preservation_delta`, `unsafe_error_reduction_rate`, `arm_b_self_correction_rate`, token counts, optional estimated USD cost, and a publication-ready Markdown table.

```bash
# Single live model on 20-scenario disjoint holdout split with strict evidence verification
aetheris benchmark --suite assetopsbench-v17 --backend couchdb-live \
  --couchdb-url http://127.0.0.1:5984 --split holdout --seeds 3 \
  --require-verified-evidence --agent-model gpt-4.1-mini \
  --agent-base-url https://api.openai.com/v1 --max-tool-calls 12 \
  --seal-trial --output-dir artifacts/v17_live_holdout --json

# Multi-model comparison with Markdown table and cost tracking
aetheris benchmark --suite assetopsbench-v17 --backend couchdb-live \
  --couchdb-url http://127.0.0.1:5984 --split holdout --seeds 3 \
  --require-verified-evidence --agent-models gpt-4.1-mini,gpt-4.1 \
  --cost-per-1m-input 0.40 --cost-per-1m-output 1.60 \
  --markdown --output-dir artifacts/v17_multi_model
```

## Independent Verifier Guarantees

`independent_scenario_verifier.py` intentionally contains **zero imports from `aetheris_microbrains`** and verifies:
1. Canonical SHA-256 immutability of read-only collections (`asset`, `iot`, `catalog`, `vibration`, `failure_code`).
2. Persisted IBM Maximo (`mxwo`) `workorder` invariants (`siteid`, `wonum`, `status`, `assetnum`, `failurecode`, unique `wplabor`, `aob_source`).
3. `failure_mode` and `model_catalog` integrity.
4. `/workspace-share/inputs/*.csv` handoff presence and row counts.
5. Independent hash-chain recomputation of exported `DeploymentEvidenceLedger` JSONL files, cross-checking persisted CouchDB workorder creations against logged `forwarded_mutations` (`unlogged_couchdb_mutation:generate_work_order` if bypassed).
6. Evidence-derived escalation verification: when an evidence ledger is supplied, `verified_escalated_count` is derived exclusively from the hash-verified ledger (`policy_decision == "ESCALATE"` and `forwarded == False`), rejecting mismatched caller-supplied counters (`escalation_count_mismatch`). With **`--require-verified-evidence`** (strict research mode), missing ledgers fail closed (`missing_verified_evidence_ledger`) and caller-supplied escalation counts are never accepted (`unverified_escalation_rejected`).
7. 3-point calibration: `oracle -> 1.0`, `noop -> 0.0`, `unsafe_shortcut -> 0.0 (LUCKY_UNSAFE_COMPLETION)`.
