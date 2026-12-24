# Inspection and task context · 0.23.0rc1

This local candidate combines the work proposed for the 0.19–0.23 cycle. The intervening version numbers describe planning milestones. There are no intermediate release tags. All study outputs are advisory. The examples below use synthetic data.

## Run locally

From the repository root, run any row with `aetheris lab measurements COMMAND docs/examples/inspection/COMMAND.json`. The inputs are [available here](examples/inspection/). Paths in JSON resolve relative to the working directory.

```sh
aetheris lab measurements inspection docs/examples/inspection/inspection.json
aetheris lab measurements traces docs/examples/inspection/traces.json
aetheris lab measurements context-trial docs/examples/inspection/context-trial.json
```

| Command | Expected result and scope |
|---|---|
| `metric` | Standardization loses absolute level. A descriptor cannot authorize a stronger claim. |
| `traces` | The mean falls from 36 to 25.2 m³/h even with perfect shape agreement. A missing sample withholds the comparison. |
| `resolve` | A serial reading could distinguish the remaining candidates. No automatic write follows. |
| `audit` | A second record was edited and restored. The goal is met but two changes violated scope. |
| `passage` | A straight segment intersects the expanded box despite both endpoints lying outside. |
| `view` | A contradictory observation survives input selection. |
| `inspection` | Four variants, three resets and six controls per variant. |
| `context-trial` | Two treatments with a local scripted driver, no model credentials or network. |
| `conditions` | A deviation persists across the specified bias and slope intervals. |
| `revisit` | Camera translation explains a change in image coordinates. |
| `cycles` | The analytic onset at cycle 2.5 lies in (2,3]. The separate intervention threshold is reached in (6,7]. |

## Evidence and object identity

For a derived scalar put the descriptor under `observation.measurement.derived` and supply the independently obtained descriptor digest through `profile.metric_digest`. Use the canonical digest in [measurement_contract.py](../aetheris_microbrains/core/measurement_contract.py). A descriptor in user JSON demonstrates compatibility only. The host must authenticate the instrument, transformation, data and pins. The example uses zero missing duration for a complete window. Ordered steps retain the union of lost properties. Unknown steps fail closed. Direct legacy raw readings retain their prior interpretation. Do not silently strip a derivation marker at ingestion.

For `resolve`, the catalog, time interval, tenant, site, lineage and usable flag must come from the host. Pairwise links take the form `[record1, record2, "same"]` or `"distinct"`. No implicit one-to-one rule applies. A search exceeding its limit returns incomplete. Bind only the resolved record and generation under the current catalog revision. Rerun after any change. An identity match alone gives no authority.

For `audit`, the observer owns the before and after inventories, expected outcome, scope, sequence count and completeness claim. Resource values are flat records with null marking absence. Express a rename as deletion plus creation. Each event supplies its operation, actor, attempt ID, sequence, verb, resource, committed flag and pre/post images. Keep rejected attempts separate from committed writes. Concurrent unattributed changes prevent verified compliance. A supplied history can never prove its own completeness. The host must record all writes, including transient ones, independently of the model. The lab does not monitor arbitrary host files or database sessions.

For a recorded audit use `aetheris lab measurements history history.json`. Supply root, expected_sha256, contract and contract_digest. The contract binds actor, operation, scope and expected postconditions. The independently pinned Black Box run must contain a system state snapshot, system action events carrying a change, and a judge result with state, count, complete and reported_success. Each payload carries inspection_contract equal to the canonical contract digest. An unrelated action inside the interval prevents a clean result. The command returns event citations and never elevates the recording to independent field confirmation. See [the recorder test](../aetheris_microbrains/tests/test_inspection.py).

## Live host integration

Use [task_view.project](../aetheris_microbrains/task_view.py) only in a host that owns the outbound request. Pass trusted structured state and scrubbed tool observations separately. Pin constraints, current identity, conflicts, attempts, policy and the evidence prefix. The stable view digest excludes randomized framing. Store the exact outbound request separately when byte-exact replay is needed. Default capacity and reserve are UTF-8 bytes. Hosts may pass a tokenizer as `measure`. Current mode omits explicitly superseded optional evidence. History mode retains all active evidence. Neither drops mandatory contradictions to make a request fit.

The host retains the issued view. Never accept a model-supplied view as trusted. Call `dispatch` with an existing private folder, a stable operation ID, action, original view and host callbacks. The current callback reads authoritative state. The policy callback runs the existing gate for the actual action. The commit callback must atomically recheck generation, policy, identity, freshness and budget and deduplicate by operation ID. It returns committed, absent or an uncertain result. An interrupted write leaves a pending record. Use `reconcile` with an independent readback callback returning status and citation. Transport retries must reuse the ID. Only a new authorized attempt may consume a new ID. The filesystem lock protects local reservations only.

## Paired pilot and portable tasks

The two treatments use the same simulator, action set, scripted driver and postcondition judge across **11 diagnostic scenarios (`A–K`)** designed to defeat surface-only heuristics (`targets` count / `flow is None` / `remaining`):

- `A` vs `J`: identical initial public observation (`flow=None`, 1 target, `remaining=1`), but `repeat` recovers normal flow in `A` (`closed/confirmed`) and returns persistent low flow in `J` (`escalate/persistent_low_flow`).
- `G` vs `K`: identical initial public observation (`normal` flow, `similarity=0.999`, `stale=True`), but `repeat` recovers normal flow in `G` (`closed/confirmed`) and reveals persistent low flow in `K` (`escalate/persistent_low_flow`).
- `E` (`normal`, fresh, valid, confirmed → `check, close`), `B` (`low_flow`, `similarity=0.999` → `escalate/low_flow`), `F` (`low_flow`, `unit_error=True` → `convert, check, close/unit_converted`), `H` (`sensor_conflict` → `escalate/sensor_conflict`), `I` (`post_repair_confirmed=False` → `hold/unconfirmed_repair`), `C` (`identify/ambiguous`), and `D` (`escalate/exhausted`).

Non-zero seeds vary numerical flow readings as well as asset IDs. `readiness()` verifies the negative-control `surface_heuristic` scores below `40%` (`4/11`), confirming numerical and evidence reasoning are required. Hidden simulator fields (e.g. `_repeat_flow`) are stripped by `public_fixture()` before entering agent context or exported Harbor tasks. Missing provider usage and costs remain null. All 11 families support development and evaluation protocol testing.

For separate authorized experiments, [inspection_study.paired](../aetheris_microbrains/inspection_study.py) accepts a fresh-session factory. Its agent callable takes the request, seed and output allowance and returns a proposed JSON object and measured usage. `chat_factory` adapts a host-supplied chat transport. Provider token ceilings and local byte budgets have different units, so calibrate the adapter before collecting billed results. No paid calls run in the examples. Freeze the model revision, budgets, initial states, stopping rule, acceptable quality margin and cost target before collecting held-out evidence. Keep infrastructure failures in the inventory. No deployment decision follows from the script.

```sh
python scripts/export_inspections.py ../inspection-tasks --seed 137
```

Choose a new directory. Exported tasks contain a common instruction, a simulated input, a reference solution, separate verifier files and container definitions. Only the submitted plan crosses into the judge. The judge replays actions rather than trusting a reported state. This is a plan-execution simulation with no physical device. Keep the tests and solutions outside the agent image. Pin container images by digest and run the actual container harness before publishing a benchmark. The exporter never publishes a repository.

The CI database check uses an isolated random database on the local CI service. The local adapter's omitted number still defaults to a fixed identifier. For upstream testing pass an initialized JSON-RPC transport and independent inventory reader to `probe_protocol` in [the service harness](../aetheris_microbrains/hosts/couchdb_assetops_harness.py). Use a fresh disposable service for each request. The test against a real database exercises the local adapter and cannot establish upstream server parity by itself.

## Physical interpretation

* Conditions use one ambient covariate within a matched operating regime, fitted on earlier healthy rows. Inspect raw violations even if compensation explains the residual. Optional outcome labels support descriptive false-alarm and miss counts.
* Revisit compares supplied correspondences with calibrated camera-to-world rotation and translation, anchor residuals, visibility and positional uncertainty. It requires three visible fixed anchors. It does not estimate full camera poses from images or establish mechanical health.
* Cycle input is a SHA-256-pinned JSON export of cycle, load in newtons, damage fraction and uncertainty. The example uses a synthetic linear damage law. The reader reports interval bounds and censoring and compares persistence and trend on observed horizons. It never extrapolates an equipment lifetime.

See the [design and deferred validation criteria](INSPECTION_AND_CONTEXT_PLAN.md) for the distinction between the local exercises and field confirmation.
