# Outcome review · 0.19.0rc1

These are offline review tools. The host still owns execution and trust configuration. Nothing here changes a gate verdict, updates a deployed model or sends an actuator command.

## Try the report

From the repository root, use a fresh destination. The first example works without the simulator extras.

```sh
aetheris lab measurements attempt docs/examples/measurements/boundary.json
aetheris lab industrial-demo --html preview.html --calibration-report docs/examples/measurements/insufficient.json --panels-input docs/examples/measurements/panels-empty.json
aetheris lab measurements panels docs/examples/measurements/panels-go2.json
aetheris lab industrial-demo --html replay.html --physical-report docs/PROCESS_SAMPLE_REPORT.json --calibration-report docs/examples/measurements/insufficient.json --panels-input docs/examples/measurements/panels-go2.json
```

The [saved preview](OUTCOME_PREVIEW.html) combines the synthetic exercise, the [credited physical sample](INDUSTRIAL_RELEASE.md), a deliberately empty calibration example and an analytical robot replay. The physical and calibration files are supplied summaries. The robot panel recomputes the trace and checks its digest. An unavailable panel indicates absent input. A zero score means a score was actually computed.

All `lab measurements` commands consume one local JSON object up to 16 MiB. Paths resolve from the working directory. Keep internal reviews private. They can contain source identifiers. Export only the aggregate panels after reviewing the data.

## Follow an inspection

Run `aetheris lab measurements explain review.json`. Replace the placeholder pin with the independently retained SHA-256 of the closed run's events file.

```json
{
  "runs": [{"root": "runs/inspection-1", "expected_sha256": "<pin>"}],
  "as_of_s": 150,
  "anchor": "execution"
}
```

The reader checks the chain and blobs, keeps the longest compatible prefix per run, and separates rejected runs from decision counts. The logical key is run, operation and decision. The decision ID must already be unique within its run under the existing event schema. A host override records both choices.

For a decision at second 100, execution at 103 and horizon of 60 seconds, an outcome at 161 cannot establish follow-up through second 163. Use the decision anchor only when the endpoint is defined relative to the decision. Set the decision's `until_s` late enough to admit the required observation. Older records with incomplete clock information remain descriptive.

For operational studies use UTC seconds. Include `recorded_s` on all three phases. The decision carries asset, endpoint, horizon_s, regime, clock, policy_revision and probability_source. Supply one feature_times entry per evidence item in corresponding order, with clock, observed_s, available_s and recorded_s. Preserve a profile_digest when applicable. The host must authenticate the cited sources and timestamps. The projection checks their ordering.

Use `attempt` with the same inputs as measurement review to retain both observation digests, profile digests, the effective interval test and rejection reasons. Store the returned record with the host's evidence if retention is needed. It conveys no affirmative receipt. Rejected samples invalidate recovery for that entire review window. Start a new explicit review after the rejection to assess later recovery. Retain the old result.

## Grouped calibration

The existing `calibrate` command retains its v1 semantics. For repeated assets use `lab measurements grouped`. The workspace for CLI operations must be the current directory. Registration writes through the existing trial ledger and requires the explicit `--write-receipt` flag. Read and preview use a read-only projection.

The following Python example constructs a prospective plan. Replace the illustrative asset map and justify the minimum using the intended population before registering.

```python
import time
from aetheris_microbrains.grouped_calibration import grouped

start = int(time.time()) + 86400
plan = dict(
    version=2, design="new_families", anchor="execution", clock="utc",
    endpoint="inspection", regime="press", policy_revision="v2",
    probability_source="estimate-v3", actions=["check"], horizon_s=60,
    start_s=start, calibration_s=start+86400, evaluation_s=start+172800,
    cutoff_s=start+259200, seed=137, margin=0.01, missing_limit=0.05,
    minimum=30, precision_rationale="Illustrative floor only. Replace before use.",
    families={f"asset-{i}": f"family-{i}" for i in range(90)},
)
pid = grouped(workspace=".", operation="register", plan=plan)["plan_id"]
state = grouped(workspace=".", operation="read", plan_id=pid)
```

For preview pass `operation="preview"`, workspace, plan_id and runs using the same pin format as above. The CLI has no identity verifier and therefore cannot confirm operational independence. For terminal scoring call the Python API after cutoff with `operation="finalize"` and a trusted host object implementing these methods.

| Method | Contract |
|---|---|
| `origin(pin, run_id)` | Authenticate the exact source. Return operational, synthetic, external or unknown. Explicit external and fixture markers take precedence. |
| `attest(pin, identity, outcome_hash)` | Resolve operator, reviewer, source_lineage and judge_lineage from authenticated records. Return a mapping with those fields or no proof. |
| `complete(plan_id, sorted_pins)` | Return true only after verifying the full prospective cohort, the observation cutoff and all required run pins. |

These methods form the integration boundary. No production trust provider ships in the examples. Keep preview exploratory. Neither an actor label nor a JSON provenance field establishes reviewer identity.

The new-family design disallows family reuse across time partitions. Forward studies evaluate previously observed assets separately. Within each asset the earliest eligible observation wins an overlap. Families receive equal weight. Calibration uses a monotone fit on the middle partition and compares evaluation Brier scores to raw probabilities and development prevalence. Two paired family bootstrap intervals use 1,000 draws each. Both upper bounds must clear the registered improvement margin. Missing observations with a possible candidate conservatively withhold review. A registered plan requires at least 30 families per partition and both outcome classes. Statistical power depends on the application.

The scorer and terminal receipt are revision-pinned. Keep earlier release code available to finish older repair studies whose scoring revision predates this build. Existing historical receipts remain readable. Do not edit sealed plans in place.

## Physical mapping

`aetheris lab measurements mapping mapping.json` accepts four fields.

* `inputs` is the [archive input](examples/measurements/archive.json) with all three pins.
* `manifest` contains version 1, revision, identical pins, an increasing grid_mm, conditions keyed by category and curve_pins keyed by simulation ID. Freeze the manifest before comparing curves.
* `expected_sha256` is the externally retained value of `core.measurement_contract.digest(manifest)`.
* `curves` maps simulation ID strings to local JSON paths. Each file contains id, units equal to ["mm", "N"] and increasing [stroke, force] points. Pin its raw bytes.

Each condition supplies geometry, holder_kn, sheet_metal_thickness and friction_coefficient. For each of the last two fields supply value, tolerance, source_digest and source_kind equal to independent_measurement or supplier_record. The host must verify the supporting source documents. Optional baseline_n and baseline_training_geometries allow a constant baseline on held-out geometry.

The reader selects metadata matches before reading curve files. It reports signed residuals, peak error and normalized area under absolute error on the supplied grid without extrapolation. Multiple matches produce a descriptive envelope. Missing curves or invalid support yield no error estimate. The current physical sample still lacks independent assignments. Its 396 candidate simulations establish coverage only.

## Reproduce domain panels

Use any subset of the following inputs to `panels`. Save the returned stable_digest as expected_digest for subsequent replays.

* `industrial` accepts the review input shown above.
* `robot` accepts backend and trace_digest from the Go2 replay on the selected platform. The [example](examples/measurements/panels-go2.json) pins the Windows analytical fixture.
* `repair` accepts workspace and plan_id for an existing paired study. A closed report must pass trial preview again. New study notes bind retrieval context, proposed files and the held-out check by digest. The runner tests the proposal in its disposable directory. This does not establish that the patch was deployed.

Use `aetheris robo-replay --simulation go2 --backend analytical` or select mujoco. The reference replay observed 91 equal and 29 different final effort vectors on both backends. Missing chunk and barrier intermediates remain unavailable on all 120 ticks. The comparison maps ordinal slots onto the declared fixture order and accounts for the simulated clock offset. A reordered trace cannot claim alignment. Panda segment diagnostics record the longest consecutive stall in addition to intervention and recovery duration.

The local candidate supplies no physical braking results, operational calibration cohort or new independent repair corpus. No field improvement is claimed.
