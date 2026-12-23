# Offline decision review

Run these examples from the repository root. Each reads one JSON file of up to 1 MiB. Reports grant no authority. The host must authenticate sources and supply the actual policy decision and allowed options. A JSON label alone cannot establish trust.

```sh
aetheris decision-review timeline docs/examples/decision-review/timeline.json
aetheris decision-review motion docs/examples/decision-review/motion.json
aetheris decision-review costs docs/examples/decision-review/costs.json
```

## What was known at the cutoff?

In the timeline example, change `cutoff_s` to replay the review at successive seconds.

| Seconds | Evidence | Conclusion |
|---|---|---|
| 0 | Alarm | Active |
| 60 | Disconnect | State unknown |
| 120 | Reconnect | Online, alarm state unknown |
| 180 | First normal sample | Pending |
| 240 | Second normal sample | Alarm cleared, maintenance undocumented |
| 300 | Maintenance record | Recovery supported, cause unproven |

Use one clock in seconds. Measurement must precede or coincide with receipt, receipt with recording, and recording with the cutoff. The timeline defaults recording time to receipt. Keep the actual append time when indexing delayed logs. Match subject, scope, revision, source and mode. Duplicate packets cannot advance the streak. A long gap resets it. Replay, simulation and externally marked observations cannot establish live recovery.

Pass the timeline parameters and events as `temporal` to `BoundedRecoveryController.evaluate_action` for an additional terminal check. Omit subject, cutoff, age limit and mutation boundary because the controller binds them. Supply only the relevant episode. Existing closure checks still apply. Legacy claim verification assumes live mode and ledger time for missing mode and receipt fields. Preserve explicit provenance on imported data.

## Which trajectories merit review?

Motion requires NumPy. Each allowed action starts from the same snapshot with constant nominal controls. The simulator filters each step and checks pairwise clearance across the time interval. The frontier compares goal error, effort and clearance. In the example, waiting saves effort and moving reduces goal error. Both reach the frontier. Costs consider all feasible allowed runs.

These are idealized velocity or acceleration models. They omit actuator lag, terrain and obstacle geometry. Hashes identify inputs, solver source and traces. No hardware commands are sent.

## How much could failure cost?

Convert compute, tokens, delay, human time and downtime to one common unit before adding them. Avoid double counting. Failure and recovery amounts are conditional on failure. Expected cost adds their sum times the estimated probability. Conservative cost uses the supplied upper probability instead. The difference is the uncertainty allowance. The caller must justify the probabilities.

The example selects `move` by conservative cost. Missing estimates exclude an option. A deny or escalation stops selection. The router uses its own tier prices and posterior failure estimates. Explicitly calling `record_decision_estimate` logs a prediction separately from realized savings.

## Strict closure

Set the profile when constructing the recovery controller. The trusted host owns the profile, current time and terminal action classification. The provider returns a deployment ledger, its independently pinned current head and the run-level external observation flag. When projecting Black Box data, obtain this flag from `evidence_snapshot.external_observation(events)`. Never clear it on import. Supply a local, nonblocking provider that does not reenter the controller.

```python
from aetheris_microbrains.core.bounded_recovery import BoundedRecoveryController

profile = dict(
    scope="repair-17", revision="r2", clock="utc",
    sources=dict(sensor=("plant", "status"), maintenance=("work", "document"),
                 check=("inspection", "functional")),
    checks=["pump-test"],
)
controller = BoundedRecoveryController(
    scenario_id="line-1", strict_close=profile, evidence_provider=host_snapshot
)
```

Use the same `asset_id` and `operation_id` on the successful mutation and terminal request. The operation ID must equal the profile scope. Observations bind subject, scope, revision, clock, explicit live mode, measurement and receipt times, and `complete=true`. The ledger timestamp supplies recording time. Record normal readings, a maintenance document and post-repair checks after the mutation. Check observations use `kind=post_repair_check`, a matching `check_id` and boolean `passed`.

Call `evaluate_action` with `is_terminal_close=True`. The extra gate applies even if the caller omits `temporal`. Existing denials take precedence. An unavailable provider, inconsistent ledger, missing check or contradictory evidence prevents authorization. The timeline distinguishes alarm state, documented work, functional result and support for closure. For offline reconstruction use `ledger.pinned_prefix(original_head)` and the original cutoff with `review_closure`. Never use an old prefix as a live head.

## Episode and outcome reports

The [executable fixture](../aetheris_microbrains/tests/test_decision_review.py) shows a complete host integration. Use the existing Black Box recorder with the optional Black Box dependencies. Review reads a closed, internally collected run and verifies its chain, blobs and pinned events file digest, with a 64 MiB snapshot limit. Pin the SHA-256 of the exact events.jsonl bytes through a trusted channel. Event roles describe the writer's assertions. The host must authenticate the recorder and judge.

1. Before execution, call `decision_review.capture(recorder, "decision", ...)` with unique decision ID, operation ID, as-of time, observation deadline, risk, policy revision, evidence references, allowed actions, rejected reasons, gate decision, price revision, unit, probability source and estimates. Optionally supply tool result expectations. Use `capture_estimate` instead to also write a linked economics receipt. The two writes are independent. Scoring uses only the pinned event.
2. Record `execution` with the same IDs, actual action and time. The executed action can differ from the recommendation.
3. Record an independent `outcome` with the same IDs, action, time and status. Missing follow-up stays pending. Cancellation before execution has no action. Optional fields include handoff quality, tool result and seven realized cost components. Duplicate records count once. Conflicts require review.

Create a query file containing `root` and `expected_sha256`. For one episode add `decision_id`. The explain command is an alias for the episode view.

```sh
aetheris decision-review episode episode-query.json
aetheris decision-review explain episode-query.json
aetheris decision-review outcomes run-query.json
```

Reports group by risk, unit and price revision. Follow-up coverage counts observed success or failure over all decisions. Completion uses only observed success and failure. Handoff quality has its own denominator. Incomplete tool results cannot establish success. Only the executed option contributes to probability calibration and cost errors. All seven realized amounts must be present in matching units and revision. Missing prices reduce coverage. Savings remain unknown.

## Controlled simulation experiments

```sh
aetheris decision-review motion docs/examples/decision-review/stress.json
aetheris robo-replay --simulation go2 --backend analytical --explain-divergence --explain-tick 21
aetheris robo-replay --simulation panda --backend mujoco --explain-divergence
python -m scripts.conditioned_pilot --stress-warnings --out warnings.json
```

Motion accepts optional minimum progress and terminal tolerance on the summed goal distance. Up to six stress regimes delay commands, scale actuator limits or reuse the last observation on zero-based dropout ticks. The initial snapshot is always available. Each replay feeds its new state back into the same controller. Changed eligibility or a reversed progress ranking withholds the recommendation. Waiting may remain feasible while missing the task goal.

The [pilot](DECISION_REVIEW_PILOT.json) covers two simulators. On both, 91 of 120 Go2 final efforts matched. Replacing only the rejected benchmark candidate with zero and reapplying the same barrier filter reproduced 16 differences. Thirteen remain unresolved by that probe. The report retains the original diagnostic signatures separately.

Panda crosses two dwell settings and two fallback choices over three seeds with and without disturbances. Each run has 1,500 steps. Reaching the final waypoint and passing the violation checks are separate outcomes. Six of twelve zero-fallback runs on MuJoCo were blocked despite reaching the goal. The damping runs had zero blocks there. The stall proxy counts time with less than 1e-6 radians of first-joint motion per step, including possible intentional holds.

The warning screen uses two held-out damping and offset regimes per backend, ten correlated repeats per regime. It requires positive median paired lead gains over timer and velocity without extra misses or false alarms. All four screens failed. This is exploratory simulation evidence. No model or hardware settings were promoted.
