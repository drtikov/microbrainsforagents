# Coding-agent recovery

Start with the exact working directory used for the failed check. The commands below print JSON. Readiness and the current-trial queue leave the marker, SQLite database and review labels untouched.

```sh
aetheris shadow readiness --workspace . --json
aetheris shadow pending --workspace . --current-trial --limit 25
aetheris recovery report --workspace .
```

## What did the observer see?

| Report | Interpretation and next step |
| --- | --- |
| `marker=absent` | Check the workspace and the host's `AETHERIS_STATE_DIR`. The reader never searches parent directories for consent. |
| `marker=invalid`, `retired` or `incompatible` | Check the snapshot and baseline identity. Preserve the existing trial for review. |
| `window=closed` | New labels cannot count toward this trial. The current queue is empty. Historical inspection remains available through `shadow pending`. |
| `ledger=absent` | There is no database at the selected location. Counts stay null. |
| `ledger=busy` | A lock, journal or WAL mode prevents a safe read. Retry after writers finish. The reader does not migrate databases, remove side files or change journal mode. |
| `ledger=unsupported_schema`, `corrupt` or `unavailable` | Inspect the owning installation and its backups before making repairs. |
| `recorded=0` | An existing, readable ledger contains zero observations in the trial scope. Check independent host receipts before drawing conclusions. |
| `host_delivery=unknown` | Project hook entries only indicate configuration. Global settings, callback delivery and user-visible output require separate verification. |
| `workspace_binding=conflict` | The host enrollment and resolved ledger differ. Check the directory, case and state root. Histories stay separate. |
| `host_delivery=reconciled` | Inspect `eligible_attempts`, `matched`, `unmatched`, `duplicate_callbacks`, `no_callback` and `dispositions` for the latest matching enrollment. |

The current queue shows only event IDs and timestamps for linked, unlabelled observations in the matching revision and trial, from its start up to but excluding the earlier of now and the trial end. Resume with `--cursor NEXT_CURSOR` while that trial is open. The cursor orders equal timestamps by event ID. The page size is 1–100. The historical queue retains its existing `--since` behavior.

Use the original session to assign one independent label per event. Replace the placeholders below. Choose a [diagnosis](../aetheris_microbrains/r30.py), `ambiguous`, `unsupported` or `unreviewable`. Confirmation writes a permanent label. Predictions remain hidden from the queue.

```sh
aetheris shadow confirm --workspace . EVENT_ID LABEL
```

Readiness reports `missing_session`, `outside_window`, `excluded_reviews`, `unreviewable` and `reviewable`. Some exclusions overlap. The original [R31 decision](R31.md) and its historical unknowns remain intact. After seven days, `review_progress` scales observed counts to the trial duration at a constant rate. Treat this as a planning estimate. Record reviewer minutes separately.

## Check the adapter without collecting field data

```sh
aetheris recovery probe --host claude --repeats 5
aetheris recovery probe --host codex --repeats 5
aetheris recovery simulate --pairs 388 --baseline 0.4 --lift 0.1
```

The probe runs a failing Python test and the same check after a correction in a temporary project. A fresh worker owns all state. It invokes the Claude `PostToolUseFailure` or Codex `PostToolUse` hook both in a subprocess and in process, compares responses against disabled observation, checks matched receipts and runs an identical-output rehearsal. `ok` covers functional checks. `receipt_budget_met` separately compares the p95 receipt cost to 5 ms. `real_host_delivery` stays unknown. No host configuration gets installed.

The probe uses a fixed Centroid candidate from the bundled data and works with a base installation. Starting a real shadow trial still runs the original selection tournament and needs the NumPy lab extra.

### Local wheel check on 27 December 2026

On Windows with Python 3.10.6 in a clean virtual environment, each adapter saw five cold and five warm checks. All 20 failures matched committed observations. All 20 corrected reruns passed with the same verifier. Hook responses matched the disabled runs. Both rehearsals returned `hold`.

| Synthetic adapter | Cold p95, ms | Disabled cold p95, ms | Warm p95, ms | Disabled warm p95, ms | Receipt p95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude | 628.91 | 522.47 | 85.08 | 11.68 | 78.26 |
| Codex | 693.40 | 567.06 | 90.59 | 2.94 | 81.06 |

These are nearest-rank estimates on small samples while the regression suite was running. Cold timings include interpreter startup. The receipt column measures the additional runner work around the hook, including the first snapshot read and durable writes. Both exceeded the proposed 5 ms budget. Keep interventions disabled on this installation pending further measurements and review.

The planning simulation above used seed 3105 and 200 repetitions. The interval excluded zero in the positive direction in 3% of null simulations and 81% of simulations with a ten-point benefit. The joint interval and minimum-effect rule passed in 0.5% and 59% respectively. These are simulated probabilities under the stated assumptions.

For a live pilot, verify the host version, registered event, working directory, asynchronous behavior, stable invocation IDs and timing of actual callbacks on a consenting installation. Check the host's displayed response and timeout behavior. A generic hook without independent invocation records can only establish observed rows. Do not infer the total number of failures from them.

## Enroll an independent runner

Use an existing open [R30 trial](R30.md) and a private state directory outside the checkout. Only a consenting host that owns the test invocation should enroll. Enrollment creates a receipt store and returns an ID. The host must integrate the SDK for checks to be counted.

```sh
aetheris recovery enroll --host sdk --workspace .
```

The following function belongs in a trusted runner. Supply approved test files, exact expected test IDs, frozen environment, policy and runner versions, an opaque stable session ID and a factory returning a fresh `unittest` suite. Keep protected targets excluded. The runner must determine protection before passing an excerpt. The default suppresses all excerpts.

```python
from aetheris_microbrains.recovery.receipts import Host
from aetheris_microbrains.recovery.verifier import Verifier, run_unittest

def observe_check(workspace, enrollment, session, make_suite, files, test_ids,
                  environment, policy, runner_version, *, protected=True):
    verifier = Verifier(tuple(files), tuple(test_ids), environment, policy, runner_version)
    host = Host(workspace, enrollment)
    return verifier.execute(
        lambda: run_unittest(make_suite()),
        host=host, session=session, protected=protected,
    )
```

The return values are the original result, verifier receipt and capture status. The result can contain sensitive diagnostics. Keep it private. Capture unavailability leaves the primary check intact. If a start cannot be written, the host must flag the log as incomplete and withhold the cohort from field approval. No local store can detect a host that never reports an invocation.

For a host dispatching its own hook, call `Host.start` before the invocation, then `finish` once with its independently established terminal result. Use `fail` only for eligible failures. Use `privacy` for protected or excluded excerpts. For an eligible failure, `payload` binds a sanitized callback to the invocation and `record` records its disposition. The SDK's `execute` already handles this flow directly. Do not also forward a second callback. Callbacks do not earn credit without a matching committed observation. A missing terminal receipt, contradictory evidence, unavailable ledger or zero eligible failures leaves capture unknown.

```sh
aetheris recovery close --workspace . --enrollment ENROLLMENT_ID
aetheris recovery report --workspace .
```

## Rehearse and evaluate

The [study API](../aetheris_microbrains/recovery/study.py) operates on one workspace, adapter version and verifier per plan. Only the trusted host may create assignments, supply checks or deliver a hint. Preserve ordinary warnings, redaction, policy decisions and tool output. Never use agent text to certify a pass.

```python
from aetheris_microbrains.recovery import study

def rehearse(workspace, verifier, adapter_version, cutoff, budget_ms, pairs):
    return study.register(workspace, verifier, adapter=adapter_version,
                          pairs=pairs, cutoff=cutoff, budget_ms=budget_ms)
```

1. Freeze the number of session pairs, a Unix cutoff time and the host's measured latency budget before enrollment. Exclude flaky checks and unsupported host versions upstream. Use separate rehearsal sessions.
2. Call `run_initial(runner, session=session_id, task=task_id, protected=protected)`. Keep its original result. Store the returned assignment key privately. Resuming the same task or session cannot create a second assignment.
3. Call `deliver(key, send)` once. The trusted advisory channel must return `True` only after display. Rehearsal and control suppress hints. Field treatment can display one fixed catalog entry. An uncertain delivery consumes the opportunity.
4. On each independently requested retry, call `run_followup(key, runner)`. The SDK never initiates retries. It reserves attempts before executing them. An interrupted attempt blocks further proof. Three attempts or 15 minutes end follow-up. Changed files, skipped tests or a different collection invalidate proof.
5. Call `close()` after enrollment and follow-up finish. Resume with `study.Study(workspace, study_id, verifier, adapter_version)`. Open reports conceal arm results. Closed reports show assigned counts, attempts, timing, missingness bounds and paired bootstrap intervals. The largest positive decision is `request_replication`.

Field registration additionally requires explicit operator approval, a completed matching rehearsal, a closed verified diagnostic trial and a reconciled closed enrollment for the same verifier. Inspect `field_requirements` and review the [full release criteria](VERIFIED_AGENT_RECOVERY_PLAN.md) manually, including independence, privacy, authority, capture gaps and host overhead. The simulation uses independent binary outcomes under the null and a proposed lift. It cannot establish field performance.

```sh
aetheris recovery report --workspace . --study STUDY_ID
aetheris recovery stop --workspace . --study STUDY_ID
```

Use `stop` immediately for consent changes, policy divergence, privacy incidents or conflicting assignments. Stopped studies cannot issue hints. No study promotes a model or modifies hook configuration.

## Local retention

Host and study databases live under the selected state root in `recovery/<workspace digest>/`. The host keeps private identity mappings. The stores use opaque identifiers, digests and bounded outcomes. They exclude commands, paths, prompts and test output. Local files and clocks remain under operator control.

Run `aetheris recovery prune --workspace .` to remove records closed for at least 30 days. Use `--withdraw ID` to remove an individual enrollment or study immediately, including its dependent rows. These commands delete data. They leave the R30 ledger under its own retention controls. Loss of required evidence prevents a positive field recommendation.
