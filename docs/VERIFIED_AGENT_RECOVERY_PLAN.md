# Verified recovery for coding agents

**Architecture after v0.34.0 · baseline `50c3ae9`**

The [implementation guide](RECOVERY.md) tracks available commands, SDK contracts and validation gaps. The original plan below separates the engineering deliverables from the field evidence needed to authorize an intervention. No live pilot, deployment approval or recovery benefit follows from a synthetic rehearsal.

## 1. Recommendation

Make Microbrains useful at the moment a coding agent gets stuck. Start with one question a maintainer can verify locally.

> When a Python check fails, does showing one suggested next check help the agent pass the original verification within three more attempts and 15 minutes?

Invest first in proving which failures reach Microbrains and whether a reviewer can reliably label them. Ship that capability even if the learned specialist never qualifies to show a hint. Keep the existing deterministic policy engine in charge of every tool call. All commands, interfaces and thresholds described as proposed below require implementation or approval.

The first user is a maintainer running a coding agent on a repository with repeatable Python tests. The first deliverable is a local answer to “Is my installation observing the failures I expect, and what evidence is missing?” The eventual product is a small, optional hint with a measured effect on recovery. There is no automatic patching, retry, permission change or model promotion.

**First investment** — Allocate 6–10 engineering days to a read-only readiness report and a review queue scoped to one trial. Then spend up to two weeks proving delivery on one installed host. Decide on further work using the observed failure volume, review burden and diagnostic quality. Section 7 breaks this down by pull request.

### Why spend the next cycle here?

| Direction | Evidence in this checkout | What we can learn with the next increment | Main dependency and decision |
| --- | --- | --- | --- |
| Local failure recovery | Existing failure hooks, a frozen heuristic comparison, blinded labels and a local ledger | Can we observe, diagnose and ultimately resolve more real failures? | Requires enough reviewed failures and an independent verifier. **Primary bet.** |
| Installed host assurance | Existing preflight, adapter probes, release checks and replay | Does the installed host actually invoke the expected runtime and preserve decisions? | Can ship without model quality or field volume. **Build the shared first step and keep as the fallback.** |
| Industrial inspection and maintenance | [Independent evaluation protocol](INDEPENDENT_INDUSTRIAL_EVALUATION.md) and [inspection lab](INSPECTION_LAB.md) | Does the advice improve decisions outside the authored scenarios? | Prioritize when a partner can supply independent outcomes and a frozen comparison. |
| Robot control and physical prediction | [Prior verification](VERIFICATION_CYCLE.md) separates offline and physical claims | Do the measured effects survive deployment? | Needs instrumented hardware, supervision and reproducible measurements. Maintain existing safeguards. |
| More models, domains or a resident inference service | [Wiring audit](RUNTIME_WIRING_AUDIT.md) resolved 41 models under 45 names and 13 console entry points | More coverage or lower inference time, with uncertain task impact | Defer expansion until measured demand or a specific bottleneck warrants it. |

This ranking assumes a small team, access to the repository and no guaranteed external deployment partner. It is an engineering prioritization. Market demand and operator willingness to review failures remain open questions. Ask three pilot maintainers to demonstrate their current recovery workflow and complete a blinded review before funding a longer study. Record time spent, unmatched events and reasons for declining.

## 2. What the code and measurements establish

| Evidence | Implication |
| --- | --- |
| [R34](R33.md) reports Centroid gaining 34.26 utility points per 100 regression inputs over the heuristic, with a paired 95% interval of 12.04 to 56.48. Two-model agreement used twice as many learned calls for the same aggregate utility. | Keep one frozen candidate. These are authored inputs. |
| On [440 authored stress cases](R31.md), Centroid answered 52.73%, made errors on 13.79% of answers and answered 26 of 110 negatives. The 22 template groups fall below the directional comparison minimum. | Both error rates exceed the numerical field limits of 10% and 5% on this set. Actual field performance remains unknown. Abstention quality is a serious risk. |
| [Shadow status and field review](../aetheris_microbrains/r30_shadow.py) check different conditions. Enabled status alone establishes neither baseline compatibility nor delivery. The report leaves eligible attempts, duplicates and skips unknown. | Separate configuration, delivery, storage and label quality in operator reports. Missing measurements must stay unknown. |
| [Pending review](../aetheris_microbrains/r30_shadow.py) hides predictions and lists up to 100 unlabelled rows by time. Field scoring also restricts revision, trial, observation time, review time and session linkage. | Add a view scoped to the current trial and explain every excluded group. Keep historical inspection available. |
| [Organic episodes](../aetheris_microbrains/core/organic_episodes.py) can connect failures and edits to a later recognized validation command. [Offline trials](TRIALS.md) reserve paired runs. | A later passing command may check something else. A live session exposes only one intervention. Require a matching verifier receipt and use a separate study design. |

### Replay on the baseline

One local Windows run of `aetheris_microbrains.r33.replay(48, 33)` with Python 3.10 and one OpenBLAS thread produced the following caller times. The equivalent CLI is `aetheris lab observer --rows 48 --seed 33`. The caller includes the post-failure lifecycle and excludes process startup and fixture setup.

| Mode | Median ms | p95 ms | Bootstrap 95% interval for p95, ms | Rows recorded |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 1.90 | 2.44 | 2.19–5.92 | 0 |
| Live JSON format | 76.45 | 108.41 | 86.74–168.66 | 48 |
| Experimental indexed format | 62.93 | 75.01 | 70.60–178.29 | 48 |

All three response digests matched. Both enabled modes produced identical row digests and counted one duplicate each. Their injected fault checks reported a storage error and a snapshot error each. The observed p95 reduction of about 31% differs from the [published replay](R33_OBSERVER.json) at about 17%. The intervals overlap widely. Keep JSON live. Measure full process cost, repeated calls per process and host timeouts before deciding on a codec or service. Neither replay establishes recovery benefit.

## 3. Architecture and ownership

Separate the existing observation path from a future intervention. Everything below the host stays local. Dashed edges describe a separately consented study that remains disabled through the diagnostic phase.

```mermaid
flowchart TD
    H[Host tool result] --> P[Existing host checks and redaction]
    P --> O[Existing host response]
    P -->|eligible failure| S[Frozen shadow observer]
    S --> L[(Existing workspace ledger)]
    L --> B[Blind review and R31 gate]
    H -->|opted-in receipt only| R[(Host receipts)]
    R --> D[Readiness and reconciliation]
    L --> D
    B --> M[Manual evidence review]
    M -.->|separate study approval| A[Session assignment]
    P -.->|eligible verification failure| A
    A -.-> T[Study adapter with fixed hint catalog]
    C[Frozen diagnostic copy] -.-> T
    T -.->|treatment only| U[Host advisory channel]
    A -.-> E[(Study ledger)]
    T -.-> E
    V[Independent test runner] -.-> E
    E -.-> F[Offline outcome analysis]
```

| Boundary | Reuse | Proposed change |
| --- | --- | --- |
| Policy and lifecycle | [Post-tool hook](../aetheris_microbrains/hook.py), [failure lifecycle](../aetheris_microbrains/core/lifecycle_engine.py), [lazy observer entry](../aetheris_microbrains/core/runtime_paths.py) | Preserve current guards, warnings, redaction and host output. No study imports, model loading or database initialization on the disabled path. |
| Operator interface | [Fleet CLI](../aetheris_microbrains/fleet_cli.py), [shadow functions](../aetheris_microbrains/r30_shadow.py) | Add `shadow readiness` and an explicit current-trial filter to `shadow pending`. Keep existing commands and result fields compatible. |
| Read model | [SDK workspace ledger](../aetheris_microbrains/sdk.py), [experience storage](../aetheris_microbrains/experience.py) | Extract pure path derivation and shared row selection. Proposed `recovery/readiness.py` opens existing storage read-only and returns bounded state codes. |
| Delivery evidence | Explicit SDK caller first, then one installed adapter | Proposed `recovery/receipts.py` defines typed host receipts and reconciles them against observations offline. Host receipts must survive observer failure independently. |
| Diagnosis | [R30 categories and checks](../aetheris_microbrains/r30.py), [R31 gate](../aetheris_microbrains/r31_stats.py) | Keep the current scoring code authoritative for its own protocol. No change to a running trial, snapshots, thresholds, training data or eligibility rules. |
| Future recovery study | [Trial registry](../aetheris_microbrains/trials/registry.py) as a reference for frozen plans and reconciliation | Add optional `recovery/study.py`, `recovery/verifier.py` and `recovery/analysis.py` only after review. Reuse validation utilities where semantics match. Keep paired offline scoring separate. |

Use the standard library for path resolution, SQLite access, data contracts and reporting. Load optional lab dependencies only in the lab. Include new modules in packaging and isolation checks. Avoid a new top-level executable, background daemon, network collector or second model registry.

## 4. First release — prove what is observable

### Readiness contract

Proposed `aetheris shadow readiness --workspace . --json` returns one versioned report. The following is an illustrative result for an installation that has a matching marker and no ledger at the resolved path.

```json
{
  "schema_version": 1,
  "marker": "matching",
  "window": "open",
  "host_delivery": "unknown",
  "workspace_binding": "unconfirmed",
  "ledger": "absent",
  "eligible_attempts": null,
  "recorded": null,
  "reviewable": null,
  "capture_fraction": null,
  "next_action": "verify_host_delivery",
  "authority": false
}
```

1. **Resolve without creating state.** Derive marker and database locations with the same code used by the writers. The marker normalizes case and the ledger uses the resolved workspace string. Test Windows case variants, symlinks, nested working directories, separate state roots and two checkouts of the same repository. Report conflicts. Never merge histories or search parent directories for consent.
2. **Check the snapshot offline.** Separate absent, invalid, retired, incompatible and matching markers. Report window state independently. Distinguish source-based baseline identity from fallback identity. A closed window stays closed. Readiness never starts, resets, stops, repairs or migrates a trial.
3. **Inspect an existing ledger.** Avoid helpers that create databases or tables on read. Use a short read-only transaction with a bounded timeout. If a consistent read requires creating SQLite side files, report unavailable. Distinguish absent, busy, unsupported schema, corrupt and present with zero matching rows. A failed read yields null counts.
4. **Explain the review queue.** Use the exact field-review identity and half-open window. Offer `shadow pending --current-trial` with stable pagination by timestamp and event ID. Show event ID and time only, with aggregate counts for missing sessions, expired rows, reviewed and unreviewable cases. Preserve the existing one-label rule and hide predictions, confidence and agreement.
5. **Give one actionable next step.** For example, check workspace identity before diagnosing model quality. Report the installed adapter separately from evidence of actual callbacks. A synthetic probe can validate plumbing in an isolated state directory. It must never enter a real trial.

Acceptance requires identical filesystem contents before and after readiness on empty, active and broken installations, including SQLite side files. The read-only counts must equal the existing field report on a copy of the same valid ledger at a fixed clock. Test both a source checkout and an installed wheel.

### Delivery evidence for a new, explicitly enrolled cohort

Start with an SDK harness that owns the test invocation. It can count a failure even if Microbrains never runs. For the first interactive adapter, test [Claude Code full lifecycle](../.claude/skills/microbrains/install_hook.py), which registers `PostToolUseFailure`. The [Codex installer](../.agents/skills/microbrains/install_codex_hook.py) registers `PostToolUse`. Verify each adapter's actual failure data, asynchronous behavior, stable identifiers and ability to deliver a hint before the next action. Registration alone cannot answer those questions. If the host lacks independent receipts, report only the observed subset and continue with the SDK harness.

**Receipt sequence**

1. The opted-in caller allocates a unique invocation ID before running the existing check. A terminal host receipt records pass, fail, cancellation or infrastructure failure. Reconcile starts against terminal receipts before claiming completeness.
2. Count eligibility at the host, upstream of the observer. Track excluded events by bounded reason, including privacy exclusions. Apply the stricter common exclusion rules to the new study. Preserve all existing redaction and protected-target guards. Never forward a blocked payload to improve coverage.
3. For eligible failures, use the existing `observe(..., counts=...)` disposition where available. Record duplicate callbacks separately. Reconcile only after commit against the actual trial, revision and event. Distinguish no callback, no disposition, unmatched observation and storage failure. A counter cannot detect a callback the host never sent.
4. Bind the host invocation to an existing event using the same stable session and call inputs as the observer. Require an unambiguous match. A generated event UUID, a timestamp coincidence or a conflicting re-use of an ID cannot link two systems reliably. Preserve unmatched rows and explain the gap.
5. Calculate capture as unique matched observations divided by unique eligible host failures in the same scope. Unsupported denominators, incomplete host logs and zero eligible failures produce null with a reason. Show unknown eligibility, missing IDs and unmatched events separately. Keep the existing field report's historical unknowns intact.

**Worked example.** The host proves 20 eligible failures. There are 19 distinct observation rows and four duplicate callbacks. One eligible event never reaches the observer. Capture is 19/20 or 95%, and the duplicate callbacks do not increase that figure. If the independent log is missing, 19 rows establish only that 19 observations were stored.

### Data contracts and retention

Use one host-owned local receipt store outside the checkout and a separately versioned study ledger. Avoid a required cross-database transaction. Reconcile immutable IDs offline, fail closed for claims on contradictory records and leave normal tool handling available.

| Proposed record | Key and minimum fields | Invariant |
| --- | --- | --- |
| `host_run` | Enrollment ID, invocation ID, opaque session ID, verifier ID, start and terminal times, result, eligibility reason | One terminal result per start. A retry gets a new ID. |
| `delivery` | Invocation ID, callback ordinal, phase, trial ID, observation event ID if known, disposition, elapsed ms | Duplicate delivery is visible. One observation can satisfy at most one eligible invocation. |
| `study_plan` | Study ID, frozen protocol digest, host, adapter, model, check catalog, policy, verifier and analysis versions, cutoff, allocation and stop rules | A change seals the old cohort and requires a new plan. |
| `assignment` | Study ID, opaque session ID, initial invocation, arm, assignment time, deadline | Unique per study and session. Commit before any hint is visible. |
| `exposure` | Assignment ID, catalog ID or abstention, delivery state, acknowledgement time | At most one hint. Missing acknowledgement stays unknown. |
| `verification` | Assignment ID, attempt number, invocation ID, verifier identity, collection identity, result, elapsed time | Append only, unique attempt and invocation. A changed verifier cannot qualify as a pass. |

Use opaque, enrollment-scoped identifiers. Treat pseudonymous links as sensitive. Exclude command strings, raw output, source, paths, prompts, credentials and direct account IDs from new records. Store private ID mappings only at the originating host. Enforce schema allowlists, size bounds and local user access. Disable remote export by default. Proposed retention is 30 days after study closure or earlier on withdrawal. Remove mappings and side files through the owning store. Mark any report that loses required evidence as no longer reproducible. Existing ledger pruning stays under existing controls. A local operator can modify local files and clocks, so report the evidence provenance and avoid claims of independent attestation from these records alone.

## 5. Decision one — can we trust the diagnosis?

**Preserve the current [R30](R30.md) and [R31](R31.md) protocol.** Observe only. Compare the frozen heuristic A with the selected specialist B on identical events. Keep each trial, revision, baseline and workspace separate. Continue using the original window and labels. Do not select a different strategy after inspecting outcomes, extend a window to reach a quota or backfill guessed labels.

| Existing gate | Requirement |
| --- | --- |
| Time and identity | Closed 30-day window, matching protocol, observations and independent reviews both inside the window |
| Sample | At least 30 linked sessions, 100 supported reviews and 30 negatives. Exclude unreviewable and unlinked observations from the paired decision. |
| Quality | Correct answers divided by supported reviews ≥70%, errors among answers ≤10%, answers on negatives ≤5% |
| Benefit | Positive lower 95% bound for paired utility gain over A, resampling sessions with the existing 2,000 replicates and seed 3105. Score correct +1, wrong −2, abstain 0. |

A reviewer uses the original session to identify the failure while predictions remain hidden. Use `ambiguous` and `unsupported` for real negative examples. Mark uncertain matches unreviewable. Track review coverage among answers, abstentions and disagreements after labels lock. Keep failed checks visible even when the summary is provisional.

**Feasibility matters before optimization.** The absolute minimum is 130 usable labels, averaging 4.33 per day over 30 days. At 80% usable reviews and a 10% negative share, obtaining 30 negatives in expectation requires 375 captured failures, or 12.5 per day. At two minutes per reviewed event that is about 12.5 reviewer hours. These planning assumptions need a traffic measurement. Use the first week to forecast sample mix, session diversity and review cost without looking at utility. Never manufacture negative examples or pool incompatible windows.

Proposed additional requirements for funding an intervention are at least 95% reconciled capture over 100 or more eligible failures in a prospective cohort, at least 80% review coverage in each populated group, and an explanation of all unresolved discrepancies. Report counts and uncertainty alongside the rates. These are operational decision criteria separate from the existing `VERIFIED` label. A legacy trial with unknown delivery cannot establish them.

- **Insufficient evidence** — Ship readiness and host assurance. Seek a higher-volume consenting installation before spending on training or an intervention.
- **Adequate evidence, poor diagnosis** — Publish the failed checks. Study one error slice on a new development split, freeze a new candidate and evaluate on fresh data. Keep the old result visible.
- **Verified diagnosis and adequate delivery** — Request manual review of a separate outcome study. Verification never enables hints or verifies unrelated models.

## 6. Decision two — does a hint improve recovery?

This is a future opt-in experiment with its own registration, approvals and stop switch. First run both arms with identical output in an isolated rehearsal to test assignment, loss accounting and verifier fidelity. Exclude rehearsal data from field analysis.

### Eligible episode and treatment

1. Enroll a repository with a reproducible, independently controlled Python test invocation. Freeze its test selection, collected test IDs, verifier files, environment, runner version and policy. Permit application source changes. The host owns the runner and its receipts. The agent cannot certify its own success.
2. Use the first eligible failed invocation per independent session. Exclude predeclared flaky checks, infrastructure failures, unsupported host versions and sessions without stable identity before assignment. Record all exclusions. Eligibility cannot depend on the predicted class or whether the specialist answers.
3. Assign sessions 1:1, blocking by repository and check family. Commit assignment before revealing any hint. Deduplicate resumed sessions and repeated work on the same task. Where users share persistent memory or tasks spill across sessions, randomize at that larger unit and recalculate power before opening enrollment.
4. Both arms use the same frozen diagnostic computation, existing warnings, host policy, tool permissions and budgets. Control shows the ordinary response. Treatment may add one fixed catalog entry through a separate advisory channel. For `working_directory` the ID `compare_cwd_to_project_root` renders “Check whether the current directory matches the project root.” No generated command, path interpolation or error excerpt. Abstention, delivery failure or late arrival leaves the response unchanged.
5. Follow the next three matching verification attempts within 15 minutes of the original failure, whichever limit arrives first. Count a pass only when the independent runner confirms the same verification with the expected collection, no newly skipped checks and an unchanged verifier. An easier command, modified tests, zero collected tests or agent text claiming success cannot close an episode.

### Analysis agreed before enrollment

The primary outcome is the fraction of all assigned sessions with a verified pass in budget. Estimate treatment minus control in percentage points by original assignment. Keep abstentions, non-delivery, abandonment and missing receipts in the denominator. Count missing proof as no verified pass, show missingness by arm, and publish best and worst case bounds for the unknown outcomes. Do not report a benefit if plausible missingness reverses the conclusion.

Use a 95% interval with resampling at the assignment unit, preserving blocks and their planned weights. Pre-register code, seed, minimum clusters, sample size and a fixed end date. Simulate coverage and false-positive rates under the measured block sizes before launch. Secondary measures include repeated identical failures, attempted checks, time to pass with censoring, exposure, policy denials, reviewer minutes and end-to-end hook p95. Report them descriptively.

For scale, a change from 40% to 50% recovery requires about 388 independent sessions per arm using a two-sided 5% normal approximation at 80% power, before loss or clustering. At five independent eligible sessions per day that implies about 156 days total. Estimate the actual baseline, clustering, abstention and enrollment rate from a separate pilot. If infeasible, run a smaller feasibility study and reserve any effectiveness claim. The 130 diagnostic labels cannot substitute for this sample.

**Proposed release rule.** Require at least a 10 percentage point observed improvement, a positive lower 95% bound, no unexplained authority or privacy regressions and acceptable measured host overhead. The sample illustration targets a difference from zero. It does not guarantee meeting the separate 10-point product criterion. Validate the joint decision rule by simulation. Require a second independent repository replication before proposing broader defaults.

**Rollback.** Suppress hints immediately on consent withdrawal, changed identity, uncertain assignment, verifier drift or a missed delivery deadline. Stop enrollment on any policy divergence, sensitive content in a receipt or hint, or conflicting assignments. Preserve ordinary redaction and enforcement. Retain the original assignments for analysis subject to withdrawal rules. Publish a stopped or inconclusive result. Require explicit re-enrollment for a revised protocol.

## 7. Delivery sequence and acceptance tests

Budget estimates assume one engineer with part-time operator and statistical review. Weeks describe engineering effort. Evidence collection runs on its own clock. Fund the first two changes, review actual host behavior, then decide on further work.

| Order | Owner and estimate | Deliverable | Exit test |
| --- | --- | --- | --- |
| PR 1 | Runtime maintainer, 3–5 days | Pure path helpers, read-only readiness, schema and operator examples | No filesystem mutations, no field count drift and distinct unknown versus zero states |
| PR 2 | CLI maintainer, 3–5 days | Current-trial queue, pagination, review coverage and exclusion counts | Mixed trials, identical timestamps, window boundaries and double confirmation covered. A reviewer cannot infer either prediction from the queue. |
| PR 3 | SDK maintainer, 1 week | Opt-in host receipts and offline reconciliation against a controlled runner | Predict exact counts for duplicate, missing, delayed, cancelled and out-of-order invocations. No synthetic row enters field data. |
| PR 4 | Adapter maintainer, 1 week | One real installed-host pilot, wheel smoke tests and cost report | Demonstrate a failed check, a matching callback and a later matching pass. Report unsupported host capabilities explicitly. |
| Review | Operator and analyst, one complete frozen window | Publish aggregate readiness, field decision, review burden and enrollment forecast | Reproduce the decision from retained rows. Stop, revise or authorize study design using section 5. |
| PR 5, conditional | Experiment maintainer, 2–3 weeks | Frozen plan, atomic assignment, verifier receipts, outcome analysis and identical-output rehearsal | Crash recovery, replay, drift, contamination and missing-outcome simulations pass before any advisory is exposed. |
| PR 6, conditional | Host maintainer and operator, 1 week plus enrollment | Opt-in catalog hints, emergency disable and final report | Rollback tested on the installed host. Publish all assigned counts, effect interval, adverse events and negative results. |

### Required regression matrix

- **Authority and privacy.** Compare disabled and shadow responses, exit codes, policy decisions and side effects under identical clocks and fixtures. Exercise secret alerts, injection alerts, protected targets and unavailable storage. Check new persisted fields against an allowlist. During treatment the only permitted output difference is a catalog hint in the advisory channel.
- **Reliability.** Test parallel writers, duplicate callbacks on both hook paths, process death between stores, rotated markers, malformed snapshots, late reviews, pruning, clock boundaries and missing session IDs. Reconciliation must be deterministic after restart. Never retry a hint after an uncertain delivery.
- **Latency.** Run at least five independent cold and warm replays per supported platform, record process startup and end-to-end caller times separately, and test actual host timeouts. Proposed budgets are at most 5 ms additional p95 for receipt handling over the same shadow path and no new disabled-path I/O. Set a host-specific total budget before enrollment. Disable the study if it cannot meet that budget.
- **Evidence.** Test zero denominators, incomplete logs, all abstentions, repeated tasks, changed check selection, skipped tests, false success text, imbalanced loss and deterministic report reproduction. A single last successful command can never replace an independent matching receipt.
- **Packaging.** Run the existing R30–R33 tests, new recovery tests, `aetheris verify-core --strict`, wheel inventory and the installed CLI on Windows and Linux. Preserve the existing public SDK and keep all optional features off in a base install.

### If the primary bet fails

Turn the first four changes into a host assurance release. Extend existing runtime probes with a local matrix of configured events, demonstrated callbacks, stable IDs, actual response handling, ledger visibility and measured latency per installed adapter version. Publish a reproducible installation report with unknown capabilities marked explicitly. Add another adapter only after the first passes the same end-to-end checks. This gives operators a concrete reason to use Microbrains regardless of whether a model earns deployment.

Keep [R35 residency and R36 expansion](R33_PROPOSAL.md) on hold under their existing criteria. Preserve the [offline evaluation roadmap](NEXT_DEVELOPMENT_PLAN.md) and [prior architecture results](ARCHITECTURE_RESULTS.md) as separate work. Revisit priorities when a field result, partner dataset or deployment constraint changes the evidence.

**The first release is complete when a maintainer can distinguish a quiet project from a broken capture path wherever the host supplies independent evidence, and can see exactly what remains unknown elsewhere.**
