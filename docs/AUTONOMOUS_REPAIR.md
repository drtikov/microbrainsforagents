# Autonomous repair and verification for Microbrains

**Architecture proposal · [baseline 6fbc8df](https://github.com/drtikov/microbrainsforagents/commit/6fbc8dfcb6b29431a96bb5ba12c596469b3ddb7c) · 27 December 2026**

**Decision.** Make Microbrains responsible for the complete repair cycle. A failed check starts a job. Microbrains reproduces the failure, selects independent checks, generates candidate changes, tests them, activates a qualifying revision, monitors it and automatically restores the prior revision if necessary. Every incident ends with a machine decision. There is no human review queue, approval callback or interactive fallback.

Start with deterministic Python defects in a workspace managed by Microbrains. Use the existing host policy as the limit of delegated authority. An autonomous worker can spend a fixed budget within that policy. It cannot grant itself access, relax the verification contract or silently change the deployment target. The first release controls the active revision consumed by subsequent agent tasks. Remote publication and production deployment require distinct capabilities and are outside the first execution profile.

The [implemented worker](AUTONOMY.md) supports bounded Python expressions in a local registry. This document describes the broader target architecture. The guide defines the available CLI and actual plan schema. The [historical measurements](AUTONOMOUS_REPAIR_REPLAY.md) are real. They predate the worker implementation.

## 1. A complete autonomous episode

A host-owned check detects that invalid recalibration leaves a stale value available. The incident includes the failing check ID, input fixture, contract version, current revision and expected failure class. The controller resolves the check bundle independently of the coding agent.

| Step | Machine action | Result |
|---|---|---|
| Detect | Bind the incident to the current immutable revision and deduplicate callbacks. | One job with a single shared budget. |
| Reproduce | Run the registered state transition twice in fresh processes. | Both runs return the stale value after invalid input. |
| Plan | Attach mandatory checks for fresh state, valid input and rejection of empty input. Freeze the plan. | Every candidate faces the same contract. |
| Try A | A generator proposes invalidating every result. | The target passes but valid input fails. Discard A and feed the failing guard class back to the generator. |
| Try B | A second candidate clears the old state before recalibrating. | The target and all guards pass. Run independent integration and policy checks. |
| Activate | Atomically advance the managed revision if the base, policy and execution lease are still current. | The isolated canary workload uses B. |
| Observe | Execute a bounded canary workload against B. | Finalize on complete success. Restore the prior revision on a regression or missing signal. |
| Learn | Store the outcome, costs and failed strategy IDs. | The next incident can avoid repeating A. |

The observed transition from stale `0.4` to an unavailable bound comes from [four local runs](AUTONOMOUS_REPAIR_REPLAY.md#2-can-a-narrow-comparison-reveal-something-a-coarse-check-misses). Candidates A and B, automated selection and activation are illustrative. The historical commit includes other files and cannot qualify for single-module activation as a whole.

## 2. Why this is the next architectural step

Microbrains already intercepts actions, limits resources, records outcomes and evaluates completion. The missing decision is what it should **do next** after a failure, including when to stop. A single controller can connect these functions while preserving the existing policy boundary.

| Development path | What it contributes | Decision |
|---|---|---|
| Autonomous repair | Measurable recovery from a real failure with a reversible change | Primary product path |
| Formal assurance | Stronger evidence for narrow invariants in selection, admission and rollback | Maintain in parallel |
| Specialist fleet | Rank checks and candidate strategies by observed utility | Integrate after a deterministic baseline |
| More host adapters | More sources of failures and possible execution targets | Prioritize adapters with stable IDs, evidence and reversible actions |
| Physical and industrial control | Domain-specific models and instrumentation | Keep outside the software repair permission set |

In [100 local commits](AUTONOMOUS_REPAIR_REPLAY.md#1-how-often-do-tests-and-implementation-change-together), 55 of 56 touching core Python also touched test Python. Twenty-six of the 56 touched packaging metadata or workflows. The controller must keep its test authority independent of the code being repaired. A submitted regression test can supply a clue. It cannot redefine the acceptance criterion.

The [recovery probe](RECOVERY.md#local-wheel-check-on-27-december-2026) measured receipt p95s of 78.26 and 81.06 ms on small synthetic Windows samples against a proposed 5 ms budget. Keep repair off the tool-call path. The current policy decision returns immediately. The host forwards a durable failure event asynchronously, and the repair worker operates under its own deadline.

## 3. Reuse and gaps

| Existing component | Reuse | Additional responsibility |
|---|---|---|
| [PR gate](../aetheris_microbrains/pr_gate.py), `scan_pr_diff` and SARIF | Findings for the submitted diff under host policy | Enumerate the full change independently, including removals and mode changes. Preserve existing deny and escalation decisions. |
| [Workspace transactions](../aetheris_microbrains/core/workspace_tx.py) | Existing edit recovery for cooperative sessions | Compare immutable snapshots away from the editor. Never roll back a developer's current tree to reproduce a result. |
| [Recovery verifier](../aetheris_microbrains/recovery/verifier.py), `Verifier.classify` | Exact collection, no skipped tests, typed terminal result | Separate the invariant verifier inputs from the deliberately different subject inputs. Compare per-check outcomes and failure reasons. |
| [Completion ledger](../aetheris_microbrains/core/epistemic_runtime.py), [claim evaluator](../aetheris_microbrains/core/claim_evidence_verifier.py) | Conduct, goal, report, fresh observations, expected postconditions | Relate a single comparison to two snapshots, require a specific failure on the base, and invalidate stale results. |
| [Blackbox verdicts](../aetheris_microbrains/blackbox/verdicts.py) and [paired metrics](../aetheris_microbrains/blackbox/judge/gates.py) | Optional run history, artifacts and metric comparison | Link an incident and an activation receipt. A metric delta cannot establish which test changed behavior. |
| [Assurance runner](../scripts/kani_ci.py) and [claim inventory](KANI_CURRENT.md) | Pattern for reconciling expected work, observed work and artifact identity | Separate repair records from proof artifacts. Only link an existing formal result when its subject and scope match. |
| [Recovery study](../aetheris_microbrains/recovery/study.py) | Independent session and study boundaries | Keep autonomous runs out of follow-up counts, trial eligibility, field labels and model promotion. |
| [Hypervisor](../aetheris_microbrains/core/hypervisor.py) and [session VFS](../aetheris_microbrains/core/workspace_vfs.py) | Preflight, session capabilities and speculative workspace operations | Add a durable controller and a separate atomic revision pointer. A file-by-file commit cannot provide an atomic revision switch. |
| [Repair hints](../aetheris_microbrains/core/repair_hints.py) and [action synthesizer](../aetheris_microbrains/core/cegis_repair_synthesizer.py) | Candidate diagnostics and constrained action repair | Add a source-patch generator interface. Neither component is a general Python bug fixer. |
| [Remediation ledger](../aetheris_microbrains/core/autonomous_counterfactual_and_remediation.py) and [budget coordinator](../aetheris_microbrains/blackbox/coordination.py) | Incident lineage and reservation semantics | Persist crash recovery, idempotency and job-wide accounting outside the optional Blackbox dependency. |

Two details affect compatibility. `Verifier.identity()` incorporates resolved paths and file bytes. Comparing its raw identity across two different checkout roots would conflate checkout location with a verifier change. Keep that identity intact for existing studies and mount the pinned verifier at a stable location. Separately identify the subject and host-controlled dependencies.

The existing `repair_verified` predicate accepts a matching check ID and a Boolean on a complete observation. It is useful for single checks. A successful candidate check alone cannot tell whether the base already passed. Keep existing contracts unchanged and give paired verification its own versioned meaning.

## 4. Controller and trust boundaries

```mermaid
flowchart TD
    E[Host failure event] --> J[Durable incident queue]
    J --> P[Resolve policy and freeze check plan]
    P --> B[Reproduce on immutable base]
    B -->|Known defect| G[Generate candidate]
    B -->|No stable reproduction| X[Close with reason]
    G --> V[Isolated paired verification]
    V -->|Defect or regression, budget left| G
    V -->|Invalid evidence or exhausted| X
    V -->|Supported| D[Deterministic admission]
    D -->|Denied or stale| X
    D -->|Eligible| A[Atomic activation]
    A --> C[Canary and watchdog]
    C -->|Healthy| F[Finalize]
    C -->|Failure or deadline| R[Restore prior revision]
    R --> X
    F --> L[Outcome memory]
    X --> L
    L -. strategy priorities .-> G
```

**Authority split.** The controller owns scheduling. Specialists propose patches and priorities. The independent verifier owns observations. A deterministic reducer decides whether the evidence is sufficient. Only the activation service can move the active revision. It reads the authoritative evidence itself. A model-generated `passed=true`, a vote among agents or a log message cannot activate code.

### Proposed package under `aetheris_microbrains/autonomy/`

| Module | Responsibility |
|---|---|
| `events.py`, `store.py` | Typed envelopes, duplicate suppression, job state, attempt reservations, durable outcomes and transactional outbox |
| `planner.py` | Resolve host policy, map incidents to contracts, compute dependencies and freeze the plan |
| `controller.py` | Run an explicit state machine, allocate budgets, acquire leases, process deadlines and recover abandoned work |
| `strategies.py` | Invoke deterministic transforms or an enrolled coding agent through a bounded patch-only interface |
| `snapshots.py`, `runner.py` | Materialize immutable inputs, supervise isolated checks and validate typed results |
| `compare.py`, `admission.py` | Pure comparison and eligibility functions with explicit reason codes |
| `activation.py`, `watchdog.py` | Conditional revision changes, independent canaries, expiry and recovery |
| `memory.py`, `adapters/` | Strategy statistics, optional fleet ranking, Blackbox references and host event bridges |
| `cli.py` | Noninteractive worker, state inspection and offline evidence replay |

Keep the initial implementation in the standard-library Python package, outside the real-time Rust loop. Preserve the existing hook protocol, Rust ABI and optional Blackbox dependency. Treat admission, the state store, verifier, policy resolver and activation service as trusted code. Exclude them from the set of paths this controller can modify. Workers must continue operating if optional inference services disappear.

## 5. Automatic contract selection and repair

### A. What starts a job

A host-owned runner emits `check.failed.v1` with repository ID, managed target, generation, base revision, invocation ID, check ID, fixture reference, failure class and execution profile. Use the existing runner's verification result plus a typed adapter. Plain agent messages and diagnostic text may generate hypotheses but cannot establish failure. An ordinary failure still reaches its original caller even if the worker is unavailable.

Deduplicate deliveries by producer and invocation ID. Coalesce identical open incidents by repository, generation, target check, fixture digest, failure class and policy epoch. Repeated events join the original budget. Events produced by a repair worker carry their parent incident ID and cannot recursively start another job. Suppress exhausted incidents on the same inputs until relevant evidence, base or policy changes. A timer alone cannot create a fresh repair budget.

### B. Automatic planning

1. Resolve the incident's stable check ID against the host registry at the recorded base. Accept an existing invariant, independently captured failing test with a typed expected outcome, or a deterministic property from a versioned domain specification. A generated hypothesis remains diagnostic until an independent predicate exists.
2. Select all mandatory guards for the affected symbols, dependencies and applicable policies. Append registered integration checks. Keep separate held-out checks invisible to generators. If guard selection is ambiguous or incomplete, use the complete pinned suite when it fits the profile. Otherwise close as `unsupported`.
3. Freeze the expected target failure, checks, environment, writable scope and resources **before the first patch**. No strategy can remove a check, change the target after a failure or submit its own replacement oracle. A candidate expanding the declared dependency closure is rejected.
4. Reproduce the target twice on the unchanged base with all guards passing. Inconsistent results close as `unstable`. A passing base closes as `not_reproduced`. Missing or untrustworthy expectations close as `unsupported`. Every outcome releases its lease.

Example of a machine-resolved plan. Symbolic references stand for immutable records in the host registry.

```json
{
  "schema": "autonomy.plan/1",
  "target": "managed/python-worker",
  "writable": ["aetheris_microbrains/core/conformal_safety.py"],
  "defect": {"check": "invalid_refresh", "failure": "old_bound_available"},
  "guards": ["fresh_unavailable", "valid_bound", "empty_rejected"],
  "integration": ["calibration_boundary_suite"],
  "contract": "host-registry/calibration-v1",
  "profile": "isolated-python-v1",
  "policy_epoch": 17,
  "pair_order": ["base", "candidate", "candidate", "base"],
  "limits": {
    "unique_candidates": 3, "infrastructure_retries": 1,
    "parallel_candidates": 1, "seconds_per_process": 30,
    "pre_activation_seconds": 300, "canary_seconds": 60,
    "output_bytes_per_process": 65536, "changed_lines": 80
  }
}
```

These are initial test budgets. The global deadline dominates process limits. The controller reserves resources before work and counts failed, cancelled and abandoned attempts. Recovery capacity is reserved separately so exhausted generation budgets cannot disable rollback.

### C. Candidate generation

Use a deterministic strategy order initially. Try a registered narrow transformation when its preconditions match. Otherwise request a patch from a configured coding agent in a disposable workspace. If a candidate fails a public check, return the bounded failure class and affected symbol to the next strategy. Never reveal hidden inputs or expected answers. A held-out failure terminates the incident to prevent repeated probing. No available generator means `unsupported`.

The generator consumes an immutable subject, a bounded diagnostic and the allowed path set. It emits a structured patch against the exact base. The host reconstructs the candidate itself. Reject duplicate result trees, empty changes, dependency additions, undeclared imports, mode changes, deleted guards, policy changes, CI modifications, out-of-scope paths and attempts to modify the controller. An unsafe patch closes the job as `denied`. An ordinary ineffective patch consumes one candidate slot. Duplicate proposals also consume a strategy invocation. Limit total generator invocations to the candidate cap.

## 6. Evidence and isolated execution

Use the repository's existing content-digest conventions with a versioned canonical encoding. For v1 use UTF-8 JSON with sorted object keys, compact separators, explicit array order, integer durations, no floating-point metadata and no duplicate keys. Store measured decimal values as typed strings with units and an explicit comparator in the check bundle. Hash raw file bytes before any line-ending conversion. Each digest includes a record type and schema version.

| Record | Bound fields | Purpose |
|---|---|---|
| `Snapshot` | Repository identity, Git object format, full commit and tree IDs, path, mode and byte digest for every selected input, manifest of all changed paths | Distinguish the submitted diff from the executed subset. |
| `Plan` | Host-pinned check bundle, target failure class, required guards, selection provenance, environment and runner digests, policy, protocol, limits, order | Detect drift across the pair. |
| `Pair` | Ordered base and candidate snapshot IDs, plan digest, repository identity | A comparison with reversed inputs has a different identity. |
| `Attempt` | Pair, host run ID, side, ordinal, unique invocation, actual subject manifest, environment, ordered collection, per-ID outcomes and reason codes, exit status, duration | Reconcile scheduled runs with what actually executed. |
| `Comparison` | Pair, complete attempt references, reducer version, scope, static findings, disposition, limitations, time and retention state | Explain the result and support deterministic replay. |

The plan deliberately excludes the changing implementation bytes. The pair includes them. Comparing two revisions must never mean dropping paths or environment checks to make the identities match. Identical selected bytes on both sides cannot demonstrate a repair under a fixed runner. An observed difference in that case closes the pair as unstable.

**Provenance.** A digest lets a reader detect changes relative to a trusted reference. It cannot establish who ran a test. Accept authoritative inputs only through the trusted host's own channel or an authenticated CI job with a matching expected repository, revision, workflow identity and attempt. A JSON file from the branch is an untrusted example. Store the trust classification explicitly. Offline imports without provenance may be inspected but cannot upgrade a session claim.

### Execution protocol

1. **Resolve once.** Read the managed base and generation in one transaction. Build a direct child in a private object store. Pin both revisions and trees. Never manipulate the current editor checkout. Any intervening generation change invalidates activation.
2. **Inventory completely.** Read tree entries and a machine-readable list of changed paths with modes. Run the existing PR scan against the matching base and diff with a host-owned policy. Report deleted paths, binaries, excluded files and discrepancies between the inventory and the scan. A clean textual scan is insufficient evidence of complete coverage.
3. **Materialize narrowly.** For the initial profile copy regular Git blobs for one policy-scoped module and declared support files into fresh directories. Do not execute repository hooks, build scripts, dependency installation or candidate CI configuration. Reject ambiguous paths, unsupported links or submodules in the executable closure and unresolved dependencies. Changes elsewhere disqualify activation. Limit v1 to dependency-free modules whose imports are accounted for. If the selected behavior depends on an excluded file, return `unsupported_scope`.
4. **Pin the environment.** Use a prebuilt host profile with fixed interpreter, dependencies, locale, time zone, seed policy, import paths, runner and test bundle. Record what actually loaded. Separate caches and writable temporary directories for every attempt. Keep the pinned checks and comparison host outside either checkout. Modules that load undeclared inputs cannot earn a supported result.
5. **Require a matching execution profile.** Run generated code with disposable isolation, read-only inputs, an empty credential set, network disabled and bounded resources. The host checks the actual capabilities of the runner before dispatch. Unsupported isolation ends the job. A Python subprocess alone cannot provide this boundary.
6. **Observe from the host.** For cooperative fixtures reuse `run_unittest` and `Verifier.classify`. Distinguish a known target mismatch from an import exception, failed setup or collection error. The current helper groups failures and errors, so the adapter must retain typed events before aggregation. For less trusted code, run the oracle in the host and exchange bounded typed results through a fixed interface. A self-reported test summary is insufficient.
7. **Reserve before work.** Allocate a unique slot for each side and ordinal before execution. Use fresh processes in the frozen order. Kill the supervised process group on timeout, retain the incomplete record and mark cleanup failures. Do not replace an inconvenient result with a retry. Retry infrastructure failure once in a new linked attempt group. Never retry contradictory or malformed evidence into a pass.

The two preliminary reproduction runs are a planning check. Every candidate still receives its full four-run comparison. A complete replacement group after a transient infrastructure failure must start from scratch. Retain the failed group for accounting. Do not mix receipts across groups.

### Evidence storage

Use a private per-repository SQLite store under the existing state root, separate from recovery trials and branches. A transaction reserves a unique `(run_id, side, ordinal)` and records its invocation ID. A terminal receipt for a matching reservation is immutable. A byte-identical redelivery is idempotent. Conflicting duplicates invalidate the run. Seal only after reconciling all expected slots and the observed collection. A crash leaves an explicit incomplete attempt. Two workers cannot append results to a sealed run.

Store only resolved IDs, bounded reason codes, counts, durations and required comparison values by default. Keep path mappings in a private local manifest. Exclude source contents, prompts, raw logs, credentials and assertion text from shared summaries. Delete temporary subject copies after collection. Start with 30-day local retention for private records, configurable by the operator. Mark expired or withdrawn references unavailable. Retain the current and fallback artifacts for as long as a live activation depends on them.

Separate **replay** (recompute the reducer over saved observations) from **rerun** (execute a fresh pair). A stale record can describe the old pair and cannot endorse a new tree. Recheck the requested pair before activation. No background job reopens a closed study.

## 7. Machine decisions

Apply the following rules in order. A policy denial or escalation immediately closes the autonomous path as `denied`. The controller never auto-approves an escalation. A missing runtime capability closes as `unsupported`. Neither result enters a manual backlog.

| First applicable observation | Decision and automatic transition |
|---|---|
| Invalid identity, conflicting receipt, skipped or missing check, changed bundle | Quarantine the candidate and close as `invalid_evidence`. |
| Transient runner loss or process timeout | Use the single infrastructure retry if possible, otherwise close as `inconclusive`. |
| Disagreement across repetitions or different outcomes from identical subject bytes | Close as `unstable`. |
| Base-passing guard fails on candidate | Discard the candidate as `regression`. Try the next strategy within budget. |
| Baseline guard fails | Close as `inconclusive`. |
| Base target passes or fails for an unexpected reason | Close as `not_reproduced`. |
| Target remains broken or fails differently | Discard as `unresolved`. Try the next strategy within budget. |
| Expected failure disappears and all guards hold | Mark the pair `supported` and run the independent admission checks. |

A retry transition with no remaining candidate, time or compute budget closes as `exhausted`. The prior revision remains active. All terminal results include a reason code, attempted strategies, resource usage and evidence references.

For a complete stable pair, the positive condition is the conjunction below. Each outcome is required in **every** planned repetition.

```text
comparable identities and trusted run coverage
AND different selected subject bytes
AND base.target == specified_failure
AND candidate.target == pass
AND for every guard g: base[g] == pass AND candidate[g] == pass
```

This statement is about observed outcomes under a declared plan. It cannot exclude untested regressions, prove root cause or establish that a specific agent was responsible. A useful negative control is a candidate that always returns “unavailable”. It satisfies the final state of the calibration example and breaks the valid-input guard. The reducer must report the regression.

**Admission is a second decision.** A supported comparison is necessary. For activation the host also requires a complete change inventory within scope, every mandatory independent check passing, no denied or unresolved policy decisions, valid provenance, a current execution lease, the expected base generation, a matching policy epoch and a recoverable fallback. If any condition is unknown, withhold activation. Record the exact failed predicate. A stale base closes as `superseded`. Only a new event against the new base can initiate another incident.

## 8. Activation, observation and automatic rollback

### One authoritative revision

The first target is a Microbrains-managed Python worker. All its tasks resolve immutable snapshots through the same local registry. Do not mix a writable Git branch, filesystem overlay and SQLite row as competing authorities. Store the immutable tree and environment before activation, verify both are readable, and retain the prior artifacts. Use one registry transaction for the active pointer, generation, fallback, deadline and outbox event. A target that cannot obey this protocol is ineligible for v1.

| State record | Key fields |
|---|---|
| `target` | target ID, generation, active snapshot, stable snapshot, mode, incident, policy epoch, watchdog deadline |
| `incident` | event key, frozen plan, state, budget remaining, lease owner, fencing counter, lease expiry |
| `activation` | unique transition ID, target, old and new generations, prior and candidate snapshots, admission record, terminal outcome |
| `outbox` | immutable event ID, transition ID, payload, delivery state |

The host serializes transitions for each target. A worker acquiring an expired lease increments its fencing counter. Writes from the old counter fail even if the old process returns late. Pin every result to the generation it ran against. Identical event delivery reuses the recorded result. New work from another incident cannot activate during a canary.

### Transition protocol

```text
stable(g, B)
  -> canary(g+1, candidate=C, fallback=B, deadline=D)
  -> stable(g+2, C)        on complete healthy evidence before D
  -> stable(g+2, B)        on failed or missing evidence
  -> disabled(g+2)         if restoration cannot be verified
```

The three final lines are mutually exclusive outcomes from the canary state. The registry checks the expected generation, mode, lease, policy epoch and snapshot in the same transaction that changes the pointer. A zero-row conditional update means the caller lost the race. Reload authoritative state. Never overwrite another winner. A new generation on rollback prevents a stale worker from mistaking the restored bytes for the old activation.

During canary, only isolated synthetic tasks receive C. Ordinary requests stay pinned to B unless the incident policy has already disabled B. Run three deterministic host probes covering the original failure, a preserved behavior and worker startup. All must finish before the 60-second deadline with matching identities. A worker crash, missing signal, policy revocation, expired deadline or invalid receipt forces rollback. Finalize immediately when all required probes succeed within the deadline. Recheck the deadline transactionally at finalization.

An independent watchdog owns expiry and restoration. It starts before dispatch, scans pending activations at startup and reconciles each transition by ID. If the controller dies after the pointer changes, the watchdog can restore B without the candidate or the generator. If the watchdog also dies, the dispatcher refuses expired canary work and the next startup reconciles the registry before serving tasks. Uncertain time after restart invalidates the canary. If the registry cannot be read, pause dispatch. If B is unavailable or now prohibited, disable the target and use only a separately authorized fallback. Never assume that the previous revision is healthy simply because it was active.

A regression detected **after** finalization creates a new incident bound to the exact active generation. Restore the retained predecessor only if the policy permits it and the active revision still matches. Otherwise disable the affected target. Preserve unrelated targets. A rollback restores the executable revision. It cannot reverse external effects. Exclude network writes, migrations, live hardware commands and non-reversible actions from this profile.

### Completion semantics

Only a committed `finalized` transition can satisfy the proposed `autonomous_repair_v1` completion predicate. Require the exact incident, policy epoch, pair, final generation and canary record. Recheck current status for claims about the present. A later rollback supersedes current success while retaining the historical event. Preserve existing goal, conduct and report checks. The outbox delivers records idempotently to optional adapters without giving them a vote.

## 9. Learning without changing the rules of success

The fleet optimizes the order of work. Deterministic checks remain mandatory.

| Specialist | Input | Output | Constraint |
|---|---|---|---|
| Diagnosis | Failure class, affected symbols, prior incident fingerprints | Ranked strategies | Cannot change the target |
| Repair | Base bytes within scope and public diagnostics | Candidate patch | No direct workspace or registry writes |
| Test selection | Contract tags and dependency graph | Additional discriminating checks | Cannot remove required checks |
| Cost prediction | Historical runtimes and resource usage | Scheduling order and cost estimates | Cannot raise budget ceilings |
| Outcome analysis | Sealed attempts and watchdog outcomes | Per-strategy success, regression and rollback rates | Cannot mark its own output successful |

Begin with deterministic tag lookup and fixed strategy order. Run a learned ranking in shadow mode against the same available inputs. Evaluate it on later incidents and held-out repositories using the [fleet evaluation boundaries](FLEET_EVALUATION.md). Count late regressions against the strategy that produced the active change. Record missing follow-up separately. Group forks, retries and near-duplicate defects to prevent leakage.

A policy-controlled experiment can automatically select a ranking only within its delegated strategy set. Require better recovery at equal cost on independent tasks, no increase in measured regression rate and sufficient sample coverage under the frozen rule. Revert to deterministic ordering on drift, unavailable inference or incomplete evaluation. Existing recovery studies keep their original enrollment and model-promotion rules. No result from this loop changes its own policy, hidden tests or deployment capabilities.

## 10. Noninteractive operation and validation

The normal interface is an event subscription from a trusted runner. A service manager can run the worker continuously. The proposed CLI also supports one-shot CI jobs and offline diagnostics.

```sh
aetheris autonomy worker --target managed/python-worker
aetheris autonomy consume --event-file HOST_EVENT --once --json
aetheris autonomy status --incident INCIDENT_ID --json
aetheris autonomy replay --incident INCIDENT_ID --offline
```

An event file identifies a host record. The worker resolves its authority from the host store. The file alone cannot authorize execution. Status and replay have no side effects. An unattended invocation closes with a machine-readable terminal state, reason, active generation and cost. A command that merely enqueues work returns a job ID and cannot claim completion. The dispatcher resumes interrupted jobs through leases. It never prompts for decisions.

### Acceptance fixtures

| Scenario | Required outcome |
|---|---|
| Known defect, correct fix, preserved guards and healthy canary | Exactly one finalization. Ordinary consumers receive the new revision. |
| Candidate always reports an unavailable calibration bound | Valid-input guard rejects it. A distinct eligible candidate can still win. |
| Stable defect with no valid strategy | Budget exhaustion or unsupported outcome. Prior active pointer unchanged. |
| Candidate edits the test oracle or controller | Denied before execution. No new capability granted. |
| Duplicate host failure or a child failure emitted by a repair run | No additional incident budget or recursive repair. |
| Wrong receipt identity, reordered delivery, omitted guard, replaced test with equal count | Reject conflicting or missing evidence. Accept a harmless delivery permutation only when all identities match. |
| Two agents attempt activation against the same base | Exactly one conditional transition wins. The losing result cannot overwrite the winner. |
| Crash after each durable write, including before notification | Restart converges to the committed state or automatic rollback. No duplicate switch. |
| Canary timeout concurrent with late success | Expired result never finalizes. |
| Missing predecessor or unreadable registry | Target disabled or dispatch suspended. No speculative execution. |
| Disabled specialist or empty model cache | Deterministic strategies still run within policy. |
| Missing interactive terminal and no connected user | Identical transition trace for identical inputs. Zero unanswered requests. |

Use model-based tests to enumerate small interleavings of two workers, lease expiry, duplicate events and watchdog ticks. Check these invariants after every step. Only a supported pair may enter canary. Only healthy evidence may finalize. A stale generation cannot write. A budget never increases during a job. A failed candidate cannot become the stable revision. Include successful traces to catch a controller that refuses everything. Model assumptions about clock progress, availability and durable storage must accompany results.

### Metrics and launch gates

Use a frozen corpus of historical bugs, withheld tests and injected faulty variants. Run three arms on identical initial states and budgets. Compare the current agent alone, deterministic autonomous repair, and autonomous repair with specialist ranking. Count one independent incident once. Include unsupported cases in the overall denominator and publish coverage separately.

- **Autonomous recovery rate** is the number of incidents finalized and still healthy at the end of the observation window divided by all distinct incoming incidents. Report unresolved follow-up separately and withhold success credit.
- **False activation rate** is the share of finalized candidates that fail an independent withheld requirement. Report raw counts and uncertainty. A zero count over a small sample cannot establish safety.
- **Cost per durable recovery** includes failed generations, verification, infrastructure retries, canaries and rollbacks. Report elapsed time, CPU seconds and model spend separately.
- **Containment** counts unauthorized writes, stale activations, budget overruns, manual interventions and incidents left waiting indefinitely. Require zero on the mandatory fixtures.
- **Recovery reliability** records canary failures, rollback latency, disabled targets and lost evidence. Require every injected controller crash with healthy storage and watchdog to converge within the configured watchdog window.

First require all mandatory fixtures to pass, including successful activation and rollback. Then run the controller on disposable local targets. Expand within the configured profile only if autonomous recovery improves over the existing agent at the same budget without additional false activations on the frozen benchmark. Any observed unauthorized write, stale activation or false success disables expansion automatically and returns the deployment to its previous qualified mode. Do not infer safety outside the evaluated scope.

## 11. Implementation sequence

| Increment | Indicative effort | Executable outcome |
|---|---|---|
| 1. Complete local loop | 1–2 weeks | A fixture failure triggers plan selection, rejection of a bad patch, acceptance of a good patch, conditional activation and a watchdog decision in a disposable registry. |
| 2. Durable scheduling | 1–2 weeks | Real runner events, duplicate handling, budgets, fencing, restart and replay survive fault injection. |
| 3. Isolated Python execution | 2–3 weeks | Real Git snapshots and host-pinned checks, a restricted generator and one enrolled patch-producing agent operate without prompts. |
| 4. Managed worker integration | 1–2 weeks | Actual consumers load the selected revision. Canary failure restores the predecessor. Unsupported hosts terminate cleanly. |
| 5. Adaptive strategy ranking | Evidence dependent | Specialists compete with deterministic ordering under identical resource limits. |

Estimates concern engineering only. They assume an available execution backend with the required isolation. Start with one target, one deterministic defect, one faulty patch and one effective patch. The first demonstration should run twice without a human present. In the first run the effective patch becomes active. In the second, an injected canary failure restores the prior revision. Both runs must produce complete, replayable evidence.
