# Microbrains v2 · Autonomous repair from executable contracts

**Design baseline [0ab70d8](https://github.com/drtikov/microbrainsforagents/commit/0ab70d89c374c7f7411ae5e49734749737c10a82).** The [worker guide](AUTONOMY.md#contract-driven-worker-v2) describes the implemented profiles, shadow integration and remaining limits. This document describes the full target architecture. The [four local experiments](AUTONOMY_V2_EXPERIMENTS.md) describe the baseline before v2.

## 1. Decision

**Build an autonomous controller that discovers supported components, derives their required behavior from machine-readable contracts, finds counterexamples to proposed repairs and keeps a verified version serving.** A repair ends when the consumer demonstrably works within its declared scope or the affected capability is automatically isolated.

The current worker automates the middle of this process. It starts with a named target, a source file and a supplied plan containing an expected failure, examples and guards. It can select a mutation, compare revisions, run a canary and restore the old snapshot. The next investment should remove the work needed to prepare each job and increase the reliability of the result.

The first use case is **automatic recovery from version drift in coding-agent event adapters**. A supported producer changes a field spelling or null convention. Microbrains recognizes the version, detects the mismatch, builds a compatible mapping, verifies it against the contract, switches at a batch boundary and monitors the next imports. If the mapping cannot be determined, it isolates that stream while unrelated workloads continue.

No person selects a target, writes a per-incident test, chooses a patch, approves a deployment, labels an outcome or decides whether to restart. Existing installation policy and trusted producer specifications establish the authority available to the system. Lack of authority or knowledge is a terminal machine decision. There is no request for confirmation, escalation queue, indefinite wait or automatic expansion of privileges.

## 2. Evidence for the choice

| Repository observation | Consequence for the design |
|---|---|
| The current interpreter accepted **zero of 486 modules** outside tests and autonomy. It also accepted zero of 2,427 separately extracted top-level functions. | A more capable generator alone cannot make the existing execution path useful across this codebase. Introduce narrow execution profiles for operations the repository actually performs. |
| One built-in repair finalized and continued to report healthy despite **four wrong results in 48 specified cases**. | Repeating the same examples detects instability. It cannot reveal behavior those examples omit. Compile independent behavior checks. |
| Three other variants rolled back to the original defect and subsequent detection returned the same incident. | Separate rollback, continuity of service and successful repair. Keep duplicate suppression while allowing genuinely new evidence to start a bounded successor. |
| A small search over five threshold variants found a candidate matching all 48 specified cases in at most two attempts each. | Feed a diagnostic counterexample into the next constrained search. Validate the final result independently. |
| Two Blackbox field selectors disagreed in **13 of 49** synthetic input combinations, exactly where null handling differed. | Preserve source-specific semantics. Use a typed mapping profile and test missing, null, false and zero separately. |

[Methods, scripts and limitations](AUTONOMY_V2_EXPERIMENTS.md) accompany these observations. The five variants share a deliberately simple fault family. They are an engineering regression fixture. They cannot establish production repair rates or the incidence of adapter drift.

### Alternatives considered

| Direction | Benefit | What would still prevent unattended recovery? | Decision |
|---|---|---|---|
| Larger model or more collaborating agents | More candidate diversity | No independent definition of correctness or broader execution substrate | Keep as an optional proposer |
| General Python repository editing | Large potential reach | Environment capture, imports, external effects, ambiguous intended behavior and rollback | Defer until a profile can demonstrate those properties |
| More bounded proofs in the existing worker | Stronger reasoning about state transitions | Semantically incomplete plans and an extremely narrow input grammar | Apply to the new controller invariants in parallel |
| Contract-driven repair with typed profiles | Automatic discovery, test generation, rejection and reversible activation | Requires a known contract and a consumer that supports versioned dispatch | **Primary path** |

The most important test of this choice is whether independent contracts are available often enough. Measure that first. If most producer versions lack one, prioritize machine-generated contract publication from existing schema and release pipelines. Keep unsupported streams isolated.

## 3. What the system can know automatically

An **oracle** is a machine-executable rule for deciding whether the output is correct. The controller must establish its source before it observes any candidate. Use the first applicable source in the following table and check all other applicable hard constraints for conflicts.

| Available input | Machine decision | Permitted claim |
|---|---|---|
| Versioned producer specification plus independent consumer invariants | Resolve exact versions, compile the rule and check mutual consistency | Conformance within the compiled domain |
| Retained healthy reference with the **same semantic version** and independent validity evidence | Differentially compare against the retained version | Restoration of previously verified behavior |
| Partial invariants such as shape, bounds, monotonicity or conservation | Use violations to reject candidates. Activate only where the policy explicitly defines those invariants as a complete acceptance contract. | Satisfaction of the named properties only |
| Predicted values, a model vote, a candidate's own tests or a majority of past outputs | Use for hypothesis generation only | No independent success claim |
| Missing, contradictory or incompatible specifications | Isolate the affected capability and record a reason | No correctness claim |

A machine cannot infer from a few samples whether zero and null mean the same thing. A new producer version cannot silently inherit the old version's semantics. When an upstream specification is wrong, agreement with it can still yield wrong behavior. Require separately sourced consumer invariants, record dependency provenance and refuse a positive claim when the necessary independence is absent.

### Automatic discovery and enrollment

1. A local supervisor reads the existing trusted package manifest, installed adapter descriptors, host capability registry and versioned producer catalog. It also consumes host-owned verification failures and import counters. Incoming payloads cannot nominate a new executable or change policy.
2. A profile matcher identifies a supported operation by producer identity, schema version, consumer slot and exact effect type. It verifies the consumer actually resolves a managed revision. A source location or matching function name alone does not establish a target.
3. Resolve one writable artifact, its immutable dependency closure, the allowed output fields, the fallback and the reference rules. A deterministic compiler emits the plan and all required checks. Conflicting matches close as `ambiguous_profile`. No match closes as `unsupported`.
4. In one transaction register the plan, preserve the current revision, bind the consumer generation and schedule a baseline run. Existing eligible targets are discovered at startup. Later producer, contract and deployment events refresh only affected registrations.
5. The supervisor reconciles the complete discovery inventory periodically. Count rejected and unsupported targets in coverage figures. A target that disappears stops taking new jobs. Existing evidence remains historical.

The v2 path requires no per-job `plan.json`, interactive CLI enrollment or edits to a live checkout. An embedded installation can start with package-shipped contract bundles and an empty registry. A machine provisioner supplies the pre-existing authority boundary. If that boundary is missing, the supervisor can still inventory and simulate.

## 4. Architecture

```mermaid
flowchart TD
    S[Installed catalog and producer schemas] --> D[Discover managed consumers]
    D --> P[Compile immutable contract]
    E[Host events and health probes] --> J[Durable incident scheduler]
    P --> J
    J --> B[Reproduce and classify]
    B -->|Known defect| G[Generate bounded candidates]
    G --> V[Independent evaluator]
    V -->|Public counterexample and budget| G
    V -->|Conforms| H[Sealed qualification]
    H -->|Pass| A[Conditional activation]
    A --> C[Canary and live outcome monitor]
    C -->|Stable through horizon| F[Record durable recovery]
    C -->|Failure or missing signal| R[Restore verified service or isolate]
    B -->|No trustworthy oracle| R
    H -->|Contradiction| R
    R --> N[Close and deduplicate]
    F --> M[Outcome memory]
    N --> M
    M -. Rank optional work .-> G
```

The scheduler owns time, incident identity and budgets. The verifier owns expected results and observations. The activation service owns the pointer. The independent watchdog owns expiry and restoration. Specialist models can rank legal candidates. No model or generating process owns the acceptance rule, incident budget, enrollment registry or deployment authority.

### Code boundaries

| Existing implementation | Proposed change |
|---|---|
| [autonomy/cli.py](../aetheris_microbrains/autonomy/cli.py) | Keep v1 commands for compatibility. Add a noninteractive supervisor entry point with automatic discovery, reconciliation and health checks. |
| [autonomy/machine.py](../aetheris_microbrains/autonomy/machine.py) | Keep the restricted integer evaluator. Extract a profile protocol and add a finite projection interpreter with no source evaluation. |
| [autonomy/verification.py](../aetheris_microbrains/autonomy/verification.py) | Retain exact collection checks. Add independent typed oracles, deterministic domain enumeration, witness selection and explicit coverage receipts. |
| [autonomy/controller.py](../aetheris_microbrains/autonomy/controller.py) | Separate reproduction, candidate search, qualification and health reconciliation. Replace the single strategy loop with a bounded search that can consume counterexamples. |
| [autonomy/store.py](../aetheris_microbrains/autonomy/store.py) | Add immutable contract revisions, incident families, recovery budgets, verified fallback lineage, consumer receipts and post-activation outcomes. |
| [Recovery verifier](../aetheris_microbrains/recovery/verifier.py) and [PR gate](../aetheris_microbrains/pr_gate.py) | Continue to use host-owned receipts and preserve current restrictions. A source mutation uses the PR gate. A mapping artifact must pass its own structural policy. |
| [Blackbox adapters](../aetheris_microbrains/blackbox/adapters/base.py) | Consume a pinned data-only mapping per batch. Keep redaction, event authority and recording in the existing trusted host path. |
| [Host specs](../aetheris_microbrains/hosts/specs.py), [registry](../aetheris_microbrains/hosts/registry.py) and [doctor](../aetheris_microbrains/doctor.py) | Supply discovery metadata and diagnostics. Local canaries and catalog agreement cannot establish real callback delivery. No rewriting of enforcement settings. |

Add `autonomy/discovery.py`, `contracts.py`, `profiles/projection.py`, `search.py`, `supervisor.py` and `qualification.py`. Keep the dependency direction from optional adapters into the standard-library runtime. The runtime can operate with Blackbox absent. Register every module in the [packaging manifest](../aetheris_microbrains/core/packaging_manifest.py). Keep expensive work out of synchronous hooks and Rust control loops.

## 5. First consumer · self-maintaining event projections

A projection copies a permitted subset of input fields into an output record. The existing [Ouroboros adapter](../aetheris_microbrains/blackbox/adapters/ouroboros.py) omits selected fields whose value is null. The [RSI adapter](../aetheris_microbrains/blackbox/adapters/rsi.py) preserves explicit null. Start with **diagnostic metadata only**, such as non-authoritative timing fields. Keep event identity, actor, authorization, credentials, verdicts, cost accounting, labels, policy inputs and repair evidence outside the writable artifact.

The immediate value is preserving machine-readable diagnostics when a known producer format changes. If an exact deterministic mapping can be compiled directly, do that once. Search is justified only when multiple legal representations exist or the generated implementation fails its independent checks.

### Example of a machine-produced plan

The following example models a hypothetical version transition. It does not assert a change in a real upstream API.

```json
{
  "schema": "autonomy.contract/2",
  "target": "diagnostics/import-duration",
  "producer": "fixture/telemetry-v2",
  "consumer": "diagnostics/duration-v1",
  "profile": "projection/1",
  "operation": "copy_ms",
  "inputs": ["duration_ms", "elapsed_ms"],
  "output": "duration_ms",
  "value_type": "nonnegative_int32",
  "missing": "omit",
  "null": "preserve",
  "conflicting_aliases": "reject_record",
  "unknown_fields": "drop",
  "effects": ["publish_local_mapping"],
  "fallback": "omit_optional_projection"
}
```

The semantic contract defines allowed aliases, unit, value domain, null behavior and conflict resolution. A generated mapping chooses among permitted encodings. It cannot change those rules. The first interpreter supports direct copy, selection of an explicit alias and omission. No arbitrary Python, templating, network access, new output keys, unit inference or executable expressions.

| Input | Required consumer result |
|---|---|
| Neither alias present | Omit the field |
| Only `elapsed_ms=0` | Preserve integer zero |
| Only `elapsed_ms=null` | Preserve explicit null in this profile |
| Both aliases equal, same type | Emit one value |
| Both aliases disagree, including null versus zero | Reject the record with a bounded reason |
| Boolean false, negative value or overflowing integer | Reject the invalid value under the frozen rule |
| Additional unlisted fields | No additional output keys |

The verifier compares **typed** values. Python equality alone would conflate `False` and `0`. Treat absent, present-null, false, zero and empty text as distinct. The projection interpreter cannot read unlisted fields. Persist only bounded error classes and synthetic fixtures. Keep existing sanitization after projection and before recording. Verify that no new event field can enter a trusted success predicate.

### Worked automatic recovery

1. A local importer receives an authenticated schema-version event from its producer registry. A diagnostic counter shows an unexpected rise in missing durations. The counter triggers a comparison but cannot establish what the new alias means.
2. Discovery resolves a versioned declaration that permits `elapsed_ms` in the same unit. The independent consumer schema requires `duration_ms`. The current mapping drops the new alias on a synthetic fixture.
3. The compiler builds a candidate that supports both aliases. A diagnostic probe detects the case where both are present but disagree. The next mapping uses the declared conflict action. If no such action exists, the controller isolates that projection.
4. The verifier checks typed fixtures, the whole declared finite abstraction where justified, sanitization and the unchanged trusted fields. It compares old and new implementations side by side without emitting duplicate records.
5. The host publishes the immutable artifact for a new import batch. The consumer acknowledges the exact artifact ID and generation. Its first bounded workload must preserve event counts, required fields and rejection reasons within the contract.
6. On success, subsequent batches use the mapping. On a violation, restore a compatible verified mapping or omit the optional diagnostic projection. Continue recording unaffected event data only if the existing consumer contract permits that degradation.

If the producer gives no trustworthy meaning for a new field, never guess from its spelling. If two versions legitimately disagree on null semantics, maintain two mappings. A change to a producer specification invalidates the plan before any previous result can be reused.

## 6. Verification that drives repair

### Independent contract compiler

Build the test oracle in a different implementation from the candidate compiler. For projections, use a small truth-table evaluator over typed inputs. For threshold functions, use a bounded input/output table or frozen reference specification. A common compiler generating both candidate instructions and expected answers would give a single defect two votes.

Track each check's origin and allowed use.

| Check class | Who sees it? | Effect |
|---|---|---|
| Reproduction and diagnostic witnesses | Search process receives bounded, synthetic examples | Eliminate a specific class of faulty candidates |
| Mandatory preservation checks | Verifier controls exact collection and expected values | Any regression disqualifies the candidate |
| Sealed qualification | Verifier only | Failure closes this contract attempt. No adaptive retry against the hidden set |
| Independent consumer canary | Supervisor and watchdog | Observed integration failure or missing delivery triggers recovery |
| Longitudinal health | Outcome collector | Can revoke a prior success and prevent strategy reuse |

### Coverage must have a precise meaning

For the calibration experiment the declared domain has four previous states and twelve inputs, so complete coverage is 48 distinct pairs. Repetition never raises this count. A consumer requesting a value outside an exhaustively qualified domain must be routed to a compatible reference or receive a typed unsupported result, unless a separately established rule covers it.

For projections, enumerate meaningful field states, alias conflicts and boundary values. A finite set of representative values establishes only sample coverage unless the instruction grammar and observable behavior justify the partition. For example, a copy-only interpreter can establish exact pass-through by a structural check of its permitted source and destination. Tests with three integers alone cannot show exact copying for every integer. Record one of `exhaustive_domain`, `structural_plus_cases`, `sampled` or `incomplete`. Policy fixes the minimum before search. An oversized grid never quietly falls back to sampling.

### Bounded counterexample-guided search

```text
resolve immutable contract, authority and consumer generation
if independent oracle is unavailable: isolate affected capability
reproduce defect and establish preserved behavior
if healthy: close unchanged
if unstable: route to compatible fallback and close unstable
while budget permits:
    reserve generation, execution and verification cost
    propose a distinct legal artifact
    reject forbidden effects before dispatch
    check all previous diagnostic witnesses
    compare against the independent oracle
    if a public contradiction exists:
        retain a minimal typed witness and exclude the inconsistent candidates
        continue
    require every preservation check and the declared coverage level
    if sealed qualification fails: quarantine and close
    conditionally publish, observe the consumer and reconcile
    return the terminal machine outcome
restore verified service or isolate and close exhausted
```

For the threshold family in the experiment, suppressing the positive value one implies a threshold below one. This can prune several candidates. Apply that inference only under the matching grammar. For an unrestricted generator, reject the exact candidate and keep the witness. Never generalize from it without a valid elimination rule.

Use deterministic tie-breaking by effect scope, number of changed operations, estimated cost and artifact ID. Models can reorder remaining legal work. Never use a model score as a correctness criterion. The absence of a model must leave a deterministic working path.

## 7. Continuous recovery without endless retries

The current [registry](../aetheris_microbrains/autonomy/store.py) derives a job key from target, base and profile. [Detection](../aetheris_microbrains/autonomy/controller.py) returns an existing job for those same inputs. That protects against retry storms. A second generation needs a controlled way to react to genuinely new information.

### Separate four identities

| Identity | Bound information | Rule |
|---|---|---|
| Delivery | Producer and invocation ID | Duplicate deliveries are idempotent. Conflicting reuse is rejected. |
| Incident family | Consumer, affected operation, normalized failure class and semantic contract lineage | Owns cumulative cost, cooldown and suppression across retries and rollbacks. |
| Attempt | Family, exact base, generation, contract digest, admissible evidence revision and strategy | All work is reserved before dispatch. Duplicate artifact content cannot consume another evaluation. |
| Activation | Target generation, artifact, verifier receipt, policy epoch and fallback record | One conditional transition wins. A stale result cannot advance another generation. |

An incident can receive a successor only after a new independently verified contract, a newly confirmed public counterexample, a relevant dependency revision or restoration of a previously unavailable execution capability. A timer, repeated callback, random seed, agent rename, rollback generation or paraphrase cannot mint a new budget. Enforce both family and target-wide limits so a sequence of cosmetically different incidents cannot consume unbounded resources.

**Proposed initial limits.** Preserve the existing cap of three candidate slots per job, 300 seconds before activation, 30 seconds per process, one infrastructure retry and a 60-second canary. Start with at most two successor jobs per family in 24 hours, one activation in flight per target, and 4,096 cases per exhaustive job. Bound stored witnesses and generated bytes. Reserve verification and restoration capacity separately. Tune these limits from recorded cost distributions. If a family exhausts its budget, close it. A later capacity refill alone cannot reopen it.

### Serving state and incident outcome are independent

| Incident outcome | Serving state | Interpretation |
|---|---|---|
| `repaired` | `verified_primary` | Candidate survived qualification, consumer acknowledgment and the observation horizon |
| `restored` | `verified_fallback` | A compatible predecessor or independent reference is serving. Original defect remains open in history. |
| `contained` | `degraded` | Optional capability is omitted under an explicit consumer rule |
| `unsupported`, `conflict`, `exhausted` | `isolated` when no compatible fallback exists | The affected capability cannot serve. Other targets continue. |
| `superseded` | Current winner's state | This attempt lost its lease or generation race. It cannot modify the winner. |

Keep a separate `last_verified` pointer per semantic contract. The previous revision can be the very revision that raised the incident. Restoring those bytes can restore the same defect. Verify compatibility, health and current authority before routing traffic. If no compatible revision exists, automatically select the permitted degradation or isolation path.

### Durable transitions

Add versioned SQLite tables for contract revisions, incident families, immutable attempts, typed witnesses, qualification receipts, serving revisions and consumer acknowledgments. Reuse the current transactional outbox, generation checks and leases. Store a unique reservation for each expected result. Persist an evidence manifest before switching a pointer.

A transaction can atomically publish a local pointer and its outbox event. A separate consumer may crash before loading it. Require a second acknowledgment carrying the exact generation, artifact and batch ID before finalization. Reject duplicate conflicting receipts. Never count an outbox entry as delivery. Readers pin one revision for a whole batch. If a deadline, lease or policy epoch changes during activation, abandon the tentative candidate.

An independent watchdog reconciles expired reservations and tentative activations after restart. A dispatcher with unreadable state refuses new managed work. An uncertain deadline after a clock discontinuity invalidates the canary. A missing acknowledgment, absent metrics or zero eligible live events leaves field performance unknown. Automatically end probation at a fixed deadline and route to the compatible fallback or degradation path. Do not retry until a qualifying event occurs.

Migration is additive. Snapshot the v1 registry, create v2 tables transactionally, import immutable lineage and leave v1 targets on their existing execution path. A historical v1 finalization has no v2 coverage or consumer receipt. Requalify it before assigning `last_verified`. Never let v1 and v2 writers own the same target concurrently. A failed migration keeps the original database authoritative for untouched v1 targets.

## 8. Autonomous learning and release control

A specialist earns a larger role by improving measured recovery under a fixed budget. Begin with the existing [strategy memory](../aetheris_microbrains/autonomy/controller.py) and a deterministic compiler baseline. Use the following automated progression.

1. **Shadow.** Record the model's ranking before the deterministic search runs. Never expose private oracle contents to the ranker. Join delayed outcomes by immutable attempt ID.
2. **Offline comparison.** Replay all legal strategies on a fixed sample of disposable tasks. Split related faults, repositories and producer versions together. Hold out later versions. Compare against direct compilation, a static order and the current v1 loop where applicable.
3. **Limited routing.** Enable a new ranking only for a policy-defined fraction of eligible jobs after the benchmark gate passes. Keep mandatory checks, budget ceilings and authority unchanged. Selection is deterministic for each incident family.
4. **Automatic retirement.** Any integrity violation, excess rollback rate or missing evaluation data returns routing to deterministic selection. Record reversals against the original strategy. An evidence gap cannot count as a success.

Labels come from typed, independent observations and the final serving state. No annotation tasks are created. A successful local canary supplies a local result only. Correlated observations or benchmarks produced by the candidate itself cannot create an independent label.

### Measurements

Report the counts at every stage from discovered operations through supported profiles, independent contracts, reproduced defects, attempted repairs, activations, acknowledged consumers and durable outcomes. Publish both per-profile figures and whole-inventory totals.

- **Autonomous coverage** is the number of discovered operations with both a supported profile and a callable independent oracle divided by all discovered operations.
- **Durable repair rate** is the share of distinct confirmed incidents with a corrected primary still healthy at the horizon. Include timeouts, unsupported cases and missing follow-up in the denominator. Report unclassifiable incoming signals separately.
- **False success** counts an activated candidate contradicted by withheld requirements or later authoritative observations. Report the numerator, eligible denominator, missingness and uncertainty.
- **Continuity** measures time without a verified serving path, including periods when the worker process remained alive. Report degradation and isolation separately.
- **Efficiency** includes total CPU time, attempts, optional inference cost and recovery work per durable repair. Record the cost of unsuccessful jobs.
- **Independence** counts manual interventions, blocked jobs waiting for a person and outcomes that depend on human labels. The target for each is zero.

### Machine-controlled launch policy

The following numbers are proposed pilot settings. Actual performance and uncertainty must be measured separately.

| Stage | Automatic promotion condition | Automatic failure action |
|---|---|---|
| Disposable fixtures | All required positive and negative controls pass, including the 48-case grid, null handling, missing receipts, stale leases and forced watchdog recovery | Disable the failing profile and rerun diagnostics once under its existing budget |
| Synthetic fault corpus | At least 100 distinct held-out faults across three contract families, zero unauthorized writes or false successes, and more durable repairs than the static baseline at equal cost | Keep the prior qualified implementation |
| Shadow imports | At least 1,000 eligible synthetic or replayed records per adapter with exact protected-field preservation and no duplicate recording | Revert to the original importer and quarantine the candidate |
| Local diagnostic canary | First bounded batch acknowledges the correct version within 60 seconds. Every required check passes. | Restore the prior compatible mapping or omit the optional projection |
| Wider local routing | At least 100 distinct eligible live batches across one day with complete follow-up and no protected-field divergence or late regression | Close the rollout at its deadline and retain the prior qualified route |

These gates apply only within the provisioned diagnostic profile. Neither successful experiments nor an automated promotion can grant remote publication, expand into physical controls or change security policy. Insufficient volume closes the rollout without promotion. The system continues serving through the last compatible path. A new complete evidence batch may trigger a later evaluation within the budget.

## 9. Delivery sequence and acceptance

Planning estimates assume the existing SQLite registry, Python runtime and optional Blackbox integration. The sequence defines engineering scope. The installed system advances through runtime stages using machine evidence only.

| Order | Work | Indicative effort | Executable exit criterion |
|---|---|---|---|
| 1 | Counterexample loop and complete-domain receipts | 1–2 weeks | Run the five variants without individual plans. No supported candidate disagrees on the specified grid. Record all 48 distinct inputs or withhold the exhaustive claim. |
| 2 | Discovery, typed contracts and projection interpreter | 2 weeks | Boot from an empty registry, discover fixture consumers, generate both null policies and distinguish all 49 pairs. Reject ambiguous producer identities. |
| 3 | Successor budgets and verified fallback lineage | 1–2 weeks | A duplicate event does no new work. New independent evidence permits a bounded successor. Repeated rollback never restores budget or marks the original fault repaired. |
| 4 | Consumer integration and independent watchdog | 2 weeks | Two real Blackbox import paths run in shadow. Interrupt every durable transition, restart and verify generation ownership, no duplicate records and correct degradation. |
| 5 | Automated qualification and adaptive ranking | 1–2 weeks plus evidence collection | Evaluate the frozen corpus, automatically promote or retain the baseline and demonstrate automatic retirement on injected drift. |

### Mandatory fault-injection suite

- Feed an unknown producer version, contradictory schemas, an unsupported effect and a missing oracle. Each must terminate without dispatching a generator or requesting input.
- Replace a check by another with the same count, duplicate a case, omit a domain cell and submit a witness for an old generation. None may produce a complete receipt.
- Exercise constant output, always-deny, type confusion between false and zero, an unknown alias, both aliases present and missing versus null. Include a clean positive control for each contract.
- Run two controllers against one generation. Crash before and after each reservation, switch and acknowledgment. Replay notifications out of order. Check that the stable pointer advances once and that a stale watchdog cannot undo a later winner.
- Force an unavailable fallback, a still-defective predecessor, a delayed regression, a missing consumer, disk write failure and clock discontinuity. Require bounded degradation or isolation and exact reason codes.
- Repeat with no network, no interactive terminal, no model service and no connected user. Assert zero interactive requests and identical deterministic decisions from identical inputs.

Use [the existing state-machine specifications](../spec/ArbiterRecovery.tla) as a starting point for a separate bounded model of two workers, one consumer and one watchdog. Check single-winner activation, non-increasing budget, stale-writer exclusion, no finalization without matching evidence and eventual closure under explicit progress assumptions. Include traces that reach success and restoration. Keep model evidence distinct from execution tests, following the [assurance implementation](ASSURANCE.md).

### First implementation milestone

Build one unattended demonstration that starts with an empty registry and a packaged machine-readable threshold contract. Inject the five variants, discover them, derive the checks, generate counterexamples and serve corrected outputs through the real controller. Then inject a failed consumer acknowledgment and remove the compatible fallback. The expected final state is automatic isolation of that capability with the rest of the worker still available.

**The milestone is complete when the demonstration can account for every target, every attempted change and every final serving decision without a person supplying a judgment.**
