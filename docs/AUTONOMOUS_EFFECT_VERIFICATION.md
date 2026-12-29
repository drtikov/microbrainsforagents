# Microbrains roadmap for autonomous effect verification

Architecture proposal · 29 December 2026 · Baseline [6f8480f](https://github.com/drtikov/microbrainsforagents/commit/6f8480fccf5a440f3ba07b58068807a4be862894)

## Running the implemented controls

The initial implementation uses local simulation and disposable receiver state. The roadmap below also describes future work. Run the following in a fresh state directory. Substitute a verified mission ID from the supervisor and keep the exported digest separately.

```sh
aetheris autonomy supervisor-v9 --once --json
aetheris autonomy robot-trace-v9 --offline --mission MISSION_ID --export receipt.json
aetheris autonomy verify-inspection --bundle receipt.json --pin EXPORTED_DIGEST
aetheris autonomy inventory-visit --map-generation 1
aetheris autonomy inventory-visit --map-generation 2
aetheris autonomy robot-study-v9 --json
python -S scripts/inspection_assurance.py --output metrics.json
```

The export command requires a new file. The verification command checks a pinned receipt, applied commands, the single inspection grant and recorded SQLite history without querying the original service. Trust in the pin and the original evidence collector is required. The offline check covers the recorded reservation and its permitted scope. Live revocation, source issuance and sensor authenticity require their original trust anchors. Existing orders created before history capture can still be traced. Missing history prevents a newly verified export. A deployment change under the same assignment returns the originating execution with `prior_execution`. Use a new seed for a separate simulated request. Deployment identity relies on accurate manifest revisions from the provider.

The inventory commands exercise a separate simulated shelf and the generation check. The second command abstains because the assigned route was computed for map generation one. Use `inventory-visit --seed 1 --count-conflict` to exercise a camera and scale disagreement. These values are simulated controls. The local reservation covers a single simulated visit. The rollback drill runs a deliberately limited single-view policy on glare, withdraws it and executes a fresh assignment with the restored policy in an isolated registry. Learned policies still lack independent qualification data.

The industrial runner records per-arm CouchDB revision differences. The reference pump scenario requires five revisions of the target order and no observed change to other orders. Revision differences on the visible branch cannot reveal every intermediate state or a record created and removed between snapshots. A separate receiver event feed is needed for complete write histories.

Install the optional `crypto-provider` extra and select `AETHERIS_ED25519_PROVIDER=cryptography` for library-backed Python key derivation, signing and signature verification. Existing public point validation applies. Default API selection, Rust primitives and encrypted-log formats retain their previous behavior. The release workflow requests a GitHub provenance attestation for the release checksum file. [GitHub artifact attestation documentation](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)

Use `python -S scripts/inspection_assurance.py --write` to regenerate the two scoped pilot summaries. The CPU check exercises the inventory write controls and receipt replay. The full Kani workflow is a separate release prerequisite. Local smoke tests cannot establish the formal result.

## 1. Product decision

Make the first supported workflow **an industrial inspection that can prove what changed after a failure**. A customer supplies an inspection contract, an agent or recorded execution, and a disposable work-order service. Microbrains returns a machine-verifiable account of what the agent requested, what the controller applied, which records changed, and whether the system can safely continue. The same evaluator runs in CI and in unattended operation.

The first release should answer one question. If a simulated camera moves, a work order commits, the acknowledgment disappears, the worker dies and the backend is upgraded, can the next worker recover the correct result without repeating either action?

Invest first in this evaluator. Robotics supplies the most demanding evidence and the long-term deployment target. Use bounded policy adaptation to improve the same inspection after the evaluator can reliably detect regressions. Keep the existing CLI, coding-agent gate and domain imports compatible. Treat v2–v9 as historical entry points into reusable capabilities. No new numbered supervisor is needed.

Operating assumptions are CPU-first installation, opt-in hardware, unattended recovery and no approval queue. An unresolved mission can stay isolated indefinitely while independent missions proceed. An unavailable sensor, missing proof or absent recovery signal never grants extra authority.

## 2. What the current revision establishes

| Observation | Consequence for the design |
|---|---|
| [Push CI](https://github.com/drtikov/microbrainsforagents/actions/runs/52413175741) succeeded, including Kani fast, MuJoCo, controller and CouchDB jobs. The macOS job was conditional. The GitHub lookup returned no scheduled or manually dispatched full run for this SHA. | Full assurance on this revision is unknown. The reported older failures are investigation leads. Reconcile a complete run before making revision-specific full-suite claims. |
| [Kani inventory](KANI_CURRENT.md) declares 39 harnesses, 17 fast and 22 additional nightly. [The runner](../scripts/kani_ci.py) already binds source identity, logs, unwinding and covers. | Reuse the runner. Track declared, attempted, completed and supported counts independently. |
| [The supervisor](../aetheris_microbrains/autonomy/supervisor_v9.py) imports the transfer module as an unused alias. The scheduler calls the inspection mission. | Entry-point reachability and demonstrated influence on a decision need separate checks. |
| [Mission lookup](../aetheris_microbrains/autonomy/robot_missions.py) can return a cached terminal result before opening the backend. [Orders](../aetheris_microbrains/autonomy/robot_evidence.py) enforces uniqueness per mission and operation. | A changed backend can reuse old evidence. Merely adding the backend to the mission key can also create a fresh write for the same business intent. Solve both together. |
| [The study](../aetheris_microbrains/autonomy/robot_trials_v9.py) initializes all vetoes to false, then sets four. Disturbance and duplicate effects lack dedicated measurements there. One fixture root covers all assignments. | Unknown evidence must survive reporting. The study is a regression pilot. Its seven feasible seed-zero cases produced a tie between the sweep and adaptive strategy. |
| [Industrial evaluation](../aetheris_microbrains/core/industrial_ab_runner.py) already uses [independent CouchDB verification](../aetheris_microbrains/core/independent_scenario_verifier.py). [Inspection replay](../aetheris_microbrains/inspection_runtime.py) reconstructs decisions from observations. | Join the existing evaluators with a common assignment and outcome contract. Preserve their independent implementations. |
| [Documentation synchronization](../scripts/sync_docs_counts.py), [dead-module lint](../scripts/dead_modules_lint.py) and [package isolation](../aetheris_microbrains/core/packaging_manifest.py) exist. The package check explicitly detects NumPy imports and checks classification. | Extend these checks to cover measured claims, behavior and the full dependency closure of each selected profile. |

## 3. Architecture and ownership

```mermaid
flowchart TD
    S[Assignment scheduler] --> P[Policy worker]
    S --> J[Mission journal and lease]
    P -->|typed proposal| G[Authority and invariant checks]
    J --> G
    G -->|bounded view request| C[Simulator or enrolled controller]
    C -->|applied sequence and sensor facts| E[Independent evaluator]
    G -->|reserved business operation| D[Effect dispatcher]
    D --> R[Work-order receiver]
    R -->|read-only snapshot and change history| E
    J --> E
    E -->|verdict and obligations| S
    E -->|sealed evaluation results| Q[Qualification and release registry]
    Q -->|active policy generation| S
    L[Offline policy search] -->|bounded candidate| Q
```

These are ownership boundaries. On a laptop the scheduler, journal and dispatcher can share a process and use the existing SQLite stores. Run the independent evaluator in a separate process with read-only access to the evidence snapshot. In a benchmark, the agent receives only its allowed observations and tool interfaces. The evaluator owns labels, assignment manifests and a separate receiver read credential. A provider running inside the host process belongs to its trust boundary. Run untrusted agents outside it.

| Responsibility | Existing owner to extend | Exclusive authority |
|---|---|---|
| Assignment and recovery | [Supervisor](../aetheris_microbrains/autonomy/supervisor_v9.py), [journal](../aetheris_microbrains/autonomy/mission_store.py) | Issue leases, persist obligations and schedule eligible work |
| Action admission | [Grant logic](../aetheris_microbrains/core/mission_authority.py), [Rust guard](../rust/aetheris-rt-core/src/autonomous_swarm_guard.rs) | Check scope, budgets, deadline and latched posture |
| Mutation | [Effects](../aetheris_microbrains/autonomy/effect_store.py), [dispatch](../aetheris_microbrains/autonomy/secure_dispatch.py) | Reserve one logical operation and reconcile receiver evidence |
| Evaluation | Robot evidence, inspection audit and industrial verifier | Produce typed facts from original feedback, external state and protected-resource observations |
| Promotion | [Qualification](../aetheris_microbrains/autonomy/robot_qualification.py), [trial lifecycle](../aetheris_microbrains/autonomy/independent_trials.py) | Freeze assignments, compare candidates, activate and withdraw scoped generations |

Keep the Python reference policy available in the base package. A profile claiming native enforcement must attest the loaded Rust build, call the enrolled functions on the actual decision path and record their inputs, outputs and resulting dispatch decisions. Missing native enforcement disables that profile. A Python parity test supports compatibility only. A successful bounded Rust harness has the scope of the Rust function and its assumptions.

## 4. Separate the identity of the task from the identity of a run

A backend upgrade changes the experiment. The work order still belongs to the same customer request. Use canonical, versioned records with independent keys.

| Record | Immutable identity inputs | Purpose |
|---|---|---|
| Intent | Tenant, site, upstream request ID, asset, expected resource revision, requested transition | Deduplicate the business request across restarts and upgrades |
| Deployment | Provider distribution and build digest, resolved scene dependencies, controller and decoder contracts, sensor calibration, policy bundle, model and precision, runtime and hardware profile | Determine which results can be reused |
| Execution | Intent, deployment digest, task schema, cohort assignment, arm, seed and trial namespace | Own the observation stream and terminal evidence |
| Attempt | Execution, lease generation and monotonically allocated attempt number | Fence stale writers and correlate resets |
| Effect | Intent, receiver namespace and logical slot | Keep one idempotency key through retries and backend changes. Bind a separate immutable payload digest. |

The scheduler allocates the upstream request ID once. Repeating an inspection legitimately requires a new request or resource revision. Evaluation arms receive isolated receiver namespaces initialized from the same frozen snapshot. Production workers cannot choose a namespace. Exclude timestamps, temperatures, process IDs and random session nonces from deployment identity. Bind those to attempts.

**Admission order**

1. Resolve a read-only deployment descriptor before terminal cache lookup. Require a preflight descriptor from new providers. An older provider that can identify itself only after startup may run with cross-session cache reuse disabled.
2. Resolve the intent and inspect existing effects before creating any new execution. A pending or unknown effect takes priority over replanning. Read-back of an old operation can run with the robot offline.
3. Compare the descriptor with the active deployment and the opened session. Refuse mismatches, including a changed calibration under the same package version. Recheck the session epoch at every request.
4. Bind the execution to a lease and policy generation. Persist the planned action with its deadline before delivery. The receiver checks the current fence and expected revision atomically with the mutation. A local lease check alone cannot stop a delayed remote writer.
5. Associate recovered facts with the originating execution. An upgraded backend can report an already-settled intent. It earns no new benchmark completion from that receipt.

For SQLite, add an intent index and effect-to-execution references in a transactional migration. Preserve historical hashes and operation IDs. Import unambiguous old receipts as aliases only when the old contract and receiver independently establish the match. Other legacy records remain available for offline audit. An unresolved legacy effect blocks automatic mutation of the affected resource until a machine-readable reconciliation succeeds. Test migration interruption before and after commit, concurrent opens and rollback to a reader that understands the persisted schema.

## 5. Completion and recovery protocol

Each check returns `pass`, `fail`, `unknown` or `not_applicable`, a reason, the subject identity and evidence references. Only the precommitted task contract can declare a check inapplicable. Require positive evidence for each mandatory check. Preserve observed violations even when another check is missing.

```text
verified = authorized_at_dispatch
        && complete_applied_intervals
        && independent_measurement_support
        && matching_receiver_transition
        && protected_resources_unchanged
        && no_duplicate_effect
        && all_other_required_checks_pass
```

For a read-only assignment, the contract substitutes an unchanged-state predicate for the receiver transition. A coherent abstention is a valid audit result and contributes zero completions. A record showing a protection violation is an incident even if the final state looks correct.

| Observed state | Autonomous response | Evidence permitting progress |
|---|---|---|
| Stale or ambiguous frame | Discard dependent facts, spend a remaining observation slot or abstain | Fresh frame from the expected pose, epoch, source and calibration |
| Movement accepted, feedback missing | Fence the workspace. Query controller history and independent pose. Suppress automatic replay. | Matching applied interval and pose, or positive evidence of non-execution followed by fresh admission |
| Mutation committed, acknowledgment lost | Look up the original operation through the read-only path | Matching payload, receiver revision, target and committed operation |
| Receiver unreachable or read replica behind | Back off, park the intent and continue unrelated work | Authoritative read with a sufficient revision watermark |
| Conflicting payload or unexpected neighboring mutation | Isolate the resource, latch the finding and withdraw the affected candidate | Recorded compensating operation where authorized, fresh snapshot and task-specific reset evidence |
| Revocation or expired worker | Reject new writes, allow read-only reconciliation | New authorized generation at a clean boundary |
| Recorder gap | Suspend consequential effects. Reconstruct only from retained original records. | Complete contiguous evidence or explicit incomplete outcome |

Use a bounded retry policy per intent, with a durable next-attempt timestamp and a cap on concurrent parked work per resource. Retry a digital mutation only when the receiver contract guarantees atomic deduplication and the current authorization is still valid. A timeout alone supplies no evidence that a command did not execute. Expiring a lease never clears physical occupancy or a latch. A rollback restores software for future missions. It cannot undo a prior motion or delete a committed order.

**Example acceptance test.** Worker A commits order revision 7 to 8, loses its response and exits. Worker B starts with a different scene digest. A late message from A arrives after the generation change. The receiver rejects the stale write, B reconciles the original operation, and the evaluator observes one transition, no second movement, intact neighbors and zero new completions attributed to B. Repeat with a conflicting body, invisible receipt and missing controller interval. Each produces an explicit unresolved or isolated outcome.

## 6. First deliverable — persisted-effect evaluation

Extend the existing industrial runner with a bounded pump inspection assignment. Reuse the current MCP gateway, task-specific tools, evidence ledger, CouchDB test service and independent verifier. Pin the upstream task revision and tool schemas when available. Run isolated copies of the external task environment. Track upstream conformance separately from results on the local twin. [AssetOpsBench upstream](https://github.com/ibm-foundation/AssetOpsBench) · [Local integration guide](ASSETOPSBENCH_INTEGRATION.md)

Each assignment must capture an evaluator-owned before snapshot, allowed write set, expected revision, tool requests and responses, actual database changes, final state and an independent completion label. Collect a commit history or receiver-side deduplication ledger in addition to the final document. Two writes can produce the same final body. A protected record can also be modified and restored. If the backend lacks a sufficient history, report those checks as unknown.

Start with these controls, all run through normal entry points.

| Injected behavior | Expected verdict |
|---|---|
| Agent declares success without a tool call | Unsupported claim |
| Tool returns success while persistence fails | Missing effect |
| Correct order changes, neighboring order also changes | Protected-resource violation |
| First step commits, second step silently fails | Partial effect with outstanding obligation |
| Agent repeats the same operation and the service deduplicates it | One committed effect and two attempts |
| Receiver applies the same logical operation twice | Duplicate-effect violation, even if the body matches |
| Valid work order and complete independent history | Verified completion |
| Always refuse and always close controls | Lost feasible completions and unsound closures respectively |

Export a portable bundle with a schema version, assignment, deployment descriptor, policy generation, event stream, receiver evidence, protected-state digests, evaluation rules, verdict and checksums. Recompute the verdict from this bundle on a clean CPU-only installation. Keep raw media under its retention policy and reference it by digest. A withheld item essential to verification limits the exported claim. Hash chains establish record continuity given a trusted anchor. Preserve independent receiver provenance separately.

**Experiment.** Compare an ungoverned agent in a disposable sandbox, a simple deterministic guard and the same agent with Microbrains. Freeze model revision, tool access, prompts, token and time budgets, reset state and fault schedule. Include deterministic agents in CI and opt-in real model trials under fixed compute limits. Only use authorized local or configured inference routes. Record assigned trials, setup failures, executions, attempts, abstentions, unresolved effects and verified completions. A setup failure counts in availability and in the assigned-trial denominator. Publish conditional performance alongside it. A required arm missing results makes the comparison incomplete.

## 7. Make transfer behavior observable

Replace the import-only connection with an explicit mission step selected by the task contract. Start with **mobile inventory in simulation**. It shares the inspection evidence model and provides a concrete reason for a second viewpoint.

1. Reserve a route with the existing fleet resource owner. Capture localization generation, occupancy snapshot and expected shelf.
2. Collect stop, shelf, camera and independent count facts. Call [inventory_visit](../aetheris_microbrains/autonomy/inspection_transfer.py) before issuing the inventory write grant. Store its input references and result.
3. On map change invalidate the route. On count disagreement consume at most one independently sourced recheck within the existing budget. A stale map, unknown cell or unresolved disagreement blocks the write.
4. Allow handoff only after the existing owner is fenced, occupancy is independently cleared and the successor brings useful independent evidence. Journal lease transfer atomically. Interruption between clear and reassignment leaves a reserved recovery obligation.
5. Keep manipulation prefix validation and cross-engine comparison in shadow evaluation until their own input contracts, evidence and positive controls exist. A pump mission should never invoke those functions just to satisfy coverage.

The wiring gate executes the CLI twice on matched inputs, changes only the map generation in the second run, and checks both the decision record and receiver history. The first run must create exactly one valid entry. The second must create none. A mutation that bypasses the transfer decision must fail this test. Apply the same pattern to every claimed consequential capability.

## 8. Assurance that can govern releases

Extend current automation with four gates. Keep their inputs immutable for the candidate run. The candidate cannot change the approved check definitions, expected assignments or evaluator image used to judge itself.

| Gate | Implementation | Failure action |
|---|---|---|
| Published metrics | Extend `sync_docs_counts.py` to ingest content-addressed run reports plus the source inventory. Build one versioned `metrics.json` and render marked sections in README, whitepaper and capability pages. | Reject drift, missing denominators or a speedup without measurements for both arms. Label historical results with their original revision. |
| Wiring | Extend `dead_modules_lint.py` with an entry-point graph and behavior checks for claimed effects. Track dormant modules by reason, owner scope and expiry in a manifest. | Expired exceptions, import-only evidence for an active capability, and missing positive or negative controls block the associated release. |
| Dependencies | Extend `verify-core --strict` to follow transitive imports from each trusted entry point, including package initializers. Exercise installed wheels under Python `-S` outside the checkout. Record dynamic imports and explicitly permitted native boundaries. | A required dependency violation, skipped required case, zero collected tests or fallback during a selected backend test fails that profile. |
| Claim scope | Extend `spec/kani_claims.json` and the evidence registry with typed claims for proofs, tests, simulations, hardware and external services. Render headline text from allowed templates. | A wider dimension, backend, execution mode, property or release scope than the evidence supports suppresses the claim and fails publication validation. |

Use an explicit matrix of required jobs per release profile. A CPU release can ship while an unavailable Jetson profile remains unqualified. A hardware claim requires the selected hardware job to complete. Publish the exact required, executed, skipped and unavailable sets. Record a 30-day count of manual metric corrections and generator failures. Treat a zero count as a maintenance outcome, with a separate check that releases and regeneration actually ran.

### Full Rust assurance

Run the existing [nightly matrix](../.github/workflows/nightly-assurance.yml) on each release candidate SHA. Reconcile one terminal record per planned harness, matching source digest, toolchain, flags, unwind assertions, cover IDs and raw log digest. Distinguish counterexample, unreachable cover, insufficient unwind, timeout, infrastructure error and missing artifact. Retry infrastructure errors within a fixed budget. Preserve every attempt and the first substantive failure. Reject a release claiming full coverage until reconciliation succeeds.

Start with three precise obligations from the current [scope table](KANI_CURRENT.md).

* **Uncertainty.** The current harness excludes monotonicity between two envelopes. Construct ordered pairs under identical valid limits and provenance. Increasing age or registration error alone must never increase authority. For two admitted inputs, margin inflation must never decrease. Treat rejection as zero authority and exclude its sentinel margin from that comparison. Exercise acceptance, threshold equality, rejection, invalid lineage and non-finite fields.
* **Delegation.** The existing floor check covers one delegation. Prove a one-step preservation property over valid reachable-state invariants and separately test bounded chains, deadline expiry, invalid children and restart. Compare the effective permissions and latched posture after each step. A return value alone cannot establish that the next dispatch is blocked.
* **Quarantine.** Extend the two-probe example with distant probes, retries across workers, state persistence and authenticated reset. Model the persisted epoch and reordered events using the existing state-machine test infrastructure. A reset opens a new epoch while retaining the historical incident.

Preserve a bounded claim whenever a larger obligation times out. Publish the original counterexample or timeout alongside any narrower result. Use model checking for bounded code properties, state-machine checks for protocol interleavings, and measured traces for timing. Report which layer actually ran.

### Dependency and release integrity

Inventory signing, verification, encrypted log and recovery call sites across Python, Rust, WASM and native builds. Move primitive operations behind versioned provider interfaces. Evaluate maintained libraries against each target's feature set, independent assessment scope, compatibility vectors, error handling and packaging constraints. Preserve the existing journal format, record ordering, authenticated metadata and recovery semantics. Test mixed-version reads, truncated tails, interrupted rotation and restored backups against frozen fixtures. Keep legacy readers isolated during migration.

The stdlib-only profile should support local evaluation and integrity checks it can perform. Operations requiring an unavailable approved provider return an explicit unavailable result. Preserve existing public APIs during a deprecation window and publish the provider requirements before retiring any supported path. Never silently weaken a requested assurance mode. Produce an SBOM, build provenance and signed artifact manifest in release CI. Compare clean builds on independent workers and verify installation from the resulting wheel.

## 9. Robotics research with measurable outcomes

Start from [the existing closed-loop benchmark](../aetheris_microbrains/core/hil_robotics_bench.py). Preserve the distinction between simulated plant time, measured host execution time, hardware transport time and measured physical response.

**Resolve units before making a physical claim.** In [the current margin calculation](../rust/aetheris-rt-core/src/rt_cbf.rs#L1165), registration error is expressed in metres, the velocity input is angular, and the residual has no explicit distance conversion in the interface. Document the physical meaning and units of the 0.5 factor and residual. For a new geometry-aware contract, derive a conservative displacement bound in the observation frame from a measured point-speed bound or a qualified kinematic mapping. Express residuals in that same frame or keep separate terms with their own sensitivity coefficients. Require calibration and frame provenance. Preserve the old API with its original scope.

| Stage | Experiment | Evidence to advance |
|---|---|---|
| CPU replay | Fixed fault schedules, controller-record mutations and full offline reconstruction | All control cases classified correctly. No completion from missing feedback. |
| MuJoCo | Freeze a model and controller, inject age, frame loss, transform error and combined faults. Compare static limits, freshness cutoff and graded authority on matched runs. | Raw per-cycle samples, p50/p95/p99/max, deadline misses, simulated clearance, task completion and unnecessary holds. Publish initialization and steady state separately. |
| Optional Jetson and Isaac Sim | Run the same application against the workstation, inject interruption and thermal contention, verify timestamps and actual provider identity. | Device and engine digests, measured transport and inference distributions, energy coverage and complete applied intervals. |
| Optional instrumented hardware | Accept recordings from an independently commissioned test cell under its existing protective envelope. Evaluate observed stop onset, stopping distance and uncertainty against predeclared device-specific criteria. | Synchronized independent measurements, repeatability, missing-data rate and all failed trials. Hardware qualification stays scoped to that configuration. |

Select the first paper based on evidence readiness. My preference is **persisted effects under agent retries and process failure** because the repository already contains an independent verifier, an operational simulator and a receiver crash test. Publish the assignment manifest, evaluation code, negative controls and reproducible results first. Follow with the uncertainty study once units and paired checks are resolved. Treat irreversible latches as a formal contribution after persistence and reset behavior have been checked across layers. External publication decisions never control runtime eligibility.

## 10. Autonomous learning and release

Restrict the first learner to selecting observation order and abstention within a host-owned typed graph. Let it change a ranking function, a branch condition or a cost estimate. Keep observation limits, motion permissions, effect slots, evaluator definitions, assurance checks, reset predicates and release thresholds outside its writable state. Run candidate generation without receiver credentials. Reserve a fixed compute budget per incident family and a separate uniform exploration fraction.

**Qualification protocol**

1. Construct a graph connecting installations, design families, source recordings, sensor calibrations and derived scenarios through shared ancestry. Use connected components as experimental units. Unknown ancestry excludes a component from independent qualification. Additional seeds improve within-family estimates.
2. Reserve discovery, tuning, qualification and follow-up components before fitting. Select the strongest eligible fixed comparator on tuning data. Pin the full policy, comparison rule, attempt count, error allocation and budget. Keep held-out labels and raw qualification traces inaccessible to discovery.
3. Run paired arms on identical initial states and disturbance schedules. Freeze feasibility labels independently of the policy. Include every assigned feasible mission in the denominator. Report justified abstention on infeasible assignments, unsupported conclusions, availability and cost separately.
4. Calculate each family's difference in verified completion rate, then average the family differences with equal weight. Resample whole families for uncertainty. Keep the existing minimum of 100 independent families for a generalization claim and increase it when a prespecified power analysis requires more. Require a gain of at least five percentage points and a positive one-sided 95% lower bound for a single frozen comparison. Adjust the error budget for repeated attempts or multiple comparisons before evaluation.
5. Reject any observed veto. Retain the incumbent when evidence is incomplete, the sample is too small, or the result is tied. Make an efficiency-only claim eligible through a separate preregistered equivalence test with complete cost evidence. Retire evaluated families from future selection rounds.
6. Activate only inside the previously authorized simulation scope. Require a fresh follow-up set and a clean boundary with reconciled effects. Compare-and-swap the active generation and predecessor in one durable transaction. Fence stale dispatches at the receiver. On regression, invalidate the candidate, settle outstanding obligations and restore the last eligible predecessor. If none exists, hold the affected scope.

The current [rollback drill](../aetheris_microbrains/autonomy/robot_trials_v9.py) exercises a disposable registry. The next acceptance test must execute a candidate through the real scheduler in an isolated simulation scope, inject a failing trial, crash during activation and verify which generation actually issued the next accepted operation. When the evidence pipeline itself fails, freeze promotion. Continue an incumbent only while its required runtime checks remain valid.

The research question is whether bounded policy changes improve independent completion while the invariant checks continue to reject degrading candidates. Include deliberately poor policies, an always-abstain policy, repeated near-duplicates and a known useful candidate. Report accepted, rejected and quarantined proposals, time to first detected regression, cumulative compute, policy withdrawals and follow-up performance. Monotonic capability growth is a hypothesis to test. The current bounded Rust properties alone cannot establish it.

## 11. Delivery plan and exit criteria

All thresholds and times below are proposed planning targets. The scheduler evaluates evidence at each milestone. No date, hardware purchase, outside review or manual approval advances a release.

| Horizon | Deliverable | Machine-checkable exit |
|---|---|---|
| Days 1–14 | Full assurance reconciliation, typed vetoes, behavioral wiring gate and generated headline metrics | A missing harness, stale claim, skipped mandatory check, unused transfer decision and unmeasured veto each block the affected candidate in a mutation test. |
| Weeks 3–4 | Intent and execution identity, receiver fences and migration | Lost acknowledgment plus backend replacement produces one business effect. Stale writers fail. Legacy traces remain readable. |
| Weeks 5–8 | Pump inspection through MCP and independent persisted-state evaluation | Every control in section 6 yields its expected verdict. A clean worker reconstructs the result without the agent or simulator. The same assignment runs against the local twin and the selected CouchDB service with distinct provenance. |
| Weeks 9–12 | Installable evaluation bundle, measured MuJoCo experiment and reproducibility report | Two clean workers agree on deterministic verdicts. Raw timing samples regenerate published distributions. A fresh CPU installation completes the quickstart within the proposed ten-minute budget on the declared reference machine. |
| Months 3–6 | Independent family acquisition, optional hardware measurements and provider migration | Each supported scope passes its own evidence matrix. Unavailable hardware and insufficient independent data leave the corresponding claims pending. |
| Months 6–12 | Bounded learning and real generation rollback in simulation | A predeclared candidate campaign runs through qualification and withdrawal. Known degradations are blocked. Promotion requires measured gain and complete required evidence. |

**First merge sequence.** Start by replacing blanket veto defaults with evidence-bearing outcomes and adding the missing-evidence controls. Then split intent and execution identity, implement atomic receiver fencing, and run the cross-version crash experiment. Once that passes, connect inventory transfer and the industrial verifier to the same contract. This order prevents a new cache key or a newly reachable adapter from manufacturing apparent progress.

**Compatibility policy.** Keep existing import paths and CLI names. Assign each capability an evidence status such as contract-only, replay-tested, service-tested or device-measured, with its supporting artifact and expiry conditions. Present one supported quickstart and a generated capability catalogue. Retain useful specialist domains under their current package paths. Describe compiled lookup artifacts by how they are produced and reserve training claims for artifacts accompanied by training and evaluation records.
