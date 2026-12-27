# Formal assurance architecture for Microbrains

**Proposal for maintainers · 27 December 2026 · [baseline cd4dc02](https://github.com/drtikov/microbrainsforagents/commit/cd4dc020789c613de763c095ecf4f3f53ef424fd) · [all 30 harnesses and their limits](KANI_SCOPE.md)**

See [implementation and validation](ASSURANCE.md) for subsequent changes. The analysis below describes the baseline.

## Decision

Make every public verification claim traceable to a property, a bounded input domain, an implementation and a completed run on a specific revision. Start with two changes in parallel. Correct the scope of existing claims and make CI retain per-harness results. Review whether concurrent readers and writers can access the telemetry payload safely before extending concurrency claims.

Keep the production Rust core independent of the verification tooling. Keep Kani for bounded assertions, add Loom for selected interleavings, and use native integration tests and instrumented measurements for the remaining questions. A release can ship a component with narrower documented guarantees when evidence is incomplete. An unresolved memory-safety concern in a supported concurrent API requires containment before release.

## What the repository and CI establish

| Question | Finding at this revision |
| --- | --- |
| How many harnesses exist? | The source audit finds 29 in [formal_proofs.rs](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/formal_proofs.rs) and one in [rt_mppi.rs](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/rt_mppi.rs). All 30 have catalog entries. |
| Did the main job complete? | The [push job](https://github.com/drtikov/microbrainsforagents/actions/runs/52043284130/job/160916819929) ran Kani 0.69.0. All 17 distinct harness names in the log match the selected set. Each has a successful terminal result and zero failed checks. The job completed within its 30-minute limit. This observation covers one job on one SHA. |
| Did the floating-point suite finish? | The [nightly matrix](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/.github/workflows/nightly-assurance.yml#L9-L35) lists CBF, quota, ISO-related arithmetic and MPPI, with a 90-minute job limit each. No scheduled or manually dispatched run for this SHA was available at review time. The push job includes some floating-point operations, including crossfade, but does not select the large CBF harness. |
| What is missing? | Nine harnesses appear in neither explicit list. They cover thermal, wave, two reflex properties, epistemic margin, trajectory, coupled power, delegation floor and lineage. A local all-harness invocation remains possible. |
| Are the existing counters reliable? | [README](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/README.md#L1183) lists 16 with 11 in CI. The [white paper](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/WHITEPAPER.md#L12) lists 30 split into 17 and 13, with older counts elsewhere. Only four of those 13 have nightly entries. [sync_docs_counts.py](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/scripts/sync_docs_counts.py#L71-L92) already counts literal attributes in top-level Rust files for a registry. Its rewrite rules do not reconcile the Kani schedules. |
| Can the artifact support the claim? | [Main CI](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/.github/workflows/ci.yml#L299-L389) repeats the selection in Python and sets both executed and passed from membership after job success. The [local verifier](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/scripts/verify_tcb_formal.py#L643-L703) projects an aggregate exit code onto the inventory. Neither independently matches each expected name to a terminal result. Nightly already saves a per-job log, checks for a success string and attempts upload with `always()`. |
| Could a proof pass vacuously? | The 17 summaries include 34 unreachable checks across six harnesses. Their descriptions concern bounds and arithmetic. These results alone cannot tell us whether the intended policy branches have witnesses. No explicit `kani::cover!` calls were found in the crate. Neither inspected invocation specifies `--no-unwinding-assertions`. |

### Corrections to the review

- The [topology harness](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/formal_proofs.rs#L726-L785) has seven symbolic fault inputs and an independent diode bit. That gives 128 fault combinations and 256 joint valuations. The assertions constrain selected implications. A complete truth table would specify the expected locus and authorization for each combination.
- The four scale operands, including the two band limits, are `u8`. Multiplication occurs after widening to `u32`. The bound suffices for representability, as would many larger bounds. The comment identifies the restricted domain without establishing why that exact width was necessary. The zero-input cases use a separate set of `u32` variables. A uniformly false ratio predicate would still satisfy both scaling equalities.
- A harness-level unwind applies to loops reachable from that harness. The [two-slot revocation case](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/micro_os.rs#L321-L354) also calls token hashing and comparison routines. The value 66 cannot be attributed to the two-slot scan alone. Determine the required bound from loop obligations for each instantiation. Treat 32 slots as a proposed target until a shipping configuration establishes that size.
- The [CBF re-export](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-gate/src/rt_cbf.rs) preserves the Rust implementation. The [C entry point](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-gate/src/lib.rs#L765-L830) still validates inputs and constructs slices before calling the flat wrapper. The [WASM interface](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-gate/src/lib.rs#L1237) has its own representation boundary. Track these edges explicitly.
- The existing [catalog](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/scripts/verify_tcb_formal.py#L36-L53) describes a three-DoF CBF case and zero-vector behavior. The actual solver argument is length one. That discrepancy would survive a perfectly accurate harness counter. The same catalog generalizes a single reflex program to every bounded valid tape.

## 1. One contract for each claim

Extend the existing audit and document generation scripts. Use one reviewed catalog file, proposed as `spec/kani_claims.json`, with a standard-library loader shared by both scripts. Preserve `HARNESS_PROOF_CATALOG` as a compatibility view while callers migrate. Use a list of obligations per harness so a passing splice assertion cannot supply the positive witness for a different contact predicate.

```mermaid
flowchart LR
  S[Rust source and build configuration] --> I[Discovered harnesses]
  C[Reviewed claim catalog] --> P[Validated run plan]
  I --> P
  P --> K[Kani jobs]
  K --> R[Raw logs and result records]
  R --> J[Match results to plan]
  P --> J
  C --> D[Generated scope and counts]
  I --> D
  J --> E[Evidence for one revision]
  L[Loom and native tests] --> E
  M[Target measurements] --> E
  D --> A[Release review]
  E --> A
```

**Contract example.** This proposed wave property is stronger than the existing harness. Its status stays pending until the revised harness supplies every required result.

```json
{
  "schema_version": 2,
  "claim_id": "wave.single_step.v2",
  "harness": "formal_proofs::kani_proofs::proof_wave_passivity_nonnegative_and_impact_velocity_fail_closed",
  "implementation": "tether_thermal_and_wave::WavePassivityLedgerMilli::step_and_gate",
  "scope": {"steps": 1, "energy": "u64", "delay_rate_milli": "i32"},
  "assertions": ["admission_equivalence", "post_energy"],
  "required_covers": ["wave.funded", "wave.unfunded", "wave.delay_boundary"],
  "positive_anchor": "wave.exact_spend",
  "excluded": ["multi-step stability", "physical passivity"],
  "lane": "nightly",
  "owner": "rt-core"
}
```

The catalog also records assumptions, fixed parameters, target features, effective unwind policy, timeout, relevant public entry points and reviewer. Any change to the domain, assumptions or contract increments its version. A smaller domain needs a visible scope diff and rationale. Keep historical results with their original contract.

**Inventory.** Discover recursively, including nested modules. Check the planned identities against the harness list produced by the pinned Kani build for the selected features. Record full module paths. Preserve the existing `file.rs::short_name` as an alias only when unambiguous. Fail on duplicate identities, missing catalog entries, stale selectors, ambiguous aliases or unassigned harnesses. Allow an explicit time-limited deferral with owner, reason and expiry. Display deferred entries separately. A simple attribute count is a useful independent smoke check.

**Generated documents.** Have `scripts/sync_docs_counts.py` render delimited current-status sections in README and WHITEPAPER plus a live scope table from this inventory. Keep [the baseline table](KANI_SCOPE.md) immutable. Leave dated historical milestones alone. CI regenerates into a temporary directory and compares bytes. Counts of declared and scheduled harnesses belong in Git. Link executed counts to a revision-specific report so generating documentation never changes the SHA being verified.

## 2. Capture actual execution

1. **Plan before running.** Resolve one immutable plan per commit, target, toolchain and feature set. Hash the catalog, harness sources, relevant implementation sources, dependency lockfile, invocation and workflow. Record full commit, repository, run ID and attempt. Pin the toolchain separately from the GitHub Action version. Check the effective arguments, including environment and manifest overrides. Reject suppressed unwind checks.
2. **Execute with log retention.** Keep the fast job batched if compilation dominates, with deterministic serial log sections. Run expensive cases separately. Capture stdout and stderr, exact arguments, version, solver, target, start and finish times, exit status and termination reason. A log streaming pipeline must preserve the verifier's exit code. Use a process deadline below the job timeout to reserve upload time. A hard runner cancellation can still prevent upload.
3. **Parse by identity.** Prefer a tested machine-readable format when it exposes every required result. Otherwise use a version-specific parser for harness headers, check records, success or failure markers and the final total. Require exact agreement with the planned set. A duplicate, unexpected name, truncated section, unsupported format, empty run or mismatched total makes the aggregate incomplete. Keep complete individual results for diagnosis.
4. **Evaluate obligations.** Separate solver outcome from policy acceptance. Require successful assertions, enabled and discharged unwinding checks, all required cover IDs marked `SATISFIED` and the positive anchors. Track unreachable assertions by location and description. Investigate any unreachable contract assertion. A compiler-generated unreachable panic check can be expected. [Kani distinguishes these outcomes](https://model-checking.github.io/kani/verification-results.html).
5. **Publish independently.** Upload the plan, complete logs, normalized JSON, checksums and summary on success and failure. A final job compares expected records with artifacts even when a dependency fails. Require its successful conclusion for the corresponding merge or release policy. Missing jobs, uploads, timeout, cancellation and pending states cannot produce a green aggregate. Retain the release bundle with the release, beyond ordinary CI log expiry.

| Result field | Allowed meaning |
| --- | --- |
| Selection | `selected`, `other_lane` or `deferred`. Report expiry and owner for deferrals. |
| Execution | `not_started`, `running`, `completed`, `timed_out`, `cancelled`, `tool_error` or `missing_log`. |
| Solver | `success`, `counterexample`, `insufficient_unwind` or `unknown`. Never classify a timeout as a counterexample. |
| Claim | `supported` only when identity, scope, execution, assertions, required witnesses and provenance agree. Otherwise `contradicted` for a confirmed property violation or `inconclusive` with reasons. |

Keep the existing `proof_evidence` keys for downstream tools. Emit `proven_by_kani` only for supported bounded properties and expose the additional fields under a versioned schema. A machine without Kani may complete a source audit. Its verified count remains zero. For a release, reconcile fast and nightly results from the same commit, configuration and compatible plan. Trigger a release run for missing entries. Never fill gaps from another SHA or silently combine partial retries.

## 3. Prove useful behavior on both sides of each decision

For a deterministic gate with a complete specification, assert equality with an independently written decision predicate. Where a full specification is premature, define disjoint sufficient conditions for admission and rejection. Leave the uncertain region explicit. Add a named cover for each meaningful guard, including nested guards and important combinations. Put it where the precondition can be evaluated independently of the implementation's return value.

Include an unconditional, hand-checked positive example on fresh state. Include a negative example if the policy has a denial path. A cover demonstrates that a witness exists. An assertion constrains what must happen. A reachable path that admits an unintended input is a poor substitute for a specified positive case.

### A worked change to the wave ledger

The [implementation](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/tether_thermal_and_wave.rs#L85-L107) distinguishes delayed, underfunded and funded steps. The existing assertion constrains only the delayed decision. Specify the available energy using a widened mathematical sum and a cap at the largest representable value. Check the state after each branch.

```rust
// Proposed obligations inside the existing symbolic harness.
let sum = u128::from(init_e) + u128::from(in_e);
let available = sum.min(u128::from(u64::MAX)) as u64;
let delayed = drate >= 1000;
let funded = out_e <= available;
kani::cover!(!delayed && funded, "wave.funded");
kani::cover!(!delayed && !funded, "wave.unfunded");
kani::cover!(drate == 1000, "wave.delay_boundary");

let mut ledger = WavePassivityLedgerMilli::new(init_e);
let ok = ledger.step_and_gate(in_e, out_e, drate);
assert_eq!(ok, !delayed && funded);
let expected = if delayed { init_e } else if funded { available - out_e } else { 0 };
assert_eq!(ledger.energy_mj, expected);

let mut exact = WavePassivityLedgerMilli::new(10);
assert!(exact.step_and_gate(2, 12, 999));
assert_eq!(exact.energy_mj, 0);
```

Add an independent valid tether case and both velocity boundaries. A correct ledger says nothing about the separate impact check. Measure the widened oracle's solver cost before assigning it to the fast job.

| First properties to strengthen | Required observations and anchors |
| --- | --- |
| Quota | Fresh valid charge succeeds. Test equality at CPU and token limits, one excess, invalid CPU, and refusal after preemption. Assert accounting as well as return values. |
| Coupled power | Cover residual equality, excess, steady overload and speed outside tolerance. For equal nonnegative powers, zero residual and current exactly at the limit, require admission. |
| Trajectory | Assert a permitted persisted change with the expected sequence returns true. Cover forbidden change, revert, sequence gap and wrapping successor. Prove one-step latch preservation separately before making a claim over arbitrary trace lengths. |
| Contact and tank | Require a valid central load and a funded extraction to pass. Test friction and moment boundaries independently. Preserve the existing splice and energy-bound checks under distinct IDs. |
| Topology and ratio | Add independent expected classifications, including healthy admission with diode off. Use peak 1, shaft 10 and band [100,100] for exact inclusion, then [101,101] for rejection. Widen band limits separately from the frequency factors. |
| Temporal obligations and lease | Require one successful open and timely discharge. Cover deadline equality, late tick, grant, competing owner, preemption, expiry and stop. A single scripted sequence remains a regression case. |
| Other conditional harnesses | Review each implication and conditional construction. For partial operations cover success and specified rejection. For pure identities use representative nonzero and boundary witnesses where a constant implementation would otherwise pass. |

**Negative controls.** In an isolated test build, replace a selected decision with constant denial, then constant admission. Also return a constant classification, drop a latch update, or make one required guard impossible. The expected assertion or cover ID must catch each applicable change. A build error or timeout earns no credit. Never ship these variants. Record which property detected each mutation and review surviving cases individually.

## 4. Separate capacity, numerical behavior and dynamics

[The solver](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/rt_cbf.rs#L222) accepts up to 64 coordinates and 128 barriers. [The current harness](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/formal_proofs.rs#L28-L94) combines projection, fallback, weighted QP and watchdog checks with twelve symbolic `f64` values across the function. Six are declared before the first call. The [humanoid parity tests](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/aetheris_microbrains/tests/test_humanoid_64dof_rust_cbf.py) set `dim = 43` in both cases. Record dimensions from actual fixtures.

| Layer | Proposed verification | Acceptance boundary |
| --- | --- | --- |
| Scalar solver | Split the four concerns into independent harnesses. Keep one coordinate, one barrier, four iterations and the stated tolerance. Add an already feasible point and a known single projection. | Distinguish invalid inputs, feasible admission, bounded fallback and the result of the configured iteration budget. |
| Interacting constraints | Use two dimensions, two nonparallel halfspaces and a box. Start with fixed coefficients and symbolic bounded inputs. Exercise feasible, infeasible and exhausted-budget cases. | Recompute constraints independently on every accepted output. A feasible result alone does not establish nearest-point optimality. |
| Full capacity | First verify dimension checks and index bounds over all allowed sizes using the same helpers called by the flat wrapper. Then attempt a structured 64×128 production call with 64 pairs of signed coordinate bounds and a symbolic coordinate selector. | Distinguish a helper proof, a structured solver proof and tests. If the large call times out, retain the result, run an 8-dimensional case and describe exactly what completed. |
| Native and wrapper tests | Run the actual 64×128 configuration, 65 coordinates, 129 barriers, empty and malformed inputs, redundant and nearly parallel constraints. Compare Rust, C, WASM and independent Python results where supported. | Check status, finiteness, box bounds and every residual against a declared tolerance. Record the backend actually loaded. A fallback or skipped backend cannot earn that backend's pass. |
| Target execution | Instrument allocation, stack high-water mark, cold and warm latency, jitter and deadline misses on a named board and build. The 128×64 `f64` correction array alone represents 65,536 bytes of logical storage. | Report workload, build profile, sample count and maximum observed time. A measured 1 ms deadline and a worst-case execution-time guarantee require different evidence. |

For a claim of forward invariance, provide the plant equations, sample and hold timing, uncertainty, actuator limits, feasibility conditions and a separate argument that relates the discrete implementation and fallback to the continuous system. Keep physical validation and independent certification as distinct milestones. Likewise, `no_std` alone supplies no whole-program allocation bound.

**Const generics.** Inventory concrete sizes at call sites and in shipped integrations. Retain the two-slot revocation example. Add a 32-slot capacity study with a symbolic slot, occupied and expired boundaries, duplicate handling, and a fixed full-ring FIFO scenario. Exercise last-slot access and one-past-capacity rejection. Keep the four-slot lease trace and add bounded symbolic action sequences for two owners. Count each verified instantiation separately. [Kani's unwinding guidance](https://model-checking.github.io/kani/tutorial-loop-unwinding.html) explains why the final exit check can require an extra iteration. Determine bounds experimentally with unwinding checks enabled. A deliberately too-small bound must fail the validation fixture.

## 5. Correct the reflex contract before increasing the search space

The [interpreter](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/reflex_sentinel.rs) supports 15 opcodes, 16 observation slots, a 16-entry stack and up to 128 instructions. Its general result is an optional integer. A one-instruction constant program illustrates why forcing every successful program to return zero or one would be incorrect.

1. Rename the current claim to describe the fixed six-opcode comparison. Check the exact value of `abs_sat(add_sat(obs0, obs1)) > imm0` using an independently widened oracle. Cover true, false and saturation.
2. Generate short symbolic programs from a total mapping of valid opcode tags, symbolic immediates and selected lengths. Begin with lengths 0–4. Check bounded dispatch and specified error handling. Explicitly exercise invalid observation indices, stack faults, division faults and insufficient gas. Keep malformed byte decoding at the decoder boundary.
3. For programs guaranteed to end in a comparison or Boolean operator, check binary output conditional on success and require a successful witness. Keep arbitrary integer-producing programs in a different property.
4. To expand beyond short tapes, extract the production instruction transition. Check stack depth, index validity, fault behavior and program counter progress per step. Show initialization, preservation and finite budget consumption before advertising a compositional result. Retain full-length execution tests regardless of solver performance.

## 6. Treat the seqlock as a concurrency design review

The [sequential harness](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/formal_proofs.rs#L96-L119) checks two round trips. There is also a [concurrent stress test](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/formal_proofs.rs#L1378). A successful read and a bounded attempt are separate contracts. [The reader](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/rust/aetheris-rt-core/src/seqlock.rs#L98-L132) can return `None` and treats zero retries as one attempt. Do not promise that a reader always obtains a fresh frame.

**Immediate concern.** The slot exposes `Sync`, an externally writable sequence counter and safe write methods taking shared references. Payload bytes live in `UnsafeCell` and use ordinary copies. The single-writer convention does not exclude overlap with a reader. Detecting a sequence change after copying cannot by itself justify concurrent conflicting accesses under [Rust's UnsafeCell rules](https://doc.rust-lang.org/std/cell/struct.UnsafeCell.html). This is a source-level soundness concern. No runtime failure is asserted here.

**Containment and candidate design.**

- Inventory Rust users, C callers and shared-memory mappings independently. Until safe sharing is justified, require external synchronization or restrict the shared API. Make sequence mutation private and enforce a single writer through an exclusive writer handle or checked reservation.
- For the in-process slot, prototype atomic payload units with conservative sequentially consistent operations, an odd/even publication sequence and a documented wrap policy. Read into a private temporary and expose bytes only after validation. Define refusal on exhaustion, including a writer paused mid-publication. Compare against a simple synchronized copy for correctness and cost.
- Treat ASMB as a separate wire and ownership contract. Review alignment, layout, lifetime, cross-process synchronization and the validity of Rust references. Never silently reinterpret existing byte buffers as an array of atomic objects. Version any incompatible frame format and keep a documented migration path.
- Use [Loom](https://docs.rs/loom/latest/loom/) in a host-only test target. Select instrumented primitives behind a test configuration while retaining the same publication algorithm. Keep Loom outside the deployed `no_std` dependency graph. A model that replaces the production payload with safer storage validates only that model.
- Start with one writer publishing two distinguishable two-word frames, one reader, then two readers. Include the initial value, overlapping attempts, retry exhaustion, a second writer request and a reduced-width wrap model. A successful read must match an entire committed frame with its sequence. A failed read must leave the caller's prior output intact under the revised API. Require an uncontended success. Record model bounds and explored schedules. Retain native stress and memory diagnostics as separate evidence.

Require a documented Rust memory-model argument and independent review before restoring any broad concurrency guarantee. A bounded Loom run cannot certify all hardware behaviors.

## 7. Rollout and acceptance

| Order | Owner and proposed effort | Exit evidence |
| --- | --- | --- |
| 1A | Runtime maintainer, 2–4 days | Inventory slot users, document supported concurrency, contain unsafe sharing and define compatibility tests. Escalate unresolved supported uses to release review. |
| 1B | Assurance maintainer, 2–3 days | Correct catalog descriptions, approve all 30 scope rows, reconcile the nine gaps and generate current counters. Existing fast selection remains mandatory. |
| 2 | CI maintainer, 3–5 days | Capture complete logs, validate identities and outcomes, publish artifacts even on ordinary failures. Reproduce the baseline 17-name set from a saved log fixture. |
| 3 | Rust maintainer, 4–6 days | Add named witnesses and anchors. Start with wave, quota, trajectory and power. Run each newly covered harness in an explicit job. Demonstrate negative controls. |
| 4 | Runtime and verification maintainers, 5–10 days | Review the revised slot with Loom, validate the fixed tape oracle and short symbolic programs, run the structured capacity study and independent residual checks. |
| 5 | Release reviewer, each candidate | Require same-revision evidence for every published verified claim. Publish unknowns, timeout history, narrowed domains, target measurements and review decisions. |

Estimates cover engineering work. Solver time, hardware measurements and independent review depend on available resources. Promote newly scheduled harnesses to the fast job only after measuring runtime and reliability. Keep the four existing nightly entries. Give the nine gaps individual trial jobs before making them release requirements. A failing experimental result remains visible and blocks its associated claim.

### Required regression fixtures

- Compare recursive discovery, compiler-visible harnesses, catalog entries, selected names and observed names. Add a nested harness and a duplicate short name to verify detection.
- Feed the parser a success marker for the wrong name, an omitted harness, a repeated section, an unsupported output version, a partial log, a nonzero exit after success, a timeout and a missing artifact. None may produce a complete pass.
- Exercise an unreachable required guard, an unsatisfiable cover, a generated unreachable bounds check and a genuine assertion failure. Each must produce a distinct explanation.
- Reject evidence from another SHA, configuration or claim version. Verify a docs-only change cannot relabel a previous run. Extend the existing [evidence registry tests](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/aetheris_microbrains/tests/test_adversarial_evasion_and_assurance.py) and [TCB tests](https://github.com/drtikov/microbrainsforagents/blob/cd4dc020789c613de763c095ecf4f3f53ef424fd/aetheris_microbrains/tests/test_minios_e2e_resilience.py).
- Preserve the original scope of the Ed25519 canonical input check. Keep signature interoperability and authenticated-encryption vectors in their own test reports. Independent review remains separate. Domain counts, Python behavior and physical safety require their own evidence.

### Suggested wording for this baseline

> Microbrains declares 30 bounded Kani harnesses. The push job on `cd4dc02` verified all 17 selected harnesses. Four others are scheduled nightly and nine have no explicit selection in either workflow. The CBF implementation supports 64 dimensions and 128 barriers. Its current Kani harness exercises a one-dimensional solver with one barrier and four iterations. See the [property and scope table](KANI_SCOPE.md) for individual results and exclusions.

**Completion criterion.** A reviewer can choose any public verification statement, locate its exact implementation and assumptions, inspect the run that supports it, identify the excluded cases and reproduce the reported status. If the evidence disappears or the domain changes, the affected statement loses its verified status until revalidated.
