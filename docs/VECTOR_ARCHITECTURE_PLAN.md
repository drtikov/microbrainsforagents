# Microbrains vector architecture and implementation plan

**Review baseline** · 2027-01-02 · main at `2ac4ef2` · v0.60.0 features introduced by `9523a29` · proposal only

## Decision

Prioritize the path from a model's action vector to the command a servo reader receives. In two local simulations, admission succeeded while a braking trajectory exceeded a configured position limit and a published torque exceeded the supervisor's recommendation. Keep this path in simulation or shadow evaluation until the release gates below pass. These findings concern software outputs. They do not establish physical behavior or hardware readiness.

The first deliverable should make **the executable command the object of validation**. Today the decoder, bounds checker, bus supervisor and shared-memory reader each see different representations. Fixing an individual predicate will leave the other differences in place.

Keep two development tracks. The control track needs bounded work, explicit units and exact agreement across readers. The retrieval track can experiment with similarity, compression and approximate search. Share version and provenance conventions. Keep learned similarity outside the authority to publish actions or invoke tools.

| Vector family | Existing representation and purpose | Next investment |
|---|---|---|
| Semantic video | 1–64 latent rows, width 1–4096, camera metadata and optional out-of-distribution (OOD) score | Stream identity, liveness, calibration and bounded processing time |
| Continuous action | 1–128 joints × 28–100 scalars, normally 100 × 100 | Complete motion envelope and lossless handoff |
| Tool retrieval | BM25, character trigrams and optional dense cosine with reciprocal rank fusion | Stable ties, validated embeddings and quality evaluation |
| Expert routing | 10,240 bits per expert, packed Hamming search | One immutable expert snapshot per fleet revision |
| Vector symbolic architecture (VSA) | 128-dimensional tool symbols, 256-dimensional algebraic attention, 2,048-dimensional weight projections by default | Explicit space identity, reliable replacement and measured recall |

The two large dimensions in this table describe different objects. A 10,240-bit signature cannot be compared to 10,000 continuous control coordinates. The review focuses on the new release and selected adjacent retrieval paths. It excludes unrelated uses of the word “vector” such as unit exponents and batched simulator environments.

## Evidence and priority

**P0** blocks a claim of end-to-end command enforcement. **P1** addresses predictable operation and evidence. **P2** extends capability after the relevant baseline exists. All runtime experiments used local synthetic data and no devices.

### P0.1 · The braking tail can leave the position envelope

[Admission and sampling](../aetheris_microbrains/core/high_dim_action_token_arbiter.py#L257) send all six active controls but only the last two tail controls to the [bridge](../aetheris_microbrains/core/native_rt_bridge.py#L6174). The [Rust predicate](../rust/aetheris-rt-core/src/world_action_token_and_128dof_tcb.rs#L153) checks terminal equality and terminal position. The sampler evaluates all six. Neither the join nor the interior tail derivatives are established by those two values.

**Reproduced** with one joint, limits ±1 rad, zero live state, zero active controls and tail controls `[0, 0, 4, 0, 0, 0]`. Python admission returned true. At 130 ms the desired position was **1.3824 rad**. The tail starts at 50 ms, so its normalized time is 0.4. The single nonzero term gives `4 × 10 × 0.4² × 0.6³`. This example even has a continuous onset and zero terminal velocity.

### P0.2 · A permitted bus adjustment is lost

[The bus supervisor](../aetheris_microbrains/core/dexterous_thermal_and_fleet_cbf_supervisor.py#L576) can return `ok=True` with reduced `tau_safe` or stiffness. [The runtime](../aetheris_microbrains/core/universal_humanoid_runtime.py#L1078) checks a single midpoint and writes the original channels. The [GR00T token branch](../aetheris_microbrains/hosts/groot_policy_proxy.py#L170) can publish directly after spline admission without this whole-body step.

**Reproduced** with the registered 100-joint electric profile at nominal pose, zero speed and a constant 100 N·m feedforward request on joint 99 only. With default bus settings, both Python and native runs returned allowed. The supervisor reported **25.5997 N·m** and APFX v3 sampled **100 N·m** at 25 ms. A midpoint-only check also has no information about peaks elsewhere or the actual feedback torque.

### P0.3 · Direct sampling and transport disagree

[APFX v3](../aetheris_microbrains/core/shm_sensorimotor_bus.py#L961) stores 20 doubles per joint. It averages the two middle knots of each gain schedule. The [direct sampler](../aetheris_microbrains/core/high_dim_action_token_arbiter.py) interpolates four knots and retains the terminal values. A slot supplies its own durations independently of the admitted layout. The direct checker rounds positions to microradians while the reader executes the original doubles.

| Recovered value | Direct sampler | APFX v3 |
|---|---:|---:|
| Kp at 0 ms, knots [10, 20, 40, 80] | 10 | 30 |
| Kp at 25 ms | 30 | 30 |
| Kp at 50 ms | 80 | 30 |
| Hold feedforward at 250 ms, measured velocity 1 and fallback Kd 2 | 0 | −2 |

These are measured outputs from a stationary reference. A midpoint comparison alone misses both differences. Negative elapsed time also reaches the completed-tail branch. The current spline digest covers rounded position and tail values only. It cannot identify which gain or torque schedule a reader executed.

### P0.4 · Semantic checks depend on the caller

- [Runtime](../aetheris_microbrains/core/universal_humanoid_runtime.py#L1021) creates a fresh shield when the caller provides a frame without a shield. [The adapter](../aetheris_microbrains/hosts/universal_humanoid_adapter.py#L168) supplies no persistent shield. For identical moving observations, a persistent shield reported a freeze on evaluation three. Four fresh instances all returned clean.
- [GR00T](../aetheris_microbrains/hosts/groot_policy_proxy.py#L170) calls the policy before checking the frame, requires both an injected shield and a frame to run that check, and returns before the later post-inference age check. Missing state can become zero or nominal state. A runtime receiving an already generated token can only enforce admission from that point onward.
- [Frame processing](../aetheris_microbrains/core/semantic_video_bottleneck_guard.py#L114) accepts the camera mask independently of timestamp membership. A single timestamp with mask 3 passed the default two-bit requirement in the probe. The future-time test uses the oldest timestamp. Invalid speed entries are skipped. The dispersion test measures distance to row zero, so scaled copies of one direction can pass. Such copies may be legitimate for some encoders.
- A denial response naming a stop does not by itself change a previously committed slot. The arbiter also sets its active state before the bus decision. Test the next reader output after denial, including with a reused arbiter.

### P1 · Local timing and retrieval behavior

Windows, CPython 3.10, native bridge available. One warm-up per row, sequential wall-clock measurements with `perf_counter_ns`, nearest-rank p95. Each row measures an isolated operation. These timings do not include upstream model inference, scheduler guarantees or hardware I/O.

| Operation | Runs | Median ms | p95 ms | Max ms |
|---|---:|---:|---:|---:|
| 100 × 100 admission, native selected | 100 | 42.31 | 46.25 | 89.44 |
| Same token, Python reference | 100 | 3.53 | 3.87 | 4.52 |
| Authenticated APFX v3 active sample, 100 joints | 100 | 0.834 | 1.083 | 1.242 |
| Semantic evaluation, 8 × 128 | 20 | 1.72 | 1.89 | 1.93 |
| Semantic evaluation, 64 × 4,096 | 20 | 321.84 | 328.73 | 329.67 |

The semantic upper bound exceeds a 50 ms cycle on this host. The sampler exceeded 1 ms at p95. A separate profiled native admission made **100 calls** to [get_native_rt_bridge](../aetheris_microbrains/core/native_rt_bridge.py#L4997), including 100 library discovery calls. Discovery ran before the cache check and accounted for about 81 of 101 profiled milliseconds. Profiling adds overhead. Optimize discovery first and measure again before changing numeric kernels.

- [WeightSpaceVSA](../aetheris_microbrains/core/weight_space_vsa.py#L101) overwrites the domain projection and adds another bound contribution. Storing the same synthetic domain twice changed bundle norm from 1 to 2. A replacement can retain stale influence even though nearest-domain lookup sees only the new projection.
- [ToolSchemaIndex](../aetheris_microbrains/core/tool_routing_moe.py#L220) assigns distinct ranks to equal component scores in insertion order. With names alpha and bravo, query `zzz`, and constant dense vectors `[1, 0]`, reversing input reversed the winner. The final alphabetical tiebreak occurs after scores have diverged.
- [HDC routing](../aetheris_microbrains/core/brain_moe_orchestrator.py#L181) rebuilds the bank on each query and reads the nursery separately for names and signatures. A fleet change between reads could associate a row with the wrong name. [Tool composition](../aetheris_microbrains/core/hyperdimensional_vsa_engine.py) uses `zip` and tools as result keys, losing unmatched inputs and repeated steps. These last two observations are from code inspection.

## Target control architecture

```text
Trusted robot profile + clock + measured state + stream identity
              │
              ▼
   ControlSession.observe ── reject ──► stop supervisor
              │ accepted observation ticket
              ▼
   policy or external proposal ──► validate ticket age and live state again
              │
              ▼
   decode → canonicalize → certify both curves → assess whole-body envelope
              │                         ▲                    │
              │                         └─ recheck one bounded adjustment
              ▼
   immutable approved command → APFX writer → verified reader snapshot
                                                      │
                                      tick guard + measured feedback
                                                      │
                                      sample / local stop / halt
```

All error paths return a typed reason and update the stop supervisor when a live session exists. A caller can request a proposal evaluation without acquiring a writer. Keep simulation and live publication separate in the session configuration.

### Interfaces and ownership

| Proposed object | Contents and responsibility |
|---|---|
| `ControlSession` | Owns one profile revision, trusted monotonic clock, camera mapping, shield state, bus policy, native handle, writer and stop generation. Serialize decisions per robot and stream. |
| `ObservationTicket` | Immutable session and frame sequence, capture times, schema and encoder IDs, state revision, semantic digest, authority and expiry. One use. Recheck after inference without incrementing freeze counters twice. |
| `CanonicalCommand` | Ordered joint IDs, explicit units, active and tail durations, position, torque, gains, tail and fallback policy in the exact representation used by the reader. No references to mutable input arrays. |
| `EnvelopeDecision` | Reject, accept or request one adjustment, with joint, segment, constraint, scale, margin and profile revision. A candidate has no publication rights. |
| `ApprovedCommand` | Final canonical bytes, bounds result, bus result, observation reference, issue time, expiry and command digest. Only the common coordinator can produce a publishable result. |
| `PublicationReceipt` | Generation, committed sequence, command digest and commit time. A separate reader acknowledgment records consumption. Physical evidence remains a separate claim. |

Put orchestration in proposed `core/action_token_session.py`. Keep layout and math in the arbiter, camera logic in the shield, transport in the bus and policy I/O in hosts. Register new pure-stdlib modules in `core/packaging_manifest.py`. Do not import retrieval, NumPy or model clients in the control core.

## Delivery sequence

### 1 · Contain the demonstrated failures

**First change set.** Add a focused regression file beside [the v0.60 tests](../aetheris_microbrains/tests/test_v060_semantic_bottleneck_10kd_action_token_and_128dof_humanoid.py). Capture the examples above with assertions on the desired behavior. Run against both hosts, direct sampling and slot readback. Separate candidate validation from activation. A failed bus decision must leave no candidate accessible as active.

Until full checks ship, restrict publishable v3 commands to a conservative, exactly representable subset. Require a stationary continuous tail at the active endpoint, zero join velocity, constant gains, matching durations, agreed hold semantics and an approved full-interval bus envelope. Reject any requested adjustment. If the reader cannot enforce the stop contract or a required bound is missing, return evaluation-only status and refuse live publication. Keep the existing decoder usable for offline inspection.

**Exit** · Each P0 regression either rejects before publication or produces a matching approved sample. Test a valid token followed by an invalid one, then inspect the reader. A previously active command must obey the stop policy. A missing slot never yields a publication receipt.

### 2 · Bind perception to the control session

1. Define a profile with named cameras and bits, expected row layout, encoder revision, required signals, valid ranges, clock domain and freshness limits. Only trusted configuration can select a proprioception-only mode. Treat absent required measurements as unknown. Validate finite numbers, shapes and units before arithmetic. Reject booleans, coerced numeric strings, overflow, unknown joints and malformed timestamps with bounded reason codes.
2. Convert host JSON into typed frames at ingress. Require a timestamp for every required camera and reconcile mask bits with the profile. Check every timestamp for future drift and age, then check skew. Preserve capture time separately from inference and publication time.
3. Keep one shield per stream. Reject duplicate or reordered frame IDs, isolate histories across robots and require an explicit reset on encoder, camera map or clock changes. Compare fresh frames of the same layout. Track invalid observations separately so stale input cannot establish a trusted reference. Define a warm-up state before live admission.
4. Evaluate before calling GR00T. Require a current ticket for externally generated proposals in live mode. Recheck the deadline and state revision at commit. A superseded or expired result cannot publish. Return the final approved representation to consumers of `safe_action`. Stop returning the unadjusted proposal as the approved action.

**Exit** · A policy spy sees zero calls on invalid frames. Test two interleaved streams, fresh timestamps with repeated vectors while moving, stationary scenes, missing and future cameras, slow policies, profile changes, reordered responses and invalid state. Verify exactly one history update per observation.

### 3 · Certify the command the reader will sample

**Layout.** Document half-open offsets per actuator in `action-token-10k/1`.

| Offsets | Meaning | Proposed validation |
|---|---|---|
| [0,6), [20,26) | Active and tail position controls | Quantize once, check both curves and their join |
| [6,12) | Feedforward torque controls | Joint magnitude, rate, transition to tail and coupled bus limits |
| [12,16), [16,20) | Kp and Kd schedules | Profile bounds, slew and feedback energy, no silent clipping |
| [26,32) | Force cap, friction, pretension, contact probability, thermal weight, epistemic uncertainty | Explicit presence and range per field. Model estimates never replace measured tendon or contact data. |
| [32,C) | Currently unused by the decoder | Preserve original digest for audit. In a strict schema reject undeclared nonzero extensions. |

At C=100, 68 coordinates per joint have no decoded meaning. Specify default and missing-field behavior for C=28–31. Introduce a versioned 32-coordinate input for producers using all six auxiliary values. At 100 joints, binary64 input falls from 80,000 to 25,600 bytes before metadata. Require equivalent canonical outputs on zero-padded legacy inputs. Keep optional learned features in a separate advisory block.

**Math.** Convert finite positions to signed integer microradians with documented rounding and checked range. Quantize limits inward and reserve error for evaluator rounding. Execute the validated values. For each six-point segment `P` of duration `D` milliseconds enforce the following using widened integer intermediates and checked conversions.

```text
q_min ≤ P[i] ≤ q_max                                  i = 0..5
5,000 × |P[i+1] − P[i]| ≤ effective_dq_max × D        i = 0..4
20,000,000 × |P[i+2] − 2P[i+1] + P[i]| ≤ ddq_max × D² i = 0..3
```

Retain the live C0/C1 checks. With active controls A and tail B require `A[5] = B[0]`, `(A[5] − A[4]) × D_tail = (B[1] − B[0]) × D_active`, and `B[4] = B[5]`. Apply explicit profile limits to braking. A lower authority must never silently expand motion bounds. If acceleration continuity is claimed, match endpoint second differences divided by squared durations, including the transition to hold. The current synthesis helper's C2 name alone does not establish that property. Expose a C1 contract until a C2 generator and tests exist. Distinguish conservative hull rejection from an observed physical violation.

**Implementation.** Add a versioned whole-channel predicate taking both arrays and durations in Python and [the Rust core](../rust/aetheris-rt-core/src/world_action_token_and_128dof_tcb.rs). Add new symbols through [the C header](../rust/aetheris-rt-core/include/aetheris_rt_core.h), [gate exports](../rust/aetheris-gate/src/lib.rs), ctypes and WASM bindings. Keep the old ABI callable for its narrower claim. Advertise the new capability explicitly and reject incompatible live readers. Preserve existing verdict numbers and append segment-specific reasons. Report the first failing joint and all applicable flags.

**Exit** · Independent rational reference checks at exact bounds and one unit beyond. Mutate each control separately. Cover both signs, unequal durations, tiny and large periods, quantization edges, malformed layouts and every tail join. Run generated differential cases with a required loaded native library in the native lane. Python fallback alone cannot establish parity.

### 4 · Enforce the coupled bus decision and stop transitions

1. Extend `ElectricHumanoid128ActuatorBusSupervisor` to return per-joint torque and stiffness limits, reason flags and a validity interval. Supply profile-specific tiers, tendon membership, measured tension, voltage and energy state. A default value is appropriate only for a labeled simulation fixture.
2. Bound torque, velocity and gains across both intervals. Start with conservative interval arithmetic using control hulls, derivative hulls and a profile-defined tracking-error envelope for feedback. Include the existing electrical loss term and both motoring and regenerative bounds. Sum across joints by tier. Subdivide with a fixed maximum depth when broad bounds reject too many valid commands. Reject unresolved intervals or unavailable plant bounds. A denser sample grid alone cannot establish continuous bounds.
3. If permitted by the profile, transform every affected torque control and gain knot with the approved scales, quantize and repeat all checks once. Recompute the power envelope because losses are nonlinear. If the second pass requests another adjustment, reject. Preserve original and final digests. A single midpoint `tau_safe` value cannot define a new trajectory.
4. At each tick compare measured state, joint mask, bus regime, deadline and stop generation with the approved envelope. A missed renewal at the planned join may follow the validated tail. A mid-segment fault cannot jump to a tail anchored at the future endpoint. Use a separately validated local stop from current state or the platform's independent halt path. If neither exists, the profile remains evaluation-only. Do not equate holding a pose with verified balance.
5. Give critical faults priority over new commits. Latch halt until explicit recovery and fresh state. Readers must observe revocation independently of whether a new candidate reaches the writer. Record the acknowledged transition and deadline misses.

**Exit** · Both hosts return identical decisions on the 100 N·m fixture. Rejection or a revalidated reduction is acceptable. Publishing the original 100 is a failure. Include off-midpoint peaks, simultaneous tier loads, regeneration, changing masks, missing tension, a voltage fault during a write, and a fault one tick before the join.

### 5 · Make transport and evidence agree

**Proposed APFX v4.** Use a separate layout and negotiated capability. Carry all 26 control values per joint in canonical units, including eight gain knots. At 100 joints and eight bytes per value the control payload is 20,800 bytes versus 16,000 in v3. Include format, length, profile and joint-order IDs, generation, epoch, sequence, clock, issue and expiry times, both durations, fallback gains, authority, stop generation and final command identity. Cover all behavior-affecting fields with the existing authenticated transport mechanism. Use the same sampling specification for direct and transported commands. Choose one owner for damping and specify the total torque equation so damping cannot be applied twice.

Use a single writer and bounded reader retries. The live native reader should use explicit acquire/release synchronization and a preallocated local copy of the last verified snapshot. Check metadata, timing, sequence, payload and session before activation. A repeated read of the same committed sequence is normal within its lifetime. Never reactivate an older sequence. Reject future issue times, clock rollback and stale generations. A busy writer cannot extend the prior deadline. Verify a new snapshot once and sample its immutable local copy while continuing to check revocation and expiry each tick.

**Evidence.** Add `vla-token-witness/2` with proposal, observation, profile, canonical command and wire payload identifiers, units/schema, backend revision, tightest margins, adjustment details, decision, commit sequence and reader acknowledgment reference. Keep denial records even when no command exists. Update [the exporter](../aetheris_microbrains/autonomy/clawmetry_robotics_exporter.py#L347), recorder and replay fixtures together. Export summary fields by default. Keep raw embeddings and sensor data out of ordinary logs. Distinguish evaluated, published, consumed and independently observed outcomes.

**Exit** · Replay every millisecond and each phase boundary ±1 ns for default and non-default periods. Match phase and all five outputs `q, dq, tau_ff, kp, kd` with nonconstant gains and nonzero measured velocity. Require exact canonical bytes and integer verdicts. Specify numeric tolerances for floating adapters from the quantization error analysis. Include writer interruption, reattachment, profile mismatch and reader restart.

### 6 · Reclaim the time budget and strengthen assurance

- Resolve and validate the native handle once at session setup. Pin its revision for the session, handle revocation explicitly and revalidate on controlled reload. Pass the handle into both channel and bus loops. Instrument discovery count before adding a fixed-capacity batch ABI for up to 128 joints. Compare per-session resolution with batching to isolate the benefit.
- Replace nested list copies and rounded JSON on the semantic hot path with bounded contiguous input, streaming reductions and a versioned canonical binary digest. Retain the old digest for legacy replay. Measure conversion, norm, dispersion, liveness and digest separately. Use only validated shapes within the measured profile budget. Do not silently truncate or skip checks to meet a deadline.
- Move the deadline-sensitive reader and tick guard to preallocated native code. Keep Python as reference, replay and simulation. Measure read, verification, sampling and output separately and together. Exclude logging, disk discovery and unbounded queues from the tick.
- Extend [the TLA+ model](../spec/WorldActionTokenServoSafety.tla) with pending versus committed generations, sampled sequence, rejected candidates, fault latch, publication acknowledgment and stop age. Currently `tailZeroTerminal` starts true and the odd-read invariant checks `tokenValid` only. Model a bad candidate and an overlap with an odd write. Assert the sampled snapshot is a prior completed even commit, including when a newer write is in progress. Check bounded progress under stated scheduling assumptions.
- Extend [Kani harnesses](../rust/aetheris-rt-core/src/formal_proofs.rs) for widened arithmetic, tail splice and bounds, projection monotonicity where applicable and batch/scalar equivalence. Update `spec/kani_claims.json`, the behavioral probes, assurance case, mutation checks and CI. Preserve the existing fast/nightly split. Include mutations that drop an interior tail control, reuse the unadjusted payload or reset the shield each frame.

**Proposed performance gates** · On a named target and versioned workload, report cold start, warm p50/p95/p99/p99.9, maximum, misses, memory and allocation count. Run at least 10,000 policy cycles and 1,000,000 servo ticks under normal and contended load. Use 40 ms end-to-end and 0.8 ms per tick as initial p99.9 engineering targets, reserving 20% of each nominal period. Enforce any tighter observation expiry independently, including the default 35 ms camera age. Record and investigate every overrun. Require zero unhandled overruns and correct fault transitions. Percentiles do not prove hard real-time behavior. Retain deterministic deadline tests with an injected clock and run performance gates on controlled runners.

## Retrieval and memory track

This work can proceed independently of control changes. Start with deterministic exact search and a labeled test set. Preserve the current lightweight installation and optional accelerators.

### R1 · Correctness and versioned snapshots

| Change | Implementation | Acceptance |
|---|---|---|
| Weight memory replacement | Make stored projections the source of truth. Rebuild the bundle in sorted domain order on snapshot creation. For frequent updates subtract the old bound projection before adding the new one and periodically compare with a rebuild. | Duplicate upsert is idempotent. A→B replacement equals a fresh B-only build within a declared float tolerance. Removal, reinsert and save/load preserve ranking. |
| Persistent format | Add format, dimension, projection revision, preprocessing ID, domain IDs and source revisions to the NPZ manifest. Validate shapes, unique keys, finite values and domain sets on load. Write to a temporary file, verify, then atomically replace. Keep `allow_pickle=False`. | Read existing files. Rebuild from exact stored projections when available. Bundle-only legacy files remain read-only until regenerated from source weights. Never represent approximate unbinding as original weights. |
| Dense retrieval | Validate a finite nonzero 1-D vector of the expected width for each document and query. Record model and normalization revisions. Normalize once in a contiguous float32 matrix. Compute one matrix-vector product. | Zero, ragged, nonfinite, unavailable and wrong-model embeddings produce a documented lexical-only result or abstention. Preserve scores against the scalar reference within a measured tolerance. |
| Rank fusion | Assign equal positive component scores the same rank, using the number of strictly better scores plus one. Resolve final ties by stable qualified tool ID. Define empty input, zero evidence and nonpositive top-k behavior. | All permutations of a tied catalog yield identical scores and order. Explicitly handle duplicate names across servers. No automatic dispatch when evidence is absent. |
| Packed HDC | Build names, signatures, packed rows and optional device buffer from a single nursery snapshot. Key by ordered expert IDs, model and vocabulary revisions, encoding version and bit width. Atomically swap after verification. | Concurrent fleet refresh cannot mix rows and names. CPU and OpenCL agree on integer Hamming distances and stable ties. No re-encoding unchanged experts on warm queries. |
| Symbolic composition | Validate equal list lengths, include role and step index in each result, version dimension and binding operator, reject accidental cross-space padding. Keep order explicitly for repeated tools. | Recover ordered steps with repeated names. Measure top-k recovery against bundle size and noise. Report ambiguity when the best two candidates are too close. |

For a shared descriptor use `space_id, revision, dimension, dtype, metric, normalization, producer_revision`. Require an exact descriptor match before comparing vectors. Use explicit adapters for intentional transformations. Keep the 128-D symbol engine, [256-D attention](../aetheris_microbrains/core/vsa_algebraic_attention.py), weight projections and packed signatures distinct. Scope mutable caches to a workspace or session and bound their size.

### R2 · Useful extensions with decision criteria

1. **Fleet change review.** Compare a candidate brain with its prior revision and nearest peers using exact projected cosine and per-layer summaries. Report unusual drift, duplicates and affected regression suites. The existing per-parameter normalization can hide magnitude-only changes, so store norms separately. Evaluate on known updates, rescaled weights and unrelated models. Keep promotion under the existing evaluation process.
2. **Hybrid tool and expert recommendations.** Retrieve eligible tools first, then combine lexical, dense and optional expert signals by rank. Show component ranks, model revision and the gap to the runner-up. Use a held-out set of paraphrases, ambiguous requests, renamed schemas and no-match queries. Calibrate an abstention threshold per catalog. Keep ordinary tool policy checks on every invocation.
3. **Encoder health and episode search.** In shadow mode, add per-camera normalized direction diversity, duplicate fraction and a bounded temporal drift score. Compare scaled copies, one outlier among duplicates, static scenes, occlusions and camera changes against today's L1 baseline. Build an opt-in local index of approved, redacted episode summaries keyed by encoder and robot profile. Retrieve similar incidents for diagnosis. Never replay a retrieved action as authorization.
4. **Compact and multiresolution actions.** After schema parity, compare C=32 with C=100 on identical commands. Explore a low-rate residual or task-space proposal expanded into full joint controls before the same checks. Reject unsupported layouts. Measure bandwidth, decoding time, rejection rate and tracking error in simulation. Keep experimental coordinates outside the certified representation until their semantics and limits are defined.

**Evaluation protocol.** Freeze train/calibration/test splits by task family, catalog revision and recording session to prevent near-duplicate leakage. Report Recall@1/5, mean reciprocal rank, no-match false acceptance, coverage at fixed error, rebuild time, p95 latency and resident memory. Compare lexical-only, current fusion, corrected exact dense fusion and packed routing on identical queries. Publish paired differences and uncertainty by slice. Require deterministic replay, no increase in unauthorized dispatches and no material regression on the predeclared quality slices. Only evaluate approximate nearest-neighbor indexing if exact search misses the measured latency or memory budget. Use exact top-k as the oracle, measure index refresh cost and retain exact fallback.

## Release, migration and rollback

| Order | Deliverable and suggested owner | Required evidence before promotion |
|---|---|---|
| 1 | Regression fixtures and publication containment · runtime | Both demonstrated command mismatches blocked, no candidate activated on denial |
| 2 | Session coordinator and host adapters · perception/runtime | Stream isolation, stale-result rejection, policy-spy and common decision tests |
| 3 | Canonical layout and two-segment predicates · numeric core | Python/Rust/C/WASM fixtures, boundary cases and claim updates |
| 4 | Bus enforcement and local stop · controls | Off-midpoint, adjustment, failed recheck and mid-segment fault traces |
| 5 | APFX v4 and witness v2 · transport/evidence | Cross-reader replay, concurrent writer tests, complete receipt correlation |
| 6 | Performance and assurance · platform/verification | Target-specific timing report, model checks, mutation results, simulated faults and independent hardware review before physical use |
| Parallel | R1 snapshots, then R2 experiments · retrieval | Versioned corpus, deterministic updates and baseline comparison for each optional feature |

Start with offline replay. Run old and new decisions side by side with only one authorized publisher. Classify every disagreement by reason, phase and profile. Roll out per profile after simulation, hardware-in-the-loop evaluation and independent review. Rollback disables the new publisher, triggers the local stop policy and restores the last compatible validated pair only after session reset. Never downgrade a command that needs v4 semantics into v3. Keep old evidence readable. For retrieval, retain the previous immutable index and switch back by revision without rebuilding in the query path.

Track reason counts, rejected or adjusted joints, minimum margins, observation age, stop latency, backend revision, stale snapshots and deadline misses. Keep high-cardinality identities in trace records. Document the profile limits and evidence level in README and WHITEPAPER before making broader claims.

## Verification notes and reproducible fixtures

The final focused run passed **11 tests** using a temporary Windows user profile and pytest plugin autoload disabled. It included all six v0.60 tests, `TestWeightSpaceVSA` in `test_ouroboros_sota_extensions.py` and the two VSA tests in `test_fable_review_fixes.py`. An earlier assurance fixture could not inspect the normal home directory. One isolated rerun measured 108.4753 ms against the existing single-call 50 ms assertion. The final pass does not resolve that variability. No full repository regression, new formal verification, GPU benchmark or hardware validation was performed.

The following self-contained Python example reproduces the two priority observations from the repository root at the reviewed revision. It uses a temporary in-memory slot, no device connection and no network. Future regression tests should assert denial or agreement with the approved command.

```python
from aetheris_microbrains.core.high_dim_action_token_arbiter import (
    ActionToken10kLayout, BernsteinActionTokenArbiter,
    synthesize_c2_bernstein_token_from_targets,
)
from aetheris_microbrains.core.robot_capability_registry import get_default_robot_registry
from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedSplineTokenSlot
from aetheris_microbrains.hosts.universal_humanoid_adapter import UniversalHumanoidAdapter

layout = ActionToken10kLayout(1, 100)
arb = BernsteinActionTokenArbiter(layout=layout, q_min=[-1], q_max=[1], dq_max=[12])
token = synthesize_c2_bernstein_token_from_targets(
    layout=layout, live_q=[0], live_dq=[0], target_q=[0]
)
token[22] = 4.0
decision = arb.admit_token(token, live_q=[0], live_dq=[0], use_native=False)
print(decision["admitted"], arb.evaluate_1khz(130_000_000)["q_des"])

profile = get_default_robot_registry().get("humanoid_100dof_full_electric_class")
runtime = UniversalHumanoidAdapter(profile).runtime
q, dq = profile.nominal_q, [0.0] * 100
token = synthesize_c2_bernstein_token_from_targets(
    layout=ActionToken10kLayout(), live_q=q, live_dq=dq, target_q=q,
    tau_ff=dq[:-1] + [100.0],
)
with CertifiedSplineTokenSlot(n_actuators=100, unlink_on_exit=True) as slot:
    result = runtime.step_world_action_token_10k(
        raw_token=token, live_q=q, live_dq=dq, apfx_v3_slot=slot,
        now_ns=1, use_native=False,
    )
    print(result["allowed"], result["bus_report"]["tau_safe"][-1],
          slot.sample_1khz(25_000_001, dq)["tau_ff"][-1])
```

For timing replication, use a 100 × 100 token with zero initial state, all targets 0.025 rad, constant 1.5 N·m feedforward, limits ±1.5 rad and 12 rad/s. Sample an authenticated slot at 25 ms. For semantic tests use two synchronized cameras, zero movement, all entries in row i equal to `0.1 + 0.001 × i` and the default shield. Record backend availability explicitly. Repeat the table's warm-up and iteration counts and report environment changes alongside results.
