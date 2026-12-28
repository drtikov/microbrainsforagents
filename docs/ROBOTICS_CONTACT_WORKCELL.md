# Contact-rich workcells and evidence for simulation transfer

Microbrains architectural proposal · 28 December 2026

## Local workcell implementation

Run [the workcell campaign](ROBOTICS_ACTIVE_TESTING.md) to exercise [the keyed fixture](../aetheris_microbrains/autonomy/contact_workcell.py). The MuJoCo approximation has seven actuated joints with Panda profile limits, simplified inertias and geometry, a virtual weld grasp and a free rigid keyed part. A simulated contact spike triggers withdrawal and at most one realignment. The terminal evaluator requires the full final 50 samples to satisfy position, orientation, velocity, release and clearance predicates. The nine scenarios include a blocked socket, a reversed key and scripted identity refusals. The pose and identity inputs are synthetic. Physical fingers, cameras, calibrated tactile sensors, independently provisioned evaluator processes and full robot dynamics remain outside this fixture.

## 1. Recommended investment

Build an autonomous workcell that **inserts a keyed part, detects a bad fit from independent observations and recovers within a fixed budget**. Start with one articulated Panda in MuJoCo, an instrumented fixture and an external camera. Add Newton contact and tactile simulation once the task has a reproducible reference. Rank the learned policies by independently verified assembly outcomes and by how reliably those rankings transfer across simulators and recorded workcells.

Sorting tests grasp, placement and recovery. Keyed insertion adds hidden contact state, orientation tolerance, sustained force, partial insertion and false success. A robot can reach the commanded pose while the part is jammed against the fixture. The workcell gives Microbrains a practical reason to combine vision, wrench and touch. It also creates a reusable test for assembly, quality inspection and robot-assisted machine tending.

## 2. Starting point and concrete gaps

| What the repository has | What the next phase needs |
|---|---|
| At seed 0, the existing sorting experiment completed four of eight cases with the scripted baseline and six with selected recovery. It uses ideal pose observations and simulated moving jaws, with a planar Panda kinematic path check. | An articulated arm with actuator and tracking dynamics, imperfect observations and a separate evaluator. One scene with eight faults remains a regression fixture. [Sorting study](ROBOTICS_AFTER_V5.md) |
| The GR00T proxy checks the final transformed rows and the optional shared-memory layout carries a generation. | A controller-owned generation lifecycle, timestamps bound to the committed prefix and a trace that links each applied command to its observation and mode. Test the actual consumer under expiry, restart and concurrent publication. [GR00T proxy](../aetheris_microbrains/hosts/groot_policy_proxy.py) · [Prefix slot](../aetheris_microbrains/core/shm_sensorimotor_bus.py) |
| The offline importer compares provider labels and matches forecasts against a planned action digest. | Score forecasts against the actual action interval and explicitly record suppressed or altered actions. Attach source, time alignment and physical evidence to every outcome. [Recording audit](../aetheris_microbrains/autonomy/robot_study.py) |
| The study implements trial procedures and a 100-family minimum. Its pair validation requires exactly the eight built-in fault names, so production inputs cannot reach the minimum. | Validate episode assignments against an immutable cohort manifest. Keep fault taxonomy separate from independent scene lineage. Exercise qualification through the normal entry point with a generated test cohort. [Qualification](../aetheris_microbrains/autonomy/robot_study.py) |
| The facility exercise uses grid routes, simulated dock energy and durable station receipts. | Preserve these as service-level tests. Put articulated locomotion, physical handoff and charger contact into separately scored experiments. [Transfer simulator](../aetheris_microbrains/autonomy/robot_transfer.py) |

## 3. NVIDIA research and integration choices

| Recent research | Microbrains implementation | First evaluation |
|---|---|---|
| **Scaling Touch** derives forces and tactile deformation from the same Newton contact surface. | Add a Newton adapter that produces timestamped contact patches and tactile maps with calibration and saturation metadata. Label wrench and tactile channels that share one simulated contact solver. | Compare vision plus wrench against vision, wrench and tactile maps on jamming, seating and release. Repeat with tactile bias and dropout. [NVIDIA Dex](https://research.nvidia.com/labs/dex-robotics/) |
| **WeaveRL** uses reconstructed depth geometry to guide collision-avoidant motion. | Start with a depth-to-occupancy baseline and make learned obstacle avoidance optional. Record observed free space separately from unobserved space and age the map per region. | Add an unexpected fixture obstacle and a partly occluded route. Measure progress, extra views, breaches and unnecessary stops. [NVIDIA Dex](https://research.nvidia.com/labs/dex-robotics/) |
| **DexScale** separates simulation, experience storage and learning. | Build independent worker queues and a versioned rollout store. Let the supervisor allocate generation and learning budgets automatically, while evaluations pin an immutable dataset, policy and reward. | Measure reproducible failures per GPU-hour, restart recovery and contamination of evaluation splits. [NVIDIA Dex](https://research.nvidia.com/labs/dex-robotics/) |
| **GR00T 2** jointly predicts observations and actions. Its research also reports reconstructing workcells and comparing policy rankings in simulation and on robots. | Treat the provider as a source of task proposals and visual forecasts. Begin with N1.7 as an action-only comparator and a deterministic controller as the reference. Enable GR00T 2 only for a locally verified model, decoder and embodiment. | Compare matched policy rankings on recorded scenes and reconstructed scenes. For forecasts, measure errors on executed actions and the rate at which forecasts become invalid after intervention. [GR00T 2 research](https://research.nvidia.com/labs/gear/gr00t-2/) · [N1.7 repository](https://github.com/NVIDIA/Isaac-GR00T) |
| **Cosmos streaming simulation** includes action-conditioned bimanual video. | Generate paired perception variants for identical robot actions. Admit reconstructed physics cases separately from generated sensor imagery. | Test whether the perception stack recognizes the same jam or partial insertion under new lighting and occlusion. Score failures against physics or measured traces. [NVIDIA Cosmos Lab](https://research.nvidia.com/labs/cosmos-lab/blog/cosmos-simulation-distillation/) |
| **GR00T 2 and SONIC** demonstrate separate planning, motion decoding and joint control on G1. | Use distinct interfaces for skill goals, latent motion tokens, decoded joint targets and actuator writes. Add G1 after the stationary task and decoder boundary work. | Change the support state after planning and verify the consumer invalidates the stale decoded target. Measure missed deadlines with perception and inference under load. [GR00T 2 technical report](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=13) |

NVIDIA reports matched policy rankings for a specific set of reconstructed YAM tasks. Use that result as motivation to build a comparable test for Microbrains. Establish transfer separately for each workcell and policy population. For SDK integration, distinguish a published research result, an available checkpoint, a successful local inference and a repeatable closed-loop benchmark. The prior local implementation used CPU MuJoCo. NVIDIA runs require compatible compute and verified artifacts.

## 4. Architecture

```mermaid
flowchart LR
    S[Timestamped sensor streams] --> E[State estimator]
    E --> M[Mission and bounded recovery]
    E --> P[Policy adapter]
    M --> P
    P --> V[Trajectory validation]
    V --> R[Controller and actuator adapter]
    R --> W[Articulated workcell]
    W --> S
    W --> J[Independent task evaluator]
    R --> L[Applied command ledger]
    S --> L
    J --> L
    L --> D[Twin calibration and failure reconstruction]
    D --> Q[Paired evaluation workers]
    Q --> G[Automatic qualification and rollback]
    G --> M
```

### Execution processes

- **Controller** reads timestamped joint state, samples a validated prefix, enforces local mode and limits and logs the actual applied sequence asynchronously. Use bounded buffers with explicit overwritten or missing sequence ranges. The controller owns the fallback for the current contact mode.
- **Estimator** fuses image features, joint state and contact evidence into named hypotheses such as aligned, jammed, seated and unknown. Report which sensors support each hypothesis and flag shared provenance. The mission can request a second view or an already validated probe when the distinction affects the next action.
- **Mission process** owns object identity, task graph and resource budgets. It starts a skill only after validating required observations and acquiring the applicable fixtures or effectors. It advances on verified effects. Forecast disagreement can invalidate a pending trajectory or request more evidence.
- **Evaluator** consumes the execution ledger and a separate measurement channel. In simulation this channel can expose geometry, contact state and fixture instrumentation. The policy process receives sensor-level observations. The evaluator's revision and tolerances are frozen before trials.

### Data contracts

| Record | Required data and invariant |
|---|---|
| Observation | Device sequence, acquisition window, transform revision, calibration ID, units, quality flags and provenance. Map acquisition to a monotonic controller clock with an explicit uncertainty bound. |
| Skill goal | Asset ID, permitted effectors, input and success predicates, allowable contact modes and budgets for time, attempts, force and travel. |
| Proposed action | Policy and decoder revisions, observation IDs, mode, exact joint mapping and candidate trajectory. A changed trajectory requires a fresh validation result. |
| Committed prefix | Episode and generation, canonical payload digest, release and expiry, allowed mode, coupled map and calibration revisions, accepted sequence range. Check expiry before each sample. |
| Applied command | Controller generation, sequence, committed prefix digest, actual command or declared loss, actuator mode and monotonic application time. A transformed target and emitted actuator command have distinct identities. |
| Effect and outcome | Operation key, receiver response, independent evidence IDs, unresolved ranges and predicate results. An acknowledged command may leave the physical effect unknown. |

On contact phase or scene revision changes, fence older prefixes at the consumer. Separate the issue, acknowledgment and application timestamps. Match a forecast to the applied samples, object generation, calibration and observation interval. If a changed command or dropped samples break that match, report invalidation and use the sensor-only detector. Count invalidation in the forecast coverage denominator.

## 5. Reference mission and recovery

**Task.** Pick the correct keyed part from two similar parts. Align it with an instrumented receptacle, insert to the task-specific depth, disengage the gripper and observe stable seating. Use benign fixture models and calibrated bounds for the test profile.

| Phase | Independent evidence | Bounded response |
|---|---|---|
| Identify and grasp | Asset track matches the requested key geometry and the part moves with the gripper | Acquire one alternate view or choose a validated alternate grasp |
| Align | Fixture pose and key orientation agree within the current uncertainty budget | Reobserve before approaching if calibration or visibility changes |
| Insert | Depth increases while measured load and lateral deviation stay within profile limits | If travel stalls under rising load, stop advancement and use the validated contact-mode transition |
| Recover | Retraction is observed, fixture remains intact and the next approach starts from a known pose | Retry once with a new alignment or isolate the fixture |
| Release and verify | Independent depth and orientation agree, the part stays seated after tool release and the tool has cleared the fixture | Obtain another observation, or end with unresolved status |

The evaluator must reject a reversed key, partial insertion, false fixture contact, a tool still holding the part in place and a stationary policy. Include a misaligned but recoverable initial state and an unresolvable blocked fixture. Freeze all geometry tolerances and the settling dwell in the manifest. Record peak and cumulative load, elapsed time and fixture condition even on aborted episodes. Keep industrial fixture loads and hardware controller fallback outside the local simulation configuration.

### Calibrate each twin before using it for selection

1. Import an asset manifest with collision meshes, geometry dimensions, inertial estimates, joint limits, tool position and calibration revision.
2. Fit contact friction, compliance and actuator lag to designated calibration traces. Keep intervals for values that the traces cannot identify. Use multiple probes and independent measurement channels.
3. Replay archived reference commands on held-out traces. Compare insertion depth, contact transitions, wrench curves, settled pose and timing distributions. Flag frame offsets and remaining drift.
4. Evaluate several controllers, including a known failing controller and a conservative controller. Compare matched completion rates, policy rank agreement and pairwise reversals. A twin may support fault discovery even when it fails the ranking criterion.
5. Invalidate the calibration on changed tooling, sensor revision or sustained residual drift. Run serving profiles with the last eligible revision where still compatible, and isolate the affected profile otherwise.

## 6. Autonomous data, evaluation and release

**Split discipline.** Create the cohort before optimizing. Assign asset lineage, fixture geometry, station arrangement and causal fault mechanism to stable group IDs. Keep all descendants, alternate renders and repeated seeds with their parent. Record disjoint training, tuning, qualification and follow-up assignments. Count paired independent families, with repeated episodes aggregated within families. Depth and contact cues derived from one simulator share a source and never count as separate families.

**Rollout storage.** Write immutable raw observations, applied commands and outcome evidence. Store derived labels and reward versions separately. Give each job a seed, manifest hash, bounded worker lease and content digests for outputs. On lease loss, discard incomplete results from qualification while preserving failure evidence. Restrict retries to idempotent jobs and record coverage for every assigned episode.

**Comparison.** Run the same task and safety envelope across a classical force-guided controller, a learned policy with ordinary sensing, the same policy with tactile observations, and the same policy with tactile observations plus action-matched forecasts. Add recovery as a separate ablation. Pair initial states and physical disturbances. Preserve the denominator when a policy fails before an injected event. Report trigger coverage separately. Score independently verified completion, false seating, damage, unnecessary interruptions, recovery success, median and tail cycle time, and sensor and compute cost.

**Release.** For the initial study, retain the previous proposal's floor of 100 independent families and five percentage points of absolute improvement over the best eligible frozen comparator. Use a paired family-level lower 95% confidence bound above zero and plan a larger cohort if pilot variance requires it. These are proposed study rules. Reject incomplete evidence, any observed false completion, unauthorized effect, duplicate mutation or hard profile violation. Keep the incumbent on ambiguous results. Track rollback and withdrawal in persistence, including pending operation reconciliation and fencing of older command generations.

**Deployment stages.** Local replay → matched physics simulations → disposable simulation canary → sealed trial → unattended simulation serving. Recorded measured follow-up is a separate evidence stage. Physical actuation requires its own compatible controller, transport, timing, fallback and measurement evidence. A failed gate isolates the affected profile automatically. The pipeline has no human approval step.

## 7. Closest adjacent domains

| Order | Domain | What carries across | What must be demonstrated |
|---|---|---|---|
| 1 | Assembly verification and rework | Contact state machine, fixture calibration, independent depth check and bounded retry | Detect a partly seated connector or keyed part, recover and verify seating after release |
| 2 | Machine tending and fixture changeover | Asset identity, alignment and durable operation receipts | Verify part placement and fixture state under an emulated machine interlock, with an independent closure sensor |
| 3 | Metrology and automated inspection | View selection, frame uncertainty, fail-closed predicates and inspection ledger | Detect known dimensional faults with independent measurement data and report unobservable surfaces |
| 4 | Warehouse tote docking and handoff | Resource leases, physical fit verification and station reconciliation | Confirm correct tote ownership and placement after both robots disengage, including delayed messages |
| 5 | Fleet charging docks | Alignment, contact and ownership transfer | Match physical dock occupancy with independent charger and battery state. Start with passive simulated docking and modeled charging feedback |

Add G1 mobile manipulation only after stationary contact and station handoff pass separately. Run approach, stable support, manipulation and departure as scored phases. Compare against a mobile base plus fixed arm at matched task and facility constraints. This makes locomotion failures attributable and measures whether humanoid embodiment improves the target workflow.

## 8. Proposed delivery order

| Phase | Work | Automatic acceptance |
|---|---|---|
| 1 | Replace fixed qualification taxonomy with a cohort manifest. Extend executed-action identity through the prefix consumer and replay. | Replay detects changed action, stale generation and lost samples. A synthetic manifest reaches qualification through the production path. |
| 2 | Add articulated Panda, keyed fixture, instrumentation and independent verifier. | Classical baseline completes benign episodes. Partial seat, wrong part, stationary and unreleased cases fail. |
| 3 | Add the contact estimator, fallback state machine and trace reconstruction. | Recoverable contact fault is cleared within budget. Unknown fixture state isolates automatically. |
| 4 | Add Newton twin and tactile adapter, then optional depth, GR00T and Cosmos workers. | Run matched trials and publish per-provider coverage, forecast agreement and simulator disagreement. Missing providers remain visibly unavailable. |
| 5 | Run sealed evaluation and automatic revision withdrawal. Then test machine tending and tote handoff. | Failed candidate withdraws and resumes the compatible incumbent. A held-out regression leaves a trace that reproduces offline. |

The first delivery should establish a verified assembly task and a qualification path that can actually reach its evidence threshold. That makes later GPU training and model integrations measurable against a strong baseline.
