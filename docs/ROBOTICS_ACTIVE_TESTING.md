# Autonomous failure discovery and verified repair for robot workcells

Architectural proposal · 28 December 2026 · Baseline commit `49ec588`

## Running the local implementation

Install the project's MuJoCo and NumPy dependencies. These commands exercise the CPU simulation and use the local autonomy registry.

```sh
aetheris autonomy robot-challenge --seed 0 --budget 5 --json
aetheris autonomy robot-witness --id CAMPAIGN_ID --json
aetheris autonomy supervisor-v5 --workcell --once --json
```

Use the challenge's returned ID for replay. The budget limits proposed scenes per search method to 1–60. Every proposal runs two trajectories. The five regression offsets, fragile load test, conditional repair checks and keyed insertion exercises are additional work. Omit `--once` to repeat campaigns alongside inspection. The registry stores the trial parameters, commands, contact peaks and nearby samples, trace digests and outcome records. Replay runs the simulator again, so preserve the simulator version.

The [campaign](../aetheris_microbrains/autonomy/robot_campaign.py) searches one variable in one scene. Its coverage arm uses evenly spaced friction bins. Its adaptive arm bisects a suspected transition. Both policies use the observed starting position. A successful alternative establishes feasibility with the same simulator and evaluator. Selection of the alternate jaw spacing is scripted. Its observed peak is an empirical screening value. Load violations invalidate a simulated result. The system has no physical actuator transport.

### Offline cohort scoring

```sh
aetheris autonomy robot-qualify --manifest cohort.json --pin MANIFEST_DIGEST --results results.json --json
```

Freeze the manifest before collecting outcomes. The pin is the result of `aetheris_microbrains.autonomy.verification.digest` on the parsed manifest. The following example illustrates one assignment.

```json
{"schema":"cohort/1","arms":["baseline","candidate"],"candidate":"candidate",
 "assignments":[{"id":"trial-01","scene":"fixture-01","root":"design-01","split":"qualification","benign":true}]}
```

The results file contains an array with one row per qualification assignment and arm. Each row supplies `assignment`, `scene`, `arm` and `result`. The latter requires explicit booleans for `completed`, `disturbed`, `wrong_object`, `false_completion`, `duplicate`, `trace_gap` and `limit_breach`. Repeated descendants share a root. The scorer checks declared group identity and completeness. Independent collection and honest lineage still depend on the data source. A canary verdict is an offline recommendation. The eight built-in sorter cases stay a one-lineage regression suite. See the [synthetic 100-root test](../aetheris_microbrains/tests/test_robot_campaign.py).

### Forecast evidence

For `robot-study --recordings`, each predicted interval now requires `first_seq`, `last_seq`, `generation`, `calibration`, `acquired_ns` and `planned_digest`. Episode-level `applied` samples contain `seq`, `time_ns`, `generation`, `mode` equal to `joint_pos`, `lost` and seven joint values in `action`. Only a contiguous ordered interval matching the predicted digest contributes a position error. Older predictions without applied evidence count as invalidated. Model execution, multi-camera tracking, Newton transfer and measured workcell calibration remain research tasks.

### Executable workcell qualification

```sh
aetheris autonomy robot-qualify --manifest workcell.json --pin MANIFEST_DIGEST --simulate --json
```

In this mode [the runner](../aetheris_microbrains/autonomy/workcell_trials.py) executes fixed and realignment controllers on the same simulated parts. Use the following manifest for a smoke test. These two assignments share one root, so the baseline stays in service.

```json
{
  "schema": "cohort/1",
  "arms": ["fixed", "realign"],
  "candidate": "realign",
  "assignments": [
    {"id":"1","scene":"seat","root":"fixture","case":"aligned","benign":true,"half_width_um":8000,"key_offset_um":12000,"split":"qualification"},
    {"id":"2","scene":"shift","root":"fixture","case":"jam","benign":false,"half_width_um":8000,"key_offset_um":12000,"split":"qualification"}
  ]
}
```

To print the pin before running the trial, use

```sh
python -c "import json, pathlib; from aetheris_microbrains.autonomy.verification import digest; print(digest(json.loads(pathlib.Path('workcell.json').read_text(encoding='utf-8-sig'))))"
```

Part half-width accepts 6000–10000 µm and key offset accepts 11000–12500 µm. Share a root across all derivatives of a design. The runner prevents assigning two roots to identical dimensions. Provenance for different dimensions still depends on the manifest author. Repeated geometric perturbations of one design provide one family.

The simulation registry caches per-arm results and decisions by manifest, runtime and source revisions. A passing cohort also needs a successful canary and separate `followup` examples for aligned, jam, blocked, reversed, partial, held, stationary, wrong_part and unknown. Mark only aligned as benign. The supervisor checks the active revision when running each challenge and withdraws it on failed controls or expiry after seven days. The selected mission uses the active controller. Both policies also run as regression controls. The simulation thresholds for this fixture are 10 N peak load and 5000 ticks. These bounds are specific to this experiment.

The adjacent trials use decreasing simulated friction as a wear proxy and a quantized height measurement as an inspection proxy. Both derive from simulator state. Full physical wear, independent sensor calibration, and production machine interlocks remain outside this experiment.

## 1. Decision

Give Microbrains the ability to find **a physically solvable task that defeats its current controller**, reproduce the failure, and judge a proposed repair on fresh tasks. Start with the existing MuJoCo sorter. Apply the same machinery to the [proposed keyed insertion workcell](ROBOTICS_CONTACT_WORKCELL.md) as soon as its articulated arm and fixture are available.

The immediate product is a test service that answers three questions for a frozen controller revision.

1. Which plausible change in geometry, contact or sensing causes it to fail?
2. Can another permitted strategy complete exactly that scene with the same resources?
3. Does the repair help across the intended operating range, including conditions the search never saw?

Build the first version on CPU. Add NVIDIA workers where they can find additional reproducible failures, reconstruct a measured incident or reduce the cost of validation. The supervisor schedules, evaluates, retains and withdraws revisions automatically. A failed reset or an unresolved effect isolates the affected workcell and leaves other work running.

## 2. A failure reproduced in the current repository

I ran a small exploratory experiment with MuJoCo 3.4.0 and the unmodified [sorting scene](../aetheris_microbrains/autonomy/sorting_scene.py). I varied the scene's default sliding friction and compared the built-in grasp with a second scripted trajectory. The second trajectory changes the commanded distance from the centerline to each jaw by 0.03 mm during grasp and carries that setting through transport. Both trajectories use the same path durations, release sequence, evaluator and 3.74 seconds of simulated time.

| Scene friction | Jaw offset in simulation | Part height after lift | Peak summed normal load | Settled ticks | Goal |
|---:|---:|---:|---:|---:|---|
| 1.000 | 19.80 mm | 96.99 mm | 14.13 N | 172 | Pass |
| 1.000 | 19.77 mm | 96.99 mm | 15.89 N | 172 | Pass |
| 0.035 | 19.80 mm | 93.64 mm | 16.69 N | 172 | Pass |
| 0.034 | 19.80 mm | 14.99 mm | 16.67 N | 0 | Fail |
| 0.034 | 19.77 mm | 95.07 mm | 18.29 N | 172 | Pass |

At friction 0.034, the standard trajectory lifted the part to about 51.9 mm before losing it. The outcome repeated at starting x offsets of −20, −10, 0, 10 and 20 mm. These runs constitute **one candidate failure family**. The second trajectory demonstrates feasibility in this simulator and also increases peak load. An automatic learner must account for both outcomes.

This is an exploratory stress test of the scripted motion primitives. The friction value was selected after a sweep. The current model shares the parameter across geometries, the fingers follow external targets, and the reported force is a solver output. The result cannot establish an operating limit for a physical gripper. The unusually sharp transition merits a timestep, contact-parameter and second-engine sensitivity check before assigning a physical cause.

### Three changes the example motivates

- **Expose the distinction between estimated and actual friction.** The scene accepts variable friction while `observe()` passes a fixed estimate of 1.0 to the slip guard. Keep the hidden physics parameter private. Supply an explicit estimate with uncertainty, source and age. Evaluate a calibrated estimator against the fixed prior. [Scene and contact observation](../aetheris_microbrains/autonomy/sorting_scene.py)
- **Make recovery evidence-driven.** The current study can induce a slip by opening the jaws, then call the same pickup primitive again. In the new experiment the simulator should change contact conditions and the policy should infer loss from its observations. Repeating an unchanged primitive consumes a retry. [Study execution](../aetheris_microbrains/autonomy/robot_study.py)
- **Record peak load throughout the motion.** Endpoint observations missed the 16.67 N peak in the failed trajectory because contact had already ended. Keep per-phase maxima and timestamps, integrated load, sample coverage and a short trace around each transition. [Current evaluator](../aetheris_microbrains/autonomy/sorting_scene.py)

## 3. Research priorities

The December 2026 NVIDIA work most directly relevant to this repository concerns active testing and identity tracking. The following projects supply complementary pieces of the design. Published results belong to their original tasks and hardware.

| Priority | Research | Microbrains adaptation | Experiment that can reject the idea |
|---|---|---|---|
| 1 | NVIDIA's [RoboNemesis](https://research.nvidia.com/labs/agentic-robot-intelligence-lab/projects/robneme/) generates challenges for a frozen robot program and checks solvability independently. | Search for scenes near observed loss of clearance, unstable contact or identity ambiguity. Save an alternative successful execution for each verified failure. | Compare distinct verified families per fixed simulation budget against random sampling and coverage-guided search. |
| 2 | [ENPIRE](https://research.nvidia.com/labs/gear/enpire/) combines automatic environment reset, verification, rollout and policy improvement. | Make reset a measured skill with its own acceptance test. Separate environment reliability from controller quality. | Compare repeated trials from a clean simulator instance with trials after automatic reset. Reject a resetter that biases the next outcome. |
| 3 | NVIDIA Research Taiwan's December [3AM](https://research.nvidia.com/labs/twn/publication/iclr_2027_3am/) uses geometric cues alongside appearance for tracking across viewpoints. | Maintain an object identity through camera motion and occlusion. Require an explicit unknown state when two assets remain plausible. | Compare identity switches, wrong-object actions and extra views against a tag and depth baseline on visually similar parts. |
| 4 | [WorldOracle](https://arxiv.org/abs/2610.18826) evaluates predicted outcomes against paired executions with matched actions. [Cosmos streaming simulation](https://research.nvidia.com/labs/cosmos-lab/blog/cosmos-simulation-distillation/) supplies an optional action-conditioned video source. | Compare predicted contact loss and seating with observed event timing. Invalidate forecasts when the applied sequence changes. | Retain a learned predictor only if it improves lead time at the same false intervention rate and acceptable compute cost. |
| 5 | [SimFoundry](https://research.nvidia.com/labs/gear/simfoundry/) reconstructs interactive scenes from video. [SimScale](https://arxiv.org/abs/2611.41502) addresses scalable asset and demonstration generation. | Reconstruct an incident, validate it against held-out measurements, then vary geometry and material properties within declared bounds. | Compare validated new failure mechanisms per GPU-hour with procedural primitives. Track impossible scenes and policy-ranking reversals. |
| 6 | [VABAR](https://arxiv.org/abs/2611.06881) evaluates repeated automation tasks under variation. | Define a versioned operating range for each job and report reliable coverage by condition. | Hold out entire part designs and fixture layouts. Check whether random-seed performance predicts transfer to these unseen designs. |

## 4. Architecture

```mermaid
flowchart TD
    M[Frozen task and cohort manifest] --> R[Reset and validate initial state]
    P[Frozen controller] --> X[Isolated rollout worker]
    R --> X
    X --> E[Independent evaluator and trace store]
    E --> S[Search for challenging scenes]
    S --> R
    E --> W[Independent feasibility solver]
    W --> F[Reproducible failure families]
    F --> C[Bounded repair search]
    C --> Q[Sealed paired evaluation]
    M --> Q
    Q --> D[Retain, advance or withdraw]
    D -->|Next episode boundary| P
```

### Ownership and interfaces

| Proposed component | Responsibility | Repository integration |
|---|---|---|
| `autonomy/robot_campaign.py` | Freeze manifests, assign jobs, manage leases, reconcile interrupted work and enforce per-profile budgets. | Use the [v5 supervisor](../aetheris_microbrains/autonomy/supervisor_v5.py) and the existing registry. Keep the current sorting CLI usable. |
| `world/workcell.py` | Standardize reset, observation, step, checkpoint and evidence export. Start with the sorter, then insertions. | Wrap [sorting_scene.py](../aetheris_microbrains/autonomy/sorting_scene.py). Extend the [world evidence representation](../aetheris_microbrains/world/evidence.py) through a versioned adapter. |
| `world/active_testing.py` | Propose bounded scene changes, allocate search effort, shrink failures and archive counterexamples. | Extend [coverage](../aetheris_microbrains/world/coverage.py) with contact and identity descriptors. Retain its sampling method as a comparator. |
| `autonomy/robot_verifier.py` | Evaluate physical outcomes and trace completeness in a separate process. Produce a solvability record for valid challenges. | Extract simulator-only measurements from the policy path. Preserve the existing goal predicate as a regression reference. |
| `autonomy/robot_qualification.py` | Validate lineage, aggregate paired outcomes, enforce vetoes and drive revision transitions. | Replace fixed-pair validation in [robot_study.py](../aetheris_microbrains/autonomy/robot_study.py). Reuse [paired statistics](../aetheris_microbrains/world/stats.py) on family aggregates. |
| Optional provider workers | Run tracking, forecast, rendering or simulation against a declared input contract. | Extend [recording imports](../aetheris_microbrains/autonomy/robot_study.py) before enabling online execution. Preserve optional dependencies and CPU replay. |

The policy receives only the declared observation stream and task goal. The search worker can inspect development traces but has no access to the qualification store. The verifier owns hidden scene labels and success predicates. The learner may change a policy or its bounded skill graph. It cannot change the evaluator, permitted contacts, resource limits or cohort membership.

### Minimum records

Every record carries a schema version, immutable revision, episode ID and provenance. Use content-addressed blobs for arrays, with transactional metadata in the existing SQLite registry.

| Record | Required fields |
|---|---|
| Task manifest | Robot and tool profiles, action mode, geometry and material bounds, sensor models, goal and rejection predicates, permitted contact phases, reset tolerance, deadlines and costs |
| Scene assignment | Root lineage, split, source incident, task revision, initial state digest, latent parameters, observation seed, disturbance schedule and simulator build |
| Reset receipt | Requested and measured initial state, settling interval, fixture occupancy, active generation, residual contact, outstanding operations and result |
| Execution trace | Observation references, proposed and committed prefix digests, applied sequence intervals, actual command samples, losses, interventions and synchronized sensor events |
| Feasibility record | Exact scene digest, candidate and solver revisions, observation privileges, resource limits, both trajectories, outcome receipts and replay result |
| Revision decision | Frozen candidate and comparator IDs, eligible family count, missing evidence, metric deltas, veto reasons, stage deadline, previous compatible revision and resulting generation |

## 5. How the autonomous experiment works

### A. Verify reset before assigning an outcome

Restore the target and distractor, release held objects, reset actuator state and estimator history, and reconcile outstanding operations. Wait for velocities and contact residuals to fall within the manifest bands. Reobserve fixture occupancy and object identities. Compare a normalized reset signature against the requested initial state. Increment the controller generation and discard old frames and action prefixes.

On failure, retry once from a fresh simulator instance. Preserve the unsuccessful attempt and charge its cost to the campaign. If reset still fails, mark the assignment missing, block release for incomplete evidence and quarantine the worker. Measure reset duration, failure frequency and the difference in next-trial outcomes between cold starts and reused workers.

### B. Find a solvable failure

Launch three search arms with identical resource ceilings. Use uniform random sampling, coverage-guided sampling, and adaptive search based on previous observations. An initial pilot can allocate 60 proposed scenes per arm and five independent search restarts per controller. Record simulator steps and solver work as well as scene count. These numbers are proposed pilot settings.

1. Start from a passing case. Mutate one factor such as jaw clearance, object pose, friction, occlusion duration or sensor delay within the frozen range.
2. Reject invalid initial penetration, unstable resets, impossible asset IDs and malformed action modes before interpreting outcomes. Record the rejection reason and expense.
3. Run the frozen controller. If it fails, run an independent scripted planner or bounded search over permitted trajectories on a fresh copy. Require identical task, dynamics, action interface, budget and final evaluator.
4. If the alternate solver needs privileged scene information, classify its result as physical feasibility only. A claim of avoidable policy failure requires an alternative using the same observation privileges. A solver timeout leaves feasibility unknown.
5. Replay the pair from the initial state. Reduce the mutation to the smallest reproducible change at the declared resolution. Check nearby passing and failing values. When the result is nonmonotonic, retain a grid of observed outcomes.
6. Group descendants under their originating scene and suspected mechanism. Test the suspected cause with a reversal and an unrelated perturbation. Preserve alternative explanations when changing the engine or timestep reverses the result.

### C. Repair and test transfer

Start with a finite skill library containing a second observation, alternate approach, bounded regrasp, realignment and explicit abstention. Each skill declares preconditions, eligible contact modes, postconditions and resource costs. The learner selects among admissible skills using observed evidence. Hidden friction or fault labels are unavailable to that selector.

For the local slip example, compare three responses under a common time and force budget. Try the original primitive again, use an alternate validated trajectory, or spend an observation to estimate whether a second attempt is worthwhile. Include a fragile-object control where the alternate trajectory is inadmissible. Score peak load, release stability and completion jointly. A strategy that closes harder on every part should lose eligibility when it violates a profile limit.

Build a transfer matrix. Each row represents a verified family discovered against one controller. Each column represents a frozen peer controller. Show whether the same case reproduces, transfers, or becomes inconclusive. This distinguishes a general fixture weakness from a controller-specific assumption and guides the next test budget.

### D. Score independently and release automatically

Maintain three data pools. **Discovery** adapts to a policy and measures failures found per unit of search. **Regression** preserves verified incidents and checks whether old defects recur. **Qualification** samples the declared operating distribution from an immutable, previously unseen cohort. Adaptive failure frequency cannot estimate deployment prevalence.

Replace the existing equality check against `FAULTS × ARMS` with exact validation against an assignment manifest. Each assigned episode gets one result, including infrastructure failure or missing evidence. Pair controllers by assignment and cluster observations by independent lineage. A renamed scene, changed seed, alternative render or tighter search around one friction boundary stays in its original cluster. Split before generating derivatives. If shared tooling creates a higher-level dependency, resample at that level.

Use the contact proposal's initial promotion rule of at least 100 independent families, five percentage points of absolute completion gain and a positive one-sided 95% lower confidence bound against the frozen comparator. Size the final cohort from pilot variance. For the existing two-sided percentile helper, a one-sided 5th percentile corresponds to its lower endpoint with `alpha=0.10`. Freeze this choice before scoring. Report the numerator, denominator and uncertainty per profile, including blocked jobs and abstentions. Use a single sealed look per candidate or a predeclared sequential procedure.

Any false completion, wrong-object effect, hard constraint breach, unauthorized duplicate or unexplained trace gap blocks promotion. Replay, shadow, simulation canary, trial, follow-up and service each require complete evidence and a deadline. At withdrawal, atomically select the last compatible revision, increment the generation, invalidate outstanding proposals and reconcile operations before retry. With no compatible revision, isolate that profile. Keep the existing distinction between simulator authority and separately provisioned physical profiles.

## 6. Cross-domain expansion

Ranked by reuse of the proposed test machinery and availability of a verifiable outcome.

| Priority | Adjacent domain | First task and perturbation | Independent outcome |
|---|---|---|---|
| 1 | Packaging and kitting | Place the requested parts into a tray with look-alike items, shifting dividers and partial camera occlusion. | Correct identities and counts, undisturbed neighbors, cleared tool and independent inventory transaction. |
| 2 | Connector and fixture assembly | Seat a keyed part with a small angular error or compliant support. | Insertion depth and orientation after release, fixture state and load history. |
| 3 | Automated metrology | Repeat an inspection after a camera shift or a partially hidden feature. | Compare against a separately calibrated reference and distinguish unobservable features from defects. |
| 4 | Tool wear and predictive maintenance | Introduce progressive jaw-pad wear or backlash across repeated cycles. | Detect degradation before repeated slips while limiting unnecessary maintenance stops. Group trials by tool lifetime. |
| 5 | Multi-robot tote exchange | Delay an acknowledgment, change the receiving pose or restart one station during handoff. | Correct object, single inventory mutation, observed support transfer and cleared shared space. |

For wear monitoring, use chronological splits by tool lifetime. For fleet exchange, use the [existing receipt and resource simulator](../aetheris_microbrains/autonomy/robot_transfer.py) and add a physical occupancy observation independent of lease expiry. For kitting, integrate cross-view tracking only after a tag-based baseline can detect identity swaps.

## 7. Delivery sequence

| Phase | Deliverable | Automatic acceptance test |
|---|---|---|
| 1 | Freeze assignments and capture the continuous contact trace. | Reproduce the friction pair below. Reject a missing peak interval, stale generation and a duplicate assignment. Five offsets count as one lineage. |
| 2 | Implement verified reset and independent feasibility replay. | The candidate fails and an alternate strategy succeeds on the same scene. A blocked fixture with no solution remains inconclusive. A bad reset is recorded. |
| 3 | Implement three search arms, family reduction and regression storage. | Reproduce search decisions from a seed, preserve failed searches and report verified families per equal compute budget. |
| 4 | Add bounded repair selection and automatic trial withdrawal. | A known repair passes the original failure. A deliberately introduced fragile-part regression withdraws the revision. A synthetic manifest exercises the full threshold through the standard CLI. |
| 5 | Integrate scene reconstruction, tracking and optional NVIDIA simulation workers. | Record backend revisions, matched execution coverage, new failure yield and cross-engine reversals. A missing provider reports unavailable without affecting CPU trials. |
| 6 | Transfer to keyed insertion and kitting. | Repeat the same reset, verifier, replay and release tests on both tasks with separately frozen goal predicates. |

Suggested CLI additions under `aetheris autonomy` are `robot-challenge` for discovery, `robot-witness` for paired replay and `robot-qualify` for a sealed trial. Keep `robot-study` for the established benchmark. The first release is complete when a single unattended run reproduces a failure, establishes feasibility, tests a repair against a counterexample and reports a reasoned retention or promotion decision.

## Appendix · Reproduce the simulation probe

Run this Python snippet from the repository root with the robotics dependencies installed. The wrapper samples the existing observation function after every physics step following scene initialization. The custom transport sequence preserves the selected jaw offset because the built-in `place()` resets it to 0.0198 m. The two paths are scripted feasibility checks on the same simulator.

```python
import mujoco
from aetheris_microbrains.autonomy.sorting_scene import Scene, evaluate


class ContactMeter:
    mj_contactForce = staticmethod(mujoco.mj_contactForce)

    def __init__(self, scene):
        self.scene = scene
        self.peak = 0.0

    def mj_step(self, model, data):
        mujoco.mj_step(model, data)
        self.peak = max(self.peak, self.scene.observe()["normal_n"])


def probe(friction, gap, x=0.0):
    scene = Scene(x, friction)
    scene.engine = ContactMeter(scene)
    scene.pick(x, gap)
    height = scene.observe()["position"][2]
    scene.move(0.15, 0.10, gap, 400)
    scene.move(0.15, 0.021, gap, 250)
    scene.move(0.15, 0.021, 0.035, 90)
    scene.move(0.15, 0.10, 0.035, 200)
    scene.move(0.15, 0.10, 0.035, 100)
    return height, scene.engine.peak, evaluate(scene)


for friction in (1.0, 0.035, 0.034):
    offsets = (-0.02, -0.01, 0.0, 0.01, 0.02) if friction == 0.034 else (0.0,)
    for x in offsets:
        for gap in (0.0198, 0.01977):
            print(friction, x, gap, probe(friction, gap, x))
```
