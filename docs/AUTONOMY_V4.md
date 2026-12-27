# Microbrains v4 · Predictive prevention and automatic specialist creation

**Architecture proposal** · Based on [Autonomy v3 at 6112d59](https://github.com/drtikov/microbrainsforagents/commit/6112d59). The [worker guide](AUTONOMY_V4_GUIDE.md) describes the implemented scheduling pilot and its limits.

## 1. Decision

Give Microbrains the ability to discover a recurring failure, predict it early, test a preventive action and deploy the smallest solution that measurably improves the outcome. A new microbrain earns its place only when an existing specialist or a simple rule cannot achieve the same result within the resource budget.

The first application is **preventing slow or missed confirmations during bursts of local Blackbox deliveries**. It has a measurable deadline, an independent reader, a reversible scheduling decision and two existing producer profiles. It also exposes a genuine trade-off. Advancing one job delays another. The system must measure the effect on the entire queue.

| Direction | Question the system answers automatically | Durable result |
|---|---|---|
| Self-improvement | Which recurring problem is worth addressing next, and did the change help? | A reproducible experiment and a decision to retain, deploy or retire |
| Predictive prevention | Which upcoming outcome is at risk, how soon, and what can still be changed? | A time-stamped forecast, an action or abstention, and observed consequences |
| Creation of microbrains | Does a recurring pattern justify a dedicated predictor? | A versioned specialist with a narrow input contract, a resource limit and an expiry |

Every transition has a machine decision, a deadline and a fallback. An unattended installation with little traffic keeps using its established behavior. It never needs a person to label examples, accept a model, authorize a rollout or resolve an inconclusive trial.

## 2. What the current implementation gives us

| Existing component | Reuse | Change required |
|---|---|---|
| [Delivery host](../aetheris_microbrains/autonomy/deliveries.py) | Stable delivery IDs, child identities, deadlines, durable write intent and receipt history | Capture conditions at the instant a decision is possible, including jobs subsequently left unresolved |
| [Scheduler](../aetheris_microbrains/autonomy/scheduling.py) | Protected urgent work, producer queues, arrival order and a median-cost predictor by child count | Preserve candidate orders and actual queue outcomes. The current fit selects successful, single-attempt, non-live examples and replays completion times |
| [Campaigns](../aetheris_microbrains/autonomy/campaigns.py) | Build identities, scope-specific routes, follow-up audits and expiry | Give each learning experiment its own identity and evidence window. A closed v3 campaign stays closed for its manifest |
| [Operations](../aetheris_microbrains/autonomy/operations.py) and [consumer](../aetheris_microbrains/autonomy/consumer.py) | Independent SQLite read-back, timing, monotonic clock checks and durable publication | Bind the decision generation and actual work order to acknowledgments and later corrections |
| [Fleet evaluation](FLEET_EVALUATION.md) and [model registry](../aetheris_microbrains/model_registry.py) | Artifact identity, lineage, comparisons and reproducibility conventions | Add a dedicated automatic lifecycle for constrained numeric predictors. The general registry's publication flow depends on operator approval |

The existing scheduler can estimate which inspection is cheap. Its training selection excludes the cases most important for learning why confirmations fail. V4 first closes that observation gap. Training starts only after the host can reconstruct what was knowable before each decision.

## 3. Architecture

```mermaid
flowchart TD
    A[Trusted producer and delivery ledger] --> B[Host captures eligible queue and deadline snapshot]
    B --> C[Current scheduler produces baseline order]
    B --> D[Bounded specialist predicts delay risk]
    C --> E[Host validates and selects a permitted order]
    D --> E
    E --> F[V3 worker and independent consumer]
    F --> G[Outcome ledger and delayed audits]
    G --> H[Find recurring failures and estimate avoidable cost]
    H --> I[Compare rules, existing models and new specialists]
    I --> J[Replay, shadow and controlled field evaluation]
    J --> K[Automatic route selection and expiry]
    K --> D
    G --> L[Watchdog]
    L -->|Revoke affected generation| E
    L -->|Invalidate evidence| J
```

Three processes own distinct decisions.

* **Execution host** owns the queue, action limits, deadlines, permissions and final dispatch. It computes a valid baseline before invoking a specialist. A slow or absent predictor costs at most its inference allowance.
* **Learning worker** reads sealed observations, finds recurring problems, fits candidates and writes immutable artifacts to a staging directory. It has no destination handle or active route writer.
* **Evaluator and watchdog** reconstruct inputs, score held-out results, verify the artifact that actually served and request conditional route changes from the host. Watchdog checks receive a separate time budget and run before training or promotion.

The host alone commits a route change after validating a decision against the ledger. Separate processes need separate storage permissions in deployments that require isolation. A Python subprocess sharing the host account provides failure isolation but cannot establish a separate trust boundary by itself.

### Fixed operating contract

The host defines the available features, supported outcomes, legal actions, maximum resource use and mandatory checks. The learner may change fitted parameters, calibration, thresholds within a fixed range, input subsets and the choice among registered strategies. Its output format contains numeric data and enumerated choices. It cannot publish Python, shell commands, SQL, arbitrary file paths, new permissions or changes to its own evaluator.

For the first release the only intervention is a permutation of already eligible jobs **within a single producer and priority class**. Preserve the selected set, urgent positions, restart handling, live precedence, producer allocations and hard deadlines. Validate these invariants again immediately before dispatch. A changed queue invalidates the plan. Use the current baseline on mismatch.

The integration point is `Host.sweep()` after the current scheduler has selected its batch. Inbox deliveries and callers using `defer=True` enter this queue. Synchronous `Host.submit()` calls reconcile immediately and contribute only background load and service observations. Measure the fraction of traffic with at least two interchangeable jobs before spending a training budget. A host dominated by synchronous requests may never need this specialist.

## 4. Learning from actual outcomes

### Define the prediction before collecting labels

At the first eligible scheduling decision, estimate the probability that a delivery will lack a verified consumer receipt five seconds after admission under the incumbent scheduler. Five seconds is a proposed service objective. V3's 30-second incident ceiling remains the hard limit. Before adopting the target, run a passive observation period to measure whether enough five-second delays occur to support a useful experiment.

| Moment | Host records | Purpose |
|---|---|---|
| Admission | Producer, origin, opaque batch and delivery IDs, child count, admission time and deadline | Preserve the full denominator, including failed recording |
| Before scheduling | Queue depth, age, time remaining, fan-out, recent arrival rate, prior completed inspection times, available capacity, incumbent order and eligible positions | Reconstruct the information available to the predictor |
| Selection and dispatch | Model digest, route generation, risk estimate, abstention reason, baseline and proposed order, assigned arm and actual start sequence | Detect stale decisions, ignored recommendations and fallback |
| Consumer observation | First verified receipt time, independent lookup result, attempts, elapsed service time and terminal reason | Measure timely delivery, late recovery and resource cost |
| Follow-up | Recheck time, current evidence digest, contradiction or unavailable status | Revoke confidence and invalidate affected evaluations |

Use the first eligible decision per delivery for the initial learning target. A delivery already past five seconds counts toward service failure but has no opportunity for this intervention. Record it separately. Subsequent sweeps cannot turn the same incident into more training examples.

**Label rules**

* A matching consumer receipt by the objective is timely. A first match after the objective is late, even if recovery eventually succeeds.
* A fully observed deadline with no valid receipt is a miss. A recording failure counts against end-to-end availability even when no scheduling decision took place.
* A missing observation window or discontinuous clock yields an unknown label. Exclude it from supervised fits, report it in coverage and compute pessimistic bounds for promotion.
* A later contradiction appends a correction linked to the original receipt. Withdraw affected serving claims and recompute dependent evaluations. Keep the original result available for historical replay.
* Fit baseline risk on observations made under that baseline. Store the action and assignment probability for experimental traffic. A successful intervention cannot establish what would have happened without it.

No raw prompts, source records, command arguments, exception text or user identifiers are required. Store opaque references and bounded numeric or categorical features. Derive rolling statistics only from events completed before the recorded decision cutoff.

## 5. Autonomous improvement and specialist creation

### 5.1 Discover opportunities

On each closed observation window, group misses by producer, contract version, failure class, queue regime and fan-out. Separate mechanisms the host can affect from faults that require recovery or isolation. A corrupt log, for example, has no scheduling remedy.

Rank eligible groups by estimated avoidable delay per day, evidence quality and measured operating cost. Estimate avoidable delay using the best legal order on historical queue traces as an optimistic ceiling. A small ceiling ends the experiment early. A large ceiling justifies testing, with no promotion credit.

Initial discovery defaults require at least 30 observed misses in 20 independently grouped workload episodes across three time windows. Merge overlapping groups, enforce one active experiment per shared queue and apply a cooldown to repeated proposals. Rare integrity failures continue to trigger the existing deterministic response immediately.

### 5.2 Choose the cheapest adequate solution

Evaluate the following candidates in order under identical features, eligible work and compute accounting.

1. Keep the actual deployed scheduler, including its existing learned cost order where enabled.
2. Try fixed alternatives such as earliest deadline first and shortest predicted inspection first.
3. Recalibrate a compatible existing specialist or reuse a broader predictor.
4. Fit a new specialist only when earlier alternatives leave a repeatable, addressable deficit.

If a deterministic rule wins, deploy that rule through the same automated qualification path and record why no new model was created. If two existing specialists serve equivalent cohorts, compare them on both cohorts before consolidating.

### 5.3 Create the microbrain

The factory selects a registered template and derives a scope from the discovered cohort. Start with a smoothed frequency table and regularized logistic regression. Permit a shallow decision tree only when the linear model leaves a reproducible interaction. All templates must support deterministic, bounded inference and explicit abstention.

Each artifact contains a feature schema, numeric weights or bounded tree nodes, normalization parameters, calibration data, applicability limits, parent revision, training snapshot digest, host compatibility range, inference budget and expiry. Its identity covers all of those fields. Validate dimensions, finite numbers, value ranges and maximum serialized size before loading.

An illustrative specialist could be `rsi.confirmation_delay.v1`. Its target is late confirmation under a specific baseline revision. Its output is a calibrated probability or abstention. A separate host strategy uses that probability to compare eligible orders. The artifact has no direct access to the queue.

### 5.4 Decide whether to intervene

The host considers the baseline and a small set of legal alternatives. Start with a single adjacent exchange. Use estimated service times and remaining deadline slack to reject moves that would endanger another job. Apply the learned choice only in a qualified workload region, with sufficient lead time and a valid generation. A high estimated failure probability alone cannot establish that an exchange will help.

**Worked example.** Two non-urgent RSI jobs have equal priority. Job A has 4 seconds left until the service objective and is expected to take 1.2 seconds. Job B has 0.9 seconds left and is expected to take 0.2 seconds. With A first, B would finish after 1.4 seconds. With B first, both are expected to finish within their objectives. Earliest deadline first already solves this case. The factory should retain that simple solution unless a specialist improves results on harder held-out episodes.

## 6. Proving prevention and selecting a release

The evaluation unit is a **queue episode**. Start at an empty-to-busy transition and close when all affected work drains. Include every producer competing for the same worker. If the queue never drains, use predeclared time blocks with a washout period and an explicit carry-over check. If interference cannot be bounded, continue shadow observation.

Group duplicate deliveries, correlated batches and variants of the same injected incident into a single evidence unit. Split chronologically into discovery, fitting, calibration and untouched evaluation windows. An episode may belong to one split only. Freeze the winner and reference policy before opening the final holdout. A failed candidate needs a new, later holdout.

| Stage | Machine decision | Failure or insufficient evidence |
|---|---|---|
| Replay | Reproduce baseline order and costs, compare legal alternatives on the same arrival traces, inject stale routes and unavailable readers | Reject illegal plans, flag simulation uncertainty, retain incumbent |
| Shadow | Predict before dispatch and measure calibration, missed opportunities, abstention, overhead and agreement with actual host execution | Recalibrate on a fresh window or close the trial |
| Canary | Apply one bounded intervention and independently confirm actual order, consumer results and follow-up | Immediately restore the incumbent on any mismatch |
| Controlled field trial | Randomly assign eligible queue episodes to frozen incumbent or challenger. Keep assignment fixed through drain and include fallback episodes in their assigned arm | Stop for integrity failures or predefined harm. Expire inconclusive trials |
| Serving | Select the qualified strategy for its exact scope, periodically audit and compare against a reserved baseline sample | Roll back on drift, expiry, incompatible build or revoked evidence |

### Initial decision policy

The following are proposed pilot settings, subject to passive baseline measurement before the first experiment. The evaluator freezes the selected values in the manifest.

* **Primary outcome** is the fraction of all admitted live deliveries in assigned episodes that miss the five-second objective. Include displaced jobs and report each producer separately. Track source-ready-to-receipt latency as a guard against moving delays upstream.
* **Forecast quality** uses Brier score against a base-rate predictor, calibration by risk band, coverage and lead time. A well-calibrated predictor can still fail the intervention trial.
* **Useful improvement** requires at least a 10% relative reduction and a 0.5 percentage point absolute reduction in the primary miss rate. Require a positive one-sided 95% lower confidence bound on the absolute improvement using a prespecified episode-level resampling procedure. A zero baseline miss rate closes the prevention experiment as unnecessary.
* **Minimum evidence** starts at 100 independent episodes per arm spanning at least 24 hours. Precompute the required sample from baseline variance and the minimum effect. Use the larger requirement. Check benefit once at the fixed endpoint. Reserve early stopping for harm.
* **Guardrails** require zero unauthorized writes, duplicate effects, false confirmations or skipped mandatory work, no increase in hard deadline misses, and at most 5% regression in per-producer p95 latency or total compute per completed delivery. Unknown outcomes must still pass under the pessimistic assignment that counts challenger unknowns as misses and incumbent unknowns as successes.
* **Search control** limits candidate families and experiments per scope. Use a fresh holdout for each release decision, allocate a fixed statistical error budget across repeated trials and record every rejected attempt. Synthetic and replay results receive zero live credit.

If the workload cannot support the chosen effect size or evaluation horizon, the automatic result is `insufficient_evidence`. The current route continues. A later independent cohort may start another trial within the scope's budget.

## 7. Runtime integration and continuous operation

### Proposed code boundaries

| Module under `aetheris_microbrains/autonomy/` | Responsibility |
|---|---|
| `observations.py` | Capture pre-action snapshots, join receipts, close episodes and append corrections |
| `opportunities.py` | Detect recurring preventable failures, estimate value, deduplicate proposals and enforce cooldowns |
| `factory.py` | Fit bounded candidates, calibrate, validate and serialize artifacts |
| `prevention.py` | Run bounded inference, generate legal alternatives and abstain on uncertainty |
| `experiments.py` | Freeze manifests, partition cohorts, assign episodes, score outcomes and issue decisions |
| `specialists.py` | Maintain lineage, immutable artifacts, generation checks, activation, rollback and retirement |
| `supervisor_v4.py` | Coordinate v3 work, audits, learning budgets, expiry and restart recovery |

Keep fitting dependencies in the learning worker. The runtime can evaluate tables, numeric coefficients and shallow trees with the standard library. Reuse the current registry transaction helper, canonical encoding, outbox, runtime paths and model comparison conventions.

### Durable state and crash behavior

Add tables to the private autonomy ledger. Keep model payloads in immutable, content-addressed files.

| Record | Identity and invariant |
|---|---|
| `v4_episodes` and `v4_decisions` | Queue, episode, decision ordinal and generation. Persist assignment and intended order before dispatch |
| `v4_outcomes` | Decision, delivery, observation type and sequence. A correction supersedes an earlier observation without deleting it |
| `v4_opportunities` | Scope, mechanism and window. Duplicate notifications cannot replenish the search budget |
| `v4_experiments` and `v4_members` | Immutable manifest and episode assignment. Enforce split membership and cutoff at insertion |
| `v4_artifacts` | Content digest, parent, compatibility, training lineage, status and resource accounting |
| `v4_routes` | Scope, generation, incumbent, challenger, fallback, expiry and compatible v3 campaign |

Stage and verify artifact bytes before a conditional route transaction. Commit route, generation and publication event together. A worker acknowledges the loaded digest and actual dispatch order. A lost acknowledgment triggers read-back. Recovery never repeats a delivery to measure a candidate. If the loaded revision is unavailable, the host uses the established scheduler and records fallback against the assigned arm.

Keep the learning lifecycle independent of v3 repair qualification. A v4 route cannot extend a v3 write lease, reopen a retired campaign or override an isolated destination. Expiry or a conflicting observation invalidates dependent experiments. If a v3 campaign closes before the necessary evidence arrives, the specialist stays inactive. Compatibility checks must precede every activation.

For the pilot, permit live experiments only during v3's expanded stage. Its seven-day maximum bounds the entire live experiment and serving period. Prepare replay and shadow results ahead of expansion. Reserve up to one hour for a v4 canary, up to 72 hours for the controlled trial and a further 24 hours for follow-up. Start only if the forecast sample volume and remaining authority cover the frozen plan. Cancel on an intervening v3 generation change. The earlier 60-second v3 repair canary has its own purpose and earns no specialist trial credit.

### Automatic budgets and retirement

Start with one fitting job per host, a maximum of four candidates per opportunity, one active experiment per shared worker, a 256 KiB artifact limit and a 2 ms inference allowance per scheduling decision. Measure all costs on the host. Suspend learning under queue pressure. An inference timeout immediately selects the baseline.

Keep the active and previous known-good revisions pinned. Retire a specialist when its benefit disappears, coverage collapses, its input contract changes, or the host can replace it with a cheaper equivalent. Reclaim unreferenced artifacts after the last open evaluation and rollback window. Preserve compact identity, decision and correction records for reproducibility.

## 8. Implementation sequence and acceptance

| Milestone | Executable exit criterion |
|---|---|
| 1. Observe | Reproduce pre-action features and every admitted outcome after restart. A future receipt cannot change an earlier feature vector |
| 2. Predict | Compare delay forecasts with the base rate on a later window. Demonstrate abstention on missing features, unsupported producers and distribution shift |
| 3. Create | A disposable workload with an interaction creates a specialist. A second workload solved by a fixed rule produces no unnecessary model |
| 4. Prevent | Reject a candidate that helps selected jobs by delaying others. A useful candidate reaches a real disposable consumer through the permitted scheduler |
| 5. Recover | Inject a crash before activation, stale generation, failed acknowledgment, clock jump, corrupt artifact and late contradiction. Each yields a bounded fallback or verified continuation |
| 6. Operate | Run unattended through qualification, deployment, drift, rollback, retirement and a new independent experiment. Publish the evidence and costs for each decision |

Proposed machine-facing entry points include `aetheris autonomy supervisor-v4`, `autonomy opportunities --json`, `autonomy specialists --json` and `autonomy replay-decision --id ID --offline`. The supervisor performs the whole lifecycle. The other interfaces provide observation and reproduction.

**First release criterion.** On a disposable workload, Microbrains must discover the repeated delay, compare the simple alternatives, create a specialist only where justified, demonstrate the net effect across the queue, and automatically withdraw the specialist after a controlled regression. Field deployment then depends on an independently measured live benefit under the frozen policy.

## 9. Extending the same learning cycle

After the scheduling pilot, register each additional target with its own observation source, bounded intervention and independent success test. The factory can then discover narrower cohorts and produce new specialists automatically within each contract.

| Future specialist | Early signal | Permitted intervention | Measure of benefit |
|---|---|---|---|
| Consumer availability | Rising lookup latency and transient read failures | Choose the timing of the existing single reader retry within its deadline | More verified acknowledgments within budget, with equal or lower read volume |
| Intake pressure | Arrival rate exceeds measured completion capacity | Adjust the next bounded intake batch within host limits | Lower source-ready-to-receipt latency including time spent waiting in the inbox |
| Drift detection | Forecast calibration deteriorates for one producer or workload regime | Shorten the affected specialist's serving window and start a fresh shadow comparison | Fewer failures before fallback, with bounded unnecessary withdrawals |

These extensions share the evidence ledger and lifecycle. Each must earn its own serving decision. Success in queue ordering conveys no authority over intake or delivery retries.
