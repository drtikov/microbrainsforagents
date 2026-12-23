# Measurement evidence and diagnostic limits

Design baseline at `e1c2433`. See [the implementation guide](MEASUREMENT_REVIEW.md) for available interfaces, examples and validation limits. External studies and hardware qualification remain separate from fixture tests.

## Decision to make

Before a reading supports a claim, establish what it measures, whether the acquisition supports that particular claim, and which alternatives remain possible. Keep the condition of the asset separate from the condition of the instrument. A rejected measurement can leave an alarm unresolved. It must never clear it.

The smallest useful release covers a pump flow discrepancy and a robot joint trace. It answers three operator questions. Which conclusions survive the discrepancy? What remains uncertain? Which permitted observation could change that answer?

## Existing boundaries

| Existing code | Reuse | Extension |
|---|---|---|
| [Time and closure](../aetheris_microbrains/core/temporal_evidence.py) | Explicit mode, receipt, append time, mutation boundary and pinned head | Bind each supporting window to the same cutoff and profile revision |
| [Claims](../aetheris_microbrains/core/claim_evidence_verifier.py) | Predicate, evidence citations, contradiction handling | Check fitness before counting a vote. Preserve rejected and conflicting citations |
| [Recovery](../aetheris_microbrains/core/bounded_recovery.py) | Strict profile and independent retest | Require configured measurement checks on both normal samples and functional retests |
| [Episode review](../aetheris_microbrains/decision_review.py) | Pinned Black Box snapshots, execution and follow-up | Explain a withheld conclusion and record whether a requested check resolved it |
| [Simulation gap](../aetheris_microbrains/world/sim2real.py) | Episode prediction errors, uncertainty and per-dimension metrics | Add paired physical observables and repeat-aware aggregation alongside rollout metrics |
| [Decision costs](../aetheris_microbrains/core/decision_economics.py) | Compare eligible options in one unit | Price only host-approved observations with stated uncertainty and costs |
| [Code impact graph](../aetheris_microbrains/core/causal_world_model.py) | Reuse the practice of recording assumptions and interventions | Leave the AST and repository risk graph unchanged. Physical hypotheses have their own evidence model |

## Architecture

```mermaid
flowchart TD
    H[Trusted host profile and clock] --> G[Bounded measurement checks]
    O[Original readings and provenance] --> G
    G --> C[Claim review and strict closure]
    C --> P[Existing deterministic policy]
    O --> B[Verified offline snapshot]
    B --> F[Window and channel studies]
    B --> S[Simulation and physical comparison]
    F --> A[Competing explanations]
    S --> A
    A --> R[Permitted follow-up options]
    R --> E[Operator episode report]
    C --> E
```

Only the bounded checks run in stdlib core. Put scalar contracts in one proposed `core/measurement_contract.py`. Extend existing claim and closure entry points. Keep window statistics, inference and file formats under optional `world/` modules. Use explicit offline jobs producing immutable artifacts. No daemon, live solver, new database or synchronous file read in the controller. An offline result may request review. It cannot grant an action, certify a diagnosis or substitute for live measurements.

### Contracts

Use the existing observation and chain envelope. Add a versioned measurement object and a host-owned profile. A minimal illustrative input follows.

```json
{
  "measurement_version": 1,
  "channel": "outlet.flow",
  "quantity": "volume_rate",
  "value": 10.0,
  "unit": "m3/h",
  "source_revision": "gateway-7",
  "lineage": "transducer-4",
  "calibration_revision": "cal-2",
  "window_ref": "window-41"
}
```

* The outer envelope supplies asset, operation, revision, acquisition and receipt times, clock, mode and ledger citation. Derive recording time from the ledger. Preserve run-level external provenance. Never infer live status for a strict measurement.
* The host pins permitted quantity, unit, frame, axis, polarity, timebase, calibration validity, acquisition profile, source lineage and allowed transformations per predicate. A payload cannot select a weaker profile.
* A window receipt binds sample digest, channel set, sample interval, acquisition end, latest availability, algorithm version, profile digest and missingness. Both the samples and receipt must have been available by the claim cutoff. Accept receipts only through a trusted host verifier. A hash alone does not establish provenance.
* Return separate fields for measurement eligibility, supported predicates, asset finding, remaining explanations, blocked reasons, supporting and contradicting hashes, next review and authority=false. Persist references in existing events. Never rewrite a historical reading.
* Legacy claims stay readable. Strict requirements are opt-in per predicate. Absence, malformed values, unavailable dependencies or stale receipts withhold the affected conclusion. Preserve stronger existing policy outcomes. Independent safety alarms remain visible even when diagnosis is withheld.

## M1 — Quantity contracts and silent scale changes

**First PR.** Start with a closed registry for volume rate, angle, angular rate, length, duration, mass, force and torque. Represent quantity kind separately from dimensions so equal dimensions cannot conflate torque and energy. Require frame and axis for vector quantities. Permit only declared, versioned transformations. Check finite values, shape, overflow, calibration interval and declared precision. Keep raw and normalized values side by side. Avoid inferring units from magnitude.

If labels conflict with a known configuration epoch, independently calibrated reference or conservation relation, retain both the literal and alternative interpretations. A scale ratio alone only opens a hypothesis. Account for uncertainty, time alignment and shared upstream transformations. Two displays driven by the same converter count as one source.

| Fixture | Independent evidence | Required behavior |
|---|---|---|
| Stable flow, correct label | Reference agrees | Permit the relevant measurement vote |
| Stable flow, stale label | Reference and configuration support alternate scale | Flag mapping, require confirmation, preserve raw value |
| Real flow decline | Independent decline, unchanged mapping | Preserve process anomaly |
| Decline plus stale label | Corrected candidate still below expected flow | Keep both findings open |
| Ratio alone or conflicting clocks | No independent discriminator | Withhold attribution and request a reference |

Use a controlled fixture with baseline 36 m³/h, reported 10 after a silent change to L/s, then 8 under concurrent degradation. The alternative values are 36 and 28.8 m³/h. Neither inferred conversion may automatically close a work order. Add negative cases for degrees, milliseconds, torque, stale calibration and a copied reference. Stop if any mixed-fault case is silently normalized to healthy.

## M2 — Fitness for a specific measurement task

**Second PR.** Define separate profiles for a scalar range, a sustained trend, a transient peak and a frequency feature. One acquisition may satisfy the first and fail the fourth. Reuse temporal availability before evaluating quality. A failed quality check cannot be bypassed by attaching a successful boolean retest.

* Core checks bounded metadata, required fields, instrument limits, saturation indicators, window coverage and the trusted receipt. Profiles define limits and units. Do not select universal thresholds.
* The offline extractor measures missing and duplicate samples, longest gap, interval jitter, clipping fraction, resolution and effective duration. Estimate clock drift only with a reference clock. Distinguish quantized timestamps from jitter. Estimate noise or leakage only with a declared band, acquisition model and window method. Otherwise report unavailable.
* Reject extrapolation beyond validated sample rate or operating range. Report whether resampling occurred. Interpolation never restores missing evidence for a peak. Exclude overlapping pre-mutation windows from post-repair checks.
* Test clean and distorted inputs independently crossed with healthy and abnormal traces. Include clipped peaks, reordered packets, repeated IDs, mismatched clocks and a low-rate trace adequate for a mean but inadequate for frequency analysis. Measure false reassurance, false abstention, usable coverage and latency separately.

**Release gate.** Both M1 and M2 must pass with the lab absent. Strict close must withhold on missing evidence even if the caller omits all optional fields. Prior behavior remains covered with the profile disabled.

## M3 — Distinguish detection from attribution

**Third PR.** Represent each hypothesis as a versioned table of predicted ranges by observable and regime, with model discrepancy and instrument uncertainty. Keep a healthy reference, sensor error, process change, combined faults and an explicit outside-model outcome. Check evidence integrity first. Compare only eligible observations on the same asset, clock, regime and revision.

| Result | Meaning | Next action |
|---|---|---|
| Effect supported | Evidence supports the common symptom | Report symptom independently |
| Missing evidence | A required channel or valid window is absent | Request reacquisition |
| Multiple candidates | Several explanations fit this observation | Show the surviving set |
| Indistinguishable in scope | All permitted observables have equivalent predictions under the declared resolution and model | Withhold component attribution and state the scope |
| Conflicting records | Trusted observations disagree beyond tolerance | Independent review |
| Outside model | No listed explanation fits credible measurements | Review model coverage |

One surviving explanation is conditional on model completeness. Overlapping ranges in one trial do not prove structural non-identifiability. Require an explicit equivalence check over the declared operating envelope before reporting indistinguishability. Otherwise retain multiple candidates. A cause requires separate intervention evidence.

First robotics fixture uses the [existing replay pilot](DECISION_REVIEW_PILOT.json). Compare a trace exposing only final effort with one also exposing admission, dwell and filter inputs. The 13 open ticks per backend are evaluation cases. Preserve unknown stages and require controlled replay before changing any explanation. Avoid using the diagnostic labels themselves as input features.

## M4 — External transfer study

**Start metadata work alongside M1.** Build a read-only local adapter in the optional world layer. Preserve external provenance and dataset terms. Record release IDs, licenses, checksums, schema, split, process group, repetition, availability flags, units and pairing rule. Keep attribution in a separate data manifest when material is imported. No dataset redistribution in the code package.

1. Inventory metadata before downloading bulk archives. Verify the matched simulation subset, comparable channels and mapping cardinality. A parameter match can be one-to-many. Never pair by row position or choose the closest observed output.
2. Begin with matched force versus stroke if both releases support it. Freeze the common stroke interval, interpolation, sign convention, support mask and summary measures before evaluation. If unsupported, publish a coverage report and stop. Defer registered surface comparisons until an independent alignment check is available.
3. Keep the published split for comparability and a second grouped transfer split for unseen process conditions. Never distribute repetitions of the same condition across the grouped split. Keep shared simulation IDs together. Fit preprocessing and uncertainty calibration on development groups only. Freeze an external evaluation manifest and protocol before inspecting outcomes.
4. Compare uncorrected simulation, a simple development-only offset and a calibrated interval. Separate within-condition scatter from systematic simulation bias. Report signed peak error, curve MAE in physical units, interval coverage and width, rejection rate, missingness and worst-condition error. Weight conditions equally for the primary estimate. Show all condition scores and sensitivity to leaving one group out.
5. Distinguish observed experimental variation from simulated alternatives. Count independent conditions, not files, when estimating uncertainty. With too few independent groups publish descriptive results. Keep external records out of operational confirmation trials, trusted recovery and policy promotion.

No diagnosis accuracy, repair success or remaining-life claims follow from a process comparison without appropriate labels. False-alarm estimates require a defensible normal reference. Synthetic corruptions are a separate engineering test.

## M5 — Incremental predictive value of channels

**Research priority.** Use an original held-out prediction study instead of importing a decomposition implementation. Condition every model on target history, operating point and known control commands. Freeze the forecast horizon, lag grid, scoring rule, channel groups and estimator family. Separate episodes and purge overlapping windows across splits. Include a time-shift control and an independent noise channel.

Let L(S) be held-out loss with the fixed baseline plus channel set S. For a discrete endpoint use log loss in bits per prediction. Use calibrated probability floors selected before testing. For continuous signals use a suitable scoring rule and report its units.

* Increment beyond other channels equals L(all except i) minus L(all).
* A pair improves on its stronger member by min(L(i), L(j)) minus L(i,j).
* Interaction contrast equals L(i) + L(j) minus L(empty) minus L(i,j). Positive values suggest a joint advantage, negative values suggest overlap. Validate substitution by removing each channel and both together.
* Remaining loss L(all) includes noise, hidden variables and estimator error. It is not a percentage of unexplained physical causality. Preserve negative gains. These diagnostics do not sum to a unique information partition.

Begin with preselected pairs. Use equal training budgets and paired group-level uncertainty. Check independent signals, cloned channels, complementary binary inputs, shared-driver confounding, delayed response and missing drivers. Reject a result that survives a deliberately leaked future feature without triggering a timestamp error. Stop expansion if results reverse across held-out regimes or do not beat simple single-channel controls. Never remove a redundant safety sensor on this basis.

## M6 — Recommend the next observation

**Can run after M3 without waiting for M5.** The host supplies a read-only catalog with permissions, acquisition requirements, latency, costs, lineage and expected outcomes for each hypothesis. Exclude prohibited, unavailable and intervention-requiring checks before scoring. Include abstention and independent review as explicit outcomes.

Without credible priors, minimize the largest surviving candidate set across plausible measurement outcomes, including an inconclusive reading. Report ties. With calibrated probabilities, compare expected reduction in decision loss against incremental cost in one unit. Include acquisition failure, delay and staff time exactly once. Disclose assumptions and sensitivity. If rankings reverse across credible priors, defer.

For the flow example, another gateway display adds no independence. A separate reference can separate scale and process explanations. If a valid reference is unavailable, state that limitation. Never issue tool calls or change equipment. Record recommendation, actual operator choice and later result through episode review. Measure resolved cases per completed check, follow-up coverage and actual cost. Do not claim savings on unexecuted alternatives.

## M7 — External structural evidence

**Conditional adapter only.** Accept offline results through a versioned manifest with solver revision, geometry and material digests, boundary conditions, mesh resolution, load history, coordinate frame, convergence flags, uncertainty and applicable range. Separate observed surface strain, reconstructed internal state and projected damage. Reject incompatible frames, unverified solver output, nonconvergence and out-of-range loads. Never load arbitrary executables from a manifest.

Start with two distinct internal states producing similar surface measurements. Require the system to preserve ambiguity and recommend an independent inspection when available. Compare against a simple strain threshold. Enable research use only after mesh sensitivity and held-out reference checks. No solver dependency belongs in core.

## M8 — Degradation forecasts

**Blocked on longitudinal evidence.** Require repeated observations tied to a component, loading history, intervention boundaries and independently established endpoints. Track right-censored histories and distinguish replacement from failure. Split by asset and time. A cross-sectional process dataset cannot meet this gate.

Start with persistence and a trend baseline. Compare horizon-specific risk, calibration, interval width, warning lead, missed events and false inspections per operating time. Report insufficient follow-up explicitly. Require a predeclared useful improvement without worse missed events on independent assets before proposing operator review. No automatic maintenance or continued-operation permission.

## Delivery and verification

| Order | Output | Stop condition |
|---|---|---|
| PR 1 | M1 quantity checks and mixed-fault fixtures | Silent correction or lost anomaly |
| PR 2 | M2 window receipts, predicate fitness and strict closure | Stale or unusable window supports closure |
| PR 3 | M3 explanation sets and M6 deterministic observation shortlist | Unsupported attribution or prohibited proposal |
| PR 4 | M4 inventory, optional importer and grouped comparison | Invalid pairing, unsupported channels or split leakage |
| PR 5 | M5 predictive study and optional M6 probabilistic ranking | Negative controls fail or unstable gains |
| PR 6 | M7 structural result reader | Missing provenance or no validation reference |
| Later | M8 longitudinal evaluation | No independent endpoints or insufficient follow-up |

Extend `decision-review` with proposed `measurement` and `alternatives` views. Add offline studies under the existing lab CLI. Keep examples small enough for repository fixtures. Record rejected inputs and explicit reasons. Test deterministic replay against the original pinned prefix after future appends, corrupted receipts, duplicated sources, simultaneous faults and incorrect external provenance.

Run strict core verification, minimal and Windows tests, architecture conformance, packaging classification, dead-module checks and documentation count sync. Measure disabled-path imports and writes, enabled p50/p95/p99 latency, and bounded memory on worst-case windows. Set deployment budgets with the operator before enabling profiles. Do not change runtime defaults during this cycle.
