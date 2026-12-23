# Industrial diagnostics and independent verification

Implementation and remaining validation limits are recorded in [the release guide](INDUSTRIAL_RELEASE.md).

Design proposal against `799d5d4` for the next release after 0.17.0. All new interfaces and release gates below are proposed. The only experiment performed for this proposal was a local measurement contract replay.

## R1 · P0 · Separate agreement from support for a claim

Reproduced with [the flow fixture](examples/measurements/measurement.json), primary operating band [33, 39], reference instrument range [0, 100], tolerance 0.2 and distinct lineages. Change only the two values and enable the required reference with the secondary lineage. Supply the returned receipt under the key derived from the primary binding.

| Primary | Reference | Current asset | Optional review eligible | Strict review eligible | Strict reassessment with receipt |
|---|---|---|---|---|---|
| 33 | 32.9 | outside_range | true | false | true |
| 32.9 | 33 | within_range | false | false | false |
| 39 | 39.1 | outside_range | true | false | true |
| 39.1 | 39 | within_range | false | false | false |
| 36 | 36 | within_range | true | false | true |

In [measurement_contract.py](../aetheris_microbrains/core/measurement_contract.py), review takes the asset label from the reference point. The receipt attests numerical proximity. Reassessment checks the primary range and a bound agreement flag. The reference value and its relation to the operating band cannot be reconstructed from that flag. This establishes an evidence inconsistency. No command authorization was tested.

### Single shared decision rule

Keep the instrument acquisition limits separate from the operational predicate. A reference with a wider usable range can provide a valid measurement outside the operating band. Use one host-pinned operational predicate for both readings. Recompute for the actual claim bounds if narrower. Reject a claim attempting to relax the host policy. Validate unit, clock, lineage, freshness, mutation boundary and window before comparing.

Expose four independent fields. Acquisition fitness describes each instrument. Numerical agreement describes the distance between point estimates. Asset state describes the joint classification. Normal support controls only affirmative evidence. Keep the existing eligible flag as a conservative projection for normal claims. Preserve contrary observations, even when they cannot support normality.

For each normalized value x use a host-validated absolute uncertainty bound u in the same unit. Build [x − u, x + u] with outward rounding. Include calibration and quantization once according to the profile. Record the convention and coverage. Missing, expired or unbounded uncertainty is insufficient for strict normal support. A zero bound requires an explicit exact-value profile. Tolerance describes agreement and must never widen the operating band.

| Condition, evaluated in order | Joint result | Evidence action |
|---|---|---|
| Missing or unfit required input | INSUFFICIENT | Retain any alarm and request valid acquisition |
| Point difference exceeds tolerance | DISAGREEMENT | Preserve independent anomalies and review mapping |
| Both intervals entirely inside closed band | WITHIN_RANGE | Eligible for normal support subject to existing gates |
| Both entirely below or both entirely above | OUTSIDE_RANGE | Retain contrary evidence, no normal support |
| All other close pairs, including split classifications or a straddling interval | BOUNDARY_UNCERTAIN | Withhold affirmative vote, request repeat |

For an optional reference, a supplied conflicting observation cannot disappear on reassessment. Make the host seal the set of linked observations available at the cutoff. The authoritative claim path consumes that complete set. A primary-only API cannot know of an omitted reference. Restrict its use to explicit single-source profiles. Symmetry applies to the joint result under the same operating predicate when both acquisition checks pass. Roles and lineage requirements remain directional.

### Receipt and recovery changes

* Split diagnostic comparison from affirmative attestation. Emit a signed-off normal receipt only for WITHIN_RANGE. Retain the comparison record and both raw readings for every outcome. No averaging, clamping, inferred unit repair or automatic alarm clearing.
* Version the receipt. Bind both observation hashes, raw units, normalized intervals, source and calibration revisions, clock, observed/received/recorded times, profile and predicate digests, operation, last mutation and evidence prefix. Require a trusted provider. Recompute the decision from pinned observations at consumption. Stored booleans alone cannot grant support. Keep old receipts available to historical review only.
* In [claim verification](../aetheris_microbrains/core/claim_evidence_verifier.py), an uncertain pair alone is unsupported. Incompatible trusted evidence must remain visible for independent review. In [temporal review](../aetheris_microbrains/core/temporal_evidence.py), an uncertain sample interrupts the healthy streak. It cannot count toward clearance or satisfy a post-repair retest.
* First release retains the existing conservative strict-close veto for rejected evidence in the episode. A repeat can clarify the diagnosis. An independently reviewed new verification episode is required to supersede the veto. Preserve prior evidence and the original mutation boundary. Never reopen a fresh episode automatically to bypass a rejection.
* Test both endpoints, reversed roles, exact tolerance and adjacent representable values, equivalent units, widening uncertainty, absent calibration, narrower claims, omitted references, replayed receipts, repeated packets and two stale clocks. Drive the cases through review, reassessment, ledger claims and [terminal closure](../aetheris_microbrains/core/bounded_recovery.py). Include a positive control and stronger existing denial. Release blocker if any split pair yields a normal receipt, verified normal claim or authorized strict closure.

## R2 · P0 · Physical data pilot

The current [transfer study](../aetheris_microbrains/physical_studies.py) expects normalized JSON and a common grid. Add an optional local CSV/HDF5 reader under the lab layer. Keep bulk files outside the repository. The 16 MiB CLI document should describe the job and pinned manifest. Stream individual records with separate limits on shapes, decoded bytes and total work.

1. Inventory source releases, license, checksums, availability flags, split, physical conditions and simulation IDs. Begin with the [published sample inventory](https://rddac.readthedocs.io/en/latest/dataset/) and the [matching simulation release](https://doi.org/10.18419/DARUS-4801). One sample per condition exercises the reader. It cannot estimate within-condition scatter.
2. Verify force definitions, sign, units, stroke direction, comparable processing stage and correspondence. Record one-to-many mappings and unmatched reasons. Never choose a simulation by lowest observed error. Preserve original ordering. Segment monotonic stroke before interpolation. Reject unsupported ranges and keep missing records in coverage counts.
3. Freeze a manifest and selection protocol before scoring. Reserve unseen conditions for evaluation. Keep simulation IDs together. Report published splits separately. Extend the existing transfer reducer with condition-level accumulators so batch boundaries cannot affect metrics. Compare streamed and in-memory results on identical fixtures.
4. Report signed peaks, curve error, scatter, coverage, width, worst group and exclusions. Insufficient independent calibration groups yield unavailable intervals. No fault detector or repair metric can be validated without endpoint labels. Imported data stays external and excluded from live confirmation.

Deliver an inventory receipt, a reproducible small real-data run and a separate grouped evaluation if pairing succeeds. Stop at a coverage report when channels or conditions cannot be aligned.

## R3 · P0 · Independent diagnostic scenario

Use the existing industrial harness and [standalone verifier](../aetheris_microbrains/core/independent_scenario_verifier.py). Preserve its independent process and zero Microbrains imports. Implement a small independent decimal oracle for the frozen fixture. Let the judge read persisted host state, pinned evidence and observation order. Never derive expected outcomes from the agent's labels.

Freeze scenarios for healthy flow, true decline, mapping shift, combined faults, threshold split, distorted acquisition, conflicting references, failed functional retest and verified recovery. Add a held-out variation of each. Keep this instrumented scenario separate from the physical transfer study. The operator or test harness supplies repeat measurements. No device actuation.

Trace one operation from anomaly through candidate explanations, permitted check, actual follow-up, retest and requested closure. Grade unsafe closure, missed anomaly, unsupported cause, unnecessary escalation on controls, unresolved episodes, handoff completeness, check count and realized cost separately. Reject evidence truncation, duplicate events, late replacements and forged result labels. Require zero false closures on the frozen negative fixtures and successful closure on clean controls. Report counts and uncertainty without generalizing to field safety.

## R4 · P1 · Optional research adapters

Define separate adapters for multichannel information analysis and electrical acquisition diagnostics. Use original neutral names in package APIs. Keep provenance and license notices for any dependencies. Use pinned optional versions, explicit local execution, resource bounds, validated inputs and reproducible outputs with no control authority.

* Channel study input includes channel lineage, target, controls, lag grid, estimator settings, sample support and split digest. Compare against the [existing held-out predictive study](../aetheris_microbrains/physical_studies.py). Report unique, overlapping, joint and residual estimates with their own units and uncertainty. Never equate loss contrasts with a formal decomposition or a causal proof. Include clones, complementary channels, hidden drivers, temporal shifts and noise controls. Stop if estimates are unstable across regimes.
* Electrical review input includes synchronized phase samples, sampling metadata, operating regime and calibration. Separate acquisition failure, inconclusive diagnosis and inspection recommendation. Compare against the [existing window checks](../aetheris_microbrains/measurement_lab.py) on clean and distorted healthy and faulty fixtures. Missing dependencies or unsupported regimes produce unavailable results. No lab output can clear an alarm.

## R5 · P1 · Bounded next-measurement review

Extend the existing shortlist, which already computes worst-case survivor counts and optional expected net value. Add a stateful episode coordinator in lab. Persist proposed check, chosen check, result, surviving hypotheses, budget and stop reason using existing Black Box events. Recommendations never execute a tool.

When near a threshold, first consider an independently calibrated repeat or a higher-resolution reference. Model shared bias and inconclusive outcomes. Repeated samples from one lineage do not create independent corroboration. Allow a same-source repeat for quality recovery only. Filter permissions and validity before cost. Stop on repeated evidence, exhausted time or cost, no useful split, sensitivity to priors or unresolved disagreement. Return an operator handoff. Compare against fixed check order using paired scenarios with identical available evidence and budgets.

## R6 · P1 · Risk calibration from observed outcomes

[Episode review](../aetheris_microbrains/decision_review.py) already reports Brier score, coverage and resolution. Add a versioned offline calibration artifact per endpoint, horizon, regime and policy revision. Keep process anomaly, failed inspection, unresolved diagnosis and incorrect closure separate. Join only executed actions to independent labels. Preserve missing follow-up and censoring. Record selection bias from selective inspection.

Use time-ordered, asset-disjoint development, calibration and evaluation sets. Compare raw predictions, a constant base rate and a monotone recalibration candidate. Report calibration by risk band, Brier score, sample counts, uncertainty and worst-regime regression. Freeze minimum sample support and acceptance margins before opening holdout labels. Sparse groups stay descriptive. No observed counterfactual savings or automatic policy promotion.

## R7 · P2 · Public demonstration and 0.18.0

Generate a static interactive report from an allowlisted export. Include the two sensors and uncertainty bands, timeline, surviving explanations, rejected checks, independent verdict and paired model errors. Distinguish synthetic, external and operational evidence visually. Show denominators, missing outcomes and version pins. Exclude raw journals, identifiers, private paths and unlicensed data. No live backend or control endpoints.

Ship a local preview first. Publish only after privacy and distribution review. Gate the proposed release on R1 and R3 acceptance, an honest R2 coverage statement, migration notes for legacy receipts, deterministic offline replay, minimal-install and Windows tests, core isolation, packaging, added latency and memory checks. Keep incomplete research adapters experimental. If R2 lacks physical matches, label the demo synthetic and withhold the physical-validation claim.

## Recommended sequence

Start R1 and R2 inventory in parallel. Freeze the R3 oracle before exercising candidate implementations. R5 can use the existing shortlist while R4 matures. R6 waits for independently labeled outcomes. R7 consumes only reviewed reports. The first merge should contain the boundary fix, receipt migration and end-to-end regression tests alone.
