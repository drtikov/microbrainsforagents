# Microbrains after 0.18.0 · From recorded decisions to verified outcomes

Design proposal against `2d0ce81`. All commands, schema additions and acceptance criteria below are proposed unless identified as existing. Release numbers are planning targets.

## Decision

Build one complete workflow around a question an operator can answer reproducibly. **What did we know when we recommended an inspection, what was actually done, and how much confidence does the subsequent evidence justify?**

Use the existing industrial exercise as the first integration test. Use robot replay and software repair as independent consumers of the same evidence rules. Keep domain-specific scoring separate. Ship the first three changes as a useful maintenance release even if field data never arrives.

| What the repository has | What remains uncertain | Design consequence |
|---|---|---|
| [Paired measurement review](../aetheris_microbrains/core/measurement_contract.py) recomputes affirmative v2 receipts | A missing affirmative receipt alone cannot explain whether corroboration failed or was never attempted | Retain a diagnostic reason alongside each attempt |
| [Decision review](../aetheris_microbrains/decision_review.py) validates snapshot pins and actor roles | A role label alone cannot establish organizational independence | Record separate conclusions about integrity, origin and reviewer separation |
| [Calibration](../aetheris_microbrains/diagnostic_episode.py) requires a unique asset per row, accepts up to 32 runs and scores only sufficiently observed actions | Repeated measurements of a deployed asset cannot enter that protocol as separate rows | Preserve v1 and add a prospective grouped protocol |
| [Archive report](PROCESS_SAMPLE_REPORT.json) covers 18 sampled experiments and 396 candidate simulations | Thickness and friction remain underdetermined | Permit set comparisons and withhold individual error estimates |
| [Controller replay](VERIFICATION_CYCLE.md) explains distinct fallback behaviours | Equivalent inputs, reasons and final efforts are separate questions | Compare each stage and expose unavailable intermediates |

## Architecture and ownership

```mermaid
flowchart LR
    H[Host] --> G[Deterministic gate]
    G --> H
    H --> B[Black Box events]
    J[Outcome reviewer] --> B
    B --> V[Verified snapshot]
    P[Registered protocol] --> E[Offline episode review]
    V --> E
    E --> D[Domain scorers]
    X[External archives] --> A[Coverage analysis]
    A --> R[Operator report]
    D --> R
    E --> R
    R --> O[Human review]
```

The host owns execution. The gate continues to evaluate each new action under current policy. Black Box owns recorded history. Trial registration owns prospective analysis choices. Recall may index permitted summaries as disposable search results. The dashboard reads summaries and has no command endpoint. No new daemon, database, network call or model import on the gate path.

**Unit of analysis.** An episode is a reconstructed view of one decision and its follow-up. Key it by a stable run identity plus decision and operation IDs. Pin every reconstruction to the verified snapshot digest. Keep that digest outside the logical identity so an extended snapshot cannot double-count an earlier decision. Distinct actions under the same operation retain their own execution links. An unresolved join stays unresolved.

**Proposed review record, illustrated with a partial episode**

```json
{
  "schema": "episode_review.v1",
  "authority": false,
  "origin": "operational",
  "snapshot_integrity": "verified",
  "reviewer_separation": "unknown",
  "decision_time_s": 100,
  "execution_time_s": 103,
  "horizon_anchor": "execution",
  "horizon_s": 60,
  "as_of_s": 150,
  "followup": "pending",
  "confirmation_eligible": false,
  "reasons": ["horizon_open", "reviewer_unverified"]
}
```

The internal form also contains logical IDs, policy and estimator revisions, profile and protocol digests, snapshot pin, event citations and clock domain. Strip these identifiers from public examples. Never infer origin or reviewer identity from text in a supplied report. A digest anchors bytes to an expected value supplied by a trusted caller. It cannot establish who observed an outcome.

Keep three times per observation where available. Measurement time says when it happened, availability time says when the decision maker could know it, and recorded time says when the journal accepted it. For prospective features require all necessary timestamps within the decision prefix, on comparable clocks. Later judge evidence belongs only to outcome scoring. If clocks cannot be related, mark the comparison unavailable.

## PR 1 · Make inconclusive results usable · P0

**Reproduced on the baseline.** Open and close a temporary Black Box recorder without decision events, pin its events file, pass the run to `calibrate()`, then call `render(pilot(), calibration=result)`. The valid result has `pinned_events` and `insufficient_support`. [The renderer](../aetheris_microbrains/diagnostic_report.py) indexes `raw` unconditionally and raises `KeyError`. This is a reporting failure. The experiment exercised no control action.

1. Define a small status-specific projection in the existing renderer. Every recognized result displays support by partition, missing count, origin and status. An insufficient result omits the score chart and shows the unmet criteria. Preserve zero as a valid score.
2. Validate scored results for finite values, counts and supported versions. Reject malformed or unknown formats with a structured CLI error before opening the destination. Preserve the existing exclusive-create behaviour.
3. Distinguish a supplied JSON summary from a report recomputed locally against trusted pins. A supplied provenance string may be displayed as declared. Reserve a verified badge for recomputation. Keep external coverage separate from model performance.

**Exit test.** Exercise the empty pinned run above, a single-class evaluation, both scored statuses, malformed counts and an existing destination. The HTML must open offline, expose no paths and never substitute zero for an absent metric. Add regression tests beside [the existing calibration tests](../aetheris_microbrains/tests/test_industrial_diagnostics.py).

## PR 2 · Reconstruct the evidence behind one outcome · P0

Extend `decision_review.decisions()` with a read-only projection for `lab measurements explain`. Reuse snapshot validation, existing role checks and the repository's rules for resumed and external runs. Do not write a second journal or parse JSONL independently. Import optional recorder dependencies only when opening a run.

* Preserve the decision, recommendation, host choice, execution, outcome and original exclusions. Show a host override explicitly. Never score a suggested action as executed.
* Resolve origin from the verified run metadata. Synthetic, external and unknown origins remain inspectable. None can count as operational confirmation. Require host-pinned reviewer identity and distinct evidence lineage for independent confirmation. Without that facility return `unknown`.
* Preserve pending, unexecuted, missing, conflicting, censored and fully observed cases. Assign one primary disposition per decision with an ordered reason list. Put invalid snapshots in a separate run-level rejection count since their denominator is unknown.
* Record the horizon anchor in every protocol. Current calibration checks follow-up against decision time. For a post-execution endpoint in the example above, evaluation starts at 103 and matures at 163. A reading at 161 cannot establish a full 60-second follow-up. Keep v1 decision-relative interpretation for historical replay.

**Exit test.** Replay two runs sharing a decision ID, two heads of one run, a late-arriving measurement, a host override, an external judge-labelled event and a missing outcome. Require stable output under run reordering, exact accounting of accepted decisions and zero eligibility for unverified independence. Verify that changing a supplied pin rejects the run before scoring.

## PR 3 · Preserve disagreement through recovery · P0

Keep `core/measurement_contract.py` as the sole source of interval classification. At the lab boundary retain a review record for each failed or absent corroboration attempt. Include both observation citations when present, converted intervals, effective claim band, profile digests, time bounds, prefix and rejection reasons. Keep affirmative v2 receipts unchanged. An observation of disagreement cannot be consumed as an affirmative receipt.

The current [temporal review](../aetheris_microbrains/core/temporal_evidence.py) conservatively withholds recovery across a review window with rejected measurements. First expose that policy in the timeline and reconcile the displayed transitions with the final verdict. If operators need a later recovery, open a **new explicitly bounded review** after the last disqualifying event. Preserve the old verdict and require fresh, distinct observations under the configured dwell and gap rules. No automatic shortening of the window.

| Scenario | Expected interpretation |
|---|---|
| 33.0 and 32.9, then swapped, band 33–39, tolerance 0.2 | Both orders remain uncertain and request reacquisition |
| 39.0 with a positive interval crossing 39 | No normal confirmation even with equal central values |
| Two numerically equal readings from one lineage | Required independence remains unsatisfied |
| One normal, uncertain pair, then one normal | Earlier normal cannot complete a two-reading streak |
| Connectivity restored and normal readings received | Maintenance and functional verification still need their own evidence |

**Exit test.** Run each fixture through direct review, claim verification, temporal review and the independent demo checker. Compare the meaning of each verdict, allowing documented differences between diagnosis and closure. Include equivalent units, asymmetric sensor uncertainty, stale references and narrower claim bands. Stop on any newly permitted closure under unchanged inputs.

## PR 4 · Evaluate repeated assets without inflating support · P1

Start collecting eligible observations as soon as PR 2 defines the fields. Keep v1 reproducible. Add an opt-in grouped study in the lab using [existing trial registration](../aetheris_microbrains/trials/registry.py) for protocol identity and terminal receipts. If a new study kind is needed, version its validator and scoring revision. Never reinterpret a closed repair or recall study.

1. Register endpoint, anchor, horizon, allowed actions, asset family definition, regime, revisions, observation cutoff, missingness limit, practical improvement margin and analysis seed before opening evaluation outcomes.
2. Build an inventory first. Report decisions, unique assets, families, repeats, positive and negative outcomes, exclusions and pending follow-ups. A repeated observation increases observation count only. Deduplicate overlapping windows using a predeclared rule.
3. For generalization to new assets enforce both disjoint families and temporal ordering across development, calibration and evaluation, including follow-up completion. For future performance on known assets use a separately declared forward study. Never pool the two estimates.
4. Fit only on calibration. Compare with the raw probability and the development prevalence on identical executed actions. Weight each independent family equally for the primary estimate. Resample whole families for paired Brier differences. Publish per-regime support, reliability bands and excluded-action coverage. Score unchosen actions only in a separately labelled simulation.
5. Keep the existing 30-row default visible as a v1 setting. Predeclare a family-level minimum from precision requirements for v2. Test the scoring code on fixtures with small thresholds and forbid fixture overrides in confirmation. Require adequate support, both outcome classes, acceptable missingness and an upper confidence bound beyond the registered improvement margin against both baselines before recommending review.

**Stop rule.** If the field corpus is too small, publish the inventory and retain the baseline. If missing outcomes could reverse the conclusion under predeclared sensitivity bounds, label the result inconclusive. No automatic policy or probability update.

## PR 5 · Resolve physical and simulation ambiguity · P1, parallel with PR 4

Extend [the importer](../aetheris_microbrains/process_archive.py) with a separate mapping manifest. Pin the existing three inputs, condition key, simulation IDs, units, parameter tolerances, thickness source, friction source, provenance and mapping revision. Freeze selection before comparing force curves. A mapping derived from the evaluation target cannot serve as independent evidence.

| Mapping result | Permitted report |
|---|---|
| No compatible record | Unmatched count and reason |
| Several compatible records | Candidate count and sensitivity envelope, labelled descriptive |
| One independently justified match | Paired residuals on the common stroke interval |
| Missing curves or incompatible units | Metadata coverage only |

Index simulation metadata before fetching any curves. For a small verified subset compare force at fixed stroke, peak-force error and integrated absolute force error per unit stroke. Align only over common support without extrapolation. Report unmatched conditions, interval width and repeats separately. A very wide envelope can contain every observation while conveying little precision. Compare to a predeclared condition-level baseline on held-out geometries.

**Exit test.** The shipped sample must still yield coverage only without new metadata. Test an independently mapped miniature fixture, a duplicate match, a units mismatch and an unavailable curve. Stop bulk ingestion until independent mapping and usable curves exist. Physical process data alone supplies no repair labels.

## PR 6 · Compare robot commands stage by stage · P1

Extend existing `robo-replay` and [world replay](../aetheris_microbrains/world/replay.py). Use the documented Go2 seed-0 trace as a regression fixture. Preserve the 29 historical effort differences as observations to explain. Matching that count on every new backend is not a goal.

* Export measured state, requested target, packet validity, obstacle context, dwell state, proposed effort, pre-filter output, intervention reason and final effort when present. Include tick, clock, joint ordering, mode, units, backend and configuration digest.
* Compare identical recorded prefixes before changing one factor. Keep the existing tube-only, dwell-only and combined probes. Label the first comparable divergent stage and separately report any earlier unavailable stage. Never infer the missing intermediate from the final action.
* Replay Panda segment two with fixed starting conditions across baseline, current guard and single-factor diagnostic variants. Record completion, intervention duration, longest stall, clearance and recovery time together. Keep open-loop command comparisons separate from closed-loop trajectory outcomes.
* Reuse the canonical ROS 2 controller's standalone C++ and Rust vectors for shared watchdog semantics. Keep all probes offline. No changes to actuator fallback, dwell settings or braking claims in this PR.

**Exit test.** Each tick has one final comparison status and explicit availability per stage. Inject a missing stage, reordered joint and timestamp offset. All must remain distinguishable from genuine equality. Run analytical fixtures in regular CI and a pinned optional simulator job separately. If a change improves time while worsening a registered constraint, retain the current controller.

## PR 7 · Measure usefulness across domains and ship reproducibly · P2

Apply the episode projection to the existing repair study. Record the pre-task cutoff, eligible evidence, suggested repair, actual patch, independently replayed selector and outcome. Keep historical development examples separate from confirmation. Compare existing substring and normalized lexical retrieval on identical held-out families. Require the existing independent-family threshold for formal repair review. Do not wait for this corpus to ship PRs 1–3.

Expose three separate report panels for industrial follow-up, robot replay and repairs. Each panel shows its denominator, exclusions, revision, baseline, uncertainty and next missing evidence. Never average them into an intelligence score. Add a local replay command that regenerates each panel from pinned inputs and compares stable fields, excluding timestamps and local paths. The export should contain aggregate metrics only unless a synthetic fixture is explicitly selected.

**Release gates**

* Run core isolation, minimal-install and Windows tests. Keep optional package imports out of core. Reuse the existing Windows-safe file lock for any trial writes.
* Build the wheel and run examples outside the checkout. Verify CLI, package and plugin versions together. Run module lint after the build directory is stable and check documentation counts.
* Compare disabled-path startup and steady-state gate timing with the same machine and inputs. Treat new synchronous storage, optional imports or a repeatable slowdown outside the registered noise budget as blockers.
* Publish a local release candidate with status-specific examples. Defer external publication, controller changes and model promotion to separate decisions.

## Delivery order and decision points

| Milestone | Work | Evidence needed to proceed |
|---|---|---|
| Maintenance candidate | PR 1 → PR 2 → PR 3 | Inconclusive reports render, episode accounting reconciles, no closure regression |
| Research in parallel | PR 4, PR 5 and PR 6 | Each track reports its own supported finding or explicit stopping reason |
| Integration candidate | PR 7 | Reproducible installed reports, documented gaps and unchanged runtime authority |

If only one change can ship, choose PR 1. If only one architectural investment is possible, choose PR 2. It creates a reusable way to distinguish a completed action, an observed result and an independently supported conclusion across all three domains.
