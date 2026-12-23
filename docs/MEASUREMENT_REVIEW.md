# Measurement review and physical studies

The [roadmap](MEASUREMENT_EVIDENCE_ROADMAP.md) describes the design. These seven commands use small synthetic [examples](examples/measurements) in the checkout. The CLI runs offline and has no control authority. It does not import a solver, acquire a signal or publish a diagnosis.

```sh
aetheris decision-review measurement docs/examples/measurements/measurement.json
aetheris lab measurements window docs/examples/measurements/window.json
aetheris decision-review alternatives docs/examples/measurements/alternatives.json
aetheris lab measurements transfer docs/examples/measurements/transfer.json
aetheris lab measurements channels docs/examples/measurements/channels.json
aetheris lab measurements structure docs/examples/measurements/structure.json
aetheris lab measurements degradation docs/examples/measurements/degradation.json
```

Decision review reads up to 1 MiB. The lab accepts one local JSON document up to 16 MiB and returns its canonical digest. An exit code of zero means the report was computed. Check eligibility, status, exclusions and uncertainty separately. The examples establish interface behavior only.

See the [0.18.0 migration guide](INDUSTRIAL_RELEASE.md) before relying on paired measurements. A positive receipt requires two bounded intervals, a matching predicate and a pinned context for strict closure.

## 1. Bind measurements to claims

The host owns the profile, current time, evidence source and calibration registry. A CLI input containing its own profile is useful for exploration only. The profile pins the channel, physical quantity, source and calibration revisions, clock, lineage, expected input unit, output unit and maximum age. Optional fields bind frame, axis, polarity, maximum input resolution and an acceptable normalized range. Use separate scalar channels for each vector axis. Profiles do not perform frame rotation.

Declare conversions explicitly. The raw reading and normalized value coexist. An unexpected scale remains ineligible even if a candidate conversion agrees with a separate reference. In the example the primary reports 8 m³/h, the reference gives 28.8 m³/h and the operating band starts at 33. The output retains both a possible scale change and an abnormal physical reading.

The deployment ledger accepts optional `measurement_profiles` and `receipts` arguments to `verify_claims`. Profiles are indexed by metric for range claims and by check ID for functional retests. A missing required entry withholds support. Range claims compare the normalized value in the output unit. Keep any outer value and units identical to the raw measurement. Inspect the rejected event hashes alongside supporting and contradicting citations.

For [strict closure](TEMPORAL_DECISIONS.md), add `measurement_profiles` to the host's `strict_close` mapping. Supply `normal` plus one entry per check ID. A normal reading is evidence of health only if the host specifies a meaningful operating band or provides a separately verified classification. Never infer that band from the observation.

```python
strict_close["measurement_profiles"] = {
    "normal": operating_profile,
    "pump-test": functional_profile,
}

def host_snapshot():
    return ledger, pinned_head, external_observation, verified_receipts
```

The existing three-element provider works with profiles that need no receipts. Bind the optional fourth item to the same snapshot. A missing or invalid required receipt prevents closure. Legacy callers without profiles keep the earlier behavior.

## 2. Review a signal window

Provide ordered rows of measurement seconds, value and receipt seconds, optionally followed by a reference clock in seconds. Use one clock domain. The extractor accepts 2 to 16,384 samples. Duplicate and reversed times are invalid. The report includes gap length, estimated missing count, relative jitter, clipping fraction, duration, nominal rate and reference drift when available.

The host sets limits for each task. Rate and duration are minima. Other limits are maxima. Peak and frequency tasks reject gaps, clipping and resampled inputs. Frequency analysis here is a narrow coherent single-tone diagnostic. The off-bin energy fraction is a proxy for spectral contamination. Noise and leakage cannot be independently identified from this statistic. An undeclared tone, insufficient frequency resolution or absent signal energy withholds frequency support. The example passes trend and withholds frequency analysis.

The trusted host must independently verify sample provenance, extraction method and contents before indexing a window receipt by `measurement.window_ref`. The core checks its binding to the observation, task, profile, availability and mutation boundary. For `require_reference=true`, pin `reference_lineage` and verify the independent observation before storing its agreement receipt under `"reference:" + receipt["binding"]`. A digest checks consistency. It cannot authenticate a caller. Never take the receipt map from an untrusted observation.

## 3. Separate effects, alternatives and inspections

Provide prequalified intervals in a common unit and regime. Include uncertainty in their limits. Independent readings of the same quantity are intersected. The optional `effects` map contains normal bands. An out-of-band effect can coexist with multiple compatible explanations. A single survivor is conditional on the supplied catalog. Equivalence applies only to the listed observables at the declared resolution.

Inspection candidates must be explicitly permitted, available, read-only and use separate lineage. Include inconclusive results in each hypothesis's outcome probabilities. Without priors, the score is the largest surviving set. With priors, the score is the reduction in expected classification loss less conservative cost in one unit. Include all failure and delay costs once. Only a common winner across priors is recommended. Ties and nonpositive value defer. No command is executed.

Record `purpose="inspection"` on the existing decision and a judge-supplied boolean `resolved` on its outcome. The episode summary separates completed, scored and requested inspections. The resolution rate uses only completed checks with an explicit label. Missing outcomes remain visible.

Run `aetheris robo-replay --simulation go2 --backend analytical --explain-divergence` and repeat with `mujoco`. On differing ticks the report compares the four possible admission combinations against final effort alone and then adds actual admission records. On both backends all 13 previously unresolved ticks retained only the stack-admitted combination. Missing filter stages remain unavailable. This narrows the diagnosis without changing the controlled replay result.

## 4. Compare physical and simulated curves

The adapter consumes local normalized records. Extract force in N against strictly increasing stroke in mm upstream. Keep the release, license, source hashes and pairing map in the data manifest. Use `core.measurement_contract.digest(rows)` for the canonical input checksum. Pin the full query independently before the study. A checksum supplied with the file does not establish independent validation.

Set `inventory_only=true` to count conditions and availability without reading any curve fields. Each row has an explicit experiment ID, condition, simulation ID and simulation condition. Missing, mismatched and unsupported ranges are reported. Grouped mode rejects reuse of a condition or simulation across partitions. The optional published split is descriptive and can include repeated conditions across partitions.

The shared grid uses linear interpolation without extrapolation. Training fits a single equally weighted condition offset. Calibration uses the worst absolute residual per condition. A finite sample rank beyond the available groups yields null interval metrics. Evaluation reports uncorrected and adjusted errors, peak bias, repeat scatter, worst group and leave-one-group-out sensitivity. Use separate batches only for exploration. Never average batch scores as a substitute for one frozen grouped evaluation.

## 5. Compare predictive contributions

Supply two categorical channels, binary outcomes, episode ID, fixed forecast horizon, target history, command and regime. The host must enforce upstream temporal availability for every field. The runner rejects future features, overlapping target intervals within an episode and train/evaluation episode reuse. Freeze the pair and lag before reviewing evaluation data.

Laplace-smoothed frequency estimates use the same context and budget for both channels, each alone, their combination, a noise input and a shifted pair. Loss is measured in bits per prediction. The interval resamples whole evaluation episodes. Small samples and repeated operating conditions limit interpretation. Control success is a screening result. It cannot establish physical causation or justify removing a sensor.

## 6. Review structural summaries

Export the solver summary locally. The host pins the revision, input digests, frame, units, maximum mesh sensitivity, load envelope and canonical digest of the candidate states. Require independent confirmation of the reference check and convergence flags. The example has two compatible internal states with overlapping surface predictions. Preserve the observed interval, possible internal states and projections separately. A threshold straddled by uncertainty has no definite verdict.

## 7. Evaluate longitudinal forecasts

Use one indexed history per asset with time, condition indicator and load per sample. Load is required context and is not fitted as a predictor in these baselines. Supply independently adjudicated endpoints, references and intervention times. Training, calibration and evaluation must be time ordered and asset disjoint. Short histories, interventions and early censoring reduce coverage. Replacement does not certify failure.

Run once per prespecified horizon. The evaluator maps persistence and a two-point trend to threshold crossings, estimates smoothed failure rates on training assets and checks probability residuals against a calibration envelope. Report observed calibration bias, Brier score, interval width, coverage, lead time, misses and false inspections per second of exposure. This descriptive envelope provides no guarantee of future coverage. Insufficient follow-up or absent failure events blocks scoring. No model is activated.

## Validation boundary

The distribution includes synthetic fixtures only. There are no imported experimental archives, verified solver results, independent maintenance histories or hardware trials. The optional studies are implemented in two stdlib lab modules to keep them available without the optional world-model package. The existing code impact graph and robot control defaults remain unchanged.
