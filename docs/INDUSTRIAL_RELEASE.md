# Industrial diagnostics · 0.18.0

Open [the local interactive report](INDUSTRIAL_DEMO.html) in a browser. Use the case selector to inspect disagreements. The report keeps generated scenarios and physical archive coverage separate. No command here actuates equipment or promotes a model.

Run from the checkout with the package installed. Choose a fresh HTML destination.

```sh
aetheris decision-review measurement docs/examples/measurements/boundary.json
aetheris lab industrial-demo --html preview.html --physical-report docs/PROCESS_SAMPLE_REPORT.json
aetheris lab measurements sequence docs/examples/measurements/sequence.json
aetheris lab measurements calibrate docs/examples/measurements/calibrate.json
```

## R1 · Boundary decisions

For paired measurements declare a calibrated absolute uncertainty in each profile's output units. Reserve `exact: true` for explicitly exact inputs. The agreement tolerance never widens the operating range. For 33–39 with tolerance 0.2, 33 and 32.9 in either order yield `boundary_uncertain`. Retain both readings and repeat acquisition. A rejected measurement blocks recovery in that review window.

Hosts requiring corroboration must set `require_reference` and pin the ledger head. Regenerate affirmative receipts with the complete original observations, profiles, recording times, identical prefix, cutoff, after_s and applicable claim band. Pin the returned binding with the `reference:` prefix. Legacy agreement alone cannot support closure. See [measurement review](MEASUREMENT_REVIEW.md).

## R2 · Physical archive

Place the three original files in the working directory under the names below, then run

```sh
aetheris lab measurements archive docs/examples/measurements/archive.json
```

Credit to Sebastian Baum and Pascal Heinzelmann under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Use the [physical release v2.0](https://doi.org/10.18419/DARUS-5589) for [mb-press.csv](https://darus.uni-stuttgart.de/api/access/datafile/659888?format=original) and [mb-press.zip](https://darus.uni-stuttgart.de/api/access/datafile/659885), and the [simulation release v3.0](https://doi.org/10.18419/DARUS-4801) for [mb-sim.csv](https://darus.uni-stuttgart.de/api/access/datafile/566626?format=original).

The [derived report](PROCESS_SAMPLE_REPORT.json) records input hashes and aggregates. We converted kN to N, checked time and four load cells against total force, and selected increasing stroke through the first position maximum. The 9,000-row physical table has 18 sampled experiments here, yielding 15,241 force samples. Geometry and holder force admit 66 simulation candidates per matched setting across six thicknesses and eleven friction values. The union contains 396 IDs. Without independent thickness and friction assignments, stop at coverage. Choosing whichever simulation fits best would bias the error estimate.

## R3 · Scenario verification

The demo writes temporary evidence for 18 synthetic cases. A separate isolated Python process checks the chain and calculates expected outcomes from persisted values using decimal arithmetic. Four closures and four follow-up checks were recorded with no false closure, missed anomaly or unnecessary escalation in this fixture. Both implementations share the scenario source. Independent field replication remains open.

## R4 · Optional research environment

Use Python 3.11 in a separate environment. Make the source packages from the [information backend](https://github.com/ALD-Lab/SURD/tree/bf7b9d56a42ac6780d9120548b42fd247f7ab1ac) (MIT) and [electrical backend](https://github.com/ali-kin4/statorscope/tree/8a296ba4d42c89eceab9a77ee49d084ff720e5c5) (Apache-2.0) importable at the linked revisions. The pilot used NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.3 and tqdm 4.67.1. Run `python -m scripts.diagnostic_pilot` to replace the [synthetic report](OPTIONAL_DIAGNOSTIC_PILOT.json). The script supplies example inputs for the `information` and `electrical` measurement commands.

The adapters run with a 45-second subprocess limit. Interpret the binary channel comparison as predictive dependence. A clean synthetic rotor fault prompted inspection. Disordered sample times prompted reacquisition. Neither test establishes field accuracy.

## R5–R7 · Operator workflow

Review competing explanations including simultaneous mapping and process failures. The sequence example updates weights after a supplied observation. Review cost, deadline, source lineage and remaining discrimination before choosing a follow-up. Execution stays with the host.

For calibration, replace example rows with runs carrying root, expected_sha256 and split. Separate development, calibration and evaluation in time. Match asset, endpoint, horizon, regime and revision. Inspect support, Brier score and interval estimates against the baseline. Manual rows are exploratory. Supply a pinned-event result via `--calibration-report` to the demo. No operational calibration corpus ships with this release.

Build locally with `python -m build --wheel`. Review the generated static report for disclosure before publication. Publication and release tagging are separate operator steps.
