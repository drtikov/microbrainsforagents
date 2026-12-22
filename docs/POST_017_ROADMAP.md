# Microbrains after 0.17 — prove what changed

The [implementation guide](WORLDSPEC_EVIDENCE.md) and [local pilot](POST_017_PILOT.json) record the delivered commands, limitations and measurements. The review below describes the baseline.

Review baseline `6aa7cb7` on 2026-12-22. This is a development proposal. The review used local Python probes and code inspection. It includes no physical robot trials or independently collected industrial outcomes.

The next milestone should answer three questions. Can a malformed observation reach a normal verdict? Does a repair preserve the robot? Did the simulator actually run the requested world? Address these before increasing the number of domains or model families.

## PR 1 · P0 · Make drift decisions reliable for malformed input

The latest change covers stale and unconfirmed empty streams. I used matching tracks with a unit box `((0,0,0),(1,1,1))` and supplied all three timestamps as 2 seconds to isolate the remaining cases in `core/articulated_drift_guard.py`.

| Input on both tracks | Observed | Required regression |
|---|---|---|
| One velocity component | IndexError | Structured hold with track ID and reason |
| Four components | ALLOW | Reject wrong dimension |
| Null velocity | ALLOW | Require explicit stationary evidence in strict mode |
| Infinite component | SAFE_HOLD with an infinite residual | Same hold, nullable residual, strict JSON |
| Flat six-number box | ValueError | Reject unsupported box representation consistently |

Validate shape, finite numeric values, box bounds and threshold ordering before computing overlap. Reject boolean coordinates. Require a common clock, timestamps and compatible frame identifiers for a strict runtime profile. Mark untimed offline comparisons explicitly. Validate each stream independently. Missing predictions for one track should remain visible even if other tracks match.

Exercise both the Python API and `worldspec drift-check`. Require every invalid fixture to produce a stable reason, no uncaught exception and output accepted by `json.dumps(..., allow_nan=False)`. Keep fresh stationary, confirmed-empty and intentional movement controls. Preserve existing valid-input decisions.

## PR 2 · P0 · Preserve identity during WorldSpec repair

In `core/worldspec_physics_auditor.py`, I supplied an invalid sphere with negative mass and size inside a body with a joint. A custom patch callback replaced the entire MJCF document with `<mujoco/>`. The healer returned ALLOW after one attempt as the error count went from one to zero. This demonstrates a missing acceptance check for callbacks. It does not show that the default repair deletes bodies.

Before calling a patch, record a structural inventory of bodies, joints, parent links, actuators, sensors, collision geometry and referenced assets. Include unnamed elements by structural path. Compare each candidate to the original. Permit only declared attribute edits and preserve units, topology and joint ordering. Escalate ambiguous changes and unparseable originals. Record source and candidate digests, changed fields, remaining finding IDs and the reason for acceptance or rejection.

Separate static validity, successful simulator load and dynamic validation. A requested probe that cannot run must stay incomplete. Test empty replacement, dropped actuator, swapped linkage, renamed sensor, repair that introduces a different error, and a valid one-attribute repair. Verify the input file remains unchanged. Never publish or deploy a repaired model automatically.

## PR 3 · P1 · Test actual world variants

`core/env_perturbation_forge.py:run_perturbed_hil_stress_test` varies the benchmark seed. It passes robot, steps and seed to `run_hil_benchmark`. Generated WorldSpec XML is absent from the call. Missing fall and collision metrics default to zero, and the stability flag depends on those two rates alone.

1. Retain the current operation as a seed sweep. Label its result accordingly and deprecate the unsupported sim-to-real interpretation.
2. Extend the existing benchmark adapter to accept a validated model artifact. Return the digest of the bytes actually loaded, backend version, selected effective physical parameters, task, controller revision and seed. Report unsupported for backends that cannot consume the artifact.
3. Pair an unchanged control with each variant under identical task seeds. Start with one articulated fixture and Panda. Check that a zero perturbation reproduces the control and a known parameter change reaches the loaded model. Reject a swapped digest or a backend that silently substitutes a default model.
4. Report completion, progress, longest stall, clearance, contact violations, interventions and p95 step time. Keep unknown fields null. An all-stopped controller must fail the progress control even with zero collisions.

Only count verified model loads as world coverage. Report distinct loaded worlds separately from repetitions. Publish worst cases with replay inputs. Simulation results alone cannot establish hardware readiness.

## PR 4 · P1 · Replay drift and contact decisions against the same trajectory

The drift verifier is exported and used by the WorldSpec CLI. I found no direct use of that class by the runtime stack. Start in offline replay. Attach predicted and observed frames, timestamps, contact limits and the original final action to each recorded tick. Run the existing controller and a shadow candidate on identical inputs. Record when a margin recommendation was actually consumed and the resulting action difference. A recommendation by itself is insufficient.

Use the Go2 intentional damping case as a control for policy differences and Panda for task completion. Include stale telemetry, brief occlusion, recovery, empty scenes and delayed contact. Score false holds per episode, missed labeled hazards, time to recovery, progress lost and additional latency. Freeze thresholds on development episodes, then replay held-out families. Stop at shadow mode if the candidate gains apparent safety by stalling or if the cases lack adjudicated labels. Keep ROS and hardware command paths unchanged.

## PR 5 · P1 · Define the industrial generalization claim

The built-in dev and holdout sets each contain 20 scenarios and four asset IDs. Their union has five asset IDs, so three recur across splits. This is compatible with unseen scenarios on familiar assets. It cannot alone support a claim about unseen assets. The current cluster sign test groups by scenario ID, which addresses repeated seeds within a scenario.

Add a split audit in `core/industrial_eval_dataset.py` and surface it with the existing paired report in `core/industrial_ab_runner.py`. Include duplicate IDs, canonical task and contract hashes, asset overlap, model revision, independent cluster counts and failed or missing pairs. Distinguish shared templates from true duplicates. Declare the unit of analysis before running. Keep scenario-level results, and report asset-level sensitivity separately.

For generalization to new assets, preregister a separately locked asset-disjoint external set using the existing dataset loader and sealed trials. Include verifier-negative controls, strict evidence, identical tool budgets and paired costs. Determine sample size from independent assets and a declared minimum meaningful effect. With only five asset IDs, keep asset-level conclusions descriptive. Never substitute extra seeds for independent assets.

## PR 6 · P2 · Keep expensive work out of ordinary decisions

Strict core verification currently reports 172 core and 136 lab modules. Measure clean-process imports for hook, SDK, robotics and evaluation commands before changing package boundaries. Keep deterministic validation in core. Move simulation orchestration, live model clients and experiment reporting behind optional imports where measured or maintenance benefits justify it. Preserve public imports with lazy compatibility exports and test an installed minimal wheel.

Benchmark `blackbox/coordination.py` separately. Its usage calculation currently walks prior requests under the lock. Compare 1, 100 and 1,000 prior requests with 1, 2 and 8 workers. Separate lock wait, SQLite work and settlement. Only add transactional running totals if measured contention warrants it. Keep recomputation as an integrity check and require identical admission, restart and duplicate-settlement outcomes.

## Delivery and release criteria

Ship PRs 1 and 2 independently. PR 3 consumes the repair inventory. PR 4 consumes verified replay artifacts. PR 5 can proceed in parallel. PR 6 starts with measurement only. Retain existing trial exclusion of external Hypervisor evidence throughout.

For every PR, run focused regression tests, Windows and minimal-install checks, strict core verification and documentation count checks. Require a negative control that fails against the old behavior. Keep the evidence report explicit about unsupported backends, absent labels and missing independent samples. No new daemon, automatic model promotion or hardware deployment is proposed.
