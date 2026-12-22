# WorldSpec simulation and evaluation

## Validate inputs and repairs

```sh
aetheris worldspec drift-check tick.json --strict
aetheris worldspec heal source.xml --out candidate.xml --probe-mujoco --json
```

In strict mode supply matching predicted and observed frames, a common clock, timestamps in seconds and explicit three-component velocities. A track marked stationary may omit velocity. Use two strictly ordered 3D corners per box. A confirmed empty scene still requires fresh metadata. A malformed observation produces SAFE_HOLD and exit 2. Untimed offline comparisons have `timed=false`.

The healer compares the entire XML tree to the input, including ordinal paths for unnamed children. A custom patch may change only fields identified by the deterministic repair pass. The candidate must reduce the error count without introducing new findings. Check the history for source and candidate digests and changed paths. The original file cannot be used as the output. A requested but unavailable simulator probe blocks acceptance. A short settling probe provides limited dynamic evidence.

## Compare physical variants

```sh
aetheris worldspec simulate --robot hinge --variants 2 --steps 240 --seed 0
aetheris worldspec simulate --robot franka_emika_panda --variants 2 --steps 240 --seed 0
```

Install MuJoCo for these commands. The simulator compiles a control twice, checks the trajectory digest, then runs the generated XML variants with the same task seed. Reports include replay XML, loaded digest, simulator version, effective mass and damping, controller source digest, progress and stall times. Distinct world counts include the control once. The analytical backend returns unsupported. The older Python seed sweep retains a deprecated `sim2real_margin_stable` compatibility field. It measures sampled falls and collisions only.

Exit 0 means the comparison ran. Check `all_tasks_completed` independently. Contact steps count simulator contacts. Without an adjudicated contact policy, physical violations remain unknown. The synthetic hinge pinch condition is a labeled development input.

In the [local pilot](POST_017_PILOT.json), the hinge completed all three waypoints and Panda reached two in each tested world, including the control. The separate analytical Go2 control produced 29 denials in both branches with different torque changes. These observations cover one task seed and no hardware.

## Shadow replay

Run `aetheris worldspec shadow episode.json` on a recorded scalar position episode. The following example describes one tick. For the strict drift CLI use the predicted and observed maps and place the meta object under `drift_meta`.

```json
{
  "fixture": {"fixture_id":"door","joint_type":"revolute","q_min":0,"q_max":1},
  "ticks": [{
    "original_action":0.2,
    "interaction":{"q_current":0.1,"q_target":0.2,"min_pinch_distance_m":0.04},
    "predicted":{"door":{"aabb":[[0,0,0],[1,1,1]],"vel":[0,0,0]}},
    "observed":{"door":{"aabb":[[0,0,0],[1,1,1]],"vel":[0.4,0,0]}},
    "meta":{"now_s":2,"observed_at_s":2,"predicted_at_s":2,
      "observed_frame":"base","predicted_frame":"base",
      "observed_clock":"sim","predicted_clock":"sim","now_clock":"sim"},
    "hazard":true
  }]
}
```

The original action must match the contact target. The candidate widens the pinch threshold when requested and uses measured position for an offline hold. Inspect both margin consumption and decision changes. Hazard labels indicate whether a position intervention was needed. Unlabeled ticks contribute to neither false holds nor misses. Include the development report's `threshold_sha256` in a held-out episode to reject changed settings. Blocked command travel cannot establish task progress. Only the hinge experiment replays candidate targets in a second simulator to estimate progress lost. Physical command paths are unchanged.

## Audit industrial generalization

```sh
aetheris industrial-split-audit
aetheris industrial-split-audit --dataset-dir external.jsonl
```

The first command compares holdout with development. The second compares an external set with both built-in splits. Review shared asset IDs, tasks, contracts, duplicates and missing explicit asset IDs. Scenario-level analysis remains the default. Three of the four built-in holdout asset IDs also occur in development.

For an external asset-level comparison, record a plan before collecting outcomes. Use the audit's `dataset_sha256`, `unit` set to `asset`, a pinned `model_revision`, `seeds`, `max_tool_calls`, `minimum_assets`, `minimum_effect` and a documented `power_rationale`. Select the sample size using independent assets and the intended effect. Keep the plan in a separately timestamped review record. Its receipt digest alone cannot prove when it was written or validate the power calculation.

Pass `--asset-plan plan.json` to `benchmark --suite assetopsbench-v17` with the same dataset, model, seeds and tool budget, plus `--require-verified-evidence --seal-trial`. This is a live evaluation and may incur costs. The runner requires disjoint explicit asset IDs, runs local verifier controls and binds the plan and pairs into the receipt. Review per-trial pass rates separately from the asset-level sign test and bootstrap. No independent external experiment was conducted for this release.

## Measure overhead

Run `python scripts/benchmark_decision_paths.py` in a checkout with the Black Box extra. It uses three fresh interpreters per import and ten operations per thread at each load. On one Windows run with eight threads and 1,000 synthetic prior requests, p95 admission lock wait fell from 53.7 to 29.3 ms after adding transactional totals. This is a local timing comparison. Restart and explicit status checks still recompute usage from the underlying requests. The coordinator requires SQLite JSON functions. No ordinary hook uses this coordinator.
