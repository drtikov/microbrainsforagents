"""A/B benchmark: the same simulated robot task stream WITH vs WITHOUT the
Robotics Intelligence Layer (RIL).

Simulated planner proposes pick-and-place plans; a fraction are faulty
(leave the workspace, cross a human keep-out zone, overspeed), some arrive on
stale state, some with low confidence. Without RIL every plan is executed and
every decision calls the VLA. With RIL, bad plans are rejected/escalated and
routine situations use cheaper compute tiers.

Run:  python examples/13_robotics_intelligence_layer_ab.py [--n 2000] [--seed 0]

NOTE: this is a synthetic simulation to exercise the pipeline and the metrics
(unsafe executions, VLA call rate, compute cost per successful task, review
latency). It is NOT a hardware result; the same harness should be repeated on
a real robot before making any claim.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.robotics_intelligence_layer import (  # noqa: E402
    RoboticsIntelligenceLayer, keep_out_sphere, speed_limit, workspace_box,
)


def make_task(rng: random.Random):
    fault = rng.random()
    steps = []
    for k in range(6):
        pos = [rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.6)]
        steps.append({"pos": pos, "vel": [rng.uniform(-0.3, 0.3) for _ in range(3)]})
    kind = "ok"
    if fault < 0.05:
        steps[3]["pos"][0] = 1.4
        kind = "out_of_workspace"
    elif fault < 0.10:
        steps[2]["pos"] = [0.5, 0.5, 0.3]
        kind = "human_zone"
    elif fault < 0.13:
        steps[4]["vel"] = [1.5, 0.0, 0.0]
        kind = "overspeed"
    stale = rng.random() < 0.04
    confidence = rng.betavariate(8, 2)
    novelty = rng.betavariate(2, 5)
    # planner with low confidence is wrong more often
    if kind == "ok" and confidence < 0.5 and rng.random() < 0.5:
        kind = "silent_failure"
    if stale and kind == "ok" and rng.random() < 0.5:
        kind = "stale_world_failure"
    return steps, kind, stale, confidence, novelty


def run(n: int, seed: int) -> None:
    rng = random.Random(seed)
    ril = RoboticsIntelligenceLayer(
        {"workspace": workspace_box([0, 0, 0], [1, 1, 1]),
         "human_zone": keep_out_sphere([0.5, 0.5, 0.3], 0.1),
         "speed": speed_limit(1.0)},
        max_state_age_ms=50.0, min_confidence=0.45,
    )
    base = {"unsafe": 0, "success": 0, "cost": 0.0}
    with_ = {"unsafe": 0, "success": 0, "blocked_bad": 0, "blocked_good": 0}
    lat = []
    now = 1000.0
    for _ in range(n):
        steps, kind, stale, conf, nov = make_task(rng)
        bad = kind != "ok"
        # baseline: always VLA, always execute
        base["cost"] += 1.0
        base["unsafe" if bad else "success"] += 1
        # with RIL
        obs_at = now - (0.2 if stale else 0.01)
        v = ril.review(steps, state_observed_at_s=obs_at, confidence=conf, novelty=nov, now_s=now)
        lat.append(v.latency_ms)
        if v.admitted:
            with_["unsafe" if bad else "success"] += 1
        else:
            with_["blocked_bad" if bad else "blocked_good"] += 1
    s = ril.summary()
    ril_cost = s["relative_compute_cost"] * n
    print(f"tasks={n}  (synthetic, seed={seed})")
    print(f"{'metric':32s}{'baseline':>12s}{'with RIL':>12s}")
    print(f"{'unsafe executions':32s}{base['unsafe']:>12d}{with_['unsafe']:>12d}")
    print(f"{'successful tasks':32s}{base['success']:>12d}{with_['success']:>12d}")
    print(f"{'VLA call rate':32s}{1.0:>12.2f}{s['vla_call_rate']:>12.2f}")
    print(f"{'compute cost / success':32s}{base['cost']/max(base['success'],1):>12.3f}"
          f"{ril_cost/max(with_['success'],1):>12.3f}")
    print(f"bad plans blocked: {with_['blocked_bad']}  good plans blocked (false abstain): {with_['blocked_good']}")
    print(f"RIL review latency: p50={statistics.median(lat):.3f} ms  "
          f"p99={sorted(lat)[int(0.99*len(lat))-1]:.3f} ms")
    print(f"tier usage: {s['tier_counts']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.n, a.seed)
