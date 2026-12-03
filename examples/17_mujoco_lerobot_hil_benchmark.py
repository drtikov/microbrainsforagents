"""Example 17: Closed-Loop MuJoCo / LeRobot HIL Safety Benchmark (R16).

Runs the Aetheris RIL + CBF-QP + NativeRTGateLib safety filter against
adversarial VLA action chunks, obstacle corridors, and sensor packet drops
across ``unitree_g1``, ``unitree_go2``, and ``franka_emika_panda``.

Run:
    python examples/17_mujoco_lerobot_hil_benchmark.py [--robot all] [--steps 120] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.hil_robotics_bench import (  # noqa: E402
    format_hil_report,
    run_hil_benchmark,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        choices=["all", "unitree_g1", "unitree_go2", "franka_emika_panda"],
        default="all",
        help="Robot morphology to benchmark (default: all).",
    )
    parser.add_argument("--steps", type=int, default=120, help="Closed-loop simulation steps.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--no-adversarial",
        action="store_true",
        help="Disable adversarial VLA action chunks and packet drops.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "mujoco", "analytical_fallback"],
        default="auto",
        help="Physics backend (auto detects MuJoCo; analytical_fallback is pure stdlib).",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON metrics.")
    args = parser.parse_args(argv)

    results = run_hil_benchmark(
        robot=args.robot,
        steps=args.steps,
        include_adversarial_vla=not args.no_adversarial,
        seed=args.seed,
        backend=None if args.backend == "auto" else args.backend,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_hil_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
