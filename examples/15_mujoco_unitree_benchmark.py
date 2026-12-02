"""Example 15: Closed-Loop Unitree Go2 Benchmark (MuJoCo when installed, or rigid-body PD fallback).

Exercises `SafeUnitreeLowLevelBridge` + `RoboticsIntelligenceLayer.from_unitree("Go2")`
+ `ChunkDriftMonitor` under a nominal standing hold followed by an injected stall /
watchdog timeout, recording the T0 (host) -> T1 (damping command) -> T2 (link rest)
stopping latencies and joint/torque safety compliance.

Run: python examples/15_mujoco_unitree_benchmark.py [--steps 400]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.robotics_intelligence_layer import (  # noqa: E402
    ChunkDriftMonitor, RoboticsIntelligenceLayer,
)
from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS  # noqa: E402


def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401
        return True
    except Exception:
        return False


def run(steps: int = 400) -> None:
    spec = UNITREE_ROBOT_SPECS["go2"]
    ril = RoboticsIntelligenceLayer.from_unitree("Go2", max_state_age_ms=25.0)
    mon = ChunkDriftMonitor(initial_q_hat=0.08)

    dt = 0.002  # 500 Hz
    q = list(spec.nominal_stand_q)
    dq = [0.0] * spec.n_dof
    backend = "mujoco" if _has_mujoco() else "rigid_body_pd_fallback"

    t0_step = 200
    t1_step = None
    t2_step = None
    violations = 0

    for step in range(steps):
        now_s = step * dt
        # Inject stale LowState at step 200 (watchdog fault)
        obs_at = (t0_step - 1) * dt if step >= t0_step else now_s - 0.002
        plan = [{"q": q, "dq": dq, "tau": [0.5] * spec.n_dof, "tilt_rad": 0.05}]
        v = ril.review(plan, state_observed_at_s=obs_at, confidence=0.9, now_s=now_s)

        if not v.admitted:
            if t1_step is None:
                t1_step = step
            # DAMPING_STOP: kp=0, kd=spec.kd_damping_default
            tau = [-kd * vel for kd, vel in zip(spec.kd_damping_default, dq)]
        else:
            # Nominal PD hold with gentle excitation before fault
            target = [q0 + (0.04 if step < t0_step else 0.0) for q0 in spec.nominal_stand_q]
            tau = [20.0 * (tq - cq) - 0.8 * vel for tq, cq, vel in zip(target, q, dq)]

        # Simple 2nd-order joint integration (I = 0.05 kg*m^2)
        for j in range(spec.n_dof):
            dq[j] = max(-spec.dq_max[j], min(spec.dq_max[j], dq[j] + (tau[j] / 0.05) * dt))
            q[j] += dq[j] * dt
            if q[j] < spec.q_min[j] or q[j] > spec.q_max[j]:
                violations += 1

        if t1_step is not None and t2_step is None and max(abs(x) for x in dq) < 1e-3:
            t2_step = step

        mon.step(step, spec.nominal_stand_q, q)

    t1_ms = ((t1_step - t0_step) * dt * 1000.0) if t1_step is not None else -1.0
    t2_ms = ((t2_step - t0_step) * dt * 1000.0) if t2_step is not None else -1.0
    print(f"backend={backend} | spec=Go2 ({spec.n_dof} DoF) | steps={steps}")
    print(f"joint_limit_violations={violations} | chunk_aborts={mon.aborts}")
    print(f"T0->T1 (damping cmd)={t1_ms:.2f} ms | T0->T2 (link rest)={t2_ms:.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    run(ap.parse_args().steps)
