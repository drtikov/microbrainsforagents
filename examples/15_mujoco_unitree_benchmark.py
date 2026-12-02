"""Example 15: Closed-Loop Unitree Go2 Benchmark (Real MuJoCo 3.x Floating-Base MJCF + Rigid-Body Fallback).

Exercises ``RoboticsIntelligenceLayer.from_unitree("Go2")`` + ``ChunkDriftMonitor``
on a floating-base 12-DoF quadruped in MuJoCo 3.x (when installed, falling back to
a pure-Python 12-DoF integrator otherwise):
  - Nominal standing PD hold + gentle hip excitation
  - Injected stale ``LowState`` fault at ``t0_step = 200``
  - Transition to ``DAMPING_STOP`` (kp=0, kd=spec.kd_damping_default, tau_max clamp)
  - Reports T0->T1 (damping command), T0->T2 (joint velocities settled),
    joint-limit violations, min torso height, and chunk drift aborts.

Run: python examples/15_mujoco_unitree_benchmark.py [--steps 400]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.robotics_intelligence_layer import (  # noqa: E402
    ChunkDriftMonitor,
    RoboticsIntelligenceLayer,
)
from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS  # noqa: E402


def _build_go2_mjcf(spec) -> str:
    legs = (
        ("FR", 0.19, -0.13),
        ("FL", 0.19, 0.13),
        ("RR", -0.19, -0.13),
        ("RL", -0.19, 0.13),
    )
    bodies = []
    actuators = []
    idx = 0
    for leg, x, y in legs:
        hip_lo, hip_hi = spec.q_min[idx], spec.q_max[idx]
        th_lo, th_hi = spec.q_min[idx + 1], spec.q_max[idx + 1]
        ca_lo, ca_hi = spec.q_min[idx + 2], spec.q_max[idx + 2]
        j_hip = f"{leg}_hip"
        j_th = f"{leg}_thigh"
        j_ca = f"{leg}_calf"
        bodies.append(
            f"""
      <body name="{leg}_hip_body" pos="{x} {y} 0">
        <inertial pos="0 0 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
        <joint name="{j_hip}" type="hinge" axis="1 0 0" limited="true" range="{hip_lo} {hip_hi}" damping="0.6"/>
        <geom type="capsule" fromto="0 0 0 0 {0.06 if y > 0 else -0.06} 0" size="0.025" contype="0" conaffinity="0"/>
        <body name="{leg}_thigh_body" pos="0 {0.07 if y > 0 else -0.07} 0">
          <inertial pos="0 0 -0.1" mass="1.1" diaginertia="0.005 0.005 0.002"/>
          <joint name="{j_th}" type="hinge" axis="0 1 0" limited="true" range="{th_lo} {th_hi}" damping="0.8"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.21" size="0.024" contype="0" conaffinity="0"/>
          <body name="{leg}_calf_body" pos="0 0 -0.21">
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.002 0.002 0.001"/>
            <joint name="{j_ca}" type="hinge" axis="0 1 0" limited="true" range="{ca_lo} {ca_hi}" damping="0.5"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.21" size="0.018" contype="0" conaffinity="0"/>
            <geom name="{leg}_foot" type="sphere" pos="0 0 -0.21" size="0.022" friction="0.9 0.005 0.0001"/>
          </body>
        </body>
      </body>"""
        )
        for jname, tmax in zip((j_hip, j_th, j_ca), spec.tau_max[idx:idx + 3]):
            actuators.append(f'    <motor name="m_{jname}" joint="{jname}" ctrllimited="true" ctrlrange="-{tmax} {tmax}"/>')
        idx += 3

    return f"""<mujoco model="go2_safety_bench">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.005 0.0001" contype="1" conaffinity="1"/>
    <body name="trunk" pos="0 0 0.355">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="7.0" diaginertia="0.08 0.14 0.16"/>
      <geom type="box" size="0.18 0.09 0.055" contype="2" conaffinity="1"/>
{''.join(bodies)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>"""


def run(steps: int = 900) -> dict:
    spec = UNITREE_ROBOT_SPECS["go2"]
    ril = RoboticsIntelligenceLayer.from_unitree("Go2", max_state_age_ms=25.0)
    mon = ChunkDriftMonitor(initial_q_hat=0.08)

    dt = 0.002  # 500 Hz
    t0_step = min(200, max(10, steps // 2))
    t1_step = None
    t2_step = None
    violations = 0
    min_base_z = math.inf

    try:
        import mujoco
        has_mj = True
    except Exception:
        mujoco = None
        has_mj = False

    if has_mj:
        backend = f"mujoco-{mujoco.__version__}-floating-mjcf"
        model = mujoco.MjModel.from_xml_string(_build_go2_mjcf(spec))
        data = mujoco.MjData(model)
        data.qpos[0:7] = [0.0, 0.0, 0.355, 1.0, 0.0, 0.0, 0.0]
        data.qpos[7:7 + spec.n_dof] = spec.nominal_stand_q
        mujoco.mj_forward(model, data)

        for step in range(steps):
            now_s = step * dt
            q = [float(x) for x in data.qpos[7:7 + spec.n_dof]]
            dq = [float(x) for x in data.qvel[6:6 + spec.n_dof]]
            qw, qx, qy, qz = [float(x) for x in data.qpos[3:7]]
            tilt_rad = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy))))
            min_base_z = min(min_base_z, float(data.qpos[2]))

            obs_at = (t0_step - 1) * dt if step >= t0_step else now_s - 0.002
            plan = [{"q": q, "dq": dq, "tau": [0.5] * spec.n_dof, "tilt_rad": tilt_rad}]
            v = ril.review(plan, state_observed_at_s=obs_at, confidence=0.9, now_s=now_s)

            if not v.admitted:
                if t1_step is None:
                    t1_step = step
                tau = [-kd * vel for kd, vel in zip(spec.kd_damping_default, dq)]
            else:
                target = [q0 + (0.02 if step < t0_step else 0.0) for q0 in spec.nominal_stand_q]
                tau = [45.0 * (tq - cq) - 2.0 * vel for tq, cq, vel in zip(target, q, dq)]

            for j in range(spec.n_dof):
                tmax = spec.tau_max[j]
                data.ctrl[j] = max(-tmax, min(tmax, tau[j]))
                if q[j] < spec.q_min[j] - 1e-4 or q[j] > spec.q_max[j] + 1e-4:
                    violations += 1

            mujoco.mj_step(model, data)
            dq_after = [float(x) for x in data.qvel[6:6 + spec.n_dof]]
            if t1_step is not None and t2_step is None and max(abs(x) for x in dq_after) < 0.25:
                t2_step = step
            mon.step(step, spec.nominal_stand_q, q)
    else:
        backend = "rigid_body_pd_fallback"
        q = list(spec.nominal_stand_q)
        dq = [0.0] * spec.n_dof
        min_base_z = 0.34
        for step in range(steps):
            now_s = step * dt
            obs_at = (t0_step - 1) * dt if step >= t0_step else now_s - 0.002
            plan = [{"q": q, "dq": dq, "tau": [0.5] * spec.n_dof, "tilt_rad": 0.05}]
            v = ril.review(plan, state_observed_at_s=obs_at, confidence=0.9, now_s=now_s)
            if not v.admitted:
                if t1_step is None:
                    t1_step = step
                tau = [-kd * vel for kd, vel in zip(spec.kd_damping_default, dq)]
            else:
                target = [q0 + (0.04 if step < t0_step else 0.0) for q0 in spec.nominal_stand_q]
                tau = [20.0 * (tq - cq) - 0.8 * vel for tq, cq, vel in zip(target, q, dq)]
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
    summary = {
        "backend": backend,
        "steps": steps,
        "joint_limit_violations": violations,
        "chunk_aborts": mon.aborts,
        "min_base_z_m": round(min_base_z, 4),
        "t0_to_t1_ms": round(t1_ms, 2),
        "t0_to_t2_ms": round(t2_ms, 2),
    }
    print(f"backend={backend} | spec=Go2 ({spec.n_dof} DoF) | steps={steps}")
    print(f"joint_limit_violations={violations} | chunk_aborts={mon.aborts} | min_base_z={min_base_z:.3f} m")
    print(f"T0->T1 (damping cmd)={t1_ms:.2f} ms | T0->T2 (link rest)={t2_ms:.2f} ms")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    run(ap.parse_args().steps)
