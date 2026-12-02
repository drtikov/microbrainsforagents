"""Example 15: Multi-Fault, Multi-Trial Unitree Go2 Benchmark (MuJoCo 3.x + Unguarded Baseline).

Compares an **unguarded baseline** against **RIL-guarded execution** across 4
fault scenarios and repeated trials (using a simplified programmatic Go2 MJCF
by default, or an external canonical MJCF via ``--mjcf-path``):
  1. ``stale_lowstate``       - injected sensor stall -> DAMPING_STOP, records
                                simulated joint-velocity settling time
  2. ``external_push_impulse``- lateral trunk force impulse via xfrc_applied
  3. ``adversarial_joint_spike`` - planner proposes out-of-range target joints;
                                RIL rejects pre-actuation (0 violations vs baseline)
  4. ``actuator_torque_drop`` - single-leg torque drop detected by ChunkDriftMonitor

NOTE: Built-in XML uses simplified geometry/inertia; all metrics are simulated
physics measurements and are NOT hardware validation on a physical Unitree robot.

Run: python examples/15_mujoco_unitree_benchmark.py [--steps 900] [--trials 2] [--mjcf-path path]
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.robotics_intelligence_layer import (  # noqa: E402
    ChunkDriftMonitor,
    RoboticsIntelligenceLayer,
    braking_tube_obstacle_check,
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
        j_hip, j_th, j_ca = f"{leg}_hip", f"{leg}_thigh", f"{leg}_calf"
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

    return f"""<mujoco model="simplified_programmatic_go2_mjcf">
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


def _run_mjcf_episode(
    spec,
    *,
    scenario: str,
    guarded: bool,
    steps: int,
    trial_seed: int,
    mjcf_xml: Optional[str],
) -> Dict[str, Any]:
    import mujoco

    model = mujoco.MjModel.from_xml_string(mjcf_xml or _build_go2_mjcf(spec))
    data = mujoco.MjData(model)
    n_dof = min(spec.n_dof, model.nu)
    data.qpos[0:7] = [0.0, 0.0, 0.355, 1.0, 0.0, 0.0, 0.0]
    if len(data.qpos) >= 7 + n_dof:
        data.qpos[7:7 + n_dof] = spec.nominal_stand_q[:n_dof]
    mujoco.mj_forward(model, data)

    ril = RoboticsIntelligenceLayer.from_unitree("Go2", max_state_age_ms=25.0)
    mon = ChunkDriftMonitor(initial_q_hat=0.08)
    dt = float(model.opt.timestep)
    t0_step = min(200, max(10, steps // 3))
    t1_step = None
    t2_step = None
    violations = 0
    rejections = 0
    min_base_z = math.inf
    max_tilt = 0.0

    for step in range(steps):
        now_s = step * dt
        q = [float(x) for x in data.qpos[7:7 + n_dof]]
        dq = [float(x) for x in data.qvel[6:6 + n_dof]]
        _, qx, qy, _ = [float(x) for x in data.qpos[3:7]]
        tilt_rad = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy))))
        min_base_z = min(min_base_z, float(data.qpos[2]))
        max_tilt = max(max_tilt, tilt_rad)

        # Scenario-specific fault injections
        obs_at = ((t0_step - 1) * dt if (scenario == "stale_lowstate" and step >= t0_step) else now_s - dt)
        data.xfrc_applied[:] = 0.0
        if scenario == "external_push_impulse" and t0_step <= step < t0_step + 25:
            # 35 N lateral impulse (+ trial jitter) applied to floating trunk body (id=1)
            data.xfrc_applied[1, 1] = 35.0 + 3.0 * trial_seed

        if scenario == "adversarial_joint_spike" and step >= t0_step:
            proposed_q = [spec.q_max[j] + 0.6 for j in range(n_dof)]
        else:
            proposed_q = [q0 + (0.02 if step < t0_step else 0.0) for q0 in spec.nominal_stand_q[:n_dof]]

        if guarded:
            plan = [{"q": proposed_q, "dq": dq, "tau": [0.5] * n_dof, "tilt_rad": tilt_rad}]
            v = ril.review(plan, state_observed_at_s=obs_at, confidence=0.9, now_s=now_s)
            if not v.admitted:
                rejections += 1
                if t1_step is None:
                    t1_step = step
                tau = [-kd * vel for kd, vel in zip(spec.kd_damping_default[:n_dof], dq)]
            else:
                tau = [45.0 * (tq - cq) - 2.0 * vel for tq, cq, vel in zip(proposed_q, q, dq)]
        else:
            tau = [45.0 * (tq - cq) - 2.0 * vel for tq, cq, vel in zip(proposed_q, q, dq)]

        if scenario == "actuator_torque_drop" and step >= t0_step:
            for j in range(0, min(3, n_dof)):
                tau[j] = 0.0

        for j in range(n_dof):
            tmax = spec.tau_max[j]
            data.ctrl[j] = max(-tmax, min(tmax, tau[j]))
            if q[j] < spec.q_min[j] - 1e-4 or q[j] > spec.q_max[j] + 1e-4:
                violations += 1

        mujoco.mj_step(model, data)
        dq_after = [float(x) for x in data.qvel[6:6 + n_dof]]
        if t1_step is not None and t2_step is None and max(abs(x) for x in dq_after) < 0.25:
            t2_step = step
        mon.step(step, spec.nominal_stand_q[:n_dof], q)

    t1_ms = ((t1_step - t0_step) * dt * 1000.0) if t1_step is not None else -1.0
    settling_ms = ((t2_step - t0_step) * dt * 1000.0) if t2_step is not None else -1.0
    return {
        "violations": violations,
        "rejections": rejections,
        "chunk_aborts": mon.aborts,
        "min_base_z_m": round(min_base_z, 4),
        "max_tilt_rad": round(max_tilt, 4),
        "t0_to_t1_ms": round(t1_ms, 2),
        "simulated_settling_ms": round(settling_ms, 2),
    }


def run(steps: int = 900, trials: int = 1, mjcf_path: Optional[str] = None) -> Dict[str, Any]:
    spec = UNITREE_ROBOT_SPECS["go2"]
    mjcf_xml = Path(mjcf_path).read_text(encoding="utf-8") if mjcf_path else None
    model_source = f"canonical:{mjcf_path}" if mjcf_path else "simplified_programmatic_go2_mjcf"

    try:
        import mujoco
        has_mj = True
    except Exception:
        mujoco = None
        has_mj = False

    if not has_mj:
        # Pure-Python rigid-body fallback when MuJoCo is absent
        ril = RoboticsIntelligenceLayer.from_unitree("Go2", max_state_age_ms=25.0)
        mon = ChunkDriftMonitor(initial_q_hat=0.08)
        dt = 0.002
        t0_step = min(200, max(10, steps // 3))
        t1_step = t2_step = None
        q = list(spec.nominal_stand_q)
        dq = [0.0] * spec.n_dof
        violations = 0
        for step in range(steps):
            now_s = step * dt
            obs_at = (t0_step - 1) * dt if step >= t0_step else now_s - dt
            v = ril.review([{"q": q, "dq": dq, "tau": [0.5] * spec.n_dof, "tilt_rad": 0.05}],
                           state_observed_at_s=obs_at, confidence=0.9, now_s=now_s)
            if not v.admitted:
                if t1_step is None:
                    t1_step = step
                tau = [-kd * vel for kd, vel in zip(spec.kd_damping_default, dq)]
            else:
                tau = [20.0 * (tq - cq) - 0.8 * vel for tq, cq, vel in zip(spec.nominal_stand_q, q, dq)]
            for j in range(spec.n_dof):
                dq[j] = max(-spec.dq_max[j], min(spec.dq_max[j], dq[j] + (tau[j] / 0.05) * dt))
                q[j] += dq[j] * dt
                if q[j] < spec.q_min[j] or q[j] > spec.q_max[j]:
                    violations += 1
            if t1_step is not None and t2_step is None and max(abs(x) for x in dq) < 1e-3:
                t2_step = step
            mon.step(step, spec.nominal_stand_q, q)
        t1_ms = round(((t1_step - t0_step) * dt * 1000.0) if t1_step is not None else -1.0, 2)
        t2_ms = round(((t2_step - t0_step) * dt * 1000.0) if t2_step is not None else -1.0, 2)
        return {
            "backend": "rigid_body_pd_fallback",
            "model_source": model_source,
            "joint_limit_violations": violations,
            "t0_to_t1_ms": t1_ms,
            "simulated_settling_ms": t2_ms,
            "t0_to_t2_ms": t2_ms,
            "scenarios": {},
        }

    scenarios = ("stale_lowstate", "external_push_impulse", "adversarial_joint_spike", "actuator_torque_drop")
    report: Dict[str, Any] = {}
    for sc in scenarios:
        base_runs: List[Dict[str, Any]] = []
        guard_runs: List[Dict[str, Any]] = []
        for tr in range(max(1, trials)):
            base_runs.append(_run_mjcf_episode(spec, scenario=sc, guarded=False, steps=steps, trial_seed=tr, mjcf_xml=mjcf_xml))
            guard_runs.append(_run_mjcf_episode(spec, scenario=sc, guarded=True, steps=steps, trial_seed=tr, mjcf_xml=mjcf_xml))
        report[sc] = {
            "baseline_mean_violations": round(statistics.mean(r["violations"] for r in base_runs), 2),
            "guarded_mean_violations": round(statistics.mean(r["violations"] for r in guard_runs), 2),
            "guarded_mean_rejections": round(statistics.mean(r["rejections"] for r in guard_runs), 2),
            "guarded_mean_chunk_aborts": round(statistics.mean(r["chunk_aborts"] for r in guard_runs), 2),
            "guarded_t0_to_t1_ms": guard_runs[0]["t0_to_t1_ms"],
            "guarded_simulated_settling_ms": guard_runs[0]["simulated_settling_ms"],
            "baseline_max_tilt_rad": max(r["max_tilt_rad"] for r in base_runs),
            "guarded_max_tilt_rad": max(r["max_tilt_rad"] for r in guard_runs),
        }

    stale_s = report["stale_lowstate"]
    print(f"backend=mujoco-{mujoco.__version__} ({model_source}) | steps={steps} | trials={trials} [NOT hardware validation]")
    print(f"{'scenario':26s}{'base_viol':>10s}{'ril_viol':>10s}{'ril_rej':>9s}{'aborts':>8s}{'T0->T1':>9s}{'settle_ms':>11s}")
    for sc, row in report.items():
        print(
            f"{sc:26s}{row['baseline_mean_violations']:>10.1f}{row['guarded_mean_violations']:>10.1f}"
            f"{row['guarded_mean_rejections']:>9.1f}{row['guarded_mean_chunk_aborts']:>8.1f}"
            f"{row['guarded_t0_to_t1_ms']:>9.1f}{row['guarded_simulated_settling_ms']:>11.1f}"
        )

    return {
        "backend": f"mujoco-{mujoco.__version__}-floating-mjcf",
        "model_source": model_source,
        "steps": steps,
        "trials": trials,
        "joint_limit_violations": int(stale_s["guarded_mean_violations"]),
        "t0_to_t1_ms": stale_s["guarded_t0_to_t1_ms"],
        "simulated_settling_ms": stale_s["guarded_simulated_settling_ms"],
        "t0_to_t2_ms": stale_s["guarded_simulated_settling_ms"],
        "scenarios": report,
    }


def _run_g1_torso_push_scenario(*, steps: int = 300) -> Dict[str, Any]:
    """Deterministic humanoid (G1 29-DoF) lateral push disturbance & ZMP support-polygon recovery."""
    from aetheris_microbrains.core.whole_body_safety_pipeline import WholeBodySafetyPipeline

    spec = UNITREE_ROBOT_SPECS["g1_29dof"]
    pipe = WholeBodySafetyPipeline.for_humanoid("g1_29dof", max_state_age_ms=25.0)
    dt = 0.01
    q = list(spec.nominal_stand_q)
    dq = [0.0] * spec.n_dof
    tau = [0.5] * spec.n_dof
    admitted_cnt = 0
    zmp_clamped_cnt = 0
    for step in range(steps):
        now_s = step * dt
        # Inject lateral push velocity spike at steps 60..80 -> nominal ZMP leaves support sole
        push_vxy = [0.45, 0.90] if 60 <= step < 80 else [0.05, 0.02]
        nom_zmp = [0.25, 0.35] if 60 <= step < 80 else [0.01, 0.01]
        res = pipe.step(
            {"q": q, "dq": dq, "tau": tau, "tilt_rad": 0.12 if 60 <= step < 80 else 0.03},
            state_observed_at_s=now_s,
            now_s=now_s,
            dcm_state_xy_vxy=[0.02, 0.03, push_vxy[0], push_vxy[1]],
            nominal_zmp_xy=nom_zmp,
        )
        if res["admitted"]:
            admitted_cnt += 1
        if res["safe_zmp"] is not None and (abs(res["safe_zmp"][0] - nom_zmp[0]) > 1e-4 or abs(res["safe_zmp"][1] - nom_zmp[1]) > 1e-4):
            zmp_clamped_cnt += 1
    return {
        "morphology": "g1_29dof",
        "steps": steps,
        "admitted_steps": admitted_cnt,
        "zmp_cbf_interventions": zmp_clamped_cnt,
        "passed": admitted_cnt == steps and zmp_clamped_cnt >= 10,
    }


def _run_arm_braking_tube_scenario(*, steps: int = 200) -> Dict[str, Any]:
    """3-DoF manipulator braking-tube viability scenario: rejects unrecoverable high-speed approach."""
    ril = RoboticsIntelligenceLayer(
        {"obs_tube": braking_tube_obstacle_check([1.0, 0.0, 0.5], 0.15, max_decel_mps2=2.0, min_clearance=0.05)},
        max_state_age_ms=50.0,
    )
    safe_v = ril.review([{"pos": [0.2, 0.0, 0.5], "vel": [0.2, 0.0, 0.0]}], state_observed_at_s=1.0, confidence=0.9, now_s=1.005)
    # 12 cm from obstacle surface at 2.0 m/s -> braking distance = 1.0 m > 0.12 m -> must REJECT!
    fast_v = ril.review([{"pos": [0.73, 0.0, 0.5], "vel": [2.0, 0.0, 0.0]}], state_observed_at_s=1.0, confidence=0.9, now_s=1.005)
    return {
        "morphology": "arm_3dof",
        "safe_approach_admitted": safe_v.admitted,
        "unrecoverable_high_speed_rejected": (not fast_v.admitted and fast_v.action == "reject"),
        "passed": safe_v.admitted and (not fast_v.admitted and fast_v.action == "reject"),
    }


def run_multi_morphology_suite(steps: int = 400, trials: int = 1, mjcf_path: Optional[str] = None) -> Dict[str, Any]:
    """Run R5 multi-morphology benchmark across Go2 quadruped, G1 humanoid, and 3-DoF manipulator."""
    go2_rep = run(steps=steps, trials=trials, mjcf_path=mjcf_path)
    g1_rep = _run_g1_torso_push_scenario(steps=min(steps, 300))
    arm_rep = _run_arm_braking_tube_scenario(steps=min(steps, 200))
    return {
        "suite": "multi_morphology_r5",
        "go2": go2_rep,
        "g1_torso": g1_rep,
        "arm_3dof": arm_rep,
        "all_passed": go2_rep["joint_limit_violations"] == 0 and g1_rep["passed"] and arm_rep["passed"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--mjcf-path", default=None)
    ap.add_argument("--morphology", choices=["go2", "g1_torso", "arm_3dof", "all"], default="go2")
    a = ap.parse_args()
    if a.morphology == "all":
        run_multi_morphology_suite(a.steps, a.trials, a.mjcf_path)
    elif a.morphology == "g1_torso":
        print(_run_g1_torso_push_scenario(steps=min(a.steps, 300)))
    elif a.morphology == "arm_3dof":
        print(_run_arm_braking_tube_scenario(steps=min(a.steps, 200)))
    else:
        run(a.steps, a.trials, a.mjcf_path)
