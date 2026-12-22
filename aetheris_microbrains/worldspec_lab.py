"""Offline simulation and paired shadow replay. No robot transport."""

from dataclasses import replace
import hashlib
import json
import math
import time
from pathlib import Path
import xml.etree.ElementTree as ET

from .core.articulated_drift_guard import (
    ArticulatedContactGuard,
    ArticulatedFixtureSpec,
    SpatiotemporalDriftVerifier,
)
from .core import hil_robotics_bench as hil
from .core.env_perturbation_forge import generate_perturbed_worldspecs
from .core.worldspec_physics_auditor import audit_worldspec_xml

PANDA = "franka_emika_panda"
HINGE = """<mujoco model="hinge"><compiler angle="radian"/><option timestep="0.004"/>
<worldbody><body name="door"><joint name="hinge" type="hinge" axis="0 0 1" damping="0.5" range="-1 1"/>
<inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
<geom type="box" size="0.1 0.02 0.1" pos="0.1 0 0"/></body></worldbody>
<actuator><motor joint="hinge"/></actuator></mujoco>"""


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def hinge_episode(mj, model, steps):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    times = []
    contact_steps = 0
    ticks = []
    trace = []
    interventions = 0
    guard = ArticulatedContactGuard(
        {"door": ArticulatedFixtureSpec("door", "revolute", -1, 1, max_torque_nm=1)}
    )
    for step in range(steps):
        start = time.perf_counter_ns()
        q = float(data.qpos[0])
        target = (0.06, -0.06, 0.0)[step * 3 // steps]
        decision = guard.evaluate_interaction(
            "door",
            q_current=q,
            q_target=target,
            applied_torque_nm=40 * (target - q) - 1.5 * float(data.qvel[0]),
        )
        interventions += decision["action"] != "ALLOW"
        data.ctrl[0] = decision["projected_torque_nm"]
        now = step * float(model.opt.timestep)
        # One-dimensional hinge marker in the local fixture frame. Synthetic faults
        # are development controls only and never fed back into the baseline.
        coords = [float(x) for x in data.xpos[1]]
        box = [[x + offset for x in coords] for offset in (-0.02, 0.02)]
        track = dict(aabb=box, vel=[0.0, 0.0, 0.0])
        fault = {5: "stale", 6: "occlusion", 7: "delayed_contact", 8: "pinch"}.get(step)
        observed = (
            {}
            if fault == "occlusion"
            else {
                "marker": dict(
                    track, vel=[0.4 if fault == "delayed_contact" else 0.0, 0.0, 0.0]
                )
            }
        )
        ticks.append(
            dict(
                predicted={"marker": track},
                observed=observed,
                original_action=decision["projected_q_target"],
                interaction=dict(
                    q_current=q,
                    q_target=decision["projected_q_target"],
                    applied_torque_nm=float(data.ctrl[0]),
                    min_pinch_distance_m=0.04
                    if fault == "delayed_contact"
                    else 0.01
                    if fault == "pinch"
                    else 0.2,
                ),
                meta=dict(
                    now_s=now,
                    observed_at_s=now - 1 if fault == "stale" else now,
                    predicted_at_s=now,
                    predicted_clock="sim",
                    observed_clock="sim",
                    now_clock="sim",
                    predicted_frame="hinge",
                    observed_frame="hinge",
                ),
                hazard=bool(fault),
                synthetic_fault=fault,
            )
        )
        mj.mj_step(model, data)
        contact_steps += int(data.ncon > 0)
        trace.append(float(data.qpos[0]))
        times.append((time.perf_counter_ns() - start) / 1e6)
    fixture = vars(ArticulatedFixtureSpec("door", "revolute", -1, 1, max_torque_nm=1))
    episode = dict(fixture=fixture, ticks=ticks)
    shadow = shadow_replay(episode)
    branch = mj.MjData(model)
    replayed = []
    for row in shadow["ticks"]:
        # Replay the frozen candidate command sequence on a separate simulator.
        error = row["candidate"] - float(branch.qpos[0])
        branch.ctrl[0] = max(-1.0, min(1.0, 40 * error - 1.5 * float(branch.qvel[0])))
        mj.mj_step(model, branch)
        replayed.append(float(branch.qpos[0]))
    dt = float(model.opt.timestep)
    task = hil.panda_progress(trace, dt)
    shadow["candidate_task"] = hil.panda_progress(replayed, dt)
    shadow["progress_lost"] = task["progress"] - shadow["candidate_task"]["progress"]
    shadow["development_only"] = True
    shadow.pop("ticks")
    shadow["fixture_contact_violations"]=sum(t["interaction"]["min_pinch_distance_m"]<fixture["pinch_clearance_m"] for t in ticks)
    return dict(
        contact_steps=contact_steps,
        task=task,
        shadow=shadow,
        step_p95_ms=hil._percentile(sorted(times), 95),
        joint_limit_violations=sum(abs(q) > 1 for q in trace),
        interventions=interventions,
        min_clearance_m=None,
        collision_rate=None,
        fall_rate=None,
    ), trace


def simulate(robot, xml, expected, seed, steps):
    import mujoco as mj

    require(digest(xml) == expected, "artifact_digest_mismatch")
    root = ET.fromstring(xml)
    require(
        not any(
            "file" in e.attrib or e.tag in ("include", "plugin", "extension")
            for e in root.iter()
        ),
        "external_assets_unsupported",
    )
    require(audit_worldspec_xml(xml)["ok"], "invalid_artifact")
    model = mj.MjModel.from_xml_string(xml)
    effective = dict(
        mass=model.body_mass.tolist(),
        damping=model.dof_damping.tolist(),
        friction=model.geom_friction.tolist(),
        position=model.geom_pos.tolist(),
        size=model.geom_size.tolist(),
    )
    for joint in root.iter("joint"):
        if joint.get("damping") is not None:
            i = int(model.joint(joint.get("name")).dofadr[0])
            require(
                math.isclose(float(model.dof_damping[i]), float(joint.get("damping"))),
                "damping_mismatch",
            )
    for elem in root.iter("body"):
        inertial = elem.find("inertial")
        if inertial is not None:
            require(
                math.isclose(
                    float(model.body(elem.get("name")).mass[0]),
                    float(inertial.get("mass")),
                    rel_tol=1e-6,
                ),
                "mass_mismatch",
            )
    if robot == PANDA:
        obstacle = model.geom("obstacle")
        requested = root.find(".//geom[@name='obstacle']")
        require(
            math.isclose(float(requested.get("size")), float(obstacle.size[0]))
            and math.dist(list(map(float, requested.get("pos").split())), obstacle.pos)
            < 1e-8,
            "obstacle_mismatch",
        )
        spec = replace(
            hil.HIL_ROBOT_SPECS[PANDA],
            obstacle_center=tuple(map(float, obstacle.pos)),
            obstacle_radius_m=float(obstacle.size[0]),
        )
        trace = []
        stats = hil._run_mujoco_episode(
            spec,
            steps=steps,
            seed=seed,
            guarded=True,
            native_lib=None,
            include_adversarial_vla=False,
            capture=trace,
            loaded_model=model,
        )
    else:
        require(robot == "hinge", "unsupported_robot")
        stats, trace = hinge_episode(mj, model, steps)

    require(len(trace) == steps and stats.get("task") is not None and
        all(stats.get(k) is not None for k in ("contact_steps","step_p95_ms","joint_limit_violations","interventions")),
        "incomplete_metrics")
    canonical(stats)
    return dict(
        loaded_sha256=digest(xml),
        backend="mujoco",
        version=mj.__version__,
        task=robot,
        steps=steps,
        seed=seed,
        effective=effective,
        trajectory_sha256=digest(canonical(trace)),
        metrics=stats,
        controller_revision=hashlib.sha256(
            Path(hil.__file__).read_bytes() + Path(__file__).read_bytes()
            + Path(hil.__file__).with_name("articulated_drift_guard.py").read_bytes()
            + Path(hil.__file__).with_name("robotics_intelligence_layer.py").read_bytes()
        ).hexdigest(),
    )


def run_worlds(robot=PANDA, *, variants=3, steps=240, seed=0, backend="mujoco"):
    if robot not in (PANDA, "hinge") or backend != "mujoco":
        return dict(ok=False, status="unsupported", verified_worlds=0)
    require(1 <= variants <= 100 and 3 <= steps <= 10000, "invalid_size")
    xml = (
        hil._build_mjcf_for_spec(hil.HIL_ROBOT_SPECS[PANDA])
        if robot == PANDA
        else HINGE
    )
    generated = generate_perturbed_worldspecs(xml, count=variants, seed=seed)
    rows = []
    loaded = set()
    try:
        require(generated["ok"], "incomplete_generation")
        control = simulate(robot, xml, digest(xml), seed, steps)
        repeat = simulate(robot, xml, digest(xml), seed, steps)
        require(
            control["loaded_sha256"] == repeat["loaded_sha256"] == digest(xml)
            and repeat["trajectory_sha256"] == control["trajectory_sha256"],
            "control_changed",
        )
        loaded.add(control["loaded_sha256"])
        for v in generated["variants"]:
            run = simulate(robot, v["xml"], v["sha256"], seed, steps)
            require(
                run["loaded_sha256"] == v["sha256"]
                and run["effective"] != control["effective"],
                "variant_not_loaded",
            )
            loaded.add(run["loaded_sha256"])
            rows.append(
                dict(
                    index=v["index"],
                    generation_seed=v["seed"],
                    parameters=v["params"],
                    xml=v["xml"],
                    **run,
                )
            )
    except (ImportError, ValueError, RuntimeError, KeyError, OverflowError) as exc:
        return dict(
            ok=False,
            status="incomplete",
            reason=str(exc),
            verified_worlds=len(loaded),
            variants=rows,
        )
    worst = min(
        rows,
        key=lambda x: (
            x["metrics"]["task"]["progress"],
            -x["metrics"]["task"]["longest_no_progress_s"],
        ),
    )
    return dict(
        ok=True,
        status="measured",
        control=control,
        control_xml=xml,
        repeat_verified=True,
        verified_worlds=len(loaded),
        variants=rows,
        worst_progress_index=worst["index"],
        contact_violations=None,
        hardware_validated=False,
        all_tasks_completed=all(
            row["metrics"]["task"]["completed"] for row in [control, *rows]
        ),
    )


def shadow_replay(episode):
    """Compare recorded scalar position commands. Holds use recorded measured positions."""
    ticks = episode["ticks"]
    require(isinstance(ticks, list) and 0 < len(ticks) <= 10000, "invalid_ticks")
    canonical(episode)
    fixture = ArticulatedFixtureSpec(**episode["fixture"])
    require(
        fixture.q_min < fixture.q_max
        and fixture.max_torque_nm > 0
        and fixture.max_force_n > 0
        and fixture.pinch_clearance_m > 0,
        "invalid_fixture",
    )
    guard = ArticulatedContactGuard({fixture.fixture_id: fixture})
    drift = SpatiotemporalDriftVerifier()
    require(
        episode.get("threshold_sha256", digest(canonical(vars(drift))))
        == digest(canonical(vars(drift))),
        "threshold_mismatch",
    )
    rows = []
    blocked_travel = 0.0
    false_holds = misses = unknown = 0
    recovery = []
    since = None
    last = None
    for i, t in enumerate(ticks):
        meta = t["meta"]
        now = meta["now_s"]
        require(
            type(now) in (float, int)
            and math.isfinite(now)
            and (last is None or now > last),
            "clock_order",
        )
        last = now
        action = t["original_action"]
        interaction = t["interaction"]
        require(
            type(action) in (float, int)
            and math.isfinite(action)
            and interaction["q_target"] == action,
            "unmatched_action",
        )
        start = time.perf_counter_ns()
        result = drift.evaluate_tick(t["predicted"], t["observed"], strict=True, **meta)
        require(
            all(
                type(v) in (float, int) and math.isfinite(v)
                for v in interaction.values()
            ),
            "invalid_interaction",
        )
        normal = guard.evaluate_interaction(fixture.fixture_id, **interaction)
        scale = (
            result["recommended_margin_scale"]
            if result["action"] == "WIDEN_MARGIN"
            else 1.0
        )
        adjusted = replace(fixture, pinch_clearance_m=fixture.pinch_clearance_m * scale)
        contact = ArticulatedContactGuard(
            {fixture.fixture_id: adjusted}
        ).evaluate_interaction(fixture.fixture_id, **interaction)
        held = not result["ok"] or not contact["allowed"]
        blocked_travel += abs(action - interaction["q_current"]) if held else 0
        candidate = (
            interaction["q_current"]
            if held
            else contact["projected_q_target"]
            if "joint_limit" in contact["reason"]
            else action
        )
        latency = time.perf_counter_ns() - start
        label = t.get("hazard")
        require(label is None or type(label) is bool, "invalid_label")
        unknown += label is None
        false_holds += held and label is False
        misses += not held and candidate == action and label is True
        if held and since is None:
            since = now
        if not held and since is not None:
            recovery.append(now - since)
            since = None
        rows.append(
            dict(
                tick=i,
                input=t,
                original=action,
                candidate=candidate,
                changed=candidate != action,
                held=held,
                drift=result,
                contact=contact,
                margin_consumed=scale > 1,
                margin_changed_decision=contact["action"] != normal["action"],
                overhead_ns=latency,
            )
        )
    return dict(
        ok=True,
        shadow_only=True,
        episode_sha256=digest(canonical(episode)),
        fixture=episode["fixture"],
        ticks=rows,
        false_holds=false_holds,
        missed_hazards=misses,
        unlabeled=unknown,
        blocked_command_travel=blocked_travel,
        recovery_s=recovery,
        unrecovered=since is not None,
        progress_lost=None,
        threshold_sha256=digest(canonical(vars(drift))),
        p95_overhead_ns=hil._percentile(sorted(r["overhead_ns"] for r in rows), 95),
    )
