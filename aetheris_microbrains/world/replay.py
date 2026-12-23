"""Offline one-factor diagnostics. Never forward a replayed command."""

from collections import Counter

from . import simulation as sim
from .evidence import digest, encode
from ..core.robotics_runtime_factory import build_hardened_stack


def vector_match(left, right, tolerance=1e-6):
    if left is None or right is None:
        return "unavailable"
    if len(left) != len(right):
        return "mismatched"
    return (
        "matched"
        if all(abs(a - b) <= tolerance for a, b in zip(left, right))
        else "mismatched"
    )


def stage_summary(stages, left, right):
    """Only compare efforts on the same clock, joint order and tick."""
    keys = ("clock", "joint_order", "time_s", "units", "mode")
    unavailable = [k for k in keys if left.get(k) is None or right.get(k) is None]
    changed = [k for k in keys if k not in unavailable and left[k] != right[k]]
    first = None
    gaps = []
    for name in (
        "measured_state",
        "target_input",
        "shared_target_review",
        "recovery_aligned",
        "chunk",
        "cbf",
        "final_action",
    ):
        stage = stages.get(name, {})
        if "mismatched" in (stage.get("status"), stage.get("dq")):
            first = name
            break
        if (
            stage.get("status", "unavailable") == "unavailable"
            or stage.get("dq") == "unavailable"
        ):
            gaps.append(name)
    return dict(
        first_comparable_difference=first if not (unavailable or changed) else None,
        earlier_unavailable=gaps,
        missing_metadata=unavailable,
        alignment_errors=changed,
        final_status="unavailable"
        if unavailable or changed
        else stages.get("final_action", {}).get("status", "unavailable"),
    )


def go2(record):
    spec = sim.hil.HIL_ROBOT_SPECS["unitree_go2"]
    n = spec.n_dof
    stacks = {
        key: build_hardened_stack("go2", fixture_id="matched-v1")
        for key in (
            "original",
            "target",
            "timestamp",
            "velocity",
            "confidence",
            "position_mode",
            "aligned",
        )
    }
    ril = sim.hil._build_ril(spec)
    matched = build_hardened_stack("go2", fixture_id="matched-v2")
    recovery = build_hardened_stack("go2", fixture_id="recovery-ablation")
    recovery.pipeline.ril.recovery_hysteresis_steps = ril.recovery_hysteresis_steps
    measured_guard = sim.hil._build_ril(spec)
    full_stack = build_hardened_stack("go2", fixture_id="packet-context")
    # Independent histories preserve recovery state. Only add checks in replay.
    probes = {}
    for key in ("tube", "dwell", "both"):
        probe = build_hardened_stack("go2", fixture_id="probe-" + key)
        if key in ("tube", "both"):
            probe.pipeline.ril.constraints["obstacle_tube"] = ril.constraints[
                "obstacle_tube"
            ]
        if key in ("dwell", "both"):
            probe.pipeline.ril.recovery_hysteresis_steps = ril.recovery_hysteresis_steps
        probes[key] = probe
    rows = []
    for tick, t in enumerate(record.episode.transitions, 1):
        info = t.info
        now = info["time"] + 1
        review = info["review"]
        q, dq = t.obs.vector[:n], t.obs.vector[n:]
        nominal = info["nominal"]
        variants = {}
        for name, stack in stacks.items():
            plan = dict(
                q=list(info["target"] if name in ("target", "aligned") else q),
                dq=list(dq),
                tilt_rad=info["tilt"],
                control_mode="position" if name == "position_mode" else "torque",
            )
            if name in ("velocity", "aligned"):
                plan.update(pos=list(info["pos"]), vel=list(review["velocity"]))
            if name == "original":
                original_plan = dict(plan)
            result = stack.step(
                list(info["pos"]),
                [list(nominal)],
                dt=record.contract.dt,
                now_s=now,
                state_observed_at_s=now
                - (record.contract.dt if name == "timestamp" else info["age"]),
                plan_step=plan,
                pipeline_kwargs=dict(confidence=review["confidence"])
                if name in ("confidence", "aligned")
                else {},
            )
            trace = result["execution"]
            variants[name] = dict(
                reason=trace["reason"],
                allowed=result["allowed"],
                stage=trace["decision_stage"],
                changes=trace["changes"],
                intervened=trace["intervened"],
                action=result["action"],
                revision=trace["config_digest"],
            )
        # Replay the exact benchmark RIL inputs separately before the CBF stage.
        envelope = sim.hil.RoboticsStepEnvelope(
            tuple(q),
            tuple(info["target"]),
            tuple(dq),
            tuple(nominal),
            tuple(info["pos"]),
            tuple(review["velocity"]),
            info["tilt"],
            review["confidence"],
            review["packet_fresh"],
            info["time"] - info["age"],
            info["time"],
        )
        replay = ril.review([envelope.plan(target=True)], **envelope.timing())
        measured = measured_guard.review(
            [envelope.plan(target=False)], **envelope.timing()
        )
        # Compare actual target review inputs before later stack stages alter the command.
        candidate = matched.pipeline.ril.review(
            [envelope.plan(target=True)], **envelope.timing()
        )
        ablation = recovery.pipeline.ril.review(
            [envelope.plan(target=True)], **envelope.timing()
        )
        # Run the existing stack with measured state. The target review is an independent veto.
        state = envelope.plan(target=False)
        state.pop("tau")
        state["control_mode"] = "torque"

        def run_stack(stack):
            return stack.step(
                list(envelope.pos),
                [list(envelope.torque)],
                dt=record.contract.dt,
                now_s=envelope.now + 1,
                state_observed_at_s=envelope.observed + 1,
                plan_step=dict(state),
                pipeline_kwargs=dict(
                    confidence=envelope.confidence, packet_fresh=envelope.packet_fresh
                ),
            )

        full = run_stack(full_stack)
        probes_out = {key: run_stack(stack) for key, stack in probes.items()}
        comparison = dict(
            stack_admitted=full["allowed"],
            stack_execution_reason=full["execution"]["reason"],
            stack_execution_stage=full["execution"]["decision_stage"],
            stack_action=full["action"],
            benchmark_recovery_steps=ril.recovery_hysteresis_steps,
            stack_recovery_steps=matched.pipeline.ril.recovery_hysteresis_steps,
            recovery_reason=ablation.reason,
            recovery_disagreement=(ablation.admitted, ablation.reason)
            != (replay.admitted, replay.reason),
            stage="target_review",
            disposition="matched",
            measured_reason=measured.reason,
            benchmark_reason=replay.reason,
            stack_reason=candidate.reason,
            disagreement=(candidate.admitted, candidate.reason)
            != (replay.admitted, replay.reason),
            both_checks_passed=bool(measured.admitted and candidate.admitted),
            combined_admission=bool(
                measured.admitted and candidate.admitted and full["allowed"]
            ),
        )
        if (replay.admitted, replay.reason) != (review["admitted"], review["reason"]):
            raise ValueError("benchmark replay mismatch")
        base = variants["original"]
        delta = any(
            abs(a - b) > 1e-6
            for a, b in zip(base["action"], info["filtered"], strict=True)
        )
        disagreement = base["intervened"] != info["intervened"]
        unmatched = []
        if q != info["target"]:
            unmatched.append("joint_state_vs_target")
        if not review["packet_fresh"]:
            unmatched.append("packet_flag")
        if review["confidence"] != 0.9:
            unmatched.append("confidence")
        if any(
            original_plan.get(k) != v
            for k, v in (("pos", info["pos"]), ("vel", review["velocity"]))
        ):
            unmatched.append("position_velocity_context")
        execution = full["execution"]
        chunk = full["chunk_result"].get("verified_chunk")
        stages = dict(
            measured_state=dict(
                status=vector_match(q, original_plan.get("q")),
                dq=vector_match(dq, original_plan.get("dq")),
                reason=measured.reason,
            ),
            target_input=dict(status=vector_match(info["target"], original_plan["q"])),
            shared_target_review=dict(
                status="mismatched" if comparison["disagreement"] else "matched"
            ),
            recovery_aligned=dict(
                status="mismatched"
                if comparison["recovery_disagreement"]
                else "matched"
            ),
            chunk=dict(status="unavailable", stack_output=chunk[0] if chunk else None),
            cbf=dict(
                status="unavailable",
                benchmark_input=review["candidate"],
                benchmark_output=info["filtered"],
                backup=review["backup"],
            ),
            final_action=dict(status=vector_match(info["filtered"], full["action"])),
            simulator_input=dict(
                status=vector_match(info["filtered"], t.action.vector)
            ),
        )
        first = next(
            (name for name, stage in stages.items() if stage["status"] == "mismatched"),
            None,
        )
        cause = None
        if stages["final_action"]["status"] == "mismatched":
            cause = "unresolved"
            if (
                not replay.admitted
                and not review["backup"]
                and vector_match(review["candidate"], info["filtered"]) == "matched"
            ):
                if (
                    not full["allowed"]
                    and execution["reason"] == replay.reason
                    and vector_match(full["action"], [0.0] * n) == "matched"
                ):
                    cause = "damping_vs_zero"
                elif (
                    full["allowed"]
                    and vector_match(full["action"], nominal) == "matched"
                ):
                    if (
                        "obstacle_tube" in measured.violated_constraints
                        and probes_out["tube"]["execution"]["reason"]
                        == "constraint_violation"
                        and not probes_out["tube"]["allowed"]
                    ):
                        if probes_out["dwell"]["allowed"]:
                            cause = "obstacle_tube"
                        elif probes_out["dwell"]["execution"]["reason"].startswith(
                            "recovery_hysteresis:"
                        ):
                            cause = "tube_and_dwell_independently_block"
                    elif (
                        replay.reason.startswith("recovery_hysteresis:")
                        and probes_out["both"]["execution"]["reason"] == replay.reason
                        and not probes_out["both"]["allowed"]
                        and probes_out["tube"]["allowed"]
                    ):
                        cause = "recovery_dwell"
        # The fixture maps ordinal columns onto this particular Go2 layout.
        slots = [f"joint{i}" for i in range(n)]
        names = [
            leg + "_" + axis
            for leg in ("FR", "FL", "RR", "RL")
            for axis in ("hip", "thigh", "calf")
        ]
        order = list(full_stack.joint_order)
        frame = dict(
            joint_order=list(record.contract.joints),
            clock=record.contract.clock,
            time_s=info["time"],
            mode="effort",
            units="Nm",
        )
        stack_frame = dict(
            joint_order=slots if order == names else order,
            clock="sim_s" if execution["clock"] == "monotonic" else None,
            time_s=envelope.now,
            mode="effort",
            units=execution["units"].split(",")[-1],
        )
        comparison.update(
            replay_frame=frame,
            stack_frame=stack_frame,
            stack_joint_names=order,
            stack_clock_offset_s=1,
            alignment=stage_summary(stages, frame, stack_frame),
            backend=record.episode.env,
            packet_fresh=review["packet_fresh"],
            obstacle_context=dict(position=info["pos"], velocity=review["velocity"]),
            controller_mode=full["rta_mode"],
            power_limited=full["power_limited"],
            action_difference_kind=cause,
            probe_reasons={k: v["execution"]["reason"] for k, v in probes_out.items()},
            stages=stages,
            first_mismatch=first,
            stack_stages=execution["stages"],
            assessed=execution["assessed"],
            returned=execution["returned"],
            clock=execution["clock"],
            stack_revision=execution["config_digest"],
            units=execution["units"],
            joint_order=record.contract.joints,
            simulator_clock=record.contract.clock,
            output_difference_unattributed=cause == "unresolved",
        )
        rows.append(
            dict(
                tick=tick,
                disposition="unmatched" if unmatched else "matched",
                input_differences=unmatched,
                age_s=info["age"],
                q=q,
                dq=dq,
                target=info["target"],
                nominal=nominal,
                filtered=info["filtered"],
                simulator_input=t.action.vector,
                benchmark=review,
                shared_review=comparison,
                variants=variants,
                action_difference=delta,
                disagreement=disagreement,
                first_decision_difference=(
                    "review"
                    if review["admitted"] != base["allowed"]
                    else "filtered_output"
                    if delta or disagreement
                    else None
                ),
            )
        )
    return dict(
        traces=rows,
        final_status_counts=dict(
            Counter(r["shared_review"]["alignment"]["final_status"] for r in rows)
        ),
        action_difference_counts=dict(
            Counter(
                r["shared_review"]["action_difference_kind"]
                for r in rows
                if r["shared_review"]["action_difference_kind"]
            )
        ),
        comparison_counts={
            stage: {
                status: sum(
                    r["shared_review"]["stages"][stage]["status"] == status
                    for r in rows
                )
                for status in ("matched", "mismatched", "unavailable")
            }
            for stage in rows[0]["shared_review"]["stages"]
        },
        unattributed_ticks=[
            r["tick"]
            for r in rows
            if r["shared_review"]["output_difference_unattributed"]
        ],
        recovery_disagreements=sum(
            r["shared_review"]["recovery_disagreement"] for r in rows
        ),
        shared_review_disagreements=sum(
            r["shared_review"]["disagreement"] for r in rows
        ),
        first_difference=next(
            (x["tick"] for x in rows if x["action_difference"] or x["disagreement"]),
            None,
        ),
        action_differences=sum(x["action_difference"] for x in rows),
        intervention_disagreements=sum(x["disagreement"] for x in rows),
        benchmark_revision=record.contract.revision,
        unsupported=["position control"],
        trace_digest=digest(encode(rows)),
    )


def progress(record):
    ts = record.episode.transitions
    dt = record.contract.dt
    q = [t.next_obs.vector[0] for t in ts]
    result = sim.hil.panda_progress(q, dt)
    reached = []
    for i, x in enumerate(q, 1):
        if (
            len(reached) < 3
            and abs(x - result["goal_rad"][len(reached)]) <= result["tolerance_rad"]
        ):
            reached.append(round(i * dt, 6))
    segments = []
    start = 0
    for end in [round(t / dt) for t in reached] + (
        [len(ts)] if len(reached) < 3 else []
    ):
        part = ts[start:end]
        active = [bool(t.info.get("intervened", False)) for t in part]
        longest = streak = 0
        for t in part:
            streak = (
                streak + 1 if abs(t.obs.vector[0] - t.next_obs.vector[0]) < 1e-6 else 0
            )
            longest = max(streak, longest)
        segments.append(
            dict(
                longest_stall_s=round(longest * dt, 6),
                waypoint=len(segments) + 1,
                duration_s=round(len(part) * dt, 6),
                intervention_s=round(sum(active) * dt, 6),
                recovery_s=round(
                    sum(
                        str(t.info.get("review", {}).get("reason", "")).startswith(
                            "recovery_hysteresis"
                        )
                        for t in part
                    )
                    * dt,
                    6,
                ),
                intervention_runs=sum(
                    a and (i == 0 or not active[i - 1]) for i, a in enumerate(active)
                ),
            )
        )
        start = end
    result.update(ts[0].info["scenario"]["outcomes"])
    result["segments"] = segments
    result.update(
        waypoint_times_s=reached,
        interventions=sum(t.info.get("intervened", False) for t in ts),
    )
    result["blocked"] = bool(
        result["falls"]
        or result["collisions"]
        or result["joint_limit_violations"]
        or result["min_clearance_m"] < 0
    )
    return result


def panda(backend):
    pairs = []
    for seed, offset in enumerate((0.0, -0.025, 0.025)):
        for disturbed in (False, True):
            a, b = [
                sim.collect(
                    "panda",
                    seed,
                    1500,
                    backend=backend,
                    disturbed=disturbed,
                    guarded=guarded,
                    offset=offset,
                )
                for guarded in (False, True)
            ]
            if a.episode.transitions[0].obs != b.episode.transitions[0].obs or any(
                x.info["target"] != y.info["target"]
                for x, y in zip(
                    a.episode.transitions, b.episode.transitions, strict=True
                )
            ):
                raise ValueError("unmatched initial conditions")

            base, guard = progress(a), progress(b)
            pairs.append(
                dict(
                    seed=seed,
                    offset=offset,
                    disturbed=disturbed,
                    baseline=base,
                    guarded=guard,
                    segment_delta_s=[
                        round(y["duration_s"] - x["duration_s"], 6)
                        for x, y in zip(
                            base["segments"][: base["reached"]],
                            guard["segments"][: guard["reached"]],
                        )
                    ],
                )
            )
    return dict(
        pairs=pairs,
        steps=1500,
        stationary=sim.hil.panda_progress([0.0] * 1500, a.contract.dt),
        blocked=any(p["guarded"]["blocked"] for p in pairs),
        control_authority=False,
    )


def run(robot, backend, tick=None, *, explain=False):
    if robot == "panda":
        if tick is not None:
            raise ValueError("tick explanation requires go2")
        result = panda(backend)
        if explain:
            result["ablation"] = panda_ablation(backend)
    else:
        record = sim.collect("go2", 0, 120, backend=backend)
        result = go2(record)
        if explain:
            result["divergence"] = divergence(record, result)
        if tick is None:
            result["fallback_trial"] = fallback_trial(backend)
        if tick is not None:
            if not 1 <= tick <= len(result["traces"]):
                raise ValueError("tick out of range")
            result["explanation"] = result.pop("traces")[tick - 1]
    return dict(robot=robot, backend=backend, simulation_only=True, **result)


def fallback_trial(backend, seed=0, steps=120):
    """Simulation only. Each plant feeds its own state back into the benchmark."""
    import math
    import random
    import numpy as np

    hil = sim.hil
    spec = hil.HIL_ROBOT_SPECS["unitree_go2"]
    n = spec.n_dof
    if backend not in ("analytical", "mujoco"):
        raise ValueError("simulation only")
    results = {}
    for mode in ("damping", "zero"):
        rng = random.Random(seed)
        guard = hil._build_ril(spec)
        q = np.array(spec.nominal_q, dtype=float)
        dq = np.zeros(n)
        pos = [0.0, 0.0, spec.nominal_z_m]
        vel = [0.0] * 3
        tilt = 0.02
        dt = 0.005  # Same integration step as the analytical HIL fixture.
        if backend == "mujoco":
            import mujoco

            model = mujoco.MjModel.from_xml_string(hil._build_mjcf_for_spec(spec))
            data = mujoco.MjData(model)
            data.qpos[:7] = [*pos, 1.0, 0.0, 0.0, 0.0]
            data.qpos[7 : 7 + n] = q
            mujoco.mj_forward(model, data)
            dt = float(model.opt.timestep)
        previous = np.zeros(n)
        peak = violations = blocked = 0
        clearance = math.inf
        onset = None
        recovery = []
        travel = 0.0
        stops = []
        errors = []
        for i in range(steps):
            if backend == "mujoco":
                pos = data.qpos[:3].tolist()
                vel = data.qvel[:3].tolist()
                tilt = math.acos(np.clip(1 - 2 * sum(data.qpos[4:6] ** 2), -1, 1))
            clearance = min(
                clearance, hil._dist_to_obstacle(pos, spec, body_radius=0.05)
            )
            proposal = hil._generate_vla_step_proposal(spec, i, steps, rng, True)
            log = []
            tau, _, _ = hil._evaluate_safety_step(
                spec=spec,
                ril=guard,
                native_lib=None,
                q=q.tolist(),
                dq=dq.tolist(),
                pos=pos,
                vel_vec=vel,
                tilt_rad=tilt,
                proposal=proposal,
                review_log=log,
                now_s=i * dt,
                dt=dt,
            )
            if not log[0]["admitted"]:
                blocked += 1
                if onset is None:
                    onset = i
                    travel = 0.0 if np.linalg.norm(vel[:2]) >= 0.01 else -math.inf
                if mode == "zero":
                    tau = [0.0] * n
            elif onset is not None:
                recovery.append((i - onset) * dt)
                onset = None
            cmd = np.array(tau)
            peak = max(peak, float(np.max(abs(cmd - previous))))
            previous = cmd
            if backend == "mujoco":
                data.ctrl[:n] = cmd
                mujoco.mj_step(model, data)
                q = data.qpos[7 : 7 + n].copy()
                dq = data.qvel[6 : 6 + n].copy()
                if onset is not None:
                    travel += float(np.linalg.norm(data.qpos[:2] - pos[:2]))
                    if np.linalg.norm(data.qvel[:2]) < 0.01 and travel > 0:
                        stops.append(travel)
                        travel = -math.inf
            else:
                limit = 1.5 * np.array(spec.dq_max)
                dq = np.clip(dq + (cmd - 0.8 * dq) * dt / 0.35, -limit, limit)
                q = q + dq * dt
            violations += int(np.sum((q < spec.q_min) | (q > spec.q_max)))
            errors.append(float(np.mean(abs(q - proposal["q_target"]))))
        results[mode] = dict(
            denied=blocked,
            peak_torque_change_nm=peak,
            joint_limit_samples=violations,
            min_clearance_m=clearance,
            recovery_to_admission_s=recovery,
            pending=onset is not None,
            stopping_distance_m=stops or None,
            task_progress=None,
            tracking_mae_rad=float(np.mean(errors)),
        )
    return dict(control_authority=False, seed=seed, steps=steps, arms=results)


def divergence(record, report):
    """Isolate fallback selection downstream of a frozen admission decision."""
    spec = sim.hil.HIL_ROBOT_SPECS["unitree_go2"]
    history = ""
    counts = Counter()
    for row in report["traces"]:
        shared = row["shared_review"]
        bench = row["benchmark"]
        stages = shared["stages"]
        history = digest(
            encode([history, row["q"], row["dq"], row["target"], row["age_s"], bench])
        )
        outcome = "matched"
        probe = None
        if stages["final_action"]["status"] != "matched":
            outcome = "unresolved"
            if not bench["admitted"]:
                a, b = sim.hil._build_cbf_halfspaces(
                    spec, row["q"], row["dq"], record.contract.dt, spec.tau_max
                )

                def project(u):
                    return sim.hil._stdlib_dykstra_cbf_or_brake(
                        a,
                        b,
                        u,
                        u_min=[-x for x in spec.tau_max],
                        u_max=list(spec.tau_max),
                        dq=row["dq"],
                        kd=2.5,
                    )["u_filtered"]

                zero = [0.0] * spec.n_dof
                reference = project(bench["candidate"])
                alternate = project(zero)
                probe = dict(control=reference, zero_fallback=alternate)
                if (
                    shared["stack_action"] == zero
                    and shared["stack_execution_reason"] == bench["reason"]
                    and vector_match(reference, row["filtered"]) == "matched"
                    and vector_match(alternate, shared["stack_action"]) == "matched"
                ):
                    outcome = "fallback_reproduced"
        if outcome != "matched":
            from ..measurement_lab import alternatives

            # Admission signatures deliberately omit diagnostic labels and probe outcomes.
            signatures = {
                name: dict(effort_diff=[1, 1], benchmark=[a, a], stack=[b, b])
                for name, a, b in (
                    ("both_rejected", 0, 0),
                    ("both_admitted", 1, 1),
                    ("benchmark_only", 1, 0),
                    ("stack_only", 0, 1),
                )
            }
            readings = []
            projections = {}
            for metric, bit in (
                ("effort_diff", 1),
                ("benchmark", int(bench["admitted"])),
                ("stack", int(shared["stack_admitted"])),
            ):
                readings.append(dict(metric=metric, eligible=True, interval=[bit, bit]))
                if metric != "benchmark":
                    projections[metric] = alternatives(
                        models=signatures, readings=readings, required=["effort_diff"]
                    )["candidates"]
            row["admission_signatures"] = dict(
                projections,
                causation_established=False,
                unavailable=[
                    k for k, v in stages.items() if v["status"] == "unavailable"
                ],
            )
        row["controlled_review"] = dict(
            history_sha256=history,
            first_difference=shared["first_mismatch"],
            factor="fallback_only",
            probe=probe,
            status=outcome,
            units="Nm",
            packet_fresh=bench["packet_fresh"],
            benchmark_dwell=shared["benchmark_recovery_steps"],
            stack_dwell=shared["stack_recovery_steps"],
            arbiter_reason=shared["stack_execution_reason"],
        )
        counts[outcome] += 1
    return dict(
        counts=dict(counts),
        ticks=sum(counts.values()),
        source=record.source,
        authority=False,
    )


def panda_ablation(backend, steps=1500):
    """Paired closed-loop runs. Failed segments stay in the denominator."""
    results = []
    for seed, offset in enumerate((0.0, -0.025, 0.025)):
        for disturbed in (False, True):
            pin = None
            for dwell in (2, 4):
                for fallback in ("damping", "zero"):
                    trial = sim.collect(
                        "panda",
                        seed,
                        steps,
                        backend=backend,
                        disturbed=disturbed,
                        guarded=True,
                        offset=offset,
                        simulation_probe=(dwell, fallback),
                    )
                    ts = trial.episode.transitions
                    initial = digest(
                        encode([ts[0].obs.vector, [t.info["target"] for t in ts]])
                    )
                    if pin is not None and pin != initial:
                        raise ValueError("unmatched panda inputs")
                    pin = initial
                    report = progress(trial)
                    segment = (
                        report["segments"][1] if len(report["segments"]) >= 2 else None
                    )
                    results.append(
                        dict(
                            seed=seed,
                            offset=offset,
                            disturbed=disturbed,
                            dwell=dwell,
                            fallback=fallback,
                            completed=report["reached"] == 3,
                            blocked=report["blocked"],
                            violations={
                                k: report[k]
                                for k in (
                                    "falls",
                                    "collisions",
                                    "joint_limit_violations",
                                )
                            },
                            pass_without_violation=report["reached"] == 3
                            and not report["blocked"],
                            segment_two=segment,
                            segment_two_reached=report["reached"] >= 2,
                            clearance_m=report["min_clearance_m"],
                            stall_s=sum(
                                abs(t.obs.vector[0] - t.next_obs.vector[0]) < 1e-6
                                for t in ts
                            )
                            * trial.contract.dt,
                            peak_effort_nm=max(
                                abs(v) for t in ts for v in t.action.vector
                            ),
                            input_sha256=pin,
                        )
                    )
    return results
