"""Paired, bounded, offline motion previews using the installed swarm simulator."""

from hashlib import sha256
import json
import math
from itertools import combinations
from pathlib import Path
from .core.temporal_evidence import available, finite


def digest(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def preview_actions(
    *,
    state,
    actions,
    allowed,
    gate_decision,
    cutoff_s,
    max_age_s,
    clock,
    mode,
    baseline,
    goals,
    steps=10,
    dt=0.02,
    dynamics="double_integrator",
    margin=0.0,
    min_progress=None,
    terminal_tolerance=None,
    disturbance=None,
):
    """Compare constant nominal controls on the identical frozen state. No actuation."""
    empty = dict(
        authority=False, simulation_only=True, eligible=[], runs={}, frontier=[]
    )
    if gate_decision != "allow":
        return dict(empty, status="policy_blocked")
    if (
        not isinstance(state, dict)
        or not isinstance(state.get("source"), str)
        or not state["source"].strip()
        or not isinstance(clock, str)
        or not clock
        or "mode" not in state
        or "received_at_s" not in state
        or not available(
            state,
            recorded_at_s=state.get("recorded_at_s"),
            cutoff_s=cutoff_s,
            mode=mode,
            clock=clock,
        )
        or not finite(max_age_s)
        or max_age_s < 0
        or cutoff_s - state["observed_at_s"] > max_age_s
    ):
        return dict(empty, status="unavailable_state")
    try:
        from .core import swarm_cbf_coordinator as swarm
    except ImportError:
        return dict(empty, status="unsupported")
    if (
        type(steps) is not int
        or not 1 <= steps <= 500
        or not finite(dt)
        or not 0 < dt <= 0.25
        or not finite(margin)
        or margin < 0
        or dynamics not in ("single_integrator", "double_integrator")
        or not isinstance(actions, dict)
        or not 1 <= len(actions) <= 16
        or not isinstance(allowed, (set, list, tuple, frozenset))
        or not all(isinstance(k, str) and k for k in actions)
    ):
        raise ValueError("invalid experiment")
    if baseline not in actions or baseline not in allowed:
        return dict(empty, status="missing_allowed_baseline")
    for limit in (min_progress, terminal_tolerance):
        if limit is not None and (not finite(limit) or limit < 0):
            raise ValueError("invalid task constraint")
    stress = {} if disturbance is None else disturbance
    delay = stress.get("delay_steps", 0)
    scale = stress.get("saturation", 1.0)
    dropout = stress.get("dropout_steps", [])
    if (
        set(stress) - {"delay_steps", "saturation", "dropout_steps"}
        or type(delay) is not int
        or not 0 <= delay <= steps
        or not finite(scale)
        or not 0 < scale <= 1
        or not isinstance(dropout, list)
        or not all(type(t) is int and 0 <= t < steps for t in dropout)
    ):
        raise ValueError("invalid disturbance")
    raw = state["agents"]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 16:
        raise ValueError("need 2 to 16 agents")
    dim = len(raw[0]["position"])

    def vector(v):
        return (
            isinstance(v, (list, tuple)) and len(v) == dim and all(finite(n) for n in v)
        )

    for a in raw:
        if (
            not isinstance(a["agent_id"], str)
            or not a["agent_id"]
            or a["agent_id"] != a["agent_id"].strip()
            or not finite(a["radius"])
            or a["radius"] <= 0
            or not all(vector(a[k]) for k in ("position", "velocity", "u_min", "u_max"))
            or any(lo > hi for lo, hi in zip(a["u_min"], a["u_max"]))
        ):
            raise ValueError("invalid initial conditions")
    ids = [a["agent_id"] for a in raw]

    def controls_valid(values):
        return (
            isinstance(values, dict)
            and set(values) == set(ids)
            and all(map(vector, values.values()))
        )

    if len(set(ids)) != len(ids) or not controls_valid(goals):
        raise ValueError("unmatched goals")
    config = dict(
        dt=dt,
        steps=steps,
        margin=margin,
        dynamics=dynamics,
        goals=goals,
        min_progress=min_progress,
        terminal_tolerance=terminal_tolerance,
        disturbance=stress,
        cutoff_s=cutoff_s,
        max_age_s=max_age_s,
    )
    runs = {}
    for name in sorted(actions):
        if name not in allowed:
            continue
        control = actions[name]
        if not controls_valid(control):
            raise ValueError("unmatched controls")
        simulator = swarm.DecentralizedSwarmCBF(
            dim=dim, dynamics_mode=dynamics, safety_margin=margin
        )
        agents = [swarm.SwarmAgentDescriptor(**a) for a in raw]
        trace = []
        clearance = math.inf
        effort = changes = 0
        verified = True
        initial = sum(math.dist(a.position, goals[a.agent_id]) for a in agents)
        queue = []
        sensed = agents
        for tick in range(steps):
            if tick not in dropout:
                sensed = agents
            out = simulator.step_swarm_simulation(
                sensed, nominal_controls=control, dt=dt, n_steps=1
            )
            verified &= bool(out["all_verified_safe"])
            updated = out["agents"]
            applied = {
                key: [float(v) for v in out["per_agent"][key]["u_filtered"]]
                for key in ids
            }
            if stress:
                from dataclasses import replace
                import numpy as np

                queue.append(applied)
                cmd = (
                    queue[tick - delay]
                    if tick >= delay
                    else {k: [0.0] * dim for k in ids}
                )
                updated = []
                applied = {}
                for a in agents:
                    lo, hi = a.u_min * scale, a.u_max * scale
                    if any(lo > 0) or any(hi < 0):
                        raise ValueError("stress requires zero in bounds")
                    u = np.clip(cmd[a.agent_id], lo, hi)
                    applied[a.agent_id] = u.tolist()
                    if dynamics == "double_integrator":
                        pos = a.position + dt * a.velocity + 0.5 * dt * dt * u
                        vel = a.velocity + dt * u
                    else:
                        pos = a.position + dt * u
                        vel = u
                    updated.append(replace(a, position=pos, velocity=vel))
            effort += dt * sum(x * x for v in applied.values() for x in v)
            changes += sum(math.dist(control[k], applied[k]) > 1e-8 for k in ids)
            for i, j in combinations(range(len(agents)), 2):
                start = agents[i].position - agents[j].position
                move = updated[i].position - updated[j].position - start
                length = float(move @ move)
                fraction = (
                    max(0.0, min(1.0, -float(start @ move) / length)) if length else 0.0
                )
                # A constant relative acceleration bends the chord by at most |a| dt^2 / 8.
                sag = (
                    math.dist(applied[ids[i]], applied[ids[j]]) * dt * dt / 8
                    if dynamics == "double_integrator"
                    else 0.0
                )
                clearance = min(
                    clearance,
                    math.hypot(*(start + fraction * move))
                    - sag
                    - simulator.safe_separation(agents[i], agents[j]),
                )
            agents = updated
            trace.append(
                dict(
                    applied=applied,
                    positions={a.agent_id: a.position.tolist() for a in agents},
                )
            )
        residual = sum(math.dist(a.position, goals[a.agent_id]) for a in agents)
        progress = initial - residual
        runs[name] = dict(
            progress=progress,
            task_met=(min_progress is None or progress >= min_progress)
            and (terminal_tolerance is None or residual <= terminal_tolerance),
            feasible=verified and clearance >= 0,
            clearance=clearance,
            goal_error=residual,
            effort=effort,
            filtered_actions=changes,
            trace_sha256=digest(trace),
            control_sha256=digest(control),
        )
    feasible = [k for k, r in runs.items() if r["feasible"] and r["task_met"]]

    def dominates(a, b):
        left, right = runs[a], runs[b]
        x = (left["goal_error"], left["effort"], -left["clearance"])
        y = (right["goal_error"], right["effort"], -right["clearance"])
        return x != y and all(u <= v for u, v in zip(x, y))

    frontier = [a for a in feasible if not any(dominates(b, a) for b in feasible)]
    for row in runs.values():
        row["goal_error_delta"] = row["goal_error"] - runs[baseline]["goal_error"]
    return dict(
        authority=False,
        simulation_only=True,
        mode=mode,
        status="compared" if feasible else "no_feasible_option",
        baseline=baseline,
        config=config,
        state_sha256=digest(state),
        config_sha256=digest(config),
        solver_sha256=sha256(Path(swarm.__file__).read_bytes()).hexdigest(),
        runs=runs,
        excluded=sorted(set(actions) - set(allowed)),
        eligible=feasible,
        frontier=frontier,
    )


def review_motion(*, experiment, estimates, unit, regimes=None):
    """Price only host-allowed, feasible trajectories. Never command a device."""
    from .core.decision_economics import compare_costs

    preview = preview_actions(**experiment)
    comparisons = []
    eligible = preview["eligible"]
    if regimes is not None and preview["runs"]:
        if (
            not isinstance(regimes, list)
            or not 1 <= len(regimes) <= 6
            or experiment.get("disturbance") is not None
        ):
            raise ValueError("invalid stress suite")
        base = preview["runs"]
        for regime in regimes:
            if not isinstance(regime, dict) or not regime:
                raise ValueError("missing disturbance")
            variant = preview_actions(**dict(experiment, disturbance=regime))
            runs = variant["runs"]
            comparisons.append(
                dict(
                    regime=regime,
                    runs=runs,
                    eligible=variant["eligible"],
                    false_feasible=[
                        k
                        for k in base
                        if base[k]["feasible"] and not runs[k]["feasible"]
                    ],
                    progress_error={
                        k: runs[k]["progress"] - base[k]["progress"] for k in base
                    },
                    clearance_error={
                        k: runs[k]["clearance"] - base[k]["clearance"] for k in base
                    },
                    reversals=[
                        [a, b]
                        for a, b in combinations(eligible, 2)
                        if (base[a]["progress"] - base[b]["progress"])
                        * (runs[a]["progress"] - runs[b]["progress"])
                        < 0
                    ],
                )
            )
        if any(c["eligible"] != eligible or c["reversals"] for c in comparisons):
            eligible = []
    costs = compare_costs(
        estimates,
        gate_decision=experiment["gate_decision"],
        allowed=eligible,
        unit=unit,
    )
    return dict(
        preview=preview,
        costs=costs,
        authority=False,
        stress=comparisons,
        unstable=any(
            c["eligible"] != preview["eligible"] or c["reversals"] for c in comparisons
        ),
    )
