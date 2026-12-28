"""Local command transport emulator. Never attach a physical transport."""

import json
from .verification import digest, encode
from ..hosts.rmf_fleet_adapter import replay_corridor
from ..core.robotics_runtime_factory import _digest as command_digest

FAULTS = (
    "healthy",
    "lost_ack",
    "substitution",
    "duplicate",
    "stale_frame",
    "partial",
    "delayed",
    "reordered",
    "occluded",
    "wrong_tag",
    "ambiguous",
    "stale_view",
)


def stand():
    from ..core.robotics_runtime_factory import build_hardened_stack
    from ..core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

    stack = build_hardened_stack(
        "go2",
        morphology="quadruped",
        execution_profile="simulation",
        fixture_id="v5-stand",
    )
    result = stack.step(
        [0.0, 0.0, 0.3],
        [[0.0] * UNITREE_ROBOT_SPECS["go2"].n_dof],
        state_observed_at_s=100.0,
        now_s=100.0,
        pipeline_kwargs=dict(
            confidence=0.9,
            dcm_state_xy_vxy=[0.0] * 4,
            nominal_zmp_xy=[0.0, 0.0],
            active_feet=[[-0.19, -0.13], [-0.19, 0.13], [0.19, -0.13], [0.19, 0.13]],
        ),
    )
    trace = result["execution"]
    if (
        not result["allowed"]
        or not trace["assessed"]
        or trace["assessed"] != trace["returned"]
        or command_digest(result["action"]) != trace["returned"]
    ):
        raise ValueError("unverified stack command")
    return json.loads(encode(dict(command=result["action"], trace=trace)))


def simulate(command, fault):
    if fault not in FAULTS:
        raise ValueError("unknown fault")
    stages = ["proposed", "filtered", "assessed", "returned"]
    wire = json.loads(encode(command))
    if fault == "substitution":
        wire["command"][0] += 1
    if fault == "stale_frame":
        wire["generation"] -= 1
    if digest(wire) != digest(command):
        return dict(stages=stages, status="refused", applications=0)
    stages.append("sent")
    received_at = command["issued_at"] + (0.05 if fault == "delayed" else 0.001)
    if received_at >= command["expires_at"]:
        return dict(stages=stages, status="expired", applications=0)
    seen = set()
    applications = 0
    for _ in range(2 if fault == "duplicate" else 1):
        if command["id"] in seen:
            continue
        seen.add(command["id"])
        applications += 1
    if fault == "lost_ack":
        return dict(stages=stages, status="unknown", applications=applications)
    stages.append("accepted")
    # Synthetic independent encoder and tag observations.
    feedback = dict(
        generation=command["generation"] - int(fault == "reordered"),
        position=0.5 if fault == "partial" else 1.0,
        tag=None if fault == "occluded" else command["asset"],
        observed_at=received_at - (1 if fault == "stale_view" else 0),
        clock="simulation",
        frame=command["frame"],
        calibration=command["trace"]["profile_revision"],
    )
    if fault == "wrong_tag":
        feedback["tag"] = "other"
    if fault == "ambiguous":
        feedback["tag"] = [command["asset"], "other"]
    if (
        feedback["generation"] != command["generation"]
        or not command["issued_at"] <= feedback["observed_at"] < command["expires_at"]
    ):
        status = "unknown"
    else:
        stages.append("observed")
        status = "partial"
        if feedback["position"] == 1.0 and feedback["tag"] == command["asset"]:
            stages.append("goal_verified")
            status = "verified"
    return dict(
        stages=stages, status=status, applications=applications, feedback=feedback
    )


def observe_asset(record, asset):
    """Bind the virtual viewpoint to one current observation of the requested asset."""
    if record["status"] != "verified":
        return False
    c = record["command"]
    f = record["feedback"]
    return (
        c["asset"] == asset == f["tag"]
        and f["frame"] == c["frame"]
        and f["clock"] == "simulation"
        and f["generation"] == c["generation"]
        and f["calibration"] == c["trace"]["profile_revision"]
        and c["issued_at"] <= f["observed_at"] < c["expires_at"]
        and f["position"] == 1.0
    )


def dispatch(host, identity, asset, stand_record, fault):
    if host.readonly or fault not in FAULTS:
        raise ValueError("unsupported simulator dispatch")
    trace = stand_record["trace"]
    if (
        trace.get("source") != "simulation"
        or not trace.get("allowed")
        or trace.get("assessed") != trace.get("returned")
        or command_digest(stand_record["command"]) != trace.get("returned")
    ):
        raise ValueError("unverified stack command")
    key = digest([identity, asset, fault])
    command = dict(
        id=key,
        asset=asset,
        generation=1,
        frame="joint",
        units="Nm",
        issued_at=100.0,
        expires_at=100.0 + trace["dt_s"],
        command=stand_record["command"],
        trace=trace,
    )
    with host.registry.transaction(True) as db:
        prior = db.execute(
            "SELECT body,head FROM v5_effects WHERE id=?", (key,)
        ).fetchone()
        if prior:
            previous = json.loads(prior[0])
            if digest(previous) != prior["head"] or digest(
                previous["command"]
            ) != digest(command):
                raise ValueError("conflicting effect identity")
            return previous
        body = dict(command=command, fault=fault, status="unknown", stages=["reserved"])
        db.execute(
            "INSERT INTO v5_effects VALUES(?,?,?)", (key, encode(body), digest(body))
        )
    result = dict(body, **simulate(command, fault))
    with host.registry.transaction(True) as db:
        db.execute(
            "UPDATE v5_effects SET body=?,head=? WHERE id=?",
            (encode(result), digest(result), key),
        )
    return json.loads(encode(result))


def explain(host, key):
    with host.registry.transaction() as db:
        row = db.execute("SELECT * FROM v5_effects WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("unknown effect")
    record = json.loads(row["body"])
    command = record["command"]
    if (
        digest(record) != row["head"]
        or command["id"] != key
        or command_digest(command["command"]) != command["trace"]["assessed"]
    ):
        raise ValueError("invalid effect record")
    if record["stages"] != ["reserved"] and record != dict(
        command=command, fault=record["fault"], **simulate(command, record["fault"])
    ):
        raise ValueError("inconsistent feedback")
    return record


def fleet():
    events = []

    def add(kind, t, robot=None, **extra):
        events.append(
            dict(id=str(len(events)), kind=kind, time_s=t, robot=robot, **extra)
        )

    def refresh(t):
        add("door", t, observed_s=t, open=True)
        for robot in ("a", "b"):
            add("telemetry", t, robot, observed_s=t, inside=False)

    refresh(0)
    add("request", 0.1, "a")
    add("request", 2, "b")
    add("release", 2, "a")
    refresh(3)
    add("release", 3, "a")
    events.append(events[-1].copy())
    add("request", 3, "b")
    return replay_corridor(
        dict(
            event_schema="corridor/1",
            robots=[dict(name="a"), dict(name="b")],
            events=events,
            max_age_s=1,
        )
    )


def platforms(backend):
    from ..world.replay import run
    from ..core.hil_robotics_bench import run_hil_benchmark

    return dict(
        go2=run("go2", backend),
        panda=run("panda", backend),
        g1=run_hil_benchmark(
            "unitree_g1",
            steps=120,
            seed=0,
            backend="analytical_fallback" if backend == "analytical" else backend,
        ),
    )
