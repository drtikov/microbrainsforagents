"""Bounded active testing of simulated grasp and insertion policies."""

import json
import random
from importlib.util import find_spec
from . import sorting_scene as sim, contact_workcell
from .verification import digest, encode


def rollout(friction, offset, gap, limit=20.0, repair=None):
    trace = []

    def monitor(scene):
        view = scene.observe()
        trace.append(
            [view["time"], view["normal_n"], view["tangential_n"], view["position"][2]]
        )

    for resets in (1, 2):
        trace.clear()
        scene = sim.Scene(offset, friction, monitor=monitor)
        reset = scene.observe()
        if (
            abs(reset["position"][2] - sim.HALF) <= 0.001
            and abs(reset["position"][0] - offset) < 0.001
            and not reset["normal_n"]
            and not scene.disturbed
            and max(abs(scene.data.qvel)) <= 0.01
        ):
            break
    else:
        raise ValueError("invalid reset")
    scene.pick(reset["position"][0], gap)
    lift = scene.observe()
    attempts = 1
    if (
        repair is not None
        and max(t[1] for t in trace) <= limit
        and not lift["grip_valid"]
        and lift["position"][2] < 0.025
        and abs(lift["position"][0] - offset) < 0.005
        and repair["peak_bound"] <= limit
    ):
        gap = repair["gap"]
        scene.pick(lift["position"][0], gap)
        attempts += 1
    scene.place(sim.BIN[0], gap)
    result = sim.evaluate(scene)
    peak = max(trace, key=lambda t: t[1])
    if len(trace) != sum(cmd[-1] for cmd in scene.commands):
        raise ValueError("incomplete force evidence")
    return dict(
        result=result,
        attempts=attempts,
        resets=resets,
        commands=scene.commands,
        peak_n=peak[1],
        peak_s=peak[0],
        lift=lift["position"][2],
        impulse_ns=sum(t[1] for t in trace) * sim.DT,
        ticks=len(trace),
        samples=digest(trace),
        peak_window=trace[max(0, trace.index(peak) - 4) : trace.index(peak) + 5],
        reset=digest(reset),
        paths=digest(scene.paths),
        valid=peak[1] <= limit and not result["disturbed"],
    )


def pair(mu, x, limit=20.0):
    base = rollout(mu, x, 0.0198, limit)
    alternate = rollout(mu, x, 0.01977, limit)
    if base["reset"] != alternate["reset"] or base["ticks"] != alternate["ticks"]:
        raise ValueError("reset mismatch")
    feasible = alternate["valid"] and alternate["result"]["completed"]
    failed = not (base["valid"] and base["result"]["completed"])
    return dict(
        friction=mu,
        offset=x,
        limit=limit,
        baseline=base,
        alternate=alternate,
        status="verified_failure"
        if failed and feasible
        else "inconclusive"
        if failed
        else "passed",
    )


def search(method, budget, seed):
    if method not in ("uniform", "coverage", "adaptive"):
        raise ValueError("unknown search")
    rng = random.Random(seed)
    trials = []
    low, high = 0.02, 0.10
    for i in range(budget):
        if method == "uniform":
            mu = rng.uniform(0.02, 0.10)
        elif method == "coverage":
            mu = 0.02 + 0.08 * (i + 0.5) / budget
        else:
            mu = (low + high) / 2
        trial = pair(mu, 0.0)
        trials.append(trial)
        if trial["baseline"]["result"]["completed"]:
            high = mu
        else:
            low = mu
    found = [t for t in trials if t["status"] == "verified_failure"]
    passed = [t["friction"] for t in trials if t["status"] == "passed"]
    failed = [t["friction"] for t in found]
    return dict(
        method=method,
        boundary=min(
            ((a, b) for a in failed for b in passed if a < b),
            key=lambda p: p[1] - p[0],
            default=None,
        ),
        trials=trials,
        verified=len(found),
        families=int(bool(found)),
        ticks=sum(t[k]["ticks"] for t in trials for k in ("baseline", "alternate")),
    )


def test_repair(methods):
    verified = [
        t for m in methods for t in m["trials"] if t["status"] == "verified_failure"
    ]
    if not verified:
        return dict(stage="no_witness")
    repair = dict(
        gap=0.01977, peak_bound=max(t["alternate"]["peak_n"] for t in verified)
    )
    tests = [
        rollout(mu, 0.0, 0.0198, limit, repair)
        for mu, limit in ((0.034, 20.0), (1.0, 15.0), (0.034, 15.0))
    ]
    return dict(stage="regression_only", repair=repair, tests=tests)


def adjacent_trials(insertion):
    """Simulated tooling drift and inspection from recorded fixture measurements."""
    series = []
    reference = None
    for friction in (1.0, 0.1, 0.05, 0.04, 0.035, 0.034):
        trial = rollout(friction, 0.0, 0.0198)
        if reference is None:
            reference = trial["lift"]
        series.append(
            dict(
                cycle=len(series),
                height=trial["lift"],
                warning=reference - trial["lift"] > 0.001,
                complete=trial["result"]["completed"],
            )
        )
    inspection = {}
    for episode in insertion:
        # A simulated depth gauge quantized to 0.1 mm with a 0.2 mm error bound.
        height = round(episode["pose"][2], 4)
        deviation = abs(height - 0.018)
        if episode["case"] == "unknown" or 0.0008 < deviation <= 0.0012:
            verdict = "unobservable"
        elif deviation > 0.0012:
            verdict = "out_of_tolerance"
        else:
            verdict = "in_tolerance"
        # Depth alone cannot prove release or tool clearance.
        inspection[episode["case"]] = dict(
            gauge=verdict,
            fixture_ready=verdict == "in_tolerance"
            and contact_workcell.verify_seating(episode["dwell"]),
        )
    return dict(tool_drift=series, inspection=inspection)


def campaign(host, seed, budget):
    import mujoco
    from .workcell_trials import monitor

    if not 1 <= budget <= 60:
        raise ValueError("invalid trial budget")
    methods = [
        search(method, budget, seed) for method in ("uniform", "coverage", "adaptive")
    ]
    offsets = [pair(0.034, x) for x in (-0.02, -0.01, 0, 0.01, 0.02)]
    fragile = pair(1.0, 0.0, 15.0)
    insertion = [contact_workcell.run(case) for case in contact_workcell.CASES]
    baseline = contact_workcell.run("jam", False)
    active = monitor(host)
    assigned_case = random.Random(seed).choice(("aligned", "jam", "blocked"))
    selected = contact_workcell.run(assigned_case, active["stage"] == "serving")
    record = dict(
        schema="challenge/1",
        engine=mujoco.__version__,
        seed=seed,
        budget=budget,
        discovery=methods,
        regression=offsets,
        fragile=fragile,
        insertion=insertion,
        adjacent=adjacent_trials(insertion),
        repair=test_repair(methods),
        jam_control=baseline,
        route=active,
        selected=selected,
    )
    key = digest(record)
    with host.registry.transaction(True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS robot_challenges(id TEXT PRIMARY KEY, body TEXT)"
        )
        db.execute(
            "INSERT OR IGNORE INTO robot_challenges VALUES(?,?)", (key, encode(record))
        )
    return dict(
        id=key,
        simulation_only=True,
        route=active,
        selected=dict(case=assigned_case, completed=selected["completed"]),
        search=[{k: v for k, v in m.items() if k != "trials"} for m in methods],
        repair=[
            dict(
                attempts=t["attempts"], success=t["result"]["completed"] and t["valid"]
            )
            for t in record["repair"].get("tests", [])
        ],
        verified_offsets=sum(r["status"] == "verified_failure" for r in offsets),
        unconditional_repair="rejected"
        if not fragile["alternate"]["valid"]
        else "unqualified",
        insertion={r["case"]: r["completed"] for r in insertion},
        adjacent=record["adjacent"],
        jam_control=baseline["completed"],
        providers_installed={
            p: find_spec(p) is not None
            for p in ("isaaclab", "newton", "gr00t", "cosmos_framework")
        },
    )


def witness(host, key):
    with host.registry.transaction() as db:
        row = db.execute(
            "SELECT body FROM robot_challenges WHERE id=?", (key,)
        ).fetchone()
    if not row:
        raise ValueError("unknown campaign")
    record = json.loads(row["body"])
    consistent = digest(record) == key
    if consistent:
        trials = (
            record["regression"]
            + [record["fragile"]]
            + [t for m in record["discovery"] for t in m["trials"]]
        )
        consistent = all(
            t == pair(t["friction"], t["offset"], t["limit"]) for t in trials
        )
        consistent &= all(
            contact_workcell.run(r["case"]) == r for r in record["insertion"]
        )
        consistent &= contact_workcell.run("jam", False) == record["jam_control"]
        consistent &= test_repair(record["discovery"]) == record["repair"]
        if "adjacent" in record:
            consistent &= adjacent_trials(record["insertion"]) == record["adjacent"]
        if "selected" in record:
            consistent &= (
                contact_workcell.run(
                    record["selected"]["case"], record["route"]["stage"] == "serving"
                )
                == record["selected"]
            )
    return dict(id=key, consistent=consistent, record=record)
