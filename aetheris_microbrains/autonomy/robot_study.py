"""Paired, local simulation experiments. No actuator transport."""

from importlib.util import find_spec
import json
import random
import time

from . import sorting_scene as sim
from .verification import digest, encode

FAULTS = (
    "healthy",
    "occlusion",
    "slip",
    "lost_ack",
    "misplaced",
    "wrong_tag",
    "stale",
    "blocked",
)
ARMS = "ABCDEF"


def train(seed):
    """Fit grasp coordinates and lift height from development demonstrations."""
    import numpy as np

    rng = random.Random(seed)
    samples = []
    open_heights = []
    for _ in range(6):
        x = rng.uniform(-0.03, 0.03)
        scene = sim.Scene(x)
        before = scene.observe()
        scene.pick(x)
        after = scene.observe()
        counterfactual = sim.Scene(x)
        counterfactual.pick(x, gap=0.035)
        open_heights.append(counterfactual.observe()["position"][2])
        samples.append([before["position"][0], x, after["position"][2]])
    design = [[x, 1] for x, _, _ in samples]
    weights = np.linalg.lstsq(design, [y for _, y, _ in samples], rcond=None)[0]
    return dict(
        grasp=weights.tolist(),
        lift=float(np.mean([z for _, _, z in samples])),
        missed_lift=float(np.mean(open_heights)),
        training=digest([samples, open_heights]),
    )


def execute(arm, fault, seed, policy, repair=None):
    if arm not in ARMS or fault not in FAULTS:
        raise ValueError("unsupported experiment")
    offset = random.Random(seed).uniform(-0.025, 0.025)
    scene = sim.Scene(offset)
    history = []
    interventions = []

    def sense(visible=True):
        view = scene.observe(visible)
        history.append(view)
        return view

    view = sense(fault != "occlusion")
    if fault == "wrong_tag":
        view["tag"] = "B"
    if fault == "stale":
        view["time"] = -1
    if view["tag"] != "A" or view["time"] < 0:
        interventions.append("second_view")
        view = sense(fault != "wrong_tag")
    if view["tag"] == "A" and fault != "blocked":
        x = view["position"][0]
        if arm != "A":
            slope, bias = policy["grasp"]
            x = slope * x + bias
        prediction = policy["lift"] if arm in "EF" else 0.1
        scene.pick(x)
        if fault == "slip":
            scene.move(x, 0.10, 0.04, 150)
        lifted = sense()
        if arm in "DEF":
            lifted["forecast"] = prediction
            failed = abs(lifted["position"][2] - prediction) > 0.015
        else:
            failed = arm == "C" and not lifted["grip_valid"]
        if failed:
            interventions.append("regrasp")
            scene.pick(lifted["position"][0])
            sense()
        scene.place(0.04 if fault == "misplaced" else sim.BIN[0])
        if fault == "lost_ack":
            interventions.append("reconcile")
        observed = sense()
        if (
            observed["tag"] == "A"
            and observed["position"][2] < 0.025
            and abs(observed["position"][0] - sim.BIN[0]) > 0.035
            and repair == "reacquire"
        ):
            interventions.append(repair)
            scene.pick(observed["position"][0])
            scene.place(sim.BIN[0])
            sense()
    result = sim.evaluate(scene)
    return dict(
        arm=arm,
        family=fault,
        seed=seed,
        commands=scene.commands,
        paths=scene.paths,
        observations=history,
        interventions=interventions,
        result=result,
    )


def discover(seed, policy):
    trials = []
    for repair in (None, "reacquire"):
        rows = [
            execute("F", kind, seed, policy, repair)
            for kind in ("healthy", "slip", "misplaced")
        ]
        trials.append(
            dict(
                repair=repair,
                score=sum(r["result"]["completed"] for r in rows),
                valid=all(not r["result"]["disturbed"] for r in rows),
                cost=sum(r["result"]["seconds"] for r in rows),
                trace=digest(rows),
            )
        )
    valid = [r for r in trials if r["valid"]]
    winner = max(valid, key=lambda r: (r["score"], -r["cost"]), default=None)
    return (winner["repair"] if winner else None), trials


def replay(row):
    scene = sim.Scene(random.Random(row["seed"]).uniform(-0.025, 0.025))
    for command in row["commands"][1:]:
        scene.move(*command)
    return (
        scene.paths == row["paths"]
        and scene.commands == row["commands"]
        and sim.evaluate(scene) == row["result"]
    )


def qualify(rows):
    from .curriculum import MIN_FAMILIES

    families = {r["family"] for r in rows}
    pairs = {(r["family"], r["arm"]) for r in rows}
    if (
        len(pairs) != len(rows)
        or pairs != {(f, a) for f in FAULTS for a in ARMS}
        or any(
            r["result"]["disturbed"]
            or (r["family"] == "healthy" and not r["result"]["completed"])
            for r in rows
        )
    ):
        return dict(stage="retained", reason="invalid_or_regressed")
    if len(families) < MIN_FAMILIES:
        return dict(
            stage="retained",
            reason="insufficient_independent_families",
            upper_bound=len(families),
        )
    scores = {(r["family"], r["arm"]): int(r["result"]["completed"]) for r in rows}
    rng = random.Random(0)
    comparisons = {}
    for arm in ARMS[:-1]:
        differences = [scores[f, "F"] - scores[f, arm] for f in sorted(families)]
        n = len(differences)
        lower = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(2000))[99]
        comparisons[arm] = dict(gain=sum(differences) / n, lower=lower)
    passed = all(c["gain"] >= 0.05 and c["lower"] > 0 for c in comparisons.values())
    return dict(stage="canary" if passed else "retained", comparisons=comparisons)


def audit_recordings(path):
    """Compare aligned provider traces. The input labels are supplied by the recorder."""
    import math
    from ..hosts.cosmos_osmo_bridge import CosmosSyntheticTrajectoryAuditor
    from ..hosts.groot_policy_proxy import GR00TPolicySafetyProxy

    document = json.loads(path.read_text(encoding="utf-8"))
    if document["schema"] != "robot-recordings/1" or not document["episodes"]:
        raise ValueError("invalid recordings")
    seen = set()
    errors = []
    outcomes = {}
    audits = []
    for episode in document["episodes"]:
        source = episode["source"]
        key = (source, episode["episode_id"])
        if (
            source
            not in ("cosmos", "newton", "isaaclab", "measured", "mujoco", "gr00t")
            or key in seen
        ):
            raise ValueError("unknown or duplicate recording")
        seen.add(key)
        if not all(
            isinstance(episode[field], str) and episode[field]
            for field in (
                "episode_id",
                "revision",
                "calibration",
                "clock",
                "controller",
                "scene",
            )
        ):
            raise ValueError("incomplete provenance")
        times = episode["acquired_ns"]
        actions = episode["actions"]
        if (
            len(times) < 2
            or len(times) != len(actions)
            or any(type(t) is not int or t < 0 for t in times)
            or any(b - a != 20_000_000 for a, b in zip(times, times[1:]))
            or any(
                len(row) != 7 or not all(math.isfinite(x) for x in row)
                for row in actions
            )
        ):
            raise ValueError("expected 50 Hz Panda joint positions")
        if source == "cosmos":
            audits.append(
                CosmosSyntheticTrajectoryAuditor("franka_emika_panda").audit_episodes(
                    [episode]
                )
            )
        if source == "gr00t":

            class RecordedPolicy:
                def get_action(self, obs):
                    return actions

            proxy = GR00TPolicySafetyProxy(RecordedPolicy(), robot="franka_emika_panda")
            verdict = proxy.get_action({"observed_at_s": 0.0}, now_s=0.0)
            audits.append(
                dict(id=key, allowed=verdict["allowed"], safe_steps=verdict["k_safe"])
            )
        if "completed" in episode:
            if source == "cosmos" or type(episode["completed"]) is not bool:
                raise ValueError("invalid completion label")
            outcomes.setdefault(
                (episode["scene"], episode["controller"], episode["episode_id"]), {}
            )[source] = episode["completed"]
        for event in episode.get("predictions", []):
            if (
                event["planned_digest"] != digest(actions)
                or event["acquired_ns"] not in times
            ):
                continue
            predicted = event["predicted_xyz"]
            observed = event["observed_xyz"]
            if (
                len(predicted) != 3
                or len(observed) != 3
                or not all(math.isfinite(x) for x in [*observed, *predicted])
            ):
                raise ValueError("invalid position")
            errors.append(math.dist(predicted, observed))
    paired = [v for v in outcomes.values() if len(v) > 1]
    return dict(
        digest=digest(document),
        count=len(seen),
        paired=len(paired),
        disagreements=sum(len(set(v.values())) > 1 for v in paired),
        matched_predictions=len(errors),
        mean_error_m=sum(errors) / len(errors) if errors else None,
        audits=audits,
        offline_only=True,
    )


def advance_route(host, candidate, verdict, seed):
    """Run a frozen simulation revision on fresh cases, once per seed."""
    limits = {"canary": 3600, "trial": 259200, "followup": 86400, "serving": 604800}
    stages = {
        "canary": "trial",
        "trial": "followup",
        "followup": "serving",
        "serving": "serving",
    }
    with host.registry.transaction(True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS sorting_route(
                   id INTEGER PRIMARY KEY, generation INTEGER, body TEXT, revision TEXT,
                   stage TEXT, started REAL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS sorting_evidence(
                   revision TEXT, seed INTEGER, body TEXT, PRIMARY KEY(revision,seed))""")
        current = db.execute("SELECT * FROM sorting_route WHERE id=1").fetchone()
        if not current or current["stage"] == "retired":
            revision = digest(candidate)
            if verdict["stage"] != "canary" or (
                current and current["revision"] == revision
            ):
                return dict(stage="baseline")
            generation = current["generation"] + 1 if current else 1
            db.execute(
                "INSERT OR REPLACE INTO sorting_route VALUES(1,?,?,?,?,?)",
                (generation, encode(candidate), revision, "canary", time.time()),
            )
            return dict(stage="canary", revision=revision)
        revision = current["revision"]
        stage = current["stage"]
        elapsed = time.time() - current["started"]
        try:
            frozen = json.loads(current["body"])
            valid = digest(frozen) == revision and 0 <= elapsed < limits[stage]
        except (ValueError, KeyError):
            valid = False
        if (
            valid
            and db.execute(
                "SELECT 1 FROM sorting_evidence WHERE revision=? AND seed=?",
                (revision, seed),
            ).fetchone()
        ):
            return dict(stage=stage, revision=revision)
    evidence = []
    if valid:
        cases = ("healthy",) if stage == "canary" else FAULTS
        for fault in cases:
            episode = execute(
                "F", fault, seed + 200003, frozen["policy"], frozen["repair"]
            )
            evidence.append(episode)
            if (
                episode["result"]["disturbed"]
                or not replay(episode)
                or (fault in frozen["required"] and not episode["result"]["completed"])
            ):
                valid = False
                break
    with host.registry.transaction(True) as db:
        next_stage = stages[stage] if valid else "retired"
        changed = db.execute(
            """UPDATE sorting_route SET stage=?,generation=generation+1,started=?
            WHERE id=1 AND generation=?""",
            (
                next_stage,
                time.time() if next_stage != stage else current["started"],
                current["generation"],
            ),
        )
        if not changed.rowcount:
            return dict(stage="superseded")
        db.execute(
            "INSERT OR IGNORE INTO sorting_evidence VALUES(?,?,?)",
            (revision, seed, encode(evidence)),
        )
        return dict(stage=next_stage, revision=revision)


def study(host, seed, recordings=None):
    import mujoco
    from .robot_transfer import exercise, station_run

    policy = train(seed)
    repair, trials = discover(seed, policy)
    rows = [
        execute(a, f, seed + 100003, policy, repair if a == "F" else None)
        for f in FAULTS
        for a in ARMS
    ]
    results = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        results[arm] = dict(
            assigned=len(group),
            completed=sum(r["result"]["completed"] for r in group),
            interventions=sum(len(r["interventions"]) for r in group),
            simulated_seconds=round(sum(r["result"]["seconds"] for r in group), 4),
        )
    verdict = qualify(rows)
    candidate = dict(
        policy=policy,
        repair=repair,
        required=[
            r["family"] for r in rows if r["arm"] == "F" and r["result"]["completed"]
        ],
    )
    report = dict(
        schema="sorting/1",
        seed=seed,
        backend="mujoco",
        version=mujoco.__version__,
        fixture="parallel_jaws",
        simulation_only=True,
        recordings=recordings,
        policy=policy,
        repair=repair,
        trials=trials,
        results=results,
        qualification=verdict,
        route=advance_route(host, candidate, verdict, seed),
        transfers=exercise(host, seed, rows),
        facility={
            r["family"]: station_run(r, door_open=r["family"] != "occlusion")
            for r in rows
            if r["arm"] == "F"
        },
        modules_present={
            module: find_spec(module) is not None
            for module in ("isaaclab", "newton", "gr00t", "cosmos_framework")
        },
    )
    body = encode(dict(report=report, episodes=rows))
    key = digest(json.loads(body))
    with host.registry.transaction(True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS robot_studies(id TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        db.execute("INSERT OR IGNORE INTO robot_studies VALUES(?,?)", (key, body))
    return dict(id=key, **report)


def run(args):
    from .deliveries import Host

    host = Host(readonly=bool(args.id))
    if not args.id:
        return study(
            host,
            args.seed,
            audit_recordings(args.recordings) if args.recordings else None,
        )
    with host.registry.transaction() as db:
        row = db.execute(
            "SELECT body FROM robot_studies WHERE id=?", (args.id,)
        ).fetchone()
    if not row:
        raise ValueError("unknown study")
    record = json.loads(row["body"])
    consistent = digest(record) == args.id and all(
        replay(r) for r in record["episodes"]
    )
    return dict(id=args.id, consistent=consistent, **record)
