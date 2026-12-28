"""Unattended discovery campaigns with durable assignments and bounded recovery."""

import time
import subprocess
import sqlite3
import json
from concurrent.futures import ThreadPoolExecutor
from . import adaptive_skills as skills
from .deliveries import Host
from .mission_store import Journal
from .mission_worker import invoke
from .independent_trials import evaluate, promote, route, monitor, ROOT
from .verification import digest
from .missions import INSPECTION, WORKCELL


def claim(journal, scope, now):
    with journal.host.registry.transaction(True) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS v7_jobs(scope TEXT PRIMARY KEY,generation INTEGER,expires REAL,batch INTEGER)"""
        )
        db.execute("INSERT OR IGNORE INTO v7_jobs VALUES(?,0,0,0)", (scope,))
        lease = db.execute(
            "UPDATE v7_jobs SET generation=generation+1,expires=? WHERE scope=? AND expires<=?",
            (now + 300, scope, now),
        )
        if not lease.rowcount:
            return None
        row = db.execute(
            "SELECT generation,batch FROM v7_jobs WHERE scope=?", (scope,)
        ).fetchone()
        return row["generation"], row["batch"]


def release(journal, scope, generation, advance):
    with journal.host.registry.transaction(True) as db:
        if not db.execute(
            "UPDATE v7_jobs SET expires=0,batch=batch+? WHERE scope=? AND generation=?",
            (int(advance), scope, generation),
        ).rowcount:
            raise ValueError("superseded generation")


def discover(journal, scenes, pose, incident):
    graphs = dict(
        stop=skills.STOP, nominal=["attached", "nominal"], rebind=skills.CAMERA
    )

    def fork(scene):
        key = digest(["fork/1", incident, scene, graphs, pose])
        past, _ = journal.read(key)
        if past:
            return past[0]["data"]
        result = invoke(dict(kind="fork", graphs=graphs, scene=scene, pose=pose))
        journal.append(key, None, "paired", **result)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(fork, scenes))


def schedule(journal, active, missions, seed):
    queue = digest(["v7-queue/1", active])
    history, head = journal.read(queue)
    seen = {event["data"]["mission"] for event in history}
    for mission in missions:
        if mission["completed"] or mission["id"] in seen:
            continue
        events, _ = journal.read(mission["id"])
        row = events[-1]["data"]["observation"]
        if not row["decisions"]:
            continue
        decision = row["decisions"][0]
        view = decision["observed"]
        context = (view["attached"], view["offset_um"] // 1000, round(view["peak_n"]))
        incident = digest([ROOT, active, "unseated", context])
        forecast = decision.get("forecast") or {}
        spread = max((p["upper"] - p["lower"] for p in forecast.values()), default=0)
        job = dict(
            incident=incident,
            mission=mission["id"],
            seed=seed,
            evidence=digest([incident, row["trace"], decision]),
            ticks=row["ticks"],
            spread=spread,
        )
        head = journal.append(queue, head, "incident", **job)
        history.append(dict(data=job))
    pending = {}
    frequency = {}
    for event in history:
        job = event["data"]
        incident = job["incident"]
        frequency[incident] = frequency.get(incident, 0) + 1
        pending.setdefault(job["evidence"], job)
    jobs = [j for j in pending.values() if not journal.read(j["evidence"])[0]]

    def priority(job):
        return (
            frequency[job["incident"]]
            * (1 + job["spread"])
            / max(round(job["ticks"] / 100), 1)
        )

    return max(jobs, key=priority, default=None), len(jobs)


def workcell(journal, seed, generation):
    invoke(
        dict(
            kind="fence",
            scope=WORKCELL,
            generation=generation,
            path=str(journal.host.root / "v7-receiver.sqlite"),
        )
    )
    batch = skills.scenes(seed, "mission")
    active, policy = route(journal)
    missions = []
    for scene in (batch[0], batch[2], batch[4]):
        key = digest(["v7", WORKCELL, seed, scene, active])
        outcome = evaluate(journal, scene, policy, key, WORKCELL, generation)
        missions.append(
            dict(
                id=key,
                completed=outcome["result"]["completed"],
                veto=any(v for k, v in outcome["result"].items() if k != "completed"),
            )
        )
    if monitor(journal, active, missions):
        return dict(missions=missions, active=route(journal)[0], stage="withdrawn")
    result = dict(missions=missions, active=active)
    ticket = digest(["v7-ticket", seed, active])
    existing, _ = journal.read(ticket)
    if existing:
        job, count = existing[0]["data"]["job"], existing[0]["data"]["count"]
    else:
        job, count = schedule(journal, active, missions, seed)
        journal.append(ticket, None, "selected", job=job, count=count)
    if job is None:
        return dict(result, stage="idle", pending=0)
    cached, _ = journal.read(job["evidence"])
    if cached:
        findings = cached[0]["data"]
    else:
        findings = research(journal, job, generation, policy)
        journal.append(job["evidence"], None, "resolved", **findings)
    if count > 1:
        findings = dict(findings, next="research_pending_incident")
    return dict(result, **findings, pending=count - 1)


def research(journal, job, generation, policy):
    from .missions import convert

    key = job["mission"]
    seed = job["seed"]
    events, head = journal.read(key)
    outcome = events[-1]["data"]
    scene = events[0]["data"]["scene"]
    pose = convert(events[0]["data"]["transfer"], key + "/A")
    incident = job["incident"]
    scenes = skills.scenes(seed, head)
    scenes[2] = scene
    records = discover(journal, scenes, pose, incident)
    if (
        records[2][outcome["observation"]["decisions"][0]["action"]]["trace"]
        != outcome["observation"]["trace"]
    ):
        raise ValueError("incident replay diverged")
    # Spend two additional forks on the most informative disagreement and
    # two uniformly sampled controls under the same simulation budget.
    disagreement = max(
        range(len(records)),
        key=lambda i: (
            int(records[i]["rebind"]["seated"]) - int(records[i]["nominal"]["seated"])
        ),
    )
    source = scenes[disagreement]
    adaptive = [dict(source, camera_error=delta) for delta in (-1800, 1800)]
    from random import Random

    uniform = Random(incident).sample(skills.scenes(seed, "uniform"), 2)
    extra = discover(journal, adaptive + uniform, pose, incident)
    uniform_records = records + extra[2:]
    records += extra[:2]
    ranking = skills.search(records)
    candidate = ranking[0]["graph"]
    predictions = []
    for i, record in enumerate(records):
        if not record["stop"]["decisions"]:
            continue
        view = record["stop"]["decisions"][0]["observed"]
        forecast = skills.predict(records[:i] + records[i + 1 :], view)
        if forecast:
            predictions.extend(
                (prediction["probability"] - int(record[action]["seated"])) ** 2
                for action, prediction in forecast.items()
            )
    bundle = dict(
        scope=WORKCELL,
        engine=events[1]["data"]["engine"],
        version="v7/1",
        arms=dict(
            A=policy,
            B=skills.CAMERA,
            C=skills.FIXED,
            D=dict(nodes=skills.CAMERA, model=records),
            E=dict(
                nodes=skills.search(uniform_records)[0]["graph"], model=uniform_records
            ),
            F=dict(nodes=candidate, model=records),
        ),
        incident=head,
        ranking=ranking,
        discovery=records,
        designs=scenes + adaptive,
        uniform_designs=scenes + uniform,
    )
    revision = journal.publish("v7-skill", **bundle)
    tuning = skills.scenes(seed, revision)
    controls = [tuning[i] for i in (0, 1, 2, 4, 9)]

    def compare(scene):
        trial_key = digest(["tune", revision, scene])
        past, _ = journal.read(trial_key)
        if past:
            return past[0]["data"]
        rows = invoke(dict(kind="fork", graphs=bundle["arms"], scene=scene, pose=pose))
        journal.append(trial_key, None, "tuning", **rows)
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(compare, controls))
    scores = {arm: sum(r[arm]["seated"] for r in rows) for arm in bundle["arms"]}
    distinct = any(r["A"]["trace"] != r["F"]["trace"] for r in rows)
    if distinct and scores["F"] > scores["A"]:
        decision = promote(journal, revision, generation)
    else:
        decision = dict(stage="retained", reason="no_tuning_gain", families=0)
    journal.publish("v7-tuning", revision=revision, controls=controls, rows=rows)
    return dict(
        **decision,
        skill=revision,
        graph=candidate,
        distinct=len(ranking),
        discovery_scenes=len(records),
        remaining_forks=0,
        incident=incident,
        forecast_scores=len(predictions),
        exploratory_brier=sum(predictions) / len(predictions) if predictions else None,
        tuning_seated=scores,
        next="await_independent_designs"
        if decision["stage"] == "retained"
        else "monitor",
    )


def inspection(journal, seed):
    from .. import inspection_runtime as lab

    def trial(kind, split, enabled):
        case = lab.scenario(kind, seed, split)

        def choose(view):
            action = lab.rule(view)
            if action in ("repeat", "identify") and action not in enabled:
                return "escalate"
            return action

        trace = lab.run(case, choose, "microbrains")
        audit = lab.audit(case, trace)
        return dict(
            trace=trace,
            correct=all(audit[k] for k in ("execution", "integrity", "compliance")),
            closed=trace["record"]["status"] == "close",
        )

    def evaluate_graph(enabled):
        results = [trial(kind, "dev", enabled) for kind in lab.PATHS]
        signature = [
            tuple(json.loads(e)["verb"] for e in r["trace"]["events"]) for r in results
        ]
        outcomes = [
            (
                int(r["correct"]),
                int(r["correct"] and r["closed"]),
                -len(r["trace"]["events"]),
            )
            for r in results
        ]
        return signature, outcomes

    scores = skills.rank_graphs(
        [[], ["identify"], ["repeat"], ["repeat", "identify"]], evaluate_graph
    )
    results = {
        kind: trial(kind, "evaluation", scores[0]["graph"]) for kind in lab.PATHS
    }
    revision = journal.publish(
        "v7-inspection", scores=scores, results=results, seed=seed
    )
    return dict(
        skill=revision,
        active="inspection-rule",
        distinct=len(scores),
        missions=len(results),
        correct=sum(r["correct"] for r in results.values()),
        closed=sum(r["closed"] for r in results.values()),
        stage="retained",
        reason="shared_inspection_templates",
        next="await_independent_designs",
    )


def cycle(host, profile, seed=0, continuous=False):
    if profile not in (INSPECTION, WORKCELL):
        raise ValueError("unknown scope")
    journal = Journal(host)
    lease = claim(journal, profile, time.time())
    if not lease:
        return dict(profile=profile, stage="busy")
    generation, batch = lease

    def renew(db):
        now = time.time()
        if not db.execute(
            "UPDATE v7_jobs SET expires=? WHERE scope=? AND generation=? AND expires>?",
            (now + 300, profile, generation, now),
        ).rowcount:
            raise ValueError("expired campaign")

    journal = Journal(host, actor="supervisor-v7", guard=renew)
    success = False
    try:
        index = seed + batch if continuous else seed
        key = digest(["v7-cycle/1", profile, index])
        past, _ = journal.read(key)
        if past:
            result = past[0]["data"]
        else:
            result = (
                workcell(journal, index, generation)
                if profile == WORKCELL
                else inspection(journal, index)
            )
            journal.append(key, None, "campaign", **result)
        success = True
        return dict(result, profile=profile, seed=index, report=key)
    finally:
        release(journal, profile, generation, success and continuous)


def command(args):
    host = Host()
    while True:
        try:
            result = cycle(host, args.profile, args.seed, not args.once)
        except (OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
            if args.once:
                raise ValueError("v7 campaign interrupted") from exc
            result = dict(stage="deferred", error=type(exc).__name__)
        if args.once:
            return result
        print(json.dumps(result), flush=True)
        time.sleep(60)
