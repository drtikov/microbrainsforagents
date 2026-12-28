"""Unattended simulator and replay service. All stored effects are synthetic."""

import json
import sqlite3
import time
from .. import inspection_runtime as lab
from ..core.runtime_paths import file_lock
from . import curriculum, robot_effects, task_recovery, task_state
from .verification import digest, encode
from .operations import publish, drain

TABLES = (
    "CREATE TABLE IF NOT EXISTS v5_episodes(id TEXT PRIMARY KEY,body TEXT)",
    "CREATE TABLE IF NOT EXISTS v5_effects(id TEXT PRIMARY KEY,body TEXT,head TEXT)",
    "CREATE TABLE IF NOT EXISTS v5_models(id TEXT PRIMARY KEY,artifact TEXT,verdict TEXT)",
    "CREATE TABLE IF NOT EXISTS v5_routes(scope TEXT PRIMARY KEY,generation INTEGER,model TEXT,stage TEXT,started REAL)",
    "CREATE TABLE IF NOT EXISTS v5_runs(id TEXT PRIMARY KEY,report TEXT)",
)


def initialize(host):
    if host.readonly:
        raise PermissionError("offline host")
    with host.registry.transaction(True) as db:
        for stmt in TABLES:
            db.execute(stmt)


def inspect(host, key):
    with host.registry.transaction() as db:
        row = db.execute("SELECT body FROM v5_episodes WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("unknown episode")
    try:
        record = json.loads(row[0])
        ok = digest(record) == key and task_recovery.replay(record)
    except (ValueError, TypeError, KeyError, StopIteration):
        return dict(id=key, consistent=False)
    return dict(id=key, consistent=ok, episode=record)


def inventory(host):
    with host.registry.transaction() as db:
        return [
            dict(
                id=r["id"],
                verdict=json.loads(r["verdict"]),
                parents=len(json.loads(r["artifact"])["parents"]),
                stage=r["stage"] or "offline",
            )
            for r in db.execute("""SELECT m.*,r.stage FROM v5_models m
            LEFT JOIN v5_routes r ON m.id=r.model ORDER BY m.rowid DESC LIMIT 20""")
        ]


def robotics(host, seed, backend=None):
    stand = robot_effects.stand()
    case = lab.scenario("stale", seed)
    asset, other = lab.scenario("ambiguous", seed)["public"]["targets"]
    effects = {}
    for fault in robot_effects.FAULTS:
        record = robot_effects.dispatch(host, seed, asset, stand, fault)
        key = record["command"]["id"]
        observed = robot_effects.explain(host, key)
        effects[fault] = dict(
            id=key,
            status=observed["status"],
            applications=observed.get("applications"),
            bound=robot_effects.observe_asset(observed, asset),
        )
    mission = None
    if effects["healthy"]["bound"] and case["public"]["targets"] == [asset]:
        mission = task_recovery.exercise(case, lambda v: "check", "J")
        with host.registry.transaction(True) as db:
            db.execute(
                "INSERT OR IGNORE INTO v5_episodes VALUES(?,?)",
                (digest(mission), encode(mission)),
            )
    report = dict(
        simulation_only=True,
        effects=effects,
        fleet=robot_effects.fleet(),
        mission=mission["result"] if mission else None,
        mission_episode=digest(mission) if mission else None,
        assets=[asset, other],
    )
    if backend:
        try:
            report["platforms"] = robot_effects.platforms(backend)
        except (ImportError, RuntimeError, ValueError) as error:
            report["platforms"] = dict(status="unavailable", reason=str(error))
    return report


def once(host, seed=0, model=None, backend=None, kinds=None):
    initialize(host)
    selected = tuple(lab.PATHS) if kinds is None else tuple(kinds)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(lab.PATHS)
    ):
        raise ValueError("invalid case selection")
    with file_lock(host.root / "supervisor-v5", timeout_s=2):
        scope = digest(["inspection/1", model or "scripted_check", selected])
        next_seed = (seed + 1000003) % 2**31
        fresh = [
            lab.scenario(k, next_seed, "evaluation", "compressor") for k in selected
        ]
        active = task_state.evaluate_active(
            host,
            scope,
            fresh,
            lambda: lab.ollama(model, next_seed) if model else lambda v: "check",
        )
        dev = task_recovery.compare(
            seed=seed,
            kinds=[k for k in selected if k not in curriculum.HOLDOUT],
            model=model,
        )
        challenges = curriculum.generate(dev)
        candidate = curriculum.fit(challenges, seed)
        evaluation = task_recovery.compare(
            seed=seed,
            kinds=selected,
            split="evaluation",
            profile="compressor",
            model=model,
            specialist=candidate,
        )
        verdict = curriculum.qualify(evaluation)
        report = dict(
            seed=seed,
            model=model or "scripted_check",
            simulation_only=True,
            results=task_recovery.summary(evaluation),
            episodes=[digest(r) for r in evaluation],
            opportunities=len(challenges),
            qualification=verdict,
            active_episodes=[digest(r) for r in active],
        )
        try:
            report["robotics"] = robotics(host, seed, backend)
        except (ImportError, RuntimeError, ValueError) as error:
            report["robotics"] = dict(status="unavailable", reason=str(error))
        with host.registry.transaction(True) as db:
            db.executemany(
                "INSERT OR IGNORE INTO v5_episodes VALUES(?,?)",
                ((digest(r), encode(r)) for r in dev + evaluation + active),
            )
            report["artifact"] = curriculum.record(
                db, scope, candidate, challenges, verdict
            )
            key = digest(report)
            if db.execute(
                "INSERT OR IGNORE INTO v5_runs VALUES(?,?)", (key, encode(report))
            ).rowcount:
                publish(
                    db,
                    "v5_study",
                    key,
                    artifact=report["artifact"],
                    qualification=verdict,
                )
        drain(host)
        return report


def run(args):
    from .deliveries import Host

    host = Host(readonly=args.operation == "replay-episode")
    if args.operation == "replay-episode":
        return inspect(host, args.id)
    if args.operation == "curriculum":
        initialize(host)
        return dict(models=inventory(host))
    seed = args.seed
    while True:
        try:
            report = once(host, seed, args.model, args.robot_backend, args.kinds)
            if getattr(args, "workcell", False):
                from .robot_campaign import campaign

                try:
                    report["workcell"] = campaign(host, seed, 5)
                except (ImportError, RuntimeError, ValueError) as error:
                    report["workcell"] = dict(status="unavailable", reason=str(error))
                if not args.once:
                    print(encode(report["workcell"]), flush=True)
            if getattr(args, "sorting", False):
                from .robot_study import study

                try:
                    report["sorting"] = study(host, seed)
                except (ImportError, ValueError, RuntimeError) as error:
                    report["sorting"] = dict(status="unavailable", reason=str(error))
                if not args.once:
                    print(encode(report["sorting"]), flush=True)
        except (OSError, sqlite3.OperationalError) as error:
            if args.once:
                raise
            print(encode(dict(status="retry", reason=type(error).__name__)), flush=True)
            time.sleep(5)
            continue
        if args.once:
            return report
        seed = (seed + 1) % 2**31
        time.sleep(60)
