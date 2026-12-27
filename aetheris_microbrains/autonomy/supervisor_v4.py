"""Opt-in supervisor. V3 retains all destination and repair decisions."""

import secrets
import sqlite3
import subprocess
import time
from ..core.runtime_paths import file_lock
from . import campaigns, intake, observations, operations, specialists
from .verification import digest, encode
from .prevention import propose
from .scheduling import schedule


def plan(db, keys):
    snap = observations.snapshot(db, keys)
    if snap is None:
        return None, keys
    scope, started, jobs = snap
    if any(
        db.execute("SELECT 1 FROM v4_members WHERE delivery=?", (key,)).fetchone()
        for key in keys
    ):
        return None, keys
    campaign = db.execute(
        "SELECT campaign FROM routes WHERE scope=?", (scope,)
    ).fetchone()[0]
    active = specialists.current(db)
    trial = None
    stage = "observe"
    arm = "baseline"
    swap = None
    order = keys.copy()
    if active and active["scope"] == scope:
        trial = active["id"]
        stage = active["stage"]
        artifact = specialists.model(active)
        if (
            not artifact
            or active["campaign"] != campaign
            or not active["started"] <= started < active["until_at"]
        ):
            return None, keys
        for group in {j["cluster"] for j in jobs}:
            if db.execute(
                """SELECT 1 FROM v4_members m JOIN v4_episodes e ON e.id=m.episode
                WHERE m.cluster=? AND e.experiment=? LIMIT 1""",
                (group, trial),
            ).fetchone():
                return None, keys
        swap = propose(jobs, artifact)
        if (
            stage in ("trial", "canary", "serving")
            and specialists.authority(db, active) > 0
        ):
            eligible_canary = (
                stage == "canary"
                and swap is not None
                and not db.execute(
                    "SELECT 1 FROM v4_episodes WHERE experiment=? AND stage='canary' AND arm='candidate'",
                    (trial,),
                ).fetchone()
            )
            if (
                eligible_canary
                or (stage == "trial" and secrets.randbelow(2))
                or (stage == "serving" and secrets.randbelow(10))
            ):
                arm = "candidate"
                if swap is not None:
                    order[swap], order[swap + 1] = order[swap + 1], order[swap]
    key = digest([campaign, started, keys])
    db.execute(
        "INSERT INTO v4_episodes VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL)",
        (key, scope, campaign, started, encode(jobs), trial, stage, arm, swap),
    )
    db.executemany(
        "INSERT INTO v4_members VALUES(?,?,?)",
        ((j["id"], key, j["cluster"]) for j in jobs),
    )
    return key, order


def sweep(host):
    with host.registry.transaction(True) as db:
        keys = schedule(db, 32)
        key, order = plan(db, keys)
    actual = []
    outcomes = []
    if order != keys:
        with host.registry.transaction(True) as db:
            active = specialists.current(db)
            ep = db.execute("SELECT * FROM v4_episodes WHERE id=?", (key,)).fetchone()
            if (
                not active
                or active["id"] != ep["experiment"]
                or active["stage"] != ep["stage"]
                or specialists.authority(db, active) <= 0
                or not specialists.model(active)
                or time.time() >= active["until_at"]
                or schedule(db, 32) != keys
                or not observations.snapshot(db, keys)
            ):
                order = keys
                db.execute("UPDATE v4_episodes SET arm='fallback' WHERE id=?", (key,))
                if active and active["id"] == ep["experiment"]:
                    specialists.transition(
                        db, active, "retired", "changed_before_dispatch"
                    )
    for delivery in order:
        actual.append(delivery)
        outcomes.append(host.reconcile(delivery))
    if key:
        observations.finish(host, key, actual)
    return outcomes


def once(host):
    observations.initialize(host)
    with file_lock(host.root / "v4-supervisor", timeout_s=2):
        report = {}
        with host.registry.transaction(True) as db:
            db.execute(
                "UPDATE v4_episodes SET result='[]',actual='[]' WHERE result IS NULL"
            )
        report["campaigns"] = campaigns.cycle(host)
        try:
            report["specialists"] = specialists.cycle(host)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with host.registry.transaction(True) as db:
                active = specialists.current(db)
                if active:
                    specialists.transition(db, active, "retired", "worker_failure")
            report["learning_error"] = type(exc).__name__
        report["outcomes"] = sweep(host)
        report["intake"] = intake.discover(host)
        if report["intake"].get("accepted"):
            # Recheck the watchdog before admitting a second experimental episode.
            with host.registry.transaction(True) as db:
                active = specialists.current(db)
                if (
                    active
                    and db.execute(
                        """SELECT 1 FROM v4_episodes WHERE experiment=?
                 AND result='[]' LIMIT 1""",
                        (active["id"],),
                    ).fetchone()
                ):
                    specialists.transition(db, active, "retired", "incomplete_episode")
            report["outcomes"].extend(sweep(host))
        with host.registry.transaction() as db:
            report["recent_decisions"] = [
                dict(r)
                for r in db.execute(
                    "SELECT id,stage,arm,swap FROM v4_episodes ORDER BY started DESC LIMIT 5"
                )
            ]
        report["published"] = operations.drain(host)
        return report


def run(host, once_only):
    while True:
        try:
            result = once(host)
            if once_only:
                return result
        except (OSError, sqlite3.Error, subprocess.SubprocessError, ValueError):
            if once_only:
                raise
        time.sleep(2)
