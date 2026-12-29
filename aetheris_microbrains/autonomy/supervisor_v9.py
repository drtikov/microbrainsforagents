"""Autonomous inspection campaigns. Simulation and hardware profiles stay separate."""

import json
import sqlite3
import time
from ..hosts.isaac_inspection import CASES, availability, backend
from . import inspection_transfer as _inspection_transfer  # noqa: F401
from .deliveries import Host
from .mission_store import Journal
from .robot_evidence import trace
from .robot_missions import mission
from .supervisor_v7 import claim, release


def cycle(host, profile, seed, continuous=False):
    factory = backend(profile)
    scope = "v9/" + profile
    journal = Journal(host)
    lease = claim(journal, scope, time.time())
    if not lease:
        return dict(state="busy", profile=profile)
    generation, batch = lease

    def renew(db):
        now = time.time()
        if not db.execute(
            "UPDATE v7_jobs SET expires=? WHERE scope=? AND generation=? AND expires>?",
            (now + 300, scope, generation, now),
        ).rowcount:
            raise ValueError("expired inspection lease")

    advance = False
    try:
        index = seed + (batch if continuous else 0) * len(CASES)
        results = []
        consistent = True
        for offset, case in enumerate(CASES):
            report = mission(host, profile, factory, index + offset, case, guard=renew)
            if report["state"] != "pending":
                consistent &= trace(host, report["mission"])["consistent"]
            results.append(report)
            if not consistent:
                break
        advance = (
            continuous and consistent and all(r["state"] != "pending" for r in results)
        )
        return dict(
            profile=profile,
            simulation_only=True,
            missions=results,
            consistent=consistent,
            verified=sum(r["state"] == "verified" for r in results),
            seed=index,
        )
    finally:
        release(journal, scope, generation, advance)


def command(args):
    if args.operation == "robot-trace-v9":
        try:
            return trace(Host(readonly=True), args.mission)
        except (ValueError, TypeError, KeyError, sqlite3.Error, OSError):
            return dict(
                mission=args.mission,
                consistent=False,
                reason="incomplete_or_corrupt_evidence",
            )
    status = availability(args.profile)
    if args.operation == "robot-inventory":
        return status
    if not status["available"]:
        return dict(status, state="unavailable")
    host = Host()
    if args.operation == "robot-study-v9":
        from .robot_trials_v9 import study

        return study(host, args.profile, args.seed)
    while True:
        try:
            result = cycle(host, args.profile, args.seed, not args.once)
        except (OSError, ValueError, sqlite3.Error) as exc:
            if args.once:
                raise
            result = dict(state="deferred", error=type(exc).__name__)
        if args.once:
            return result
        print(json.dumps(result), flush=True)
        time.sleep(60)
