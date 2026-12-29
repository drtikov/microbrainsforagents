"""Autonomous inspection campaigns. Simulation and hardware profiles stay separate."""

import json
import sqlite3
import time
from ..hosts.isaac_inspection import CASES, availability, backend
from . import inspection_transfer
from .deliveries import Host
from .mission_store import Journal
from .robot_evidence import trace
from .robot_missions import mission
from .supervisor_v7 import claim, release


def cycle(host, profile, seed, continuous=False, *, drill=None):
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
        arm = "C"
        cases = CASES
        route_generation = 0
        if drill:
            from .security_trials import active

            arm, route_generation = active(journal, drill)
            if profile != "inspection-replay" or arm not in ("A", "C"):
                raise ValueError("invalid rollback exercise")
            cases = ("glare",)
        index = seed + (batch if continuous else 0) * len(CASES)
        results = []
        consistent = True
        for offset, case in enumerate(cases):
            report = mission(
                host,
                profile,
                factory,
                index + offset,
                case,
                arm=arm,
                scope=drill or "pilot",
                guard=renew,
                generation=generation,
            )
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
            arm=arm,
            route_generation=route_generation,
            missions=results,
            consistent=consistent,
            verified=sum(
                r["state"] == "verified" and not r.get("prior_execution")
                for r in results
            ),
            seed=index,
        )
    finally:
        release(journal, scope, generation, advance)


def command(args):
    if args.operation == "inventory-visit":
        return inspection_transfer.inventory_mission(
            Host(), args.seed, args.map_generation, count_conflict=args.count_conflict
        )
    if args.operation == "robot-trace-v9":
        try:
            if getattr(args, "export", None):
                from .robot_evidence import export_bundle, verify_bundle
                from .verification import digest, encode

                bundle = export_bundle(Host(readonly=True), args.mission)
                pin = digest(bundle)
                if not verify_bundle(bundle, pin):
                    raise ValueError("incomplete export")
                with args.export.open("x", encoding="utf8") as file:
                    file.write(encode(bundle))
                return dict(consistent=True, pin=pin, mission=args.mission)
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
