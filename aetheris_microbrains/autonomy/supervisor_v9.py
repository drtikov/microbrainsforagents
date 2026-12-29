"""Autonomous inspection campaigns. Simulation and hardware profiles stay separate."""

import json
import sqlite3
import time
from ..hosts.isaac_inspection import availability
from . import inspection_transfer
from .deliveries import Host
from .kernel import AutonomyKernel
from .mission_store import Journal
from .robot_evidence import trace

_KERNEL = AutonomyKernel()


def cycle(host, profile, seed, continuous=False, *, drill=None, mission_kind="pump_inspection", map_generation=1, count_conflict=False):
    return _KERNEL.run_campaign(
        host,
        profile,
        seed,
        continuous=continuous,
        drill=drill,
        mission_kind=mission_kind,
        map_generation=map_generation,
        count_conflict=count_conflict,
    )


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
