"""Operator commands. Trusted runners use the SDK directly for assignment and verification."""

import argparse
from pathlib import Path
import sqlite3
import subprocess


def register(parser):
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("probe", "simulate", "enroll", "close", "report", "stop", "prune"):
        item = actions.add_parser(name)
        item.add_argument("--workspace", type=Path, default=argparse.SUPPRESS)
        if name == "probe":
            item.add_argument("--host", choices=("claude", "codex"), default="claude")
            item.add_argument("--repeats", type=int, default=1)
        if name == "simulate":
            item.add_argument("--pairs", type=int, default=388)
            item.add_argument("--baseline", type=float, default=0.4)
            item.add_argument("--lift", type=float, default=0.1)
        if name == "enroll":
            item.add_argument("--host", choices=("sdk", "claude", "codex"), default="sdk")
        if name == "close":
            item.add_argument("--enrollment", required=True)
        if name in ("stop", "report"):
            item.add_argument("--study", required=name == "stop")
        if name == "prune":
            item.add_argument("--withdraw", help="Erase one local enrollment or study by ID")


def run(args):
    workspace = args.workspace or Path.cwd()
    try:
        if args.action == "probe":
            from .probe import probe

            return probe(args.host, args.repeats)
        if args.action == "simulate":
            from .analysis import simulate

            return simulate(args.pairs, args.baseline, args.lift)
        from . import receipts, study

        if args.action == "enroll":
            return dict(authority=False, enrollment=receipts.enroll(workspace, args.host))
        if args.action == "close":
            receipts.Host(workspace, args.enrollment).close()
            return dict(authority=False, closed=True)
        if args.action == "prune":
            return receipts.prune(workspace, args.withdraw)
        if args.action == "stop":
            study.stop(workspace, args.study)
            return dict(authority=False, stopped=True)
        if args.study:
            return study.report(workspace, args.study)
        info = study.inspect_workspace(workspace)
        return dict(
            authority=False, readiness=info, field_requirements=study.field_requirements(info)
        )
    except (sqlite3.Error, subprocess.SubprocessError, OSError) as exc:
        return dict(ok=False, authority=False, error=type(exc).__name__)
