"""Noninteractive host commands for the managed expression worker."""

import json
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time
import uuid


def register(parser):
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in (
        "demo",
        "recover-demo",
        "outcomes",
        "read-effect",
        "reconcile",
        "campaign",
        "supervisor-v3",
        "supervisor-v4",
        "supervisor-v5",
        "supervisor-v6",
        "supervisor-v7",
        "supervisor-v8",
        "supervisor-v9",
        "robot-inventory",
        "robot-study-v9",
        "robot-trace-v9",
        "inventory-visit",
        "verify-inspection",
        "effect-status",
        "dag-status",
        "effect-service",
        "security-inventory",
        "security-study",
        "security-trace",
        "mission-status",
        "replay-mission",
        "rerun-mission",
        "skill-lineage",
        "experiment-report",
        "robot-study",
        "robot-challenge",
        "robot-witness",
        "robot-qualify",
        "replay-episode",
        "curriculum",
        "opportunities",
        "specialists",
        "replay-decision",
        "replay-effect",
        "qualify",
        "supervise",
        "enroll",
        "check",
        "consume",
        "worker",
        "watchdog",
        "invoke",
        "status",
        "replay",
    ):
        p = commands.add_parser(name)
        if name == "inventory-visit":
            p.add_argument("--count-conflict", action="store_true")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--map-generation", type=int, default=1)
        if name in ("robot-inventory", "robot-study-v9", "supervisor-v9"):
            profiles = ("inspection-replay", "isaac-inspection", "orin-isaac-hil")
            if name == "robot-inventory":
                profiles += ("orin-nano-8gb",)
            p.add_argument("--profile", choices=profiles, default="inspection-replay")
        if name in ("supervisor-v9", "robot-study-v9"):
            p.add_argument("--seed", type=int, default=0)
        if name == "supervisor-v9":
            p.add_argument("--once", action="store_true")
        if name == "robot-trace-v9":
            p.add_argument("--export", type=Path)
            p.add_argument("--mission", required=True)
            p.add_argument("--offline", action="store_true", required=True)
        if name == "verify-inspection":
            p.add_argument("--bundle", type=Path, required=True)
            p.add_argument("--pin", required=True)
        if name == "effect-status":
            p.add_argument("--offline", action="store_true", required=True)
        if name == "dag-status":
            p.add_argument("--offline", action="store_true", required=True)
            p.add_argument("--dag-id", default=None)
        if name == "effect-service":
            p.add_argument("--once", action="store_true")
            p.add_argument("--max-items", type=int, default=32)
        if name in ("supervisor-v8", "security-inventory", "security-study"):
            from .security_inventory import PROFILES

            p.add_argument("--profile", choices=tuple(PROFILES), required=True)
            p.add_argument("--seed", type=int, default=0)
        if name == "supervisor-v8":
            p.add_argument("--once", action="store_true")
        if name == "security-trace":
            p.add_argument("--mission", required=True)
            p.add_argument("--offline", action="store_true", required=True)
        if name in ("supervisor-v6", "supervisor-v7"):
            p.add_argument(
                "--profile", choices=("workcell-sim", "inspection-sim"), required=True
            )
            p.add_argument("--once", action="store_true")
            p.add_argument("--seed", type=int, default=0)
        if name in (
            "mission-status",
            "replay-mission",
            "rerun-mission",
            "skill-lineage",
            "experiment-report",
        ):
            p.add_argument("--id", required=True)
        if name == "replay-mission":
            p.add_argument("--offline", action="store_true", required=True)
        if name == "robot-challenge":
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--budget", type=int, default=5)
        if name == "robot-witness":
            p.add_argument("--id", required=True)
        if name == "robot-qualify":
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--pin", required=True)
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument("--results", type=Path)
            mode.add_argument("--simulate", action="store_true")
        if name == "robot-study":
            p.add_argument("--seed", type=int, default=0)
            source = p.add_mutually_exclusive_group()
            source.add_argument("--id")
            source.add_argument("--recordings", type=Path)
        if name in ("reconcile", "campaign", "supervisor-v3", "supervisor-v4"):
            p.add_argument("--once", action="store_true")
        if name == "supervisor-v5":
            p.add_argument("--sorting", action="store_true")
            p.add_argument("--workcell", action="store_true")
            p.add_argument("--once", action="store_true")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--model")
            p.add_argument("--kinds", nargs="+")
            p.add_argument("--robot-backend", choices=("analytical", "mujoco"))
        if name in ("replay-effect", "replay-decision", "replay-episode"):
            p.add_argument("--id", required=True)
            p.add_argument("--offline", action="store_true")
        if name == "read-effect":
            p.add_argument("--id", required=True)
            p.add_argument("--allow-stale", action="store_true")
        p.add_argument("--json", action="store_true", help="JSON is the default output")
        if name in ("enroll", "worker", "invoke", "check"):
            p.add_argument("--target", required=True)
        if name == "consume":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--incident")
            group.add_argument("--event-file", type=Path)
        if name in ("status", "replay"):
            p.add_argument("--incident", required=True)
        if name == "enroll":
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("--repo", type=Path, default=Path.cwd())
            p.add_argument("--revision", default="HEAD")
        if name == "invoke":
            p.add_argument("--inputs", required=True)
        if name in ("check", "worker", "watchdog", "consume", "supervise"):
            p.add_argument("--once", action="store_true")
        if name == "check":
            p.add_argument("--enqueue-only", action="store_true")
        if name in ("demo", "qualify"):
            p.add_argument("--fail-canary", action="store_true")


def enroll_git(registry, name, repo, revision, plan):
    path = plan["path"]
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}\.py", path):
        raise ValueError("unsupported path")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", *args], cwd=repo, timeout=10
        )

    commit = (
        git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode()
        .strip()
    )
    entry = git("ls-tree", commit, "--", path).decode().split()
    if (
        len(entry) != 4
        or entry[0] not in ("100644", "100755")
        or entry[1] != "blob"
        or entry[3] != path
    ):
        raise ValueError("expected regular root module")
    if int(git("cat-file", "-s", entry[2])) > 2048:
        raise ValueError("oversized module")
    return registry.enroll(
        name, git("cat-file", "blob", entry[2]).decode("ascii"), plan, origin=commit
    )


def example():
    return (
        "def refresh(old, value):\n    return value if value > 0 else old\n",
        dict(
            path="refresh.py",
            epoch=1,
            limit=3,
            failure=4,
            target=[["invalid_refresh", [4, 0], None]],
            guards=[["valid", [4, 8], 8], ["fresh", [None, 0], None]],
            integration=[["negative", [2, -1], None]],
            canary=[
                ["startup", [None, 2], 2],
                ["preserve", [4, 5], 5],
                ["invalid", [9, 0], None],
            ],
        ),
    )


def demo(fail=False):
    from .controller import Controller
    from .store import Registry

    with tempfile.TemporaryDirectory() as d:
        c = Controller(Registry(Path(d) / "state.sqlite"), negative_control=True)
        source, plan = example()
        if fail:
            plan["canary"][0][2] = 3
        c.registry.enroll("demo", source, plan)
        before = c.invoke("demo", [4, 0])
        key = c.detect("demo", "first")
        result = c.consume(key)
        return dict(
            **result,
            before=before,
            after=c.invoke("demo", [4, 0]),
            replay=c.replay(key),
        )


def run(args):
    if args.operation == "effect-status":
        from .deliveries import Host
        from .effect_coordinator import inspect_effect_backlog

        return inspect_effect_backlog(Host(readonly=True))
    if args.operation == "dag-status":
        from .deliveries import Host
        from .effect_dag_coordinator import inspect_dag_status

        return inspect_dag_status(Host(readonly=True), dag_id=args.dag_id)
    if args.operation == "effect-service":
        from .deliveries import Host
        from .effect_service import EffectService

        svc = EffectService(Host())
        if args.once:
            return svc.tick(max_items=args.max_items)
        while True:
            rep = svc.tick(max_items=args.max_items)
            print(json.dumps(rep), flush=True)
            time.sleep(max(0.1, min(60.0, float(rep["next_due_in_s"]))))
    if args.operation == "verify-inspection":
        from .robot_evidence import verify_bundle

        return dict(
            consistent=verify_bundle(
                json.loads(args.bundle.read_text(encoding="utf8")), args.pin
            )
        )
    if args.operation in (
        "robot-inventory",
        "robot-study-v9",
        "supervisor-v9",
        "robot-trace-v9",
        "inventory-visit",
    ):
        from .supervisor_v9 import command

        return command(args)

    from .controller import Controller

    c = Controller()
    op = args.operation
    if op in (
        "supervisor-v8",
        "security-inventory",
        "security-study",
        "security-trace",
    ):
        from .supervisor_v8 import command

        return command(args)
    if op == "supervisor-v7":
        from .supervisor_v7 import command

        return command(args)
    if op in (
        "supervisor-v6",
        "mission-status",
        "replay-mission",
        "rerun-mission",
        "skill-lineage",
        "experiment-report",
    ):
        from .supervisor_v6 import command

        return command(args)
    if op in ("robot-challenge", "robot-witness"):
        from .deliveries import Host
        from . import robot_campaign

        if op == "robot-witness":
            return robot_campaign.witness(Host(readonly=True), args.id)
        return robot_campaign.campaign(Host(), args.seed, args.budget)
    if op == "robot-qualify":
        from .robot_qualification import qualify

        if args.simulate:
            from .deliveries import Host
            from . import workcell_trials

            return workcell_trials.run(
                Host(),
                json.loads(args.manifest.read_text(encoding="utf-8-sig")),
                args.pin,
            )

        return qualify(
            json.loads(args.results.read_text(encoding="utf-8-sig")),
            json.loads(args.manifest.read_text(encoding="utf-8-sig")),
            args.pin,
        )
    if op == "robot-study":
        from . import robot_study

        return robot_study.run(args)
    if op in ("supervisor-v5", "replay-episode", "curriculum"):
        from . import supervisor_v5

        return supervisor_v5.run(args)
    if op in ("supervisor-v4", "opportunities", "specialists", "replay-decision"):
        from .deliveries import Host
        from . import supervisor_v4, observations, specialists

        host = Host(readonly=op == "replay-decision")
        if op == "supervisor-v4":
            return supervisor_v4.run(host, args.once)
        if op == "replay-decision":
            return observations.replay(host, args.id)
        observations.initialize(host)
        return {op: specialists.status(host, op == "opportunities")}
    if op in (
        "recover-demo",
        "outcomes",
        "read-effect",
        "reconcile",
        "campaign",
        "supervisor-v3",
        "replay-effect",
    ):
        from .deliveries import Host
        from .campaigns import cycle

        if op == "recover-demo":
            from ..blackbox.delivery import demo as demo_v3

            return demo_v3()
        from . import intake, operations

        host = Host(readonly=op in ("replay-effect", "read-effect", "outcomes"))
        if op == "outcomes":
            return dict(outcomes=operations.metrics(host))
        if op == "read-effect":
            return operations.dispatch(host, args.id, allow_stale=args.allow_stale)
        if op == "replay-effect":
            return host.replay(args.id)
        while True:
            report = {}
            if op != "campaign":
                report["outcomes"] = host.sweep()
            if op == "supervisor-v3":
                report["intake"] = intake.discover(host)
                if report["intake"].get("accepted"):
                    report["outcomes"].extend(host.sweep())
            if op != "reconcile":
                report["campaigns"] = cycle(host)
            report["published"] = operations.drain(host)
            if args.once or op != "supervisor-v3":
                return report
            time.sleep(2)
    if op in ("supervise", "qualify"):
        from . import discovery

        return (
            discovery.demo(args.fail_canary)
            if op == "qualify"
            else discovery.supervise(args.once)
        )
    if op == "demo":
        return demo(args.fail_canary)
    if op == "enroll":
        return dict(
            base=enroll_git(
                c.registry,
                args.target,
                args.repo,
                args.revision,
                json.loads(args.plan.read_text(encoding="utf8")),
            )
        )
    if op == "invoke":
        return c.invoke(args.target, json.loads(args.inputs))
    if op == "status":
        return c.registry.status(args.incident)
    if op == "replay":
        return c.replay(args.incident)
    if op == "consume":
        if args.event_file:
            if args.event_file.stat().st_size > 512:
                raise ValueError("oversized event")
            event = json.loads(args.event_file.read_text(encoding="utf8"))
            if (
                not isinstance(event, dict)
                or set(event) != {"incident"}
                or not re.fullmatch("[a-f0-9]{64}", event["incident"])
            ):
                raise ValueError("expected incident reference")
            return c.consume(event["incident"])
        return c.consume(args.incident)
    if op == "check":
        key = c.detect(args.target, uuid.uuid4().hex)
        if key is None:
            return dict(state="healthy")
        return c.registry.status(key) if args.enqueue_only else c.consume(key)
    while True:
        restored = c.registry.watchdog() if op == "watchdog" else 0
        if op == "watchdog":
            result = dict(reconciled=restored)
        else:
            result = c.consume(name=args.target)
            if result is None:
                key = c.detect(args.target, uuid.uuid4().hex)
                result = c.consume(key) if key else dict(state="healthy")
        if args.once:
            return result
        time.sleep(2)


def main(args):
    try:
        result = run(args)
        print(json.dumps(result, indent=2))
        if args.operation in (
            "supervisor-v9",
            "robot-study-v9",
            "robot-trace-v9",
            "verify-inspection",
        ):
            if result.get("state") == "unavailable":
                return 2
            if result.get("consistent") is False:
                return 1
        if (
            args.operation in ("robot-study", "robot-witness")
            and result.get("consistent") is False
        ):
            return 1
        if (
            args.operation
            in (
                "replay",
                "replay-effect",
                "replay-decision",
                "replay-episode",
                "replay-mission",
                "rerun-mission",
            )
            and not result["consistent"]
        ):
            return 1
        if args.operation in ("check", "worker", "consume") and result.get(
            "state"
        ) not in ("healthy", "finalized", "queued"):
            return 1
        return 0
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        print(json.dumps(dict(state="unavailable", error=type(exc).__name__)))
        return 2
