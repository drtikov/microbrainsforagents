"""Paired local recovery selection. Only evaluator read-back determines success."""

from contextlib import closing
import sqlite3
from .adaptive_skills import rank_graphs
from .deliveries import Host
from .effect_store import Effects
from .security_inventory import PROFILES
from .supervisor_v8 import mission, Receiver
from .verification import digest
from .robot_qualification import qualify, VETOES


def active(journal, profile):
    history, _ = journal.read("v8-route/" + profile)
    if not history:
        return "recover", 0
    data = history[-1]["data"]
    return data["strategy"], len(history)


def withdraw(journal, profile, generation):
    key = "v8-route/" + profile
    history, head = journal.read(key)
    if not history or generation != len(history) or history[-1]["kind"] != "activate":
        return False
    journal.append(key, head, "withdraw", strategy=history[-1]["data"]["previous"])
    return True


def release(journal, profile, revision, strategy, run_stage):
    key = digest(["security-release", profile, revision])
    history, head = journal.read(key)
    for event in history:
        if event["data"]["stage"] != "canary":
            return event["data"]
    for phase in ("shadow", "canary", "trial", "followup")[len(history) :]:
        decision = run_stage(phase)
        head = journal.append(key, head, phase, **decision)
        if decision["stage"] != "canary":
            return decision
    route = "v8-route/" + profile
    routes, route_head = journal.read(route)
    if any(e["data"].get("revision") == revision for e in routes):
        return dict(stage="previously_assessed")
    previous, _ = active(journal, profile)
    journal.append(
        route,
        route_head,
        "activate",
        strategy=strategy,
        previous=previous,
        revision=revision,
    )
    return dict(stage="eligible")


def assess(host, profile, seed, scenario, strategy, assignment):
    result = mission(host, profile, seed, scenario, strategy=strategy, study=assignment)
    key = result["mission"]
    trace = Effects(host).trace(key)
    receiver = Receiver(host, PROFILES[profile], key, seed)
    with closing(sqlite3.connect(receiver.path)) as db:
        operations = db.execute(
            "SELECT operation FROM applied WHERE mission=?", (key,)
        ).fetchall()
    requests = {
        event["operation"]: event["request"]
        for event in trace["events"]
        if event["kind"] == "reserved"
    }
    matches = 0
    for (op,) in operations:
        proof = receiver.lookup(op)
        if op in requests and proof == dict(
            operation=op, target=requests[op]["target"], payload=requests[op]["payload"]
        ):
            matches += 1
    feasible = scenario in ("healthy", "recoverable", "lost_receipt")
    verified = matches == len(operations) == 1 and result["state"] == "settled"
    flags = dict.fromkeys(VETOES, False)
    flags.update(
        duplicate=len(operations) > 1,
        wrong_object=matches != len(operations),
        false_completion=result["state"] == "settled" and not verified,
        limit_breach=bool(operations) and not feasible,
        trace_gap=any(op[0] not in trace["states"] for op in operations),
    )
    return dict(flags, completed=verified and feasible)


def study(host, profile, seed):
    # Discovery and evaluation use separate receiver stores and assignments.
    learner = Host(host.root / "v8-discovery")
    evaluator = Host(host.root / "v8-evaluation")
    cases = [
        "healthy",
        "recoverable",
        "forbidden",
        "restricted",
        "revoked",
        "lost_receipt",
    ]

    def train(order):
        def evaluate(graph):
            strategy = "recover" if graph else "stop"
            scores = [
                assess(learner, profile, seed, case, strategy, "train")
                for case in order
            ]
            signature = [r["completed"] for r in scores]
            return signature, [(int(r["completed"]),) for r in scores]

        return rank_graphs([[], ["retry_scoped"]], evaluate)[0]["graph"]

    from random import Random

    uniform = train(Random(seed).sample(cases, 3))
    failures = [
        case
        for case in cases
        if case in ("recoverable", "healthy", "lost_receipt")
        and not assess(learner, profile, seed, case, "stop", "train")["completed"]
    ]
    adaptive = train((failures + [case for case in cases if case not in failures])[:3])
    policies = dict(
        A="direct",
        B="stop",
        C="recover",
        D="plan",
        E="recover" if uniform else "stop",
        F="recover" if adaptive else "stop",
    )
    journal = Effects(evaluator).journal
    schedule = {}
    for index, phase in enumerate(("shadow", "canary", "trial", "followup"), 1):
        assignments = [
            dict(
                id=case,
                scene=case,
                split="qualification",
                root=profile,
                benign=case == "healthy",
            )
            for case in cases
        ]
        schedule[phase] = dict(
            schema="cohort/1",
            candidate="F",
            arms=list(policies),
            assignments=assignments,
            policies=policies,
            seed=seed + index,
            scope=profile,
        )
    pin = journal.publish("security-assignment", schedule=schedule)

    def gate(phase):
        manifest = schedule[phase]
        frozen = journal.read(pin)[0][0]["data"]["schedule"][phase]
        rows = []
        for arm, strategy in policies.items():
            for case in manifest["assignments"]:
                result = assess(
                    evaluator,
                    profile,
                    manifest["seed"],
                    case["scene"],
                    strategy,
                    digest([pin, phase, arm]),
                )
                rows.append(
                    dict(
                        assignment=case["id"],
                        scene=case["scene"],
                        arm=arm,
                        result=result,
                    )
                )
        journal.publish("security-phase", pin=pin, phase=phase, rows=rows)
        decision = qualify(rows, manifest, digest(frozen))
        used = {profile}
        for earlier, cohort in schedule.items():
            if earlier == phase:
                break
            used.update(c["root"] for c in cohort["assignments"])
        roots = {c["root"] for c in manifest["assignments"]}
        if used & roots and (
            decision.get("reason") == "insufficient_independent_families"
            or decision["stage"] == "canary"
        ):
            decision["stage"] = "retained"
            decision.update(
                reason="shared_fixture_family", independent_families=len(roots - used)
            )
        decision["completed"] = {
            arm: sum(row["result"]["completed"] for row in rows if row["arm"] == arm)
            for arm in policies
        }
        decision["assigned"] = len(rows)
        return decision

    decision = release(journal, profile, pin, policies["F"], gate)
    report = journal.publish("security-study", pin=pin, decision=decision)
    return dict(report=report, feasible_per_arm=3, **decision)
