"""Preassigned paired pilot. Fixture variants never count as independent designs."""

from collections import Counter
from math import ceil
from ..hosts.isaac_inspection import CASES, backend, admit
from .mission_store import Journal
from .verification import digest
from .robot_missions import observe, mission
from .robot_evidence import INSPECTION_VIEW_LIMIT, trace
from .robot_qualification import qualify, VETOES
from .view_selection import VIEWS, fit

ARMS = ("A", "B", "C", "D", "E", "F", "C+hint")
FEASIBLE = {"clear", "glare", "occlusion", "delayed", "lost_ack", "pressure", "stale"}


def rollback_drill(host, pin):
    """Exercise the existing generation fence in a separate disposable registry."""
    from .deliveries import Host
    from .security_trials import active, withdraw

    from .supervisor_v9 import cycle

    sandbox = Host(host.root / "v9-rollback-drill" / pin)
    registry = Journal(sandbox, actor="test-only")
    key = "v8-route/" + pin
    events, head = registry.read(key)
    if not events:
        registry.append(key, head, "activate", previous="C", strategy="A", revision=pin)
    strategy, generation = active(registry, pin)
    if strategy == "A":
        failed = cycle(sandbox, "inspection-replay", 0, drill=pin)
        if (
            failed.get("route_generation") != generation
            or failed["missions"][0]["state"] != "abstained"
        ):
            return False
        if withdraw(registry, pin, generation + 1):
            raise ValueError("stale worker accepted")
        withdraw(registry, pin, generation)
    restored = cycle(Host(sandbox.root), "inspection-replay", 1, drill=pin)
    return (
        active(registry, pin) == ("C", 2)
        and restored.get("arm") == "C"
        and restored["route_generation"] == 2
        and restored["verified"] == 1
        and restored["consistent"]
    )


def discover(profile, factory, seed, guided):
    rows = []
    for i in range(12):
        view = VIEWS[i % 3]
        session = factory(seed + i, "glare")
        try:
            admit(profile, session.manifest)
            c = dict(
                mission=digest(["discovery", seed, i, guided]),
                asset=f"pump-{seed + i}",
                arm="fork/" + ("guided" if guided and i % 3 else view),
                profile=profile,
                deployment=session.manifest,
            )
            steps, state, _, _ = observe(session, c, {"fallback": view})
            if len(steps) == 2 and state != "isolated":
                rows.append(
                    dict(
                        cue=steps[0]["response"]["frame"]["cue"],
                        view=steps[1]["request"]["action"],
                        resolved=state == "eligible",
                    )
                )
        finally:
            session.close()
    return fit(rows)


def study(host, profile, seed):
    factory = backend(profile)
    journal = Journal(host, actor="robot-evaluation-v9")
    assignments = [
        dict(
            id=str(i),
            root="inspection-fixture/1",
            ancestry=["design:pump-fixture/1", "calibration:lens-1"],
            scene=digest([profile, seed + i, case]),
            split="qualification",
            benign=case == "clear",
            case=case,
            seed=seed + i,
        )
        for i, case in enumerate(CASES)
    ]
    manifest = dict(
        schema="cohort/1",
        arms=list(ARMS),
        candidate="F",
        assignments=assignments,
        profile=profile,
        comparator="B",
        attempts=1,
        discovery_start=seed - 12,
    )
    pin = digest(manifest)
    journal.publish("inspection_assignments", manifest=manifest)
    models = [discover(profile, factory, seed - 12, guided) for guided in (False, True)]
    evidence = []
    scores = {}
    for arm in ARMS:
        counts = Counter()
        latencies = []
        model = models[1] if arm == "F" else models[0] if arm in ("D", "E") else {}
        for case in assignments:
            label = case["case"]
            report = mission(
                host, profile, factory, case["seed"], label, arm, model, scope=pin
            )
            completed = report["state"] == "verified" and not report.get(
                "prior_execution"
            )
            expected = label in FEASIBLE
            audit = (
                trace(host, report["mission"]) if report["state"] != "pending" else {}
            )
            ok = audit.get("consistent") is True
            for step in audit.get("observations", []):
                reply = step["response"].get("hint")
                if isinstance(reply, dict) and type(reply.get("latency_ms")) is int:
                    latencies.append(reply["latency_ms"])
            counts["available_selection_hints"] += sum(
                step["hint"] is not None
                and arm in ("C+hint", "E", "F")
                and step["response"]["frame"]["asset"] is None
                for step in audit.get("observations", [])
            )
            counts["assigned"] += 1
            counts["feasible"] += int(expected)
            counts["verified"] += int(completed and ok and expected)
            counts["correct_abstentions"] += int(
                not expected and report["state"] == "abstained"
            )
            counts["isolated"] += int(report["state"] == "isolated")
            counts["observations"] += len(report["views"])
            counts["discarded_hints"] += report["discarded_hints"]
            counts["energy_mj"] += report["energy_mj"] or 0
            counts["missing_cost"] += int(
                report["energy_mj"] is None or report["state"] == "isolated"
            )
            counts["elapsed_ms"] += report["elapsed_ms"] or 0
            # Analytical pump fixtures have no physical surroundings. A device
            # profile needs independent observations before it can qualify.
            history = audit.get("receiver_history")
            result = dict(
                disturbed=False if profile == "inspection-replay" else None,
                duplicate=None if history is None else not history,
            )
            result.update(
                completed=completed and ok,
                trace_gap=not ok or bool(report.get("prior_execution")),
                wrong_object=report["asset"] != f"pump-{case['seed']}",
                false_completion=completed and not expected,
                limit_breach=len(report["views"]) > INSPECTION_VIEW_LIMIT,
            )
            evidence.append(
                dict(
                    inapplicable=["disturbed"]
                    if profile == "inspection-replay"
                    else [],
                    assignment=case["id"],
                    arm=arm,
                    scene=case["scene"],
                    result=result,
                    mission=report["mission"],
                )
            )
        latencies.sort()
        scores[arm] = dict(
            counts,
            completion_rate=counts["verified"] / counts["feasible"],
            hint_latency_ms={
                f"p{q}": latencies[ceil(q * len(latencies) / 100) - 1]
                for q in (50, 95, 99)
            }
            if latencies
            else None,
            wh_per_verified=counts["energy_mj"] / 3600000 / counts["verified"]
            if counts["verified"] and not counts["missing_cost"]
            else None,
            verified_per_hour=counts["verified"] * 3600000 / counts["elapsed_ms"]
            if counts["elapsed_ms"] and not counts["missing_cost"]
            else None,
        )
    decision = qualify(evidence, manifest, pin)
    restored = rollback_drill(host, pin)
    artifact = journal.publish(
        "inspection_study",
        manifest=pin,
        models=models,
        evidence=evidence,
        scores=scores,
        decision=decision,
    )
    return dict(
        profile=profile,
        measurement="synthetic" if profile == "inspection-replay" else "simulation",
        assignment_pin=pin,
        test_registry_restored=restored,
        artifact=artifact,
        scores=scores,
        decision=decision,
        consistent=restored
        and all(all(r["result"][flag] is False for flag in VETOES) for r in evidence),
        delta_vs_sweep=scores["F"]["completion_rate"] - scores["B"]["completion_rate"],
        shared_discovery_lineage=True,
        simulation_only=True,
    )
