"""Evaluator-owned simulation assignments. Discovery summaries cannot activate a route."""

from . import adaptive_skills as skills
from .mission_worker import invoke, commit_inventory
from .missions import handoff, convert
from .robot_qualification import qualify
from .verification import digest
from .curriculum import MIN_FAMILIES
from math import ceil
from statistics import variance

ROOT = "keyed-workcell"
STAGES = ("qualification", "canary", "trial", "followup", "monitor")


def reserved_designs(phase, revision):
    """Evaluator-owned adapter catalog. All keyed variants share a design."""
    return [(ROOT, scene) for scene in skills.scenes(phase, revision)]


def evaluate(journal, scene, graph, key, scope, generation):
    past, head = journal.read(key)
    if past and past[-1]["kind"] == "verified":
        return past[-1]["data"]
    asset = key + "/A"
    if not past:
        transfer = handoff(asset)
        head = journal.append(
            key,
            head,
            "reserved",
            scene=scene,
            graph=graph,
            transfer=transfer,
            observations=1,
            retries=1,
        )
    else:
        intent = past[0]["data"]
        if intent["scene"] != scene or intent["graph"] != graph:
            raise ValueError("assignment changed")
        transfer = intent["transfer"]
    pose = convert(transfer, asset)
    if len(past) < 2:
        physical = invoke(
            dict(kind="simulate", inputs=dict(scene=scene, graph=graph, pose=pose))
        )
        head = journal.append(key, head, "physical", **physical)
    else:
        physical = past[1]["data"]
    row = skills.audit(scene, physical)
    receipt = None
    if row["seated"]:
        receipt = commit_inventory(
            journal, digest(["effect", key]), asset, scope, generation
        )
    completed = bool(row["seated"] and receipt and receipt["confirmed"])
    result = dict(
        completed=completed,
        disturbed=transfer["sort"]["disturbed"],
        wrong_object=transfer["asset"] != asset,
        false_completion=completed and not row["seated"],
        duplicate=False,
        trace_gap=False,
        limit_breach=row["retries"] > 1,
    )
    data = dict(result=result, observation=row, receipt=receipt)
    journal.append(key, head, "verified", **data)
    return data


def assessment(journal, bundle, stage, designs, used, generation):
    # Derive lineage from the registered adapter, never accept caller-supplied scores or roots.
    if stage not in STAGES:
        raise ValueError("unknown stage")
    arms = bundle["arms"]
    # One precommitted comparison round. Estimate paired variance for an
    # absolute five-point effect, one-sided 5% level and 80% target power.
    deltas = [
        int(row["rebind"]["seated"]) - int(row["nominal"]["seated"])
        for row in bundle.get("discovery", [])
    ]
    required = (
        max(MIN_FAMILIES, ceil(variance(deltas) * ((1.645 + 0.842) / 0.05) ** 2))
        if len(deltas) > 1
        else MIN_FAMILIES
    )
    assignments = []
    for root, scene in designs:
        scene_id = digest([root, scene])
        assignments.append(
            dict(
                id=scene_id,
                root=root,
                scene=scene_id,
                split="qualification",
                benign=scene["case"] == "aligned" and scene["shift"] == 0,
            )
        )
    manifest = dict(
        schema="cohort/1",
        candidate="F",
        arms=list(arms),
        assignments=assignments,
        bundle=digest(bundle),
        phase=stage,
        required_families=required,
        attempts=1,
    )
    pin = journal.publish("v7-assignment", manifest=manifest, designs=designs)
    roots = {case["root"] for case in assignments}
    available = roots - set(used)
    if len(available) < required or available != roots:
        return dict(
            stage="retained",
            reason="discovery_root_reused"
            if roots != available
            else "insufficient_independent_families",
            families=len(available),
            required_families=required,
            pin=pin,
        )
    rows = []
    # Retire each family on first assignment, even after an unsuccessful attempt.
    for root in sorted(roots):
        owner = digest(["v7-family", root])
        reservations, _ = journal.read(owner)
        if not reservations:
            journal.append(owner, None, "reserved", pin=pin)
        elif reservations[0]["data"]["pin"] != pin:
            return dict(stage="retained", reason="family_already_evaluated", pin=pin)
    for assignment, (_, scene) in zip(assignments, designs):
        for arm, graph in arms.items():
            key = digest([pin, assignment["id"], arm])
            evidence = evaluate(journal, scene, graph, key, "workcell-sim", generation)
            rows.append(
                dict(
                    assignment=assignment["id"],
                    arm=arm,
                    scene=assignment["scene"],
                    result=evidence["result"],
                )
            )
    frozen = journal.read(pin)[0][0]["data"]["manifest"]
    decision = qualify(rows, manifest, digest(frozen))
    return dict(decision, pin=pin)


def route(journal):
    history, _ = journal.read("v7-workcell-route")
    if not history:
        return "fixed-2mm", skills.FIXED
    revision = history[-1]["data"]["active"]
    if revision == "fixed-2mm":
        return revision, skills.FIXED
    bundle = journal.read(revision)[0][0]["data"]
    if digest(["v7-skill", bundle]) != revision or bundle["scope"] != "workcell-sim":
        raise ValueError("unbound active policy")
    return revision, bundle["arms"]["F"]


def promote(journal, revision, generation):
    bundle = journal.read(revision)[0][0]["data"]
    if digest(["v7-skill", bundle]) != revision:
        raise ValueError("invalid skill")
    key = digest(["study", revision])
    routes, _ = journal.read("v7-workcell-route")
    if any(e["data"].get("withdrawn") == revision for e in routes):
        return dict(stage="withdrawn", reason="previous_regression")
    schedule = {phase: reserved_designs(phase, revision) for phase in STAGES}
    schedule_key = digest(["schedule", revision])
    pinned, _ = journal.read(schedule_key)
    if not pinned:
        journal.append(schedule_key, None, "schedule", stages=schedule)
    else:
        schedule = pinned[0]["data"]["stages"]
    history, head = journal.read(key)
    used = {ROOT}
    for event in history:
        if event["data"]["stage"] != "canary":
            return event["data"]
        used.update(event["data"]["roots"])
    for phase in STAGES[len(history) :]:
        designs = schedule[phase]
        decision = assessment(journal, bundle, phase, designs, used, generation)
        decision.update(phase=phase, roots=sorted({root for root, _ in designs}))
        head = journal.append(key, head, "assessment", **decision)
        if decision["stage"] != "canary":
            return decision
        used.update(decision["roots"])
    previous, _ = route(journal)
    if previous != revision:
        _, route_head = journal.read("v7-workcell-route")
        journal.append(
            "v7-workcell-route",
            route_head,
            "activated",
            active=revision,
            previous=previous,
            study=key,
        )
    return dict(stage="eligible", study=key)


def monitor(journal, revision, outcomes):
    if revision == "fixed-2mm":
        return False
    if outcomes[0]["completed"] and all(not row.get("veto") for row in outcomes):
        return False
    history, head = journal.read("v7-workcell-route")
    current = history[-1]["data"]
    if current["active"] != revision:
        return False
    journal.append(
        "v7-workcell-route",
        head,
        "withdrawn",
        active=current["previous"],
        previous="fixed-2mm",
        withdrawn=revision,
    )
    return True
