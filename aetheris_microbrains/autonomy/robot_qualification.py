"""Audit paired outcomes against a precommitted simulation cohort."""

from collections import defaultdict
import math
from statistics import mean
from .verification import digest
from .curriculum import MIN_FAMILIES

VETOES = (
    "disturbed",
    "wrong_object",
    "false_completion",
    "duplicate",
    "trace_gap",
    "limit_breach",
)


def family_components(assignments):
    """Collapse transitive ancestry before splitting or counting families."""
    parent = {}

    def find(root):
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    owners = {}
    for row in assignments:
        root = row["root"]
        parent.setdefault(root, root)
        lineage = row.get("ancestry")
        if not isinstance(lineage, list) or not lineage:
            raise ValueError("unknown ancestry")
        for ancestor in lineage:
            if not isinstance(ancestor, str) or not ancestor.strip():
                raise ValueError("unknown ancestor")
            other = owners.setdefault(ancestor, root)
            parent[find(root)] = find(other)
    return {root: find(root) for root in parent}


def qualify(rows, manifest, pin):
    def reject(reason):
        return dict(stage="retained", reason=reason)

    if digest(manifest) != pin or manifest["schema"] != "cohort/1":
        return reject("manifest_mismatch")
    arms = manifest["arms"]
    candidate = manifest["candidate"]
    if (
        not isinstance(arms, list)
        or any(type(a) is not str or not a for a in arms)
        or len(arms) < 2
        or len(set(arms)) != len(arms)
        or candidate not in arms
    ):
        return reject("invalid_comparators")
    assigned = {}
    lineage = {}
    scene_roots = {}
    identifiers = set()
    assignments = manifest["assignments"]
    if any("ancestry" in row for row in assignments):
        try:
            components = family_components(assignments)
        except (ValueError, TypeError, KeyError):
            return reject("unknown_ancestry")
        assignments = [dict(row, root=components[row["root"]]) for row in assignments]
    for case in assignments:
        root = case["root"]
        split = case["split"]
        if (
            any(
                type(case[name]) is not str or not case[name]
                for name in ("id", "root", "scene")
            )
            or split
            not in ("qualification", "training", "tuning", "followup", "regression")
            or lineage.setdefault(root, split) != split
            or not case["scene"]
            or scene_roots.setdefault(case["scene"], root) != root
            or case["id"] in identifiers
            or type(case["benign"]) is not bool
        ):
            return reject("lineage_leak")
        identifiers.add(case["id"])
        if split == "qualification":
            assigned[case["id"]] = case
    scores = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["assignment"], row["arm"])
        case = assigned.get(key[0])
        if (
            not case
            or key in seen
            or key[1] not in arms
            or row["scene"] != case["scene"]
        ):
            return reject("assignment_mismatch")
        seen.add(key)
        result = row["result"]
        if any(result.get(flag) is not False for flag in VETOES):
            return reject("violation_or_missing_evidence")
        if type(result["completed"]) is not bool or (
            case["benign"] and not result["completed"]
        ):
            return reject("invalid_or_regressed")
        scores[case["root"], row["arm"]].append(int(result["completed"]))
    if len(seen) != len(arms) * len(assigned) or not any(
        c["benign"] for c in assigned.values()
    ):
        return reject("incomplete_cohort")
    roots = sorted({c["root"] for c in assigned.values()})
    if len(roots) < MIN_FAMILIES:
        return dict(
            stage="retained",
            reason="insufficient_independent_families",
            families=len(roots),
        )
    from ..world.stats import paired_bootstrap_ci

    comparisons = {}
    for arm in arms:
        if arm == candidate:
            continue
        deltas = [mean(scores[r, candidate]) - mean(scores[r, arm]) for r in roots]
        gain, lower, _ = paired_bootstrap_ci(deltas, alpha=0.10)
        comparisons[arm] = dict(gain=gain, lower=lower)
    passed = all(v["gain"] >= 0.05 and v["lower"] > 0 for v in comparisons.values())
    return dict(
        stage="canary" if passed else "retained",
        families=len(roots),
        comparisons=comparisons,
        manifest=pin,
    )


def matched_prediction(episode, event):
    samples = episode.get("applied", [])
    start = event.get("first_seq")
    end = event.get("last_seq")
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start <= end
        or end - start >= len(samples)
    ):
        return False
    window = [s for s in samples if start <= s["seq"] <= end]
    if (
        len(window) != end - start + 1
        or type(event.get("generation")) is not int
        or event["generation"] <= 0
    ):
        return False
    previous = -1
    for i, sample in enumerate(window, start):
        if (
            sample["seq"] != i
            or sample["generation"] != event["generation"]
            or sample["mode"] != "joint_pos"
            or sample["lost"] is not False
            or not previous < sample["time_ns"] <= event["acquired_ns"]
            or len(sample["action"]) != 7
            or any(
                type(x) not in (int, float) or not math.isfinite(x)
                for x in sample["action"]
            )
        ):
            return False
        previous = sample["time_ns"]
    return event["calibration"] == episode["calibration"] and event[
        "planned_digest"
    ] == digest([s["action"] for s in window])
