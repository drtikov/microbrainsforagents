"""Aggregate-only offline export. Never combine domain scores."""

from collections import Counter
from .core.measurement_contract import digest
from .measurement_lab import require


def repairs(workspace, plan_id):
    from .trials import registry

    state = registry.explain(workspace, plan_id)
    sealed = state["registration"]["sealed"]
    spec = sealed["plan"]
    require("study" in sealed and state["protocol"] == 2)
    if not state["decision"]:
        return dict(
            status="open",
            expected=len(sealed["units"]),
            next="finalize_paired_attempts",
        )
    preview = registry.preview(workspace, plan_id)
    require(preview["closed"] and preview["live"] == "verified")
    report = state["decision"]["report"]
    linked = 0
    outcomes = Counter()
    for attempt in state["decision"]["attempts"]:
        metrics = attempt.get("study", {})
        if all(
            metrics.get(k)
            for k in ("evidence_digest", "proposed_digest", "selector_digest")
        ):
            linked += 1
        if attempt["status"] == "complete":
            outcomes[attempt["arm"] + "_success"] += int(attempt["success"])
            outcomes[attempt["arm"] + "_completed"] += 1
    formal = (
        spec["lane"] != "development"
        and report["families"] >= 30
        and report["review_candidate"]
    )
    return dict(
        status=report["verdict"],
        lane=spec["lane"],
        cutoff=spec["cutoff"],
        revision=sealed["scoring_revision"],
        baseline=spec["baseline"],
        candidate=spec["recall"],
        expected=report["expected"],
        missing=len(report["missing"]),
        outcomes=dict(outcomes),
        families=report["families"],
        ci95=report["ci95"],
        linked=linked,
        review_candidate=formal,
        next="independent_review" if formal else "collect_independent_families",
    )


def panels(*, industrial=None, robot=None, repair=None, expected_digest=None):
    views = {
        k: dict(status="unavailable", next="provide_pinned_input")
        for k in ("industrial", "robot", "repair")
    }
    if industrial is not None:
        from .episode_review import explain

        require("host" not in industrial)
        result = explain(**industrial)
        views["industrial"] = dict(
            status="inventory" if result["ok"] else "incomplete",
            denominator=result["total"],
            counts=result["counts"],
            excluded_runs=len(result["rejected_runs"]),
            revision="episode_review.v1",
            baseline="observed_actions",
            uncertainty="reviewer_unverified",
            next="verify_independent_outcomes",
        )
    if robot is not None:
        from .world.replay import run

        require(robot["backend"] in ("analytical", "mujoco"))
        report = run("go2", robot["backend"])
        require(robot["trace_digest"] == report["trace_digest"])
        views["robot"] = dict(
            status="simulation",
            backend=robot["backend"],
            revision=report["benchmark_revision"],
            baseline="benchmark_effort",
            denominator=len(report["traces"]),
            counts=report["final_status_counts"],
            unavailable={
                k: v["unavailable"] for k, v in report["comparison_counts"].items()
            },
            uncertainty="simulation_only",
            next="inspect_unavailable_stages",
        )
    if repair is not None:
        views["repair"] = repairs(**repair)
    # A stable result also commits to the source selection, without exporting paths.
    sources = dict(
        industrial=result["digest"] if industrial is not None else None,
        robot=robot["trace_digest"] if robot is not None else None,
        repair=repair["plan_id"] if repair is not None else None,
    )
    pin = digest(dict(views=views, sources=sources))
    return dict(
        authority=False,
        version=1,
        panels=views,
        stable_digest=pin,
        matches=None if expected_digest is None else pin == expected_digest,
        ok=(expected_digest is None or pin == expected_digest)
        and views["industrial"]["status"] != "incomplete",
    )
