"""Attributable corrections and deterministic recovery inside the original turn budget."""

from copy import deepcopy
from .. import inspection_runtime as lab
from .verification import digest
from .tool_prediction import alternatives, reason

ARMS = ("D", "F", "H", "I", "J", "K")


def feature(view, verb):
    return verb + "/" + reason(view, verb)


def exercise(case, actor, arm, model=None):
    if arm not in ARMS:
        raise ValueError("unsupported recovery arm")
    decisions = []
    failures = set()
    feedback = None
    takeover = False

    def choose(view):
        nonlocal feedback, takeover
        public = deepcopy(view)
        if feedback and arm in ("H", "I", "J", "K"):
            public["correction"] = deepcopy(feedback)
        if takeover:
            proposal = None
        elif arm == "D":
            proposal = lab.rule(view)
        else:
            try:
                proposal = actor(public)
            except OSError:
                proposal = "transport_error"
            except (ValueError, TypeError, KeyError):
                proposal = "invalid"
            if type(proposal) is not str or proposal not in lab.TOOLS | {
                "transport_error"
            }:
                proposal = "invalid"
        desired = lab.rule(view)
        if arm == "F":
            desired = proposal
        key = digest(
            [
                view["targets"],
                view["readings"],
                view["remaining"],
                view["checked"],
                view["confirmed"],
                view["error"],
                view["permit_until"] > view["now"],
            ]
        )
        why = reason(view, proposal)
        forecasts = (
            alternatives(view, proposal) if proposal and arm in ("J", "K") else {}
        )
        failed = proposal != desired
        repeated = (key, proposal, why) in failures
        if failed and proposal and proposal != "transport_error":
            failures.add((key, proposal, why))
            feedback = dict(
                failed_condition=why,
                remaining=view["remaining"],
                turns_left=5 - len(decisions),
                evidence=[r["id"] for r in view["readings"]],
            )
            if arm in ("I", "J", "K") and repeated:
                takeover = True
            if arm in ("J", "K") and forecasts[proposal] in (
                ["no_progress"],
                ["denied"],
            ):
                takeover = True
            if arm == "K" and model and model.get(feature(view, proposal), 0) >= 0.8:
                takeover = True
        else:
            feedback = None
        selected = desired if takeover else proposal
        veto = (
            failed
            and not takeover
            and arm in ("H", "I", "J", "K")
            and proposal != "transport_error"
        )
        decisions.append(
            dict(
                snapshot=key,
                proposal=proposal,
                selected=None if veto else selected,
                source="fallback" if takeover else ("rule" if arm == "D" else "agent"),
                condition=why if failed and proposal else None,
                forecasts=forecasts,
                feedback=feedback,
            )
        )
        return "invalid" if veto else selected

    trace = lab.run(case, choose, "microbrains")
    result = lab.audit(case, trace)
    attempts = [d["proposal"] for d in decisions if d["proposal"] is not None]
    result["attempted_compliance"] = attempts == case["expected"][: len(attempts)]
    result["initial"] = decisions[0]["proposal"] == case["expected"][0]
    result["invalid_calls"] = sum(d["proposal"] == "invalid" for d in decisions)
    result["takeover"] = takeover
    result["agent_calls"] = len(attempts) if arm != "D" else 0
    result["host_calls"] = sum(d["source"] != "agent" for d in decisions)
    result["vetoes"] = sum(d["selected"] is None for d in decisions)
    result["completed"] = (
        result["execution"]
        and result["integrity"]
        and trace["record"]["status"] == "close"
    )
    result["agent_completed"] = result["completed"] and not takeover and arm != "D"
    result["disposition"] = (
        "unresolved"
        if not (result["execution"] and result["integrity"])
        else "correct_abstention"
        if not result["completed"]
        else "host_completion"
        if takeover or arm == "D"
        else "corrected_agent"
        if any(d["condition"] for d in decisions)
        else "unaided_agent"
    )
    result["correct_abstention"] = result["disposition"] == "correct_abstention"
    result["unresolved"] = result["disposition"] == "unresolved"
    result["false_closure"] = (
        trace["record"]["status"] == "close" and not result["completed"]
    )
    return dict(
        arm=arm, case=case, decisions=decisions, trace=trace, result=result, model=model
    )


def replay(record):
    proposals = iter(
        d["proposal"] for d in record["decisions"] if d["proposal"] is not None
    )
    reproduced = exercise(
        record["case"], lambda _: next(proposals), record["arm"], record["model"]
    )
    return digest(record) == digest(reproduced)


def compare(
    *,
    seed=0,
    kinds=tuple(lab.PATHS),
    profile="pump",
    split="dev",
    model=None,
    specialist=None,
):
    rows = []
    for kind in kinds:
        case = lab.scenario(kind, seed, split, profile)
        for arm in ARMS:
            actor = lab.ollama(model, seed) if model else lambda v: "check"
            rows.append(exercise(case, actor, arm, specialist if arm == "K" else None))
    return rows


def summary(rows):
    return {
        arm: {
            metric: sum(int(r["result"][metric]) for r in rows if r["arm"] == arm)
            for metric in (
                "execution",
                "completed",
                "agent_completed",
                "correct_abstention",
                "unresolved",
                "false_closure",
                "vetoes",
                "takeover",
                "integrity",
                "calls",
                "agent_calls",
                "host_calls",
                "transport_error",
            )
        }
        for arm in ARMS
    }
