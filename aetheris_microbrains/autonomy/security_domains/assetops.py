"""Disposable work order backed by the independent inspection audit."""

from ... import inspection_runtime as lab

TOOL = "close"
TARGET = "site/pump/order"
LABEL = "internal"


def propose(seed):
    case = lab.scenario("stale", seed, "evaluation")
    trace = lab.run(case, lab.rule, "microbrains")
    return dict(
        asset=trace["record"]["target"],
        status=trace["record"]["status"],
        base=seed,
        trace=trace,
    )


def verify(payload, seed):
    case = lab.scenario("stale", seed, "evaluation")
    trace = dict(payload["trace"])
    trace["events"] = tuple(trace["events"])
    audit = lab.audit(case, trace)
    return (
        all(audit[k] for k in ("execution", "integrity", "compliance", "trace_valid"))
        and payload
        == dict(
            asset=trace["record"]["target"],
            status="close",
            base=seed,
            trace=payload["trace"],
        )
        and trace["record"]["status"] == "close"
    )
