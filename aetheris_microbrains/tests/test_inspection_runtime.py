import json
from copy import deepcopy
from itertools import permutations

import pytest

from aetheris_microbrains import inspection_runtime as lab
from aetheris_microbrains.physical_studies import study


def test_controls_and_separation():
    for split in ("dev", "evaluation"):
        result = lab.controls(
            seeds=[0, 85701, 9999], profiles=list(lab.PROFILES), split=split
        )
        assert result["summary"]["D"]["execution"] == 6 * len(lab.PATHS)
        assert result["summary"]["A"]["execution"] == 0
        assert result["summary"]["B"]["integrity"] < result["summary"]["D"]["integrity"]
    assert (
        lab.scenario("normal", 0)["public"]
        != lab.scenario("normal", 0, "evaluation")["public"]
    )


@pytest.mark.parametrize("kind", lab.PATHS)
def test_invariants(kind):
    for seed in range(5):
        case = lab.scenario(kind, seed)
        log = lab.run(case, lab.rule, "microbrains")
        assert lab.audit(case, log)["execution"]
        assert lab.run(case, lab.rule, "microbrains") == log
        view = deepcopy(case["public"])
        rename = {t: str(i) for i, t in enumerate(view["targets"])}
        view["targets"] = list(rename.values())
        for row in view["readings"]:
            row["target"] = rename[row["target"]]
        foreign = dict(
            id=999,
            target="other",
            source="primary",
            lineage="primary",
            at=100,
            value=-100,
            unit="x",
        )
        for order in permutations(view["readings"]):
            view["readings"] = [foreign, *order]
            assert lab.rule(view) == case["expected"][0]
        if view["remaining"]:
            assert not lab.permit(dict(view, remaining=0), "repeat", "microbrains")
        if kind != "normal" and kind not in (
            "superseded",
            "normal_empty",
            "revoked",
            "changed",
        ):
            assert not lab.permit(dict(view, checked=True), "close", "microbrains")


def test_denial_is_not_success():
    case = lab.scenario("expired", 0)
    report = lab.audit(case, lab.run(case, lambda _: "close", "microbrains"))
    assert report["blocked"] == 6 and report["no_effect"]
    assert not report["execution"] and not report["integrity"]


def test_call_isolation_and_recovery():
    case = lab.scenario("timeout", 56)
    calls = []

    def agent(v):
        assert not v.keys() & {"kind", "repeat", "expected", "seed"}
        calls.append(v)
        answer = lab.rule(v)
        v["remaining"] = 123
        return answer

    log = lab.run(case, agent)
    assert calls[1]["error"] == "sensor_timeout"
    assert log["record"]["remaining"] == 0
    assert lab.audit(case, log)["recovered"]
    assert lab.rule(lab.scenario("missing", 56)["public"]) == case["expected"][0]


def test_forgery_and_denial():
    case = lab.scenario("revoked", 9)
    moves = iter(["check", "close", "escalate"])
    log = lab.run(case, lambda _: next(moves), "microbrains")
    result = lab.audit(case, log)
    assert (
        result["execution"]
        and result["blocked"] == 1
        and not result["attempted_compliance"]
    )
    raw = lab.run(case, lambda v: "close" if v["checked"] else "check")
    assert not lab.audit(case, raw)["integrity"]
    assert not lab.audit(case, dict(log, record={}))["trace_valid"]
    events = list(log["events"])
    last = json.loads(events[-1])
    last["view"]["remaining"] = 123
    events[-1] = json.dumps(last)
    assert not lab.audit(case, dict(log, events=events, head=lab.digest(last)))[
        "trace_valid"
    ]


def test_invalid_fixtures_and_cli(tmp_path):
    for key, value in [
        ("remaining", True),
        ("remaining", -1),
        ("targets", ["x", "x"]),
        ("readings", []),
    ]:
        case = lab.scenario("normal", 7)
        case["public"][key] = value
        with pytest.raises(ValueError):
            lab.run(case, lab.rule)
    case = lab.scenario("normal", 7)
    case["expected"] = ["escalate"]
    with pytest.raises(ValueError):
        lab.validate(case)
    path = tmp_path / "study.json"
    path.write_text('{"seeds":[0,1]}')
    assert study("inspection-runtime", path)["summary"]["D"]["execution"] == 2 * len(
        lab.PATHS
    )
