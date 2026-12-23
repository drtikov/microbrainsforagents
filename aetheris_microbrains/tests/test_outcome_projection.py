import json
from hashlib import sha256
import pytest
from aetheris_microbrains import process_archive, grouped_calibration as grouped
from aetheris_microbrains.diagnostic_episode import pilot, calibrate
from aetheris_microbrains.diagnostic_report import render
from aetheris_microbrains.episode_review import explain, attempt
from aetheris_microbrains.outcome_panels import panels
from aetheris_microbrains.core.measurement_contract import digest
from aetheris_microbrains.tests.test_measurement_contract import PROFILE, obs


def test_empty_summary():
    c = calibrate(rows=[], endpoint="x", revision="v", regime="press", horizon_s=2)
    report = pilot()
    assert any(not a["eligible"] for c in report["cases"] for a in c["attempts"])
    assert "insufficient_support" in render(report, calibration=c)
    for bad in [dict(c, missing=-1), dict(c, version=True), dict(c, status="other")]:
        with pytest.raises(ValueError):
            render(report, calibration=bad)


@pytest.mark.parametrize("a,b", [(33, 32.9), (32.9, 33), (39, 39.1)])
def test_attempt(a, b):
    r = attempt(
        observation=obs(a),
        profile=dict(PROFILE, require_reference=True, reference_lineage="reference"),
        reference=dict(
            observation=obs(b, lineage="reference"),
            profile=dict(PROFILE, lineage="reference", range=[0, 100]),
            recorded_at_s=5,
        ),
        recorded_at_s=5,
        cutoff_s=5,
        prefix="p",
    )
    assert (
        r["classification"] == "boundary_uncertain"
        and r["intervals"]
        and not r["eligible"]
    )
    assert "reference_receipt" not in r


def test_episode_prefix(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.decision_review import capture
    from aetheris_microbrains.tests.test_temporal_decisions import COST

    runs = []
    for i in range(2):
        path = tmp_path / str(i)
        with Recorder.open(path) as r:
            ids = dict(decision_id="same", operation_id="m")
            capture(
                r,
                "decision",
                **ids,
                asset="asset",
                endpoint="inspection",
                regime="press",
                horizon_s=60,
                as_of_s=100,
                until_s=170,
                risk="low",
                gate_decision="allow",
                allowed=["check"],
                estimates={"check": COST},
                price_revision="p1",
                unit="USD",
                policy_revision="v",
                evidence=["measurement"],
                probability_source="fixture",
                rejections={},
            )
            capture(r, "execution", **ids, action="check", at_s=103)
            capture(r, "outcome", **ids, action="check", at_s=161, status="success")
        runs.append(
            dict(
                root=str(path),
                expected_sha256=sha256(
                    (path / "events.jsonl").read_bytes()
                ).hexdigest(),
            )
        )
    proj = explain(runs=runs + [runs[0]], as_of_s=150)
    assert proj == explain(runs=runs[::-1], as_of_s=150)
    assert proj["counts"] == {"pending": 2}
    assert all(
        "outcome" not in e["citations"] and not e["confirmation_eligible"]
        for e in proj["episodes"]
    )
    assert explain(runs=runs, as_of_s=165)["counts"] == {"censored": 2}
    assert explain(runs=runs, anchor="decision", as_of_s=165)["counts"] == {
        "observed": 2
    }
    assert not explain(runs=[dict(runs[0], expected_sha256="bad")], as_of_s=165)["ok"]
    c = calibrate(
        runs=[dict(runs[0], split="evaluation")],
        endpoint="inspection",
        regime="press",
        revision="v",
        horizon_s=60,
    )
    assert "insufficient_support" in render(pilot(), calibration=c)
    args = dict(industrial=dict(runs=runs, as_of_s=165))
    view = panels(**args)
    assert panels(**args, expected_digest=view["stable_digest"])["matches"]
    assert str(path) not in json.dumps(view)


def protocol():
    return dict(
        version=2,
        endpoint="inspection",
        regime="press",
        policy_revision="v",
        probability_source="est",
        clock="utc",
        horizon_s=2,
        start_s=10,
        calibration_s=30,
        evaluation_s=50,
        cutoff_s=70,
        design="new_families",
        anchor="execution",
        minimum=2,
        precision_rationale="fixture",
        margin=0,
        missing_limit=0.1,
        seed=456,
        actions=["check"],
        families={str(i): str(i) for i in range(6)},
    )


def test_grouped():
    plan = protocol()
    rows = [
        dict(
            identity=[i],
            asset=str(i),
            decision_time_s=11 + i * 10,
            observed_s=14 + i * 10,
            followup="observed",
            confirmation_eligible=True,
            action="check",
            horizon_anchor="execution",
            outcome=("failure" if i % 2 else "success"),
            probability=0.6 if i % 2 else 0.4,
            **{
                k: plan[k]
                for k in (
                    "endpoint",
                    "clock",
                    "horizon_s",
                    "regime",
                    "probability_source",
                    "policy_revision",
                )
            },
        )
        for i in range(6)
    ]
    result = grouped.score(plan, rows + [rows[0]])
    assert (
        result["exclusions"]["overlap"] == 1
        and result["scored"] == 6
        and result["candidate"] == 0
    )
    assert result == grouped.score(plan, list(reversed(rows)) + [rows[0]])
    with pytest.raises(ValueError):
        grouped.score(plan, rows + [dict(rows[-1], asset="0")])
    assert grouped.score(plan, rows[:-1])["status"] == "insufficient_support"
    forward = dict(plan, design="forward")
    known = [dict(e, asset=str(i % 2)) for i, e in enumerate(rows)]
    assert grouped.score(forward, known)["repeats"] == 4
    with pytest.raises(ValueError):
        grouped.score(forward, rows)
    with pytest.raises(ValueError):
        grouped.score(plan, [dict(rows[0], observed_s=30)] + rows[1:])
    pending = dict(rows[-1], identity=[99], followup="pending", decision_time_s=69)
    assert grouped.score(plan, rows + [pending])["status"] == "inconclusive"


def test_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(grouped.time, "time", lambda: 5)
    plan = dict(protocol(), minimum=30, families={str(i): str(i) for i in range(90)})
    pid = grouped.grouped(workspace=tmp_path, operation="register", plan=plan)[
        "plan_id"
    ]
    assert (
        grouped.grouped(workspace=tmp_path, operation="read", plan_id=pid)["receipts"][
            "group_plan"
        ]["sealed"]["plan"]
        == plan
    )
    with pytest.raises(ValueError):
        grouped.grouped(workspace=tmp_path, operation="finalize", plan_id=pid, runs=[])


def test_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(
        process_archive,
        "inventory",
        lambda **kw: dict(
            rows=[
                dict(
                    geometry="g",
                    holder_kn=1,
                    index=0,
                    condition="c",
                    curve_sha256="x",
                    measured=[[0, 1], [1, 1]],
                )
            ]
        ),
    )
    monkeypatch.setattr(
        process_archive,
        "metadata",
        lambda *a: {
            i: dict(
                geometry="g",
                blankholder_force=1000,
                sheet_metal_thickness=i,
                friction_coefficient=0.5,
                rddac="True",
            )
            for i in (1, 2)
        },
    )
    pins = dict(simulation_table="test", archive="a")
    rule = dict(geometry="g", holder_kn=1)
    m = dict(
        version=1,
        pins=pins,
        grid_mm=[0, 1],
        revision="v1",
        conditions={"c": rule},
        curve_pins={},
    )
    curves = {}
    for i in ("1", "2"):
        path = tmp_path / i
        path.write_text(
            json.dumps(dict(id=i, units=["mm", "N"], points=[[0, 0], [1, 2]]))
        )
        curves[i] = path
        m["curve_pins"][i] = sha256(path.read_bytes()).hexdigest()

    def run():
        return process_archive.mapping(
            inputs=dict(pins=pins, simulation_table="s"),
            manifest=m,
            expected_sha256=digest(m),
            curves=curves,
        )["rows"][0]

    assert run()["status"] == "descriptive_envelope"
    for k, v in (("sheet_metal_thickness", 1), ("friction_coefficient", 0.5)):
        rule[k] = dict(
            value=v, tolerance=0, source_kind="supplier_record", source_digest="a" * 64
        )
    assert run()["mean_absolute_n"] == 0.5
    curves["1"].write_text("bad")
    assert run()["status"] == "invalid_curve_or_support"


def test_stages():
    pytest.importorskip("numpy")
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.world.replay import stage_summary

    f = dict(clock="sim", time_s=1, units="Nm", mode="effort", joint_order=["a", "b"])
    stages = dict(final_action=dict(status="mismatched"))
    assert "cbf" in stage_summary(stages, f, f)["earlier_unavailable"]
    for delta in [dict(time_s=2), dict(joint_order=["b", "a"])]:
        assert stage_summary(stages, f, f | delta)["final_status"] == "unavailable"


def test_grouped_terminal_and_origin(tmp_path, monkeypatch):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.decision_review import capture
    from aetheris_microbrains.tests.test_temporal_decisions import COST
    from types import SimpleNamespace

    plan = dict(protocol(), minimum=30, families={str(i): str(i) for i in range(90)})
    path = tmp_path / "run"
    with Recorder.open(path) as r:
        ids = dict(decision_id="trial", operation_id="m")
        capture(
            r,
            "decision",
            **ids,
            asset="0",
            endpoint="inspection",
            regime="press",
            horizon_s=2,
            as_of_s=11,
            recorded_s=11,
            until_s=18,
            risk="low",
            gate_decision="allow",
            allowed=["check"],
            clock="utc",
            feature_times=[
                dict(clock="utc", observed_s=9, available_s=10, recorded_s=10)
            ],
            estimates={"check": COST},
            price_revision="p1",
            unit="USD",
            policy_revision="v",
            evidence=["measurement"],
            probability_source="est",
            rejections={},
        )
        capture(r, "execution", **ids, action="check", at_s=12, recorded_s=12)
        capture(
            r,
            "outcome",
            **ids,
            action="check",
            at_s=14,
            recorded_s=14,
            status="success",
        )
    runs = [
        dict(
            root=str(path),
            expected_sha256=sha256((path / "events.jsonl").read_bytes()).hexdigest(),
        )
    ]
    host = SimpleNamespace(
        origin=lambda *_: "operational",
        attest=lambda *_: dict(
            operator="a", reviewer="b", source_lineage="m", judge_lineage="n"
        ),
        complete=lambda *_: True,
    )
    assert not explain(runs=runs, as_of_s=20)["episodes"][0]["confirmation_eligible"]
    assert explain(runs=runs, as_of_s=20, host=host)["episodes"][0][
        "confirmation_eligible"
    ]
    monkeypatch.setattr(grouped, "time", SimpleNamespace(time=lambda: 5))
    pid = grouped.grouped(workspace=tmp_path, operation="register", plan=plan)[
        "plan_id"
    ]
    monkeypatch.setattr(grouped, "time", SimpleNamespace(time=lambda: 71))
    args = dict(workspace=tmp_path, plan_id=pid, runs=runs, operation="finalize")
    with pytest.raises(ValueError):
        grouped.grouped(**args)
    result = grouped.grouped(**args, host=host)
    assert (
        result["terminal"]
        and result["scored"] == 1
        and result["status"] == "insufficient_support"
    )
    with pytest.raises(ValueError):
        grouped.grouped(**args, host=host)
    assert (
        grouped.grouped(workspace=tmp_path, operation="read", plan_id=pid)["receipts"][
            "group_terminal"
        ]["result"]
        == result
    )


def test_html_replay(tmp_path):
    from aetheris_microbrains import cli

    args = tmp_path / "panels.json"
    args.write_text("{}")
    path = tmp_path / "preview.html"
    cmd = ["lab", "industrial-demo", "--panels-input", str(args), "--html", str(path)]
    assert cli.main(cmd) == 0
    data = path.read_bytes()
    assert b"provide_pinned_input" in data
    cli.main(cmd)
    assert path.read_bytes() == data
