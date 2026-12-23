import json
from hashlib import sha256
import math
import pytest
from aetheris_microbrains import cli
from aetheris_microbrains.core.measurement_contract import assess, review
from aetheris_microbrains.diagnostic_episode import (
    pilot,
    fixture,
    exercise,
    calibrate,
    sequence,
)
from aetheris_microbrains.diagnostic_oracle import verify
from aetheris_microbrains.diagnostic_report import render
from aetheris_microbrains.tests.test_measurement_contract import PROFILE, obs


def pair(a, b, **overrides):
    profile = (
        dict(PROFILE, require_reference=True, reference_lineage="reference") | overrides
    )
    ref = dict(profile, require_reference=False, lineage="reference", range=[0, 100])
    ref.pop("reference_lineage")
    args = dict(
        observation=obs(a),
        recorded_at_s=5,
        cutoff_s=5,
        profile=profile,
        prefix="head",
        after_s=1,
    )
    result = review(
        **args,
        reference=dict(
            observation=obs(b, lineage="reference"), profile=ref, recorded_at_s=5
        ),
    )
    return args, result


@pytest.mark.parametrize(
    "a,b",
    [
        (33, 32.9),
        (32.9, 33),
        (39, 39.1),
        (39.1, 39),
        (33, math.nextafter(33, 0)),
        (39, math.nextafter(39, 40)),
    ],
)
def test_split(a, b):
    args, r = pair(a, b)
    assert r["classification"] == "boundary_uncertain" and not r["eligible"]
    assert r["next_review"] == "repeat_measurement" and "reference_receipt" not in r
    assert len(r["readings"]) == 2 and not assess(**args)["eligible"]


def test_intervals():
    assert pair(36, 36, exact=False)[1]["classification"] == "insufficient"
    assert (
        pair(33.05, 33.1, uncertainty=0.1)[1]["classification"] == "boundary_uncertain"
    )
    assert pair(33, 33.2)[1]["eligible"]
    assert pair(33, 33.21)[1]["classification"] == "disagreement"
    assert pair(32, 32.1)[1]["classification"] == "outside_range"
    args, r = pair(36, 36, uncertainty=0.05)
    item = r["reference_receipt"]
    assert item["version"] == 2
    key = "reference:" + item["binding"]
    assert assess(**args, receipts={key: item})["eligible"]
    for change in (
        dict(version=1),
        dict(lineage="other"),
        dict(after_s=0),
        dict(prefix="other"),
        dict(reference_hash="wrong"),
    ):
        assert not assess(**args, receipts={key: dict(item, **change)})["eligible"]
    assert not assess(**args, band=(36, 37), receipts={key: item})["eligible"]
    item["reference"]["observation"]["measurement"]["value"] = 32
    assert not assess(**args, receipts={key: item})["eligible"]


def test_oracle_and_terminal():
    r = pilot()
    assert (
        r["ok"]
        and r["false_closures"] == r["unnecessary_escalations"] == 0
        and len(r["cases"]) == 18
    )
    assert sum(x["closure"] for x in r["cases"]) == 4
    assert r["cases"][6]["history"]["steps"][-1]["remaining"] == ["combined"]
    assert all(not c["closure"] for c in r["cases"][8:12])
    rows = fixture()
    raw = b"".join((json.dumps(x, sort_keys=True) + "\n").encode() for x in rows)
    logs = []
    for row in rows:
        exercise(row, logs)
    assert verify(raw, r["fixture_sha256"], logs)
    logs[0]["events"][0]["observation"]["passed"] = False
    with pytest.raises(ValueError):
        verify(raw, r["fixture_sha256"], logs)
    with pytest.raises(ValueError):
        verify(raw[:-2], r["fixture_sha256"])
    page = render(r)
    assert (
        "http:" not in page
        and "https:" not in page
        and "fixture-" not in page
        and "innerHTML" not in page
    )


def test_inspection_budget():
    initial = dict(
        models={"a": {"x": [1, 2]}, "b": {"x": [1, 3]}},
        required=["x"],
        readings=[],
        gate_decision="allow",
        allowed=["probe"],
        options={
            "probe": dict(
                available=True,
                read_only=True,
                lineage="meter",
                price=2,
                duration_s=1,
                outcomes={"a": {"1": 1}, "b": {"2": 1}},
            )
        },
    )
    kw = dict(initial=initial, events=[], start_s=1, deadline_s=4, budget=2)
    assert sequence(**kw)["steps"][0]["recommended"] == "probe"
    assert sequence(**dict(kw, budget=1))["stop"] == "budget_or_catalog_exhausted"
    assert (
        sequence(**dict(kw, events=[dict(choice="probe", time_s=5, outcome="2")]))[
            "stop"
        ]
        == "expired"
    )
    initial["gate_decision"] = "deny"
    assert sequence(**kw)["stop"] == "policy"


def test_calibration():
    profile = dict(endpoint="inspection", regime="A", revision="r", horizon_s=2)
    kw = dict(profile, min_support=4)
    rows = [
        dict(
            profile,
            asset=str(i),
            time_s=i * 10,
            followup_s=i * 10 + 2,
            probability=0.4 if i % 2 else 0.6,
            outcome=bool(i % 2),
            executed=True,
            independent=True,
            citation=str(i),
            split=("development", "calibration", "evaluation")[i // 6],
        )
        for i in range(18)
    ]
    r = calibrate(rows=rows, **kw)
    assert r["curve"] == [(0.6, 0.5)] and not r["automatic_promotion"]
    assert r["status"] == "retain_baseline"
    assert calibrate(rows=rows[:12], **kw)["status"] == "insufficient_support"
    rows[-1]["time_s"] = 0
    with pytest.raises(ValueError):
        calibrate(rows=rows, **kw)


def test_archive_rejects_bad_pin(tmp_path):
    from aetheris_microbrains.process_archive import metadata

    p = tmp_path / "t.csv"
    p.write_text("index\n1\n1\n")
    with pytest.raises(ValueError):
        metadata(p, "bad")
    with pytest.raises(ValueError):
        metadata(p, sha256(p.read_bytes()).hexdigest())


def test_preview_cli(tmp_path, capsys):
    path = tmp_path / "diagnostics.html"
    assert cli.main(["lab", "industrial-demo", "--html", str(path)]) == 0
    assert path.is_file() and json.loads(capsys.readouterr().out)["ok"]


def test_pinned_calibration(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.decision_review import capture
    from aetheris_microbrains.tests.test_temporal_decisions import COST

    runs = []
    for j, lane in enumerate(("development", "calibration", "evaluation")):
        path = tmp_path / lane
        with Recorder.open(path) as recorder:
            for i in range(4):
                t = j * 20 + i * 3
                ids = dict(decision_id=str(i), operation_id="op")
                capture(
                    recorder,
                    "decision",
                    **ids,
                    asset=f"{lane}{i}",
                    endpoint="inspection",
                    regime="press",
                    horizon_s=2,
                    as_of_s=t,
                    until_s=t + 2,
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
                capture(recorder, "execution", **ids, action="check", at_s=t + 1)
                capture(
                    recorder,
                    "outcome",
                    **ids,
                    action="check",
                    at_s=t + 2,
                    status="failure" if i % 2 else "success",
                )
        runs.append(
            dict(
                split=lane,
                root=str(path),
                expected_sha256=sha256(
                    (path / "events.jsonl").read_bytes()
                ).hexdigest(),
            )
        )
    opts = dict(
        runs=runs,
        endpoint="inspection",
        regime="press",
        revision="v",
        horizon_s=2,
        min_support=4,
    )
    r = calibrate(**opts)
    assert (
        r["provenance"] == "pinned_events"
        and r["missing"] == 0
        and r["constant"] == 0.25
    )
    runs[1]["expected_sha256"] = "wrong"
    with pytest.raises(ValueError):
        calibrate(**opts)


def test_hdf_import(tmp_path):
    h5py = pytest.importorskip("h5py")
    import io
    import zipfile
    from aetheris_microbrains.process_archive import inventory

    table = tmp_path / "t.csv"
    table.write_text(
        "index,category,geometry,oil_type,blankholder_force,split,has_oil,has_pointcloud\n0,1,A,X,100,test,True,True\n"
    )
    raw = io.BytesIO()
    with h5py.File(raw, "w") as f:
        group = f.create_group("force")
        group.attrs["columns"] = [
            "time",
            "load_cell_1",
            "load_cell_2",
            "load_cell_3",
            "load_cell_4",
            "punch_temp",
            "punch_pos",
            "total_force",
        ]
        group.attrs["units"] = ["s", "kN", "kN", "kN", "kN", "degC", "mm", "kN"]
        group.create_dataset(
            "data",
            data=[
                [0.0, 1, 1, 1, 1, 0, 1, 4],
                [1.0, 2, 1, 1, 1, 0, 2, 5],
                [2.0, 1, 1, 1, 1, 0, 1, 4],
            ],
        )
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("0000.h5", raw.getvalue())
    pins = dict(
        table=sha256(table.read_bytes()).hexdigest(),
        archive=sha256(archive.read_bytes()).hexdigest(),
    )
    r = inventory(table=table, archive=archive, pins=pins, include_curves=True)
    assert (
        r["rows"][0]["measured"] == [[1, 4000], [2, 5000]]
        and r["status"] == "coverage_only"
    )
