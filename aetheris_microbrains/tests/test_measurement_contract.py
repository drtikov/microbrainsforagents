import json
import math
import pytest
from aetheris_microbrains import cli
from aetheris_microbrains.core.measurement_contract import (
    assess,
    review,
    convert,
    digest,
)
from aetheris_microbrains.core.temporal_evidence import review_closure
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger
from aetheris_microbrains.measurement_lab import window, alternatives
from aetheris_microbrains.physical_studies import (
    transfer,
    channels,
    structure,
    degradation,
)

IDENTITY = dict(subject="pump", scope="repair", revision="v1")
CHANNEL = dict(
    quantity="volume_rate",
    channel="flow",
    lineage="primary",
    source_revision="g1",
    calibration_revision="c1",
)
PROFILE = dict(
    CHANNEL,
    task="scalar",
    input_unit="m3/h",
    unit="m3/h",
    clock="utc",
    calibration_s=[0, 50],
    max_age_s=20,
    range=[33, 39],
    tolerance=0.2,
    exact=True,
    max_skew_s=0.5,
)


def obs(value=36, t=5, **kwargs):
    return dict(
        IDENTITY,
        mode="live",
        observed_at_s=t,
        received_at_s=t,
        clock="utc",
        complete=True,
        measurement=dict(
            CHANNEL, measurement_version=1, value=value, unit="m3/h", window_ref=str(t)
        )
        | kwargs,
    )


def flow(value, actual, lineage="reference"):
    return review(
        observation=obs(value),
        profile=PROFILE,
        recorded_at_s=5,
        cutoff_s=5,
        reference=dict(
            observation=obs(actual, lineage=lineage),
            profile=dict(PROFILE, lineage=lineage, range=[0, 100]),
            recorded_at_s=5,
        ),
    )


def test_scale():
    assert flow(36, 36)["eligible"]
    assert flow(10, 36)["mapping"] == "suspect_scale"
    assert flow(10, 10)["asset"] == "outside_range"
    r = flow(8, 28.8)
    assert (
        not r["eligible"]
        and r["alternatives"] == {"L/s": 28.8}
        and r["asset"] == "outside_range"
    )
    assert flow(10, 36, "primary")["mapping"] == "unresolved"
    assert convert(180, "angle", "deg", "rad") == pytest.approx(math.pi)
    assert convert(1000, "duration", "ms", "s") == 1
    with pytest.raises(KeyError):
        convert(1, "torque", "Nm", "J")


@pytest.mark.parametrize(
    "change",
    [
        dict(value=True),
        dict(value=float("nan")),
        dict(unit="L/s"),
        dict(source_revision="g2"),
        dict(frame="tool"),
        dict(calibration_revision="x"),
        dict(quantity="length"),
    ],
)
def test_bad_input(change):
    assert not assess(obs(**change), PROFILE, recorded_at_s=5, cutoff_s=5)["eligible"]


def test_signal():
    limits = dict(jitter=0.01, missing=0, gap_s=0.26, clip=0, duration_s=1, rate_hz=4)
    profile = dict(
        PROFILE,
        task="frequency",
        period_s=0.25,
        rails=[0, 60],
        tone_hz=1,
        limits=dict(
            scalar=limits, frequency=dict(limits, leakage=0.1, noise_ratio=0.1)
        ),
    )
    samples = [[3.25 + 0.25 * i, 36 + math.sin(i * math.pi / 2), 5] for i in range(8)]

    def receipt(rows):
        return window(observation=obs(), profile=profile, samples=rows, available_s=5)

    rec = receipt(samples)

    def check(r, **kwargs):
        return assess(
            obs(), profile, recorded_at_s=5, cutoff_s=5, receipts={"5": r}, **kwargs
        )["eligible"]

    assert check(rec) and not check(rec, after_s=4)
    assert not check(dict(rec, binding="bad")) and not check(dict(rec, available_s=6))
    flat = receipt([[s[0], 36, 5] for s in samples])
    assert flat["supported"]["scalar"] and not check(flat)
    assert not check(receipt(samples[:2] + samples[3:]))
    with pytest.raises(ValueError):
        receipt(samples[:3] + samples)


def strict(bad=0):
    ledger = DeploymentEvidenceLedger()
    sources = {k: ("host", k) for k in ("maintenance", "sensor", "check")}
    for i, kind in enumerate(
        ("normal", "normal", "maintenance", "post_repair_check"), 2
    ):
        role = {"maintenance": "maintenance", "post_repair_check": "check"}.get(
            kind, "sensor"
        )
        row = dict(
            obs(8 if i == bad else 36, i),
            kind=kind,
            check_id="flow_ok",
            passed=True,
            document_id="doc",
        )
        ledger.record(
            step_index=i,
            server="host",
            tool_name=role,
            raw_arguments={},
            forwarded=True,
            policy_decision="ALLOW",
            reason_code="test",
            timestamp_s=i,
            observation=row,
        )
    return review_closure(
        ledger,
        **IDENTITY,
        clock="utc",
        sources=sources,
        checks=["flow_ok"],
        after_s=1,
        cutoff_s=5,
        max_age_s=5,
        expected_head=ledger.verify_chain()["head_hash"],
        external_observation=False,
        measurement_profiles={"normal": PROFILE, "flow_ok": PROFILE},
    )


def test_separate_votes():
    assert strict()["closure_supported"]
    assert not strict(2)["closure_supported"]
    rejected = strict(2)
    assert rejected["transitions"][-1]["alarm"] == rejected["alarm"]
    assert rejected["transitions"][-1]["rejected_events"] == [
        rejected["rejected_measurements"][0]["hash"]
    ]
    assert not strict(5)["closure_supported"]
    assert strict(5)["checks"][0]["rejected"]


def test_alternatives():
    args = dict(
        models={"a": {"temp": [1, 2], "x": [2, 3]}, "b": {"temp": [1, 2], "x": [4, 5]}},
        readings=[dict(eligible=True, metric="temp", interval=[1, 1], lineage="meter")],
        required=["temp"],
    )
    opt = dict(
        read_only=True,
        available=True,
        lineage="independent",
        outcomes={"a": {"low": 1}, "b": {"high": 1}},
    )
    opts = dict(
        options={"meter": dict(opt, lineage="meter"), "probe": opt, "unsafe": opt},
        allowed=["meter", "probe"],
    )
    assert alternatives(**args, **opts)["recommendation"] is None
    r = alternatives(**args, **opts, gate_decision="allow")
    assert r["recommendation"] == "probe" and set(r["excluded"]) == {"unsafe", "meter"}
    cost = dict(
        compute=1,
        tokens=0,
        delay=0,
        human=0,
        downtime=0,
        failure=0,
        recovery=0,
        failure_probability=0,
        failure_upper=0,
    )
    opt.update(cost=cost, unit="credits")
    for loss, winner in ((1, None), (10, "probe")):
        r = alternatives(
            **args,
            **opts,
            gate_decision="allow",
            priors=[{"a": 0.5, "b": 0.5}],
            loss=loss,
            unit="credits",
        )
        assert r["recommendation"] == winner
    args["models"]["b"] = args["models"]["a"]
    assert (
        alternatives(**args, resolution={"temp": 0, "x": 0})["status"]
        == "equivalent_in_declared_scope"
    )
    args["readings"].append(dict(eligible=True, metric="temp", interval=[3, 4]))
    assert alternatives(**args)["status"] == "conflict"


def test_transfer():
    rows = []
    for i, lane in enumerate(("train", "calibration", "evaluation", "evaluation")):
        rows.append(
            dict(
                experiment_id=str(i),
                condition=str(i),
                simulation_id=str(i),
                simulation_condition=str(i),
                grouped=lane,
                available=True,
                measured=[[0, 1], [1, 3]],
                simulated=[[0, 0], [1, 2]],
            )
        )
    rows.append(dict(rows[-1], experiment_id="rep"))

    def run():
        return transfer(
            rows=rows,
            manifest=dict(
                release="fixture",
                schema="1",
                license="test",
                units=["mm", "N"],
                sha256=digest(rows),
                pairing="grid",
            ),
            grid=[0, 0.5, 1],
            coverage=0.5,
        )

    r = run()
    assert (
        r["raw_mae"] == 1
        and r["adjusted_mae"] == 0
        and len(r["conditions"]) == 2
        and r["coverage"] == 1
        and isinstance(r["coverage"], float)
    )
    rows[-1]["grouped"] = "train"
    with pytest.raises(ValueError):
        run()


def test_prediction_controls():
    rows = []
    for group in range(3):
        for i in range(41):
            a, b = i % 2, i // 2 % 2
            rows.append(
                dict(
                    episode=str(group),
                    split="train" if group == 0 else "evaluation",
                    available_s=i,
                    cutoff_s=i,
                    target_s=i + 1,
                    target=a ^ b,
                    history=0,
                    regime="x",
                    command=0,
                    channels={"a": a, "b": b},
                )
            )
    r = channels(rows=rows, pair=["a", "b"])
    assert r["joint_gain_bits"] > 0.5 and not r["causation_established"]
    for row in rows:
        row["target"] = row["channels"]["b"] = row["channels"]["a"]
    assert channels(rows=rows, pair=["a", "b"])["joint_gain_bits"] == 0
    rows[0]["available_s"] = 1
    with pytest.raises(ValueError):
        channels(rows=rows, pair=["a", "b"])


def test_structure():
    ids = dict(
        solver_revision="v",
        frame="frame",
        unit="strain",
        geometry_digest="g",
        material_digest="m",
        boundary_digest="b",
        load_digest="l",
    )
    args = dict(
        expected=dict(ids, mesh_limit=0.1, load_range=[0, 10]),
        manifest=dict(
            ids,
            converged=True,
            reference_checked=True,
            mesh=0.1,
            mesh_delta=0.01,
            load=2,
        ),
        observed=[0.1, 0.2],
        strain_limit=0.15,
        states=[
            dict(id=str(i), surface=[0, 0.2], internal=[i, i], projected=[i, i + 1])
            for i in range(2)
        ],
    )
    args["expected"]["states_sha256"] = digest(args["states"])
    assert structure(**args)["status"] == "ambiguous"
    args["manifest"]["converged"] = False
    with pytest.raises(ValueError):
        structure(**args)


def test_followup():
    rows = []
    assert (
        degradation(histories=[], horizon_s=2, threshold=1)["status"]
        == "insufficient_followup"
    )
    for i, lane in enumerate(("train", "calibration", "evaluation")):
        for j in range(2):
            rows.append(
                dict(
                    asset=f"{i}-{j}",
                    split=lane,
                    independent=True,
                    endpoint_ref=f"r-{i}-{j}",
                    history=[[10 * i, 0, 1], [10 * i + 1, j, 1]],
                    end_s=10 * i + 4,
                    endpoint="failure" if j else "observed",
                    interventions=[],
                )
            )
    rows.append(
        dict(
            rows[-1], asset="new", endpoint="replacement", end_s=22, endpoint_ref="rep"
        )
    )
    r = degradation(histories=rows, horizon_s=3, threshold=1)
    assert r["excluded"]["censored"] == 1 and r["scores"]["trend"]["missed"] == 0
    rows[-1]["asset"] = "0-0"
    with pytest.raises(ValueError):
        degradation(histories=rows, horizon_s=3, threshold=1)


def test_cli(tmp_path, capsys):
    path = tmp_path / "case.json"
    path.write_text(
        json.dumps(
            dict(observation=obs(), profile=PROFILE, recorded_at_s=5, cutoff_s=5)
        )
    )
    assert cli.main(["decision-review", "measurement", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["eligible"]
    path.write_text(json.dumps(dict(histories=[], horizon_s=5, threshold=1)))
    assert cli.main(["lab", "measurements", "degradation", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "insufficient_followup"


def test_reference_replay():
    p = dict(PROFILE, require_reference=True, reference_lineage="reference")
    r = review(
        observation=obs(),
        profile=p,
        after_s=4,
        recorded_at_s=5,
        cutoff_s=5,
        reference=dict(
            observation=obs(lineage="reference"),
            profile=dict(PROFILE, lineage="reference"),
            recorded_at_s=5,
        ),
    )
    receipt = r["reference_receipt"]

    def accepted(item):
        return assess(
            obs(),
            p,
            recorded_at_s=5,
            cutoff_s=5,
            after_s=4,
            receipts={"reference:" + receipt["binding"]: item},
        )["eligible"]

    assert accepted(receipt)
    for change in (
        dict(binding="old"),
        dict(lineage="primary"),
        dict(observed_at_s=4),
        dict(available_s=6),
    ):
        assert not accepted(dict(receipt, **change))


def test_claim_declared_conversion():
    ledger = DeploymentEvidenceLedger()

    def append(value, raw):
        ledger.record(
            step_index=1,
            server="server",
            tool_name="read",
            raw_arguments={},
            forwarded=True,
            policy_decision="ALLOW",
            reason_code="test",
            timestamp_s=5,
            observation=dict(
                obs(raw, unit="L/s"),
                kind="measurement",
                metric="flow",
                units="L/s",
                value=value,
            ),
        )

    def vote():
        return ledger.verify_claims(
            [
                dict(
                    IDENTITY,
                    predicate="measurement_in_range",
                    metric="flow",
                    units="m3/h",
                    min=35,
                    max=37,
                )
            ],
            now_s=5,
            max_age_s=1,
            expected_head=ledger.verify_chain()["head_hash"],
            trusted_sources={"measurement_in_range": [("server", "read")]},
            measurement_profiles={"flow": dict(PROFILE, input_unit="L/s")},
        )["claims"][0]

    append(10, 10)
    assert vote()["status"] == "VERIFIED"
    append(9, 10)
    assert vote()["status"] == "CONFLICTING" and vote()["rejected"]


def test_timing_and_censoring_controls():
    model = dict(a=dict(t=[0, 1]), b=dict(t=[2, 3]))
    report = alternatives(
        models=model,
        required=["t"],
        effects={"t": [0, 3]},
        readings=[dict(metric="t", eligible=True, interval=[6, 7])],
    )
    assert report["status"] == "outside_model" and report["effects"]["t"] == "outside"
    assert (
        alternatives(models=model, required=["t"], readings=[])["status"]
        == "missing_evidence"
    )
    assert degradation(
        histories=[
            dict(
                asset="a",
                split="train",
                independent=True,
                endpoint_ref="id",
                history=[[0, 0, 1], [1, 1, 1]],
                end_s=2,
                endpoint="failure",
                interventions=[0.5],
            )
        ],
        horizon_s=2,
        threshold=1,
    )["excluded"] == {"intervention": 1}
