import json
import pytest
from aetheris_microbrains.autonomy import (
    robot_campaign as campaign,
    robot_qualification as qualification,
    cli,
)
from aetheris_microbrains.autonomy.verification import digest


def test_workcell():
    pytest.importorskip("mujoco")
    cell = campaign.contact_workcell
    assert {case for case in cell.CASES if cell.run(case)["completed"]} == {
        "aligned",
        "jam",
    }
    assert not cell.run("jam", False)["completed"]
    case = campaign.pair(0.034, 0)
    assert case["status"] == "verified_failure"
    assert case["baseline"]["peak_n"] > 0
    assert not campaign.pair(1.0, 0.0, 15)["alternate"]["valid"]
    repair = campaign.test_repair([dict(trials=[case])])
    assert repair["tests"][0]["attempts"] == 2
    assert repair["tests"][0]["result"]["completed"]
    assert repair["tests"][1]["attempts"] == 1


def test_sealed_manifest_cli(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import argparse

    cases = [
        dict(id=str(i), scene=str(i), root=str(i), split="qualification", benign=i == 0)
        for i in range(100)
    ]
    manifest = dict(
        schema="cohort/1",
        candidate="repair",
        arms=["baseline", "repair"],
        assignments=cases,
    )
    outcomes = [
        dict(
            assignment=c["id"],
            arm=arm,
            scene=c["scene"],
            result=dict(
                dict.fromkeys(qualification.VETOES, False),
                completed=c["benign"] or arm == "repair",
            ),
        )
        for c in cases
        for arm in manifest["arms"]
    ]
    parser = argparse.ArgumentParser()
    cli.register(parser)
    paths = [tmp_path / "manifest.json", tmp_path / "results.json"]
    for path, body in zip(paths, [manifest, outcomes]):
        path.write_text(json.dumps(body))
    args = parser.parse_args(
        [
            "robot-qualify",
            "--manifest",
            str(paths[0]),
            "--pin",
            digest(manifest),
            "--results",
            str(paths[1]),
        ]
    )
    assert cli.run(args)["stage"] == "canary"
    for altered in (outcomes[:-1], outcomes + [outcomes[0]]):
        assert (
            qualification.qualify(altered, manifest, digest(manifest))["stage"]
            == "retained"
        )
    cases[-1]["root"] = "1"
    assert cli.run(args)["stage"] == "canary"
    assert qualification.qualify(outcomes, manifest, digest(manifest))["families"] == 99
    cases[-1]["split"] = "training"
    assert (
        qualification.qualify(outcomes, manifest, digest(manifest))["reason"]
        == "lineage_leak"
    )


def test_internal_workcell_trial_and_expiry(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from aetheris_microbrains.autonomy import workcell_trials as trials
    from aetheris_microbrains.autonomy.deliveries import Host

    host = Host(tmp_path)
    cases = []
    for i, kind in enumerate(("aligned", "jam", *trials.cell.CASES)):
        cases.append(
            dict(
                id=str(i),
                scene=str(i),
                root=str(i),
                case=kind,
                benign=kind == "aligned",
                half_width_um=8000 + i,
                key_offset_um=12000,
                split="qualification" if i < 2 else "followup",
            )
        )
    manifest = dict(
        schema="cohort/1",
        candidate="realign",
        arms=["fixed", "realign"],
        assignments=cases,
    )
    assert trials.run(host, manifest, digest(manifest))["stage"] == "retained"
    monkeypatch.setattr(qualification, "MIN_FAMILIES", 2)
    monkeypatch.setattr(
        "aetheris_microbrains.world.stats.paired_bootstrap_ci",
        lambda *a, **kw: (0.5, 0.1, 0.9),
    )
    cases[0]["id"] = "new"
    assert trials.run(host, manifest, digest(manifest))["stage"] == "serving"
    assert trials.monitor(host)["stage"] == "serving"
    with host.registry.transaction(True) as db:
        db.execute("UPDATE workcell_active SET expires=0")
    assert trials.monitor(host)["stage"] == "withdrawn"
    assert trials.monitor(host)["stage"] == "baseline"


def test_applied_forecast():
    a = [0.0] * 7
    samples = [
        dict(seq=i, time_ns=i, action=a, mode="joint_pos", lost=False, generation=5)
        for i in range(2)
    ]
    event = dict(
        first_seq=0,
        last_seq=1,
        acquired_ns=2,
        planned_digest=digest([a, a]),
        generation=5,
        calibration="c",
    )
    episode = dict(applied=samples, calibration="c")
    assert qualification.matched_prediction(episode, event)
    for replacement in (dict(generation=4), dict(lost=True), dict(action=[1.0] * 7)):
        assert not qualification.matched_prediction(
            dict(episode, applied=[samples[0], dict(samples[1], **replacement)]), event
        )
