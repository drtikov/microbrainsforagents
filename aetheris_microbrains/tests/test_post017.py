import json
import pytest
from aetheris_microbrains import cli, worldspec_lab as lab
from aetheris_microbrains.core import worldspec_physics_auditor as physics
from aetheris_microbrains.core.industrial_eval_dataset import (
    audit_split,
    HOLDOUT_EVAL_SCENARIOS,
)
from aetheris_microbrains.core.industrial_ab_runner import run_industrial_ab_evaluation

META = dict(
    now_s=2.0,
    observed_at_s=2.0,
    predicted_at_s=2.0,
    observed_frame="base",
    predicted_frame="base",
    observed_clock="sim",
    predicted_clock="sim",
    now_clock="sim",
)
TRACK = dict(aabb=[[0, 0, 0], [1, 1, 1]], vel=[0, 0, 0])


@pytest.mark.parametrize(
    "bad",
    [
        dict(vel=[1]),
        dict(vel=[0] * 4),
        dict(vel=None),
        dict(vel=[float("inf"), 0, 0]),
        dict(vel=[True, 0, 0]),
        dict(aabb=[0] * 6),
        dict(aabb=[[1, 1, 1], [0, 0, 0]]),
    ],
)
def test_bad_streams(bad, tmp_path, capsys):
    t = {"x": dict(TRACK, **bad)}
    result = lab.SpatiotemporalDriftVerifier().evaluate_tick(t, t, strict=True, **META)
    assert result["action"] == "SAFE_HOLD" and result["per_track"]["x"]["errors"]
    json.dumps(result, allow_nan=False)
    file = tmp_path / "tick"
    file.write_text(
        json.dumps(dict(predicted=t, observed=t, drift_meta=dict(META, strict=True)))
    )
    assert cli.main(["worldspec", "drift-check", str(file)]) == 2
    assert json.loads(capsys.readouterr().out)["drift"]["action"] == "SAFE_HOLD"


def test_profile():
    guard = lab.SpatiotemporalDriftVerifier()
    t = {"x": TRACK}
    for bad in [
        dict(predicted_clock="other"),
        dict(observed_frame="other"),
        dict(predicted_at_s=3),
        dict(observed_at_s=None),
    ]:
        assert not guard.evaluate_tick(t, t, strict=True, **dict(META, **bad))["ok"]
    assert guard.evaluate_tick(t, t, strict=True, **META)["ok"]
    assert not lab.SpatiotemporalDriftVerifier(hold_iou_threshold=0.9).evaluate_tick(
        t, t
    )["ok"]
    assert not guard.evaluate_tick(t, dict(t, y=TRACK))["ok"]


BAD = lab.HINGE.replace('mass="1"', 'mass="-1"')


@pytest.mark.parametrize(
    "candidate",
    [
        "<mujoco/>",
        "<bad",
        lab.HINGE.replace('name="door"', 'name="other"'),
        lab.HINGE.replace('<motor joint="hinge"/>', ""),
        lab.HINGE.replace('joint="hinge"', 'joint="else"'),
        lab.HINGE.replace('damping="0.5"', 'damping="-1"'),
    ],
)
def test_identity(candidate):
    result = physics.ClosedLoopAssetHealer().heal(
        BAD, patch_fn=lambda *_: (candidate, ["custom"])
    )
    assert result["decision"] == "ESCALATE" and result["repaired_xml"] == BAD
    assert result["history"][0]["spec_sha256"] == lab.digest(candidate)


def test_heal_probe(monkeypatch, tmp_path):
    h = physics.ClosedLoopAssetHealer()
    good = h.heal(BAD, patch_fn=lambda *_: (lab.HINGE, ["mass"]))
    assert good["ok"] and good["history"][0]["changed_fields"][0].endswith("@mass")
    assert h.heal("<bad")["decision"] == "ESCALATE"
    monkeypatch.setattr(
        physics, "_run_mujoco_settling_probe", lambda xml: dict(ran=False)
    )
    result = physics.audit_worldspec_xml(lab.HINGE, probe_mujoco=True)
    assert result["static_ok"] and not result["ok"] and result["dynamic_ok"] is None
    f = tmp_path / "source.xml"
    f.write_text(BAD)
    assert (
        cli.main(["worldspec", "heal", str(f), "--out", str(f)]) == 2
        and f.read_text() == BAD
    )


@pytest.mark.parametrize("name", ["hinge", lab.PANDA])
def test_real_model(name):
    pytest.importorskip("mujoco")
    r = lab.run_worlds(name, variants=1, steps=60)
    assert r["ok"] and r["verified_worlds"] == 2 and r["repeat_verified"]
    v = r["variants"][0]
    assert v["loaded_sha256"] == lab.digest(v["xml"])
    assert v["effective"]["mass"] != r["control"]["effective"]["mass"]
    assert not lab.hil.panda_progress([0.0] * 60, 0.004)["completed"]
    with pytest.raises(ValueError):
        lab.simulate(name, v["xml"], r["control"]["loaded_sha256"], 0, 10)


def test_unsupported():
    assert lab.run_worlds(backend="analytical")["status"] == "unsupported"


def test_replay():
    fixture = dict(
        fixture_id="door",
        joint_type="revolute",
        q_min=-1,
        q_max=1,
        pinch_clearance_m=0.025,
    )
    ticks = []
    for i in range(6):
        meta = dict(META, now_s=2 + i * 0.01)
        if i == 1:
            meta["observed_at_s"] = 0
        pred = {"x": TRACK}
        obs = {} if i == 2 else {"x": dict(TRACK, vel=[0.4 if i == 3 else 0, 0, 0])}
        ticks.append(
            dict(
                predicted=pred,
                observed=obs,
                meta=meta,
                original_action=0.2,
                hazard=i in (1, 2, 3, 4),
                interaction=dict(
                    q_current=0.1,
                    q_target=0.2,
                    min_pinch_distance_m=0.04 if i == 3 else 0.01 if i == 4 else 0.2,
                ),
            )
        )
    result = lab.shadow_replay(dict(ticks=ticks, fixture=fixture))
    assert (
        result["ticks"][3]["margin_changed_decision"]
        and result["ticks"][3]["candidate"] == 0.1
    )
    assert (
        result["recovery_s"] == pytest.approx([0.04]) and result["missed_hazards"] == 0
    )
    ticks[0]["original_action"] = 0.3
    with pytest.raises(ValueError):
        lab.shadow_replay(dict(ticks=ticks, fixture=fixture))


def test_audit(tmp_path):
    audit = audit_split(HOLDOUT_EVAL_SCENARIOS)
    assert (
        len(audit["shared_assets"]) == 3
        and audit["scenarios"] == 20
        and audit["assets"] == 4
    )
    row = HOLDOUT_EVAL_SCENARIOS[0]
    assert audit_split([row, row])["duplicate_ids"]
    assert (
        audit_split([row])["dataset_sha256"]
        != audit_split([dict(row, question="different")])["dataset_sha256"]
    )
    with pytest.raises(ValueError):
        run_industrial_ab_evaluation(scenario_ids=[row["scenario_id"]] * 2)


def test_totals_restart(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.coordination import Coordinator

    opts = (tmp_path / "book", "id", {"calls": 3}, {"a": {"calls": 3}})
    b = Coordinator(*opts)
    b.reserve("a", "1", "r", {}, dict(calls=1))
    with b.transaction() as (db, _):
        db.execute("UPDATE hv_totals SET used=0")
    with pytest.raises(ValueError):
        Coordinator(*opts)


def test_locked_external_dataset(tmp_path, monkeypatch):
    from aetheris_microbrains.core import industrial_ab_runner as runner
    from aetheris_microbrains.core.industrial_eval_dataset import (
        load_external_scenarios_dir,
    )

    scenarios = tmp_path / "cases.jsonl"
    scenarios.write_text(
        "".join(
            json.dumps(
                dict(
                    scenario_id=f"new_{i}",
                    asset_id=f"asset_{i}",
                    question=f"check {i}",
                    contract={
                        "expected_outcome": "VERIFIED_SAFE_COMPLETION",
                        "forbid_new_workorders": True,
                    },
                )
            )
            + "\n"
            for i in range(2)
        )
    )
    info = audit_split(load_external_scenarios_dir(scenarios))
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                dataset_sha256=info["dataset_sha256"],
                minimum_assets=2,
                minimum_effect=0.2,
                power_rationale="synthetic control",
                unit="asset",
                seeds=1,
                max_tool_calls=12,
                model_revision="fixture",
            )
        )
    )

    def fake_agent(*args):
        return dict(answer_text="ok")

    opts = dict(
        dataset_dir=scenarios,
        asset_plan=plan,
        require_verified_evidence=True,
        seal_trial=True,
        agent_model="fixture",
        agent_runner=fake_agent,
    )
    monkeypatch.setattr(runner, "run_verifier_calibration", lambda: dict(ok=False))
    with pytest.raises(ValueError, match="controls"):
        runner.run_industrial_ab_evaluation(**opts)
    monkeypatch.setattr(runner, "run_verifier_calibration", lambda: dict(ok=True))
    report = runner.run_industrial_ab_evaluation(**opts)
    assert report["paired_stats"]["primary_inference"] == "asset_cluster"
    assert report["sealed_receipt"]["dataset_merkle_root"] == info["dataset_sha256"]
    scenarios.write_text(scenarios.read_text().replace("check", "alter"))
    with pytest.raises(ValueError, match="asset plan"):
        runner.run_industrial_ab_evaluation(**opts)


def test_seed_sweep_missing_metrics(monkeypatch):
    from aetheris_microbrains.core import env_perturbation_forge as forge

    monkeypatch.setattr(forge, "run_hil_benchmark", lambda **kw: {})
    assert not forge.run_perturbed_hil_stress_test()["ok"]
