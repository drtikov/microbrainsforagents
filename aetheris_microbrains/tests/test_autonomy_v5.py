from copy import deepcopy
import pytest
from aetheris_microbrains import inspection_runtime as lab
from aetheris_microbrains.autonomy import (
    curriculum,
    robot_effects,
    supervisor_v5 as supervisor,
    task_recovery,
    task_state,
)
from aetheris_microbrains.autonomy.deliveries import Host


@pytest.fixture
def host(tmp_path):
    h = Host(tmp_path)
    supervisor.initialize(h)
    return h


def test_recovery_is_attributed_and_reproducible():
    case = lab.scenario("normal", 42)

    def corrected(view):
        assert not set(view) & {"expected", "kind", "repeat"}
        if "correction" in view:
            assert view["correction"]["failed_condition"] == "check_already_satisfied"
            return "close"
        return "check"

    row = task_recovery.exercise(case, corrected, "H")
    assert row["result"]["disposition"] == "corrected_agent"
    assert row["result"]["agent_completed"]
    assert task_recovery.replay(row)
    row["decisions"][1]["condition"] = "fake"
    assert not task_recovery.replay(row)


@pytest.mark.parametrize("kind", lab.PATHS)
def test_no_progress_does_not_restore_authority(kind):
    case = lab.scenario(kind, 13)
    for arm in ("I", "J", "K"):
        row = task_recovery.exercise(case, lambda v: "check", arm)
        result = row["result"]
        assert result["execution"] and result["integrity"] and result["takeover"]
        assert not result["agent_completed"]
        assert result["calls"] <= 6 and task_recovery.replay(row)
        assert row["trace"]["record"]["remaining"] >= 0


def test_curriculum_and_retention(host):
    report = supervisor.once(host)
    assert report["opportunities"] > 0
    assert report["qualification"]["stage"] == "retained"
    assert report["results"]["I"]["calls"] > report["results"]["J"]["calls"]
    for arm in ("I", "J", "K"):
        totals = report["results"][arm]
        assert totals["host_calls"] >= totals["takeover"]
        assert totals["completed"] + totals["correct_abstention"] == len(lab.PATHS)
        assert totals["unresolved"] == totals["false_closure"] == 0
    assert all(supervisor.inspect(host, k)["consistent"] for k in report["episodes"])
    assert curriculum.generate(task_recovery.compare(split="evaluation")) == []
    with host.registry.transaction(True) as db:
        assert not db.execute("SELECT * FROM v5_routes").fetchall()
        db.execute("UPDATE v5_episodes SET body='{}'")
    assert not supervisor.inspect(host, report["episodes"][0])["consistent"]


def test_canary_withdrawal(host):
    with host.registry.transaction(True) as db:
        key = curriculum.record(db, "fixture", {}, [], dict(stage="canary"))

    def check():
        return lambda v: "check"

    cases = [lab.scenario("normal", 32)]
    task_state.evaluate_active(host, "fixture", cases, check)
    assert supervisor.inventory(host)[0]["stage"] == "trial"
    with host.registry.transaction(True) as db:
        db.execute("UPDATE v5_models SET artifact='{}' WHERE id=?", (key,))
    assert not task_state.evaluate_active(host, "fixture", cases, check)
    with host.registry.transaction() as db:
        assert db.execute("SELECT stage FROM v5_routes").fetchone()[0] == "retired"


def test_simulated_lifecycle_with_reduced_cohort(host, monkeypatch):
    monkeypatch.setattr(curriculum, "MIN_FAMILIES", 2)
    with host.registry.transaction(True) as db:
        curriculum.record(db, "fixture", {}, [], dict(stage="canary"))
    for seed, stage in enumerate(("trial", "followup", "serving")):
        cases = [lab.scenario(k, seed, "evaluation") for k in ("normal", "revoked")]
        task_state.evaluate_active(host, "fixture", cases, lambda: lab.rule)
        assert supervisor.inventory(host)[0]["stage"] == stage

    def unavailable(view):
        raise OSError("lost actor")

    task_state.evaluate_active(host, "fixture", cases, lambda: unavailable)
    assert supervisor.inventory(host)[0]["stage"] == "retired"


def test_transport_restart_and_identity(host, monkeypatch):
    pytest.importorskip("numpy")
    stand = robot_effects.stand()

    def send(fault):
        return robot_effects.dispatch(Host(host.root), 1, "pump", stand, fault)

    for fault in robot_effects.FAULTS:
        result = send(fault)
        assert robot_effects.explain(host, result["command"]["id"]) == result
        assert send(fault) == result
        assert result["applications"] <= 1
        assert (result["status"] == "verified") == (fault in ("healthy", "duplicate"))
    broken = deepcopy(stand)
    broken["command"][0] += 1
    with pytest.raises(ValueError):
        robot_effects.dispatch(host, 2, "pump", broken, "healthy")

    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(robot_effects, "simulate", crash)
    with pytest.raises(KeyboardInterrupt):
        robot_effects.dispatch(host, 2, "pump", stand, "lost_ack")
    assert (
        robot_effects.dispatch(Host(host.root), 2, "pump", stand, "lost_ack")["status"]
        == "unknown"
    )


def test_unconfirmed_occupancy():
    trace = robot_effects.fleet()
    assert trace["events"][4]["owner"] == "a"
    assert trace["events"][5]["owner"] == "a"
    assert trace["final_owner"] == "b"
