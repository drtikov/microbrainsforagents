import pytest

pytest.importorskip("pydantic", minversion="2.6")

from aetheris_microbrains.autonomy import missions as m
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.mission_store import Journal
from aetheris_microbrains.autonomy.mission_trials import advance, register_study
from aetheris_microbrains.autonomy.robot_qualification import VETOES
from aetheris_microbrains.autonomy.skill_graph import Recovery
from aetheris_microbrains.autonomy.skill_search import synthesize
from aetheris_microbrains.autonomy.supervisor_v6 import cycle
from aetheris_microbrains.world.mission_effects import forecast, score


@pytest.mark.parametrize(
    "fault", ["before_dispatch", "before_send", "after_apply", "before_persist"]
)
def test_restart(tmp_path, fault):
    pytest.importorskip("mujoco")
    pending = m.run(Journal(Host(tmp_path)), m.WORKCELL, "aligned", fault=fault)
    assert pending["state"] == "pending"
    j = Journal(Host(tmp_path))
    result = m.run(j, m.WORKCELL, "aligned")
    assert result["state"] == "completed"
    assert result == m.run(j, m.WORKCELL, "aligned")
    assert m.replay(j, result["id"])["consistent"]
    with j.host.registry.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM robot_received").fetchone()[0] == 1


def test_pilot(tmp_path):
    pytest.importorskip("mujoco")
    host = Host(tmp_path)
    r = cycle(host, m.WORKCELL)
    assert r == cycle(host, m.WORKCELL)
    assert r["stage"] == "retained"
    assert [x["state"] for x in r["missions"]] == ["completed", "abstained"]
    j = Journal(host)
    skill = j.read(r["skill"])[0][0]["data"]
    assert skill["trials"] == synthesize(skill["pairs"])["trials"]
    assert skill["trials"][0]["failed_retries"] > 0
    assert skill["trials"][1]["rescued"] == 0
    rows = j.read(r["experiment"])[0][0]["data"]["rows"]
    control = j.read(r["experiment"])[0][0]["data"]["bias_control"]
    assert control["action"] == "abstain" and control["forecast"] is None
    assert len(rows) == 24
    f = {row["scene"]: row for row in rows if row["arm"] == "F"}
    assert f["jam"]["seated"]
    assert f["blocked"]["action"] == "abstain"
    assert f["aligned"]["seated"]
    manifests, rows = zip(*(cohort(i) for i in range(5)))
    key = register_study(j, r["skill"], manifests, ["keyed-workcell"])
    for batch in rows[:4]:
        advance(j, key, batch)
    newer = cycle(host, m.WORKCELL, 1)["missions"][1]
    assert newer["state"] == "completed" and newer["revision"] == r["skill"]
    assert m.replay(j, newer["id"])["consistent"]
    assert m.rerun(j, newer["id"])["consistent"]
    assert cycle(host, m.WORKCELL) == r
    assert advance(j, key, [])["stage"] == "withdrawn"
    assert m.run(j, m.WORKCELL, "jam", 2, study=key)["state"] == "abstained"
    h = m.handoff("part")
    with pytest.raises(ValueError):
        m.convert(h, "other")


def test_inspection(tmp_path):
    host = Host(tmp_path)
    j = Journal(host)
    results = cycle(host, m.INSPECTION)["missions"]
    assert len(results) == 20
    assert sum(r["state"] == "completed" for r in results) == 5
    assert all(m.replay(j, r["id"])["consistent"] for r in results)
    with pytest.raises(ValueError):
        j.append(results[0]["id"], None, "stale")
    with host.registry.transaction(True) as db:
        db.execute("UPDATE mission_events SET body='{}' WHERE seq=0")
    with pytest.raises(ValueError):
        j.read(results[0]["id"])


def test_support_and_budget():
    pairs = [dict(offset_um=9000, retry=True, stop=False)]
    view = dict(offset_um=9000, attached=True)
    pred = forecast(pairs, view)
    assert score(pred, "abstain", True) is None
    assert score(pred, "realign_once", True) == 0
    assert forecast(pairs, dict(view, offset_um=0)) is None
    graph = Recovery(4000)
    remaining = dict(retry=1, observations=1)
    assert graph.decide(view, remaining)
    assert not graph.decide(view, remaining)
    with pytest.raises(ValueError):
        Recovery(-1)


def cohort(n):
    arms = list("ABCDEF")
    cases = []
    rows = []
    for i in range(100):
        key = f"{n}-{i}"
        cases.append(
            dict(id=key, scene=key, root=key, split="qualification", benign=i == 0)
        )
        for arm in arms:
            result = dict.fromkeys(VETOES, False)
            result["completed"] = i == 0 or arm == "F"
            rows.append(dict(assignment=key, arm=arm, scene=key, result=result))
    return dict(schema="cohort/1", assignments=cases, arms=arms, candidate="F"), rows


def test_study(tmp_path):
    j = Journal(Host(tmp_path))
    manifests, rows = zip(*(cohort(i) for i in range(5)))
    with pytest.raises(ValueError):
        register_study(j, "test", manifests, ["1-1"])
    key = register_study(j, "test", manifests, ["training"])
    for stage, batch in zip(("canary", "trial", "followup", "eligible"), rows):
        assert advance(j, key, batch)["stage"] == stage
    rows[-1][-1]["result"]["duplicate"] = True
    assert advance(j, key, rows[-1])["stage"] == "withdrawn"
    with pytest.raises(ValueError):
        advance(j, key, rows[-1])
    other = register_study(j, "negative", manifests, ["training"])
    assert advance(j, other, [])["stage"] == "retained"
