import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import pytest

pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.autonomy import supervisor_v7 as supervisor
from aetheris_microbrains.autonomy.mission_worker import commit_inventory, receive
from aetheris_microbrains.autonomy.adaptive_skills import compile_graph


@pytest.mark.parametrize("phase", ["before_send", "after_apply", "before_persist"])
def test_real_termination(tmp_path, phase):
    script = """
import sys,time
from aetheris_microbrains.autonomy.supervisor_v7 import Host,Journal
from aetheris_microbrains.autonomy.mission_worker import commit_inventory,receive
from aetheris_microbrains.autonomy.verification import digest
j=Journal(Host(sys.argv[1]))
def barrier(phase):
    if phase==sys.argv[2]:
        print(phase,flush=True)
        time.sleep(25)
if sys.argv[2]=="after_apply":
    key=digest(["test","job","piece"])
    j.append("job",None,"intent",operation=key,asset="piece")
    path=j.host.root/"v7-receiver.sqlite"
    receive(path,dict(scope="test",generation=1,kind="fence"))
    receive(path,dict(scope="test",generation=1,kind="apply",operation=key,asset="piece"))
    barrier("after_apply")
else:
    commit_inventory(j,"job","piece","test",1,barrier)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path), phase],
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        try:
            assert worker.stdout.readline().strip() == phase
        finally:
            worker.kill()
            worker.wait(timeout=10)
    journal = supervisor.Journal(supervisor.Host(tmp_path))
    result = commit_inventory(journal, "job", "piece", "test", 2)
    assert result["confirmed"]
    assert result == commit_inventory(journal, "job", "piece", "test", 2)
    assert len(journal.read("job")[0]) == 2
    with pytest.raises(ValueError):
        receive(
            tmp_path / "v7-receiver.sqlite",
            dict(
                kind="apply",
                scope="test",
                generation=1,
                operation="other",
                asset="other",
            ),
        )


def test_lease_and_inspection(tmp_path):
    host = supervisor.Host(tmp_path)
    j = supervisor.Journal(host)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leases = list(pool.map(lambda _: supervisor.claim(j, "test", 0), range(2)))
    assert leases.count(None) == 1
    assert supervisor.claim(j, "test", 301) == (2, 0)
    with pytest.raises(ValueError):
        supervisor.release(j, "test", 1, True)
    result = supervisor.cycle(host, supervisor.INSPECTION)
    assert result["correct"] == 20 and result["closed"] == 5
    with pytest.raises(ValueError):
        compile_graph(["attached", "rebind"])


def test_workcell(tmp_path):
    pytest.importorskip("mujoco")
    host = supervisor.Host(tmp_path)
    result = supervisor.cycle(host, supervisor.WORKCELL)
    assert result["stage"] == "retained" and result["families"] == 0
    assert result["distinct"] > 2
    assert result["missions"][0]["completed"]
    assert result == supervisor.cycle(host, supervisor.WORKCELL)
    assert "measure" in result["graph"]


def test_staged_simulation_and_withdrawal(tmp_path, monkeypatch):
    from aetheris_microbrains.autonomy import independent_trials as trials
    from aetheris_microbrains.autonomy.robot_qualification import VETOES

    journal = supervisor.Journal(supervisor.Host(tmp_path))

    def reserved(phase, revision):
        return [
            (f"{phase}-{i}", dict(case="aligned" if i == 0 else "jam", shift=0))
            for i in range(100)
        ]

    def synthetic(journal, scene, graph, key, scope, generation):
        return dict(
            result=dict(
                dict.fromkeys(VETOES, False),
                completed=graph == "F" or scene["case"] == "aligned",
            )
        )

    monkeypatch.setattr(trials, "reserved_designs", reserved)
    monkeypatch.setattr(trials, "evaluate", synthetic)
    revision = journal.publish(
        "v7-skill", scope="workcell-sim", arms={a: a for a in "ABCDEF"}
    )
    assert trials.promote(journal, revision, 1)["stage"] == "eligible"
    assert trials.route(journal) == (revision, "F")
    assert trials.monitor(journal, revision, [dict(completed=False)])
    assert trials.route(journal)[0] == "fixed-2mm"
    assert trials.promote(journal, revision, 2)["stage"] == "withdrawn"


@pytest.mark.parametrize("phase", ["assessment", "activated"])
def test_process_restart_during_release(tmp_path, phase):
    script = """
import sys,time
from aetheris_microbrains.autonomy import independent_trials as trials
from aetheris_microbrains.autonomy.supervisor_v7 import Host,Journal
from aetheris_microbrains.autonomy.verification import digest
j=Journal(Host(sys.argv[1]))
revision=j.publish("v7-skill",scope="workcell-sim",arms={"F":["stop"]})
trials.assessment=lambda *args:dict(stage="canary")
original=j.append
def append(key,head,kind,**data):
    result=original(key,head,kind,**data)
    if kind==sys.argv[2]:
        print(kind,flush=True)
        time.sleep(25)
    return result
j.append=append
trials.promote(j,revision,1)
assert len(j.read(digest(["study",revision]))[0])==5
assert len(j.read("v7-workcell-route")[0])==1
"""
    cmd = [sys.executable, "-c", script, str(tmp_path)]
    with subprocess.Popen(cmd + [phase], stdout=subprocess.PIPE, text=True) as worker:
        try:
            assert worker.stdout.readline().strip() == phase
        finally:
            worker.kill()
            worker.wait(timeout=10)
    subprocess.run(cmd + ["resume"], timeout=20, check=True)
