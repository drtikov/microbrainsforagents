import sqlite3
from contextlib import closing
from types import SimpleNamespace
import pytest

pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.autonomy import operations, campaigns, intake, cli, scheduling
from aetheris_microbrains.autonomy.deliveries import Host


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path / "v3")


def offer(host, **kwargs):
    return host.submit("ouroboros", "stream", 0, {"type": "task_eval"}, **kwargs)


def test_supervisor(host, monkeypatch):
    import aetheris_microbrains.autonomy.deliveries as module

    monkeypatch.setattr(module, "get_state_dir", lambda: host.root.parent.parent)
    host = Host(host.root.parent / "autonomy" / "v3")
    args = SimpleNamespace(operation="supervisor-v3", once=True)
    initial = cli.run(args)
    path = host.root / "inbox" / "ouroboros" / "live" / "run.json"
    path.write_text('[{"type":"task_eval"}]')
    report = cli.run(args)
    assert report["intake"] == {"accepted": 1}
    row = report["outcomes"][0]
    assert row["state"] == "confirmed"
    assert operations.dispatch(host, row["id"])["status"] == "current"
    assert report["published"] >= 3
    assert operations.metrics(host)[0]["confirmed"] == 1
    assert operations.drain(host) == 0
    with host.registry.transaction(True) as db:
        db.execute("DELETE FROM v3_cursor")
    assert operations.drain(host) == initial["published"] + report["published"]
    path.write_text('[{"type":"task_eval","duration_sec":3}]')
    assert cli.run(args)["intake"] == {"conflict": 1}
    assert host.status(row["id"])["state"] == "quarantined"
    assert (
        operations.dispatch(host, row["id"], allow_stale=True)["status"]
        == "unavailable"
    )


def test_bad_batch_isolated(host):
    intake.discover(host)
    for scope, data in [("rsi", "{}"), ("ouroboros", '[{"type":"task_eval"}]')]:
        (host.root / "inbox" / scope / "replay" / "x.json").write_text(data)
    assert intake.discover(host) == {"invalid": 1, "accepted": 1}
    assert host.sweep()[0]["state"] == "confirmed"


def test_consumer_denial(host, monkeypatch):
    monkeypatch.setattr(operations, "acknowledge", lambda *_: False)
    result = offer(host)
    assert result["state"] == "unavailable" and not result["receipt"]
    assert campaigns.cycle(host)[0]["stage"] == "retire"


def test_explicit_stale_only(host):
    job = offer(host)
    root = host.directory(job["id"])
    with closing(sqlite3.connect(root / "index.db")) as db, db:
        db.execute("DELETE FROM events WHERE seq=1")
    assert operations.dispatch(host, job["id"])["status"] == "unavailable"
    result = operations.dispatch(host, job["id"], allow_stale=True)
    assert result["status"] == "stale" and len(result["rows"]) == 1 and result["cutoff"]
    with (root / "events.jsonl").open("ab") as out:
        out.write(b" ")
    assert (
        operations.dispatch(host, job["id"], allow_stale=True)["status"]
        == "unavailable"
    )


def test_expired_canary(host):
    campaigns.cycle(host)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE routes SET mode='canary' WHERE scope='rsi'")
        db.execute(
            "UPDATE v3_window SET stage='canary',started=started-61 WHERE campaign IN (SELECT id FROM campaigns WHERE scope='rsi')"
        )
    assert campaigns.cycle(host)[1]["stage"] == "retire"


def test_ranker_requires_heldout_improvement():
    rows = [
        dict(width=3, elapsed=10) if i % 10 < 5 else dict(width=1, elapsed=1)
        for i in range(200)
    ]
    assert not scheduling.fit(rows[:199])["enabled"]
    assert scheduling.fit(rows)["enabled"]
    assert not scheduling.fit(rows[:100] + list(reversed(rows[100:])))["enabled"]


def test_monotonic_deadline(host):
    job = offer(host, defer=True)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE v3_clocks SET steady=steady-31")
    assert host.sweep()[0]["reason"] == "budget_expired"
    assert not host.replay(job["id"])["consistent"]


def test_closed_loop_with_reduced_disposable_cohorts(host, monkeypatch):
    """Exercise all route transitions with actual copies, independent readers and a simulated day."""
    from aetheris_microbrains.autonomy.verification import digest
    import time

    monkeypatch.setattr(campaigns, "BENCHMARK_SIZE", 12)
    monkeypatch.setattr(campaigns, "SHADOW_SIZE", 2)
    monkeypatch.setattr(campaigns, "PROBATION_BATCHES", 2)

    def stage():
        return campaigns.evaluate(host, "ouroboros")["stage"]

    needed = [10, 1, 1]
    for i in range(500):
        record = dict(type="task_eval", duration_sec=i)
        family = int(digest(["replay", record])[:8], 16) % 3
        if needed[family]:
            host.submit("ouroboros", f"fixture{i}", 0, record)
            needed[family] -= 1
        if not any(needed):
            break
    assert [stage() for _ in range(3)] == ["benchmark", "benchmark", "shadow"]
    for i in range(2):
        host.submit(
            "ouroboros",
            "shadow",
            i,
            dict(type="task_eval", duration_sec=i),
            origin="synthetic",
        )
    assert stage() == "canary"
    first = offer(host, origin="live", defer=True)
    with closing(sqlite3.connect(host.directory(first["id"]) / "index.db")) as db, db:
        db.execute("DELETE FROM events WHERE seq=1")
    assert host.sweep()[0]["state"] == "recovered"
    assert stage() == "probation"
    for i in range(2):
        host.submit("ouroboros", "batch-a", i, dict(type="task_eval"), origin="live")
    assert stage() == "probation"
    wall, steady = time.time, time.monotonic
    monkeypatch.setattr(time, "time", lambda: wall() + 86401)
    monkeypatch.setattr(time, "monotonic", lambda: steady() + 86401)
    assert stage() == "probation"
    host.submit("ouroboros", "batch-b", 0, dict(type="task_eval"), origin="live")
    assert stage() == "expanded"
    with closing(sqlite3.connect(host.directory(first["id"]) / "index.db")) as db, db:
        db.execute("UPDATE events SET hash='changed' WHERE seq=1")
    assert stage() == "retire"
