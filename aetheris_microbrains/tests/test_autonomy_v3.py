import sqlite3
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.campaigns import cycle, paired_result
from aetheris_microbrains.blackbox import index_recovery
from aetheris_microbrains.blackbox.store import Index
from aetheris_microbrains.blackbox.delivery import demo
from aetheris_microbrains.blackbox.events import EventKind


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path / "v3")


def offer(host, offset=1, **kw):
    return host.submit(
        "ouroboros", "synthetic", offset, dict(type="task_eval", duration_sec=1), **kw
    )


def sql(host, row, query):
    with closing(sqlite3.connect(host.directory(row["id"]) / "index.db")) as db, db:
        return db.execute(query).fetchall()


def test_demo():
    result = demo()
    assert all(result["checks"].values())
    assert all(not c["live"] for c in result["campaigns"])


def test_real_interrupted_index_insert(host, monkeypatch):
    add = Index.add_event

    def fail(self, event):
        if event.kind == EventKind.EVAL_RESULT:
            raise OSError("forced interruption")
        return add(self, event)

    monkeypatch.setattr(Index, "add_event", fail)
    r = offer(host)
    assert r["state"] == "recovered"
    assert sql(host, r, "select count(*) from events") == [(3,)]
    assert host.replay(r["id"])["consistent"]
    assert r == offer(host)
    assert offer(host, 2)["id"] != r["id"]


def test_fanout(host):
    r = host.submit(
        "rsi", "epoch", 1, dict(evidence_id="i", correctness=False), defer=True
    )
    assert r["children"] == 3
    sql(host, r, "delete from events where seq=2")
    assert host.sweep()[0]["state"] == "recovered"
    assert sql(host, r, "select count(*) from events") == [(5,)]


def test_crash_after_commit(host, monkeypatch):
    r = offer(host, defer=True)
    sql(host, r, "delete from events where seq=1")
    original = index_recovery.reconcile

    def crash(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs["allow_insert"]:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(index_recovery, "reconcile", crash)
    with pytest.raises(KeyboardInterrupt):
        host.sweep()
    assert Host(host.root).sweep()[0]["state"] == "confirmed_after_restart"
    assert host.replay(r["id"])["consistent"]


def test_conflicting_redelivery(host):
    r = offer(host)
    assert (
        host.submit(
            "ouroboros", "synthetic", 1, dict(type="task_eval", duration_sec=2)
        )["state"]
        == "quarantined"
    )
    assert not host.replay(r["id"])["consistent"]


def test_log_changed(host):
    r = offer(host, defer=True)
    sql(host, r, "delete from events where seq=1")
    with (host.directory(r["id"]) / "events.jsonl").open("ab") as stream:
        stream.write(b" ")
    assert host.sweep()[0]["reason"] == "checkpoint_changed"
    assert sql(host, r, "select count(*) from events") == [(2,)]


def test_duplicate_workers(host):
    r = offer(host, defer=True)
    sql(host, r, "delete from events where seq=1")
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(host.reconcile, [r["id"]] * 2)
    assert a == b and a["attempts"] == 1 and a["state"] == "recovered"


def test_index_conflict(host):
    r = offer(host, defer=True)
    sql(host, r, "update events set actor='wrong' where seq=1")
    assert host.sweep()[0]["reason"] == "conflicting_index"
    assert sql(host, r, "select actor from events where seq=1") == [("wrong",)]


def test_absent_append(host, monkeypatch):
    from aetheris_microbrains.blackbox.log import EventLog

    append = EventLog.append

    def fail(self, event):
        if event.kind == EventKind.EVAL_RESULT:
            raise OSError("missing")
        return append(self, event)

    monkeypatch.setattr(EventLog, "append", fail)
    r = offer(host)
    assert r["state"] == "unknown_effect"
    assert sql(host, r, "select count(*) from events") == [(2,)]


def test_no_cross_scope_credit(host):
    cycle(host)
    r = offer(host, defer=True)
    sql(host, r, "update events set actor='wrong' where seq=1")
    host.sweep()
    scores = {s["scope"]: s for s in cycle(host)}
    assert scores["rsi"]["stage"] == "benchmark"
    assert scores["ouroboros"]["stage"] == "retire"


def test_one_win_cannot_promote():
    rows = [dict(family=i % 3, baseline=0, candidate=int(i == 0)) for i in range(100)]
    assert paired_result(rows) == "retain"
    assert paired_result([dict(r, candidate=1) for r in rows]) == "shadow"


def test_paired_trials_never_touch_source(host):
    from aetheris_microbrains.autonomy.verification import digest

    inputs = {}
    for i in range(100):
        record = dict(type="task_eval", duration_sec=i)
        inputs.setdefault(int(digest(["replay", record])[:8], 16) % 3, record)
    jobs = [
        host.submit("ouroboros", "bench", i, record) for i, record in inputs.items()
    ]
    host.submit("ouroboros", "bench", 100, inputs[0])
    assert cycle(host)[0]["clusters"] == 3
    assert cycle(host)[0]["clusters"] == 3
    with host.registry.transaction() as db:
        assert {
            tuple(row)
            for row in db.execute("SELECT family,candidate,baseline FROM v3_faults")
        } == {("omission", 1, 0), ("conflict", 0, 0), ("lost_ack", 1, 1)}
    assert all(host.replay(job["id"])["consistent"] for job in jobs)


def test_live_baseline_never_inserts(host):
    job = offer(host, origin="live", defer=True)
    sql(host, job, "DELETE FROM events WHERE seq=1")
    assert host.sweep()[0]["state"] == "isolated"
    assert sql(host, job, "SELECT count(*) FROM events") == [(2,)]


def test_canary_and_rollback(host):
    cycle(host)
    # Isolate the router test from the long-running statistical qualification.
    with host.registry.transaction(True) as db:
        db.execute("UPDATE routes SET mode='canary' WHERE scope='ouroboros'")
    first, second = [offer(host, i, origin="live", defer=True) for i in range(2)]
    for job in (first, second):
        sql(host, job, "DELETE FROM events WHERE seq=1")
    host.sweep()
    assert host.status(first["id"])["state"] == "recovered"
    assert host.status(second["id"])["state"] == "isolated"
    assert cycle(host)[0]["stage"] == "probation"
    sql(host, first, "UPDATE events SET hash='late' WHERE seq=1")
    assert cycle(host)[0]["stage"] == "retire"
    assert host.status(first["id"])["reason"] == "late_disagreement"


def test_clock_reversal(host):
    job = offer(host, defer=True)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE deliveries SET created=created+100")
    assert host.sweep()[0]["state"] == "unknown_effect"
    assert cycle(host)[0]["stage"] == "retire"
    assert not host.replay(job["id"])["consistent"]


def test_offline(host):
    job = offer(host)
    offline = Host(host.root, readonly=True)
    assert offline.replay(job["id"])["consistent"]
    with pytest.raises(PermissionError):
        offline.reconcile(job["id"])
    with pytest.raises(PermissionError):
        offer(offline)


def test_missing_offset_retires_only_affected_scope(host):
    offer(host, 0, origin="live")
    offer(host, 2, origin="live")
    assert [r["stage"] for r in cycle(host)] == ["retire", "benchmark"]


def test_expiry_withdraws_live_authority(host):
    cycle(host)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE campaigns SET opened=opened-8*86400 WHERE scope='ouroboros'")
        db.execute("UPDATE routes SET mode='expanded' WHERE scope='ouroboros'")
    job = offer(host, 0, origin="live", defer=True)
    sql(host, job, "DELETE FROM events WHERE seq=1")
    assert host.sweep()[0]["state"] == "isolated"
    assert sql(host, job, "SELECT count(*) FROM events") == [(2,)]
    assert cycle(host)[0]["stage"] in ("retire", "retain")


def test_crash_after_reservation_before_write(host, monkeypatch):
    job = offer(host, defer=True)
    sql(host, job, "DELETE FROM events WHERE seq=1")
    original = index_recovery.reconcile

    def interrupt(*args, **kwargs):
        if kwargs["allow_insert"]:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(index_recovery, "reconcile", interrupt)
    with pytest.raises(KeyboardInterrupt):
        host.sweep()
    result = Host(host.root).sweep()[0]
    assert result["reason"] == "write_already_reserved"
    assert sql(host, job, "SELECT count(*) FROM events") == [(2,)]
