import json
import time
from types import SimpleNamespace
import pytest

pytest.importorskip("pydantic", minversion="2.6")

from aetheris_microbrains.autonomy import (
    campaigns,
    cli,
    experiments,
    observations,
    specialists,
    supervisor_v4 as v4,
)
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.verification import encode


@pytest.fixture
def host(tmp_path):
    h = Host(tmp_path)
    observations.initialize(h)
    campaigns.cycle(h)
    return h


def batch(host, epoch):
    return [
        host.submit("rsi", epoch, i, record, origin="live", defer=True)["id"]
        for i, record in enumerate(
            [{"evidence_id": "a"}, {"lifecycle": "attempt_start"}]
        )
    ]


def test_cli_inbox(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    args = SimpleNamespace(operation="supervisor-v4", once=True)
    cli.run(args)
    host = Host()
    folder = host.root / "inbox" / "ouroboros" / "live"
    (folder / "batch.json").write_text(json.dumps([{"type": "task_eval"}] * 2))
    report = cli.run(args)
    assert len(report["outcomes"]) == 2
    with host.registry.transaction() as db:
        key = db.execute("SELECT id FROM v4_episodes").fetchone()[0]
    assert cli.run(SimpleNamespace(operation="replay-decision", id=key))["consistent"]
    assert cli.run(SimpleNamespace(operation="opportunities")) == {"opportunities": []}
    assert cli.run(SimpleNamespace(operation="specialists")) == {"specialists": []}


def history(host):
    now = time.time()
    with host.registry.transaction(True) as db:
        campaign = db.execute(
            "SELECT campaign FROM routes WHERE scope='rsi'"
        ).fetchone()[0]
        for i in range(100):
            slow = i % 2 == 0
            jobs = [
                dict(
                    width=2,
                    service=5.1 if slow else 0.6,
                    age=0.3,
                    late=int(slow),
                    cluster=str(i),
                ),
                dict(width=1, service=0.1, age=0.1, late=int(slow), cluster=str(i)),
            ]
            db.execute(
                "INSERT INTO v4_episodes VALUES(?,?,?,?,?,NULL,'observe','baseline',NULL,'[]',?)",
                (
                    str(i),
                    "rsi",
                    campaign,
                    now - 20000 + i * 150,
                    encode(jobs),
                    encode(jobs),
                ),
            )
    specialists.discover(host)
    with host.registry.transaction() as db:
        active = specialists.current(db)
        assert active["stage"] == "shadow"
        assert specialists.model(active)["kind"] == "shortest"
    return active


def expand(host, t):
    with host.registry.transaction(True) as db:
        db.execute("UPDATE routes SET mode='expanded' WHERE scope='rsi'")
        db.execute(
            "UPDATE v3_window SET stage='expanded' WHERE campaign=?", (t["campaign"],)
        )
        specialists.transition(db, t, "canary", "fixture")


def test_canary_and_revocation(host):
    t = history(host)
    expand(host, t)
    ids = batch(host, "one")
    outcomes = v4.sweep(host)
    assert [r["id"] for r in outcomes] == ids[::-1]
    assert all(r["state"] == "confirmed" for r in outcomes)
    with host.registry.transaction() as db:
        ep = db.execute("SELECT * FROM v4_episodes WHERE stage='canary'").fetchone()
        assert observations.replay(host, ep["id"])["consistent"]
    with host.registry.transaction(True) as db:
        db.execute("UPDATE v4_trials SET artifact='{}'")
    assert specialists.cycle(host)[0]["stage"] == "retired"


def test_crash_before_dispatch(host):
    t = history(host)
    expand(host, t)
    ids = batch(host, "two")
    with host.registry.transaction(True) as db:
        key, _ = v4.plan(db, ids)
    assert v4.once(host)["specialists"][0]["stage"] == "retired"
    assert not observations.replay(host, key)["consistent"]
    assert all(host.status(i)["attempts"] == 1 for i in ids)


def test_stale_route(host):
    t = history(host)
    expand(host, t)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE routes SET mode='retain' WHERE scope='rsi'")
    assert specialists.cycle(host)[0]["stage"] == "retired"


def test_worker_quality_and_noop():
    a = dict(width=1, age=0.1, late=0, latency=0.4, service=0.3)
    assert specialists.worker("factory", [[a, a]] * 100)["model"] is None
    b = dict(a, late=1, latency=6)
    arms = dict(baseline=[[a, b]] * 100, candidate=[[a, a]] * 100)
    assert specialists.worker("experiments", arms)["passed"]
    arms["candidate"] = [[b, a]] * 100
    assert not experiments.evaluate(arms)["passed"]


def test_learned_risk_wins_when_width_cannot_distinguish_jobs():
    episodes = []
    for i in range(160):
        service = [5.2, 4.4, 0.1, 0.1][i % 4]
        episodes.append(
            [
                dict(width=1, service=service, age=0.3, late=int(service >= 4.7)),
                dict(width=1, service=1.0, age=0.2, late=int(service >= 3.8)),
            ]
        )
    report = specialists.worker("factory", episodes)
    assert report["model"]["kind"] == "risk"
    assert report["candidate"] < report["baseline"]
    assert report["brier_delta"] < 0


def test_trial_and_followup_with_disposable_clock(host, monkeypatch):
    # Keep real reader checks and dispatch. Simulate delayed baseline outcomes
    # and a shorter evidence floor for the lifecycle test only.
    monkeypatch.setattr(experiments, "required", lambda rows: 2)
    trial = history(host)
    expand(host, trial)
    batch(host, "canary")
    v4.sweep(host)
    assert specialists.cycle(host)[0]["stage"] == "trial"
    wall, steady = time.time, time.monotonic
    shift = 0
    monkeypatch.setattr(time, "time", lambda: wall() + shift)
    monkeypatch.setattr(time, "monotonic", lambda: steady() + shift)
    for i in range(4):
        if i == 2:
            shift += 86401
        monkeypatch.setattr(v4.secrets, "randbelow", lambda n: i % 2)
        batch(host, f"field{i}")
        v4.sweep(host)
    with host.registry.transaction(True) as db:
        rows = db.execute("SELECT * FROM v4_episodes WHERE stage='trial'").fetchall()
        assert len(rows) == 4
        for row in rows:
            jobs = json.loads(row["result"])
            for job in jobs:
                job["service"] = 0.2
                job["late"] = int(row["arm"] == "baseline")
                job["latency"] = 6 if job["late"] else 0.5
            db.execute(
                "UPDATE v4_episodes SET result=? WHERE id=?", (encode(jobs), row["id"])
            )
    assert specialists.cycle(host)[0]["stage"] == "followup"
    for _ in range(3):
        campaigns.audit(host, trial["campaign"])
    shift += 86401
    assert specialists.cycle(host)[0]["stage"] == "serving"
    with host.registry.transaction(True) as db:
        db.execute(
            "UPDATE deliveries SET receipt=NULL,reason='late_disagreement' WHERE id=?",
            (jobs[0]["id"],),
        )
    assert specialists.cycle(host)[0]["stage"] == "retired"
