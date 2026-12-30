import json
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import pytest
from aetheris_microbrains.autonomy.contracts import (
    Contract,
    coverage,
    fixtures,
    project,
    threshold,
)
from aetheris_microbrains.autonomy.discovery import acknowledge, sweep
from aetheris_microbrains.autonomy.store import Registry
from aetheris_microbrains.autonomy.supervisor import Supervisor


@pytest.fixture
def service(tmp_path):
    return Supervisor(Registry(tmp_path / "jobs.sqlite"))


def alias(name="a"):
    return Contract(name, "rsi", "alias/2", "canonical")


def test_all_profiles(service):
    contracts = list(fixtures())
    result = sweep(service, contracts)
    assert result["states"] == {"verified": 7}
    for c in contracts:
        run = service.pin(c)
        assert all(run(r) == c.oracle(r) for r in c.domain())
    assert service.status(contracts[1])["trials"][0]["errors"] == 4
    with pytest.raises(ValueError):
        service.pin(contracts[0])([4, 100])


def test_no_delivery(service):
    c = alias()
    r = service.process(c, lambda *a: None)
    assert r["state"] == "isolated"
    assert service.process(c, acknowledge) == r
    with pytest.raises(ValueError):
        service.pin(c)


def test_bad_identity_and_budget(service):
    def wrong(*a):
        g, b, h = acknowledge(*a)
        return g + 1, b, h

    assert service.process(alias(), wrong)["state"] == "isolated"
    for k in range(2):
        c = Contract("a", "refresh", "positive/1", threshold(k, True))
        assert service.process(c, wrong)["state"] == "isolated"
    assert (
        service.process(
            Contract("a", "refresh", "positive/1", threshold(3, True)), wrong
        )["state"]
        == "suppressed"
    )


def test_watchdog(service):
    c = alias()
    saved = []

    def crash(*args):
        saved.append(acknowledge(*args))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        service.process(c, crash)
    with service.registry.transaction(True) as db:
        db.execute("UPDATE v2_jobs SET deadline=0")
    assert service.watchdog() == 1 and service.watchdog() == 0
    assert not service.ack(c.key, *saved[0])
    assert service.status(c)["state"] == "isolated"


def test_restoration(service):
    a = Contract("refresh", "refresh", "positive/1", threshold(0, True))
    b = replace(a, base=threshold(1, True))
    assert service.process(a, acknowledge)["current"]
    assert service.process(b, lambda *args: None)["state"] == "restored"
    assert service.pin(a)([4, 1]) == 1


def test_concurrent(service):
    c = alias()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: service.process(c, acknowledge), range(2)))
    assert service.status(c)["current"]
    with service.registry.transaction() as db:
        assert db.execute("SELECT count(*) FROM v2_acks").fetchone()[0] == 1


def test_conflicting_contracts(service):
    c = alias()
    service.process(c, acknowledge)
    result = sweep(service, [c, replace(c, version="native/1")])
    assert result["states"] == {"ambiguous_profile": 1}
    with pytest.raises(ValueError):
        service.pin(c)


def test_typed_projection():
    c = alias()
    assert c.oracle({"latency_ms": False}) == "invalid_record"
    assert c.oracle({"latency_ms": 0}) == {"latency_ms": 0}
    assert project("rsi", "consistent", {"latency_ms": None}) == {"latency_ms": None}
    assert project("ouroboros", "consistent", {"duration_sec": None}) == {}
    assert (
        project("rsi", "consistent", {"elapsed_ms": False, "latency_ms": 0})
        == "invalid_record"
    )
    rows = c.domain()
    with pytest.raises(ValueError):
        coverage(c, "consistent", rows[:-1] + rows[:1], [{}] * len(rows))


def test_memory(service):
    a, b = alias(), alias("next")
    assert len(service.process(a, acknowledge)["trials"]) == 2
    assert len(service.process(b, acknowledge)["trials"]) == 1


def test_campaign_gate(service):
    from aetheris_microbrains.autonomy.qualification import Evidence, decide

    targets = [service.process(alias(), acknowledge)]
    assert decide(targets)["stage"] == "shadow"
    e = Evidence(
        faults=tuple((i, i % 3, True, False) for i in range(100)),
        equal_budget=True,
        synthetic_records=(("rsi", 1000, 0), ("ouroboros", 1000, 0)),
        canary_elapsed_ms=500,
        live_batches=tuple((i, 900 * i, True) for i in range(100)),
    )
    assert decide(targets, e)["stage"] == "eligible"
    for bad in (
        replace(e, canary_elapsed_ms=60000),
        replace(e, false_successes=1),
        replace(e, live_batches=((1, 0, False),)),
    ):
        assert decide(targets, bad)["stage"] == "retire"
    assert (
        decide(targets, replace(e, live_batches=((1, 1, True),) * 100))["stage"]
        == "retain"
    )


def test_v1_automatic_discovery_is_shadow_only(service):
    from aetheris_microbrains.autonomy.discovery import inventory
    from aetheris_microbrains.autonomy.cli import example

    source, plan = example()
    source = source.replace("value > 0", "value > 1")
    service.registry.enroll("managed", source, plan)
    service.registry.enroll("unknown", source, dict(plan, epoch=42))
    contracts = [c for c in inventory(service) if c.name.startswith("v1-shadow/")]
    report = sweep(service, contracts)
    assert report["states"] == {"verified": 1, "unsupported": 1}
    repaired = next(c for c in contracts if c.name.endswith("managed"))
    assert service.pin(repaired)([4, 1]) == 1
    assert service.registry.current("managed")[1] == source


def test_receipt_loss(service):
    c = alias()
    assert service.process(c, acknowledge)["current"]
    with service.registry.transaction(True) as db:
        db.execute("DELETE FROM v2_trials")
    assert service.process(c, acknowledge)["state"] == "isolated"
    with pytest.raises(ValueError):
        service.pin(c)


def test_missing_trial_before_ack(service):
    def stale(*args):
        with service.registry.transaction(True) as db:
            db.execute("UPDATE v2_trials SET result=NULL")
        return acknowledge(*args)

    assert service.process(alias(), stale)["reason"] == "incomplete_receipt"


def test_shadow_imports(tmp_path, monkeypatch):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.adapters.ouroboros import OuroborosAdapter
    from aetheris_microbrains.blackbox.adapters.rsi import RSIAdapter

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))

    class Sink:
        def __init__(self):
            self.rows = []

        def record(self, kind, data, **kwargs):
            self.rows.append(data)

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/events.jsonl").write_text(
        json.dumps(dict(type="task_eval", duration_sec=None))
    )
    (tmp_path / "evidence.jsonl").write_text(
        json.dumps(dict(lifecycle="attempt_start", latency_ms=0))
    )
    for name, adapter in [("rsi", RSIAdapter()), ("ouroboros", OuroborosAdapter())]:
        before, after = Sink(), Sink()
        monkeypatch.delenv("AETHERIS_AUTONOMY_SHADOW", raising=False)
        adapter.import_run(tmp_path, before)
        monkeypatch.setenv("AETHERIS_AUTONOMY_SHADOW", "1")
        adapter.import_run(tmp_path, after)
        adapter.import_run(tmp_path, Sink())
        assert before.rows and before.rows == after.rows
        s = Supervisor()
        c = Contract("shadow/" + name, name, "native/1", "canonical")
        status = s.status(c)
        assert status["shadow"]["matched"] == 2
        g = status["generation"]
        assert s.observe_batch(c, g, 0, 0, 1)
        assert not s.observe_batch(c, g, 1, 0, 0)
        assert not s.status(c)["current"]
