"""Acceptance checks for the noninteractive repair worker."""

import concurrent.futures
import json
import subprocess

import pytest

from aetheris_microbrains.autonomy import machine, verification as v
from aetheris_microbrains.autonomy.cli import demo, example
from aetheris_microbrains.autonomy.controller import Controller
from aetheris_microbrains.autonomy.store import Registry, LostLease


@pytest.fixture()
def host(tmp_path, monkeypatch):
    # Controller tests use the same evaluator without child startup overhead.
    monkeypatch.setattr(
        v, "evaluate", lambda source, inputs, deadline: machine.compute(source, inputs)
    )
    c = Controller(Registry(tmp_path / "db"), negative_control=True)
    source, plan = example()
    c.registry.enroll("task", source, plan)
    return c


@pytest.mark.parametrize("bad", [False, True])
def test_real_process_lifecycle(bad):
    result = demo(bad)
    assert result["state"] == ("rolled_back" if bad else "finalized")
    assert result["generation"] == 2 and result["mode"] == "stable"
    assert result["before"]["result"] == 4 and result["after"]["result"] == (
        4 if bad else None
    )
    assert result["active"] == result["after"]["snapshot"]
    assert [a["verdict"] for a in result["attempts"]] == ["regression", "supported"]
    assert result["replay"]["consistent"] and result["probes"] == 12
    assert (result["active"] == result["base"]) == bad


def test_git_enrollment_and_cli(tmp_path, monkeypatch, capsys):
    from aetheris_microbrains.cli import main

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    source, plan = example()
    file = repo / plan["path"]
    file.write_text(source)

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True)

    git("init", "-q")
    git("add", plan["path"])
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qm",
        "base",
    )
    file.write_text("uncommitted edit")
    config = tmp_path / "plan.json"
    config.write_text(json.dumps(plan))

    def run(*args):
        assert main(["autonomy", *args]) == 0
        return json.loads(capsys.readouterr().out)

    base = run(
        "enroll", "--target", "local", "--repo", str(repo), "--plan", str(config)
    )["base"]
    queued = run("check", "--target", "local", "--enqueue-only")
    assert queued["state"] == "queued" and queued["base"] == base
    key = queued["incident"]
    assert run("worker", "--target", "local", "--once")["state"] == "finalized"
    assert run("status", "--incident", key)["state"] == "finalized"
    assert run("invoke", "--target", "local", "--inputs", "[2,0]")["result"] is None
    assert run("replay", "--incident", key)["consistent"]
    assert run("check", "--target", "local")["state"] == "healthy"
    assert file.read_text() == "uncommitted edit"


@pytest.mark.parametrize(
    "text",
    [
        "import os",
        "def f(x): return x.real",
        "def f(x): return x()",
        "def f(x): return x ** x",
        "def f(x): return y",
        "def f(x=1): return x",
        "def f(x): return [x]",
        "while True: pass",
        "def f(x): return x if x else True",
        "def f(x): return x / 0",
        "def f(x): return 2147483648",
        "def f(x): return " + "x+" * 50 + "x",
    ],
)
def test_restricted_programs(text):
    with pytest.raises(ValueError):
        machine.parse(text)


def test_bounded_arithmetic():
    assert machine.compute("def f(a,b): return a-b", [[8, 7]]) == [1]
    with pytest.raises(ValueError):
        machine.compute("def f(a,b): return a*b", [[2**20, 2**20]])


def test_duplicate_and_conflict(host):
    key = host.detect("task", "one")
    t, _ = host.registry.current("task")

    def enqueue(event):
        return host.registry.enqueue(
            "task", event, generation=0, base=t["stable"], check_id="invalid_refresh"
        )

    assert key == enqueue("one") == enqueue("two")
    with pytest.raises(ValueError):
        host.registry.enqueue(
            "task", "one", generation=1, base=t["stable"], check_id="invalid_refresh"
        )
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(host.consume, [key, key]))
    result = host.consume(key)
    assert result["state"] == "finalized" and len(result["attempts"]) == 2
    assert [r["state"] for r in result["history"]] == [
        "queued",
        "running",
        "canary",
        "finalized",
    ]
    assert enqueue("one") == key


def test_duplicate_budget(host):
    host.proposer = lambda **req: req["source"]
    key = host.detect("task", "one")
    result = host.consume(key)
    assert result["state"] == "exhausted" and len(result["attempts"]) == 3
    assert host.detect("task", "new") == key and host.consume(key) == result


def test_unsupported_patch(host):
    host.proposer = lambda **req: "import sys"
    result = host.consume(host.detect("task", "inv"))
    assert result["state"] == "denied" and result["generation"] == 0


def test_admission_rechecks_held_out(host):
    host.proposer = lambda **req: (
        "def refresh(old,value): return value if value != 0 else None"
    )
    r = host.consume(host.detect("task", "1"))
    assert r["state"] == "integration_failed"
    assert r["active"] == r["base"]


def test_fenced_watchdog_and_missing_fallback(host):
    key = host.detect("task", "one")
    job = host.registry.claim(key)
    original = host.switch

    def crash(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt

    host.switch = crash
    with pytest.raises(KeyboardInterrupt):
        host.run(job)
    assert host.invoke("task", [4, 0])["result"] == 4
    with host.registry.transaction(True) as db:
        db.execute("UPDATE targets SET deadline=0")
        db.execute("DELETE FROM blobs WHERE id=?", (job["base"],))
    assert host.registry.watchdog() == 1
    assert host.registry.status(key)["state"] == "disabled"
    with pytest.raises(ValueError):
        host.invoke("task", [4, 0])


@pytest.mark.parametrize("canary", [True, False])
def test_restart_after_crash(host, canary):
    key = host.detect("task", "one")
    job = host.registry.claim(key)
    if canary:
        real = host.probe

        def crash(*args):
            if args[-1] == "canary":
                raise KeyboardInterrupt
            return real(*args)

        host.probe = crash
        with pytest.raises(KeyboardInterrupt):
            host.run(job)
    with host.registry.transaction(True) as db:
        db.execute("UPDATE targets SET deadline=0")
    restart = Registry(host.registry.path)
    assert restart.watchdog() == 1 and restart.watchdog() == 0
    assert restart.status(key)["state"] == ("rolled_back" if canary else "inconclusive")
    with pytest.raises(LostLease):
        host.switch(job, 2, job["base"], final=True)
    assert host.invoke("task", [4, 0])["result"] == 4


def test_forged_receipt_prevents_activation(host):
    real = host.switch

    def corrupt(job, slot, subject, **kw):
        with host.registry.transaction(True) as db:
            db.execute(
                "DELETE FROM probes WHERE slot=? AND ordinal=0 AND phase='pair'",
                (slot,),
            )
        real(job, slot, subject, **kw)

    host.switch = corrupt
    key = host.detect("task", "one")
    assert host.consume(key)["state"] == "invalid_evidence"
    assert not host.replay(key)["consistent"]


def test_policy_deny(host, monkeypatch):
    monkeypatch.setattr(v, "permitted", lambda *args: False)
    assert host.consume(host.detect("task", "1"))["state"] == "denied"


def test_automatic_strategy_memory(host):
    key = host.detect("task", "one")
    assert host.consume(key)["state"] == "finalized"
    host.registry.enroll("second", *example())
    second = host.consume(host.detect("second", "1"))
    assert second["state"] == "finalized" and len(second["attempts"]) == 1


def test_late_regression(host, monkeypatch):
    key = host.detect("task", "one")
    row = host.consume(key)
    monkeypatch.setattr(v, "evaluate", lambda *args: None)
    assert host.detect("task", "late") == key
    after = host.registry.status(key)
    assert after["state"] == "rolled_back" and after["active"] == row["base"]
    assert not host.registry.late_failure("task", 2, row["candidate"], "stale")


@pytest.mark.parametrize("count", [1, 2])
def test_timeout_budget(host, monkeypatch, count):
    key = host.detect("task", "1")
    real = v.evaluate
    failures = [None] * count

    def flaky(*args):
        if failures:
            failures.pop()
            raise TimeoutError
        return real(*args)

    monkeypatch.setattr(v, "evaluate", flaky)
    assert host.consume(key)["state"] == ("finalized" if count == 1 else "inconclusive")


def test_inconsistent_base(host, monkeypatch):
    key = host.detect("task", "1")
    results = iter([[4, 8, None], [None, 8, None]])
    monkeypatch.setattr(v, "evaluate", lambda *args: next(results))
    assert host.consume(key)["state"] == "unstable"


def test_other_module(host):
    plan = dict(
        path="delta.py",
        target=[["sum", [4, 1], 5]],
        guards=[["zero", [0, 0], 0]],
        integration=[["negative", [-2, 1], -1]],
        canary=[["positive", [2, 3], 5]],
        epoch=1,
        limit=3,
        failure=3,
    )
    host.registry.enroll("delta", "def delta(x,y): return x-y\n", plan)
    assert host.consume(host.detect("delta", "1"))["state"] == "finalized"
    assert host.invoke("delta", [4, 6])["result"] == 10


def test_trusted_verifier_bridge(host, tmp_path):
    from dataclasses import replace
    from aetheris_microbrains.recovery.verifier import Verifier, Result

    file = tmp_path / "oracle.py"
    file.write_text("fixture")
    t, _ = host.registry.current("task")
    ids = ("invalid_refresh", "valid")
    verifier = Verifier((file,), ids, "python", "frozen", "one")
    _, receipt, _ = verifier.execute(
        lambda: Result(1, ids, ("valid",), ("invalid_refresh",))
    )

    def deliver(r):
        return host.on_verification(
            "task", r, verifier=verifier, generation=0, base=t["stable"]
        )

    assert deliver(replace(receipt, scope="study")) is None
    with pytest.raises(ValueError):
        deliver(replace(receipt, collection="other"))
    key = deliver(receipt)
    assert key == deliver(receipt)
    assert host.consume(key)["state"] == "finalized"
    file.write_text("changed")
    with pytest.raises(ValueError):
        deliver(receipt)


def test_event_file_cannot_certify_candidate(host, monkeypatch, tmp_path, capsys):
    from aetheris_microbrains.autonomy import cli

    monkeypatch.setattr(
        Controller, "__init__", lambda obj: obj.__dict__.update(host.__dict__)
    )
    from argparse import Namespace

    file = tmp_path / "event.json"
    key = host.detect("task", "one")
    args = Namespace(operation="consume", event_file=file, once=True)
    file.write_text(json.dumps({"incident": key, "passed": True}))
    assert cli.main(args) == 2
    assert host.registry.status(key)["state"] == "queued"
    file.write_text(json.dumps({"incident": key}))
    assert cli.main(args) == 0
    assert host.registry.status(key)["state"] == "finalized"


def test_watchdog_beats_late_success(host):
    key = host.detect("task", "one")
    real = host.switch

    def expire(*args, **kw):
        if kw.get("final"):
            with host.registry.transaction(True) as db:
                db.execute("UPDATE targets SET deadline=0")
        return real(*args, **kw)

    host.switch = expire
    result = host.consume(key)
    assert result["state"] == "rolled_back" and result["active"] == result["base"]


def test_held_out_case_does_not_reach_agent(host):
    calls = []

    def propose(**kw):
        calls.append(kw)
        return "def refresh(old,value): return value if value > 0 else None"

    host.proposer = propose
    result = host.consume(host.detect("task", "1"))
    assert result["state"] == "finalized" and len(calls) == 1
    assert set(calls[0]) == {"source", "path", "failure", "deadline"}


def test_replay_detects_missing_canary(host):
    key = host.detect("task", "one")
    host.consume(key)
    with host.registry.transaction(True) as db:
        db.execute("DELETE FROM probes WHERE phase='canary'")
    assert not host.replay(key)["consistent"]


def test_one_slot_uses_real_repair(tmp_path):
    c = Controller(Registry(tmp_path / "one"))
    source, plan = example()
    c.registry.enroll("task", source, dict(plan, limit=1))
    row = c.consume(c.detect("task", "one"))
    assert row["state"] == "finalized"
    assert [a["strategy"] for a in row["attempts"]] == ["branch"]


def test_all_pair_outcomes_and_missing_slots():
    from itertools import product

    plan = example()[1]
    cases = [[4, 8, None], [None, 8, None], [0, 8, None], [None, None, None], None]
    for rows in product(cases, repeat=4):
        receipts = [
            dict(side=side, ordinal=i, subject=side, values=row)
            for i, (side, row) in enumerate(zip(v.ORDER, rows))
        ]
        result = v.reduce_group(plan, "base", "candidate", "pair", receipts)
        expected = rows == (cases[0], cases[1], cases[1], cases[0])
        assert (result == "supported") == expected
        for i in range(4):
            assert (
                v.reduce_group(
                    plan, "base", "candidate", "pair", receipts[:i] + receipts[i + 1 :]
                )
                == "invalid_evidence"
            )
