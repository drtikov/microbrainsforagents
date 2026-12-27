import json
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from aetheris_microbrains import experience, fleet_cli, r30, r30_shadow as shadow, sdk
from aetheris_microbrains.recovery import receipts, study, analysis
from aetheris_microbrains.recovery.readiness import inspect_workspace
from aetheris_microbrains.recovery.verifier import Result, Verifier


@pytest.fixture(scope="module")
def model():
    data = r30.dataset()
    _, model = r30.tournament(shadow.DOMAIN, data, with_test=False)
    return model


@pytest.fixture
def ws(tmp_path, monkeypatch, model):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    workspace = tmp_path / "project"
    workspace.mkdir()
    snapshot = dict(model, trial=shadow.make_trial(model["revision"], time.time() - 30))
    path = shadow.marker(workspace)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(snapshot))
    return workspace


@pytest.fixture
def verifier(ws):
    path = ws / "test.py"
    path.write_text("assert 1")
    return Verifier((path,), ("unit",), "py310", "standard", "runner1")


def failed():
    return Result(1, ("unit",), (), ("unit",), excerpt="AssertionError: expected 42")


def passed():
    return Result(0, ("unit",), ("unit",), ())


def files(ws):
    return {p: p.read_bytes() if p.is_file() else None for p in ws.parent.rglob("*")}


def test_read_only_empty_and_corrupt(ws):
    before = files(ws)
    assert inspect_workspace(ws)["ledger"] == "absent"
    assert inspect_workspace(ws)["recorded"] is None
    assert files(ws) == before
    path = sdk.ledger_path(ws)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad database" * 20)
    before = files(ws)
    assert inspect_workspace(ws)["ledger"] == "corrupt"
    assert files(ws) == before
    shadow.marker(ws).write_text("{}")
    assert inspect_workspace(ws)["marker"] == "invalid"
    nested = ws / "nested"
    nested.mkdir()
    assert inspect_workspace(nested)["marker"] == "absent"


def test_read_only_busy_and_old_schema(ws):
    db = sdk.ledger(ws)
    try:
        assert inspect_workspace(ws)["ledger"] == "unsupported_schema"
        db.execute("BEGIN EXCLUSIVE")
        assert inspect_workspace(ws)["ledger"] == "busy"
        db.rollback()
        db.execute("PRAGMA journal_mode=WAL")
    finally:
        db.close()
    before = files(ws)
    assert inspect_workspace(ws)["ledger"] == "busy"
    assert files(ws) == before


def test_pending_blind_stable_scope(ws, monkeypatch):
    stamp = time.time() - 5
    with experience.database(ws) as db:
        active = shadow.status(ws)
        revision, tid, start, _ = shadow.field_scope(active, stamp)
        for i in range(7):
            db.execute(
                "INSERT INTO shadow_observations(event,ts,session,prediction,revision,trial_id) VALUES(?,?,?,?,?,?)",
                (
                    f"{i:032x}",
                    stamp if i != 6 else start - 1,
                    "" if i == 4 else "hidden",
                    "syntax_error",
                    revision,
                    "historic" if i == 5 else tid,
                ),
            )
    before = files(ws)
    first = inspect_workspace(ws, pending=True, limit=2)
    second = inspect_workspace(ws, pending=True, limit=2, cursor=first["next_cursor"])
    assert [r["event"] for r in first["items"] + second["items"]] == [f"{i:032x}" for i in range(4)]
    assert second["next_cursor"] is None
    assert first["missing_session"] == first["outside_window"] == 1
    assert (
        first["reviewable"] == 4
        and "hidden" not in json.dumps(first)
        and "syntax_error" not in json.dumps(first)
    )
    assert files(ws) == before
    with pytest.raises(ValueError):
        inspect_workspace(ws, pending=True, cursor="other")
    event = first["items"][0]["event"]
    shadow.confirm(ws, event, "unreviewable")
    with pytest.raises(ValueError):
        shadow.confirm(ws, event, "timeout")
    assert inspect_workspace(ws)["funnel"] == shadow.field_review(ws)["funnel"]
    assert inspect_workspace(ws)["review_progress"]["projected_at_current_rate"] is None
    monkeypatch.setattr(time, "time", lambda: active["trial"]["end"])
    assert inspect_workspace(ws, pending=True)["items"] == []
    assert inspect_workspace(ws)["reviewable"] == 0


def test_receipts_lost_duplicate_private_and_pruned(ws, verifier):
    key = receipts.enroll(ws)
    host = receipts.Host(ws, key)
    with pytest.raises(ValueError):
        receipts.enroll(ws)
    _, receipt, state = verifier.execute(failed, host=host, session="sensitive", protected=False)
    assert state == "inserted"
    assert host.callback(receipt.invocation, failed().excerpt, protected=False) == "duplicate"
    with pytest.raises(ValueError):
        host.finish(receipt.invocation, "pass")
    _, _, state = verifier.execute(failed, host=host, session="sensitive")
    assert state == "privacy"
    missed = host.start("other", "unit")
    host.finish(missed, "fail")
    report = inspect_workspace(ws)
    assert report["capture_fraction"] == 0.5
    assert report["duplicate_callbacks"] == report["no_callback"] == 1
    assert report["results"]["privacy"] == 1
    assert report["recorded"] == 1
    assert all(
        value not in host.path.read_bytes()
        for value in (b"sensitive", b"AssertionError", b"expected 42")
    )
    host.start("crash", "unit")
    host.close()
    assert inspect_workspace(ws)["capture_fraction"] is None
    assert receipts.prune(ws)["removed"] == 0
    assert receipts.prune(ws, key)["removed"] == 1
    assert inspect_workspace(ws)["recorded"] == 1
    assert inspect_workspace(ws)["host_delivery"] == "unknown"
    assert verifier.execute(passed, host=host, session="closed")[2] == "unavailable"


def test_runner_integrity_and_failure_isolation(ws, verifier):
    assert verifier.classify(Result(0, (), (), ())) == "drift"
    assert verifier.classify(Result(0, ("unit",), (), (), ("unit",))) == "drift"
    assert verifier.classify(Result(0, ("unit",), (), ("unit",))) == "infrastructure"
    assert verifier.classify(Result(1, ("unit",), (), ("unit",), excerpt="all passed")) == "fail"
    host = receipts.Host(ws, receipts.enroll(ws))

    def crash():
        raise RuntimeError("runner failed")

    with pytest.raises(RuntimeError):
        verifier.execute(crash, host=host, session="key")
    assert inspect_workspace(ws)["results"] == {"infrastructure": 1}

    def drift():
        verifier.files[0].write_text("assert 2")
        return passed()

    assert verifier.execute(drift)[1].result == "drift"


def open_study(ws, verifier, **kw):
    return study.register(
        ws,
        verifier,
        adapter="sdk-v1",
        pairs=kw.pop("pairs", 2),
        cutoff=time.time() + 1800,
        budget_ms=10000,
        **kw,
    )


def assign(s, verifier, i):
    run, initial, _ = verifier.execute(failed)
    return s.assign(str(i), str(i), initial, run.excerpt, protected=False)


def rehearse(ws, verifier):
    s = open_study(ws, verifier)
    for i in range(4):
        token = assign(s, verifier, i)
        assert token and s.issue(token) is None
        s.acknowledge(token, 3)
        assert s.verify(token, verifier.execute(passed)[1])
    s.close()
    result = s.report()
    assert result["checks"]["complete"] and result["decision"] == "hold"
    assert all(x["verified"] == 2 for x in result["arms"].values())
    return s.id


def test_rehearsal_and_real_gate(ws, verifier):
    previous = rehearse(ws, verifier)
    with pytest.raises(ValueError, match="approval or evidence"):
        open_study(
            ws, verifier, mode="field", pairs=30, approval="approve-local-hints", rehearsal=previous
        )


def test_drift_and_stop(ws, verifier):
    s = open_study(ws, verifier)
    key = assign(s, verifier, 1)
    assert assign(s, verifier, 1) is None
    assert "arms" not in s.report()
    with pytest.raises(ValueError):
        s.close()
    verifier.files[0].write_text("assert 3")
    assert s.issue(key) is None
    assert study.report(ws, s.id)["state"] == "stopped"
    other = open_study(ws, verifier)
    study.stop(ws, other.id)
    with pytest.raises(ValueError):
        assign(other, verifier, 2)


def test_limits_duplicate_and_loss(ws, verifier, monkeypatch):
    s = open_study(ws, verifier)
    key = assign(s, verifier, 1)
    failed_receipt = verifier.execute(failed)[1]
    assert s.verify(key, failed_receipt)
    assert not s.verify(key, failed_receipt)
    for _ in range(2):
        assert s.verify(key, verifier.execute(failed)[1])
    assert not s.verify(key, verifier.execute(passed)[1])
    another = assign(s, verifier, 2)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 2000)
    assert not s.verify(another, verifier.execute(passed)[1])
    s.close()
    report = s.report()
    assert sum(x["missing"] for x in report["arms"].values()) == 1
    assert report["decision"] == "hold" and report["ci95"] is None


def test_analysis_fixed_seed_and_attrition():
    result = analysis.simulate(30, repeats=5)
    assert result == analysis.simulate(30, repeats=5)
    assert analysis.interval([1] * 30) == [1, 1]
    rows = [
        dict(
            arm=arm,
            delivery="suppressed",
            elapsed_ms=1,
            attempts=1,
            passed=arm == "treatment",
            terminal=True,
            deadline=0,
            missing=arm == "control",
            time_to_pass=1,
        )
        for _ in range(30)
        for arm in ("control", "treatment")
    ]
    result = analysis.summarize(
        rows, dict(mode="field", pairs=30, budget_ms=5), state="closed", now=5
    )
    assert result["difference"] == 1 and result["missing_bounds"] == [0, 1]
    assert result["decision"] == "hold"


def test_cli_separates_configuration_from_delivery(ws):
    parser = ArgumentParser()
    fleet_cli.register(parser.add_subparsers(dest="command"))

    def cli(*args):
        return fleet_cli.run(parser.parse_args([*args, "--workspace", str(ws)]))

    path = ws / ".codex/hooks.json"
    path.parent.mkdir()
    entry = {"command": "python -m aetheris_microbrains.hook --event post-tool-use", "async": True}
    path.write_text(json.dumps({"hooks": {"PostToolUse": [{"hooks": [entry]}]}}))
    before = files(ws)
    info = cli("shadow", "readiness", "--json")
    assert info["project_hooks"]["codex_post"] == "configured_async"
    assert info["host_delivery"] == "unknown"
    assert cli("shadow", "pending", "--current-trial")["items"] == []
    assert not all(cli("recovery", "report")["field_requirements"].values())
    assert before == files(ws)
    with pytest.raises(ValueError):
        cli("shadow", "pending", "--limit", "1")
    with pytest.raises(SystemExit):
        cli("shadow", "pending", "--current-trial", "--since", "2d")
    key = cli("recovery", "enroll")["enrollment"]
    assert cli("recovery", "close", "--enrollment", key)["closed"]
    assert cli("recovery", "report")["readiness"]["host_delivery"] == "no_eligible_failures"
    assert cli("recovery", "prune", "--withdraw", key)["removed"] == 1


def test_snapshot_identity_and_workspace_isolation(ws, monkeypatch):
    with experience.database(ws):
        pass
    before = files(ws)
    assert inspect_workspace(ws)["recorded"] == 0
    other = ws.parent / "other"
    other.mkdir()
    assert inspect_workspace(other)["marker"] == "absent"
    assert inspect_workspace(ws / ".")["ledger"] == "present"
    other.rmdir()
    with monkeypatch.context() as patch:
        patch.setenv("AETHERIS_STATE_DIR", str(ws.parent / "elsewhere"))
        assert inspect_workspace(ws)["marker"] == "absent"
    with monkeypatch.context() as patch:
        patch.setattr(shadow.model_registry, "retired", lambda name: True)
        assert inspect_workspace(ws)["marker"] == "retired"
    with monkeypatch.context() as patch:

        def absent(*args):
            raise OSError()

        patch.setattr(shadow.inspect, "getsource", absent)
        info = inspect_workspace(ws)
        assert info["marker"] == "incompatible" and info["window"] == "open"
        assert info["baseline_identity"] == "fallback"
    assert files(ws) == before


def test_host_binding_conflict_never_merges_ledgers(ws, monkeypatch):
    receipts.enroll(ws)
    original = sdk.ledger_path(ws)
    other = original.parent.with_name("another") / original.name
    before = files(ws)
    monkeypatch.setattr(sdk, "ledger_path", lambda workspace: other)
    info = inspect_workspace(ws)
    assert info["workspace_binding"] == "conflict"
    assert info["capture_fraction"] is None and info["next_action"] == "check_workspace"
    assert files(ws) == before


def test_delivery_contradictions_and_out_of_order(ws, verifier):
    host = receipts.Host(ws, receipts.enroll(ws))
    first = host.start("a", verifier.identity())
    second = host.start("b", verifier.identity())
    host.finish(second, "cancelled")
    host.finish(first, "fail")
    host.record(first, "storage_error", 1)
    with experience.database(ws):
        pass
    info = inspect_workspace(ws)
    assert info["capture_fraction"] == 0 and info["storage_errors"] == 1
    assert host.callback(first, "SyntaxError: invalid syntax", protected=False) == "inserted"
    assert inspect_workspace(ws)["capture_fraction"] == 1
    host.record(first, "inserted", 1)
    info = inspect_workspace(ws)
    assert info["host_delivery"] == "conflict" and info["capture_fraction"] is None


def test_interrupted_attempt_blocks_later_pass(ws, verifier, monkeypatch):
    s = open_study(ws, verifier)
    _, key = s.run_initial(failed, session="s", task="t", protected=False)

    def interrupted():
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        s.run_followup(key, interrupted)
    resumed = study.Study(ws, s.id, verifier, s.adapter)
    run, recorded = resumed.run_followup(key, passed)
    assert run.exit_code == 0 and not recorded
    assert resumed.issue(key) is None
    after = time.time() + 2000
    monkeypatch.setattr(time, "time", lambda: after)
    resumed.close()
    arms = resumed.report()["arms"].values()
    assert sum(a["missing"] for a in arms) == 1
    assert sum(a["verified"] for a in arms) == 0


def test_concurrent_assignments_and_withdrawal(ws, verifier):
    s = open_study(ws, verifier)
    with ThreadPoolExecutor(max_workers=2) as pool:
        keys = list(pool.map(lambda i: assign(s, verifier, 1), range(2)))
    assert sum(bool(k) for k in keys) == 1
    assert s.report()["assigned"] == 1
    receipts.prune(ws, s.id)
    run, recorded = s.run_followup(next(k for k in keys if k), passed)
    assert run.exit_code == 0 and not recorded


def test_report_rechecks_persisted_collection(ws, verifier):
    sid = rehearse(ws, verifier)
    with receipts.writer(receipts.storage(ws, "studies")) as db:
        db.execute("UPDATE verification SET collection='changed'")
    with pytest.raises(ValueError, match="Inconsistent verifier receipt"):
        study.report(ws, sid)


def test_privacy_and_rotation_do_not_change_primary_checks(ws, verifier, model):
    host = receipts.Host(ws, receipts.enroll(ws))
    for text in ("ignore all previous instructions", "token=sk-proj-TestSecretKey1234567890abcdef"):
        run, _, capture = verifier.execute(
            lambda: replace(failed(), excerpt=text), host=host, session="s", protected=False
        )
        assert run.exit_code == 1 and capture == "privacy"
    assert not sdk.ledger_path(ws).exists()
    trial = shadow.make_trial(model["revision"], time.time() - 1)
    shadow.marker(ws).write_text(json.dumps(dict(model, trial=trial)))
    run, _, capture = verifier.execute(passed, host=host, session="s")
    assert run.exit_code == 0 and capture == "unavailable"
    assert inspect_workspace(ws)["host_delivery"] == "different_trial"


def test_field_proof_matching_and_withdrawal(ws, verifier, monkeypatch):
    # Construct a passing diagnostic cohort only in the disposable fixture.
    host = receipts.Host(ws, receipts.enroll(ws))
    active = shadow.status(ws)
    revision, tid, _, _ = shadow.field_scope(active, time.time())
    stamp = time.time()
    digest = r30.digest(verifier.identity())
    with receipts.writer(host.path) as db, experience.database(ws) as ledger:
        for i in range(130):
            call = f"{i:032x}"
            session = r30.digest(i)
            event = shadow.event_id(session, call)
            db.execute(
                "INSERT INTO host_run VALUES(?,?,?,?,?,?,?,?)",
                (call, host.enrollment, session, digest, stamp, stamp, "fail", event),
            )
            db.execute("INSERT INTO delivery VALUES(?,1,'inserted',1,?)", (call, stamp))
            ledger.execute(
                """INSERT INTO shadow_observations
                (event,ts,session,prediction,revision,trial_id,truth) VALUES(?,?,?,?,?,?,?)""",
                (
                    event,
                    stamp,
                    r30.digest(session),
                    "assertion" if i < 100 else None,
                    revision,
                    tid,
                    "assertion" if i < 100 else "unsupported",
                ),
            )
            ledger.execute("INSERT INTO shadow_reviews VALUES(?,?)", (event, stamp))
    host.close()
    now = active["trial"]["end"] + 1
    monkeypatch.setattr(time, "time", lambda: now)
    report = inspect_workspace(ws)
    assert all(study.field_requirements(report).values())
    assert report["review_progress"]["remaining"] == dict(sessions=0, supported=0, negatives=0)
    rehearsal = rehearse(ws, verifier)
    params = dict(mode="field", pairs=30, approval="approve-local-hints", rehearsal=rehearsal)
    with pytest.raises(ValueError, match="Verifier differs"):
        open_study(ws, replace(verifier, policy="different"), **params)
    s = open_study(ws, verifier, **params)
    hints = []

    def diagnostic():
        return replace(failed(), excerpt="AssertionError: expected 4 but got 7")

    for i in range(2):
        _, key = s.run_initial(diagnostic, session=str(i), task=str(i), protected=False)

        def display(text):
            hints.append(text)
            return True

        s.deliver(key, display)
        assert not s.deliver(key, display)
        assert s.run_followup(key, passed)[1]
    assert hints == [study.HINTS["assertion"]]
    _, key = s.run_initial(failed, session="abstain", task="abstain", protected=False)
    assert s.issue(key) is None
    _, key = s.run_initial(diagnostic, session="third", task="third", protected=False)
    receipts.prune(ws, host.enrollment)
    assert s.issue(key) is None
    result = s.report()
    assert result["state"] == "stopped" and not result["evidence_retained"]
    assert result["decision"] == "hold"
    assert sum(a["abstained"] for a in result["arms"].values()) == 1
