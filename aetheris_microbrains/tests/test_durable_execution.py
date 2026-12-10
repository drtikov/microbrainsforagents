"""Tests for durable execution replay and reauthorization."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.durable_execution import (
    ActivityRequiresReauthorization,
    ActivitySpec,
    CompensationError,
    DurableEngine,
    EventHistory,
    NonDeterminismError,
)
from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed


def _two_step(ctx, counter, fail_second=False):
    first = ctx.activity("charge", counter, 10)
    if fail_second:
        raise RuntimeError("crash after first activity")
    second = ctx.activity("ship", first)
    return [first, second]


def test_replay_does_not_repeat_side_effects():
    executed = []
    activities = {
        "charge": ActivitySpec(lambda order, amount: executed.append(("charge", order)) or amount * 2),
        "ship": ActivitySpec(lambda value: executed.append(("ship", value)) or value + 1),
    }
    history = EventHistory()
    engine = DurableEngine(history, activities)
    first = engine.run(_two_step, "order-1")
    assert first == [20, 21]
    assert len(executed) == 2
    assert history.verify_chain() is True

    replay = DurableEngine(history, activities)
    second = replay.run(_two_step, "order-1")
    assert second == first
    assert len(executed) == 2  # nothing re-executed
    assert replay.replayed_activities == 2
    assert replay.executed_activities == 0


def test_crash_window_requires_reauthorization_for_non_idempotent():
    history = EventHistory()
    attempts = {"n": 0}

    def charge(order, amount):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("network died after scheduling")
        return amount * 2

    activities = {"charge": ActivitySpec(charge, idempotent=False), "ship": ActivitySpec(lambda v: v + 1)}
    with pytest.raises(RuntimeError):
        DurableEngine(history, activities).run(_two_step, "order-1")
    assert history.scheduled()

    denied = DurableEngine(history, activities, reauthorize=lambda name, args, kwargs: False)
    with pytest.raises(ActivityRequiresReauthorization):
        denied.run(_two_step, "order-1")

    approved = DurableEngine(history, activities, reauthorize=lambda name, args, kwargs: True)
    assert approved.run(_two_step, "order-1") == [20, 21]
    assert history.verify_chain() is True


def test_idempotent_pending_activity_retries_without_authorization():
    history = EventHistory()
    calls = {"n": 0}

    def charge(order, amount):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")
        return amount * 2

    activities = {"charge": ActivitySpec(charge, idempotent=True), "ship": ActivitySpec(lambda v: v + 1)}
    with pytest.raises(RuntimeError):
        DurableEngine(history, activities).run(_two_step, "order-1")
    engine = DurableEngine(history, activities)
    assert engine.run(_two_step, "order-1") == [20, 21]
    assert engine.executed_activities == 2


def test_non_deterministic_workflow_is_rejected():
    activities = {"charge": ActivitySpec(lambda order, amount: amount * 2), "ship": ActivitySpec(lambda value: value + 1)}
    history = EventHistory()
    DurableEngine(history, activities).run(_two_step, "order-1")

    with pytest.raises(NonDeterminismError):
        DurableEngine(history, activities).run(_two_step, "order-2")

    def reordered(ctx, counter):
        ctx.activity("ship", 5)
        return ctx.activity("charge", counter, 10)

    with pytest.raises(NonDeterminismError):
        DurableEngine(history, activities).run(reordered, "order-1")


def test_tampered_history_is_detected():
    activities = {"charge": ActivitySpec(lambda order, amount: amount * 2), "ship": ActivitySpec(lambda value: value + 1)}
    history = EventHistory()
    DurableEngine(history, activities).run(_two_step, "order-1")
    assert history.verify_chain() is True

    tampered = EventHistory.from_dicts(history.to_dicts())
    completed = next(e for e in tampered.events if e.kind == "ActivityCompleted")
    tampered.events[tampered.events.index(completed)] = type(completed)(
        **{**completed.__dict__, "result": 999}
    )
    assert tampered.verify_chain() is False
    with pytest.raises(NonDeterminismError):
        DurableEngine(tampered, activities).run(_two_step, "order-1")


def _three_step(ctx):
    ctx.activity("a", 1)
    ctx.activity("b", 2)
    ctx.activity("c", 3)
    return "done"


def test_compensation_runs_in_reverse_order():
    undone = []
    activities = {
        "a": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-a")),
        "b": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-b")),
        "c": ActivitySpec(lambda x: (_ for _ in ()).throw(RuntimeError("c failed"))),
    }
    history = EventHistory()
    with pytest.raises(RuntimeError, match="c failed"):
        DurableEngine(history, activities).run(_three_step)
    assert undone == ["undo-b", "undo-a"]
    kinds = [e.kind for e in history.events]
    assert kinds.count("ActivityCompensated") == 2
    assert history.verify_chain() is True


def test_compensation_is_not_repeated_on_replay():
    undone = []
    activities = {
        "a": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-a")),
        "b": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-b")),
        "c": ActivitySpec(lambda x: (_ for _ in ()).throw(RuntimeError("c failed"))),
    }
    history = EventHistory()
    with pytest.raises(RuntimeError):
        DurableEngine(history, activities).run(_three_step)
    assert undone == ["undo-b", "undo-a"]
    with pytest.raises(RuntimeError):
        DurableEngine(history, activities).run(_three_step)
    assert undone == ["undo-b", "undo-a"]  # replayed completions already compensated


def test_compensation_failure_is_reported():
    activities = {
        "a": ActivitySpec(lambda x: x, compensate=lambda result: (_ for _ in ()).throw(OSError("bus down"))),
        "b": ActivitySpec(lambda x: (_ for _ in ()).throw(RuntimeError("b failed"))),
        "c": ActivitySpec(lambda x: x),
    }
    with pytest.raises(CompensationError):
        DurableEngine(EventHistory(), activities).run(lambda ctx: (ctx.activity("a", 1), ctx.activity("b", 2)))


def test_non_determinism_does_not_compensate():
    undone = []
    activities = {
        "a": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-a")),
        "b": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-b")),
        "c": ActivitySpec(lambda x: x, compensate=lambda result: undone.append("undo-c")),
    }
    history = EventHistory()
    DurableEngine(history, activities).run(lambda ctx: (ctx.activity("a", 1), ctx.activity("b", 2)))
    with pytest.raises(NonDeterminismError):
        DurableEngine(history, activities).run(lambda ctx: (ctx.activity("b", 2), ctx.activity("a", 1)))
    assert undone == []


def test_signed_history_and_checkpoint():
    seed = b"\x05" * 32
    pub = ed25519_public_key_from_seed(seed)
    history = EventHistory(signing_seed=seed, actor="agent", session_id="s1", policy_version="v1")
    history.append("ActivityScheduled", "a", payload_digest="d1")
    history.append("ActivityCompleted", "a", payload_digest="d1", result=10)
    assert history.verify_chain(pub) is True
    assert history.verify_chain() is True
    checkpoint = history.checkpoint()
    assert checkpoint is not None

    history.append("ActivityScheduled", "b", payload_digest="d2")
    assert EventHistory.verify_checkpoint(checkpoint, history, pub) is True

    shorter = EventHistory.from_dicts(history.to_dicts()[:2], signing_seed=seed)
    assert EventHistory.verify_checkpoint(checkpoint, shorter, pub) is True

    tampered = EventHistory.from_dicts(history.to_dicts(), signing_seed=seed)
    tampered.events[1] = type(tampered.events[1])(**{**tampered.events[1].__dict__, "result": 99})
    assert EventHistory.verify_checkpoint(checkpoint, tampered, pub) is False

    unsigned = EventHistory()
    unsigned.append("ActivityScheduled", "a")
    assert unsigned.verify_chain(pub) is False  # trusted key requires signatures


def test_history_roundtrip_and_unknown_activity():
    history = EventHistory()
    history.append("ActivityScheduled", "x", payload_digest="abc", now_ns=1)
    restored = EventHistory.from_dicts(history.to_dicts())
    assert restored.to_dicts() == history.to_dicts()

    with pytest.raises(KeyError):
        DurableEngine(restored, {}).run(lambda ctx: ctx.activity("missing"))
