"""Tests for durable execution replay and reauthorization."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.durable_execution import (
    ActivityRequiresReauthorization,
    ActivitySpec,
    DurableEngine,
    EventHistory,
    NonDeterminismError,
)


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


def test_history_roundtrip_and_unknown_activity():
    history = EventHistory()
    history.append("ActivityScheduled", "x", payload_digest="abc", now_ns=1)
    restored = EventHistory.from_dicts(history.to_dicts())
    assert restored.to_dicts() == history.to_dicts()

    with pytest.raises(KeyError):
        DurableEngine(restored, {}).run(lambda ctx: ctx.activity("missing"))
