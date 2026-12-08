"""Tests for fail-closed guard arbitration and stop-latency certificates."""

from __future__ import annotations

import json

import pytest

from aetheris_microbrains.core.safety_arbiter import GuardVerdict, SafetyArbiter, normalize_decision
from aetheris_microbrains.core.stop_latency_certificate import (
    StopSample,
    build_certificate,
    percentile,
    verify_certificate_file,
)


def test_deny_dominates_and_unknown_is_fail_closed():
    arbiter = SafetyArbiter()
    res = arbiter.arbitrate([
        GuardVerdict("ril", "allow", latency_ms=1.0, deadline_ms=10.0),
        GuardVerdict("cbf", "deny", latency_ms=2.0, deadline_ms=10.0),
        GuardVerdict("vla", "maybe", latency_ms=1.0),
    ])
    assert res.decision == "deny"
    assert res.governing_source == "cbf"
    assert normalize_decision("maybe") == "escalate"


def test_escalate_dominates_allow():
    res = SafetyArbiter().arbitrate([
        GuardVerdict("a", "allow", priority=99),
        GuardVerdict("b", "escalate"),
    ])
    assert res.decision == "escalate"
    assert res.governing_source == "b"


def test_late_permissive_guard_is_ignored_but_late_deny_is_honored():
    late_allow = GuardVerdict("slow_vla", "allow", latency_ms=50.0, deadline_ms=10.0)
    res = SafetyArbiter().arbitrate([late_allow])
    assert res.degraded is True
    assert res.decision == "escalate"  # fallback, never the late allow
    assert res.ignored_guards == ["slow_vla"]

    late_deny = GuardVerdict("slow_cbf", "deny", latency_ms=50.0, deadline_ms=10.0)
    res2 = SafetyArbiter().arbitrate([late_deny])
    assert res2.degraded is True
    assert res2.decision == "deny"


def test_budget_and_determinism():
    verdicts = [
        GuardVerdict("b_guard", "allow", latency_ms=20.0, priority=1),
        GuardVerdict("a_guard", "allow", latency_ms=1.0, priority=1),
    ]
    res = SafetyArbiter().arbitrate(verdicts, budget_ms=10.0)
    assert res.degraded is True
    assert "b_guard" in res.ignored_guards
    assert res.governing_source == "a_guard"

    forward = SafetyArbiter().arbitrate(verdicts, budget_ms=100.0)
    backward = SafetyArbiter().arbitrate(list(reversed(verdicts)), budget_ms=100.0)
    assert forward.decision == backward.decision
    assert forward.governing_source == backward.governing_source


def test_percentile_nearest_rank():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.99) == 4.0
    with pytest.raises(ValueError):
        percentile([], 0.5)


def _samples(n: int = 40, total_ms: float = 20.0) -> list[StopSample]:
    out = []
    for i in range(n):
        t0 = 1_000_000_000 + i * 1_000_000_000
        t1 = t0 + 5_000_000
        t2 = t1 + int(total_ms * 1e6) - 5_000_000
        out.append(StopSample(t0, t1, t2, robot="go2", firmware="fw1"))
    return out


def test_certificate_certified_and_verifiable(tmp_path):
    cert = build_certificate(_samples(), threshold_ms=50.0, min_samples=10, n_boot=200)
    assert cert.status == "certified"
    assert cert.verify() is True
    assert cert.metrics["total"]["p99_ms"] <= 50.0
    path = tmp_path / "cert.json"
    path.write_text(cert.to_json(), encoding="utf-8")
    ok, payload = verify_certificate_file(path)
    assert ok is True and payload is not None


def test_certificate_insufficient_and_exceeds():
    few = build_certificate(_samples(3), threshold_ms=50.0, min_samples=30)
    assert few.status == "insufficient_samples"
    slow = build_certificate(_samples(total_ms=200.0), threshold_ms=50.0, min_samples=10, n_boot=100)
    assert slow.status == "exceeds_threshold"


def test_certificate_rejects_bad_timestamps():
    with pytest.raises(ValueError):
        build_certificate([StopSample(10, 5, 20)])


def test_certificate_tamper_detected(tmp_path):
    cert = build_certificate(_samples(), threshold_ms=50.0, min_samples=10, n_boot=100)
    payload = json.loads(cert.to_json())
    payload["metrics"]["total"]["p99_ms"] += 1.0
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    ok, _ = verify_certificate_file(path)
    assert ok is False
