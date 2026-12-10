"""Input-validation edge cases for RIL review/reconcile and state freshness."""

from __future__ import annotations

from aetheris_microbrains.core.robotics_intelligence_layer import RoboticsIntelligenceLayer
from aetheris_microbrains.core.state_freshness import StateFreshnessContract
from aetheris_microbrains.core.unitree_safety_bridge import SafeUnitreeLowLevelBridge


def _ril(**kwargs) -> RoboticsIntelligenceLayer:
    return RoboticsIntelligenceLayer({"limit": lambda step: 1.0}, max_state_age_ms=50, **kwargs)


def test_nan_and_out_of_range_confidence_escalates():
    ril = _ril()
    for bad in (float("nan"), float("inf"), -0.1, 1.5, None, "high"):
        verdict = ril.review([{"q": [0.0]}], state_observed_at_s=100.0, confidence=bad, now_s=100.0)
        assert verdict.admitted is False, bad
        assert verdict.action == "escalate", bad
        assert "invalid_confidence" in verdict.reason, bad


def test_require_constraints_escalates_empty_set():
    strict = RoboticsIntelligenceLayer(require_constraints=True)
    verdict = strict.review([{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, now_s=100.0)
    assert verdict.admitted is False
    assert verdict.reason == "no_constraints_configured"

    advisory = RoboticsIntelligenceLayer()
    assert advisory.review([{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, now_s=100.0).admitted is True


def test_reconcile_rejects_structural_mismatches():
    ril = _ril()
    short = ril.reconcile([[0, 0], [1, 0]], [[0, 0]])
    assert short.diverged is True
    assert short.recommendation == "safe_stop"
    assert "trajectory_length_mismatch" in short.broken_preconditions

    dim = ril.reconcile([[0, 0]], [[0, 0, 0]])
    assert "state_dimension_mismatch" in dim.broken_preconditions
    assert dim.recommendation == "safe_stop"

    non_finite = ril.reconcile([[0, 0]], [[0, float("nan")]])
    assert "non_finite_state" in non_finite.broken_preconditions

    non_numeric = ril.reconcile([[0, 0]], [["x", 0]])
    assert "non_numeric_state" in non_numeric.broken_preconditions

    ok = ril.reconcile([[0, 0]], [[0, 0]])
    assert ok.diverged is False
    assert ok.recommendation == "continue"


def test_freshness_rejects_future_timestamp():
    future = StateFreshnessContract(
        subject_id="x", observed_at_s=105.0, max_age_ms=50.0, future_tolerance_s=1.0,
    ).verify(now_s=100.0)
    assert future.fresh is False
    assert future.reason == "future_timestamp"
    assert future.age_ms is None

    skewed = StateFreshnessContract(
        subject_id="x", observed_at_s=100.5, max_age_ms=50.0, future_tolerance_s=1.0,
    ).verify(now_s=100.0)
    assert skewed.fresh is True  # within the clock-skew tolerance

    bad_tolerance = StateFreshnessContract(
        subject_id="x", observed_at_s=100.0, future_tolerance_s=float("nan"),
    ).verify(now_s=100.0)
    assert bad_tolerance.reason == "invalid_future_tolerance"


def test_unitree_freshness_contract_rejects_future_lowstate():
    bridge = SafeUnitreeLowLevelBridge("go2")
    bridge.last_lowstate_s = 200.0
    verdict = bridge.freshness_contract().verify(now_s=100.0)
    assert verdict.fresh is False
    assert verdict.reason == "future_timestamp"
