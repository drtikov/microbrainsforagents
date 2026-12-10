"""Input-validation edge cases for RIL review/reconcile and state freshness."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.meta_compute_router import MetaComputeRouter
from aetheris_microbrains.core.robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    select_compute_tier,
)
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


def test_invalid_novelty_escalates_with_meta_router():
    ril = RoboticsIntelligenceLayer({"limit": lambda step: 1.0}, max_state_age_ms=50, meta_router=MetaComputeRouter())
    for bad in (float("nan"), float("inf"), -0.1, 1.5, "high", None):
        verdict = ril.review(
            [{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, novelty=bad, now_s=100.0,
        )
        assert verdict.admitted is False, bad
        assert verdict.action == "escalate", bad
        assert "invalid_novelty" in verdict.reason, bad

    without_router = _ril()
    assert without_router.review(
        [{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, novelty=float("nan"), now_s=100.0,
    ).admitted is False


def test_select_compute_tier_normalizes_before_comparing():
    # Numeric strings pass validation and must not raise in a later comparison.
    assert select_compute_tier(novelty="0.1", confidence="0.9") == "local"
    assert select_compute_tier(novelty="0.9", confidence="0.9") == "vla"
    assert select_compute_tier(novelty=float("nan"), confidence=0.9) == "escalate"
    assert select_compute_tier(novelty=0.1, confidence=None) == "escalate"


def test_constructor_rejects_invalid_thresholds():
    for kwargs in (
        {"min_confidence": float("nan")},
        {"min_confidence": 1.5},
        {"max_state_age_ms": float("nan")},
        {"max_state_age_ms": 0.0},
        {"divergence_tolerance": float("inf")},
        {"divergence_tolerance": -0.1},
    ):
        with pytest.raises(ValueError):
            RoboticsIntelligenceLayer(**kwargs)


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

    # Malformed top-level structures must yield a structural safe_stop, not raise.
    scalar_steps = ril.reconcile([0, 1], [[0], [1]])
    assert "invalid_trajectory_structure" in scalar_steps.broken_preconditions
    assert scalar_steps.recommendation == "safe_stop"
    not_iterable = ril.reconcile(None, [[0]])
    assert "invalid_trajectory_structure" in not_iterable.broken_preconditions
    mixed = ril.reconcile([[0], 5], [[0], [5]])
    assert "invalid_trajectory_structure" in mixed.broken_preconditions


def test_rejected_plan_never_reports_a_compute_tier():
    ril = _ril()
    verdict = ril.review(
        [{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, novelty=float("nan"), now_s=100.0,
    )
    assert verdict.admitted is False
    assert verdict.action == "escalate"
    assert verdict.tier == "escalate"

    routed = RoboticsIntelligenceLayer(meta_router=MetaComputeRouter())
    verdict = routed.review(
        [{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, novelty=float("nan"), now_s=100.0,
    )
    assert verdict.admitted is False
    assert verdict.tier == "escalate"

    violating = RoboticsIntelligenceLayer({"always_fail": lambda step: -1.0})
    verdict = violating.review(
        [{"q": [0.0]}], state_observed_at_s=100.0, confidence=0.9, novelty=0.1, now_s=100.0,
    )
    assert verdict.admitted is False
    assert verdict.tier == "escalate"


def test_reconcile_rejects_string_and_mapping_states():
    ril = _ril()
    for bad in ("ab", {"x": 1}):
        rep = ril.reconcile([bad], [[0.0]])
        assert "invalid_trajectory_structure" in rep.broken_preconditions
    top_level_string = ril.reconcile("01", [[0], [1]])
    assert "invalid_trajectory_structure" in top_level_string.broken_preconditions


def test_overflowing_numbers_are_invalid_not_crashing():
    huge = 10**400
    ril = _ril()
    verdict = ril.review(
        [{"q": [0.0]}], state_observed_at_s=100.0, confidence=huge, now_s=100.0,
    )
    assert verdict.admitted is False
    assert "invalid_confidence" in verdict.reason
    assert select_compute_tier(novelty=huge, confidence=0.9) == "escalate"
    rep = ril.reconcile([[huge]], [[0.0]])
    assert rep.diverged is True
    assert "non_numeric_state" in rep.broken_preconditions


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

    for bad_max_age in (float("nan"), float("inf"), -1.0):
        verdict = StateFreshnessContract(
            subject_id="x", observed_at_s=100.0, max_age_ms=bad_max_age,
        ).verify(now_s=100.0)
        assert verdict.fresh is False
        assert verdict.reason == "invalid_max_age_ms"


def test_unitree_freshness_contract_rejects_future_lowstate():
    bridge = SafeUnitreeLowLevelBridge("go2")
    bridge.last_lowstate_s = 200.0
    verdict = bridge.freshness_contract().verify(now_s=100.0)
    assert verdict.fresh is False
    assert verdict.reason == "future_timestamp"
