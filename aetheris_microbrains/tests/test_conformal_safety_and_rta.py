"""Tests for adaptive conformal safety primitives and the RTA architecture."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.conformal_safety import (
    AdaptiveConformalSafetyFilter,
    AdaptiveConformalThreshold,
    BettingEProcess,
    ConformalPerceptionCalibrator,
    ConformalRiskController,
    CostAwareDeferralGate,
    DeferralCosts,
    KSWindowMonitor,
    PageHinkleyDriftDetector,
    TrustedInferenceRegion,
    binomial_upper_failure_bound,
)
from aetheris_microbrains.core.runtime_assurance import (
    InputManager,
    MonitorResult,
    RecoveryFunction,
    RuntimeAssuranceArchitecture,
    SafetyMonitor,
)


# ---------------------------------------------------------------------------
# Adaptive conformal inference
# ---------------------------------------------------------------------------

def test_aci_threshold_widens_on_misses_and_shrinks_on_coverage():
    aci = AdaptiveConformalThreshold(alpha=0.1, gamma=0.05, q=0.5)
    for _ in range(20):
        aci.update(1.0)  # misses (error > q)
    assert aci.q > 0.5
    high = aci.q
    for _ in range(100):
        aci.update(0.0)  # covered
    assert aci.q < high
    assert aci.q >= 0.0
    assert aci.empirical_coverage is not None
    with pytest.raises(ValueError):
        AdaptiveConformalThreshold(alpha=1.5)
    with pytest.raises(ValueError):
        AdaptiveConformalThreshold(gamma=float("nan"))
    with pytest.raises(ValueError):
        AdaptiveConformalThreshold(q=float("inf"))
    with pytest.raises(ValueError):
        AdaptiveConformalThreshold(window=0)


def test_aci_non_finite_error_is_a_miss():
    aci = AdaptiveConformalThreshold(alpha=0.1, gamma=0.1, q=0.2)
    before = aci.q
    aci.update(float("nan"))
    assert aci.q > before


def test_conformal_switch_decisions():
    filt = AdaptiveConformalSafetyFilter(AdaptiveConformalThreshold(alpha=0.1, gamma=0.1, q=0.5))
    assert filt.decide(0.9, 1.0).action == "nominal"
    assert filt.decide(0.1, 0.2).action == "safe"
    ambiguous = filt.decide(0.4, 0.6)
    assert ambiguous.action == "safe"
    assert ambiguous.reason == "ambiguous_switch_to_safe"
    assert filt.decide(0.4, 0.6, safe_action_available=False).action == "human"
    assert filt.decide(float("nan"), 0.5).action == "safe"


def test_trusted_inference_region_calibration_and_certification():
    region = TrustedInferenceRegion(alpha=0.1)
    threshold = region.calibrate([float(i) for i in range(100)])
    assert threshold == 10.0
    assert region.is_trusted(50.0) is True
    assert region.is_trusted(5.0) is False

    cert = region.certify([1.0] * 100, [True] * 100, confidence=0.95)
    assert cert["failures"] == 0
    assert 0.02 < cert["failure_rate_upper_bound"] < 0.04
    bad = region.certify([-1.0] * 50, [True] * 50)
    assert bad["failure_rate_upper_bound"] == 1.0
    non_finite = region.certify([float("nan")] * 10, [True] * 10)
    assert non_finite["failures"] == 10
    assert non_finite["non_finite_samples"] == 10
    assert non_finite["failure_rate_upper_bound"] == 1.0
    with pytest.raises(ValueError):
        region.certify([1.0], [True, False])
    with pytest.raises(RuntimeError):
        TrustedInferenceRegion().is_trusted(1.0)


def test_cost_aware_deferral():
    gate = CostAwareDeferralGate(alpha=0.1)
    assert gate.decide(0.001).action == "allow"
    assert gate.decide(0.99).action == "deny"
    middle = gate.decide(0.2)
    assert middle.action in ("ask", "deny", "allow")
    assert middle.alternatives["ask"] == gate.costs.ask

    # Costs change the decision: when allowing an unsafe action is cheap,
    # a moderate risk is allowed.
    cheap_allow = CostAwareDeferralGate(costs=DeferralCosts(allow_unsafe=1.0, deny_safe=100.0, ask=5.0))
    assert cheap_allow.decide(0.5).action == "allow"

    # A singleton conformal set is authoritative.
    assert gate.decide(0.99, prediction_set=["safe"]).action == "allow"
    assert gate.decide(0.01, prediction_set=["unsafe"]).action == "deny"

    # Invalid guarantee defers instead of allowing.
    assert gate.decide(0.01, conformal_valid=False).action == "ask"

    for bad in (float("nan"), float("inf"), -0.1, 1.5, None):
        with pytest.raises(ValueError):
            gate.decide(bad)
    with pytest.raises(ValueError):
        DeferralCosts(ask=float("nan"))
    with pytest.raises(ValueError):
        CostAwareDeferralGate(alpha=0.0)


def test_page_hinkley_detects_mean_shift():
    ph = PageHinkleyDriftDetector(delta=0.01, threshold=2.0)
    assert not any(ph.update(0.0) for _ in range(30))
    assert any(ph.update(5.0) for _ in range(30))
    with pytest.raises(ValueError):
        PageHinkleyDriftDetector(threshold=0.0)


def test_ks_monitor_detects_distribution_shift():
    ref = [float(i) for i in range(40)]
    same = KSWindowMonitor(window=40, threshold=0.4)
    same.set_reference(ref)
    assert not any(same.update(float(i)) for i in range(40))
    shifted = KSWindowMonitor(window=40, threshold=0.4)
    shifted.set_reference(ref)
    assert any(shifted.update(100.0 + i) for i in range(40))
    with pytest.raises(ValueError):
        KSWindowMonitor(window=2)
    with pytest.raises(ValueError):
        KSWindowMonitor().set_reference([])


def test_page_hinkley_non_finite_is_scale_relative():
    ph = PageHinkleyDriftDetector(delta=0.01, threshold=1.0)
    for _ in range(20):
        ph.update(100.0)
    # A NaN on a scale of ~100 must look like a large error, not like 1.0.
    assert ph.update(float("nan")) is True


def test_ks_statistic_edge_cases():
    ks = KSWindowMonitor._ks
    # Identical samples with repeated values -> distance exactly 0.
    assert ks([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0
    assert ks([1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]) == 0.0
    # Different samples with repeats -> positive, bounded by 1.
    stat = ks([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 2.0, 3.0])
    assert 0.0 < stat <= 1.0
    # Fully separated samples.
    assert ks([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]) == 1.0
    # Different sample sizes.
    assert ks([1.0, 2.0, 3.0, 4.0], [1.0, 2.0]) == pytest.approx(0.5)
    # Empty samples: both empty = 0, one empty = maximally distant (fail-closed).
    assert ks([], []) == 0.0
    assert ks([], [1.0]) == 1.0
    assert ks([1.0], []) == 1.0


def test_ks_monitor_no_false_drift_on_repeated_identical_values():
    ref = [1.0] * 10 + [2.0] * 10
    mon = KSWindowMonitor(window=20, threshold=0.3)
    mon.set_reference(ref)
    assert not any(mon.update(v) for v in ref)

    shifted = KSWindowMonitor(window=20, threshold=0.3)
    shifted.set_reference(ref)
    assert any(shifted.update(100.0 + v) for v in ref)


def test_aci_drift_accelerates_threshold_widening():
    base = AdaptiveConformalThreshold(alpha=0.1, gamma=0.01, q=0.5)
    drifting = AdaptiveConformalThreshold(
        alpha=0.1, gamma=0.01, q=0.5,
        drift_detector=PageHinkleyDriftDetector(delta=0.01, threshold=0.5),
        drift_gamma_scale=5.0,
    )
    for _ in range(30):
        base.update(0.0)
        drifting.update(0.0)
    for _ in range(30):
        base.update(1.0)
        drifting.update(1.0)
    assert drifting.drift_events > 0
    assert drifting.q >= base.q
    with pytest.raises(ValueError):
        AdaptiveConformalThreshold(drift_gamma_scale=0.5)


def test_filter_drift_margin_and_certificate():
    filt = AdaptiveConformalSafetyFilter(
        AdaptiveConformalThreshold(
            alpha=0.1, gamma=0.05, q=0.5,
            drift_detector=PageHinkleyDriftDetector(delta=0.01, threshold=0.5),
        )
    )
    for _ in range(30):
        filt.observe(0.0)
    for _ in range(30):
        filt.observe(1.0)
    assert filt.aci.drift_events > 0
    assert filt.drift_margin_scale() < 1.0
    cert = filt.drift_stop_certificate(robot="go2")
    assert cert["event"] in ("drift_observed", "drift_induced_stop")
    assert cert["recommended_mode"] in ("tighten_margins", "validated_hold")
    assert filt.drift_induced_stop(max_events=1) is True


def test_conformal_risk_controller_calibrates():
    ctrl = ConformalRiskController(alpha=0.1, delta=0.1)
    scores = [0.1] * 90 + [0.9] * 10
    res = ctrl.calibrate(scores, [0.05, 0.5, 0.95])
    assert res["certified"] is True
    assert res["lambda"] == 0.95
    assert res["monotone_loss"] is True
    assert [c["lambda"] for c in res["curve"]] == [0.05, 0.5, 0.95]

    strict = ConformalRiskController(alpha=0.01, delta=0.1).calibrate(scores, [0.05])
    assert strict["certified"] is False
    assert strict["lambda"] is None

    general = ConformalRiskController(alpha=0.9, delta=0.2).calibrate(
        [0.0, 0.5, 1.0], [0.5], loss_fn=lambda s, lam: min(1.0, abs(s - lam)),
    )
    assert general["curve"][0]["risk_hat"] == pytest.approx(1.0 / 3.0)
    with pytest.raises(ValueError):
        ctrl.calibrate([], [0.5])
    with pytest.raises(ValueError):
        ctrl.calibrate([0.1], [])
    with pytest.raises(ValueError):
        ConformalRiskController(alpha=0.0)


def test_betting_e_process_is_anytime_valid():
    null = BettingEProcess(mu0=0.1, alpha=0.05)
    assert not any(null.update(0.1) for _ in range(100))

    shifted = BettingEProcess(mu0=0.1, alpha=0.05)
    assert any(shifted.update(1.0) for _ in range(30))
    assert shifted.wealth > 1.0

    non_finite = BettingEProcess(mu0=0.1, alpha=0.05)
    non_finite.update(float("nan"))
    assert non_finite.wealth > 1.0

    reset = BettingEProcess()
    reset.update(0.9)
    reset.reset()
    assert reset.wealth == 1.0

    with pytest.raises(ValueError):
        BettingEProcess(mu0=1.0)
    with pytest.raises(ValueError):
        BettingEProcess(alpha=0.0)
    with pytest.raises(ValueError):
        BettingEProcess(mu0=0.2, lam=10.0)


def test_binomial_upper_bound_edges():
    assert binomial_upper_failure_bound(0, 0) == 1.0
    assert binomial_upper_failure_bound(5, 5) == 1.0
    assert 0.0 < binomial_upper_failure_bound(0, 10) < 1.0


def test_perception_calibration_and_inflation():
    cal = ConformalPerceptionCalibrator(alpha=0.1)
    q = cal.calibrate([0.01 * i for i in range(100)])
    assert q > 0.0
    assert cal.inflate_distance(0.5) == pytest.approx(0.5 - q)
    assert cal.is_clear(1.0) is True
    assert cal.is_clear(q) is False
    with pytest.raises(RuntimeError):
        ConformalPerceptionCalibrator().error_bound()
    with pytest.raises(ValueError):
        cal.calibrate([])


# ---------------------------------------------------------------------------
# Runtime assurance
# ---------------------------------------------------------------------------

def _recovery() -> RecoveryFunction:
    return RecoveryFunction(
        lambda state: [0.0, 0.0],
        within_authority=lambda state, action: abs(float(action[0])) <= 1.0,
    )


def test_rta_advanced_and_recovery():
    monitor = SafetyMonitor("margin", lambda s: 1.0 - abs(float(s[0])))
    rta = RuntimeAssuranceArchitecture([monitor], _recovery())
    ok = rta.step([0.0], [0.5, 0.0])
    assert ok.mode == "advanced" and ok.switched is False
    bad = rta.step([2.0], [0.5, 0.0])
    assert bad.mode == "recovery" and bad.switched is True
    assert list(bad.action) == [0.0, 0.0]
    assert len(rta.history) == 2


def test_rta_monitor_crash_fails_closed():
    def boom(_state):
        raise RuntimeError("monitor crashed")

    rta = RuntimeAssuranceArchitecture([SafetyMonitor("boom", boom)], _recovery())
    out = rta.step([0.0], [0.5, 0.0])
    assert out.mode == "recovery"
    assert out.monitor_results[0].ok is False


def test_rta_non_finite_advanced_action_fails_closed():
    rta = RuntimeAssuranceArchitecture([SafetyMonitor("ok", lambda s: 1.0)], _recovery())
    out = rta.step([0.0], [float("nan"), 0.0])
    assert out.mode == "recovery"


def test_rta_recompute_requires_independent_validation():
    soft = SafetyMonitor("soft", lambda s: -1.0, hard=False)
    rta = RuntimeAssuranceArchitecture(
        [soft], _recovery(),
        recompute_fn=lambda state, results: [0.25, 0.0],
        recompute_validator=lambda state, candidate: candidate[0] == 0.25,
    )
    out = rta.step([0.0], [0.5, 0.0])
    assert out.mode == "recompute"
    assert list(out.action) == [0.25, 0.0]

    unvalidated = RuntimeAssuranceArchitecture(
        [soft], _recovery(), recompute_fn=lambda state, results: [0.25, 0.0],
    )
    kept = unvalidated.step([0.0], [0.5, 0.0])
    assert kept.mode == "advanced"
    assert kept.reason.endswith("kept_advanced")

    rejected = RuntimeAssuranceArchitecture(
        [soft], _recovery(),
        recompute_fn=lambda state, results: [0.25, 0.0],
        recompute_validator=lambda state, candidate: False,
    )
    out_rejected = rejected.step([0.0], [0.5, 0.0])
    assert out_rejected.mode == "advanced"
    assert any(m.name == "recompute_validator" for m in out_rejected.monitor_results)

    untrusted = RecoveryFunction(lambda s: [5.0], within_authority=lambda s, a: False)
    hold = RuntimeAssuranceArchitecture([SafetyMonitor("hard", lambda s: -1.0)], untrusted).step([0.0], [0.5])
    assert hold.mode == "hold"
    assert hold.recovery_authority_ok is False
    assert list(hold.action) == [0.0]


def test_rta_recovery_crash_or_shape_mismatch_still_yields_hold():
    def crash(_state):
        raise RuntimeError("recovery failed")

    crashed = RuntimeAssuranceArchitecture([SafetyMonitor("hard", lambda s: -1.0)], RecoveryFunction(crash))
    out = crashed.step([0.0], [0.3, 0.4])
    assert out.mode == "hold"
    assert out.recovery_authority_ok is False
    assert list(out.action) == [0.0, 0.0]
    assert "recovery_error" in out.reason
    assert out.stop_mode == "zero_hold_unvalidated"

    wrong_shape = RuntimeAssuranceArchitecture(
        [SafetyMonitor("hard", lambda s: -1.0)], RecoveryFunction(lambda s: [1.0]),
    )
    out2 = wrong_shape.step([0.0], [0.3, 0.4])
    assert out2.mode == "hold"
    assert list(out2.action) == [0.0, 0.0]


def test_rta_input_manager_rejects_bad_observations():
    im = InputManager([lambda obs: None if obs is not None else "missing_observation"])
    rta = RuntimeAssuranceArchitecture([SafetyMonitor("ok", lambda s: 1.0)], _recovery(), input_manager=im)
    out = rta.step(None, [0.1, 0.0])
    assert out.mode == "recovery"
    assert out.reason.startswith("invalid_input")
    assert isinstance(out.monitor_results, list)


def test_rta_platform_validated_hold():
    def crash(_state):
        raise RuntimeError("recovery failed")

    rta = RuntimeAssuranceArchitecture(
        [SafetyMonitor("hard", lambda s: -1.0)],
        RecoveryFunction(crash),
        hold_action=lambda state: [0.25, -0.25],
    )
    out = rta.step([0.0], [1.0, 1.0])
    assert out.mode == "hold"
    assert out.stop_mode == "validated_hold"
    assert list(out.action) == [0.25, -0.25]


def test_monitor_result_serialization():
    r = MonitorResult("m", 0.5, True)
    assert r.to_dict()["margin"] == 0.5
