import math

from aetheris_microbrains.core.robotics_intelligence_layer import (
    RoboticsIntelligenceLayer, keep_out_sphere, select_compute_tier, speed_limit, workspace_box,
)


def _ril():
    return RoboticsIntelligenceLayer(
        {"workspace": workspace_box([0, 0, 0], [1, 1, 1]),
         "human": keep_out_sphere([0.5, 0.5, 0.5], 0.1),
         "speed": speed_limit(1.0)},
        max_state_age_ms=50.0, min_confidence=0.5,
    )


GOOD = [{"pos": [0.2, 0.2, 0.2], "vel": [0.1, 0, 0]}, {"pos": [0.8, 0.2, 0.2], "vel": [0.1, 0, 0]}]


def test_admits_good_plan_on_fresh_state():
    v = _ril().review(GOOD, state_observed_at_s=100.0, confidence=0.9, now_s=100.01)
    assert v.admitted and v.action == "admit" and v.min_slack > 0


def test_rejects_constraint_violation_with_step_index():
    bad = GOOD + [{"pos": [0.5, 0.5, 0.5], "vel": [0, 0, 0]}]
    v = _ril().review(bad, state_observed_at_s=100.0, confidence=0.9, now_s=100.0)
    assert v.action == "reject" and v.violated_step == 2 and "human" in v.violated_constraints


def test_escalates_on_stale_state_and_low_confidence():
    r = _ril()
    assert r.review(GOOD, state_observed_at_s=100.0, confidence=0.9, now_s=100.5).action == "escalate"
    assert r.review(GOOD, state_observed_at_s=100.0, confidence=0.3, now_s=100.0).action == "escalate"
    assert r.review(GOOD, state_observed_at_s=None, confidence=0.9, now_s=100.0).action == "escalate"


def test_crashing_constraint_fails_closed():
    r = _ril()
    r.add_constraint("broken", lambda s: 1 / 0)
    v = r.review(GOOD, state_observed_at_s=1.0, confidence=0.9, now_s=1.0)
    assert v.action == "reject" and "broken" in v.violated_constraints


def test_compute_tier_ladder():
    assert select_compute_tier(novelty=0.1, confidence=0.9) == "local"
    assert select_compute_tier(novelty=0.3, confidence=0.7) == "specialist"
    assert select_compute_tier(novelty=0.6, confidence=0.7) == "ensemble"
    assert select_compute_tier(novelty=0.9, confidence=0.7) == "vla"
    assert select_compute_tier(novelty=0.1, confidence=0.1) == "escalate"


def test_reconcile_finds_first_divergence_and_flight_log_chain():
    r = _ril()
    exp = [[0, 0], [0.1, 0], [0.2, 0], [0.3, 0]]
    obs = [[0, 0], [0.1, 0], [0.4, 0], [0.9, 0]]
    rep = r.reconcile(exp, obs, preconditions={"box_grasped": False, "path_clear": True})
    assert rep.diverged and rep.first_divergent_step == 2
    assert rep.broken_preconditions == ["box_grasped"] and rep.recommendation == "safe_stop"
    ok = r.reconcile(exp, exp)
    assert not ok.diverged and ok.recommendation == "continue"
    assert r.recorder.total_recorded == 2
    s = r.summary()
    assert math.isclose(s["admit_rate"], 0.0) or s["reviews"] == 0
