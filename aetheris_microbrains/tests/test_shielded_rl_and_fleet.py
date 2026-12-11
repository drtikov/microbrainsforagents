"""Tests for shielded policy improvement and fleet coordination."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aetheris_microbrains.core.shielded_rl import (
    DiscreteShield,
    ShieldedPolicyImprovement,
    TabularSoftmaxPolicy,
)
from aetheris_microbrains.hosts.fleet_coordinator import (
    DelayedNeighborBuffer,
    DistributedCBFFilter,
    FleetCoordinator,
    FleetPlan,
    FleetRobot,
    unit_vector_error_bound,
)
from aetheris_microbrains.hosts.rmf_fleet_adapter import Delay, FleetTask


class Corridor:
    """States 0..4; stepping 1 -> 0 hits a hazard, reaching 4 is the goal."""

    def __init__(self) -> None:
        self.s = 1

    def reset(self) -> int:
        self.s = 1
        return self.s

    def step(self, action: int):
        nxt = max(0, min(4, self.s + (int(action) - 1)))
        danger = nxt == 0
        reward = -1.0 if danger else (1.0 if nxt == 4 else -0.01)
        done = danger or nxt == 4
        self.s = nxt
        return nxt, reward, done


def test_shield_rewrites_unsafe_actions():
    shield = DiscreteShield(lambda s, a: not (s == 1 and a == 0), fallback_fn=lambda s: 1, candidates=(0, 1, 2))
    unsafe = shield.filter(1, 0)
    assert unsafe.intervened is True
    assert shield.allowed(1, unsafe.action)
    safe = shield.filter(0, 0)
    assert safe.intervened is False
    with pytest.raises(RuntimeError):
        DiscreteShield(lambda s, a: False).filter(0, 0)
    with pytest.raises(RuntimeError):
        DiscreteShield(lambda s, a: 1 / 0).filter(0, 0)


def test_shielded_training_never_executes_unsafe_and_improves():
    env = Corridor()
    policy = TabularSoftmaxPolicy(n_states=5, n_actions=3, lr=0.2, seed=0)
    shield = DiscreteShield(lambda s, a: not (s == 1 and a == 0), fallback_fn=lambda s: 1, candidates=(0, 1, 2))
    trainer = ShieldedPolicyImprovement(policy, shield, intervention_penalty=0.05)
    report = trainer.train(env, episodes=300, horizon=10)
    summary = report.summary()
    assert report.unsafe_actions_executed == 0
    assert summary["final_mean_reward"] > summary["initial_mean_reward"]
    assert np.mean(report.interventions[-100:]) <= np.mean(report.interventions[:100])


def test_policy_update_increases_greedy_action_probability():
    policy = TabularSoftmaxPolicy(n_states=2, n_actions=2, lr=0.5, seed=0)
    before = policy.probs(0)[1]
    for _ in range(10):
        policy.update(0, 1, advantage=1.0)
    assert policy.probs(0)[1] > before
    assert policy.greedy(0) == 1


def test_delayed_neighbor_buffer_returns_oldest_snapshot():
    buf = DelayedNeighborBuffer(delay_steps=2)
    buf.push({"r": (0.0, 0.0)})
    buf.push({"r": (1.0, 0.0)})
    buf.push({"r": (2.0, 0.0)})
    assert buf.latest() == {"r": (0.0, 0.0)}
    assert DelayedNeighborBuffer(0).latest() == {}
    with pytest.raises(ValueError):
        DelayedNeighborBuffer(-1)


def test_fleet_plan_combines_assignment_routes_and_conflicts():
    robots = [
        FleetRobot("a", (0.0, 0.0), priority=5, capabilities={"lift"}),
        FleetRobot("b", (1.0, 0.0), priority=1),
    ]
    coord = FleetCoordinator(robots, delay_steps=0)
    tasks = [FleetTask("t1", (0.5, 0.0), (1.5, 0.0), required_capabilities={"lift"}, deadline_s=100.0)]
    plan = coord.plan(tasks, topics=["/a/cmd_vel"])
    assert plan.assignments == {"t1": "a"}
    assert plan.routes and plan.routes[0].keyexpr == "fleet/a/cmd_vel"
    assert isinstance(plan.to_dict()["conflicts"], list)


def test_fleet_second_order_cbf_satisfies_hocbf_condition():
    # h = d - d_min with acceleration input: verify psi2 >= 0 on the returned u.
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.6, 0.0))],
        min_separation=0.5,
        clock=lambda: 0.0,
    )
    out = coord.control(
        "a", [0.0, 0.0], velocity=[0.5, 0.0],
        neighbor_velocities={"b": (0.0, 0.0)}, neighbor_accelerations={"b": (0.0, 0.0)},
    )
    # h > 0 but psi1 = hdot + k1 h < 0: the invariant is already violated, so
    # this must NOT be reported as cbf_safe even though the projection works.
    assert out.status == "invariant_violated"
    assert out.verified_safe is False
    # The default policy stops: the emitted command is braking, not the CBF push.
    assert out.stop_mode == "brake"
    assert out.u[0] < 0.0
    cbf = out.cbf
    assert cbf is not None and cbf.relative_degree == 2
    assert cbf.u_safe[0] == pytest.approx(-0.9, abs=1e-6)
    assert cbf.u_safe[1] == pytest.approx(0.0, abs=1e-6)
    # psi2 = hddot + k1 hdot + k2 psi1 must be satisfied by the projected u.
    hddot = -cbf.u_safe[0] + (0.5**2 - cbf.min_hdot**2) / 0.6
    psi2 = hddot + 1.0 * cbf.min_hdot + 1.0 * cbf.min_psi1
    assert psi2 >= -1e-6
    assert cbf.min_barrier == pytest.approx(0.1)
    assert cbf.min_hdot == pytest.approx(-0.5)

    # With the invariant intact (neighbour far away) the same filter certifies.
    healthy = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (2.0, 0.0))],
        min_separation=0.5, clock=lambda: 0.0,
    ).control(
        "a", [0.0, 0.0], velocity=[0.5, 0.0],
        neighbor_velocities={"b": (0.0, 0.0)}, neighbor_accelerations={"b": (0.0, 0.0)},
    )
    assert healthy.status == "cbf_safe"
    assert healthy.verified_safe is True and healthy.invariant_ok is True


def test_fleet_cbf_infeasible_returns_stop_not_unverified_action():
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (-0.1, 0.0)), FleetRobot("c", (0.1, 0.0))],
        min_separation=0.5,
    )
    out = coord.control("a", [0.0, 0.0], neighbor_velocities={"b": (0.0, 0.0), "c": (0.0, 0.0)})
    assert out.verified_safe is False
    assert out.status == "cbf_infeasible_stop"
    assert out.cbf is not None and out.cbf.reason == "cbf_infeasible"
    assert out.stop_mode in ("brake", "zero_velocity_confirmed", "validated_stop")


def test_fleet_non_finite_inputs_never_verify():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.5, 0.0))])
    res = coord.cbf.filter("a", (float("nan"), 0.0), (0.0, 0.0), {"b": ((0.5, 0.0), (0.0, 0.0))}, [0.0, 0.0])
    assert res.verified_safe is False
    assert res.reason == "non_finite_input"
    out = coord.control(
        "a", [0.0, 0.0], velocity=[float("nan"), 0.0],
        neighbor_velocities={"b": (0.0, 0.0)},
    )
    assert out.verified_safe is False
    assert out.stop_mode == "hardware_stop_required"


def test_fleet_heuristic_vs_cbf_are_separate():
    heuristic_coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.5, 0.0))],
        min_separation=1.0,
    )
    heuristic = heuristic_coord.heuristic_control("a", [0.0, 0.0], gain=2.0)
    assert heuristic[0] < 0.0

    # The heuristic documents no guarantee; the CBF path returns a verified
    # result when the second-order constraint set is feasible.
    cbf_coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (1.5, 0.0))],
        min_separation=1.0,
    )
    out = cbf_coord.control("a", [0.0, 0.0], neighbor_velocities={"b": (0.0, 0.0)})
    assert out.verified_safe is True and out.invariant_ok is True
    with pytest.raises(KeyError):
        cbf_coord.control("unknown", [0.0, 0.0])


def test_fleet_certify_reports_invariant_status():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (5.0, 0.0))], min_separation=0.5)
    report = coord.certify("a", neighbor_velocities={"b": (0.0, 0.0)})
    assert report["invariant_ok"] is True
    assert report["min_barrier"] == pytest.approx(4.5)
    assert report["relative_degree"] == 2

    close = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.1, 0.0))],
        min_separation=0.5, clock=lambda: 0.0,
    )
    report = close.certify(
        "a", neighbor_velocities={"b": (0.0, 0.0)}, neighbor_accelerations={"b": (0.0, 0.0)},
    )
    assert report["min_barrier"] == pytest.approx(-0.4)
    assert report["invariant_ok"] is False
    assert report["reason"] == "invariant_violated"


def test_fleet_plan_delays_brake_instead_of_zero_acceleration():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0))], brake_dt=0.05)
    coord.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    held = coord.control("a", [1.0, 0.0], velocity=[1.0, 0.0])
    assert held.status == "conflict_delay_stop"
    assert held.verified_safe is False
    assert held.stop_mode == "brake"
    assert held.u[0] < 0.0
    new_speed = 1.0 + held.u[0] * 0.05
    assert new_speed < 1.0
    resumed = coord.control("a", [1.0, 0.0])
    assert resumed.status == "cbf_safe"
    assert resumed.u == [1.0, 0.0]


def test_platform_stop_accepted_is_distinct_from_validated_stop():
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0))],
        stop_fn=lambda v: [0.25, 0.0],
    )
    coord.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    out = coord.control("a", [1.0, 0.0], velocity=[1.0, 0.0])
    # Contract check only: this does not prove the action physically stops the robot.
    assert out.stop_mode == "platform_stop_accepted"
    assert out.u == [0.25, 0.0]

    validated = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0))],
        stop_fn=lambda v: [0.25, 0.0],
        stop_validated=True,
    )
    validated.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    assert validated.control("a", [1.0, 0.0], velocity=[1.0, 0.0]).stop_mode == "validated_stop"


def test_brake_only_claims_when_it_opposes_velocity():
    # No negative authority on X: cannot brake a +X motion.
    no_brake = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0))], u_min=(0.0, -2.0), u_max=(2.0, 2.0),
    )
    no_brake.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    out = no_brake.control("a", [0.0, 0.0], velocity=[1.0, 0.0])
    assert out.stop_mode == "hardware_stop_required"
    assert out.u == [0.0, 0.0]

    # Positive-only X authority is even worse: a naive clip would accelerate.
    positive_only = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0))], u_min=(1.0, -2.0), u_max=(2.0, 2.0),
    )
    positive_only.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    out2 = positive_only.control("a", [0.0, 0.0], velocity=[1.0, 0.0])
    assert out2.stop_mode == "hardware_stop_required"
    assert out2.u[0] <= 0.0

    # Asymmetric bounds still allow braking when the opposing extremum exists.
    asymmetric = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0))], u_min=(-1.0, -1.0), u_max=(0.5, 0.5),
    )
    asymmetric.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    braked = asymmetric.control("a", [0.0, 0.0], velocity=[1.0, 0.0])
    assert braked.stop_mode == "brake"
    assert braked.u[0] == pytest.approx(-1.0)
    assert braked.u[0] * 1.0 < 0.0


def test_fleet_malformed_neighbor_data_fails_closed():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (1.5, 0.0))])
    for bad in (None, (1.0,), ("x", 0.0), (float("nan"), 0.0)):
        out = coord.control("a", [0.0, 0.0], neighbor_velocities={"b": bad})
        assert out.status == "incomplete_neighbor_state"
        assert out.verified_safe is False
    out = coord.control("a", [0.0, 0.0], neighbor_velocities={"b": (0.0, 0.0)},
                        neighbor_accelerations={"b": (None, 0.0)})
    assert out.status == "incomplete_neighbor_state"

    # A timestamp in the future is clock skew, not a fresh measurement.
    future = coord.control("a", [0.0, 0.0], neighbor_velocities={"b": (0.0, 0.0)}, now_s=-1.0)
    assert future.status == "incomplete_neighbor_state"


def test_fleet_self_uncertainty_enters_the_invariant():
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (5.0, 0.0))],
        min_separation=0.5, clock=lambda: 0.0,
    )
    clean = coord.certify("a", neighbor_velocities={"b": (0.0, 0.0)})
    assert clean["invariant_ok"] is True
    uncertain = coord.certify(
        "a", neighbor_velocities={"b": (0.0, 0.0)}, self_position_uncertainty_m=100.0,
    )
    assert uncertain["invariant_ok"] is False


def test_unit_vector_error_bound_is_sound_and_monotone():
    assert unit_vector_error_bound(1.0, 0.0) == 0.0
    assert unit_vector_error_bound(1.0, 1.0) == 2.0
    assert unit_vector_error_bound(1.0, 2.0) == 2.0
    assert unit_vector_error_bound(1.0, 0.1) <= unit_vector_error_bound(1.0, 0.2)
    assert unit_vector_error_bound(2.0, 0.2) <= unit_vector_error_bound(1.0, 0.2)

    rng = np.random.default_rng(0)
    for _ in range(500):
        d = float(rng.uniform(0.2, 2.0))
        e = float(rng.uniform(0.0, 0.9 * d))
        delta = rng.uniform(-e, e, size=2)
        if np.linalg.norm(delta) > e:
            continue
        r_true = np.array([d, 0.0]) + delta
        if np.linalg.norm(r_true) < 1e-12:
            continue
        r_nom_hat = np.array([1.0, 0.0])
        r_true_hat = r_true / np.linalg.norm(r_true)
        chord = float(np.linalg.norm(r_true_hat - r_nom_hat))
        assert chord <= unit_vector_error_bound(d, e) + 1e-12


def test_fleet_parameter_validation():
    with pytest.raises(ValueError):
        DistributedCBFFilter(min_separation=-1.0)
    with pytest.raises(ValueError):
        DistributedCBFFilter(k1=0.0)
    with pytest.raises(ValueError):
        DistributedCBFFilter(k2=float("nan"))
    with pytest.raises(ValueError):
        DistributedCBFFilter(u_min=(1.0, -2.0), u_max=(0.0, 2.0))
    with pytest.raises(ValueError):
        DistributedCBFFilter(neighbor_accel_bound=float("nan"))
    with pytest.raises(ValueError):
        FleetCoordinator([FleetRobot("a", (0.0, 0.0))], brake_dt=0.0)
    with pytest.raises(ValueError):
        FleetCoordinator([FleetRobot("a", (0.0, 0.0))], brake_dt=float("inf"))


def test_fleet_missing_neighbor_velocity_fails_closed():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (1.5, 0.0))], min_separation=1.0)
    missing = coord.control("a", [0.0, 0.0])
    assert missing.status == "incomplete_neighbor_state"
    assert missing.verified_safe is False
    assert missing.stop_mode in ("zero_velocity_confirmed", "brake")
    # Explicit opt-in is the only way unmeasured neighbours are treated as still.
    assumed = coord.control("a", [0.0, 0.0], assume_zero_neighbor_velocity=True)
    assert assumed.status in ("cbf_safe", "invariant_violated", "cbf_infeasible_stop")


def test_fleet_stale_neighbor_state_fails_closed():
    now = {"t": 0.0}
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (2.0, 0.0))],
        min_separation=0.5, clock=lambda: now["t"],
    )
    now["t"] = 10.0
    out = coord.control("a", [0.0, 0.0], neighbor_velocities={"b": (0.0, 0.0)})
    assert out.status == "stale_neighbor_state"
    assert out.verified_safe is False
    cert = coord.certify("a", neighbor_velocities={"b": (0.0, 0.0)})
    assert cert["reason"] == "stale_neighbor_state"


def test_fleet_stop_hook_failures_are_contained():
    def boom(v):
        raise RuntimeError("hook down")

    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0))], stop_fn=boom)
    coord.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    out = coord.control("a", [1.0, 0.0], velocity=[1.0, 0.0])
    assert out.stop_mode == "stop_hook_error_brake"
    assert out.u[0] < 0.0

    coord_bad = FleetCoordinator([FleetRobot("a", (0.0, 0.0))], stop_fn=lambda v: [float("nan"), 0.0])
    coord_bad.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    assert coord_bad.control("a", [1.0, 0.0], velocity=[1.0, 0.0]).stop_mode == "stop_hook_invalid_brake"

    coord_clip = FleetCoordinator([FleetRobot("a", (0.0, 0.0))], stop_fn=lambda v: [99.0, 0.0])
    coord_clip.apply_plan(FleetPlan(delays=[Delay("a", 1, "yield")]))
    clipped = coord_clip.control("a", [1.0, 0.0], velocity=[1.0, 0.0])
    # An out-of-box stop command is not silently clipped into a "stop": fall
    # back to provable braking instead.
    assert clipped.stop_mode == "stop_hook_out_of_box_brake"
    assert clipped.u[0] < 0.0


def test_fleet_invariant_violation_is_not_reported_safe():
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.1, 0.0))],
        min_separation=0.5,
    )
    out = coord.control(
        "a", [0.0, 0.0],
        neighbor_velocities={"b": (0.0, 0.0)}, neighbor_accelerations={"b": (0.0, 0.0)},
    )
    assert out.status == "invariant_violated"
    assert out.verified_safe is False

    projected = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.1, 0.0))],
        min_separation=0.5, invariant_violation_policy="project",
    ).control(
        "a", [0.0, 0.0],
        neighbor_velocities={"b": (0.0, 0.0)}, neighbor_accelerations={"b": (0.0, 0.0)},
    )
    assert projected.status == "invariant_violated"
    assert projected.stop_mode == "cbf_pushback"
    assert projected.u[0] < 0.0

    with pytest.raises(ValueError):
        FleetCoordinator([FleetRobot("a", (0.0, 0.0))], invariant_violation_policy="ignore")
    with pytest.raises(ValueError):
        FleetCoordinator([FleetRobot("a", (0.0, 0.0))], max_neighbor_age_s=0.0)


def test_local_conformal_quantile_and_consensus():
    from aetheris_microbrains.hosts.fleet_coordinator import (
        ConsensusConformal,
        LocalConformalState,
        conformal_quantile,
    )

    assert conformal_quantile([], 0.1) == math.inf
    assert conformal_quantile([1.0, 2.0, 3.0], 0.1) == 3.0
    assert conformal_quantile(list(range(1, 10)), 0.1) == 9.0  # rank = ceil(10 * 0.9) = 9
    with pytest.raises(ValueError):
        conformal_quantile([1.0], 0.0)

    a = LocalConformalState("a")
    b = LocalConformalState("b")
    for score in (0.1, 0.2, 0.3):
        a.add(score)
    for score in (0.5, 0.6):
        b.add(score)
    assert a.local_quantile() == 0.3
    assert a.add(float("nan")) == math.inf  # fail closed
    report = ConsensusConformal(alpha=0.1).consensus({"a": a, "b": b})
    assert report["converged"] is True
    assert report["n_scores"] == 6
    assert report["conservative_by_robot"]["a"] >= report["per_robot_local"]["a"]
    assert report["conservative_by_robot"]["b"] >= report["per_robot_local"]["b"]
    with pytest.raises(ValueError):
        ConsensusConformal(alpha=0.1).consensus({})
    with pytest.raises(ValueError):
        ConsensusConformal(alpha=0.2).consensus({"a": a})


def test_fleet_conformal_exchange_and_gating():
    from aetheris_microbrains.hosts.fleet_coordinator import FleetCoordinator, FleetRobot

    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (5.0, 0.0))], conformal_alpha=0.1,
    )
    for score in (0.1, 0.2, 0.3, 0.4):
        coord.observe_nonconformity("a", score)
    for score in (0.1, 0.2, 0.3):
        coord.observe_nonconformity("b", score)
    report = coord.conformal_consensus()
    limit = report["conservative_by_robot"]["a"]
    assert coord.conformal_allows("a", limit) is True
    assert coord.conformal_allows("a", limit + 1.0) is False
    assert coord.conformal_allows("a", float("nan")) is False
    with pytest.raises(KeyError):
        coord.observe_nonconformity("ghost", 1.0)

    cert = coord.certify("a", neighbor_velocities={"b": (0.0, 0.0)})
    assert "conformal" in cert


def test_fleet_delay_buffer_tracks_age():
    buf = DelayedNeighborBuffer(delay_steps=2)
    buf.push({"r": (0.0, 0.0)}, now_s=10.0)
    buf.push({"r": (1.0, 0.0)}, now_s=11.0)
    buf.push({"r": (2.0, 0.0)}, now_s=12.0)
    ts, snap = buf.latest_entry()
    assert ts == 10.0 and snap == {"r": (0.0, 0.0)}
    assert buf.age_s(now_s=13.0) == pytest.approx(3.0)
    assert buf.age_s(now_s=9.0) == 0.0


def test_fleet_step_updates_positions_and_rejects_unknown():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0))])
    coord.step({"a": (0.3, 0.4)})
    assert coord.robots["a"].position == (0.3, 0.4)
    with pytest.raises(KeyError):
        coord.step({"ghost": (0.0, 0.0)})
