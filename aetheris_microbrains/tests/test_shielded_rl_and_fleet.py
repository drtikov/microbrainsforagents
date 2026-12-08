"""Tests for shielded policy improvement and fleet coordination."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.shielded_rl import (
    DiscreteShield,
    ShieldedPolicyImprovement,
    TabularSoftmaxPolicy,
)
from aetheris_microbrains.hosts.fleet_coordinator import (
    DelayedNeighborBuffer,
    FleetCoordinator,
    FleetRobot,
)
from aetheris_microbrains.hosts.rmf_fleet_adapter import FleetTask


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


def test_fleet_control_repels_close_neighbors():
    coord = FleetCoordinator(
        [FleetRobot("a", (0.0, 0.0)), FleetRobot("b", (0.5, 0.0))],
        min_separation=1.0,
        delay_steps=0,
    )
    u = coord.control("a", [0.0, 0.0], gain=2.0)
    assert u[0] < 0.0
    assert u[1] == 0.0
    with pytest.raises(KeyError):
        coord.control("unknown", [0.0, 0.0])


def test_fleet_step_updates_positions_and_rejects_unknown():
    coord = FleetCoordinator([FleetRobot("a", (0.0, 0.0))])
    coord.step({"a": (0.3, 0.4)})
    assert coord.robots["a"].position == (0.3, 0.4)
    with pytest.raises(KeyError):
        coord.step({"ghost": (0.0, 0.0)})
