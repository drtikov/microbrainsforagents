"""Shielded policy improvement: a safety gate as a training signal.

The shield sits between the policy and the environment: it rewrites unsafe
proposed actions to a safe fallback and records the intervention.  Policy
updates are performed on the *executed* (safe) action with a return-based
advantage, so the policy learns what the shield approves while the environment
never sees an unsafe action.  Intervention rate is tracked as a learning
signal: a well-trained policy needs the shield less often.

This is a small, deterministic tabular reference (softmax policy + discrete
shield) meant to make the training loop testable; the same interface can wrap
larger policy optimizers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class ShieldDecision:
    action: int
    proposed: int
    intervened: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "proposed": self.proposed, "intervened": self.intervened, "reason": self.reason}


class DiscreteShield:
    """Rewrite unsafe discrete actions to a safe fallback."""

    def __init__(
        self,
        allowed_fn: Callable[[int, int], bool],
        *,
        fallback_fn: Optional[Callable[[int], int]] = None,
        candidates: Optional[Sequence[int]] = None,
    ):
        self.allowed_fn = allowed_fn
        self.fallback_fn = fallback_fn
        self.candidates = None if candidates is None else tuple(int(c) for c in candidates)

    def allowed(self, state: int, action: int) -> bool:
        try:
            return bool(self.allowed_fn(int(state), int(action)))
        except Exception:  # noqa: BLE001 - a crashing predicate is not an approval
            return False

    def _fallback(self, state: int, proposed: int) -> int:
        if self.fallback_fn is not None:
            fallback = int(self.fallback_fn(state))
            if self.allowed(state, fallback):
                return fallback
        for cand in self.candidates or ():
            if self.allowed(state, cand):
                return cand
        raise RuntimeError(f"shield has no safe action for state {state} (proposed {proposed})")

    def filter(self, state: int, proposed: int) -> ShieldDecision:
        if self.allowed(state, proposed):
            return ShieldDecision(proposed, proposed, False)
        return ShieldDecision(self._fallback(state, proposed), proposed, True, "unsafe_action_rewritten")


class TabularSoftmaxPolicy:
    """Softmax policy over (state, action) with REINFORCE-style updates."""

    def __init__(self, n_states: int, n_actions: int, *, lr: float = 0.2, seed: int = 0):
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be positive")
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.lr = float(lr)
        self.theta = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def probs(self, state: int) -> np.ndarray:
        logits = self.theta[int(state)]
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / exp.sum()

    def sample(self, state: int) -> int:
        return int(self.rng.choice(self.n_actions, p=self.probs(state)))

    def greedy(self, state: int) -> int:
        return int(np.argmax(self.theta[int(state)]))

    def update(self, state: int, action: int, advantage: float) -> None:
        grad = -self.probs(state)
        grad[int(action)] += 1.0
        self.theta[int(state)] += self.lr * float(advantage) * grad


@dataclass(frozen=True)
class Transition:
    state: int
    proposed: int
    executed: int
    reward: float
    intervened: bool


@dataclass
class Episode:
    transitions: List[Transition] = field(default_factory=list)
    total_reward: float = 0.0
    interventions: int = 0
    unsafe_executed: int = 0


@dataclass
class TrainingReport:
    episode_rewards: List[float] = field(default_factory=list)
    interventions: List[int] = field(default_factory=list)
    unsafe_actions_executed: int = 0

    def summary(self) -> Dict[str, Any]:
        n = len(self.episode_rewards)
        if n == 0:
            return {"episodes": 0, "mean_reward": 0.0, "final_mean_reward": 0.0, "mean_interventions": 0.0}
        split = max(1, n // 4)
        return {
            "episodes": n,
            "mean_reward": round(float(np.mean(self.episode_rewards)), 4),
            "final_mean_reward": round(float(np.mean(self.episode_rewards[-split:])), 4),
            "initial_mean_reward": round(float(np.mean(self.episode_rewards[:split])), 4),
            "mean_interventions": round(float(np.mean(self.interventions)), 4),
            "unsafe_actions_executed": int(self.unsafe_actions_executed),
        }


class ShieldedPolicyImprovement:
    """Collect shield-gated episodes and update the policy on executed actions."""

    def __init__(
        self,
        policy: TabularSoftmaxPolicy,
        shield: DiscreteShield,
        *,
        intervention_penalty: float = 0.05,
        gamma: float = 0.99,
    ):
        self.policy = policy
        self.shield = shield
        self.intervention_penalty = float(intervention_penalty)
        self.gamma = float(gamma)

    def run_episode(self, env: Any, *, horizon: int = 50) -> Episode:
        state = int(env.reset())
        episode = Episode()
        discount = 1.0
        for _ in range(int(horizon)):
            proposed = self.policy.sample(state)
            decision = self.shield.filter(state, proposed)
            next_state, reward, done = env.step(decision.action)
            shaped = float(reward) - (self.intervention_penalty if decision.intervened else 0.0) * discount
            episode.transitions.append(
                Transition(state, proposed, decision.action, shaped, decision.intervened)
            )
            episode.total_reward += shaped
            episode.interventions += int(decision.intervened)
            if not self.shield.allowed(state, decision.action):
                episode.unsafe_executed += 1
            discount *= self.gamma
            state = int(next_state)
            if done:
                break
        return episode

    def learn_from_episode(self, episode: Episode) -> None:
        returns = 0.0
        for tr in reversed(episode.transitions):
            returns = tr.reward + self.gamma * returns
            self.policy.update(tr.state, tr.executed, returns)

    def train(self, env: Any, *, episodes: int = 100, horizon: int = 50) -> TrainingReport:
        report = TrainingReport()
        for _ in range(int(episodes)):
            ep = self.run_episode(env, horizon=horizon)
            self.learn_from_episode(ep)
            report.episode_rewards.append(ep.total_reward)
            report.interventions.append(ep.interventions)
            report.unsafe_actions_executed += ep.unsafe_executed
        return report
