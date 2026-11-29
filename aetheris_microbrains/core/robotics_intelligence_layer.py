"""Robotics Intelligence Layer (RIL) — an independent pre-flight / post-flight layer
that sits between a VLA / LLM planner and an existing robot controller.

    VLA / LLM  --proposes plan-->  RIL.review()  --admit-->  robot controller
                                       |  reject / escalate -> replan or human
    robot controller --observations--> RIL.reconcile() -> divergence report

What it does (and only this):
  1. Freshness   - refuses to admit a plan built on stale state (AoI deadline,
                   reuses ``StateFreshnessContract``).
  2. Constraints - runs pluggable constraint checks (CBF slack, joint limits,
                   workspace ...) on every plan step; negative slack -> reject.
  3. Uncertainty - abstains when planner confidence is below a threshold.
  4. Compute tier- picks the cheapest sufficient tier (local / specialist /
                   ensemble / vla / escalate) so the big model is not called for
                   routine situations.
  5. Audit       - every verdict goes into a hash-chained ``FlightDataRecorder``.
  6. Reconcile   - after execution, compares expected vs observed states, finds
                   the first diverging step and which preconditions broke.

What it does NOT do: it is not a hard real-time safety system. Hardware
e-stops, motor-level limits and the external watchdog remain mandatory and run
in parallel. A plan admitted by RIL is "consistent with the modelled state",
not "proven safe to execute".

Pure stdlib (no NumPy) so it can run next to any controller.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .flight_recorder import FlightDataRecorder
from .state_freshness import verify_sensor_freshness

# A constraint check takes one plan step and returns a slack: >= 0 OK, < 0 violated.
ConstraintCheck = Callable[[Mapping[str, Any]], float]

TIERS = ("local", "specialist", "ensemble", "vla", "escalate")
TIER_COST = {"local": 0.01, "specialist": 0.1, "ensemble": 0.3, "vla": 1.0, "escalate": 0.0}


@dataclass
class RILVerdict:
    admitted: bool
    action: str  # "admit" | "reject" | "escalate"
    reason: str
    tier: str
    min_slack: float
    violated_constraints: List[str] = field(default_factory=list)
    violated_step: Optional[int] = None
    freshness: Optional[Dict[str, Any]] = None
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DivergenceReport:
    diverged: bool
    first_divergent_step: Optional[int]
    max_error: float
    broken_preconditions: List[str]
    recommendation: str  # "continue" | "replan" | "safe_stop"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_compute_tier(*, novelty: float, confidence: float, needs_vision: bool = False) -> str:
    """Cheapest sufficient compute tier. novelty/confidence in [0, 1]."""
    if confidence < 0.2:
        return "escalate"
    if needs_vision and novelty > 0.5:
        return "vla"
    if novelty < 0.2 and confidence >= 0.8:
        return "local"
    if novelty < 0.5:
        return "specialist"
    if novelty < 0.8:
        return "ensemble"
    return "vla"


class RoboticsIntelligenceLayer:
    def __init__(
        self,
        constraints: Optional[Mapping[str, ConstraintCheck]] = None,
        *,
        max_state_age_ms: float = 50.0,
        min_confidence: float = 0.6,
        divergence_tolerance: float = 0.05,
        recorder: Optional[FlightDataRecorder] = None,
    ) -> None:
        self.constraints: Dict[str, ConstraintCheck] = dict(constraints or {})
        self.max_state_age_ms = float(max_state_age_ms)
        self.min_confidence = float(min_confidence)
        self.divergence_tolerance = float(divergence_tolerance)
        self.recorder = recorder or FlightDataRecorder(capacity=4096)
        self._tick = 0
        self.stats: Dict[str, int] = {"admit": 0, "reject": 0, "escalate": 0}
        self.tier_counts: Dict[str, int] = {t: 0 for t in TIERS}

    def add_constraint(self, name: str, check: ConstraintCheck) -> None:
        self.constraints[name] = check

    # ---------------------------------------------------------------- review
    def review(
        self,
        plan: Sequence[Mapping[str, Any]],
        *,
        state_observed_at_s: Optional[float],
        confidence: float,
        novelty: float = 0.0,
        needs_vision: bool = False,
        packet_fresh: bool = True,
        now_s: Optional[float] = None,
    ) -> RILVerdict:
        t0 = time.perf_counter()
        tier = select_compute_tier(novelty=novelty, confidence=confidence, needs_vision=needs_vision)

        fresh = verify_sensor_freshness(
            "robot_state",
            observed_at_s=state_observed_at_s,
            max_age_ms=self.max_state_age_ms,
            packet_fresh=packet_fresh,
            now_s=now_s,
        )
        verdict: RILVerdict
        if not fresh.fresh:
            verdict = RILVerdict(False, "escalate", f"stale_state:{fresh.reason}", tier, math.nan,
                                 freshness=fresh.to_dict())
        elif not plan:
            verdict = RILVerdict(False, "reject", "empty_plan", tier, math.nan, freshness=fresh.to_dict())
        elif confidence < self.min_confidence or tier == "escalate":
            verdict = RILVerdict(False, "escalate", f"low_confidence:{confidence:.2f}", tier, math.nan,
                                 freshness=fresh.to_dict())
        else:
            min_slack = math.inf
            violated: List[str] = []
            violated_step: Optional[int] = None
            for i, step in enumerate(plan):
                for name, check in self.constraints.items():
                    try:
                        s = float(check(step))
                    except Exception:  # a crashing check is a violation (fail closed)
                        s = -math.inf
                    if not math.isfinite(s) and s != math.inf:
                        s = -math.inf
                    min_slack = min(min_slack, s)
                    if s < 0.0:
                        violated.append(name)
                        if violated_step is None:
                            violated_step = i
            if violated:
                verdict = RILVerdict(False, "reject", "constraint_violation", tier, min_slack,
                                     sorted(set(violated)), violated_step, fresh.to_dict())
            else:
                verdict = RILVerdict(True, "admit", "ok", tier, min_slack, freshness=fresh.to_dict())

        verdict.latency_ms = (time.perf_counter() - t0) * 1000.0
        self.stats[verdict.action] += 1
        self.tier_counts[tier] += 1
        self._record(verdict, plan)
        return verdict

    # ------------------------------------------------------------- reconcile
    def reconcile(
        self,
        expected: Sequence[Sequence[float]],
        observed: Sequence[Sequence[float]],
        *,
        preconditions: Optional[Mapping[str, bool]] = None,
    ) -> DivergenceReport:
        """Compare expected vs observed state trajectories after execution."""
        first: Optional[int] = None
        max_err = 0.0
        for i, (e, o) in enumerate(zip(expected, observed)):
            err = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(e, o)))
            max_err = max(max_err, err)
            if first is None and err > self.divergence_tolerance:
                first = i
        if len(observed) < len(expected) and first is None:
            first = len(observed)  # execution stopped early
        broken = sorted(k for k, ok in (preconditions or {}).items() if not ok)
        diverged = first is not None or bool(broken)
        if not diverged:
            rec = "continue"
        elif max_err > 10 * self.divergence_tolerance:
            rec = "safe_stop"
        else:
            rec = "replan"
        report = DivergenceReport(diverged, first, max_err, broken, rec)
        self._tick += 1
        self.recorder.record(
            tick=self._tick, timestamp_ns=time.time_ns(), state={"divergence": report.to_dict()},
            u_nominal=None, u_filtered=None, min_barrier_slack=0.0, aci_q_hat=0.0,
            token_id=None, status=f"reconcile:{rec}",
        )
        return report

    # ----------------------------------------------------------------- utils
    def _record(self, verdict: RILVerdict, plan: Sequence[Mapping[str, Any]]) -> None:
        self._tick += 1
        slack = verdict.min_slack if math.isfinite(verdict.min_slack) else 0.0
        self.recorder.record(
            tick=self._tick, timestamp_ns=time.time_ns(),
            state={"plan_len": len(plan), "tier": verdict.tier, "reason": verdict.reason,
                   "violated": verdict.violated_constraints},
            u_nominal=None, u_filtered=None, min_barrier_slack=slack, aci_q_hat=0.0,
            token_id=None, status=f"review:{verdict.action}",
        )

    def summary(self) -> Dict[str, Any]:
        total = sum(self.stats.values()) or 1
        cost = sum(TIER_COST[t] * n for t, n in self.tier_counts.items())
        return {
            "reviews": sum(self.stats.values()),
            **self.stats,
            "admit_rate": self.stats["admit"] / total,
            "tier_counts": dict(self.tier_counts),
            "vla_call_rate": self.tier_counts["vla"] / total,
            "relative_compute_cost": cost / total,  # 1.0 == calling the VLA every time
            "flight_frames": self.recorder.total_recorded,
        }


# Ready-made constraint helpers ------------------------------------------------
def workspace_box(lo: Sequence[float], hi: Sequence[float], key: str = "pos") -> ConstraintCheck:
    def check(step: Mapping[str, Any]) -> float:
        p = step[key]
        return min(min(float(x) - l, h - float(x)) for x, l, h in zip(p, lo, hi))
    return check


def speed_limit(v_max: float, key: str = "vel") -> ConstraintCheck:
    def check(step: Mapping[str, Any]) -> float:
        v = step.get(key, [0.0])
        return v_max - math.sqrt(sum(float(x) ** 2 for x in v))
    return check


def keep_out_sphere(center: Sequence[float], radius: float, key: str = "pos") -> ConstraintCheck:
    def check(step: Mapping[str, Any]) -> float:
        p = step[key]
        return math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(p, center))) - radius
    return check
