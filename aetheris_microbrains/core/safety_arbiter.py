"""Deterministic arbitration of conflicting safety-guard verdicts (anytime safety).

A robot action can be judged by several independent shields at once (RIL,
VLA gate, CBF filter, ISO/TS 15066 clamp, watchdog, Simplex backup).  They can
disagree and they have different latency budgets.  This module resolves those
conflicts with a fail-closed lattice and deadline-aware degradation:

* ``deny`` dominates ``escalate`` dominates ``allow``.
* Unknown decisions are treated as ``escalate`` (never as ``allow``).
* A guard that misses its deadline is *degraded*: its permissive verdict is
  ignored, but a late ``deny``/``escalate`` or a hard safety guard is never
  dropped (dropping it could only make the system more permissive).
* If no guard is available, the arbiter returns the fallback decision
  (``escalate`` by default).

The arbiter is pure stdlib and deterministic: ties break on (hard, priority,
source name), so identical inputs always produce identical traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_DECISION_RANK: Dict[str, int] = {"allow": 1, "escalate": 2, "deny": 3}
_KNOWN_DECISIONS = frozenset(_DECISION_RANK)


def normalize_decision(decision: Any) -> str:
    """Map any verdict string onto the closed decision lattice (fail-closed)."""
    text = str(decision or "").strip().lower()
    return text if text in _KNOWN_DECISIONS else "escalate"


@dataclass(frozen=True)
class GuardVerdict:
    """One safety guard's opinion about a single action."""

    source: str
    decision: str
    reason: str = ""
    latency_ms: float = 0.0
    deadline_ms: Optional[float] = None
    priority: int = 0
    hard: bool = False

    def normalized(self) -> "GuardVerdict":
        return GuardVerdict(
            source=self.source,
            decision=normalize_decision(self.decision),
            reason=self.reason,
            latency_ms=float(self.latency_ms),
            deadline_ms=self.deadline_ms,
            priority=int(self.priority),
            hard=bool(self.hard),
        )

    def is_late(self) -> bool:
        return self.deadline_ms is not None and self.latency_ms > float(self.deadline_ms)


@dataclass
class ArbitrationResult:
    """Outcome of :meth:`SafetyArbiter.arbitrate` with a replayable trace."""

    decision: str
    governing_source: str
    reasons: List[str] = field(default_factory=list)
    degraded: bool = False
    late_guards: List[str] = field(default_factory=list)
    ignored_guards: List[str] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "governing_source": self.governing_source,
            "reasons": list(self.reasons),
            "degraded": self.degraded,
            "late_guards": list(self.late_guards),
            "ignored_guards": list(self.ignored_guards),
            "trace": [dict(t) for t in self.trace],
        }


class SafetyArbiter:
    """Fail-closed, deadline-aware arbiter over :class:`GuardVerdict` inputs."""

    def __init__(self, fallback_decision: str = "escalate") -> None:
        self.fallback_decision = normalize_decision(fallback_decision)
        self.last_result: Optional[ArbitrationResult] = None

    @staticmethod
    def _sort_key(v: GuardVerdict) -> Tuple[int, int, int, str]:
        return (_DECISION_RANK[v.decision], int(v.hard), int(v.priority), v.source)

    def arbitrate(
        self,
        verdicts: Sequence[GuardVerdict],
        budget_ms: Optional[float] = None,
    ) -> ArbitrationResult:
        """Resolve guard verdicts into one decision.

        ``budget_ms`` is an optional end-to-end budget: guards slower than it
        are treated as late even when their own deadline is unset.
        """
        normalized = [v.normalized() for v in verdicts]
        late: List[GuardVerdict] = []
        on_time: List[GuardVerdict] = []
        for v in normalized:
            over_budget = budget_ms is not None and v.latency_ms > float(budget_ms)
            (late if (v.is_late() or over_budget) else on_time).append(v)

        # Fail-closed: late permissive verdicts are ignored, late restrictive
        # ones (deny/escalate) or hard guards are still honored.
        late_critical = [v for v in late if v.hard or v.decision in ("deny", "escalate")]
        effective = on_time + late_critical
        ignored = [v for v in late if v not in late_critical]

        trace: List[Dict[str, Any]] = []
        for v in normalized:
            trace.append(
                {
                    "source": v.source,
                    "decision": v.decision,
                    "late": v in late,
                    "honored": v in effective,
                    "hard": v.hard,
                    "priority": v.priority,
                    "latency_ms": v.latency_ms,
                    "deadline_ms": v.deadline_ms,
                }
            )

        if not effective:
            result = ArbitrationResult(
                decision=self.fallback_decision,
                governing_source="fallback",
                reasons=["no guard met its deadline; using fallback decision"],
                degraded=bool(late),
                late_guards=[v.source for v in late],
                ignored_guards=[v.source for v in ignored],
                trace=trace,
            )
            self.last_result = result
            return result

        governing = max(effective, key=self._sort_key)
        reasons = [f"{v.source}: {v.reason}" for v in effective if v.reason and v.decision == governing.decision]
        result = ArbitrationResult(
            decision=governing.decision,
            governing_source=governing.source,
            reasons=reasons,
            degraded=bool(late),
            late_guards=[v.source for v in late],
            ignored_guards=[v.source for v in ignored],
            trace=trace,
        )
        self.last_result = result
        return result
