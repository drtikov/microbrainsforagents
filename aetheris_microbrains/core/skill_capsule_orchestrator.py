"""Multi-Stratum Scoped Skill Capsule & Crisp-vs-Projection Arbitration Kernel (pure stdlib).

Implements a three-stratum multi-rate execution architecture without zero-LLM
overhead on nominal ticks:
  - Stratum 2 (Deliberative Model): invoked only at capsule plan start or when
    an unhandled typed termination receipt escalates past local handlers.
  - Stratum 1 (Skill Capsule Orchestrator): executes bounded capsules inside
    ``(world_scope, wall_budget, entry_precondition, exit_postcondition)`` with
    windowed progress stall watchdogs and local deterministic fault handlers.
  - Stratum 0.5 / 0 (Reflex Sentinel + Shield): enforces per-specialist
    **Actuation Semantics Mode**:
      * ``CONTINUOUS_PROJECTION`` (default for ``ANALYTIC`` white-box servos):
        permits downstream polytope/CBF projection to modify commands safely.
      * ``CRISP_VETO_RECEIPT`` (default for ``LEARNED_SPECIALIST`` black-box
        VLAs & GUI grounding policies): forbids silent command clipping and
        rejects violating commands unmodified, emitting a typed fault receipt
        so the specialist's internal belief state never desynchronizes silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .verified_reflex_sentinel import PriorityHysteresisSentinelTree

_LOG = logging.getLogger(__name__)


class ActuationSemanticsMode(str, Enum):
    CONTINUOUS_PROJECTION = "continuous_projection"
    CRISP_VETO_RECEIPT = "crisp_veto_receipt"


class CapsuleStratum(str, Enum):
    ANALYTIC = "analytic"
    LEARNED_SPECIALIST = "learned_specialist"
    DELIBERATIVE = "deliberative"


class CapsuleTerminalStatus(str, Enum):
    POSTCONDITION_MET = "POSTCONDITION_MET"
    CAPSULE_COMPLETED = "CAPSULE_COMPLETED"
    DEADLINE_EXPIRED = "DEADLINE_EXPIRED"
    SCOPE_BREACH = "SCOPE_BREACH"
    SENTINEL_PREEMPTED = "SENTINEL_PREEMPTED"
    CAPSULE_STALLED = "CAPSULE_STALLED"
    SHIELD_REJECTED = "SHIELD_REJECTED"


_SYMBOLIC_EXACT_OBLIGATIONS: frozenset[str] = frozenset({
    "exact_count",
    "arithmetic_equation",
    "numeric_ordering",
    "direct_file_edit",
    "direct_api_call",
    "named_symbol_lookup",
})


def default_actuation_mode_for_stratum(stratum: CapsuleStratum) -> ActuationSemanticsMode:
    """Default white-box analytic skills to projection and stateful learned specialists to crisp veto."""
    if stratum == CapsuleStratum.LEARNED_SPECIALIST:
        return ActuationSemanticsMode.CRISP_VETO_RECEIPT
    return ActuationSemanticsMode.CONTINUOUS_PROJECTION


def _state_digest(state: Mapping[str, Any]) -> str:
    try:
        blob = json.dumps(dict(state), sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        blob = repr(state).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass(frozen=True)
class SkillCapsuleSpec:
    capsule_id: str
    stratum: CapsuleStratum
    params: Dict[str, Any] = field(default_factory=dict)
    wall_budget_s: float = 30.0
    scope_omega: Dict[str, Any] = field(default_factory=dict)
    entry_precondition: Optional[Callable[[Mapping[str, Any]], bool]] = None
    exit_postcondition: Optional[Callable[[Mapping[str, Any]], bool]] = None
    actuation_mode: Optional[ActuationSemanticsMode] = None
    stall_window_ticks: int = 10
    stall_min_delta: float = 1e-3
    exclusive_handover: bool = False
    max_ticks: int = 500

    def effective_actuation_mode(self) -> ActuationSemanticsMode:
        if self.actuation_mode is not None:
            return ActuationSemanticsMode(self.actuation_mode)
        return default_actuation_mode_for_stratum(CapsuleStratum(self.stratum))


@dataclass(frozen=True)
class CapsuleOutcomeReceipt:
    capsule_id: str
    status: CapsuleTerminalStatus
    reason_code: str
    ticks_executed: int
    elapsed_s: float
    state_digest: str
    escalate_to_deliberator: bool
    handled_locally: bool = False
    unmodified_rejected_command: Optional[Dict[str, Any]] = None
    zero_llm_calls: bool = True


class CapsuleProgressWatchdog:
    """Windowed state-progress derivative watchdog ignoring initial pre-motion startup delay."""

    def __init__(
        self,
        *,
        window_ticks: int = 10,
        min_delta: float = 1e-3,
        startup_grace_ticks: int = 3,
    ) -> None:
        self.window_ticks = max(2, int(window_ticks))
        self.min_delta = max(0.0, float(min_delta))
        self.startup_grace_ticks = max(0, int(startup_grace_ticks))
        self._history: List[Tuple[float, ...]] = []
        self._motion_started: bool = False
        self._ticks_seen: int = 0

    @staticmethod
    def _extract_vec(state: Mapping[str, Any]) -> Optional[Tuple[float, ...]]:
        for key in ("progress_vec", "joints", "eef_pos", "position"):
            raw = state.get(key)
            if isinstance(raw, (list, tuple)) and raw:
                try:
                    vec = tuple(float(x) for x in raw)
                    if all(math.isfinite(x) for x in vec):
                        return vec
                except (TypeError, ValueError):
                    continue
        if "screen_sha256" in state and state["screen_sha256"] is not None:
            h = hashlib.sha256(str(state["screen_sha256"]).encode("utf-8")).digest()
            return (float(int.from_bytes(h[:4], "big")),)
        return None

    @staticmethod
    def _dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
        n = min(len(a), len(b))
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(n)))

    def observe(self, state: Mapping[str, Any]) -> bool:
        """Return ``True`` when the capsule is considered stalled."""
        self._ticks_seen += 1
        vec = self._extract_vec(state)
        if vec is None:
            return False
        if not self._motion_started:
            if self._history and self._dist(self._history[0], vec) > self.min_delta:
                self._motion_started = True
            elif self._ticks_seen <= self.startup_grace_ticks:
                if not self._history:
                    self._history.append(vec)
                return False
            else:
                self._motion_started = True

        self._history.append(vec)
        if len(self._history) > self.window_ticks:
            self._history.pop(0)
        if len(self._history) < self.window_ticks:
            return False

        anchor = self._history[0]
        max_disp = max(self._dist(anchor, p) for p in self._history[1:])
        return max_disp < self.min_delta


class ModalityPreconditionRouter:
    """Routes tasks between deterministic ``ANALYTIC`` code and bounded ``LEARNED_SPECIALIST`` capsules."""

    def __init__(self) -> None:
        self._exclusive_lock_capsule: Optional[str] = None

    @property
    def active_exclusive_capsule(self) -> Optional[str]:
        return self._exclusive_lock_capsule

    def release_exclusive_lock(self, capsule_id: str) -> None:
        if self._exclusive_lock_capsule == capsule_id:
            self._exclusive_lock_capsule = None

    def route(
        self,
        spec: SkillCapsuleSpec,
        state: Mapping[str, Any],
        *,
        task_obligations: Sequence[str] = (),
        direct_path_addressable: bool = False,
        max_start_basin_deviation: Optional[float] = None,
    ) -> Dict[str, Any]:
        # 1. Post-commit exclusivity lock blocks trailing speculative motions
        if self._exclusive_lock_capsule is not None and self._exclusive_lock_capsule != spec.capsule_id:
            return {
                "allowed": False,
                "selected_stratum": None,
                "reason": f"exclusive_handover_lock_active:{self._exclusive_lock_capsule}",
            }

        # 2. Symbolic exactness & direct-addressability route to ANALYTIC code
        obligations_set = {str(o).strip().lower() for o in task_obligations if str(o).strip()}
        symbolic_hits = sorted(obligations_set & _SYMBOLIC_EXACT_OBLIGATIONS)
        if spec.stratum == CapsuleStratum.LEARNED_SPECIALIST and (symbolic_hits or direct_path_addressable):
            reason = (
                f"routed_to_analytic_symbolic:{symbolic_hits[0]}"
                if symbolic_hits
                else "routed_to_analytic_direct_addressable"
            )
            return {
                "allowed": True,
                "selected_stratum": CapsuleStratum.ANALYTIC.value,
                "actuation_mode": ActuationSemanticsMode.CONTINUOUS_PROJECTION.value,
                "reason": reason,
                "rerouted": True,
            }

        # 3. Entry-basin precondition check before launching learned specialist
        if spec.entry_precondition is not None:
            try:
                pre_ok = bool(spec.entry_precondition(state))
            except Exception as exc:
                return {
                    "allowed": False,
                    "selected_stratum": None,
                    "reason": f"entry_precondition_error:{type(exc).__name__}",
                }
            if not pre_ok:
                return {
                    "allowed": False,
                    "selected_stratum": None,
                    "reason": "entry_precondition_failed",
                }

        if max_start_basin_deviation is not None and spec.stratum == CapsuleStratum.LEARNED_SPECIALIST:
            dev = state.get("start_basin_deviation")
            if dev is not None and float(dev) > float(max_start_basin_deviation):
                return {
                    "allowed": False,
                    "selected_stratum": None,
                    "reason": f"outside_specialist_start_basin:{float(dev):.4f}>{float(max_start_basin_deviation):.4f}",
                }

        if spec.exclusive_handover:
            self._exclusive_lock_capsule = spec.capsule_id

        return {
            "allowed": True,
            "selected_stratum": spec.stratum.value,
            "actuation_mode": spec.effective_actuation_mode().value,
            "reason": "route_approved",
            "rerouted": False,
        }


ShieldFn = Callable[[Dict[str, Any], Mapping[str, Any], ActuationSemanticsMode], Dict[str, Any]]
StepPolicyFn = Callable[[int, Mapping[str, Any]], Optional[Dict[str, Any]]]
LocalHandlerFn = Callable[[CapsuleOutcomeReceipt, Mapping[str, Any]], bool]


class SkillCapsuleOrchestrator:
    """Executes bounded capsules with reflex preemption, crisp/projection shielding, and local escalation."""

    def __init__(
        self,
        *,
        sentinel_tree: Optional[PriorityHysteresisSentinelTree] = None,
        shield_fn: Optional[ShieldFn] = None,
        router: Optional[ModalityPreconditionRouter] = None,
        deliberator_call_budget: int = 30,
    ) -> None:
        self.sentinel_tree = sentinel_tree
        self.shield_fn = shield_fn
        self.router = router or ModalityPreconditionRouter()
        self.deliberator_call_budget = max(0, int(deliberator_call_budget))
        self.deliberator_calls_used: int = 0
        self.reflex_preemptions: int = 0
        self.shield_rejections: int = 0
        self.total_ticks: int = 0
        self._handlers: Dict[CapsuleTerminalStatus, List[LocalHandlerFn]] = {}
        self.receipts: List[CapsuleOutcomeReceipt] = []

    def register_handler(self, status: CapsuleTerminalStatus, handler: LocalHandlerFn) -> None:
        self._handlers.setdefault(CapsuleTerminalStatus(status), []).append(handler)

    def _finalize(
        self,
        spec: SkillCapsuleSpec,
        status: CapsuleTerminalStatus,
        reason_code: str,
        ticks: int,
        elapsed_s: float,
        state: Mapping[str, Any],
        *,
        unmodified_rejected_command: Optional[Dict[str, Any]] = None,
    ) -> CapsuleOutcomeReceipt:
        self.router.release_exclusive_lock(spec.capsule_id)
        provisional = CapsuleOutcomeReceipt(
            capsule_id=spec.capsule_id,
            status=status,
            reason_code=reason_code,
            ticks_executed=ticks,
            elapsed_s=elapsed_s,
            state_digest=_state_digest(state),
            escalate_to_deliberator=False,
            handled_locally=False,
            unmodified_rejected_command=unmodified_rejected_command,
            zero_llm_calls=True,
        )
        handled = False
        if status not in (CapsuleTerminalStatus.POSTCONDITION_MET, CapsuleTerminalStatus.CAPSULE_COMPLETED):
            for handler in self._handlers.get(status, ()):
                try:
                    if handler(provisional, state):
                        handled = True
                        break
                except Exception as exc:
                    _LOG.debug("Local capsule fault handler error for %s: %s", spec.capsule_id, exc)

        need_delib = (
            status not in (CapsuleTerminalStatus.POSTCONDITION_MET, CapsuleTerminalStatus.CAPSULE_COMPLETED)
            and not handled
        )
        if need_delib and self.deliberator_calls_used < self.deliberator_call_budget:
            self.deliberator_calls_used += 1
        elif need_delib:
            reason_code = f"{reason_code}:deliberator_budget_exhausted"
            need_delib = False

        final = CapsuleOutcomeReceipt(
            capsule_id=spec.capsule_id,
            status=status,
            reason_code=reason_code,
            ticks_executed=ticks,
            elapsed_s=elapsed_s,
            state_digest=provisional.state_digest,
            escalate_to_deliberator=need_delib,
            handled_locally=handled,
            unmodified_rejected_command=unmodified_rejected_command,
            zero_llm_calls=not need_delib,
        )
        self.receipts.append(final)
        return final

    def execute_capsule(
        self,
        spec: SkillCapsuleSpec,
        initial_state: Mapping[str, Any],
        step_policy_fn: StepPolicyFn,
        apply_cmd_fn: Optional[Callable[[Dict[str, Any], Mapping[str, Any]], Mapping[str, Any]]] = None,
        *,
        task_obligations: Sequence[str] = (),
        direct_path_addressable: bool = False,
        max_start_basin_deviation: Optional[float] = None,
    ) -> CapsuleOutcomeReceipt:
        t_start = time.monotonic()
        state: Dict[str, Any] = dict(initial_state)
        mode = spec.effective_actuation_mode()

        route_res = self.router.route(
            spec,
            state,
            task_obligations=task_obligations,
            direct_path_addressable=direct_path_addressable,
            max_start_basin_deviation=max_start_basin_deviation,
        )
        if not route_res.get("allowed"):
            return self._finalize(
                spec,
                CapsuleTerminalStatus.SCOPE_BREACH,
                str(route_res.get("reason") or "route_denied"),
                0,
                time.monotonic() - t_start,
                state,
            )

        watchdog = CapsuleProgressWatchdog(
            window_ticks=spec.stall_window_ticks,
            min_delta=spec.stall_min_delta,
        )

        ticks = 0
        while ticks < spec.max_ticks:
            elapsed = time.monotonic() - t_start
            if elapsed >= spec.wall_budget_s:
                return self._finalize(
                    spec, CapsuleTerminalStatus.DEADLINE_EXPIRED, "wall_budget_expired", ticks, elapsed, state
                )

            if spec.exit_postcondition is not None and bool(spec.exit_postcondition(state)):
                return self._finalize(
                    spec, CapsuleTerminalStatus.POSTCONDITION_MET, "exit_postcondition_satisfied", ticks, elapsed, state
                )

            # Stratum 0.5: Turing-bounded Reflex Sentinel preemption
            if self.sentinel_tree is not None:
                reflex = self.sentinel_tree.evaluate_tick(state)
                if reflex.preempted:
                    self.reflex_preemptions += 1
                    reason = (
                        reflex.fault_reason
                        if reflex.fault_latched and reflex.fault_reason
                        else f"sentinel_preempted:{reflex.triggered_node}:{reflex.directive}"
                    )
                    return self._finalize(
                        spec, CapsuleTerminalStatus.SENTINEL_PREEMPTED, reason, ticks, time.monotonic() - t_start, state
                    )

            proposed_cmd = step_policy_fn(ticks, state)
            if proposed_cmd is None:
                return self._finalize(
                    spec, CapsuleTerminalStatus.CAPSULE_COMPLETED, "policy_finished", ticks, time.monotonic() - t_start, state
                )
            raw_cmd = dict(proposed_cmd)
            effective_cmd = raw_cmd

            # Stratum 0: Shield check honoring CRISP_VETO_RECEIPT vs CONTINUOUS_PROJECTION
            if self.shield_fn is not None:
                verdict = self.shield_fn(raw_cmd, state, mode)
                if not verdict.get("allowed", False):
                    self.shield_rejections += 1
                    return self._finalize(
                        spec,
                        CapsuleTerminalStatus.SHIELD_REJECTED,
                        str(verdict.get("reason") or "shield_rejected"),
                        ticks,
                        time.monotonic() - t_start,
                        state,
                        unmodified_rejected_command=raw_cmd,
                    )
                projected = verdict.get("projected_cmd")
                if projected is not None and projected != raw_cmd:
                    if mode == ActuationSemanticsMode.CRISP_VETO_RECEIPT:
                        # Never silently clip/mutate a stateful specialist command
                        self.shield_rejections += 1
                        return self._finalize(
                            spec,
                            CapsuleTerminalStatus.SHIELD_REJECTED,
                            "crisp_veto_refused_silent_projection",
                            ticks,
                            time.monotonic() - t_start,
                            state,
                            unmodified_rejected_command=raw_cmd,
                        )
                    effective_cmd = dict(projected)

            if apply_cmd_fn is not None:
                state = dict(apply_cmd_fn(effective_cmd, state))
            ticks += 1
            self.total_ticks += 1

            if spec.exit_postcondition is not None and bool(spec.exit_postcondition(state)):
                return self._finalize(
                    spec, CapsuleTerminalStatus.POSTCONDITION_MET, "exit_postcondition_satisfied", ticks, time.monotonic() - t_start, state
                )

            if watchdog.observe(state):
                return self._finalize(
                    spec, CapsuleTerminalStatus.CAPSULE_STALLED, "progress_watchdog_stalled", ticks, time.monotonic() - t_start, state
                )

        return self._finalize(
            spec, CapsuleTerminalStatus.DEADLINE_EXPIRED, "max_ticks_reached", ticks, time.monotonic() - t_start, state
        )
