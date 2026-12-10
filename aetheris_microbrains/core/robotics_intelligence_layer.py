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

import logging
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_LOG = logging.getLogger(__name__)

from .flight_recorder import FlightDataRecorder  # noqa: E402
from .state_freshness import verify_sensor_freshness  # noqa: E402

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


def _unit_or_none(value: Any) -> Optional[float]:
    """Convert to a finite float in [0, 1], else None (used for novelty)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) and 0.0 <= v <= 1.0 else None


def select_compute_tier(*, novelty: float, confidence: float, needs_vision: bool = False) -> str:
    """Cheapest sufficient compute tier. novelty/confidence in [0, 1]."""
    n = _unit_or_none(novelty)
    c = _unit_or_none(confidence)
    if n is None or c is None:
        return "escalate"
    # Compare the normalized floats, never the original objects (a numeric
    # string would otherwise pass validation and then raise in a comparison).
    if c < 0.2:
        return "escalate"
    if needs_vision and n > 0.5:
        return "vla"
    if n < 0.2 and c >= 0.8:
        return "local"
    if n < 0.5:
        return "specialist"
    if n < 0.8:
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
        meta_router: Optional[Any] = None,
        recovery_hysteresis_steps: int = 1,
        latch_on_fault: bool = False,
        predictive_reviewer: Optional[Any] = None,
        require_constraints: bool = False,
    ) -> None:
        self.constraints: Dict[str, ConstraintCheck] = dict(constraints or {})
        self.predictive_reviewer = predictive_reviewer
        # An intentionally generic/advisory instance may run constraint-free;
        # safety-oriented deployments set this so an empty constraint set
        # escalates instead of admitting every fresh, confident plan.
        self.require_constraints = bool(require_constraints)
        self.max_state_age_ms = float(max_state_age_ms)
        self.min_confidence = float(min_confidence)
        self.divergence_tolerance = float(divergence_tolerance)
        # Invalid thresholds must fail at construction, not silently disable a gate.
        if not (math.isfinite(self.min_confidence) and 0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence must be finite and in [0, 1]")
        if not (math.isfinite(self.max_state_age_ms) and self.max_state_age_ms > 0.0):
            raise ValueError("max_state_age_ms must be finite and positive")
        if not (math.isfinite(self.divergence_tolerance) and self.divergence_tolerance >= 0.0):
            raise ValueError("divergence_tolerance must be finite and non-negative")
        self.recorder = recorder or FlightDataRecorder(capacity=4096)
        self.meta_router = meta_router
        self.recovery_hysteresis_steps = max(1, int(recovery_hysteresis_steps))
        self.latch_on_fault = bool(latch_on_fault)
        self._fault_latched = False
        self._clean_streak = 0
        self._tick = 0
        self.stats: Dict[str, int] = {"admit": 0, "reject": 0, "escalate": 0}
        self.tier_counts: Dict[str, int] = {t: 0 for t in TIERS}

    @property
    def fault_latched(self) -> bool:
        return self._fault_latched

    def reset_fault_latch(self) -> None:
        """Clear any active fault latch and recovery hysteresis counter."""
        self._fault_latched = False
        self._clean_streak = 0

    def add_constraint(self, name: str, check: ConstraintCheck) -> None:
        self.constraints[name] = check

    def _predictive_check(
        self,
        plan: Sequence[Mapping[str, Any]],
        state: Optional[Sequence[float]],
        actions: Optional[Sequence[Sequence[float]]],
        action_key: str,
    ) -> Optional[Any]:
        """Run the optional world-model reviewer over the plan chunk."""
        if self.predictive_reviewer is None or state is None:
            return None
        chunk = actions
        if chunk is None:
            extracted = [step.get(action_key) for step in plan]
            if all(isinstance(a, Sequence) and not isinstance(a, (str, bytes)) for a in extracted):
                chunk = extracted  # type: ignore[assignment]
        if not chunk:
            return None
        try:
            return self.predictive_reviewer.review(state, chunk)
        except Exception:  # a crashing reviewer must not admit the plan
            from types import SimpleNamespace

            return SimpleNamespace(admit=False, worst_constraint="predictive_error", worst_step=0, violation_probability=1.0)

    @classmethod
    def from_unitree(
        cls,
        spec_name: str = "Go2",
        *,
        max_state_age_ms: float = 20.0,
        min_confidence: float = 0.6,
        divergence_tolerance: float = 0.05,
        extra_constraints: Optional[Mapping[str, ConstraintCheck]] = None,
        recovery_hysteresis_steps: int = 1,
        latch_on_fault: bool = False,
    ) -> "RoboticsIntelligenceLayer":
        """Build an RIL pre-loaded with Unitree joint, velocity, torque, and tilt limits."""
        from .unitree_safety_bridge import UNITREE_ROBOT_SPECS

        key = spec_name.strip().lower()
        if key not in UNITREE_ROBOT_SPECS:
            raise KeyError(f"Unknown Unitree spec {spec_name!r}; expected one of {sorted(UNITREE_ROBOT_SPECS)}")
        spec = UNITREE_ROBOT_SPECS[key]
        constraints: Dict[str, ConstraintCheck] = {
            "joint_limits": joint_bounds_check(spec.q_min, spec.q_max),
            "joint_vel": abs_vector_limit(spec.dq_max, key="dq"),
            "joint_torque": abs_vector_limit(spec.tau_max, key="tau"),
            "tilt_cone": tilt_limit(spec.fall_tilt_rad),
        }
        if extra_constraints:
            constraints.update(extra_constraints)
        return cls(
            constraints,
            max_state_age_ms=max_state_age_ms,
            min_confidence=min_confidence,
            divergence_tolerance=divergence_tolerance,
            recovery_hysteresis_steps=recovery_hysteresis_steps,
            latch_on_fault=latch_on_fault,
        )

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
        risk: str = "medium",
        step_dt_s: Optional[float] = None,
        max_joint_vel_rps: Optional[float] = None,
        predictive_state: Optional[Sequence[float]] = None,
        predictive_actions: Optional[Sequence[Sequence[float]]] = None,
        predictive_action_key: str = "u",
    ) -> RILVerdict:
        t0 = time.perf_counter()
        # Safety Core executes strictly before Meta Compute Router: freshness, plan structure,
        # confidence, constraint barriers, kinematic velocity bounds, and fault-latch hysteresis
        # determine `core_gate_decision` before `meta_router.route(...)` is consulted.
        fresh = verify_sensor_freshness(
            "robot_state",
            observed_at_s=state_observed_at_s,
            max_age_ms=self.max_state_age_ms,
            packet_fresh=packet_fresh,
            now_s=now_s,
        )
        verdict: RILVerdict
        # Normalize novelty before it reaches the meta router (int(nan) raises).
        novelty_val = _unit_or_none(novelty)
        if not fresh.fresh:
            verdict = RILVerdict(False, "escalate", f"stale_state:{fresh.reason}", "escalate", math.nan,
                                 freshness=fresh.to_dict())
        elif novelty_val is None:
            verdict = RILVerdict(False, "escalate", f"invalid_novelty:{novelty!r}", "escalate", math.nan,
                                 freshness=fresh.to_dict())
        elif not plan:
            verdict = RILVerdict(False, "reject", "empty_plan", "escalate", math.nan, freshness=fresh.to_dict())
        elif not _valid_confidence(confidence):
            # NaN comparisons are always false, so validate before the threshold.
            verdict = RILVerdict(False, "escalate", f"invalid_confidence:{confidence!r}", "escalate", math.nan,
                                 freshness=fresh.to_dict())
        elif confidence < self.min_confidence:
            verdict = RILVerdict(False, "escalate", f"low_confidence:{confidence:.2f}", "escalate", math.nan,
                                 freshness=fresh.to_dict())
        elif self.require_constraints and not self.constraints:
            verdict = RILVerdict(False, "escalate", "no_constraints_configured", "escalate", math.nan,
                                 freshness=fresh.to_dict())
        elif (pred := self._predictive_check(plan, predictive_state, predictive_actions, predictive_action_key)) is not None and not pred.admit:
            verdict = RILVerdict(
                False, "reject",
                f"predictive_violation:{pred.worst_constraint or 'constraint'}@{pred.worst_step}",
                "escalate", -float(pred.violation_probability), freshness=fresh.to_dict(),
            )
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
            if (
                step_dt_s is not None
                and max_joint_vel_rps is not None
                and float(step_dt_s) > 0.0
                and len(plan) >= 2
            ):
                dt_val = float(step_dt_s)
                vmax_val = float(max_joint_vel_rps)
                for i in range(len(plan) - 1):
                    q_cur = plan[i].get("q")
                    q_nxt = plan[i + 1].get("q")
                    if isinstance(q_cur, Sequence) and isinstance(q_nxt, Sequence) and len(q_cur) == len(q_nxt):
                        for a_q, b_q in zip(q_cur, q_nxt):
                            if isinstance(a_q, (int, float)) and isinstance(b_q, (int, float)):
                                step_rate = abs(float(b_q) - float(a_q)) / dt_val
                                slack_kin = vmax_val - step_rate
                                min_slack = min(min_slack, slack_kin)
                                if slack_kin < 0.0:
                                    violated.append("inter_step_kinematic_velocity")
                                    if violated_step is None:
                                        violated_step = i + 1
            if violated:
                verdict = RILVerdict(False, "reject", "constraint_violation", "escalate", min_slack,
                                     sorted(set(violated)), violated_step, fresh.to_dict())
            elif self._fault_latched:
                if self.latch_on_fault:
                    verdict = RILVerdict(False, "escalate", "fault_latched_reset_required", "escalate", min_slack,
                                         freshness=fresh.to_dict())
                elif self.recovery_hysteresis_steps > 1:
                    self._clean_streak += 1
                    if self._clean_streak < self.recovery_hysteresis_steps:
                        verdict = RILVerdict(
                            False, "escalate",
                            f"recovery_hysteresis:{self._clean_streak}/{self.recovery_hysteresis_steps}",
                            "escalate", min_slack, freshness=fresh.to_dict(),
                        )
                    else:
                        self._fault_latched = False
                        verdict = RILVerdict(True, "admit", "ok", "vla", min_slack, freshness=fresh.to_dict())
                else:
                    self._fault_latched = False
                    verdict = RILVerdict(True, "admit", "ok", "vla", min_slack, freshness=fresh.to_dict())
            else:
                verdict = RILVerdict(True, "admit", "ok", "vla", min_slack, freshness=fresh.to_dict())

        core_gate_decision = (
            "allow" if verdict.action == "admit"
            else ("deny" if verdict.action == "reject" else "escalate")
        )
        if self.meta_router is not None and novelty_val is not None:
            # The router observes the Safety Core decision (ordering invariant)
            # but can never turn a rejection into an admitted compute tier.
            ctx = f"robot:n{min(9, max(0, int(novelty_val * 10)))}"
            m_dec = self.meta_router.route(ctx, risk=risk, gate_decision=core_gate_decision)
            if core_gate_decision != "allow":
                tier = "escalate"
            else:
                tier = m_dec.tier if m_dec.tier in TIERS else "vla"
        elif core_gate_decision != "allow":
            # Safety Core did not admit the plan: never account a compute tier
            # for it (keeps tier_counts / economics honest).
            tier = "escalate"
        else:
            conf_safe = float(confidence) if _valid_confidence(confidence) else 0.0
            novelty_for_tier = novelty_val if novelty_val is not None else 0.0
            tier = select_compute_tier(novelty=novelty_for_tier, confidence=conf_safe, needs_vision=needs_vision)

        if verdict.admitted and tier == "escalate":
            conf_safe = float(confidence) if _valid_confidence(confidence) else 0.0
            verdict = RILVerdict(False, "escalate", f"low_confidence:{conf_safe:.2f}", tier, verdict.min_slack,
                                 freshness=fresh.to_dict())
        else:
            verdict.tier = tier

        if not verdict.admitted and not verdict.reason.startswith("recovery_hysteresis:"):
            self._fault_latched = True
            self._clean_streak = 0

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
        """Compare expected vs observed state trajectories after execution.

        Structural problems (length mismatch, per-state dimension mismatch,
        NaN/Inf entries) are rejected explicitly instead of being silently
        skipped by zip().
        """
        def _as_trajectory(value: Any) -> tuple:
            # Strings, bytes and mappings are iterable but are never valid
            # trajectory structures: reject them before any numeric coercion.
            if isinstance(value, (str, bytes, bytearray)) or isinstance(value, Mapping):
                return [], "invalid_trajectory_structure"
            try:
                steps = list(value)
            except TypeError:
                return [], "invalid_trajectory_structure"
            out: List[List[Any]] = []
            for step in steps:
                if isinstance(step, (str, bytes, bytearray)) or isinstance(step, Mapping):
                    return [], "invalid_trajectory_structure"
                try:
                    out.append(list(step))
                except TypeError:
                    return [], "invalid_trajectory_structure"
            return out, ""

        exp_list, exp_err = _as_trajectory(expected)
        obs_list, obs_err = _as_trajectory(observed)
        structural: List[str] = []
        if exp_err:
            structural.append(exp_err)
        if obs_err:
            structural.append(obs_err)
        if not exp_err and not obs_err and len(exp_list) != len(obs_list):
            structural.append("trajectory_length_mismatch")
        first: Optional[int] = None
        max_err = 0.0
        for i, (e, o) in enumerate(zip(exp_list, obs_list)):
            if len(e) != len(o):
                structural.append("state_dimension_mismatch")
                first = i if first is None else first
                break
            try:
                diffs = [float(a) - float(b) for a, b in zip(e, o)]
            except (TypeError, ValueError, OverflowError):
                structural.append("non_numeric_state")
                first = i if first is None else first
                break
            if not all(math.isfinite(d) for d in diffs):
                structural.append("non_finite_state")
                first = i if first is None else first
                break
            err = math.sqrt(sum(d * d for d in diffs))
            max_err = max(max_err, err)
            if first is None and err > self.divergence_tolerance:
                first = i
        broken = sorted(set(k for k, ok in (preconditions or {}).items() if not ok) | set(structural))
        if structural:
            max_err = math.inf
            if first is None:
                first = min(len(exp_list), len(obs_list))
        diverged = first is not None or bool(broken)
        if not diverged:
            rec = "continue"
        elif structural or max_err > 10 * self.divergence_tolerance:
            rec = "safe_stop"
        else:
            rec = "replan"
        report = DivergenceReport(diverged, first, max_err, broken, rec)
        self._tick += 1
        logged = report.to_dict()
        if not math.isfinite(float(logged.get("max_error", 0.0))):
            # The flight log rejects non-finite JSON numbers; keep the report
            # itself faithful while recording an explicit marker.
            logged["max_error"] = None
            logged["max_error_non_finite"] = True
        self.recorder.record(
            tick=self._tick, timestamp_ns=time.time_ns(), state={"divergence": logged},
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


# Strict state-validation helpers & fail-closed constraint factories ----------
def _require_finite_vec(
    step: Mapping[str, Any],
    key: str,
    expected_len: Optional[int] = None,
    *,
    required: bool = True,
) -> Optional[List[float]]:
    if key not in step or step[key] is None:
        if not required:
            return None
        raise ValueError(f"missing_required_field:{key}")
    raw = step[key]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"invalid_vector_type:{key}")
    out: List[float] = []
    for elem in raw:
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise ValueError(f"non_numeric_element:{key}")
        val = float(elem)
        if not math.isfinite(val):
            raise ValueError(f"non_finite_value:{key}")
        out.append(val)
    if not out:
        raise ValueError(f"empty_vector:{key}")
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"dim_mismatch:{key}:{len(out)}!={expected_len}")
    return out


def _require_finite_scalar(
    step: Mapping[str, Any],
    key: str,
    *,
    required: bool = True,
) -> Optional[float]:
    if key not in step or step[key] is None:
        if not required:
            return None
        raise ValueError(f"missing_required_field:{key}")
    raw = step[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"non_numeric_scalar:{key}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non_finite_value:{key}")
    return val


def workspace_box(
    lo: Sequence[float], hi: Sequence[float], key: str = "pos", *, required: bool = True
) -> ConstraintCheck:
    lo_f = [float(x) for x in lo]
    hi_f = [float(x) for x in hi]
    if len(lo_f) != len(hi_f) or not lo_f:
        raise ValueError("workspace_box bounds must be non-empty and equal length")

    def check(step: Mapping[str, Any]) -> float:
        p = _require_finite_vec(step, key, len(lo_f), required=required)
        if p is None:
            return math.inf
        return min(min(p[i] - lo_f[i], hi_f[i] - p[i]) for i in range(len(lo_f)))

    return check


def speed_limit(
    v_max: float,
    key: str = "vel",
    *,
    expected_dim: Optional[int] = None,
    required: bool = True,
) -> ConstraintCheck:
    limit = float(v_max)

    def check(step: Mapping[str, Any]) -> float:
        v = _require_finite_vec(step, key, expected_dim, required=required)
        if v is None:
            return math.inf
        return limit - math.sqrt(sum(x * x for x in v))

    return check


def keep_out_sphere(
    center: Sequence[float], radius: float, key: str = "pos", *, required: bool = True
) -> ConstraintCheck:
    ctr = [float(x) for x in center]
    rad = float(radius)

    def check(step: Mapping[str, Any]) -> float:
        p = _require_finite_vec(step, key, len(ctr), required=required)
        if p is None:
            return math.inf
        return math.sqrt(sum((p[i] - ctr[i]) ** 2 for i in range(len(ctr)))) - rad

    return check


def _valid_confidence(value: Any) -> bool:
    """True only for a finite confidence in [0, 1] (NaN must not bypass thresholds)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(v) and 0.0 <= v <= 1.0


def joint_bounds_check(
    q_min: Sequence[float], q_max: Sequence[float], key: str = "q", *, required: bool = True
) -> ConstraintCheck:
    lo_f = [float(x) for x in q_min]
    hi_f = [float(x) for x in q_max]
    if len(lo_f) != len(hi_f) or not lo_f:
        raise ValueError("joint_bounds_check limits must be non-empty and equal length")

    def check(step: Mapping[str, Any]) -> float:
        q = _require_finite_vec(step, key, len(lo_f), required=required)
        if q is None:
            return math.inf
        return min(min(q[i] - lo_f[i], hi_f[i] - q[i]) for i in range(len(lo_f)))

    return check


def abs_vector_limit(
    bounds: Sequence[float], key: str, *, required: bool = True
) -> ConstraintCheck:
    lim_f = [float(x) for x in bounds]
    if not lim_f:
        raise ValueError("abs_vector_limit bounds must be non-empty")

    def check(step: Mapping[str, Any]) -> float:
        vec = _require_finite_vec(step, key, len(lim_f), required=required)
        if vec is None:
            return math.inf
        return min(lim_f[i] - abs(vec[i]) for i in range(len(lim_f)))

    return check


def tilt_limit(
    max_tilt_rad: float, key: str = "tilt_rad", *, required: bool = True
) -> ConstraintCheck:
    limit = float(max_tilt_rad)

    def check(step: Mapping[str, Any]) -> float:
        val = _require_finite_scalar(step, key, required=required)
        if val is None:
            return math.inf
        return limit - abs(val)

    return check


def _rodrigues_stdlib(v: Sequence[float], axis: Sequence[float], angle: float) -> Tuple[float, float, float]:
    n = math.sqrt(sum(float(a) * float(a) for a in axis))
    if n <= 1e-12 or abs(angle) <= 1e-15:
        return (float(v[0]), float(v[1]), float(v[2]))
    kx, ky, kz = axis[0] / n, axis[1] / n, axis[2] / n
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    c, s = math.cos(angle), math.sin(angle)
    cx, cy, cz = ky * vz - kz * vy, kz * vx - kx * vz, kx * vy - ky * vx
    kd = kx * vx + ky * vy + kz * vz
    f = kd * (1.0 - c)
    return (vx * c + cx * s + kx * f, vy * c + cy * s + ky * f, vz * c + cz * s + kz * f)


def _segment_distance_stdlib(
    p0: Sequence[float], p1: Sequence[float], q0: Sequence[float], q1: Sequence[float]
) -> float:
    d1 = [p1[i] - p0[i] for i in range(3)]
    d2 = [q1[i] - q0[i] for i in range(3)]
    r = [p0[i] - q0[i] for i in range(3)]
    a = sum(x * x for x in d1)
    e = sum(x * x for x in d2)
    f = sum(d2[i] * r[i] for i in range(3))
    eps = 1e-12
    if a <= eps and e <= eps:
        s, t = 0.0, 0.0
    elif a <= eps:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = sum(d1[i] * r[i] for i in range(3))
        if e <= eps:
            t, s = 0.0, min(1.0, max(0.0, -c / a))
        else:
            b = sum(d1[i] * d2[i] for i in range(3))
            denom = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom != 0.0 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    diff = [(p0[i] + d1[i] * s) - (q0[i] + d2[i] * t) for i in range(3)]
    return math.sqrt(sum(x * x for x in diff))


def capsule_clearance_check(
    offsets: Sequence[Sequence[float]],
    axes: Sequence[Sequence[float]],
    link_radii: Sequence[float],
    obs_p0: Sequence[float],
    obs_p1: Sequence[float],
    obs_r: float,
    *,
    min_clearance: float = 0.05,
    key: str = "q",
    use_native_rust: bool = True,
    required: bool = True,
) -> ConstraintCheck:
    """Whole-chain FK capsule clearance constraint (native Rust fast path + pure-stdlib fallback)."""
    n_joints = len(offsets)
    if n_joints == 0 or len(axes) != n_joints or len(link_radii) != n_joints:
        raise ValueError("capsule_clearance_check offsets, axes, and link_radii must match and be non-empty")

    def check(step: Mapping[str, Any]) -> float:
        q = _require_finite_vec(step, key, n_joints, required=required)
        if q is None:
            return math.inf
        if use_native_rust:
            try:
                from .rust_shim import NativeRTGateLib
                lib = NativeRTGateLib.get()
                if lib is not None and hasattr(lib._lib, "aetheris_rt_fk_min_clearance"):
                    clr = lib.fk_min_clearance(offsets, axes, q, link_radii, obs_p0, obs_p1, obs_r)
                    if math.isfinite(clr):
                        return clr - float(min_clearance)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
                _LOG.debug("Native Rust fk_min_clearance fallback to stdlib Rodrigues FK: %s", exc)
        # Exact pure-stdlib Rodrigues FK + capsule clearance fallback
        rot = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        pos = (0.0, 0.0, 0.0)
        pts = [pos]
        for off, ax, qi in zip(offsets, axes, q):
            c0 = _rodrigues_stdlib((1.0, 0.0, 0.0), ax, qi)
            c1 = _rodrigues_stdlib((0.0, 1.0, 0.0), ax, qi)
            c2 = _rodrigues_stdlib((0.0, 0.0, 1.0), ax, qi)
            r_j = ((c0[0], c1[0], c2[0]), (c0[1], c1[1], c2[1]), (c0[2], c1[2], c2[2]))
            rot = tuple(
                [sum(rot[r][k] * r_j[k][c] for k in range(3)) for c in range(3)]
                for r in range(3)
            )
            step_xyz = [sum(rot[r][k] * float(off[k]) for k in range(3)) for r in range(3)]
            pos = (pos[0] + step_xyz[0], pos[1] + step_xyz[1], pos[2] + step_xyz[2])
            pts.append(pos)
        min_clr = math.inf
        for i, rl in enumerate(link_radii):
            d = _segment_distance_stdlib(pts[i], pts[i + 1], obs_p0, obs_p1)
            min_clr = min(min_clr, d - (float(rl) + float(obs_r)))
        return min_clr - float(min_clearance)

    return check


def braking_tube_obstacle_check(
    obs_pos: Sequence[float],
    obs_radius: float,
    *,
    max_decel_mps2: float = 3.0,
    min_clearance: float = 0.05,
    pos_key: str = "pos",
    vel_key: str = "vel",
    required: bool = True,
) -> ConstraintCheck:
    """Discrete-time stopping-distance viability tube: d_obs(x) - v^2 / (2 * a_max) >= min_clearance."""
    c_obs = [float(v) for v in obs_pos]
    r_obs = float(obs_radius)
    a_max = float(max_decel_mps2)
    if not c_obs or a_max <= 0.0:
        raise ValueError("braking_tube_obstacle_check requires non-empty obs_pos and max_decel_mps2 > 0")

    def check(step: Mapping[str, Any]) -> float:
        p = _require_finite_vec(step, pos_key, len(c_obs), required=required)
        v = _require_finite_vec(step, vel_key, len(c_obs), required=required)
        if p is None or v is None:
            return math.inf
        dist = math.sqrt(sum((p[i] - c_obs[i]) ** 2 for i in range(len(c_obs)))) - r_obs
        speed_sq = sum(vi * vi for vi in v)
        braking_dist = speed_sq / (2.0 * a_max)
        return (dist - braking_dist) - float(min_clearance)

    return check


def self_collision_clearance_check(
    offsets: Sequence[Sequence[float]],
    axes: Sequence[Sequence[float]],
    link_radii: Sequence[float],
    *,
    min_clearance: float = 0.02,
    key: str = "q",
    use_native_rust: bool = True,
    required: bool = True,
) -> ConstraintCheck:
    """Whole-body non-adjacent link-pair self-collision clearance (Rust fast path + stdlib fallback)."""
    n_joints = len(offsets)
    if n_joints < 3 or len(axes) != n_joints or len(link_radii) != n_joints:
        raise ValueError("self_collision_clearance_check requires >= 3 matching joints")

    def check(step: Mapping[str, Any]) -> float:
        q = _require_finite_vec(step, key, n_joints, required=required)
        if q is None:
            return math.inf
        if use_native_rust:
            try:
                from .rust_shim import NativeRTGateLib

                lib = NativeRTGateLib.get()
                if lib is not None and hasattr(lib._lib, "aetheris_rt_fk_self_collision_clearance"):
                    clr = lib.fk_self_collision_clearance(offsets, axes, q, link_radii)
                    if math.isfinite(clr):
                        return clr - float(min_clearance)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
                _LOG.debug("Native Rust fk_self_collision_clearance fallback to stdlib Rodrigues FK: %s", exc)
        rot = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        pos = (0.0, 0.0, 0.0)
        pts = [pos]
        for off, ax, qi in zip(offsets, axes, q):
            c0 = _rodrigues_stdlib((1.0, 0.0, 0.0), ax, qi)
            c1 = _rodrigues_stdlib((0.0, 1.0, 0.0), ax, qi)
            c2 = _rodrigues_stdlib((0.0, 0.0, 1.0), ax, qi)
            r_j = ((c0[0], c1[0], c2[0]), (c0[1], c1[1], c2[1]), (c0[2], c1[2], c2[2]))
            rot = tuple([sum(rot[r][k] * r_j[k][c] for k in range(3)) for c in range(3)] for r in range(3))
            step_xyz = [sum(rot[r][k] * float(off[k]) for k in range(3)) for r in range(3)]
            pos = (pos[0] + step_xyz[0], pos[1] + step_xyz[1], pos[2] + step_xyz[2])
            pts.append(pos)
        min_clr = math.inf
        for i in range(n_joints):
            for j in range(i + 2, n_joints):
                d = _segment_distance_stdlib(pts[i], pts[i + 1], pts[j], pts[j + 1])
                min_clr = min(min_clr, d - (float(link_radii[i]) + float(link_radii[j])))
        return min_clr - float(min_clearance)

    return check


@dataclass
class ChunkStepVerdict:
    step_index: int
    abort: bool
    error: float
    q_hat: float
    action: str  # "continue" | "replan_abort"
    hold_action: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ChunkDriftMonitor:
    """Streaming mid-chunk conformal drift monitor (Gibbs-Candes ACI update).

    Tracks prediction vs. proprioception error at each step inside an action
    chunk; when error exceeds ``q_hat``, truncates the remaining chunk.
    """

    def __init__(
        self,
        *,
        initial_q_hat: float = 0.05,
        alpha: float = 0.1,
        gamma: float = 0.02,
        min_q_hat: float = 0.005,
    ) -> None:
        self.q_hat = float(initial_q_hat)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.min_q_hat = float(min_q_hat)
        self.aborts = 0
        self.steps = 0

    def step(
        self,
        step_index: int,
        expected_state: Sequence[float],
        observed_state: Sequence[float],
    ) -> ChunkStepVerdict:
        err = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(expected_state, observed_state)))
        threshold = self.q_hat
        abort = (not math.isfinite(err)) or (err > threshold)
        # Online ACI quantile adaptation
        miss = 1.0 if abort else 0.0
        self.q_hat = max(self.min_q_hat, self.q_hat + self.gamma * (miss - self.alpha))
        self.steps += 1
        if abort:
            self.aborts += 1
        return ChunkStepVerdict(
            step_index=step_index,
            abort=abort,
            error=err,
            q_hat=threshold,
            action="replan_abort" if abort else "continue",
        )


class LeRobotPolicyWrapper:
    """Drop-in wrapper around any chunked VLA/LeRobot policy using RIL + ChunkDriftMonitor."""

    def __init__(
        self,
        policy: Any,
        ril: RoboticsIntelligenceLayer,
        drift_monitor: Optional[ChunkDriftMonitor] = None,
    ) -> None:
        self.policy = policy
        self.ril = ril
        self.drift_monitor = drift_monitor or ChunkDriftMonitor()

    @staticmethod
    def blend_with_previous_chunk(
        prev_chunk: Sequence[Mapping[str, Any]],
        new_chunk: Sequence[Mapping[str, Any]],
        *,
        freeze_prefix: int = 1,
        decay: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """RTC-style asynchronous chunk cross-fading: keep frozen prefix, exponentially blend overlap."""
        old_list = [dict(s) for s in prev_chunk]
        new_list = [dict(s) for s in new_chunk]
        if not old_list or not new_list:
            return new_list
        n_freeze = max(0, min(int(freeze_prefix), len(old_list), len(new_list)))
        w_new_base = max(0.05, min(0.95, float(decay)))
        out: List[Dict[str, Any]] = []
        for idx, n_step in enumerate(new_list):
            if idx < n_freeze:
                out.append(dict(old_list[idx]))
                continue
            if idx < len(old_list):
                merged = dict(n_step)
                p_step = old_list[idx]
                w_new = min(1.0, w_new_base + (1.0 - w_new_base) * ((idx - n_freeze) / max(1, len(old_list) - n_freeze)))
                w_old = 1.0 - w_new
                for vec_key in ("q", "pos", "vel"):
                    pv = p_step.get(vec_key)
                    nv = n_step.get(vec_key)
                    if isinstance(pv, Sequence) and isinstance(nv, Sequence) and len(pv) == len(nv):
                        merged[vec_key] = [
                            w_old * float(a) + w_new * float(b) for a, b in zip(pv, nv)
                        ]
                out.append(merged)
            else:
                out.append(n_step)
        return out

    def propose_and_review(
        self,
        observation: Mapping[str, Any],
        *,
        state_observed_at_s: Optional[float],
        confidence: float = 0.9,
        novelty: float = 0.2,
        now_s: Optional[float] = None,
        inference_latency_s: float = 0.0,
        control_dt_s: float = 0.02,
        prev_action: Optional[Mapping[str, Any]] = None,
        max_step_delta: Optional[float] = None,
        prev_chunk: Optional[Sequence[Mapping[str, Any]]] = None,
        freeze_prefix: int = 0,
        ensemble_decay: float = 0.5,
    ) -> Dict[str, Any]:
        chunk = self.policy.select_action(observation)
        plan = [dict(step) if isinstance(step, Mapping) else step for step in (chunk if isinstance(chunk, (list, tuple)) else [chunk])]
        drop_n = 0
        if inference_latency_s > 0.0 and control_dt_s > 0.0 and len(plan) > 1:
            drop_n = min(len(plan) - 1, int(math.floor(float(inference_latency_s) / float(control_dt_s))))
            if drop_n > 0:
                plan = plan[drop_n:]

        if prev_chunk and plan and all(isinstance(s, dict) for s in plan):
            plan = self.blend_with_previous_chunk(
                prev_chunk, plan, freeze_prefix=freeze_prefix, decay=ensemble_decay
            )

        blended = bool(prev_chunk)
        if prev_action is not None and max_step_delta is not None and plan and isinstance(plan[0], dict):
            delta_lim = max(1e-6, float(max_step_delta))
            for vec_key in ("q", "pos"):
                if isinstance(prev_action.get(vec_key), Sequence) and isinstance(plan[0].get(vec_key), Sequence):
                    pv = [float(x) for x in prev_action[vec_key]]
                    nv = [float(x) for x in plan[0][vec_key]]
                    if len(pv) == len(nv):
                        clamped = []
                        for p0, n0 in zip(pv, nv):
                            diff = n0 - p0
                            if abs(diff) > delta_lim:
                                clamped.append(p0 + math.copysign(delta_lim, diff))
                                blended = True
                            else:
                                clamped.append(n0)
                        plan[0][vec_key] = clamped

        verdict = self.ril.review(
            plan,
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            novelty=novelty,
            needs_vision=("image" in observation or "pixels" in observation),
            now_s=now_s,
        )
        return {
            "admitted": verdict.admitted,
            "plan": plan if verdict.admitted else [],
            "dropped_stale_steps": drop_n,
            "blended_first_step": blended,
            "verdict": verdict.to_dict(),
        }

    def check_chunk_step(
        self,
        step_index: int,
        expected_state: Sequence[float],
        observed_state: Sequence[float],
        *,
        hold_action: Optional[Sequence[float]] = None,
    ) -> ChunkStepVerdict:
        ver = self.drift_monitor.step(step_index, expected_state, observed_state)
        if ver.abort:
            ver.hold_action = list(hold_action) if hold_action is not None else [0.0] * len(observed_state)
        return ver


def run_robo_cert(
    *,
    max_state_age_ms: float = 30.0,
    min_confidence: float = 0.6,
) -> Dict[str, Any]:
    """Run deterministic fault-injection certification scenarios and return audit report."""
    ril = RoboticsIntelligenceLayer(
        {
            "workspace": workspace_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            "human": keep_out_sphere([0.5, 0.5, 0.3], 0.1),
            "speed": speed_limit(1.0),
        },
        max_state_age_ms=max_state_age_ms,
        min_confidence=min_confidence,
    )
    nominal = [{"pos": [0.2, 0.2, 0.2], "vel": [0.1, 0.0, 0.0]}]
    scenarios: List[Dict[str, Any]] = []

    def _rec(name: str, passed: bool, detail: str) -> None:
        scenarios.append({"scenario": name, "passed": bool(passed), "detail": detail})

    v_ok = ril.review(nominal, state_observed_at_s=100.0, confidence=0.9, now_s=100.005)
    _rec("nominal_fresh_admit", v_ok.admitted and v_ok.action == "admit", v_ok.reason)

    v_stale = ril.review(nominal, state_observed_at_s=100.0, confidence=0.9, now_s=100.2)
    _rec("stale_lowstate_escalate", (not v_stale.admitted) and v_stale.action == "escalate", v_stale.reason)

    v_conf = ril.review(nominal, state_observed_at_s=100.0, confidence=0.25, now_s=100.005)
    _rec("low_confidence_abstain", (not v_conf.admitted) and v_conf.action == "escalate", v_conf.reason)

    v_oob = ril.review([{"pos": [0.5, 0.5, 0.3], "vel": [0.0, 0.0, 0.0]}], state_observed_at_s=100.0, confidence=0.9, now_s=100.005)
    _rec("keep_out_zone_reject", (not v_oob.admitted) and v_oob.action == "reject", ",".join(v_oob.violated_constraints))

    mon = ChunkDriftMonitor(initial_q_hat=0.05)
    c_ok = mon.step(0, [0.0, 0.0], [0.01, 0.0])
    c_abort = mon.step(1, [0.1, 0.0], [0.4, 0.0])
    _rec("mid_chunk_drift_abort", (not c_ok.abort) and c_abort.abort, f"step0={c_ok.action},step1={c_abort.action}")

    passed_count = sum(1 for s in scenarios if s["passed"])
    return {
        "ok": passed_count == len(scenarios),
        "passed": passed_count,
        "total": len(scenarios),
        "scenarios": scenarios,
        "flight_frames": ril.recorder.total_recorded,
        "last_flight_hash": ril.recorder.last_hash,
    }
