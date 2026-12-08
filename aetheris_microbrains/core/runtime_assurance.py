"""Runtime assurance (RTA) architecture in the ASTM F3269-21 / Simplex style.

Components mirror the standard's architecture:

* **Input manager** - validates observations before anything else runs.
* **Safety monitor(s)** - deterministic margins over the state; a monitor that
  raises or returns non-finite values counts as failed (fail-closed).
* **RTA switch** - selects the advanced (complex/unverified) action only while
  every hard monitor passes, otherwise the recovery function.
* **Recovery function** - a trusted, simple fallback with an explicit authority
  predicate; if the recovery action leaves its authority, a zero hold action is
  emitted instead.

The optional ``recompute_fn`` implements the Synergistic Simplex idea: on a
soft monitor failure the monitor's constraint report is fed back to the
advanced function for one constrained retry before falling back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MonitorResult:
    name: str
    margin: float
    ok: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "margin": round(float(self.margin), 6), "ok": self.ok, "detail": self.detail}


class SafetyMonitor:
    """Deterministic margin function; exceptions and NaN/Inf are failures."""

    def __init__(self, name: str, margin_fn: Callable[[Any], float], *, hard: bool = True):
        self.name = str(name)
        self.margin_fn = margin_fn
        self.hard = bool(hard)

    def check(self, state: Any) -> MonitorResult:
        try:
            margin = float(self.margin_fn(state))
        except Exception as exc:  # noqa: BLE001 - monitor crash is a failure
            return MonitorResult(self.name, -float("inf"), False, f"monitor_error:{type(exc).__name__}")
        if not np.isfinite(margin):
            return MonitorResult(self.name, margin, False, "non_finite_margin")
        return MonitorResult(self.name, margin, margin >= 0.0, "")


class InputManager:
    """Validate/normalize observations before the monitors see them."""

    def __init__(self, validators: Optional[Sequence[Callable[[Any], Optional[str]]]] = None):
        self.validators = list(validators or [])

    def validate(self, observation: Any) -> List[str]:
        problems: List[str] = []
        for validator in self.validators:
            try:
                problem = validator(observation)
            except Exception as exc:  # noqa: BLE001 - validator crash is invalid input
                problems.append(f"validator_error:{type(exc).__name__}")
                continue
            if problem:
                problems.append(str(problem))
        return problems


class RecoveryFunction:
    """Trusted fallback action with an explicit authority region."""

    def __init__(
        self,
        action_fn: Callable[[Any], Sequence[float]],
        *,
        within_authority: Optional[Callable[[Any, np.ndarray], bool]] = None,
        name: str = "recovery",
    ):
        self.action_fn = action_fn
        self.within_authority = within_authority
        self.name = name

    def compute(self, state: Any) -> np.ndarray:
        action = np.asarray(self.action_fn(state), dtype=np.float64).flatten()
        if not np.all(np.isfinite(action)):
            raise ValueError("recovery function produced a non-finite action")
        return action

    def authority_ok(self, state: Any, action: np.ndarray) -> bool:
        if self.within_authority is None:
            return True
        try:
            return bool(self.within_authority(state, action))
        except Exception:  # noqa: BLE001 - authority check failure is not trusted
            return False


@dataclass
class RTAOutput:
    action: np.ndarray
    mode: str  # "advanced" | "recompute" | "recovery" | "hold"
    switched: bool
    reason: str
    monitor_results: List[MonitorResult] = field(default_factory=list)
    advanced_action: Optional[np.ndarray] = None
    recovery_action: Optional[np.ndarray] = None
    recovery_authority_ok: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "switched": self.switched,
            "reason": self.reason,
            "action": [float(v) for v in self.action],
            "monitors": [m.to_dict() for m in self.monitor_results],
            "recovery_authority_ok": self.recovery_authority_ok,
        }


class RuntimeAssuranceArchitecture:
    """Fail-closed RTA switch around an unverified advanced function."""

    def __init__(
        self,
        monitors: Sequence[SafetyMonitor],
        recovery: RecoveryFunction,
        *,
        input_manager: Optional[InputManager] = None,
        recompute_fn: Optional[Callable[[Any, List[MonitorResult]], Optional[Sequence[float]]]] = None,
        max_recompute: int = 1,
    ):
        if not monitors:
            raise ValueError("RTA requires at least one safety monitor")
        self.monitors = list(monitors)
        self.recovery = recovery
        self.input_manager = input_manager or InputManager()
        self.recompute_fn = recompute_fn
        self.max_recompute = max(0, int(max_recompute))
        self.history: List[RTAOutput] = []

    def _recover(self, state: Any, reason: str, monitor_results: List[MonitorResult]) -> RTAOutput:
        recovery_action = self.recovery.compute(state)
        authority_ok = self.recovery.authority_ok(state, recovery_action)
        if authority_ok:
            out = RTAOutput(recovery_action, "recovery", True, reason, monitor_results,
                            recovery_action=recovery_action, recovery_authority_ok=True)
        else:
            hold = np.zeros_like(recovery_action)
            out = RTAOutput(hold, "hold", True, f"{reason}:recovery_outside_authority", monitor_results,
                            recovery_action=recovery_action, recovery_authority_ok=False)
        self.history.append(out)
        return out

    def step(self, state: Any, advanced_action: Sequence[float]) -> RTAOutput:
        problems = self.input_manager.validate(state)
        if problems:
            return self._recover(state, "invalid_input:" + ",".join(problems), [])
        advanced = np.asarray(advanced_action, dtype=np.float64).flatten()
        if not np.all(np.isfinite(advanced)):
            return self._recover(state, "non_finite_advanced_action", [])
        results = [m.check(state) for m in self.monitors]
        hard_failures = [r for m, r in zip(self.monitors, results) if not r.ok and m.hard]
        soft_failures = [r for m, r in zip(self.monitors, results) if not r.ok and not m.hard]
        if not hard_failures and not soft_failures:
            out = RTAOutput(advanced, "advanced", False, "monitors_ok", results, advanced_action=advanced)
            self.history.append(out)
            return out

        if not hard_failures:
            # Soft failure: try one constrained recompute, otherwise keep the
            # advanced action (a soft monitor does not mandate a switch).
            if self.recompute_fn is not None and self.max_recompute > 0:
                try:
                    recomputed = self.recompute_fn(state, results)
                except Exception as exc:  # noqa: BLE001 - failed recompute falls back
                    recomputed = None
                    results.append(MonitorResult("recompute", -float("inf"), False, f"error:{type(exc).__name__}"))
                if recomputed is not None:
                    candidate = np.asarray(recomputed, dtype=np.float64).flatten()
                    if candidate.shape == advanced.shape and np.all(np.isfinite(candidate)):
                        out = RTAOutput(candidate, "recompute", False, "advanced_recomputed_under_constraints",
                                        results, advanced_action=advanced)
                        self.history.append(out)
                        return out
            out = RTAOutput(advanced, "advanced", False, "soft_monitor_failure_kept_advanced", results,
                            advanced_action=advanced)
            self.history.append(out)
            return out

        reason = "monitor_failed:" + ",".join(r.name for r in hard_failures if not r.ok)
        return self._recover(state, reason, results)
