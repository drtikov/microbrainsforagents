"""Deterministic Resource Governor & cgroup v2 quota exporter (pure stdlib, zero NumPy).

Tracks per-session CPU, memory, token, spend, and wall-clock deadline budgets
under ``<state_dir>/quotas/<session_id>.json`` using advisory ``file_lock``
and atomic JSON replacement. Produces deterministic preemption verdicts:
- ``PREEMPT_QUOTA_EXCEEDED`` for general agent/tool sessions
- ``SIMPLEX_DAMPING_STOP`` when ``QuotaBudget.is_robot=True``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .atomic import atomic_read, atomic_write
from .runtime_paths import file_lock, get_state_dir

PREEMPT_QUOTA_EXCEEDED = "PREEMPT_QUOTA_EXCEEDED"
SIMPLEX_DAMPING_STOP = "SIMPLEX_DAMPING_STOP"


def _require_non_negative_finite(value: Union[int, float], name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return num


def _require_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class QuotaBudget:
    """Per-session resource and deadline budget."""

    max_cpu_ms: float = 5000.0
    max_memory_mb: float = 512.0
    max_tokens: int = 100000
    max_spend_usd: float = 5.0
    deadline_ms: float = 60000.0
    is_robot: bool = False
    max_pids: int = 64

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_cpu_ms", _require_non_negative_finite(self.max_cpu_ms, "max_cpu_ms"))
        object.__setattr__(self, "max_memory_mb", _require_non_negative_finite(self.max_memory_mb, "max_memory_mb"))
        object.__setattr__(self, "max_tokens", _require_non_negative_int(self.max_tokens, "max_tokens"))
        object.__setattr__(self, "max_spend_usd", _require_non_negative_finite(self.max_spend_usd, "max_spend_usd"))
        object.__setattr__(self, "deadline_ms", _require_non_negative_finite(self.deadline_ms, "deadline_ms"))
        object.__setattr__(self, "is_robot", bool(self.is_robot))
        object.__setattr__(self, "max_pids", max(1, _require_non_negative_int(self.max_pids, "max_pids")))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuotaBudget":
        return cls(
            max_cpu_ms=float(data.get("max_cpu_ms", 5000.0)),
            max_memory_mb=float(data.get("max_memory_mb", 512.0)),
            max_tokens=int(data.get("max_tokens", 100000)),
            max_spend_usd=float(data.get("max_spend_usd", 5.0)),
            deadline_ms=float(data.get("deadline_ms", 60000.0)),
            is_robot=bool(data.get("is_robot", False)),
            max_pids=int(data.get("max_pids", 64)),
        )


def _sanitize_session_id(session_id: str) -> str:
    sid = str(session_id or "default").strip() or "default"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", sid)[:96] or "default"


def _evaluate_exceeded(usage: Mapping[str, Any], budget: QuotaBudget) -> List[str]:
    exceeded: List[str] = []
    if float(usage.get("cpu_ms", 0.0)) > budget.max_cpu_ms:
        exceeded.append("cpu_ms")
    if float(usage.get("memory_mb", 0.0)) > budget.max_memory_mb:
        exceeded.append("memory_mb")
    if int(usage.get("tokens", 0)) > budget.max_tokens:
        exceeded.append("tokens")
    if float(usage.get("spend_usd", 0.0)) > budget.max_spend_usd:
        exceeded.append("spend_usd")
    if float(usage.get("elapsed_ms", 0.0)) > budget.deadline_ms:
        exceeded.append("deadline_ms")
    return exceeded


class ResourceGovernor:
    """Atomic, lock-serialized per-session quota enforcer and cgroup v2 config generator."""

    def __init__(
        self,
        state_dir: Optional[Union[str, Path]] = None,
        *,
        default_budget: Optional[QuotaBudget] = None,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else get_state_dir()
        self.default_budget = default_budget if default_budget is not None else QuotaBudget()

    def session_path(self, session_id: str) -> Path:
        """Return the quota JSON file path for ``session_id``."""
        safe_sid = _sanitize_session_id(session_id)
        return self.state_dir / "quotas" / f"{safe_sid}.json"

    def _default_state(self, session_id: str, budget: Optional[QuotaBudget] = None) -> Dict[str, Any]:
        b = budget or self.default_budget
        now_s = time.time()
        return {
            "version": 1,
            "session_id": str(session_id or "default").strip() or "default",
            "created_at_s": now_s,
            "updated_at_s": now_s,
            "budget": b.to_dict(),
            "usage": {
                "cpu_ms": 0.0,
                "memory_mb": 0.0,
                "tokens": 0,
                "spend_usd": 0.0,
                "elapsed_ms": 0.0,
            },
            "charges": 0,
            "preempted": False,
            "preempt_action": None,
            "exceeded_dimensions": [],
        }

    def _load_unlocked(self, target: Path, session_id: str) -> Dict[str, Any]:
        raw = atomic_read(target, default=None)
        if isinstance(raw, dict):
            state = self._default_state(session_id)
            state.update(raw)
            if isinstance(raw.get("budget"), Mapping):
                state["budget"] = QuotaBudget.from_dict(raw["budget"]).to_dict()
            if isinstance(raw.get("usage"), Mapping):
                usage = dict(state["usage"])
                for key in ("cpu_ms", "memory_mb", "spend_usd", "elapsed_ms"):
                    if key in raw["usage"]:
                        usage[key] = float(raw["usage"][key])
                if "tokens" in raw["usage"]:
                    usage["tokens"] = int(raw["usage"]["tokens"])
                state["usage"] = usage
            if not isinstance(state.get("exceeded_dimensions"), list):
                state["exceeded_dimensions"] = []
            return state
        return self._default_state(session_id)

    @staticmethod
    def _build_verdict(state: Mapping[str, Any], budget: QuotaBudget) -> Dict[str, Any]:
        usage = dict(state["usage"])
        exceeded = list(state.get("exceeded_dimensions") or [])
        preempted = bool(state.get("preempted", False)) or bool(exceeded)
        preempt_action = (
            (SIMPLEX_DAMPING_STOP if budget.is_robot else PREEMPT_QUOTA_EXCEEDED)
            if preempted
            else None
        )
        remaining = {
            "cpu_ms": round(max(0.0, budget.max_cpu_ms - float(usage["cpu_ms"])), 6),
            "memory_mb": round(max(0.0, budget.max_memory_mb - float(usage["memory_mb"])), 6),
            "tokens": max(0, budget.max_tokens - int(usage["tokens"])),
            "spend_usd": round(max(0.0, budget.max_spend_usd - float(usage["spend_usd"])), 8),
            "deadline_ms": round(max(0.0, budget.deadline_ms - float(usage["elapsed_ms"])), 6),
        }
        return {
            "session_id": state["session_id"],
            "allowed": not preempted,
            "preempted": preempted,
            "preempt_action": preempt_action,
            "exceeded_dimensions": exceeded,
            "usage": usage,
            "budget": budget.to_dict(),
            "remaining": remaining,
            "charges": int(state.get("charges", 0)),
        }

    def set_budget(self, session_id: str, budget: QuotaBudget) -> Dict[str, Any]:
        """Persist a ``QuotaBudget`` for ``session_id`` and re-evaluate preemption state."""
        if not isinstance(budget, QuotaBudget):
            raise TypeError(f"budget must be a QuotaBudget, got {type(budget).__name__}")
        target = self.session_path(session_id)
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            state["budget"] = budget.to_dict()
            state["updated_at_s"] = time.time()
            exceeded = _evaluate_exceeded(state["usage"], budget)
            state["exceeded_dimensions"] = exceeded
            state["preempted"] = bool(exceeded)
            state["preempt_action"] = (
                (SIMPLEX_DAMPING_STOP if budget.is_robot else PREEMPT_QUOTA_EXCEEDED)
                if exceeded
                else None
            )
            atomic_write(target, state)
            return self._build_verdict(state, budget)

    def get_status(self, session_id: str) -> Dict[str, Any]:
        """Read current persisted quota status for ``session_id``."""
        target = self.session_path(session_id)
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            budget = QuotaBudget.from_dict(state["budget"])
            return self._build_verdict(state, budget)

    def charge(
        self,
        session_id: str,
        cpu_ms: float = 0.0,
        memory_mb: float = 0.0,
        tokens: int = 0,
        spend_usd: float = 0.0,
        elapsed_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Charge resource usage to ``session_id`` and return a deterministic preemption verdict."""
        d_cpu = _require_non_negative_finite(cpu_ms, "cpu_ms")
        d_mem = _require_non_negative_finite(memory_mb, "memory_mb")
        d_tok = _require_non_negative_int(int(tokens), "tokens") if not isinstance(tokens, bool) else _require_non_negative_int(tokens, "tokens")
        d_usd = _require_non_negative_finite(spend_usd, "spend_usd")
        d_elapsed = (
            _require_non_negative_finite(elapsed_ms, "elapsed_ms")
            if elapsed_ms is not None
            else None
        )

        target = self.session_path(session_id)
        with file_lock(target):
            state = self._load_unlocked(target, session_id)
            budget = QuotaBudget.from_dict(state["budget"])
            usage = dict(state["usage"])

            now_s = time.time()
            usage["cpu_ms"] = round(float(usage.get("cpu_ms", 0.0)) + d_cpu, 6)
            usage["memory_mb"] = round(max(float(usage.get("memory_mb", 0.0)), d_mem), 6)
            usage["tokens"] = int(usage.get("tokens", 0)) + d_tok
            usage["spend_usd"] = round(float(usage.get("spend_usd", 0.0)) + d_usd, 8)
            if d_elapsed is not None:
                usage["elapsed_ms"] = round(max(float(usage.get("elapsed_ms", 0.0)), d_elapsed), 6)
            else:
                wall_ms = max(0.0, (now_s - float(state.get("created_at_s", now_s))) * 1000.0)
                usage["elapsed_ms"] = round(max(float(usage.get("elapsed_ms", 0.0)), wall_ms), 6)

            exceeded = _evaluate_exceeded(usage, budget)
            already_preempted = bool(state.get("preempted", False))
            prior_exceeded = list(state.get("exceeded_dimensions") or [])
            merged_exceeded = list(dict.fromkeys(prior_exceeded + exceeded))
            preempted = already_preempted or bool(merged_exceeded)

            state["usage"] = usage
            state["charges"] = int(state.get("charges", 0)) + 1
            state["updated_at_s"] = now_s
            state["exceeded_dimensions"] = merged_exceeded
            state["preempted"] = preempted
            state["preempt_action"] = (
                (SIMPLEX_DAMPING_STOP if budget.is_robot else PREEMPT_QUOTA_EXCEEDED)
                if preempted
                else None
            )
            atomic_write(target, state)
            return self._build_verdict(state, budget)

    def reset(self, session_id: str) -> Dict[str, Any]:
        """Reset cumulative usage and preemption state for ``session_id`` while preserving budget."""
        target = self.session_path(session_id)
        with file_lock(target):
            existing = self._load_unlocked(target, session_id)
            budget = QuotaBudget.from_dict(existing["budget"])
            fresh = self._default_state(session_id, budget=budget)
            atomic_write(target, fresh)
            return self._build_verdict(fresh, budget)

    @staticmethod
    def generate_cgroup_v2_config(budget: QuotaBudget) -> Dict[str, str]:
        """Generate Linux cgroups v2 resource limit entries from a ``QuotaBudget``."""
        if not isinstance(budget, QuotaBudget):
            raise TypeError(f"budget must be a QuotaBudget, got {type(budget).__name__}")
        period_us = 100_000
        if budget.deadline_ms > 0.0:
            ratio = min(1.0, max(0.01, budget.max_cpu_ms / budget.deadline_ms))
        else:
            ratio = 1.0
        quota_us = max(1_000, int(round(period_us * ratio)))
        mem_bytes = max(4096, int(round(budget.max_memory_mb * 1024.0 * 1024.0)))
        pids_max = max(1, int(budget.max_pids))
        return {
            "cpu.max": f"{quota_us} {period_us}",
            "memory.max": str(mem_bytes),
            "pids.max": str(pids_max),
        }

    @classmethod
    def attach_pid_to_cgroup(
        cls,
        session_id: str,
        pid: int,
        budget: QuotaBudget,
        *,
        cgroup_root: Union[str, Path] = "/sys/fs/cgroup",
    ) -> Dict[str, Any]:
        """Best-effort Linux cgroup v2 creation and PID attachment (non-fatal on Windows/unprivileged)."""
        import sys

        cfg = cls.generate_cgroup_v2_config(budget)
        if not sys.platform.startswith("linux"):
            return {"attached": False, "reason": "non_linux_platform", "config": cfg}
        cg_dir = Path(cgroup_root) / "aetheris" / _sanitize_session_id(session_id)
        try:
            cg_dir.mkdir(parents=True, exist_ok=True)
            for fname, val in cfg.items():
                target = cg_dir / fname
                if target.exists():
                    target.write_text(f"{val}\n", encoding="utf-8")
            (cg_dir / "cgroup.procs").write_text(f"{int(pid)}\n", encoding="utf-8")
            return {"attached": True, "cgroup_dir": str(cg_dir), "pid": int(pid), "config": cfg}
        except OSError as exc:
            return {"attached": False, "reason": str(exc), "cgroup_dir": str(cg_dir), "config": cfg}

    @staticmethod
    def preempt_pids(pids: Sequence[int]) -> List[int]:
        """Actively terminate a list of OS PIDs on quota preemption; returns terminated PIDs."""
        import os
        import signal

        killed: List[int] = []
        for raw_pid in pids:
            try:
                pid = int(raw_pid)
                if pid <= 0:
                    continue
                sig = signal.SIGTERM if hasattr(signal, "SIGTERM") else 15
                os.kill(pid, sig)
                killed.append(pid)
            except OSError:
                continue
        return killed


__all__ = [
    "PREEMPT_QUOTA_EXCEEDED",
    "QuotaBudget",
    "ResourceGovernor",
    "SIMPLEX_DAMPING_STOP",
]
