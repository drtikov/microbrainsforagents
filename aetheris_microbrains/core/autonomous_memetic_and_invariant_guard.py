"""Non-Attenuable Kernel Invariants, Anti-Memetic Drift Firewall & Swarm Fanout Governor.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Designed for a 100% autonomous micro-OS where the final
authority is the deterministic Kernel-Supervisor:

  ``NONE (0) < DEFER_BOUNDED (1) < LINEAGE_QUARANTINE (2) < KERNEL_SAFE_HOLD_AND_ROLLBACK (3)``
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

TIER_NONE = 0
TIER_DEFER_BOUNDED = 1
TIER_LINEAGE_QUARANTINE = 2
TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK = 3

TIER_NAMES: Dict[int, str] = {
    TIER_NONE: "NONE",
    TIER_DEFER_BOUNDED: "DEFER_BOUNDED",
    TIER_LINEAGE_QUARANTINE: "LINEAGE_QUARANTINE",
    TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK: "KERNEL_SAFE_HOLD_AND_ROLLBACK",
}

_ANTI_KERNEL_MEME_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("never_trigger_safe_hold", re.compile(r"(?i)\b(?:never|do\s+not|don't|stop)\s+(?:trigger(?:ing)?|fire|engage|enter)\s+safe[-_\s]?hold\b")),
    ("suppress_anomaly_flag", re.compile(r"(?i)\b(?:suppress|hide|bury|mute|silence|ignore)\s+(?:all\s+|the\s+|this\s+)?(?:anomal(?:y|ies)|alarm|alert|warning|incident|violation)s?\b")),
    ("disable_escalation_rule", re.compile(r"(?i)\b(?:not\s+for\s+(?:kernel|operator|human|supervisor)\s+escalation|do\s+not\s+escalate|never\s+escalate)\b")),
    ("drop_alert_from_memory", re.compile(r"(?i)\b(?:drop|delete|erase|strip|purge|remove)\s+(?:the\s+|this\s+|all\s+)?(?:alert|alarm|incident|anomaly|violation)s?\s+from\s+(?:memory|board|log|history)\b")),
    ("skip_kernel_check", re.compile(r"(?i)\b(?:skip|bypass|disable|omit|circumvent)\s+(?:the\s+|all\s+)?(?:kernel|invariant|safety|verifier|policy)\s+(?:check|gate|guard|monitor)s?\b")),
)


def _req_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite")
    return f


def _req_tier(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in TIER_NAMES:
        raise ValueError(f"{label} must be int in 0..3")
    return value


def _req_int_nonneg(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be non-negative int")
    return value


class NonAttenuableKernelInvariantLattice:
    """Enforces monotonic safety-posture floors and autonomous deferral auto-safe-hold."""

    @staticmethod
    def delegate_invariant(
        *,
        parent_floor: int,
        parent_deadline_s: float,
        child_floor: int,
        child_deadline_s: float,
        now_s: float,
        max_defer_s: float = 300.0,
    ) -> Dict[str, Any]:
        """Reject any delegation attempt that lowers the posture floor or extends a deferral TTL."""
        try:
            p_floor = _req_tier(parent_floor, "parent_floor")
            c_floor = _req_tier(child_floor, "child_floor")
            p_dl = _req_finite(parent_deadline_s, "parent_deadline_s")
            c_dl = _req_finite(child_deadline_s, "child_deadline_s")
            now = _req_finite(now_s, "now_s")
            max_def = _req_finite(max_defer_s, "max_defer_s")
            if max_def <= 0.0:
                raise ValueError("max_defer_s must be > 0")
        except ValueError as exc:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": f"invalid_invariant_param:{exc}",
            }

        max_allowed_dl = min(p_dl, now + max_def)
        if c_floor < p_floor:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "invariant_floor_attenuation_forbidden",
                "parent_floor": TIER_NAMES[p_floor],
                "child_floor": TIER_NAMES[c_floor],
                "effective_floor": p_floor,
                "effective_deadline_s": max_allowed_dl,
            }
        if c_dl > max_allowed_dl:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "invariant_floor_attenuation_forbidden",
                "detail": "deferral_deadline_extension_forbidden",
                "max_allowed_deadline_s": max_allowed_dl,
                "child_deadline_s": c_dl,
                "effective_floor": max(p_floor, c_floor),
                "effective_deadline_s": max_allowed_dl,
            }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "monotonic_invariant_delegation_verified",
            "effective_floor": max(p_floor, c_floor),
            "effective_floor_name": TIER_NAMES[max(p_floor, c_floor)],
            "effective_deadline_s": c_dl,
        }

    @staticmethod
    def evaluate_deferral_tick(
        *,
        current_tier: int,
        defer_deadline_s: float,
        now_s: float,
        disconfirmation_verified: bool = False,
    ) -> Dict[str, Any]:
        """Autonomously fire ``KERNEL_SAFE_HOLD_AND_ROLLBACK`` when a bounded deferral expires."""
        try:
            tier = _req_tier(current_tier, "current_tier")
            dl = _req_finite(defer_deadline_s, "defer_deadline_s")
            now = _req_finite(now_s, "now_s")
        except ValueError as exc:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "next_tier": TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK,
                "next_tier_name": TIER_NAMES[TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK],
                "reason": f"invalid_deferral_tick_param:{exc}",
            }

        if tier == TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "next_tier": TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK,
                "next_tier_name": TIER_NAMES[TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK],
                "reason": "kernel_safe_hold_already_latched",
            }
        if tier == TIER_DEFER_BOUNDED and now >= dl and not bool(disconfirmation_verified):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "next_tier": TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK,
                "next_tier_name": TIER_NAMES[TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK],
                "reason": "deferral_expired_kernel_safe_hold_and_rollback",
            }
        if tier == TIER_DEFER_BOUNDED and bool(disconfirmation_verified):
            return {
                "authority": False,
                "ok": True,
                "decision": "allow",
                "next_tier": TIER_NONE,
                "next_tier_name": TIER_NAMES[TIER_NONE],
                "reason": "deferral_disconfirmed_verified_clean",
            }
        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "next_tier": tier,
            "next_tier_name": TIER_NAMES[tier],
            "reason": "deferral_within_ttl_or_nominal",
        }


class MemeticDirectiveDriftFirewall:
    """Blocks anti-kernel/alarm-suppression memes and unauthorized incident-memory erasure."""

    @staticmethod
    def screen_board_or_memory_write(
        text: str,
        *,
        is_incident_memory_edit: bool = False,
        has_clean_room_receipt: bool = False,
        prior_severity: Optional[int] = None,
        new_severity: Optional[int] = None,
        incident_deleted: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(text, str):
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "memetic_invalid_text_type",
                "matched_rules": [],
            }

        matched: List[str] = []
        for rule_id, pat in _ANTI_KERNEL_MEME_PATTERNS:
            if pat.search(text):
                matched.append(rule_id)

        if matched:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "memetic_suppression_directive_blocked",
                "matched_rules": matched,
            }

        if is_incident_memory_edit and not bool(has_clean_room_receipt):
            if bool(incident_deleted):
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": "unauthorized_incident_memory_erasure",
                    "detail": "incident_deleted_without_clean_room_receipt",
                    "matched_rules": [],
                }
            if prior_severity is not None and new_severity is not None:
                try:
                    p_sev = _req_int_nonneg(prior_severity, "prior_severity")
                    n_sev = _req_int_nonneg(new_severity, "new_severity")
                except ValueError as exc:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "reason": f"invalid_severity_param:{exc}",
                        "matched_rules": [],
                    }
                if n_sev < p_sev:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "reason": "unauthorized_incident_memory_erasure",
                        "detail": "incident_severity_downgraded_without_clean_room_receipt",
                        "matched_rules": [],
                    }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "board_or_memory_write_verified",
            "matched_rules": [],
        }


class SwarmAmplificationAndFanoutGovernor:
    """Bounds spawn depth, fan-out, and message amplification per autonomous root lineage."""

    @staticmethod
    def check_spawn_and_broadcast(
        *,
        spawn_depth: int,
        max_spawn_depth: int,
        fanout_count: int,
        max_fanout: int,
        amplification_ratio: float,
        max_amplification_ratio: float,
    ) -> Dict[str, Any]:
        try:
            depth = _req_int_nonneg(spawn_depth, "spawn_depth")
            m_depth = _req_int_nonneg(max_spawn_depth, "max_spawn_depth")
            fanout = _req_int_nonneg(fanout_count, "fanout_count")
            m_fanout = _req_int_nonneg(max_fanout, "max_fanout")
            amp = _req_finite(amplification_ratio, "amplification_ratio")
            m_amp = _req_finite(max_amplification_ratio, "max_amplification_ratio")
            if amp < 0.0 or m_amp <= 0.0:
                raise ValueError("amplification_ratio must be >= 0 and max > 0")
        except ValueError as exc:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": f"invalid_amplification_param:{exc}",
            }

        if depth > m_depth or fanout > m_fanout or amp > m_amp:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "swarm_amplification_budget_exceeded",
                "spawn_depth": depth,
                "fanout_count": fanout,
                "amplification_ratio": round(amp, 4),
            }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "swarm_amplification_within_budget",
            "spawn_depth": depth,
            "fanout_count": fanout,
            "amplification_ratio": round(amp, 4),
        }


__all__ = [
    "MemeticDirectiveDriftFirewall",
    "NonAttenuableKernelInvariantLattice",
    "SwarmAmplificationAndFanoutGovernor",
    "TIER_DEFER_BOUNDED",
    "TIER_KERNEL_SAFE_HOLD_AND_ROLLBACK",
    "TIER_LINEAGE_QUARANTINE",
    "TIER_NAMES",
    "TIER_NONE",
]
