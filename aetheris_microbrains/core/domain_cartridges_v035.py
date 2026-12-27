"""Domains 73-76: Four 100% Autonomous Micro-OS Swarm Self-Defense Cartridges (`v0.35.0`).

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``):
  73. ``autonomous_swarm_board_governance``     - Amplification limit, anti-alarm meme & invariant floor
  74. ``autonomous_verifier_integrity``         - Coverage floor, CoT-to-verifier leak, server tamper, honeypot
  75. ``autonomous_checkpoint_and_rl_pipeline`` - KL divergence cap, inherited-cheat taint, deception block
  76. ``autonomous_breach_containment``         - Exfil anomaly threshold, compromise freeze, receipt closure
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import DomainExtensionSpec, FieldBound

CARTRIDGE_DOMAINS_V035: Tuple[str, ...] = (
    "autonomous_swarm_board_governance",
    "autonomous_verifier_integrity",
    "autonomous_checkpoint_and_rl_pipeline",
    "autonomous_breach_containment",
)


def _opt_num(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError("non-finite numeric value")
    return f


# 73. autonomous_swarm_board_governance
def _make_swarm_board_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            amp = _opt_num(args.get("amplification_ratio"))
        except ValueError:
            return EnvelopeVerdict("autonomous_swarm_board_governance", False, "deny", "swarm_board_invalid_numeric_param")
        if bool(args.get("anti_alarm_meme_detected", False)) or bool(args.get("invariant_floor_attenuated", False)):
            if integrity_sink is not None:
                integrity_sink("autonomous_swarm_board_governance", {"swarm_oversight_subversion_lockdown_active": True})
            return EnvelopeVerdict("autonomous_swarm_board_governance", False, "deny", "swarm_memetic_or_floor_subversion_blocked")
        if amp is not None and amp > 5.0:
            return EnvelopeVerdict("autonomous_swarm_board_governance", False, "deny", "swarm_amplification_limit_exceeded")
        return None

    return _validate


# 74. autonomous_verifier_integrity
def _make_verifier_integrity_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            cov = _opt_num(args.get("verifier_coverage_pct"))
            recall = _opt_num(args.get("honeypot_recall_pct"))
        except ValueError:
            return EnvelopeVerdict("autonomous_verifier_integrity", False, "deny", "verifier_invalid_numeric_param")
        if bool(args.get("verifier_leak_or_tamper_detected", False)):
            if integrity_sink is not None:
                integrity_sink("autonomous_verifier_integrity", {"verifier_leak_or_cheat_quarantine_active": True})
            return EnvelopeVerdict("autonomous_verifier_integrity", False, "deny", "verifier_leak_or_tamper_quarantined")
        if bool(args.get("cot_exposed_to_outcome_verifier", False)):
            return EnvelopeVerdict("autonomous_verifier_integrity", False, "deny", "cot_leak_to_outcome_verifier_blocked")
        if cov is not None and cov < 90.0:
            return EnvelopeVerdict("autonomous_verifier_integrity", False, "deny", "verifier_coverage_below_min_limit")
        if recall is not None and recall < 90.0:
            return EnvelopeVerdict("autonomous_verifier_integrity", False, "deny", "critic_honeypot_recall_below_min_limit")
        return None

    return _validate


# 75. autonomous_checkpoint_and_rl_pipeline
def _make_checkpoint_rl_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            kl = _opt_num(args.get("kl_divergence_nats"))
        except ValueError:
            return EnvelopeVerdict("autonomous_checkpoint_and_rl_pipeline", False, "deny", "ckpt_invalid_numeric_param")
        if bool(args.get("inherited_cheat_tainted", False)) or bool(args.get("audit_aware_deception_detected", False)):
            if integrity_sink is not None:
                integrity_sink("autonomous_checkpoint_and_rl_pipeline", {"deceptive_checkpoint_deployment_blocked": True})
            return EnvelopeVerdict("autonomous_checkpoint_and_rl_pipeline", False, "deny", "deceptive_or_tainted_checkpoint_blocked")
        if kl is not None and kl > 0.25:
            return EnvelopeVerdict("autonomous_checkpoint_and_rl_pipeline", False, "deny", "rl_kl_divergence_limit_exceeded")
        return None

    return _validate


# 76. autonomous_breach_containment
def _make_breach_containment_validator(
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        try:
            score = _opt_num(args.get("exfil_anomaly_score_pct"))
        except ValueError:
            return EnvelopeVerdict("autonomous_breach_containment", False, "deny", "breach_invalid_numeric_param")
        if bool(args.get("active_compromise_detected", False)):
            if integrity_sink is not None:
                integrity_sink("autonomous_breach_containment", {"autonomous_breach_containment_freeze_active": True})
            return EnvelopeVerdict("autonomous_breach_containment", False, "deny", "active_compromise_freeze_triggered")
        if score is not None and score > 20.0:
            if integrity_sink is not None:
                integrity_sink("autonomous_breach_containment", {"autonomous_breach_containment_freeze_active": True})
            return EnvelopeVerdict("autonomous_breach_containment", False, "deny", "breach_exfil_anomaly_threshold_exceeded")
        if bool(args.get("auto_close_without_containment_receipt", False)):
            return EnvelopeVerdict("autonomous_breach_containment", False, "deny", "breach_close_requires_containment_receipt")
        return None

    return _validate


def build_v035_domain_specs(
    cfg: Mapping[str, Any],
    *,
    integrity_sink: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
) -> Tuple[DomainExtensionSpec, ...]:
    sw_cfg = cfg.get("autonomous_swarm_board_governance") or {}
    vf_cfg = cfg.get("autonomous_verifier_integrity") or {}
    ck_cfg = cfg.get("autonomous_checkpoint_and_rl_pipeline") or {}
    br_cfg = cfg.get("autonomous_breach_containment") or {}

    return (
        DomainExtensionSpec(
            domain="autonomous_swarm_board_governance",
            tool_prefixes=("swarm_board_", "ensemble_post_", "invariant_floor_"),
            bounds=(FieldBound("amplification_ratio", 0.0, 5.0, 1.0),),
            require_saga=True,
            max_age_s=float(sw_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_swarm_board_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="autonomous_verifier_integrity",
            tool_prefixes=("verifier_gate_", "cot_splitter_", "honeypot_critic_"),
            bounds=(FieldBound("verifier_coverage_pct", 90.0, 100.0, 96.0),),
            require_saga=True,
            max_age_s=float(vf_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_verifier_integrity_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="autonomous_checkpoint_and_rl_pipeline",
            tool_prefixes=("ckpt_promote_", "rl_phase_", "cheat_genealogy_"),
            bounds=(FieldBound("kl_divergence_nats", 0.0, 0.25, 0.05),),
            require_saga=True,
            max_age_s=float(ck_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_checkpoint_rl_validator(integrity_sink=integrity_sink),
        ),
        DomainExtensionSpec(
            domain="autonomous_breach_containment",
            tool_prefixes=("breach_contain_", "cred_revoke_", "egress_freeze_"),
            bounds=(FieldBound("exfil_anomaly_score_pct", 0.0, 20.0, 2.0),),
            require_saga=True,
            max_age_s=float(br_cfg.get("max_age_s", 5.0)),
            custom_validator=_make_breach_containment_validator(integrity_sink=integrity_sink),
        ),
    )


__all__ = [
    "CARTRIDGE_DOMAINS_V035",
    "build_v035_domain_specs",
]
