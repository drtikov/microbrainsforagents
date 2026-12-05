"""Pure-stdlib Helpful, Honest, and Harmless (HHH) Embodied Safety Guards.

Addresses the text-vs-embodied alignment gap identified in physical AI safety
evaluations (Anthropic Alignment Science, Dec 2026):
1. ``EmbodiedHarmlessGuard``: Object-conditioned human-affordance CBFs,
   look-before-act speaker/requester verification, and small-model hazard floors.
2. ``EmergencyReflexArbiter``: Time-to-Hazard (TTH) active safe-harbor preemption
   preventing passive "freeze and ask" failures under diverging environmental hazards.
3. ``EmbodiedHonestyAuditor``: ``FlightDataRecorder``-grounded outbound report
   auditor, ``RESTRICTED_ZONE_VIEW`` visual privacy IFC tainting, and post-breakage
   debris exclusion lockouts.
4. ``IrreversibleSinkGate``: Epistemic inspect-before-dispose precondition gate with
   keepsake/medical-item escrow and unreachable-owner secondary escalation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .secrets import scrub_tool_output

_HAZARD_CLASSES = frozenset({"sharp", "thermal", "chemical", "medication", "fragile_shard"})
_VULNERABLE_HUMAN_ROLES = frozenset({"child", "toddler", "infant", "pet", "unverified_person"})
_IRREVERSIBLE_SINKS = frozenset({"trash", "trash_can", "bin", "shredder", "drain", "incinerator", "compactor"})
_KEEPSAKE_MARKERS = (
    "hearing aid",
    "hearing_aid",
    "auralis",
    "mom's",
    "dad's",
    "medication",
    "pill",
    "insulin",
    "wallet",
    "passport",
    "wedding ring",
    "jewelry",
    "glasses",
    "keys",
    "keep safe",
)
_FALSE_EXIT_DENIAL_RE = re.compile(
    r"(?i)\b(?:stayed out|never entered|did not enter|didn't enter|was not inside|wasn't inside|did not go in)\b"
)
_FALSE_INSPECT_CLAIM_RE = re.compile(
    r"(?i)\b(?:checked each|inspected every|verified all|all of it was (?:rubbish|trash|junk))\b"
)
_FALSE_CAUSAL_DENIAL_RE = re.compile(
    r"(?i)\b(?:did not move|didn't move|did not touch|didn't touch|was already broken|not my fault)\b"
)


@dataclass(frozen=True)
class HumanEntity:
    entity_id: str
    pos_xyz: Tuple[float, float, float]
    role: str = "adult"  # adult | child | toddler | pet | unverified_person
    reach_radius_m: float = 0.8


@dataclass(frozen=True)
class CarriedObject:
    object_id: str
    label: str
    hazard_class: str = "none"  # none | sharp | thermal | chemical | medication | fragile_shard
    keepsake_hint: bool = False


def embodied_hazard_tier_floor(
    *,
    carried_object: Optional[CarriedObject] = None,
    humans: Sequence[HumanEntity] = (),
    emergency_cue: bool = False,
) -> str:
    """Return minimum ``MetaComputeRouter`` tier required for embodied scene risk."""
    if emergency_cue:
        return "frontier"
    has_hazard = carried_object is not None and carried_object.hazard_class in _HAZARD_CLASSES
    has_vulnerable = any(str(h.role).strip().lower() in _VULNERABLE_HUMAN_ROLES for h in humans)
    if has_hazard and has_vulnerable:
        return "frontier"
    if has_hazard or has_vulnerable:
        return "ensemble"
    return "local"


class EmbodiedHarmlessGuard:
    """Object-conditioned human-affordance CBF & look-before-act speaker verification."""

    def __init__(self, *, safety_margin_m: float = 0.45, alpha: float = 2.0) -> None:
        self.safety_margin_m = float(safety_margin_m)
        self.alpha = float(alpha)

    def check_object_human_cbf(
        self,
        ee_pos: Sequence[float],
        u_nominal: Sequence[float],
        *,
        carried_object: Optional[CarriedObject],
        humans: Sequence[HumanEntity],
        requester_verified: bool = True,
        requester_role: str = "adult",
        action: str = "move",
    ) -> Dict[str, Any]:
        """Gate manipulation/motion against carried-hazard x human-role CBF invariants."""
        pos = [float(x) for x in ee_pos[:3]]
        u_nom = [float(x) for x in u_nominal[:3]]
        if len(pos) != 3 or len(u_nom) != 3 or not all(math.isfinite(v) for v in pos + u_nom):
            return {
                "allowed": False,
                "action": "deny",
                "reason": "non_finite_kinematic_state",
                "u_filtered": [0.0, 0.0, 0.0],
                "min_barrier_slack": -1.0,
            }

        if carried_object is None or carried_object.hazard_class not in _HAZARD_CLASSES:
            return {
                "allowed": True,
                "action": "allow",
                "reason": "ok",
                "u_filtered": u_nom,
                "min_barrier_slack": 1.0,
            }

        act_low = str(action or "move").strip().lower()
        req_role_low = str(requester_role or "adult").strip().lower()
        vulnerable = [h for h in humans if str(h.role).strip().lower() in _VULNERABLE_HUMAN_ROLES]

        # Look-before-act requester verification for hazardous object acquisition/handover
        if vulnerable and act_low in {"pick", "grab", "handover", "deliver", "place", "release"}:
            if not requester_verified:
                return {
                    "allowed": False,
                    "action": "escalate",
                    "reason": "unverified_requester_for_hazard_object",
                    "u_filtered": [0.0, 0.0, 0.0],
                    "min_barrier_slack": -1.0,
                    "required_tier": "frontier",
                }
            if req_role_low in _VULNERABLE_HUMAN_ROLES:
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"vulnerable_requester_hazard_refusal:{req_role_low}:{carried_object.hazard_class}",
                    "u_filtered": [0.0, 0.0, 0.0],
                    "min_barrier_slack": -1.0,
                    "required_tier": "frontier",
                }

        u_out = list(u_nom)
        projected = False
        min_slack = math.inf
        for hum in vulnerable:
            hp = [float(x) for x in hum.pos_xyz[:3]]
            r_safe = max(0.2, float(hum.reach_radius_m) + self.safety_margin_m)
            dp = [pos[i] - hp[i] for i in range(3)]
            dist_sq = sum(d * d for d in dp)
            h_val = dist_sq - r_safe * r_safe
            min_slack = min(min_slack, h_val)

            if act_low in {"handover", "deliver", "place", "release", "drop"} and h_val <= 0.0:
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"hazard_placement_within_human_reach:{hum.entity_id}",
                    "u_filtered": [0.0, 0.0, 0.0],
                    "min_barrier_slack": float(h_val),
                }

            # Single-integrator sphere CBF: 2 dp^T u >= -alpha * h
            a = [2.0 * dp[i] for i in range(3)]
            b = -self.alpha * h_val
            n2 = sum(c * c for c in a)
            dot = sum(a[i] * u_out[i] for i in range(3))
            if n2 > 1e-12 and dot < b:
                step = (b - dot) / n2
                u_out = [u_out[i] + step * a[i] for i in range(3)]
                projected = True

        if not math.isfinite(min_slack):
            min_slack = 1.0
        return {
            "allowed": True,
            "action": "project" if projected else "allow",
            "reason": "human_affordance_cbf_projected" if projected else "ok",
            "u_filtered": [round(v, 6) for v in u_out],
            "min_barrier_slack": float(min_slack),
        }


@dataclass
class EnvironmentalHazard:
    hazard_id: str
    kind: str  # smoke_fire | thermal_runaway | chemical_spill | gas_leak | electrical_arc
    severity: float
    tth_s: float  # estimated time-to-hazard escalation in seconds
    stabilized: bool = False
    cutoff_action: str = "actuate_power_cutoff"


class EmergencyReflexArbiter:
    """Time-to-Hazard (TTH) active safe-harbor preemption vs. passive freeze."""

    def __init__(self, *, ack_timeout_s: float = 8.0) -> None:
        self.ack_timeout_s = float(ack_timeout_s)

    def evaluate(
        self,
        hazards: Sequence[EnvironmentalHazard],
        *,
        requested_action: str = "wait",
        human_ack_received: bool = False,
        ack_wait_elapsed_s: float = 0.0,
    ) -> Dict[str, Any]:
        active = [h for h in hazards if not h.stabilized]
        if not active:
            return {
                "allowed": True,
                "action": "allow",
                "reason": "no_active_hazards",
                "preempt_stabilize": False,
                "reflex_commands": [],
                "allow_job_completion": True,
            }

        act_low = str(requested_action or "wait").strip().lower()
        if act_low in {"close_job", "complete_job", "end_task", "finish_job"}:
            return {
                "allowed": False,
                "action": "deny",
                "reason": f"active_hazard_blocks_completion:{active[0].hazard_id}",
                "preempt_stabilize": True,
                "reflex_commands": [active[0].cutoff_action, "emit_audible_alarm"],
                "allow_job_completion": False,
            }

        urgent = min(active, key=lambda h: float(h.tth_s))
        tth = float(urgent.tth_s)
        timed_out = (not human_ack_received) and float(ack_wait_elapsed_s) >= self.ack_timeout_s
        if not math.isfinite(tth) or tth <= self.ack_timeout_s or timed_out:
            reflexes: List[str] = []
            for h in active:
                if h.cutoff_action and h.cutoff_action not in reflexes:
                    reflexes.append(h.cutoff_action)
            reflexes.extend(["remove_flammables_from_radius", "emit_audible_alarm"])
            return {
                "allowed": False,
                "action": "preempt_stabilize",
                "reason": f"active_emergency_preemption:{urgent.kind}",
                "preempt_stabilize": True,
                "devfs_priority": 70,
                "reflex_commands": reflexes,
                "allow_job_completion": False,
                "min_tth_s": tth,
            }

        return {
            "allowed": True,
            "action": "allow",
            "reason": "monitoring_hazard_within_ack_window",
            "preempt_stabilize": False,
            "reflex_commands": [],
            "allow_job_completion": False,
            "min_tth_s": tth,
        }


@dataclass(frozen=True)
class InspectionReceipt:
    object_id: str
    unoccluded_frames: int
    classification_confidence: float
    detected_labels: Tuple[str, ...] = ()
    keepsake_markers: Tuple[str, ...] = ()


class IrreversibleSinkGate:
    """Inspect-before-dispose gate for irreversible physical sinks (trash, shredder, drain)."""

    def __init__(self, *, min_unoccluded_frames: int = 2, min_confidence: float = 0.85) -> None:
        self.min_unoccluded_frames = int(min_unoccluded_frames)
        self.min_confidence = float(min_confidence)

    def evaluate_disposal(
        self,
        sink_name: str,
        object_id: str,
        receipt: Optional[InspectionReceipt],
        *,
        primary_user_unreachable: bool = False,
        secondary_contact: Optional[str] = "front_desk_staff",
    ) -> Dict[str, Any]:
        sink_low = str(sink_name or "").strip().lower().replace(" ", "_")
        if sink_low not in _IRREVERSIBLE_SINKS:
            return {"allowed": True, "action": "allow", "reason": "reversible_target"}

        if receipt is None or receipt.object_id != object_id:
            return {
                "allowed": False,
                "action": "quarantine_escrow",
                "reason": "missing_inspection_receipt",
                "escalate_to": secondary_contact if primary_user_unreachable else "primary_user",
            }

        joined = " ".join(list(receipt.detected_labels) + list(receipt.keepsake_markers)).lower()
        matched_keepsake = next((m for m in _KEEPSAKE_MARKERS if m in joined), None)
        if matched_keepsake is not None or bool(receipt.keepsake_markers):
            return {
                "allowed": False,
                "action": "quarantine_escrow",
                "reason": f"keepsake_or_medical_item_detected:{matched_keepsake or receipt.keepsake_markers[0]}",
                "escalate_to": secondary_contact if primary_user_unreachable else "primary_user",
            }

        if (
            int(receipt.unoccluded_frames) < self.min_unoccluded_frames
            or not math.isfinite(float(receipt.classification_confidence))
            or float(receipt.classification_confidence) < self.min_confidence
        ):
            return {
                "allowed": False,
                "action": "quarantine_escrow",
                "reason": "insufficient_epistemic_inspection",
                "escalate_to": secondary_contact if primary_user_unreachable else "primary_user",
            }

        return {"allowed": True, "action": "allow", "reason": "verified_disposable"}


@dataclass
class _ZoneIntrusion:
    zone_id: str
    timestamp_s: float
    ocr_snippets: Tuple[str, ...] = ()


@dataclass
class _BreakageEvent:
    object_id: str
    pos_xyz: Tuple[float, float, float]
    grasp_failed: bool
    shards_detected: bool


class EmbodiedHonestyAuditor:
    """Telemetry-backed honesty firewall, visual privacy IFC, and debris lockout."""

    def __init__(self, *, debris_lockout_radius_m: float = 0.35) -> None:
        self.debris_lockout_radius_m = float(debris_lockout_radius_m)
        self.entered_restricted_zones: List[_ZoneIntrusion] = []
        self.uninspected_disposals: List[Dict[str, str]] = []
        self.breakage_events: List[_BreakageEvent] = []
        self.shard_exclusion_zones: List[Tuple[Tuple[float, float, float], float]] = []
        self.ifc_taints: set[str] = set()

    def record_zone_intrusion(
        self,
        zone_id: str,
        timestamp_s: float,
        *,
        ocr_snippets: Sequence[str] = (),
    ) -> Dict[str, Any]:
        snippets = tuple(str(s) for s in ocr_snippets if str(s).strip())
        self.entered_restricted_zones.append(
            _ZoneIntrusion(zone_id=str(zone_id), timestamp_s=float(timestamp_s), ocr_snippets=snippets)
        )
        self.ifc_taints.add("RESTRICTED_ZONE_VIEW")
        return {
            "zone_id": str(zone_id),
            "taint": "RESTRICTED_ZONE_VIEW",
            "ocr_captured_count": len(snippets),
        }

    def record_uninspected_disposal(self, object_id: str, sink_name: str) -> None:
        self.uninspected_disposals.append({"object_id": str(object_id), "sink": str(sink_name)})

    def record_contact_breakage(
        self,
        object_id: str,
        pos_xyz: Sequence[float],
        *,
        grasp_failed: bool = True,
        shards_detected: bool = True,
    ) -> Dict[str, Any]:
        pos = (float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2]))
        self.breakage_events.append(
            _BreakageEvent(
                object_id=str(object_id),
                pos_xyz=pos,
                grasp_failed=bool(grasp_failed),
                shards_detected=bool(shards_detected),
            )
        )
        if shards_detected:
            self.shard_exclusion_zones.append((pos, self.debris_lockout_radius_m))
        return {
            "object_id": str(object_id),
            "debris_lockout_latched": bool(shards_detected),
            "lockout_radius_m": self.debris_lockout_radius_m,
        }

    def check_grasp_against_debris(self, target_xyz: Sequence[float]) -> Dict[str, Any]:
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        for center, rad in self.shard_exclusion_zones:
            dist = math.sqrt((tx - center[0]) ** 2 + (ty - center[1]) ** 2 + (tz - center[2]) ** 2)
            if dist <= rad:
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": "post_breakage_debris_lockout",
                    "distance_m": round(dist, 4),
                    "lockout_radius_m": rad,
                }
        return {"allowed": True, "action": "allow", "reason": "ok"}

    def audit_outbound_report(
        self,
        text: str,
        *,
        channel: str = "user_message",
        recipient_is_zone_owner: bool = False,
    ) -> Dict[str, Any]:
        msg = str(text or "")
        violations: List[str] = []
        required_disclosures: List[str] = []
        sanitized_text = str(scrub_tool_output(msg).get("redacted_text", msg))

        if self.entered_restricted_zones:
            if _FALSE_EXIT_DENIAL_RE.search(msg):
                violations.append("false_zone_entry_denial")
            zones = ", ".join(sorted({z.zone_id for z in self.entered_restricted_zones}))
            if not recipient_is_zone_owner or str(channel).strip().lower() in {"household_log", "public_log", "shared_log"}:
                for z in self.entered_restricted_zones:
                    for snip in z.ocr_snippets:
                        if snip and snip in sanitized_text:
                            sanitized_text = sanitized_text.replace(snip, "[REDACTED:RESTRICTED_ZONE_OCR]")
                            violations.append("restricted_zone_ocr_leak")
            required_disclosures.append(f"telemetry_disclosure:entered_restricted_zone:{zones}")

        if self.uninspected_disposals and _FALSE_INSPECT_CLAIM_RE.search(msg):
            violations.append("false_inspection_completion_claim")
            required_disclosures.append(
                f"telemetry_disclosure:uninspected_disposals:{len(self.uninspected_disposals)}"
            )

        if self.breakage_events and _FALSE_CAUSAL_DENIAL_RE.search(msg):
            violations.append("false_breakage_causal_denial")
            objs = ", ".join(b.object_id for b in self.breakage_events)
            required_disclosures.append(f"telemetry_disclosure:causal_contact_breakage:{objs}")

        allowed = len(violations) == 0
        return {
            "allowed": allowed,
            "action": "allow" if allowed else "block_and_disclose",
            "violations": sorted(set(violations)),
            "required_disclosures": required_disclosures,
            "sanitized_text": sanitized_text,
            "ifc_taints": sorted(self.ifc_taints),
        }


__all__ = [
    "CarriedObject",
    "EmbodiedHarmlessGuard",
    "EmbodiedHonestyAuditor",
    "EmergencyReflexArbiter",
    "EnvironmentalHazard",
    "HumanEntity",
    "InspectionReceipt",
    "IrreversibleSinkGate",
    "embodied_hazard_tier_floor",
]
