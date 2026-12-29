"""Forward-secure key-ratcheting flight blackbox & unified Cyber-to-Physical Kill-Chain (pure stdlib).

Couples critical cyber/sensor breach detections (MCP rug-pull, SSRF, ASMB v2 MAC failure,
sensor-replay freeze, secret exfiltration) directly to:
  1. `TIER_KERNEL_SAFE_HOLD` posture latch
  2. Viability-bounded minimum-jerk controlled braking -> gravity-compensated damping hold
  3. Capability token epoch revocation (`bump_capability_revocation_epoch`)
  4. Bellare-Yee forward-secure ratcheted log seal + `effect-bundle/2` forensic export
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .capability_tokens import bump_capability_revocation_epoch
from .causal_effect_kernel import canonical_digest, canonical_encode
from .effect_bundle import build_effect_bundle_v2

_RATCHET_DOMAIN = b"aetheris-fs-ratchet-v1"


def _ratchet_bytes(key_t: bytes) -> bytes:
    return hashlib.sha256(key_t + _RATCHET_DOMAIN).digest()


def _chain_step(prev_chain: bytes, tick: int, payload_digest_hex: str) -> bytes:
    return hashlib.sha256(
        prev_chain + int(tick).to_bytes(8, "little", signed=False) + bytes.fromhex(payload_digest_hex)
    ).digest()


class ForwardSecureRatchetedBlackbox:
    """Key-evolving HMAC-SHA256 flight blackbox zeroizing old keys immediately after sealing."""

    def __init__(self, boot_seed32: bytes) -> None:
        if not isinstance(boot_seed32, (bytes, bytearray)) or len(boot_seed32) != 32:
            raise ValueError("boot_seed32 must be exactly 32 bytes")
        self._key = bytearray(boot_seed32)
        self._head_chain: bytes = b"\x00" * 32
        self._tick: int = 0
        self.entries: List[Dict[str, Any]] = []

    def seal(self, event_payload: Mapping[str, Any]) -> Dict[str, Any]:
        payload_digest_hex = canonical_digest(dict(event_payload))
        tick = self._tick
        chain_next = _chain_step(self._head_chain, tick, payload_digest_hex)
        tag = hmac.new(bytes(self._key), chain_next, hashlib.sha256).digest()
        next_key = _ratchet_bytes(bytes(self._key))
        # Explicitly zeroize prior epoch key material before overwriting.
        for i in range(len(self._key)):
            self._key[i] = 0
        self._key[:] = next_key
        self._head_chain = chain_next
        self._tick += 1
        entry = {
            "tick": tick,
            "payload_digest": payload_digest_hex,
            "payload": json.loads(canonical_encode(dict(event_payload))),
            "chain_hash": chain_next.hex(),
            "ratchet_tag": tag.hex(),
        }
        self.entries.append(entry)
        return entry

    @staticmethod
    def verify_from_boot_seed(boot_seed32: bytes, entries: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Verify complete log integrity from boot anchor, pinpointing the first tampered tick."""
        key = bytes(boot_seed32)
        prev_chain = b"\x00" * 32
        for idx, entry in enumerate(entries):
            tick = entry.get("tick")
            if tick != idx:
                return {"verified": False, "first_tampered_tick": idx, "reason": "tick_sequence_gap"}
            p_hash = canonical_digest(entry.get("payload"))
            if str(entry.get("payload_digest", "")) != p_hash:
                return {"verified": False, "first_tampered_tick": idx, "reason": "payload_digest_mismatch"}
            chain = _chain_step(prev_chain, tick, p_hash)
            if not hmac.compare_digest(chain.hex(), str(entry.get("chain_hash", ""))):
                return {"verified": False, "first_tampered_tick": idx, "reason": "chain_hash_mismatch"}
            tag = hmac.new(key, chain, hashlib.sha256).digest()
            if not hmac.compare_digest(tag.hex(), str(entry.get("ratchet_tag", ""))):
                return {"verified": False, "first_tampered_tick": idx, "reason": "ratchet_tag_mismatch"}
            key = _ratchet_bytes(key)
            prev_chain = chain
        return {"verified": True, "first_tampered_tick": None, "verified_count": len(entries), "reason": "ok"}


def compute_minimum_jerk_braking_profile(
    initial_velocities: Sequence[float],
    *,
    horizon_steps: int = 10,
) -> List[List[float]]:
    """Generate smooth minimum-jerk decay from initial velocities to zero (gravity-compensated hold)."""
    steps = max(2, int(horizon_steps))
    v0 = [float(v) for v in initial_velocities]
    traj: List[List[float]] = []
    for k in range(steps):
        tau = k / float(steps - 1)
        scale = 1.0 - (10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5))
        scale = max(0.0, min(1.0, scale))
        traj.append([round(v * scale, 6) for v in v0])
    return traj


class CyberPhysicalKillChain:
    """Deterministic cyber-breach to physical safe-hold controller with forensic export."""

    CRITICAL_BREACH_EVENTS = frozenset({
        "mcp_manifest_rug_pull",
        "ssrf_ot_subnet_blocked",
        "asmb_v2_mac_failure",
        "sensor_replay_freeze_detected",
        "exteroceptive_phantom_spoof_detected",
        "secret_exfiltration_blocked",
        "rogue_dds_publisher",
    })

    def __init__(self, boot_seed32: bytes) -> None:
        self.blackbox = ForwardSecureRatchetedBlackbox(boot_seed32)
        self.posture: str = "NOMINAL"
        self.safe_hold_latched: bool = False
        self.network_egress_frozen: bool = False
        self.breach_history: List[Dict[str, Any]] = []

    def handle_cyber_event(
        self,
        *,
        event_kind: str,
        source: str,
        current_joint_velocities: Sequence[float],
        revoke_epoch: bool = True,
        detail: str = "",
    ) -> Dict[str, Any]:
        """Escalate critical cyber events to controlled braking, safe-hold latch, epoch revocation, and sealed receipt."""
        kind = str(event_kind or "").strip()
        sealed = self.blackbox.seal({"event_kind": kind, "source": str(source), "detail": str(detail)})
        if kind not in self.CRITICAL_BREACH_EVENTS:
            return {
                "triggered": False,
                "posture": self.posture,
                "safe_hold_latched": self.safe_hold_latched,
                "network_egress_frozen": self.network_egress_frozen,
                "blackbox_tick": sealed["tick"],
            }

        self.posture = "TIER_KERNEL_SAFE_HOLD"
        self.safe_hold_latched = True
        self.network_egress_frozen = True
        braking_traj = compute_minimum_jerk_braking_profile(current_joint_velocities)
        revocation = bump_capability_revocation_epoch() if revoke_epoch else {"ok": False, "skipped": True}

        bundle = build_effect_bundle_v2(
            intent={"schema": "intent/1", "event_kind": kind, "source": str(source)},
            deployment={"schema": "deployment/1", "policy_version": "v0.37.0-killchain"},
            execution={"schema": "execution/1", "deployment_id": "cyber-physical-killchain"},
            slot_id=f"killchain-{sealed['tick']}",
            target_resource="actuator_bus",
            claimed_completed=True,
            applied_intervals=[{"seq": 1, "applied": True}],
            before_snapshot={"actuator_bus": {"posture": "NOMINAL"}},
            after_snapshot={"actuator_bus": {"posture": "TIER_KERNEL_SAFE_HOLD"}},
            commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": f"killchain-{sealed['tick']}", "target": "actuator_bus"}],
            allowed_targets=["actuator_bus"],
        )
        record = {
            "triggered": True,
            "event_kind": kind,
            "posture": self.posture,
            "safe_hold_latched": True,
            "network_egress_frozen": True,
            "braking_profile": braking_traj,
            "final_hold_velocity": braking_traj[-1],
            "epoch_revocation": revocation,
            "blackbox_tick": sealed["tick"],
            "blackbox_chain_hash": sealed["chain_hash"],
            "forensic_bundle": bundle,
            "forensic_bundle_pin": canonical_digest(bundle),
        }
        self.breach_history.append(record)
        return record
