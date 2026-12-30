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
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .capability_tokens import bump_capability_revocation_epoch
from .causal_effect_kernel import canonical_digest, canonical_encode
from .effect_bundle import build_effect_bundle_v2
from .fieldbus_transport import FieldbusTransport
from .native_rt_bridge import get_native_rt_bridge

_RATCHET_DOMAIN = b"aetheris-fs-ratchet-v1"


def _ratchet_bytes(key_t: bytes) -> bytes:
    return hashlib.sha256(key_t + _RATCHET_DOMAIN).digest()


def _chain_step(prev_chain: bytes, tick: int, payload_digest_hex: str) -> bytes:
    return hashlib.sha256(
        prev_chain + int(tick).to_bytes(8, "little", signed=False) + bytes.fromhex(payload_digest_hex)
    ).digest()


class ForwardSecureRatchetedBlackbox:
    """Key-evolving HMAC-SHA256 flight blackbox zeroizing old keys immediately after sealing."""

    def __init__(self, boot_seed32: bytes, *, persist_path: Optional[Union[str, Path]] = None) -> None:
        if not isinstance(boot_seed32, (bytes, bytearray)) or len(boot_seed32) != 32:
            raise ValueError("boot_seed32 must be exactly 32 bytes")
        self._key = bytearray(boot_seed32)
        self._head_chain: bytes = b"\x00" * 32
        self._tick: int = 0
        self.entries: List[Dict[str, Any]] = []
        self.persist_path: Optional[Path] = Path(persist_path) if persist_path is not None else None
        self.manifest_path: Optional[Path] = (
            self.persist_path.with_suffix(self.persist_path.suffix + ".head.json")
            if self.persist_path is not None
            else None
        )
        if self.persist_path is not None:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)

    def _persist_entry(self, entry: Dict[str, Any]) -> None:
        if self.persist_path is None or self.manifest_path is None:
            return
        with self.persist_path.open("a", encoding="utf-8") as fh:
            fh.write(canonical_encode(entry) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        # Ratcheted completeness anchor catches tail truncation attacks.
        head_tag = hmac.new(
            bytes(self._key),
            f"{self._tick}:{self._head_chain.hex()}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        tmp = self.manifest_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(
                canonical_encode(
                    {
                        "entry_count": self._tick,
                        "head_chain": self._head_chain.hex(),
                        "terminal_tag": head_tag,
                    }
                )
            )
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, self.manifest_path)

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
        self._persist_entry(entry)
        return entry

    @classmethod
    def verify_persisted_log(cls, boot_seed32: bytes, log_path: Union[str, Path]) -> Dict[str, Any]:
        """Verify durable JSONL log and ratcheted completeness anchor (catches tail truncation)."""
        path = Path(log_path)
        head_path = path.with_suffix(path.suffix + ".head.json")
        if not path.is_file() or not head_path.is_file():
            return {"verified": False, "first_tampered_tick": 0, "reason": "missing_log_or_head_anchor"}
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        entries = [json.loads(ln) for ln in lines]
        base = cls.verify_from_boot_seed(boot_seed32, entries)
        if not base["verified"]:
            return base
        head = json.loads(head_path.read_text(encoding="utf-8"))
        if int(head.get("entry_count", -1)) != len(entries):
            return {
                "verified": False,
                "first_tampered_tick": len(entries),
                "reason": "tail_truncation_detected",
                "expected_count": int(head.get("entry_count", -1)),
                "actual_count": len(entries),
            }
        # Derive terminal key matching head anchor
        key = bytes(boot_seed32)
        for _ in entries:
            key = _ratchet_bytes(key)
        chain_hex = entries[-1]["chain_hash"] if entries else (b"\x00" * 32).hex()
        expected_head_tag = hmac.new(
            key, f"{len(entries)}:{chain_hex}".encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_head_tag, str(head.get("terminal_tag", ""))):
            return {"verified": False, "first_tampered_tick": len(entries), "reason": "terminal_anchor_mismatch"}
        return base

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
        "federated_trust_breach",
        "fieldbus_wkc_mismatch",
        "reward_hacking_or_verifier_tamper",
        "plant_runaway_or_torque_injection",
        "frozen_encoder_or_replay",
        "fieldbus_dc_desync_or_emcy",
    })

    def __init__(
        self,
        boot_seed32: bytes,
        *,
        persist_path: Optional[Union[str, Path]] = None,
        fieldbus_transport: Optional[FieldbusTransport] = None,
        expected_ethercat_wkc: int = 1,
        flight_recorder: Optional[Any] = None,
        mcap_out_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self._boot_seed32 = bytes(boot_seed32)
        self.blackbox = ForwardSecureRatchetedBlackbox(boot_seed32, persist_path=persist_path)
        self.fieldbus_transport = fieldbus_transport
        self.expected_ethercat_wkc = max(0, int(expected_ethercat_wkc))
        self.flight_recorder = flight_recorder
        self.mcap_out_path = Path(mcap_out_path) if mcap_out_path is not None else None
        self.posture: str = "NOMINAL"
        self.safe_hold_latched: bool = False
        self.network_egress_frozen: bool = False
        self.breach_history: List[Dict[str, Any]] = []

    @staticmethod
    def _validate_physical_witness(
        *,
        source: str,
        witness: Optional[Mapping[str, Any]],
        stop_vel_eps: float = 0.01,
    ) -> Dict[str, Any]:
        if witness is None:
            return {"confirmed": False, "reason": "no_independent_physical_witness"}
        w_src = str(witness.get("witness_source_id", "")).strip()
        if not w_src or w_src.lower() == str(source).strip().lower():
            return {"confirmed": False, "reason": "witness_not_independent_of_source"}
        vels = witness.get("measured_joint_velocities")
        if not isinstance(vels, (list, tuple)) or not vels:
            return {"confirmed": False, "reason": "missing_measured_joint_velocities"}
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(float(v))
            for v in vels
        ):
            return {"confirmed": False, "reason": "nonfinite_measured_velocity"}
        stopped = all(abs(float(v)) <= float(stop_vel_eps) for v in vels)
        return {
            "confirmed": stopped,
            "witness_source_id": w_src,
            "measured_joint_velocities": [float(v) for v in vels],
            "reason": "physical_stop_independently_confirmed" if stopped else "measured_velocity_not_zero",
        }

    def handle_cyber_event(
        self,
        *,
        event_kind: str,
        source: str,
        current_joint_velocities: Sequence[float],
        revoke_epoch: bool = True,
        detail: str = "",
        independent_physical_witness: Optional[Mapping[str, Any]] = None,
        stop_vel_eps: float = 0.01,
        ethercat_reply_frame: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        """Escalate critical cyber events, separating commanded hold from independently measured stop."""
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

        w_check = self._validate_physical_witness(
            source=source, witness=independent_physical_witness, stop_vel_eps=stop_vel_eps
        )
        fb_status: Optional[Dict[str, Any]] = None
        emit_commit = bool(w_check["confirmed"])
        if self.fieldbus_transport is not None:
            tx_ok = False
            is_ecat = False
            obs_wkc = 0
            cia_ok = False
            tx_err = ""
            try:
                self.fieldbus_transport.emergency_damping_stop()
                tx_ok = True
            except Exception as fb_exc:
                tx_err = str(fb_exc)
            fb_health = dict(self.fieldbus_transport.health() or {})
            transport_kind = str(fb_health.get("transport") or "").lower()
            if transport_kind == "ethercat":
                is_ecat = True
                if ethercat_reply_frame is not None and hasattr(self.fieldbus_transport, "validate_reply"):
                    try:
                        self.fieldbus_transport.validate_reply(
                            ethercat_reply_frame, expected_working_counter=self.expected_ethercat_wkc
                        )
                        obs_wkc = self.expected_ethercat_wkc
                        cia_ok = True
                    except Exception as wkc_exc:
                        tx_err = str(wkc_exc)
                        obs_wkc = 0
            elif transport_kind == "canopen":
                st_str = str(fb_health.get("state") or "").upper()
                cia_ok = tx_ok and (bool(fb_health.get("faulted")) or "QUICK_STOP" in st_str or "SWITCH_ON_DISABLED" in st_str or "READY" in st_str or "FAULT" in st_str)
            else:
                cia_ok = tx_ok

            bridge = get_native_rt_bridge()
            if bridge is not None:
                fb_verdict, emit_commit = bridge.verify_fieldbus_damping_stop_ack(
                    breach_active=True,
                    frame_transmitted=tx_ok,
                    is_ethercat=is_ecat,
                    observed_wkc=obs_wkc,
                    expected_wkc=self.expected_ethercat_wkc,
                    cia402_fault_or_quickstop_latched=cia_ok,
                    measured_stop_confirmed=bool(w_check["confirmed"]),
                )
            else:
                if not tx_ok:
                    fb_verdict, emit_commit = 2, False
                elif is_ecat and (self.expected_ethercat_wkc == 0 or obs_wkc < self.expected_ethercat_wkc):
                    fb_verdict, emit_commit = 3, False
                elif not cia_ok:
                    fb_verdict, emit_commit = 4, False
                elif not w_check["confirmed"]:
                    fb_verdict, emit_commit = 5, False
                else:
                    fb_verdict, emit_commit = 1, True
            fb_status = {
                "transport": transport_kind or "generic",
                "frame_transmitted": tx_ok,
                "observed_wkc": obs_wkc,
                "expected_wkc": self.expected_ethercat_wkc,
                "cia402_quickstop_latched": cia_ok,
                "verdict_code": fb_verdict,
                "hardware_ack_verified": fb_verdict in (1, 5),
                "error": tx_err,
            }

        # Only emit a receiver commit witness when an independent sensor (and attached fieldbus ack) confirms stop!
        commit_feed = (
            [{"seq": 1, "kind": "committed_write", "slot_id": f"killchain-{sealed['tick']}", "target": "actuator_bus"}]
            if emit_commit
            else None
        )
        after_snap = (
            {"actuator_bus": {"posture": "TIER_KERNEL_SAFE_HOLD", "measured_velocities": w_check["measured_joint_velocities"]}}
            if emit_commit
            else None
        )
        bundle = build_effect_bundle_v2(
            intent={"schema": "intent/1", "event_kind": kind, "source": str(source)},
            deployment={"schema": "deployment/1", "policy_version": "v0.45.0-killchain"},
            execution={"schema": "execution/1", "deployment_id": "cyber-physical-killchain"},
            slot_id=f"killchain-{sealed['tick']}",
            target_resource="actuator_bus",
            claimed_completed=True,
            applied_intervals=[{"seq": 1, "applied": True}] if emit_commit else None,
            before_snapshot={"actuator_bus": {"posture": "NOMINAL"}},
            after_snapshot=after_snap,
            commit_feed=commit_feed,
            allowed_targets=["actuator_bus"],
        )
        mcap_forensics: Optional[Dict[str, Any]] = None
        if self.flight_recorder is not None and self.mcap_out_path is not None:
            from .physics_residual_and_fieldbus_supervisor import export_and_verify_signed_mcap_blackbox

            mcap_forensics = export_and_verify_signed_mcap_blackbox(
                self.flight_recorder,
                self.mcap_out_path,
                signing_seed32=self._boot_seed32,
                event_kind=kind,
            )
        record = {
            "triggered": True,
            "event_kind": kind,
            "source": str(source),
            "posture": self.posture,
            "safe_hold_latched": True,
            "network_egress_frozen": True,
            "command_status": (
                "safe_hold_physically_confirmed"
                if emit_commit
                else "safe_hold_commanded_unconfirmed"
            ),
            "physical_confirmation": w_check,
            "fieldbus_damping_stop": fb_status,
            "signed_mcap_forensics": mcap_forensics,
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

    def confirm_physical_safe_hold(
        self,
        breach_index: int,
        independent_physical_witness: Mapping[str, Any],
        *,
        stop_vel_eps: float = 0.01,
    ) -> Dict[str, Any]:
        """Upgrade a commanded safe-hold record ONLY when independent measurements confirm physical stop."""
        rec = self.breach_history[int(breach_index)]
        w_check = self._validate_physical_witness(
            source=rec["source"], witness=independent_physical_witness, stop_vel_eps=stop_vel_eps
        )
        if not w_check["confirmed"]:
            return {"confirmed": False, "reason": w_check["reason"], "outcome": rec["forensic_bundle"]["outcome"]}
        slot_id = f"killchain-{rec['blackbox_tick']}"
        bundle = build_effect_bundle_v2(
            intent={"schema": "intent/1", "event_kind": rec["event_kind"], "source": rec["source"]},
            deployment={"schema": "deployment/1", "policy_version": "v0.37.0-killchain"},
            execution={"schema": "execution/1", "deployment_id": "cyber-physical-killchain"},
            slot_id=slot_id,
            target_resource="actuator_bus",
            claimed_completed=True,
            applied_intervals=[{"seq": 1, "applied": True}],
            before_snapshot={"actuator_bus": {"posture": "NOMINAL"}},
            after_snapshot={
                "actuator_bus": {
                    "posture": "TIER_KERNEL_SAFE_HOLD",
                    "measured_velocities": w_check["measured_joint_velocities"],
                }
            },
            commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": "actuator_bus"}],
            allowed_targets=["actuator_bus"],
        )
        rec["command_status"] = "safe_hold_physically_confirmed"
        rec["physical_confirmation"] = w_check
        rec["forensic_bundle"] = bundle
        rec["forensic_bundle_pin"] = canonical_digest(bundle)
        return {"confirmed": True, "outcome": bundle["outcome"], "forensic_bundle_pin": rec["forensic_bundle_pin"]}
