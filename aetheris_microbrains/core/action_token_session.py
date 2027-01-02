"""Pure-stdlib Tier-0 `ControlSession` & Single-Use `ObservationTicket` Orchestrator (`v0.61.0`).

Centralizes the authoritative control vector pipeline:
  `TypedFrame -> ObservationTicket (persistent shield per stream, anti-spoof camera map,
  zero VLA call on reject) -> CanonicalCommand (inward quantized once) -> Single-Call
  128-DoF Two-Segment & Subdivided Interval-Bus Batch TCB -> Optional 1-Pass Scale &
  Full Nonlinear I^2R Recheck -> Atomic Commit + APFX v4 (and legacy APFX v3) Publication
  with `stop_generation` revocation on every reject or denial.`

Zero NumPy, zero bare `assert` statements (safe under `python -O`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .dexterous_thermal_and_fleet_cbf_supervisor import ElectricHumanoid128ActuatorBusSupervisor
from .high_dim_action_token_arbiter import (
    ActionToken10kLayout,
    BERNSTEIN_VERDICT_REASONS,
    BernsteinActionTokenArbiter,
    CanonicalCommand,
    quantize_decoded_splines_inward,
)
from .native_rt_bridge import (
    NativeRTCoreBridge,
    eval_canonical_128dof_batch_py,
    get_native_rt_bridge,
)
from .semantic_video_bottleneck_guard import (
    SemanticVideoBottleneckFrame,
    SemanticVideoBottleneckShield,
)

Q16_ONE = 65_536
_URAD = 1_000_000.0
_MILLI = 1_000.0


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def compute_profile_digest32(profile: Any) -> bytes:
    payload = {
        "robot_id": str(getattr(profile, "robot_id", "")),
        "n_dof": int(getattr(profile, "n_dof", 0)),
        "q_min": [round(float(x), 6) for x in getattr(profile, "q_min", ())],
        "q_max": [round(float(x), 6) for x in getattr(profile, "q_max", ())],
        "dq_max": [round(float(x), 6) for x in getattr(profile, "dq_max", ())],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).digest()


def compute_joint_order_digest32(profile: Any) -> bytes:
    names = [str(x) for x in getattr(profile, "joint_names", ())]
    return hashlib.sha256(json.dumps(names, separators=(",", ":")).encode("utf-8")).digest()


@dataclass(frozen=True)
class ObservationTicket:
    """Single-use capability ticket authorizing one VLA/world-action proposal cycle."""

    ticket_id: str
    session_epoch: int
    stream_id: str
    frame_seq: int
    observed_mono_ns: int
    expiry_mono_ns: int
    state_revision: int
    authority_scale_q16: int
    semantic_digest: str
    frame_set_sha256: str
    live_q_urad: Tuple[int, ...]
    live_dq_urad_s: Tuple[int, ...]
    bottleneck_report: Dict[str, Any]


@dataclass(frozen=True)
class ApprovedCommand:
    """Certified, optionally one-pass-derated command ready for lossless `APFX v4` publication."""

    canonical_command: CanonicalCommand
    proposal_sha256: str
    canonical_command_sha256: str
    adjustment_applied: bool
    tier_torque_scale_q16: Tuple[int, int, int]
    stiffness_scale_q16: int
    peak_motoring_mw: int
    peak_regen_mw: int
    regen_clamped: bool
    bus_report: Dict[str, Any]


@dataclass(frozen=True)
class PublicationReceipt:
    """Immutable receipt binding observation ticket, canonical command, and SHM commit sequence."""

    allowed: bool
    reason: str
    stop_generation: int
    committed_seq_v4: Optional[int]
    committed_seq_v3: Optional[int]
    approved_command: Optional[ApprovedCommand]
    vla_token_witness: Dict[str, Any]


class ControlSession:
    """Persistent authoritative control session owning shields, arbiter, bus, and `APFX v4` slot."""

    def __init__(
        self,
        *,
        profile: Any,
        n_actuators: Optional[int] = None,
        coords_per_actuator: int = 100,
        token_duration_ms: int = 50,
        tail_horizon_ms: int = 200,
        strict_extension_zero: bool = False,
        require_c2_join: bool = False,
        camera_bit_map: Optional[Mapping[str, int]] = None,
        required_camera_mask: int = 0b11,
        max_cam_age_ms: float = 35.0,
        max_cam_skew_ms: float = 5.0,
        max_frozen_ticks: int = 2,
        ticket_ttl_ns: int = 40_000_000,
        enforce_directional_diversity: bool = False,
        bus_supervisor: Optional[ElectricHumanoid128ActuatorBusSupervisor] = None,
        tau_max: Optional[Sequence[float]] = None,
        kp_max: float = 500.0,
        kd_max: float = 50.0,
        fallback_kd: float = 2.0,
        damping_owner: str = "pd_kd_only",
        winding_resistance_ohm: float = 0.25,
        torque_constant_nm_per_a: float = 0.4,
        tracking_err_bound_rad: float = 0.0,
        vel_err_bound_rad_s: float = 0.0,
        allow_one_pass_derate: bool = True,
        apfx_v4_slot: Optional[Any] = None,
        apfx_v3_slot: Optional[Any] = None,
        bridge: Optional[NativeRTCoreBridge] = None,
        use_native: bool = True,
        max_ticket_history: int = 4096,
        max_streams: int = 256,
        drift_eprocess: Optional[Any] = None,
        support_polygon_spec: Optional[Any] = None,
        latent_cbf_spec: Optional[Any] = None,
        require_capture_point_viability: bool = False,
    ) -> None:
        self.profile = profile
        self.n_actuators = min(128, int(n_actuators if n_actuators is not None else getattr(profile, "n_dof", 1)))
        self.profile_digest32 = compute_profile_digest32(profile)
        self.joint_order_digest32 = compute_joint_order_digest32(profile)
        self.layout = ActionToken10kLayout(
            n_actuators=self.n_actuators,
            coords_per_actuator=int(coords_per_actuator),
            token_duration_ms=int(token_duration_ms),
            tail_horizon_ms=int(tail_horizon_ms),
            strict_extension_zero=bool(strict_extension_zero),
            require_c2_join=bool(require_c2_join),
        )
        self.camera_bit_map = dict(camera_bit_map) if camera_bit_map is not None else None
        self.required_camera_mask = int(required_camera_mask)
        self.max_cam_age_ms = float(max_cam_age_ms)
        self.max_cam_skew_ms = float(max_cam_skew_ms)
        self.max_frozen_ticks = int(max_frozen_ticks)
        self.ticket_ttl_ns = max(1_000_000, int(ticket_ttl_ns))
        self.enforce_directional_diversity = bool(enforce_directional_diversity)

        q_min = list(getattr(profile, "q_min", [-3.141593] * self.n_actuators))[: self.n_actuators]
        q_max = list(getattr(profile, "q_max", [3.141593] * self.n_actuators))[: self.n_actuators]
        dq_max = list(getattr(profile, "dq_max", [10.0] * self.n_actuators))[: self.n_actuators]
        self.arbiter = BernsteinActionTokenArbiter(
            layout=self.layout,
            q_min=q_min,
            q_max=q_max,
            dq_max=dq_max,
            tau_max=tau_max,
            kp_max=kp_max,
            kd_max=kd_max,
            fallback_kd=fallback_kd,
            damping_owner=damping_owner,
        )
        self.bus_supervisor = bus_supervisor or ElectricHumanoid128ActuatorBusSupervisor()
        self.winding_r_mohm = max(0, int(round(float(winding_resistance_ohm) * _MILLI)))
        self.kt_m_nm_per_a = max(1, int(round(float(torque_constant_nm_per_a) * _MILLI)))
        self.tracking_err_bound_urad = max(0, int(round(float(tracking_err_bound_rad) * _URAD)))
        self.vel_err_bound_urad_s = max(0, int(round(float(vel_err_bound_rad_s) * _URAD)))
        self.allow_one_pass_derate = bool(allow_one_pass_derate)
        self.apfx_v4_slot = apfx_v4_slot
        self.apfx_v3_slot = apfx_v3_slot
        self.use_native = bool(use_native)
        self._bridge: Optional[NativeRTCoreBridge] = bridge if bridge is not None else (get_native_rt_bridge() if self.use_native else None)

        self._max_ticket_history = max(1, int(max_ticket_history))
        self._max_streams = max(1, int(max_streams))
        self.drift_eprocess = drift_eprocess
        self.support_polygon_spec = support_polygon_spec
        self.latent_cbf_spec = latent_cbf_spec
        self.require_capture_point_viability = bool(require_capture_point_viability)
        self.session_epoch: int = 1
        self.state_revision: int = 0
        self._stop_generation: int = 0
        self._shields: Dict[str, SemanticVideoBottleneckShield] = {}
        self._last_frame_seq: Dict[str, int] = {}
        self._consumed_tickets: Set[str] = set()
        self._consumed_ticket_order: deque = deque()
        self._active_ticket_ids: Set[str] = set()
        self._active_ticket_by_stream: Dict[str, str] = {}

    @property
    def stop_generation(self) -> int:
        return int(self._stop_generation)

    def _record_consumed_ticket(self, ticket_id: str) -> None:
        if ticket_id not in self._consumed_tickets:
            while len(self._consumed_ticket_order) >= self._max_ticket_history:
                evicted = self._consumed_ticket_order.popleft()
                self._consumed_tickets.discard(evicted)
            self._consumed_ticket_order.append(ticket_id)
            self._consumed_tickets.add(ticket_id)

    def _bump_stop_generation(self, *, apfx_v4_slot: Optional[Any] = None) -> int:
        self._stop_generation += 1
        self._active_ticket_ids.clear()
        self._active_ticket_by_stream.clear()
        slot = apfx_v4_slot if apfx_v4_slot is not None else self.apfx_v4_slot
        if slot is not None and hasattr(slot, "revoke_active_slot"):
            slot.revoke_active_slot()
        return self._stop_generation

    def get_shield(self, stream_id: str = "default") -> SemanticVideoBottleneckShield:
        sid = str(stream_id or "default")
        if sid not in self._shields:
            while len(self._shields) >= self._max_streams:
                oldest_sid = next(iter(self._shields))
                self._shields.pop(oldest_sid, None)
            self._shields[sid] = SemanticVideoBottleneckShield(
                required_camera_mask=self.required_camera_mask,
                camera_bit_map=self.camera_bit_map,
                max_cam_age_ms=self.max_cam_age_ms,
                max_cam_skew_ms=self.max_cam_skew_ms,
                max_frozen_ticks=self.max_frozen_ticks,
                enforce_directional_diversity=self.enforce_directional_diversity,
            )
        return self._shields[sid]

    def reset_stream(self, stream_id: str = "default", *, bump_epoch: bool = False) -> None:
        sid = str(stream_id or "default")
        if sid in self._shields:
            self._shields[sid].reset()
        self._last_frame_seq.pop(sid, None)
        old_tid = self._active_ticket_by_stream.pop(sid, None)
        if old_tid is not None:
            self._active_ticket_ids.discard(old_tid)
        if bump_epoch:
            self.session_epoch += 1
            self._active_ticket_ids.clear()
            self._active_ticket_by_stream.clear()
            self._bump_stop_generation()

    def observe(
        self,
        *,
        bottleneck_frame: Optional[SemanticVideoBottleneckFrame],
        live_q: Sequence[float],
        live_dq: Sequence[float],
        now_ns: Optional[int] = None,
        stream_id: str = "default",
        frame_seq: Optional[int] = None,
        proprioceptive_collision: bool = False,
        gmo_residual_nm: float = 0.0,
        unexpected_contact_force_n: float = 0.0,
        bottleneck_shield: Optional[SemanticVideoBottleneckShield] = None,
        apfx_v4_slot: Optional[Any] = None,
        use_native: Optional[bool] = None,
    ) -> Tuple[Optional[ObservationTicket], Optional[Dict[str, Any]]]:
        """Validate live state and semantic frame; returns `(ticket, report)` or `(None, reject_report)`."""
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        sid = str(stream_id or "default")
        eff_native = self.use_native if use_native is None else bool(use_native)
        n = self.n_actuators

        if len(live_q) != n or len(live_dq) != n:
            self._bump_stop_generation(apfx_v4_slot=apfx_v4_slot)
            return None, {
                "schema": "semantic-bottleneck-shield/1",
                "verdict": 6,
                "reason": "live_state_dim_mismatch",
                "admit_to_transformer": False,
                "force_safe_stop_tail": True,
                "authority_scale": 0.0,
                "authority_scale_q16": 0,
                "stop_generation": self._stop_generation,
            }
        if any(not _is_finite(x) for x in live_q) or any(not _is_finite(x) for x in live_dq):
            self._bump_stop_generation(apfx_v4_slot=apfx_v4_slot)
            return None, {
                "schema": "semantic-bottleneck-shield/1",
                "verdict": 6,
                "reason": "non_finite_joint_velocity",
                "admit_to_transformer": False,
                "force_safe_stop_tail": True,
                "authority_scale": 0.0,
                "authority_scale_q16": 0,
                "stop_generation": self._stop_generation,
            }

        if frame_seq is not None:
            fseq = int(frame_seq)
            prev_seq = self._last_frame_seq.get(sid)
            if prev_seq is not None and fseq <= prev_seq:
                self._bump_stop_generation(apfx_v4_slot=apfx_v4_slot)
                return None, {
                    "schema": "semantic-bottleneck-shield/1",
                    "verdict": 2,
                    "reason": "duplicate_or_out_of_order_frame_seq",
                    "admit_to_transformer": False,
                    "force_safe_stop_tail": True,
                    "authority_scale": 0.0,
                    "authority_scale_q16": 0,
                    "stop_generation": self._stop_generation,
                }
            if sid not in self._last_frame_seq:
                while len(self._last_frame_seq) >= self._max_streams:
                    self._last_frame_seq.pop(next(iter(self._last_frame_seq)), None)
            self._last_frame_seq[sid] = fseq
        else:
            fseq = self._last_frame_seq.get(sid, 0) + 1
            if sid not in self._last_frame_seq:
                while len(self._last_frame_seq) >= self._max_streams:
                    self._last_frame_seq.pop(next(iter(self._last_frame_seq)), None)
            self._last_frame_seq[sid] = fseq

        sem_rep: Optional[Dict[str, Any]] = None
        auth_q16 = Q16_ONE
        sem_digest = ""
        frame_hash = ""
        if bottleneck_frame is not None:
            shield = bottleneck_shield if bottleneck_shield is not None else self.get_shield(sid)
            sem_rep = shield.evaluate(
                bottleneck_frame,
                now_ns=eff_now,
                joint_velocities_rad_s=live_dq,
                proprioceptive_collision=proprioceptive_collision,
                gmo_residual_nm=gmo_residual_nm,
                unexpected_contact_force_n=unexpected_contact_force_n,
                use_native=eff_native,
                bridge=self._bridge if eff_native else None,
            )
            if not sem_rep["admit_to_transformer"]:
                self._bump_stop_generation(apfx_v4_slot=apfx_v4_slot)
                sem_rep["stop_generation"] = self._stop_generation
                return None, sem_rep
            auth_q16 = int(sem_rep["authority_scale_q16"])
            sem_digest = str(sem_rep["semantic_digest"])
            frame_hash = str(sem_rep["frame_set_sha256"])

        self.state_revision += 1
        tid = uuid.uuid4().hex
        if sid not in self._active_ticket_by_stream and len(self._active_ticket_by_stream) >= self._max_streams:
            oldest_sid = next(iter(self._active_ticket_by_stream))
            evicted_tid = self._active_ticket_by_stream.pop(oldest_sid, None)
            if evicted_tid is not None:
                self._active_ticket_ids.discard(evicted_tid)
        self._active_ticket_ids.clear()
        self._active_ticket_by_stream.clear()
        self._active_ticket_ids.add(tid)
        self._active_ticket_by_stream[sid] = tid
        ticket = ObservationTicket(
            ticket_id=tid,
            session_epoch=self.session_epoch,
            stream_id=sid,
            frame_seq=fseq,
            observed_mono_ns=eff_now,
            expiry_mono_ns=eff_now + self.ticket_ttl_ns,
            state_revision=self.state_revision,
            authority_scale_q16=auth_q16,
            semantic_digest=sem_digest,
            frame_set_sha256=frame_hash,
            live_q_urad=tuple(int(round(float(x) * _URAD)) for x in live_q),
            live_dq_urad_s=tuple(int(round(float(x) * _URAD)) for x in live_dq),
            bottleneck_report=sem_rep or {},
        )
        return ticket, sem_rep

    def _build_batch_joints(
        self,
        cmd: CanonicalCommand,
        *,
        ticket: ObservationTicket,
        priority_tiers: Sequence[int],
        tendon_indices: Set[int],
        tendon_tensions_mn: Mapping[int, int],
    ) -> List[Dict[str, Any]]:
        c2 = bool(self.layout.require_c2_join)
        out: List[Dict[str, Any]] = []
        default_tension = self.bus_supervisor.tendon_min_pretension_mn + 1_000
        for idx, jc in enumerate(cmd.joints):
            out.append(
                {
                    "joint_index": jc.joint_index,
                    "priority_tier": int(priority_tiers[idx]),
                    "is_tendon_drive": jc.joint_index in tendon_indices,
                    "require_c2_join": c2,
                    "active_p_urad": jc.active_p_urad,
                    "tail_p_urad": jc.tail_p_urad,
                    "tau_ff_m_nm": jc.tau_ff_m_nm,
                    "kp_m_nm_rad": jc.kp_m_nm_rad,
                    "kd_m_nms_rad": jc.kd_m_nms_rad,
                    "live_q_urad": ticket.live_q_urad[idx],
                    "live_dq_urad_s": ticket.live_dq_urad_s[idx],
                    "q_min_urad": int(round(self.arbiter.q_min[idx] * _URAD)),
                    "q_max_urad": int(round(self.arbiter.q_max[idx] * _URAD)),
                    "dq_max_urad_s": int(round(self.arbiter.dq_max[idx] * _URAD)),
                    "ddq_max_urad_s2": int(round(self.arbiter.ddq_max[idx] * _URAD)),
                    "tau_max_m_nm": int(round(self.arbiter.tau_max[idx] * _MILLI)),
                    "kp_max_m_nm_rad": int(round(self.arbiter.kp_max * _MILLI)),
                    "kd_max_m_nms_rad": int(round(self.arbiter.kd_max * _MILLI)),
                    "tendon_tension_mn": int(tendon_tensions_mn.get(jc.joint_index, default_tension)),
                    "winding_r_mohm": self.winding_r_mohm,
                    "kt_m_nm_per_a": self.kt_m_nm_per_a,
                }
            )
        return out

    def certify_and_publish(
        self,
        raw_token: Union[Sequence[float], Sequence[Sequence[float]]],
        *,
        ticket: ObservationTicket,
        now_ns: Optional[int] = None,
        coords_per_actuator: Optional[int] = None,
        bus_voltage_v: float = 48.0,
        allowed_joint_mask_u128: int = (1 << 128) - 1,
        priority_tiers: Optional[Sequence[int]] = None,
        tendon_indices: Sequence[int] = (),
        tendon_tensions_n: Optional[Mapping[int, float]] = None,
        stiffness_energy_req_j: float = 0.0,
        tank_available_j: float = 1.0,
        bus_supervisor: Optional[ElectricHumanoid128ActuatorBusSupervisor] = None,
        apfx_v4_slot: Optional[Any] = None,
        apfx_v3_slot: Optional[Any] = None,
        use_native: Optional[bool] = None,
        force_unconverged_test: bool = False,
        capture_point_state: Optional[Any] = None,
        latent_transition: Optional[Any] = None,
    ) -> PublicationReceipt:
        """Certify proposal via single-call `128-DoF` batch TCB + bounded 1-pass derate + `APFX v4` commit."""
        eff_now = time.monotonic_ns() if now_ns is None else int(now_ns)
        eff_native = self.use_native if use_native is None else bool(use_native)
        eff_bus = bus_supervisor if bus_supervisor is not None else self.bus_supervisor
        slot_v4 = apfx_v4_slot if apfx_v4_slot is not None else self.apfx_v4_slot
        slot_v3 = apfx_v3_slot if apfx_v3_slot is not None else self.apfx_v3_slot

        def _deny(reason: str, proposal_sha: str = "", verdict: int = 1, extra: Optional[Dict[str, Any]] = None) -> PublicationReceipt:
            sg = self._bump_stop_generation(apfx_v4_slot=slot_v4)
            wit = {
                "schema": "vla-token-witness/2",
                "decision": "deny",
                "reason": reason,
                "verdict": int(verdict),
                "observation_ticket_id": ticket.ticket_id,
                "proposal_sha256": proposal_sha,
                "raw_action_token_sha256": proposal_sha,
                "profile_digest_sha256": self.profile_digest32.hex(),
                "stop_generation": sg,
                "committed_seq": None,
                "adjustment_applied": False,
                "authority_scale_q16": ticket.authority_scale_q16,
            }
            if extra:
                wit.update(extra)
            return PublicationReceipt(
                allowed=False,
                reason=reason,
                stop_generation=sg,
                committed_seq_v4=None,
                committed_seq_v3=None,
                approved_command=None,
                vla_token_witness=wit,
            )

        # Single-use ticket verification.
        if (
            ticket.session_epoch != self.session_epoch
            or ticket.ticket_id in self._consumed_tickets
        ):
            return _deny("invalid_or_expired_observation_ticket")
        if ticket.state_revision != self.state_revision:
            return _deny("observation_ticket_stale_state_revision")
        if (
            ticket.ticket_id not in self._active_ticket_ids
            or eff_now < ticket.observed_mono_ns
        ):
            return _deny("invalid_or_expired_observation_ticket")
        if eff_now > ticket.expiry_mono_ns:
            return _deny("observation_ticket_expired")
        self._record_consumed_ticket(ticket.ticket_id)
        self._active_ticket_ids.discard(ticket.ticket_id)
        if self._active_ticket_by_stream.get(ticket.stream_id) == ticket.ticket_id:
            self._active_ticket_by_stream.pop(ticket.stream_id, None)

        # Decode with optional compact C=32 override while keeping canonical limits.
        decoder = self.arbiter.decoder
        if coords_per_actuator is not None and int(coords_per_actuator) != self.layout.coords_per_actuator:
            tmp_layout = ActionToken10kLayout(
                n_actuators=self.n_actuators,
                coords_per_actuator=int(coords_per_actuator),
                token_duration_ms=self.layout.token_duration_ms,
                tail_horizon_ms=self.layout.tail_horizon_ms,
                strict_extension_zero=self.layout.strict_extension_zero,
                require_c2_join=self.layout.require_c2_join,
            )
            from .high_dim_action_token_arbiter import HighDimActionTokenDecoder

            decoder = HighDimActionTokenDecoder(tmp_layout)
        try:
            decoded, raw_digest = decoder.decode(raw_token)
        except (TypeError, ValueError) as exc:
            return _deny(f"decode_error:{exc}")

        canon_cmd = quantize_decoded_splines_inward(
            decoded,
            active_duration_ms=self.layout.token_duration_ms,
            tail_duration_ms=self.layout.tail_horizon_ms,
            authority_scale_q16=ticket.authority_scale_q16,
            damping_owner=self.arbiter.damping_owner,
        )

        n = self.n_actuators
        tiers = (
            [max(0, min(2, int(priority_tiers[i]))) for i in range(n)]
            if priority_tiers is not None
            else [0 if j < 14 else (1 if j < 36 else 2) for j in range(n)]
        )
        t_set = {int(x) for x in tendon_indices}
        t_map_mn = {int(k): int(round(float(v) * _MILLI)) for k, v in (tendon_tensions_n or {}).items()}
        mask_lo = int(allowed_joint_mask_u128) & 0xFFFF_FFFF_FFFF_FFFF
        mask_hi = (int(allowed_joint_mask_u128) >> 64) & 0xFFFF_FFFF_FFFF_FFFF
        bus_mv = max(0, int(round(float(bus_voltage_v) * _MILLI)))
        stiff_req_mj = max(0, int(round(float(stiffness_energy_req_j) * _MILLI)))
        tank_mj = max(0, int(round(float(tank_available_j) * _MILLI)))

        elapsed_delay_ns = max(0, eff_now - ticket.observed_mono_ns)
        tube_scale_q16 = int(getattr(self.drift_eprocess, "tube_scale_q16", Q16_ONE)) if self.drift_eprocess is not None else Q16_ONE
        if self.drift_eprocess is not None and bool(getattr(self.drift_eprocess, "shift_detected", False)):
            return _deny("conformal_eprocess_shift_halt", raw_digest, 15, {"tube_scale_q16": tube_scale_q16})

        if self.drift_eprocess is not None or self.tracking_err_bound_urad > 0 or self.vel_err_bound_urad_s > 0:
            from .latent_cbf_and_capture_point import compute_delay_drift_tracking_tube

            max_live_dq = max((abs(x) for x in ticket.live_dq_urad_s), default=0)
            max_ddq = max((int(round(float(x) * _URAD)) for x in self.arbiter.ddq_max), default=0)
            eff_track_err_urad, eff_vel_err_urad_s = compute_delay_drift_tracking_tube(
                self.tracking_err_bound_urad,
                self.vel_err_bound_urad_s,
                elapsed_delay_ns=elapsed_delay_ns,
                max_live_abs_dq_urad_s=max_live_dq,
                max_ddq_urad_s2=max_ddq,
                tube_scale_q16=tube_scale_q16,
            )
        else:
            eff_track_err_urad = 0
            eff_vel_err_urad_s = 0

        if self.require_capture_point_viability or (self.support_polygon_spec is not None and capture_point_state is not None):
            if self.support_polygon_spec is None or capture_point_state is None:
                return _deny("missing_capture_point_state", raw_digest, 16)
            cp_join = self.support_polygon_spec.evaluate(
                com_xyz_mm=capture_point_state.join_com_mm,
                vcom_xy_mm_s=capture_point_state.join_vcom_mm_s,
                tube_scale_q16=tube_scale_q16,
                use_native=eff_native,
            )
            cp_tail = self.support_polygon_spec.evaluate(
                com_xyz_mm=capture_point_state.tail_com_mm,
                vcom_xy_mm_s=capture_point_state.tail_vcom_mm_s,
                tube_scale_q16=tube_scale_q16,
                use_native=eff_native,
            )
            if not cp_join["viable"] or not cp_tail["viable"]:
                return _deny(
                    "capture_point_outside_support_polygon",
                    raw_digest,
                    16,
                    {"capture_point_join": cp_join, "capture_point_tail": cp_tail, "tube_scale_q16": tube_scale_q16},
                )

        if self.latent_cbf_spec is not None:
            if latent_transition is None:
                if getattr(self.latent_cbf_spec, "mandatory", False):
                    return _deny("missing_latent_cbf_transition", raw_digest, 17)
            else:
                from .latent_cbf_and_capture_point import evaluate_latent_world_cbf

                lcbf = evaluate_latent_world_cbf(
                    self.latent_cbf_spec,
                    latent_transition,
                    tube_scale_q16=tube_scale_q16,
                    use_native=eff_native,
                )
                if not lcbf["safe"]:
                    return _deny(
                        "latent_world_cbf_margin_violated",
                        raw_digest,
                        17,
                        {"latent_cbf": lcbf, "tube_scale_q16": tube_scale_q16},
                    )

        def _run_batch(cmd_obj: CanonicalCommand) -> Dict[str, Any]:
            joints_payload = self._build_batch_joints(
                cmd_obj,
                ticket=ticket,
                priority_tiers=tiers,
                tendon_indices=t_set,
                tendon_tensions_mn=t_map_mn,
            )
            return eval_canonical_128dof_batch_py(
                joints=joints_payload,
                allowed_mask_lo=mask_lo,
                allowed_mask_hi=mask_hi,
                c0_splice_tol_urad=int(round(self.arbiter.c0_splice_tol_rad * _URAD)),
                c1_splice_tol_urad_s=int(round(self.arbiter.c1_splice_tol_rad_s * _URAD)),
                join_c1_tol_urad_s=int(round(self.arbiter.join_c1_tol_rad_s * _URAD)),
                active_duration_ms=self.layout.token_duration_ms,
                tail_duration_ms=self.layout.tail_horizon_ms,
                authority_scale_q16=ticket.authority_scale_q16,
                tracking_err_bound_urad=eff_track_err_urad,
                vel_err_bound_urad_s=eff_vel_err_urad_s,
                tendon_min_pretension_mn=eff_bus.tendon_min_pretension_mn,
                tendon_max_snap_mn=eff_bus.tendon_max_snap_mn,
                stiffness_energy_req_mj=stiff_req_mj,
                tank_available_mj=tank_mj,
                max_motoring_power_mw=eff_bus.max_motoring_power_mw,
                max_regen_absorb_mw=eff_bus.max_regen_absorb_mw,
                bus_voltage_mv=bus_mv,
                bus_uvlo_crit_mv=eff_bus.bus_uvlo_crit_mv,
                bus_ovp_regen_crit_mv=eff_bus.bus_ovp_regen_crit_mv,
                use_native=eff_native,
                bridge=self._bridge if eff_native else None,
            )

        dec1 = _run_batch(canon_cmd)
        if not dec1["permitted"]:
            reason = BERNSTEIN_VERDICT_REASONS.get(int(dec1["verdict"]), f"batch_fault_{dec1['verdict']}")
            return _deny(reason, raw_digest, int(dec1["verdict"]), {"failed_joint_index": dec1["failed_joint_index"], "flags": dec1["flags"]})

        final_cmd = canon_cmd
        final_dec = dec1
        adjustment_applied = False
        if dec1["needs_derate"]:
            if not self.allow_one_pass_derate:
                return _deny("bus_derate_disallowed", raw_digest, 14, {"tier_torque_scale_q16": dec1["tier_torque_scale_q16"]})
            adjustment_applied = True
            final_cmd = canon_cmd.scale_once(
                tier_torque_scale_q16=dec1["tier_torque_scale_q16"],
                stiffness_scale_q16=dec1["stiffness_scale_q16"],
                priority_tiers=tiers,
            )
            final_dec = _run_batch(final_cmd)
            if force_unconverged_test or (not final_dec["permitted"]) or final_dec["needs_derate"]:
                return _deny(
                    "envelope_recheck_unconverged",
                    raw_digest,
                    14,
                    {
                        "pass1_tier_scales": dec1["tier_torque_scale_q16"],
                        "pass2_needs_derate": final_dec["needs_derate"],
                        "pass2_permitted": final_dec["permitted"],
                    },
                )

        # Build backward-compatible bus_report carrying the ACTUAL final approved torques.
        mid_tau_safe = [
            round(float(jc.tau_ff_m_nm[2] + jc.tau_ff_m_nm[3]) / (2.0 * _MILLI), 6)
            for jc in final_cmd.joints
        ]
        min_tq = min(dec1["tier_torque_scale_q16"])
        bus_report = {
            "ok": True,
            "n_actuators": n,
            "net_bus_power_w": round(float(final_dec["peak_motoring_mw"]) / _MILLI, 4),
            "peak_motoring_w": round(float(final_dec["peak_motoring_mw"]) / _MILLI, 4),
            "peak_regen_w": round(float(final_dec["peak_regen_mw"]) / _MILLI, 4),
            "regen_clamped": bool(dec1["regen_clamped"]),
            "min_torque_scale": round(float(min_tq) / float(Q16_ONE), 6),
            "min_stiffness_scale": round(float(dec1["stiffness_scale_q16"]) / float(Q16_ONE), 6),
            "tier_torque_scale_q16": list(dec1["tier_torque_scale_q16"]),
            "adjustment_applied": adjustment_applied,
            "denied_joints": [],
            "tau_safe": mid_tau_safe,
        }

        canon_sha = final_cmd.canonical_command_sha256()
        approved = ApprovedCommand(
            canonical_command=final_cmd,
            proposal_sha256=raw_digest,
            canonical_command_sha256=canon_sha,
            adjustment_applied=adjustment_applied,
            tier_torque_scale_q16=tuple(int(x) for x in dec1["tier_torque_scale_q16"]),  # type: ignore[arg-type]
            stiffness_scale_q16=int(dec1["stiffness_scale_q16"]),
            peak_motoring_mw=int(final_dec["peak_motoring_mw"]),
            peak_regen_mw=int(final_dec["peak_regen_mw"]),
            regen_clamped=bool(dec1["regen_clamped"]),
            bus_report=bus_report,
        )

        # Atomic commit to arbiter + APFX v4 (+ legacy APFX v3 with SCALED approved channels!).
        seq_v4 = None
        if slot_v4 is not None:
            seq_v4 = slot_v4.publish_canonical_command(final_cmd, t_issued_ns=eff_now)
        seq_v3 = None
        approved_channels = [jc.to_decoded_spline() for jc in final_cmd.joints]
        if slot_v3 is not None:
            seq_v3 = slot_v3.write_spline_token(
                approved_channels,
                t_issued_ns=eff_now,
                authority_q16=ticket.authority_scale_q16,
                fallback_kd=self.arbiter.fallback_kd,
            )

        witness = {
            "schema": "vla-token-witness/2",
            "decision": "allow",
            "observation_ticket_id": ticket.ticket_id,
            "cam_frame_set_hash": ticket.frame_set_sha256,
            "semantic_bottleneck_digest": ticket.semantic_digest,
            "raw_action_token_sha256": raw_digest,
            "proposal_sha256": raw_digest,
            "canonical_command_sha256": canon_sha,
            "certified_spline_sha256": canon_sha,
            "profile_digest_sha256": self.profile_digest32.hex(),
            "units_schema": "urad_mnm_mnm_per_rad_mnms_per_rad",
            "backend_revision": f"rust_abi_{self._bridge.abi_version:#x}" if (eff_native and self._bridge is not None) else "python_fallback",
            "adjustment_applied": adjustment_applied,
            "tier_torque_scale_q16": list(approved.tier_torque_scale_q16),
            "stiffness_scale_q16": approved.stiffness_scale_q16,
            "peak_motoring_mw": approved.peak_motoring_mw,
            "peak_regen_mw": approved.peak_regen_mw,
            "regen_clamped": approved.regen_clamped,
            "authority_scale_q16": ticket.authority_scale_q16,
            "n_actuators": n,
            "token_dim": int(n * (coords_per_actuator if coords_per_actuator is not None else self.layout.coords_per_actuator)),
            "token_duration_ms": self.layout.token_duration_ms,
            "tail_horizon_ms": self.layout.tail_horizon_ms,
            "damping_owner": self.arbiter.damping_owner,
            "bottleneck_verdict": int(ticket.bottleneck_report.get("verdict", 0)) if ticket.bottleneck_report else 0,
            "stop_generation": self._stop_generation,
            "committed_seq": seq_v4 if seq_v4 is not None else seq_v3,
        }
        self.arbiter.commit_canonical_command(final_cmd, witness=witness)
        return PublicationReceipt(
            allowed=True,
            reason="world_action_token_10k_certified",
            stop_generation=self._stop_generation,
            committed_seq_v4=seq_v4,
            committed_seq_v3=seq_v3,
            approved_command=approved,
            vla_token_witness=witness,
        )


__all__ = [
    "ApprovedCommand",
    "ControlSession",
    "ObservationTicket",
    "PublicationReceipt",
    "compute_joint_order_digest32",
    "compute_profile_digest32",
]
