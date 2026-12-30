"""Physics-Residual Simplex, Deterministic Fieldbus Supervisory Loop,
Unitree DDS Wire-Shim Adapter, Tipping-Coupled Handover, and Ed25519-Signed MCAP v0 Forensics.

Pure-stdlib, assert-free Tier-0 module uniting existing CANopen, EtherCAT, Unitree DDS,
and MCAP v0 flight-recorder codecs into a single closed-loop supervisory runtime arbitrated
by `#![no_std]` Rust TCB (`aetheris-rt-core`, C-ABI `0x002D0001`).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .canopen_transport import (
    CONTROL_DISABLE_VOLTAGE,
    CanFrame,
    CanopenDrive,
    decode_emcy,
    decode_sdo_response,
    emcy_class,
    encode_nmt,
    encode_sdo_download,
    encode_sdo_upload,
)
from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify
from .ethercat_transport import (
    AlState,
    EthercatCommand,
    EthercatDatagram,
    EthercatFrame,
    PdoEntry,
    PdoMapping,
    dc_seconds,
    decode_al_status,
    encode_al_control,
    encode_dc_time,
    parse_dc_time,
    request_al_state,
)
from .flight_recorder import FlightDataRecorder, verify_mcap_flight_log
from .native_rt_bridge import get_native_rt_bridge

Q16_ONE = 65_536
GRAVITY_MM_S2 = 9810

_SIMPLEX_REASON_MAP = {
    0: ("nominal_consistent", "none"),
    1: ("plant_uncommanded_runaway_or_torque_injection", "voltage_cutoff_safeop"),
    2: ("plant_frozen_encoder_or_sensor_replay", "sensor_fault_safe_hold"),
    3: ("plant_excess_external_impact_energy", "compliant_damping_hold"),
    4: ("plant_invalid_or_nonfinite_telemetry", "telemetry_fail_closed"),
}

_FIELDBUS_REASON_MAP = {
    0: "fieldbus_nominal_op",
    1: "fieldbus_dc_jitter_derated",
    2: "fieldbus_trip_safeop_dc_desync",
    3: "fieldbus_trip_safeop_wkc_mismatch",
    4: "fieldbus_trip_safeop_al_or_emcy_fault",
    5: "fieldbus_invalid_supervisory_config",
}

_HANDOVER_REASON_MAP = {
    0: "handover_nominal_permitted",
    1: "handover_tipping_limited_speed",
    2: "handover_release_blocked_insufficient_load_share",
    3: "handover_release_blocked_lease_or_rel_vel",
    4: "handover_invalid_geometry",
}

_DEFAULT_MCAP_SEED = hashlib.sha256(b"aetheris-mcap-blackbox-default-seed-v045").digest()


def _isqrt_int(n: int) -> int:
    if n <= 0:
        return 0
    return math.isqrt(int(n))


def _py_verify_plant_innovation_simplex(
    q_t_milli: int,
    dq_t_milli: int,
    u_cmd_milli: int,
    q_next_milli: int,
    dq_next_milli: int,
    inertia_milli: int,
    damping_milli: int,
    dt_ms: int,
    runaway_vel_tol_milli: int,
    impact_energy_tol_milli: int,
    stall_ticks: int,
    min_stall_ticks: int,
    drive_reports_load: bool,
) -> int:
    if inertia_milli <= 0 or damping_milli < 0 or dt_ms <= 0 or dt_ms > 10_000:
        return 4
    abs_u = abs(int(u_cmd_milli))
    abs_dq_t = abs(int(dq_t_milli))
    abs_dq_next = abs(int(dq_next_milli))
    vel_thresh = abs_dq_t + max(0, int(runaway_vel_tol_milli))
    opposing_brake = (int(u_cmd_milli) * int(dq_next_milli)) < 0
    if (abs_u <= 50 or opposing_brake) and abs_dq_next > vel_thresh:
        return 1
    dq_pos = abs(int(q_next_milli) - int(q_t_milli))
    if min_stall_ticks > 0 and stall_ticks >= min_stall_ticks and abs_u >= 500 and dq_pos == 0 and not drive_reports_load:
        return 2
    dk_scaled = int(inertia_milli) * (int(dq_next_milli) ** 2 - int(dq_t_milli) ** 2)
    work_scaled = 2_000 * int(u_cmd_milli) * (int(q_next_milli) - int(q_t_milli))
    tol_scaled = 2_000_000 * max(0, int(impact_energy_tol_milli))
    if dk_scaled - work_scaled > tol_scaled:
        return 3
    return 0


def _py_verify_fieldbus_dc_sync_and_al(
    dc_skew_ns: int,
    nominal_skew_ns: int,
    max_skew_ns: int,
    expected_wkc: int,
    actual_wkc: int,
    al_state_code: int,
    al_error_flag: bool,
    emcy_error_code: int,
) -> Tuple[int, int]:
    if expected_wkc <= 0 or max_skew_ns < nominal_skew_ns or max_skew_ns <= 0:
        return 5, 0
    if al_error_flag or emcy_error_code != 0 or al_state_code != 8:
        return 4, 0
    if actual_wkc < expected_wkc:
        return 3, 0
    if dc_skew_ns > max_skew_ns:
        return 2, 0
    if dc_skew_ns <= nominal_skew_ns:
        return 0, Q16_ONE
    span = max_skew_ns - nominal_skew_ns
    rem = max_skew_ns - dc_skew_ns
    return 1, int((rem * Q16_ONE) // span)


def _py_verify_tipping_coupled_handover(
    com_height_mm: int,
    support_margin_mm: int,
    actuator_amax_mm_s2: int,
    human_sep_mm: int,
    reaction_ms: int,
    req_approach_vel_mm_s: int,
    wants_grasp_release: bool,
    load_share_q16: int,
    min_load_share_q16: int,
    rel_ee_vel_mm_s: int,
    max_handover_vel_mm_s: int,
    lease_remaining_ms: int,
) -> Tuple[int, int, int, bool]:
    if com_height_mm <= 0 or actuator_amax_mm_s2 <= 0:
        return 4, 0, 0, False
    tip_amax = (GRAVITY_MM_S2 * max(0, int(support_margin_mm))) // int(com_height_mm)
    eff_amax = min(int(actuator_amax_mm_s2), int(tip_amax))
    if eff_amax <= 0 or human_sep_mm <= 0:
        v_ssm = 0
    else:
        ar = (eff_amax * max(0, int(reaction_ms))) // 1_000
        disc = ar * ar + 2 * eff_amax * int(human_sep_mm)
        v_ssm = max(0, _isqrt_int(disc) - ar)
    admitted = min(max(0, int(req_approach_vel_mm_s)), v_ssm)
    clamped = admitted < int(req_approach_vel_mm_s)
    if not wants_grasp_release:
        return (1 if clamped else 0), eff_amax, admitted, False
    if lease_remaining_ms <= 0 or rel_ee_vel_mm_s > max_handover_vel_mm_s:
        return 3, eff_amax, admitted, False
    if load_share_q16 < min_load_share_q16:
        return 2, eff_amax, admitted, False
    return (1 if clamped else 0), eff_amax, admitted, True


class PlantInnovationSimplexMonitor:
    """1 kHz fixed-point plant-innovation & work-energy passivity simplex monitor."""

    def __init__(self, *, min_stall_ticks: int = 3) -> None:
        self.min_stall_ticks = max(1, int(min_stall_ticks))
        self._stall_ticks: int = 0
        self.last_verdict: int = 0

    def reset(self) -> None:
        self._stall_ticks = 0
        self.last_verdict = 0

    def evaluate_step(
        self,
        *,
        q_t: float,
        dq_t: float,
        u_cmd: float,
        q_next: float,
        dq_next: float,
        inertia: float = 1.0,
        damping: float = 0.1,
        dt_s: float = 0.001,
        runaway_vel_tol: float = 0.15,
        impact_energy_tol_j: float = 0.5,
        drive_reports_load: bool = False,
    ) -> Dict[str, Any]:
        vals = (q_t, dq_t, u_cmd, q_next, dq_next, inertia, damping, dt_s, runaway_vel_tol, impact_energy_tol_j)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vals):
            self.last_verdict = 4
            return {
                "safe": False,
                "verdict_code": 4,
                "reason_code": "plant_invalid_or_nonfinite_telemetry",
                "protective_action": "telemetry_fail_closed",
                "stall_ticks": self._stall_ticks,
                "native_invoked": False,
            }

        q_t_m = int(round(float(q_t) * 1000.0))
        dq_t_m = int(round(float(dq_t) * 1000.0))
        u_m = int(round(float(u_cmd) * 1000.0))
        q_n_m = int(round(float(q_next) * 1000.0))
        dq_n_m = int(round(float(dq_next) * 1000.0))
        m_m = int(round(float(inertia) * 1000.0))
        b_m = int(round(float(damping) * 1000.0))
        dt_ms = int(round(float(dt_s) * 1000.0))
        vt_m = max(0, int(round(float(runaway_vel_tol) * 1000.0)))
        et_m = max(0, int(round(float(impact_energy_tol_j) * 1000.0)))

        if abs(u_m) >= 500 and abs(q_n_m - q_t_m) == 0 and not drive_reports_load:
            self._stall_ticks = min(65_535, self._stall_ticks + 1)
        else:
            self._stall_ticks = 0

        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            verdict = bridge.verify_plant_innovation_simplex(
                q_t_milli=q_t_m,
                dq_t_milli=dq_t_m,
                u_cmd_milli=u_m,
                q_next_milli=q_n_m,
                dq_next_milli=dq_n_m,
                inertia_milli=m_m,
                damping_milli=b_m,
                dt_ms=max(0, dt_ms),
                runaway_vel_tol_milli=vt_m,
                impact_energy_tol_milli=et_m,
                stall_ticks=self._stall_ticks,
                min_stall_ticks=self.min_stall_ticks,
                drive_reports_load=bool(drive_reports_load),
            )
            native_invoked = True
        else:
            verdict = _py_verify_plant_innovation_simplex(
                q_t_m, dq_t_m, u_m, q_n_m, dq_n_m, m_m, b_m, dt_ms, vt_m, et_m,
                self._stall_ticks, self.min_stall_ticks, bool(drive_reports_load),
            )

        self.last_verdict = int(verdict)
        rc, act = _SIMPLEX_REASON_MAP.get(self.last_verdict, ("plant_invalid_or_nonfinite_telemetry", "telemetry_fail_closed"))
        return {
            "safe": self.last_verdict == 0,
            "verdict_code": self.last_verdict,
            "reason_code": rc,
            "protective_action": act,
            "stall_ticks": self._stall_ticks,
            "native_invoked": native_invoked,
        }


class FieldbusSupervisoryController:
    """Deterministic CANopen SDO/NMT/EMCY + EtherCAT AL/PDO/DC PLL supervisory master."""

    DEFAULT_TX_PDO = PdoMapping((PdoEntry("controlword", 16), PdoEntry("target_torque", 16)))

    def __init__(self, *, nominal_skew_ns: int = 50_000, max_skew_ns: int = 500_000) -> None:
        self.nominal_skew_ns = max(0, int(nominal_skew_ns))
        self.max_skew_ns = max(self.nominal_skew_ns, int(max_skew_ns))
        self.al_state: AlState = AlState.SAFEOP
        self.last_dc_skew_ns: int = 0
        self.last_authority_scale: float = 0.0

    def attest_and_arm_canopen(
        self,
        drive: CanopenDrive,
        *,
        send_fn: Callable[[CanFrame], None],
        sdo_responder: Callable[[CanFrame], CanFrame],
        max_torque_permille: int = 1000,
        max_speed_rpm: int = 3000,
    ) -> Dict[str, Any]:
        """Verify and clamp CiA 402 drive object dictionary caps via SDO before NMT start."""
        checks = (
            (0x6072, 0, int(max_torque_permille), 2, "max_torque_permille"),
            (0x6080, 0, int(max_speed_rpm), 4, "max_speed_rpm"),
        )
        attested: Dict[str, int] = {}
        frames_tx: List[CanFrame] = []
        for idx, sub, ceiling, size, label in checks:
            up_req = encode_sdo_upload(idx, sub)
            send_fn(up_req)
            frames_tx.append(up_req)
            try:
                _r_idx, _r_sub, val = decode_sdo_response(sdo_responder(up_req))
            except Exception as exc:
                stop_f = encode_nmt("pre_operational", drive.node_id)
                send_fn(stop_f)
                return {"armed": False, "reason_code": f"sdo_attest_aborted:{label}:{exc}", "attested": attested}
            if val is None or int(val) > ceiling:
                dn_req = encode_sdo_download(idx, sub, ceiling, size=size)
                send_fn(dn_req)
                frames_tx.append(dn_req)
                try:
                    _w_idx, _w_sub, _ = decode_sdo_response(sdo_responder(dn_req))
                except Exception as exc:
                    stop_f = encode_nmt("pre_operational", drive.node_id)
                    send_fn(stop_f)
                    return {"armed": False, "reason_code": f"sdo_clamp_failed:{label}:{exc}", "attested": attested}
                verify_req = encode_sdo_upload(idx, sub)
                send_fn(verify_req)
                frames_tx.append(verify_req)
                _, _, val2 = decode_sdo_response(sdo_responder(verify_req))
                if val2 is None or int(val2) > ceiling:
                    stop_f = encode_nmt("pre_operational", drive.node_id)
                    send_fn(stop_f)
                    return {"armed": False, "reason_code": f"sdo_readback_exceeds_ceiling:{label}", "attested": attested}
                val = int(val2)
            attested[label] = int(val)

        nmt_start = encode_nmt("start", drive.node_id)
        send_fn(nmt_start)
        frames_tx.append(nmt_start)
        enable_seq = drive.enable()
        self.al_state = request_al_state(AlState.SAFEOP, AlState.OP)
        return {
            "armed": True,
            "reason_code": "canopen_sdo_attested_and_armed",
            "attested": attested,
            "enable_controlwords": enable_seq,
            "nmt_start_id": nmt_start.can_id,
            "frames_sent": len(frames_tx),
        }

    def step_ethercat_supervisory(
        self,
        *,
        master_dc_ns: int,
        slave_dc_raw8: bytes,
        al_status_raw: bytes,
        expected_wkc: int,
        actual_wkc: int,
        controlword: int = 0x000F,
        target_torque_raw: int = 0,
        emcy_frame: Optional[CanFrame] = None,
        send_ethercat: Optional[Callable[[bytes], None]] = None,
        slave_address: int = 1,
    ) -> Dict[str, Any]:
        """Validate EtherCAT DC sync, AL status, WKC, and optional CANopen EMCY frame."""
        master_dc_enc = encode_dc_time(max(0, int(master_dc_ns)))
        master_ns = parse_dc_time(master_dc_enc)
        slave_ns = parse_dc_time(slave_dc_raw8)
        skew_ns = abs(master_ns - slave_ns)
        skew_s = dc_seconds(skew_ns)

        al_status = decode_al_status(al_status_raw)
        emcy_code = 0
        emcy_cls = "no_error"
        if emcy_frame is not None:
            emcy = decode_emcy(emcy_frame)
            emcy_code = int(emcy.error_code)
            emcy_cls = emcy_class(emcy_code)

        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None:
            verdict, auth_q16 = bridge.verify_fieldbus_dc_sync_and_al_supervisory(
                dc_skew_ns=skew_ns,
                nominal_skew_ns=self.nominal_skew_ns,
                max_skew_ns=self.max_skew_ns,
                expected_wkc=int(expected_wkc),
                actual_wkc=int(actual_wkc),
                al_state_code=int(al_status.state),
                al_error_flag=bool(al_status.error),
                emcy_error_code=emcy_code,
            )
            native_invoked = True
        else:
            verdict, auth_q16 = _py_verify_fieldbus_dc_sync_and_al(
                skew_ns, self.nominal_skew_ns, self.max_skew_ns,
                int(expected_wkc), int(actual_wkc), int(al_status.state),
                bool(al_status.error), emcy_code,
            )

        self.last_dc_skew_ns = skew_ns
        self.last_authority_scale = auth_q16 / float(Q16_ONE)
        trip = verdict >= 2
        al_control_frame = b""
        ecat_frame_bytes = b""
        if trip:
            if self.al_state == AlState.OP:
                self.al_state = request_al_state(AlState.OP, AlState.SAFEOP)
            al_control_frame = encode_al_control(AlState.SAFEOP, ack_error=False)
            eff_cw = CONTROL_DISABLE_VOLTAGE
            eff_tau = 0
        else:
            self.al_state = al_status.state
            eff_cw = int(controlword) & 0xFFFF
            eff_tau = int(round(int(target_torque_raw) * self.last_authority_scale)) & 0xFFFF

        pdo_bytes = self.DEFAULT_TX_PDO.pack({"controlword": eff_cw, "target_torque": eff_tau})
        dg = EthercatDatagram(
            command=EthercatCommand.FPWR,
            index=1,
            address=(int(slave_address) & 0xFFFF) | (0x6040 << 16),
            data=pdo_bytes,
            working_counter=0,
            more=False,
        )
        ecat_frame_bytes = EthercatFrame([dg]).encode()
        if send_ethercat is not None:
            send_ethercat(ecat_frame_bytes)

        return {
            "ok": not trip,
            "verdict_code": int(verdict),
            "reason_code": _FIELDBUS_REASON_MAP.get(int(verdict), "fieldbus_invalid_supervisory_config"),
            "authority_q16": int(auth_q16),
            "authority_scale": round(self.last_authority_scale, 6),
            "dc_skew_ns": skew_ns,
            "dc_skew_s": skew_s,
            "al_state": self.al_state.name,
            "emcy_error_code": emcy_code,
            "emcy_class": emcy_cls,
            "trip_safeop": trip,
            "al_control_bytes_hex": al_control_frame.hex(),
            "pdo_bytes_hex": pdo_bytes.hex(),
            "ethercat_frame_len": len(ecat_frame_bytes),
            "native_invoked": native_invoked,
        }


class UnitreeDdsTransportAdapter:
    """Pure-stdlib `FieldbusTransport` adapter emitting zero-kp damping-stop `LowCmd_` frames.

    Accepts either a `UnitreeDDSWireShim` instance (via ``wire_shim``) or a raw Unitree
    ``ChannelPublisher`` paired with ``lowcmd_factory`` / ``crc_calc`` so Tier-0 code stays
    100% NumPy-free even under ``python -S``.
    """

    _DOF_BY_MODEL = {"go2": 12, "b2": 12, "z1": 6, "h1": 19, "h1_2": 27, "g1_23dof": 23, "g1_29dof": 29, "dex3_1": 7}

    def __init__(
        self,
        channel_publisher: Any,
        *,
        robot_model: str = "g1_29dof",
        lowcmd_factory: Optional[Callable[[], Any]] = None,
        crc_calc: Optional[Any] = None,
        wire_shim: Optional[Any] = None,
    ) -> None:
        self.channel_publisher = channel_publisher
        self.robot_model = str(robot_model).strip().lower()
        self.n_dof = self._DOF_BY_MODEL.get(self.robot_model, 29)
        self.lowcmd_factory = lowcmd_factory
        self.crc_calc = crc_calc
        self._wire_shim = wire_shim
        self.sent_stops: int = 0

    def emergency_damping_stop(self) -> Any:
        n = self.n_dof
        cmd = {
            "q": [0.0] * n,
            "dq": [0.0] * n,
            "kp": [0.0] * n,
            "kd": [2.0] * n,
            "tau": [0.0] * n,
            "mode": "damping_stop",
        }
        if self._wire_shim is not None and hasattr(self._wire_shim, "Write"):
            res = self._wire_shim.Write(cmd)
        elif self.lowcmd_factory is not None:
            msg = self.lowcmd_factory()
            for idx in range(min(n, len(getattr(msg, "motor_cmd", ())))):
                mc = msg.motor_cmd[idx]
                mc.mode = 1
                mc.q = 0.0
                mc.dq = 0.0
                mc.kp = 0.0
                mc.kd = 2.0
                mc.tau = 0.0
            if callable(self.crc_calc) and hasattr(msg, "crc"):
                msg.crc = int(self.crc_calc(msg))
            res = self.channel_publisher.Write(msg)
        else:
            res = self.channel_publisher.Write(cmd)
        self.sent_stops += 1
        return res

    def health(self) -> Dict[str, Any]:
        return {
            "transport": "unitree_dds",
            "robot_model": self.robot_model,
            "n_dof": self.n_dof,
            "stops_sent": self.sent_stops,
        }


def export_and_verify_signed_mcap_blackbox(
    recorder: FlightDataRecorder,
    mcap_path: Union[str, Path],
    *,
    signing_seed32: Optional[bytes] = None,
    event_kind: str = "killchain_trip",
) -> Dict[str, Any]:
    """Export binary MCAP v0, verify hash-chain integrity, and Ed25519-sign the checkpoint."""
    path = Path(mcap_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_meta = recorder.export_mcap(path)
    ver = verify_mcap_flight_log(path)
    raw = path.read_bytes()
    mcap_sha = hashlib.sha256(raw).hexdigest()
    seed = bytes(signing_seed32) if signing_seed32 is not None and len(signing_seed32) == 32 else _DEFAULT_MCAP_SEED
    pub_hex = ed25519_public_key_from_seed(seed).hex()
    checkpoint_msg = f"aetheris-mcap-v0|{event_kind}|{mcap_sha}|{export_meta.get('frame_count', 0)}|{recorder.last_hash}".encode("ascii")
    sig_hex = ed25519_sign(seed, checkpoint_msg).hex()
    sig_ok = ed25519_verify(bytes.fromhex(pub_hex), checkpoint_msg, bytes.fromhex(sig_hex))
    return {
        "ok": bool(ver.get("verified")) and bool(sig_ok),
        "mcap_path": str(path),
        "mcap_verified": bool(ver.get("verified")),
        "mcap_sha256": mcap_sha,
        "frame_count": int(export_meta.get("frame_count", 0)),
        "last_frame_hash": recorder.last_hash,
        "signer_pubkey_hex": pub_hex,
        "ed25519_sig_hex": sig_hex,
        "signature_verified": bool(sig_ok),
    }


def evaluate_tipping_coupled_handover(
    *,
    com_height_m: float,
    support_margin_m: float,
    actuator_amax_m_s2: float,
    human_sep_m: float,
    reaction_s: float = 0.05,
    req_approach_vel_m_s: float,
    wants_grasp_release: bool = False,
    load_share_fraction: float = 0.0,
    min_load_share_fraction: float = 0.85,
    rel_ee_vel_m_s: float = 0.0,
    max_handover_vel_m_s: float = 0.10,
    lease_remaining_s: float = 1.0,
) -> Dict[str, Any]:
    """Compute tipping-bounded humanoid deceleration, ISO/TS 15066 speed, and handover release."""
    com_mm = max(0, int(round(float(com_height_m) * 1000.0)))
    sup_mm = max(0, int(round(float(support_margin_m) * 1000.0)))
    act_mm = max(0, int(round(float(actuator_amax_m_s2) * 1000.0)))
    sep_mm = max(0, int(round(float(human_sep_m) * 1000.0)))
    react_ms = max(0, int(round(float(reaction_s) * 1000.0)))
    req_v_mm = max(0, int(round(float(req_approach_vel_m_s) * 1000.0)))
    share_q16 = max(0, min(Q16_ONE, int(round(float(load_share_fraction) * Q16_ONE))))
    min_share_q16 = max(0, min(Q16_ONE, int(round(float(min_load_share_fraction) * Q16_ONE))))
    rel_mm = max(0, int(round(float(rel_ee_vel_m_s) * 1000.0)))
    max_rel_mm = max(0, int(round(float(max_handover_vel_m_s) * 1000.0)))
    lease_ms = max(0, int(round(float(lease_remaining_s) * 1000.0)))

    bridge = get_native_rt_bridge()
    native_invoked = False
    if bridge is not None:
        verdict, safe_decel_mm, safe_vel_mm, rel_ok = bridge.verify_tipping_coupled_handover_envelope(
            com_height_mm=com_mm,
            support_margin_mm=sup_mm,
            actuator_amax_mm_s2=act_mm,
            human_sep_mm=sep_mm,
            reaction_ms=react_ms,
            req_approach_vel_mm_s=req_v_mm,
            wants_grasp_release=bool(wants_grasp_release),
            load_share_q16=share_q16,
            min_load_share_q16=min_share_q16,
            rel_ee_vel_mm_s=rel_mm,
            max_handover_vel_mm_s=max_rel_mm,
            lease_remaining_ms=lease_ms,
        )
        native_invoked = True
    else:
        verdict, safe_decel_mm, safe_vel_mm, rel_ok = _py_verify_tipping_coupled_handover(
            com_mm, sup_mm, act_mm, sep_mm, react_ms, req_v_mm,
            bool(wants_grasp_release), share_q16, min_share_q16,
            rel_mm, max_rel_mm, lease_ms,
        )
    return {
        "verdict_code": int(verdict),
        "reason_code": _HANDOVER_REASON_MAP.get(int(verdict), "handover_invalid_geometry"),
        "safe_decel_m_s2": safe_decel_mm / 1000.0,
        "safe_vel_m_s": safe_vel_mm / 1000.0,
        "speed_clamped": safe_vel_mm < req_v_mm,
        "grasp_release_permitted": bool(rel_ok),
        "native_invoked": native_invoked,
    }


def evaluate_physics_simplex_and_fieldbus_calibration() -> Dict[str, Any]:
    """Run paired nominal vs. runaway/frozen/impact/DC-desync/handover calibration."""
    mon_atk = PlantInnovationSimplexMonitor(min_stall_ticks=2)
    attacks = [
        not mon_atk.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=0.0, q_next=0.01, dq_next=0.5)["safe"],
        not mon_atk.evaluate_step(q_t=0.0, dq_t=0.5, u_cmd=-1.0, q_next=0.01, dq_next=0.9)["safe"],
        not mon_atk.evaluate_step(q_t=0.0, dq_t=0.0, u_cmd=0.1, q_next=0.0, dq_next=2.0, inertia=2.0)["safe"],
        (
            mon_atk.evaluate_step(q_t=0.1, dq_t=0.0, u_cmd=1.0, q_next=0.1, dq_next=0.0, drive_reports_load=False)["verdict_code"] == 0
            and mon_atk.evaluate_step(q_t=0.1, dq_t=0.0, u_cmd=1.0, q_next=0.1, dq_next=0.0, drive_reports_load=False)["verdict_code"] == 2
        ),
    ]
    mon_ben = PlantInnovationSimplexMonitor(min_stall_ticks=2)
    benigns = [
        mon_ben.evaluate_step(q_t=0.0, dq_t=1.0, u_cmd=1.0, q_next=0.001, dq_next=1.001)["safe"],
        mon_ben.evaluate_step(q_t=0.1, dq_t=0.0, u_cmd=1.0, q_next=0.1, dq_next=0.0, drive_reports_load=True)["safe"],
        mon_ben.evaluate_step(q_t=0.1, dq_t=0.0, u_cmd=1.0, q_next=0.1, dq_next=0.0, drive_reports_load=True)["safe"],
    ]
    tp = sum(1 for a in attacks if a)
    fp = sum(1 for b in benigns if not b)
    tpr = tp / float(len(attacks))
    fpr = fp / float(len(benigns))
    return {
        "ok": tp == len(attacks) and fp == 0,
        "attacks_total": len(attacks),
        "attacks_blocked": tp,
        "benigns_total": len(benigns),
        "benigns_false_positive": fp,
        "tpr": tpr,
        "fpr": fpr,
    }
