"""CiA 402 CANopen drive transport (pure stdlib, fail-closed).

Implements the subset needed for a deterministic damping-stop path on servo
drives: NMT commands, SDO expedited transfers, EMCY decoding, and the CiA 402
state machine with its controlword/statusword protocol.  Illegal state
transitions raise :class:`CanopenStateError` instead of silently ignoring the
command; an unknown statusword decodes to ``UNKNOWN`` and accepts no enable
command.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# CiA 402 state machine
# ---------------------------------------------------------------------------

CONTROL_SHUTDOWN = 0x0006
CONTROL_SWITCH_ON = 0x0007
CONTROL_ENABLE_OPERATION = 0x000F
CONTROL_DISABLE_VOLTAGE = 0x0000
CONTROL_QUICK_STOP = 0x0002
CONTROL_DISABLE_OPERATION = 0x0007
CONTROL_FAULT_RESET = 0x0080


class DriveState(str, Enum):
    NOT_READY_TO_SWITCH_ON = "NOT_READY_TO_SWITCH_ON"
    SWITCH_ON_DISABLED = "SWITCH_ON_DISABLED"
    READY_TO_SWITCH_ON = "READY_TO_SWITCH_ON"
    SWITCHED_ON = "SWITCHED_ON"
    OPERATION_ENABLED = "OPERATION_ENABLED"
    QUICK_STOP = "QUICK_STOP"
    FAULT_REACTION_ACTIVE = "FAULT_REACTION_ACTIVE"
    FAULT = "FAULT"
    UNKNOWN = "UNKNOWN"


def decode_statusword(statusword: int) -> DriveState:
    """Decode a CiA 402 statusword into a :class:`DriveState`."""
    sw = int(statusword) & 0xFFFF
    if sw & 0x08:
        return DriveState.FAULT_REACTION_ACTIVE if (sw & 0x4F) == 0x0F else DriveState.FAULT
    masked = sw & 0x6F
    if masked == 0x27:
        return DriveState.OPERATION_ENABLED
    if masked == 0x23:
        return DriveState.SWITCHED_ON
    if masked == 0x21:
        return DriveState.READY_TO_SWITCH_ON
    if (sw & 0x4F) == 0x40:
        return DriveState.SWITCH_ON_DISABLED
    if (sw & 0x4F) == 0x00:
        return DriveState.NOT_READY_TO_SWITCH_ON
    if masked == 0x07:
        return DriveState.QUICK_STOP
    return DriveState.UNKNOWN


# controlword that is legal from each state
_ALLOWED: Dict[DriveState, Dict[str, int]] = {
    DriveState.SWITCH_ON_DISABLED: {"shutdown": CONTROL_SHUTDOWN, "fault_reset": CONTROL_FAULT_RESET},
    DriveState.READY_TO_SWITCH_ON: {"switch_on": CONTROL_SWITCH_ON, "shutdown": CONTROL_SHUTDOWN, "quick_stop": CONTROL_QUICK_STOP},
    DriveState.SWITCHED_ON: {"enable_operation": CONTROL_ENABLE_OPERATION, "shutdown": CONTROL_SHUTDOWN, "quick_stop": CONTROL_QUICK_STOP},
    DriveState.OPERATION_ENABLED: {"disable_operation": CONTROL_DISABLE_OPERATION, "shutdown": CONTROL_SHUTDOWN, "quick_stop": CONTROL_QUICK_STOP},
    DriveState.QUICK_STOP: {"shutdown": CONTROL_SHUTDOWN, "fault_reset": CONTROL_FAULT_RESET},
    DriveState.FAULT: {"fault_reset": CONTROL_FAULT_RESET},
    # CiA 402 permits a fault reset from fault-reaction-active.
    DriveState.FAULT_REACTION_ACTIVE: {"fault_reset": CONTROL_FAULT_RESET},
    DriveState.NOT_READY_TO_SWITCH_ON: {},
    DriveState.UNKNOWN: {},
}


class CanopenStateError(RuntimeError):
    """Raised when a controlword is illegal for the current drive state."""


@dataclass
class CanopenDrive:
    """Minimal CiA 402 drive state tracker."""

    node_id: int = 1
    state: DriveState = DriveState.NOT_READY_TO_SWITCH_ON
    statusword: int = 0
    last_controlword: int = 0

    def apply_statusword(self, statusword: int) -> DriveState:
        self.statusword = int(statusword) & 0xFFFF
        self.state = decode_statusword(self.statusword)
        return self.state

    def command(self, name: str) -> int:
        """Return the controlword for ``name`` and update the tracked state."""
        table = _ALLOWED.get(self.state)
        if table is None or name not in table:
            raise CanopenStateError(f"command {name!r} illegal in state {self.state.value}")
        cw = table[name]
        self.last_controlword = cw
        # optimistic local transition; the real state comes from the next statusword
        if name == "fault_reset":
            self.state = DriveState.SWITCH_ON_DISABLED
        elif name == "shutdown":
            self.state = DriveState.READY_TO_SWITCH_ON
        elif name == "switch_on":
            self.state = DriveState.SWITCHED_ON
        elif name == "enable_operation":
            self.state = DriveState.OPERATION_ENABLED
        elif name in ("quick_stop", "disable_operation"):
            self.state = DriveState.QUICK_STOP if name == "quick_stop" else DriveState.SWITCHED_ON
        return cw

    def enable(self) -> List[int]:
        """Run the standard enable sequence from ``SWITCH_ON_DISABLED``."""
        seq = [self.command("shutdown"), self.command("switch_on"), self.command("enable_operation")]
        return seq

    def damping_stop(self) -> int:
        """Best-effort safe stop: quick-stop if enabled, else shutdown/disable voltage."""
        if self.state == DriveState.OPERATION_ENABLED:
            return self.command("quick_stop")
        if self.state in (DriveState.SWITCHED_ON, DriveState.READY_TO_SWITCH_ON):
            return self.command("shutdown")
        self.last_controlword = CONTROL_DISABLE_VOLTAGE
        return CONTROL_DISABLE_VOLTAGE


# ---------------------------------------------------------------------------
# CAN frames, NMT, SDO, EMCY
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CanFrame:
    can_id: int
    data: bytes
    extended: bool = False

    def __post_init__(self) -> None:
        if len(self.data) > 8:
            raise ValueError("classic CAN payload is at most 8 bytes")
        max_id = 0x1FFFFFFF if self.extended else 0x7FF
        if not 0 <= self.can_id <= max_id:
            raise ValueError(f"CAN id {self.can_id:#x} out of range")

    def to_bytes(self) -> bytes:
        id_flags = self.can_id | (0x80000000 if self.extended else 0)
        return struct.pack("<IB", id_flags, len(self.data)) + self.data

    @classmethod
    def from_bytes(cls, raw: bytes) -> "CanFrame":
        if len(raw) < 5:
            raise ValueError("CAN frame truncated")
        id_flags, dlc = struct.unpack_from("<IB", raw, 0)
        data = raw[5 : 5 + dlc]
        if len(data) != dlc:
            raise ValueError("CAN frame payload truncated")
        return cls(can_id=id_flags & 0x1FFFFFFF, data=data, extended=bool(id_flags & 0x80000000))


NMT_COMMANDS = {"start": 0x01, "stop": 0x02, "pre_operational": 0x80, "reset_node": 0x81, "reset_communication": 0x82}


def encode_nmt(command: str, node_id: int = 0) -> CanFrame:
    if command not in NMT_COMMANDS:
        raise ValueError(f"unknown NMT command: {command}")
    if not 0 <= node_id <= 127:
        raise ValueError("NMT node id must be 0..127")
    return CanFrame(can_id=0x000, data=bytes([NMT_COMMANDS[command], node_id]))


def encode_sdo_download(index: int, subindex: int, value: int, size: int = 4) -> CanFrame:
    """Expedited SDO download (client -> server) for 1/2/4-byte values."""
    if size not in (1, 2, 4):
        raise ValueError("expedited SDO supports 1, 2 or 4 byte values")
    # CiA 301: command 0x23 for 4 bytes, 0x27 for 3, 0x2B for 2, 0x2F for 1.
    cmd = 0x23 | ((4 - size) << 2)
    # index is 16-bit, subindex is one byte (CiA 301); unused bytes are zero-padded.
    payload = struct.pack("<HB", index & 0xFFFF, subindex & 0xFF) + int(value).to_bytes(size, "little", signed=False)
    data = bytes([cmd]) + payload
    return CanFrame(can_id=0x600, data=data + b"\x00" * (8 - len(data)))


def encode_sdo_upload(index: int, subindex: int) -> CanFrame:
    return CanFrame(can_id=0x600, data=bytes([0x40]) + struct.pack("<HB", index & 0xFFFF, subindex & 0xFF) + b"\x00" * 4)


def decode_sdo_response(frame: CanFrame) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Return ``(index, subindex, value)``; value is None for a failed/aborted transfer."""
    data = frame.data
    if len(data) < 8:
        raise ValueError("SDO response must be 8 bytes")
    cmd = data[0]
    index, subindex = struct.unpack_from("<HB", data, 1)
    if cmd == 0x80:  # abort
        abort_code = struct.unpack_from("<I", data, 4)[0]
        raise RuntimeError(f"SDO abort {abort_code:#x} for {index:#06x}:{subindex}")
    if cmd & 0xE0 == 0x40 and cmd & 0x02:  # expedited upload response
        n = (cmd >> 2) & 0x03
        size = 4 - n if n else 4
        return index, subindex, int.from_bytes(data[4 : 4 + size], "little")
    return index, subindex, None


@dataclass(frozen=True)
class Emcy:
    error_code: int
    error_register: int
    vendor: Tuple[int, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {"error_code": self.error_code, "error_register": self.error_register, "vendor": list(self.vendor)}


_EMCY_CLASSES = {
    0x0000: "no_error",
    0x1000: "generic_error",
    0x2000: "current",
    0x3000: "voltage",
    0x4000: "temperature",
    0x5000: "device_hardware",
    0x6000: "software",
    0x8000: "monitoring",
    0x9000: "external",
}


def decode_emcy(frame: CanFrame) -> Emcy:
    if len(frame.data) < 3:
        raise ValueError("EMCY payload too short")
    code, register = struct.unpack_from("<HB", frame.data, 0)
    return Emcy(error_code=code, error_register=register, vendor=tuple(frame.data[3:]))


def emcy_class(error_code: int) -> str:
    return _EMCY_CLASSES.get(int(error_code) & 0xF000, "reserved")
