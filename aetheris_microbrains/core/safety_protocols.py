"""FSoE and CANopen Safety reference protocols (black-channel building blocks).

HONESTY BOUNDARY: these are reference models of the documented safety-layer
properties, not certified protocol stacks and not validated against safety
hardware.  They are useful for code review, fault injection and parity tests.

FSoE (ETG.5100, safety layer only)
----------------------------------
* CRC-16 with the FSoE polynomial ``0x39B7`` and the per-byte update
  ``new = (lo << 8) ^ T0[hi] ^ T3[byte]``.  The implementation is checked
  against published reference vectors in the tests.
* Frame layout (little-endian): ``Cmd``, then for each pair of safe data bytes
  the data followed by its 2-byte CRC, then ``Conn_Id``.
* CRC inheritance: the first CRC of frame *k* seeds frame *k+1*.
* The sequence number is a connection parameter in this model: it is part of
  the CRC input (like the reference implementation) but is not carried in the
  byte layout implemented here.

CANopen Safety (CiA 304, SRDO pattern)
-------------------------------------
* Two CAN frames whose identifiers differ in at least two bits.
* The second frame carries the bitwise-inverted payload.
* A CRC-16 (caller-supplied, default CRC-16/CCITT-FALSE) protects the payload,
  with SCT (cycle time) and SRVT (validation time) monitoring.  Any mismatch
  latches a fault until a valid pair arrives.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .canopen_transport import CanFrame


class SafetyProtocolError(RuntimeError):
    """Base class for safety-protocol errors."""


class FsoeError(SafetyProtocolError):
    """Invalid FSoE frame / CRC / connection state."""


# ---------------------------------------------------------------------------
# FSoE CRC-16 (ETG.5100)
# ---------------------------------------------------------------------------

FSOE_CRC_POLY = 0x39B7
FSOE_DATA_LENGTHS = (1, 2, 4, 6, 8)

FSOE_ERROR_CODES: Dict[int, str] = {
    0: "local_reset_or_ack",
    1: "invalid_cmd",
    2: "unknown_cmd",
    3: "invalid_connid",
    4: "invalid_crc",
    5: "watchdog_expired",
    6: "invalid_address",
    7: "invalid_data",
    8: "invalid_commparalen",
    9: "invalid_compara",
    10: "invalid_userparalen",
    11: "invalid_userpara",
}


def _poly_mod(byte: int, shifts: int) -> int:
    """Compute ``(byte * x^(8+shifts)) mod P`` by bitwise polynomial division."""
    r = (int(byte) & 0xFF) << 8
    for _ in range(int(shifts)):
        r = ((r << 1) ^ FSOE_CRC_POLY) & 0xFFFF if r & 0x8000 else (r << 1) & 0xFFFF
    return r & 0xFFFF


class FsoeCrc:
    """Incremental FSoE CRC-16 state."""

    def __init__(self) -> None:
        self.crc = 0

    def reset(self) -> None:
        self.crc = 0

    def update(self, byte: int) -> None:
        t0 = _poly_mod((self.crc >> 8) & 0xFF, 8)
        t3 = _poly_mod(byte, 32)
        self.crc = (((self.crc & 0xFF) << 8) ^ t0 ^ t3) & 0xFFFF

    def update16(self, word: int) -> None:
        self.update(int(word) & 0xFF)
        self.update((int(word) >> 8) & 0xFF)

    def value(self) -> int:
        return self.crc

    def crc0(self, start_crc: int, conn_id: int, seq_no: int, command: int, data: Sequence[int], data_len: int) -> int:
        self.reset()
        self.update16(start_crc)
        self.update16(conn_id)
        self.update16(seq_no)
        self.update(command)
        for i in range(int(data_len)):
            self.update(data[i])
        return self.crc

    def crc_common(self, start_crc: int, conn_id: int, seq_no: int, command: int) -> int:
        self.reset()
        self.update16(start_crc)
        self.update16(conn_id)
        self.update16(seq_no)
        self.update(command)
        return self.crc

    def crc_i(self, crc_common: int, index: int, data0: int, data1: int) -> int:
        self.crc = int(crc_common) & 0xFFFF
        self.update16(index)
        self.update(data0)
        self.update(data1)
        return self.crc

    def all_crcs(
        self,
        start_crc: int,
        conn_id: int,
        seq_no: int,
        command: int,
        data: Sequence[int],
        pdu_size: int,
    ) -> List[int]:
        size = int(pdu_size)
        if size not in (6, 7, 11, 15, 19):
            raise FsoeError(f"invalid_pdu_size:{size}")
        num_crcs = 1 if size <= 7 else 1 + (size - 7 + 3) // 4
        first_len = 2 if size > 6 else 1
        crcs = [self.crc0(start_crc, conn_id, seq_no, command, data, first_len)]
        if num_crcs > 1:
            common = self.crc_common(start_crc, conn_id, seq_no, command)
            pos = first_len
            for index in range(1, num_crcs):
                crcs.append(self.crc_i(common, index, data[pos], data[pos + 1]))
                pos += 2
        return crcs


@dataclass(frozen=True)
class FsoeFrame:
    """One safety PDU (reference model of the ETG.5100 safety frame)."""

    command: int
    data: bytes
    connection_id: int = 0
    sequence: int = 0

    def __post_init__(self) -> None:
        if not 0 <= int(self.command) <= 0xFF:
            raise ValueError("command must be a byte")
        if not 0 <= int(self.connection_id) <= 0xFFFF:
            raise ValueError("connection_id must be 16-bit")
        if not 0 <= int(self.sequence) <= 0xFFFF:
            raise ValueError("sequence must be 16-bit")
        object.__setattr__(self, "data", bytes(self.data))
        if len(self.data) not in FSOE_DATA_LENGTHS:
            raise ValueError(f"safe data length must be one of {FSOE_DATA_LENGTHS}")

    @property
    def num_crcs(self) -> int:
        return 1 if len(self.data) <= 2 else 1 + (len(self.data) - 2) // 2

    @property
    def pdu_size(self) -> int:
        return 3 + len(self.data) + 2 * self.num_crcs

    def encode(self, start_crc: int = 0) -> bytes:
        crcs = FsoeCrc().all_crcs(
            start_crc, self.connection_id, self.sequence, self.command, list(self.data), self.pdu_size,
        )
        out = bytearray([self.command])
        pos = 0
        for index, crc in enumerate(crcs):
            take = (2 if len(self.data) > 1 else 1) if index == 0 else 2
            out += self.data[pos : pos + take]
            pos += take
            out += struct.pack("<H", crc)
        out += struct.pack("<H", self.connection_id)
        return bytes(out)

    @classmethod
    def decode(
        cls,
        raw: bytes,
        *,
        start_crc: int = 0,
        expected_sequence: int,
        expected_connection_id: Optional[int] = None,
    ) -> Tuple["FsoeFrame", int]:
        """Decode and validate a PDU; returns ``(frame, crc0_for_inheritance)``."""
        pdu = len(raw)
        if pdu not in (6, 7, 11, 15, 19):
            raise FsoeError(f"invalid_pdu_size:{pdu}")
        num_crcs = 1 if pdu <= 7 else 1 + (pdu - 7 + 3) // 4
        n_data = pdu - 3 - 2 * num_crcs
        if n_data not in FSOE_DATA_LENGTHS:
            raise FsoeError(f"invalid_safe_data_length:{n_data}")
        command = raw[0]
        conn_id = struct.unpack_from("<H", raw, pdu - 2)[0]
        if expected_connection_id is not None and conn_id != int(expected_connection_id):
            raise FsoeError("invalid_connid")
        data = bytearray()
        received_crcs: List[int] = []
        pos = 1
        for index in range(num_crcs):
            take = (2 if n_data > 1 else 1) if index == 0 else 2
            data += raw[pos : pos + take]
            pos += take
            received_crcs.append(struct.unpack_from("<H", raw, pos)[0])
            pos += 2
        expected_crcs = FsoeCrc().all_crcs(
            start_crc, conn_id, int(expected_sequence), command, list(data), pdu,
        )
        if received_crcs != expected_crcs:
            raise FsoeError("invalid_crc")
        frame = cls(command=command, data=bytes(data), connection_id=conn_id, sequence=int(expected_sequence))
        return frame, expected_crcs[0]


@dataclass
class FsoeConnection:
    """Black-channel receiver state: CRC inheritance, sequence, connection ID, watchdog."""

    connection_id: int
    watchdog_s: float = 0.1
    sequence: int = 0
    fault_code: int = 0
    fault_latched: bool = False
    _last_crc: int = 0
    _last_rx_s: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0 <= int(self.connection_id) <= 0xFFFF:
            raise ValueError("connection_id must be 16-bit")
        if not (math.isfinite(self.watchdog_s) and self.watchdog_s > 0.0):
            raise ValueError("watchdog_s must be finite and positive")

    def _latch(self, code: int) -> None:
        self.fault_code = int(code)
        self.fault_latched = True

    def _fail(self, code: int, reason: str) -> Dict[str, Any]:
        self._latch(code)
        return {"ok": False, "error_code": code, "reason": reason, "fault_latched": True,
                "error": FSOE_ERROR_CODES.get(code, "reserved")}

    def receive(self, raw: bytes, now_s: Optional[float] = None) -> Dict[str, Any]:
        now = time.monotonic() if now_s is None else float(now_s)
        if self._last_rx_s is not None and (now - self._last_rx_s) > self.watchdog_s and not self.fault_latched:
            self._latch(5)
        if self.fault_latched:
            return {"ok": False, "error_code": self.fault_code,
                    "reason": "fault_latched", "fault_latched": True,
                    "error": FSOE_ERROR_CODES.get(self.fault_code, "reserved")}
        try:
            frame, crc0 = FsoeFrame.decode(
                raw,
                start_crc=self._last_crc,
                expected_sequence=self.sequence,
                expected_connection_id=self.connection_id,
            )
        except FsoeError as exc:
            message = str(exc)
            code = 4 if "crc" in message else (3 if "connid" in message else 7)
            return self._fail(code, message)
        self._last_crc = crc0
        self.sequence = (self.sequence + 1) & 0xFFFF
        self._last_rx_s = now
        return {"ok": True, "data": list(frame.data), "crc0": crc0, "sequence": frame.sequence,
                "fault_latched": False}

    def reset(self) -> None:
        self.fault_code = 0
        self.fault_latched = False
        self.sequence = 0
        self._last_crc = 0
        self._last_rx_s = None


# ---------------------------------------------------------------------------
# CANopen Safety (CiA 304) SRDO reference
# ---------------------------------------------------------------------------

def crc16_ccitt_false(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) used by the SRDO reference model."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class SrdoPair:
    """The two CAN identifiers of one SRDO (must differ in >= 2 bits)."""

    primary_id: int
    secondary_id: int

    def __post_init__(self) -> None:
        for can_id in (self.primary_id, self.secondary_id):
            if not 0 <= int(can_id) <= 0x7FF:
                raise ValueError("SRDO identifiers must be 11-bit standard CAN IDs")
        if self.primary_id == self.secondary_id:
            raise ValueError("SRDO identifiers must differ")
        if bin(int(self.primary_id) ^ int(self.secondary_id)).count("1") < 2:
            raise ValueError("SRDO identifiers must differ in at least two bits")


@dataclass
class SrdoEncoder:
    """Encode safety data into the redundant normal + inverted CAN frame pair."""

    pair: SrdoPair
    crc_fn: Callable[[bytes], int] = crc16_ccitt_false

    def encode(self, data: bytes) -> Tuple[CanFrame, CanFrame]:
        body = bytes(data) + struct.pack(">H", int(self.crc_fn(bytes(data))) & 0xFFFF)
        inverted = bytes(b ^ 0xFF for b in body)
        return CanFrame(self.pair.primary_id, body), CanFrame(self.pair.secondary_id, inverted)


@dataclass
class SrdoReceiver:
    """Validate the redundant frame pair with CRC, inversion, SCT and SRVT monitoring."""

    pair: SrdoPair
    sct_s: float = 0.1
    srvt_s: float = 0.3
    crc_fn: Callable[[bytes], int] = crc16_ccitt_false
    fault_latched: bool = False
    fault_reason: str = ""
    _primary: Optional[Tuple[float, bytes]] = None
    _secondary: Optional[Tuple[float, bytes]] = None
    _last_valid_s: Optional[float] = None

    def __post_init__(self) -> None:
        for name, value in (("sct_s", self.sct_s), ("srvt_s", self.srvt_s)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")

    def _fault(self, reason: str) -> Dict[str, Any]:
        self.fault_latched = True
        self.fault_reason = reason
        return {"ok": False, "fault": True, "reason": reason}

    def reset_fault(self) -> None:
        self.fault_latched = False
        self.fault_reason = ""
        self._primary = None
        self._secondary = None

    def feed(self, frame: CanFrame, now_s: float) -> Dict[str, Any]:
        now = float(now_s)
        if not math.isfinite(now):
            return self._fault("invalid_timestamp")
        if self._last_valid_s is not None and (now - self._last_valid_s) > self.srvt_s:
            return self._fault("srvt_expired")
        if frame.can_id == self.pair.primary_id:
            self._primary = (now, frame.data)
        elif frame.can_id == self.pair.secondary_id:
            self._secondary = (now, frame.data)
        else:
            return self._fault("unexpected_identifier")
        if self._primary is None or self._secondary is None:
            return {"ok": False, "fault": self.fault_latched, "reason": "awaiting_pair"}
        t_primary, primary = self._primary
        t_secondary, secondary = self._secondary
        if abs(t_primary - t_secondary) > self.srvt_s:
            return self._fault("pair_outside_srvt")
        if bytes(b ^ 0xFF for b in primary) != bytes(secondary):
            return self._fault("inversion_mismatch")
        if len(primary) < 3:
            return self._fault("payload_too_short")
        data, crc_bytes = primary[:-2], primary[-2:]
        if int(self.crc_fn(data)) & 0xFFFF != struct.unpack(">H", crc_bytes)[0]:
            return self._fault("crc_mismatch")
        if self._last_valid_s is not None and (now - self._last_valid_s) > 2.0 * self.sct_s:
            return self._fault("sct_exceeded")
        self._last_valid_s = now
        self._primary = None
        self._secondary = None
        self.fault_latched = False
        self.fault_reason = ""
        return {"ok": True, "fault": False, "data": list(data)}
