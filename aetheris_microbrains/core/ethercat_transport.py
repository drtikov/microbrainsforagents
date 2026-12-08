"""EtherCAT frame, datagram and PDO reference codec (pure stdlib, fail-closed).

This is a wire-format reference used for parity tests against a real SOEM /
IgH master and for fault-injection in the HIL harness - not a real-time master.
It implements:

* EtherCAT frame + datagram headers and round-trip encoding,
* working-counter validation (a mismatch raises, never passes silently),
* bit-level PDO mapping (pack/unpack by declared bit lengths),
* the Application Layer state machine with legal-transition enforcement,
* distributed-clock timestamp parsing.

All decoding validates lengths before unpacking so truncated frames raise
``ValueError`` instead of producing garbage.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Sequence, Tuple


class EthercatCommand(IntEnum):
    """EtherCAT command codes (ETG.1000 / IEC 61158)."""

    NOP = 0
    APRD = 1
    APWR = 2
    APRW = 3
    FPRD = 4
    FPWR = 5
    FPRW = 6
    BRD = 7
    BWR = 8
    BRW = 9
    LRD = 10
    LWR = 11
    LRW = 12


class EthercatError(RuntimeError):
    """Base class for EtherCAT wire/protocol errors."""


class EthercatWorkingCounterError(EthercatError):
    """Working counter did not match the expected value (device did not process)."""


class EthercatAlStateError(EthercatError):
    """Illegal Application Layer state transition requested."""


# ---------------------------------------------------------------------------
# Datagrams and frames
# ---------------------------------------------------------------------------

_DATAGRAM_HEADER = struct.Struct("<BB I H H")
_LENGTH_MASK = 0x07FF
_CIRCULATE = 0x1000
_MORE = 0x2000


@dataclass
class EthercatDatagram:
    command: EthercatCommand
    index: int = 0
    address: int = 0
    data: bytes = b""
    working_counter: int = 0
    circulate: bool = False
    more: bool = True

    def __post_init__(self) -> None:
        if len(self.data) > _LENGTH_MASK:
            raise ValueError("EtherCAT datagram payload too large")
        if not 0 <= self.index <= 0xFF:
            raise ValueError("datagram index must be a byte")
        if not 0 <= self.address <= 0xFFFFFFFF:
            raise ValueError("datagram address must be 32-bit")

    def wire_length(self) -> int:
        return _DATAGRAM_HEADER.size + len(self.data) + 2

    def encode(self) -> bytes:
        flags = len(self.data) & _LENGTH_MASK
        if self.circulate:
            flags |= _CIRCULATE
        if self.more:
            flags |= _MORE
        header = _DATAGRAM_HEADER.pack(int(self.command), self.index, self.address, flags, 0)
        return header + self.data + struct.pack("<H", int(self.working_counter) & 0xFFFF)

    @classmethod
    def decode(cls, raw: bytes, offset: int = 0) -> Tuple["EthercatDatagram", int]:
        if len(raw) - offset < _DATAGRAM_HEADER.size + 2:
            raise ValueError("EtherCAT datagram truncated")
        cmd, index, address, flags, _irq = _DATAGRAM_HEADER.unpack_from(raw, offset)
        length = flags & _LENGTH_MASK
        end = offset + _DATAGRAM_HEADER.size + length + 2
        if end > len(raw):
            raise ValueError("EtherCAT datagram payload truncated")
        data = raw[offset + _DATAGRAM_HEADER.size : offset + _DATAGRAM_HEADER.size + length]
        (wc,) = struct.unpack_from("<H", raw, offset + _DATAGRAM_HEADER.size + length)
        dg = cls(
            command=EthercatCommand(cmd),
            index=index,
            address=address,
            data=data,
            working_counter=wc,
            circulate=bool(flags & _CIRCULATE),
            more=bool(flags & _MORE),
        )
        return dg, end

    def validate_working_counter(self, expected: int) -> None:
        if int(self.working_counter) != int(expected):
            raise EthercatWorkingCounterError(
                f"working counter {self.working_counter} != expected {expected} for command {self.command.name}"
            )


@dataclass
class EthercatFrame:
    datagrams: List[EthercatDatagram] = field(default_factory=list)

    def encode(self) -> bytes:
        payload = b"".join(d.encode() for d in self.datagrams)
        if len(payload) > 0xFFFF:
            raise ValueError("EtherCAT frame payload too large")
        # 16-bit payload length, 1 reserved byte, 1 type byte (0x01 = EtherCAT commands)
        return struct.pack("<HBB", len(payload), 0, 0x01) + payload

    @classmethod
    def decode(cls, raw: bytes) -> "EthercatFrame":
        if len(raw) < 4:
            raise ValueError("EtherCAT frame truncated")
        length, _reserved, ftype = struct.unpack_from("<HBB", raw, 0)
        if ftype != 0x01:
            raise ValueError(f"unsupported EtherCAT frame type {ftype:#x}")
        end = 4 + length
        if end > len(raw):
            raise ValueError("EtherCAT frame payload truncated")
        datagrams: List[EthercatDatagram] = []
        offset = 4
        while offset < end:
            dg, offset = EthercatDatagram.decode(raw, offset)
            datagrams.append(dg)
            if not dg.more:
                break
        return cls(datagrams=datagrams)


# ---------------------------------------------------------------------------
# PDO mapping
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PdoEntry:
    name: str
    bit_length: int

    def __post_init__(self) -> None:
        if self.bit_length <= 0:
            raise ValueError("PDO entry bit length must be positive")


@dataclass
class PdoMapping:
    entries: Sequence[PdoEntry]

    @property
    def total_bits(self) -> int:
        return sum(e.bit_length for e in self.entries)

    @property
    def byte_length(self) -> int:
        return (self.total_bits + 7) // 8

    def pack(self, values: Dict[str, int]) -> bytes:
        acc = 0
        offset = 0
        for entry in self.entries:
            if entry.name not in values:
                raise KeyError(f"missing PDO value for {entry.name!r}")
            v = int(values[entry.name])
            if v < 0 or v >= (1 << entry.bit_length):
                raise ValueError(f"value {v} does not fit in {entry.bit_length} bits for {entry.name!r}")
            acc |= v << offset
            offset += entry.bit_length
        return acc.to_bytes(self.byte_length, "little")

    def unpack(self, data: bytes) -> Dict[str, int]:
        if len(data) < self.byte_length:
            raise ValueError(f"PDO payload {len(data)} bytes < required {self.byte_length}")
        acc = int.from_bytes(data[: self.byte_length], "little")
        out: Dict[str, int] = {}
        offset = 0
        for entry in self.entries:
            out[entry.name] = (acc >> offset) & ((1 << entry.bit_length) - 1)
            offset += entry.bit_length
        return out


# ---------------------------------------------------------------------------
# Application Layer state machine
# ---------------------------------------------------------------------------

class AlState(IntEnum):
    INIT = 1
    PREOP = 2
    BOOT = 3
    SAFEOP = 4
    OP = 8


_AL_TRANSITIONS = {
    AlState.INIT: {AlState.PREOP, AlState.BOOT},
    AlState.PREOP: {AlState.SAFEOP, AlState.INIT},
    AlState.SAFEOP: {AlState.OP, AlState.PREOP, AlState.INIT},
    AlState.OP: {AlState.SAFEOP, AlState.INIT},
    AlState.BOOT: {AlState.INIT},
}


def encode_al_control(state: AlState, ack_error: bool = False) -> bytes:
    return struct.pack("<H", int(state) | (0x10 if ack_error else 0))


@dataclass(frozen=True)
class AlStatus:
    state: AlState
    error: bool
    error_code: int


def decode_al_status(raw: bytes) -> AlStatus:
    if len(raw) < 2:
        raise ValueError("AL status too short")
    (word,) = struct.unpack_from("<H", raw, 0)
    try:
        state = AlState(word & 0x0F)
    except ValueError as exc:
        raise EthercatAlStateError(f"unknown AL state {(word & 0x0F)}") from exc
    error_code = 0
    if len(raw) >= 4:
        (error_code,) = struct.unpack_from("<H", raw, 2)
    return AlStatus(state=state, error=bool(word & 0x10), error_code=error_code)


def request_al_state(current: AlState, target: AlState) -> AlState:
    """Validate an AL transition request; raises on illegal transitions."""
    if target not in _AL_TRANSITIONS.get(current, set()):
        raise EthercatAlStateError(f"illegal AL transition {current.name} -> {target.name}")
    return target


# ---------------------------------------------------------------------------
# Distributed clocks
# ---------------------------------------------------------------------------

def parse_dc_time(raw: bytes) -> int:
    """Parse an 8-byte little-endian EtherCAT distributed-clock time in ns."""
    if len(raw) < 8:
        raise ValueError("DC time requires 8 bytes")
    (value,) = struct.unpack_from("<Q", raw, 0)
    return int(value)


def encode_dc_time(ns: int) -> bytes:
    if not 0 <= int(ns) < (1 << 64):
        raise ValueError("DC time must fit in 64 bits")
    return struct.pack("<Q", int(ns))


def dc_seconds(ns: int) -> float:
    return int(ns) / 1e9
