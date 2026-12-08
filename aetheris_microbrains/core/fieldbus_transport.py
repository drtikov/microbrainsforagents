"""Unified fail-closed transport adapters over the CANopen and EtherCAT codecs.

The wire formats live in :mod:`canopen_transport` and :mod:`ethercat_transport`.
This module gives the safety runtime one transport interface for the
damping-stop path, with injectable senders so the HIL harness can simulate a
bus (and a real master can implement the same protocol).

Both adapters are fail-closed: an illegal drive state raises instead of
sending an ambiguous command, and the emitted frame is returned for auditing.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol

from .canopen_transport import CanFrame, CanopenDrive
from .ethercat_transport import EthercatCommand, EthercatDatagram, EthercatFrame


class FieldbusTransport(Protocol):
    """Minimal interface the safety runtime needs from a fieldbus."""

    def emergency_damping_stop(self) -> Any: ...

    def health(self) -> Dict[str, Any]: ...


@dataclass
class CanopenTransport:
    """CiA 402 damping stop over a CANopen RPDO1 controlword.

    ``send`` receives a classic CAN frame; a virtual bus in tests just records
    it, a real adapter forwards it to SocketCAN/RTPS.
    """

    drive: CanopenDrive
    send: Callable[[CanFrame], None]
    rpdo1_base: int = 0x200
    sent_frames: int = 0
    last_frame: Optional[CanFrame] = None

    def send_controlword(self, controlword: int) -> CanFrame:
        if not 0 <= int(controlword) <= 0xFFFF:
            raise ValueError("controlword must be 16-bit")
        frame = CanFrame(self.rpdo1_base + int(self.drive.node_id), struct.pack("<H", int(controlword)))
        self.send(frame)
        self.sent_frames += 1
        self.last_frame = frame
        return frame

    def emergency_damping_stop(self) -> CanFrame:
        controlword = self.drive.damping_stop()
        return self.send_controlword(controlword)

    def health(self) -> Dict[str, Any]:
        return {
            "transport": "canopen",
            "node_id": self.drive.node_id,
            "state": self.drive.state.value,
            "faulted": self.drive.state.value.startswith("FAULT"),
            "frames_sent": self.sent_frames,
        }


@dataclass
class EthercatTransport:
    """Damping stop written to a CiA 402 controlword object via APWR.

    ``send`` receives an encoded EtherCAT frame (or an Ethernet payload in a
    real master); the working counter of the reply must be validated by the
    caller with :meth:`validate_reply`.
    """

    send: Callable[[bytes], None]
    slave_address: int
    controlword_offset: int = 0x6040
    sent_frames: int = 0
    last_frame: Optional[bytes] = None
    datagram_index: int = 0

    def _address(self) -> int:
        if not 0 <= self.slave_address <= 0xFFFF:
            raise ValueError("slave_address must be 16-bit")
        if not 0 <= self.controlword_offset <= 0xFFFF:
            raise ValueError("controlword_offset must be 16-bit")
        return (self.slave_address & 0xFFFF) | ((self.controlword_offset & 0xFFFF) << 16)

    def emergency_damping_stop(self, controlword: int = 0x0002) -> bytes:
        self.datagram_index = (self.datagram_index + 1) & 0xFF
        dg = EthercatDatagram(
            command=EthercatCommand.APWR,
            index=self.datagram_index,
            address=self._address(),
            data=struct.pack("<H", int(controlword) & 0xFFFF),
            working_counter=0,
            more=False,
        )
        raw = EthercatFrame([dg]).encode()
        self.send(raw)
        self.sent_frames += 1
        self.last_frame = raw
        return raw

    def validate_reply(self, reply: bytes, expected_working_counter: int = 1) -> None:
        """Decode a reply frame and enforce the expected working counter."""
        frame = EthercatFrame.decode(reply)
        if not frame.datagrams:
            raise ValueError("empty EtherCAT reply")
        frame.datagrams[0].validate_working_counter(expected_working_counter)

    def health(self) -> Dict[str, Any]:
        return {
            "transport": "ethercat",
            "slave_address": self.slave_address,
            "controlword_offset": self.controlword_offset,
            "frames_sent": self.sent_frames,
        }
