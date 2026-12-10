"""Tests for the FSoE and SRDO safety-protocol reference models."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.canopen_transport import CanFrame
from aetheris_microbrains.core.safety_protocols import (
    FsoeConnection,
    FsoeCrc,
    FsoeError,
    FsoeFrame,
    SrdoEncoder,
    SrdoPair,
    SrdoReceiver,
)


# ---------------------------------------------------------------------------
# FSoE CRC against published reference vectors
# ---------------------------------------------------------------------------

def _crcs(start, conn, seq, cmd, data, size):
    return FsoeCrc().all_crcs(start, conn, seq, cmd, list(data), size)


def test_fsoe_crc_reference_vectors():
    assert _crcs(0x0000, 0x1234, 0x0001, 0x01, b"\xAB", 6) == [0x2C82]
    assert _crcs(0x0000, 0x1234, 0x0001, 0x01, b"\xAB\xCD", 7) == [0xDD27]
    assert _crcs(0x0000, 0x1234, 0x0001, 0x01, b"\xAB\xCD\xEF\x12", 11) == [0xDD27, 0x05A5]
    assert _crcs(0x0000, 0x1234, 0x0001, 0x01, b"\xAB\xCD\xEF\x12\x34\x56", 15) == [0xDD27, 0x05A5, 0x93AA]
    # CRC inheritance: the previous CRC0 seeds the next frame.  The published
    # vector is the *next* frame, so its sequence number is 2.
    assert _crcs(0xDD27, 0x1234, 0x0002, 0x01, b"\xAB\xCD", 7) == [0x41F5]
    assert _crcs(0x0000, 0xCAFE, 0x0001, 0x02, bytes([0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80]), 19) == [
        0xE6BD, 0x687A, 0xB265, 0x657C,
    ]


# ---------------------------------------------------------------------------
# FSoE frame round-trip and fault detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("data", [b"\x01", b"\x01\x02", b"\x01\x02\x03\x04", bytes(range(6)), bytes(range(8))])
def test_fsoe_frame_roundtrip(data):
    frame = FsoeFrame(command=0x01, data=data, connection_id=0x1234, sequence=1)
    raw = frame.encode(start_crc=0)
    assert len(raw) == frame.pdu_size
    decoded, crc0 = FsoeFrame.decode(
        raw, start_crc=0, expected_sequence=1, expected_connection_id=0x1234,
    )
    assert decoded.data == data
    assert decoded.command == 0x01
    assert crc0 == _crcs(0, 0x1234, 1, 0x01, data, frame.pdu_size)[0]


def test_fsoe_frame_rejects_corruption_and_wrong_connection():
    frame = FsoeFrame(command=0x01, data=b"\x01\x02", connection_id=0x1234, sequence=1)
    raw = bytearray(frame.encode())
    raw[-3] ^= 0x01  # flip a data bit
    with pytest.raises(FsoeError, match="invalid_crc"):
        FsoeFrame.decode(bytes(raw), expected_sequence=1, expected_connection_id=0x1234)
    with pytest.raises(FsoeError, match="invalid_connid"):
        FsoeFrame.decode(frame.encode(), expected_sequence=1, expected_connection_id=0x9999)
    with pytest.raises(FsoeError):
        FsoeFrame.decode(b"\x00" * 5, expected_sequence=1)


def test_fsoe_connection_inheritance_and_watchdog():
    conn = FsoeConnection(connection_id=0x1234, watchdog_s=0.1)
    f1 = FsoeFrame(command=1, data=b"\x01\x02", connection_id=0x1234, sequence=0)
    r1 = conn.receive(f1.encode(0), now_s=10.0)
    assert r1["ok"] is True
    f2 = FsoeFrame(command=1, data=b"\x03\x04", connection_id=0x1234, sequence=1)
    r2 = conn.receive(f2.encode(r1["crc0"]), now_s=10.05)
    assert r2["ok"] is True

    # Replaying the first frame fails because the inherited CRC advanced.
    replay = conn.receive(f1.encode(0), now_s=10.06)
    assert replay["ok"] is False

    watchdog = FsoeConnection(connection_id=1, watchdog_s=0.1)
    frame = FsoeFrame(command=1, data=b"\x01", connection_id=1, sequence=0)
    assert watchdog.receive(frame.encode(0), now_s=0.0)["ok"] is True
    late = watchdog.receive(frame.encode(0), now_s=1.0)
    assert late["error_code"] == 5
    assert late["fault_latched"] is True
    watchdog.reset()
    assert watchdog.fault_latched is False


# ---------------------------------------------------------------------------
# CANopen Safety SRDO
# ---------------------------------------------------------------------------

def test_srdo_pair_requires_two_bit_difference():
    SrdoPair(0x180, 0x183)  # differs in two bits
    with pytest.raises(ValueError):
        SrdoPair(0x180, 0x181)  # one bit
    with pytest.raises(ValueError):
        SrdoPair(0x180, 0x180)
    with pytest.raises(ValueError):
        SrdoPair(0x800, 0x803)


def test_srdo_roundtrip_and_inversion_fault():
    pair = SrdoPair(0x180, 0x183)
    encoder = SrdoEncoder(pair)
    receiver = SrdoReceiver(pair, sct_s=0.1, srvt_s=0.3)
    primary, secondary = encoder.encode(b"\x01\x02\x03")
    assert receiver.feed(primary, 0.0)["reason"] == "awaiting_pair"
    ok = receiver.feed(secondary, 0.01)
    assert ok["ok"] is True
    assert ok["data"] == [1, 2, 3]

    primary2, secondary2 = encoder.encode(b"\x04\x05")
    corrupted = CanFrame(secondary2.can_id, secondary2.data[:-1] + bytes([secondary2.data[-1] ^ 0xFF]))
    receiver.feed(primary2, 0.2)
    res = receiver.feed(corrupted, 0.21)
    assert res["fault"] is True
    assert res["reason"] == "inversion_mismatch"


def test_srdo_crc_srvt_and_sct_faults():
    pair = SrdoPair(0x180, 0x183)
    encoder = SrdoEncoder(pair)

    crc_receiver = SrdoReceiver(pair)
    primary, secondary = encoder.encode(b"\x07\x08")
    bad_primary = CanFrame(primary.can_id, bytes([primary.data[0] ^ 0xFF]) + primary.data[1:])
    # Keep the redundancy relation intact so the CRC check (not inversion) fails.
    bad_secondary = CanFrame(secondary.can_id, bytes(b ^ 0xFF for b in bad_primary.data))
    crc_receiver.feed(bad_primary, 0.0)
    assert crc_receiver.feed(bad_secondary, 0.01)["reason"] == "crc_mismatch"

    srvt_receiver = SrdoReceiver(pair, srvt_s=0.1)
    primary, secondary = encoder.encode(b"\x09")
    srvt_receiver.feed(primary, 0.0)
    assert srvt_receiver.feed(secondary, 0.01)["ok"] is True
    primary, _ = encoder.encode(b"\x0A")
    assert srvt_receiver.feed(primary, 1.0)["reason"] == "srvt_expired"

    sct_receiver = SrdoReceiver(pair, sct_s=0.05, srvt_s=0.5)
    p1, s1 = encoder.encode(b"\x01")
    sct_receiver.feed(p1, 0.0)
    assert sct_receiver.feed(s1, 0.01)["ok"] is True
    p2, s2 = encoder.encode(b"\x02")
    sct_receiver.feed(p2, 0.2)
    assert sct_receiver.feed(s2, 0.21)["reason"] == "sct_exceeded"


def test_srdo_rejects_unexpected_identifier_and_short_payload():
    pair = SrdoPair(0x180, 0x183)
    receiver = SrdoReceiver(pair)
    assert receiver.feed(CanFrame(0x200, b"\x00"), 0.0)["reason"] == "unexpected_identifier"

    short = SrdoReceiver(pair)
    short.feed(CanFrame(0x180, b"\x01\x02"), 0.0)
    assert short.feed(CanFrame(0x183, b"\xFE\xFD"), 0.01)["reason"] == "payload_too_short"
