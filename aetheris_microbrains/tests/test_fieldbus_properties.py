"""Property-based tests (Hypothesis) for the CANopen fieldbus codecs.

Exercises :mod:`aetheris_microbrains.core.canopen_transport`: classic CAN
frame serialisation, CiA 402 statusword decoding and drive state transitions,
and expedited SDO transfers.
"""

from __future__ import annotations

import struct

import pytest

try:
    from hypothesis import assume, given, settings, strategies as st
except ImportError:  # optional dev dependency
    pytest.skip("hypothesis is an optional dev dependency", allow_module_level=True)

from aetheris_microbrains.core.canopen_transport import (
    CONTROL_DISABLE_OPERATION,
    CONTROL_ENABLE_OPERATION,
    CONTROL_FAULT_RESET,
    CONTROL_QUICK_STOP,
    CONTROL_SHUTDOWN,
    CONTROL_SWITCH_ON,
    CanFrame,
    CanopenDrive,
    CanopenStateError,
    DriveState,
    decode_sdo_response,
    decode_statusword,
    encode_sdo_download,
)


# ---------------------------------------------------------------------------
# CAN frame wire format
# ---------------------------------------------------------------------------

@st.composite
def _can_frames(draw):
    """Any frame the constructor accepts: 11-bit or 29-bit id, up to 8 bytes."""
    extended = draw(st.booleans())
    max_id = 0x1FFFFFFF if extended else 0x7FF
    return CanFrame(
        can_id=draw(st.integers(min_value=0, max_value=max_id)),
        data=draw(st.binary(max_size=8)),
        extended=extended,
    )


@settings(max_examples=50, deadline=None)
@given(frame=_can_frames())
def test_can_frame_roundtrip(frame):
    raw = frame.to_bytes()
    assert len(raw) == 5 + len(frame.data)
    assert raw[4] == len(frame.data)  # DLC byte
    assert CanFrame.from_bytes(raw) == frame


@settings(max_examples=50, deadline=None)
@given(
    can_id=st.integers(min_value=-(1 << 32), max_value=1 << 32),
    data=st.binary(max_size=12),
    extended=st.booleans(),
)
def test_can_frame_constructor_accepts_exactly_valid_combinations(can_id, data, extended):
    limit = 0x1FFFFFFF if extended else 0x7FF
    if 0 <= can_id <= limit and len(data) <= 8:
        frame = CanFrame(can_id, data, extended)
        assert (frame.can_id, frame.data, frame.extended) == (can_id, data, extended)
    else:
        with pytest.raises(ValueError):
            CanFrame(can_id, data, extended)


@settings(max_examples=50, deadline=None)
@given(raw=st.binary(max_size=16))
def test_can_frame_from_bytes_normalizes_or_rejects(raw):
    try:
        frame = CanFrame.from_bytes(raw)
    except ValueError:
        return
    limit = 0x1FFFFFFF if frame.extended else 0x7FF
    assert 0 <= frame.can_id <= limit
    assert len(frame.data) <= 8
    # Whatever was accepted must be a stable, re-serialisable frame.
    assert CanFrame.from_bytes(frame.to_bytes()) == frame


@settings(max_examples=30, deadline=None)
@given(raw=st.binary(max_size=4))
def test_can_frame_from_bytes_rejects_truncated_header(raw):
    with pytest.raises(ValueError):
        CanFrame.from_bytes(raw)


@settings(max_examples=50, deadline=None)
@given(
    can_id=st.integers(min_value=0, max_value=0x7FF),
    dlc=st.integers(min_value=0, max_value=8),
    payload=st.binary(max_size=8),
)
def test_can_frame_from_bytes_rejects_truncated_payload(can_id, dlc, payload):
    assume(len(payload) < dlc)
    with pytest.raises(ValueError):
        CanFrame.from_bytes(struct.pack("<IB", can_id, dlc) + payload)


# ---------------------------------------------------------------------------
# CiA 402 statusword and drive state machine
# ---------------------------------------------------------------------------

@settings(max_examples=50, deadline=None)
@given(statusword=st.integers(min_value=-(1 << 48), max_value=1 << 48))
def test_decode_statusword_is_total_and_periodic(statusword):
    state = decode_statusword(statusword)
    assert isinstance(state, DriveState)
    assert state == decode_statusword(statusword & 0xFFFF)
    assert state == decode_statusword(statusword + 0x10000)


def test_decode_statusword_classifies_the_whole_16_bit_domain():
    for statusword in range(0x10000):
        assert isinstance(decode_statusword(statusword), DriveState)


_COMMAND_EFFECTS = {
    "fault_reset": (CONTROL_FAULT_RESET, DriveState.SWITCH_ON_DISABLED),
    "shutdown": (CONTROL_SHUTDOWN, DriveState.READY_TO_SWITCH_ON),
    "switch_on": (CONTROL_SWITCH_ON, DriveState.SWITCHED_ON),
    "enable_operation": (CONTROL_ENABLE_OPERATION, DriveState.OPERATION_ENABLED),
    "quick_stop": (CONTROL_QUICK_STOP, DriveState.QUICK_STOP),
    "disable_operation": (CONTROL_DISABLE_OPERATION, DriveState.SWITCHED_ON),
}
_COMMAND_NAMES = sorted(_COMMAND_EFFECTS) + ["not_a_command"]


@settings(max_examples=50, deadline=None)
@given(
    statusword=st.integers(min_value=0, max_value=0xFFFF),
    commands=st.lists(st.sampled_from(_COMMAND_NAMES), max_size=20),
)
def test_drive_illegal_commands_are_fail_closed(statusword, commands):
    drive = CanopenDrive()
    drive.apply_statusword(statusword)
    for name in commands:
        before_state = drive.state
        before_controlword = drive.last_controlword
        try:
            controlword = drive.command(name)
        except CanopenStateError:
            # An illegal command must not move the drive: in particular it
            # must not leave it in a state that accepts the rejected command.
            assert drive.state == before_state
            assert drive.last_controlword == before_controlword
            with pytest.raises(CanopenStateError):
                drive.command(name)
            continue
        expected_controlword, expected_state = _COMMAND_EFFECTS[name]
        assert controlword == expected_controlword
        assert drive.last_controlword == expected_controlword
        assert drive.state == expected_state
        if name == "enable_operation":
            assert before_state == DriveState.SWITCHED_ON
        if drive.state == DriveState.OPERATION_ENABLED:
            assert name == "enable_operation"


@settings(max_examples=50, deadline=None)
@given(statusword=st.integers(min_value=0, max_value=0xFFFF))
def test_enable_sequence_is_all_or_nothing(statusword):
    drive = CanopenDrive()
    drive.apply_statusword(statusword)
    try:
        sequence = drive.enable()
    except CanopenStateError:
        assert drive.state != DriveState.OPERATION_ENABLED
        return
    assert sequence == [CONTROL_SHUTDOWN, CONTROL_SWITCH_ON, CONTROL_ENABLE_OPERATION]
    assert drive.state == DriveState.OPERATION_ENABLED


@settings(max_examples=50, deadline=None)
@given(statusword=st.integers(min_value=0, max_value=0xFFFF))
def test_damping_stop_never_leaves_drive_enabled(statusword):
    drive = CanopenDrive()
    initial = drive.apply_statusword(statusword)
    controlword = drive.damping_stop()
    assert 0 <= controlword <= 0xFFFF
    assert drive.state != DriveState.OPERATION_ENABLED
    if initial == DriveState.OPERATION_ENABLED:
        assert controlword == CONTROL_QUICK_STOP
        assert drive.state == DriveState.QUICK_STOP


# ---------------------------------------------------------------------------
# Expedited SDO transfers
# ---------------------------------------------------------------------------

_SDO_UPLOAD_COMMAND = {1: 0x4F, 2: 0x4B, 4: 0x43}
_SDO_DOWNLOAD_COMMAND = {1: 0x2F, 2: 0x2B, 4: 0x23}


@settings(max_examples=50, deadline=None)
@given(
    index=st.integers(0, 0xFFFF),
    subindex=st.integers(0, 0xFF),
    size=st.sampled_from([1, 2, 4]),
    raw_value=st.integers(0, 0xFFFFFFFF),
)
def test_decode_sdo_response_reads_expedited_upload(index, subindex, size, raw_value):
    value = raw_value & ((1 << (8 * size)) - 1)
    frame = CanFrame(
        0x580,
        bytes([_SDO_UPLOAD_COMMAND[size]])
        + struct.pack("<HB", index, subindex)
        + value.to_bytes(size, "little")
        + b"\x00" * (4 - size),
    )
    assert decode_sdo_response(frame) == (index, subindex, value)


@settings(max_examples=50, deadline=None)
@given(
    index=st.integers(0, 0xFFFF),
    subindex=st.integers(0, 0xFF),
    abort_code=st.integers(0, 0xFFFFFFFF),
)
def test_decode_sdo_response_raises_on_abort(index, subindex, abort_code):
    frame = CanFrame(
        0x580,
        b"\x80" + struct.pack("<HB", index, subindex) + abort_code.to_bytes(4, "little"),
    )
    with pytest.raises(RuntimeError, match="SDO abort"):
        decode_sdo_response(frame)


@settings(max_examples=30, deadline=None)
@given(
    index=st.integers(0, 0xFFFF),
    subindex=st.integers(0, 0xFF),
    command=st.sampled_from([0x00, 0x20, 0x40, 0x41, 0x60, 0x61]),
)
def test_decode_sdo_response_non_expedited_has_no_value(index, subindex, command):
    frame = CanFrame(0x580, bytes([command]) + struct.pack("<HB", index, subindex) + b"\x00" * 4)
    assert decode_sdo_response(frame) == (index, subindex, None)


@settings(max_examples=30, deadline=None)
@given(data=st.binary(max_size=7))
def test_decode_sdo_response_rejects_short_frames(data):
    with pytest.raises(ValueError):
        decode_sdo_response(CanFrame(0x580, data))


@settings(max_examples=50, deadline=None)
@given(data=st.binary(min_size=8, max_size=8))
def test_decode_sdo_response_is_total_or_aborts(data):
    frame = CanFrame(0x580, data)
    if data[0] == 0x80:
        with pytest.raises(RuntimeError):
            decode_sdo_response(frame)
        return
    index, subindex, value = decode_sdo_response(frame)
    assert 0 <= index <= 0xFFFF
    assert 0 <= subindex <= 0xFF
    assert value is None or 0 <= value <= 0xFFFFFFFF


@settings(max_examples=50, deadline=None)
@given(
    index=st.integers(0, 0xFFFF),
    subindex=st.integers(0, 0xFF),
    size=st.sampled_from([1, 2, 4]),
    raw_value=st.integers(0, 0xFFFFFFFF),
)
def test_sdo_download_matches_cia301_expedited_layout(index, subindex, size, raw_value):
    value = raw_value & ((1 << (8 * size)) - 1)
    frame = encode_sdo_download(index, subindex, value, size=size)
    assert frame.can_id == 0x600
    assert len(frame.data) == 8
    assert frame.data[0] == _SDO_DOWNLOAD_COMMAND[size]
    assert frame.data[1:3] == index.to_bytes(2, "little")
    assert frame.data[3] == subindex
    assert frame.data[4 : 4 + size] == value.to_bytes(size, "little")


@settings(max_examples=30, deadline=None)
@given(size=st.integers(min_value=-4, max_value=8).filter(lambda value: value not in (1, 2, 4)))
def test_sdo_download_rejects_unsupported_size(size):
    with pytest.raises(ValueError):
        encode_sdo_download(0x6040, 0, 0, size=size)


@settings(max_examples=50, deadline=None)
@given(size=st.sampled_from([1, 2, 4]), extra=st.integers(0, 0xFFFF))
def test_sdo_download_rejects_values_that_do_not_fit(size, extra):
    with pytest.raises(OverflowError):
        encode_sdo_download(0x6040, 0, (1 << (8 * size)) + extra, size=size)
    with pytest.raises(OverflowError):
        encode_sdo_download(0x6040, 0, -1 - extra, size=size)
