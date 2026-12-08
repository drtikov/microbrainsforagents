"""Tests for fieldbus codecs (CANopen/EtherCAT), SROS2, Zenoh and RMF fleet logic."""

from __future__ import annotations

import struct

import pytest

from aetheris_microbrains.core.canopen_transport import (
    CONTROL_FAULT_RESET,
    CONTROL_QUICK_STOP,
    CONTROL_SHUTDOWN,
    CONTROL_SWITCH_ON,
    CONTROL_ENABLE_OPERATION,
    CanFrame,
    CanopenDrive,
    CanopenStateError,
    DriveState,
    decode_emcy,
    decode_sdo_response,
    decode_statusword,
    emcy_class,
    encode_nmt,
    encode_sdo_download,
)
from aetheris_microbrains.core.ethercat_transport import (
    AlState,
    EthercatAlStateError,
    EthercatCommand,
    EthercatDatagram,
    EthercatFrame,
    EthercatWorkingCounterError,
    PdoEntry,
    PdoMapping,
    decode_al_status,
    encode_al_control,
    encode_dc_time,
    parse_dc_time,
    request_al_state,
)
from aetheris_microbrains.hosts.rmf_fleet_adapter import (
    FleetTask,
    RobotState,
    award,
    bid,
    deconflict,
    resolve_conflicts,
)
from aetheris_microbrains.hosts.ros2_security import (
    EnclaveError,
    load_enclave,
    parse_governance,
    parse_permissions,
    validate_keypair,
    verify_enclave,
)
from aetheris_microbrains.hosts.zenoh_bridge import (
    ZenohConfig,
    ZenohConfigError,
    ZenohLocator,
    keyexpr_to_ros_topic,
    map_ros_qos,
    plan_bridge,
    ros_topic_to_keyexpr,
)


# ---------------------------------------------------------------------------
# CANopen
# ---------------------------------------------------------------------------

def test_canopen_statusword_and_enable_sequence():
    assert decode_statusword(0x027) == DriveState.OPERATION_ENABLED
    assert decode_statusword(0x40) == DriveState.SWITCH_ON_DISABLED
    assert decode_statusword(0x08) == DriveState.FAULT
    drive = CanopenDrive()
    drive.apply_statusword(0x40)
    seq = drive.enable()
    assert seq == [CONTROL_SHUTDOWN, CONTROL_SWITCH_ON, CONTROL_ENABLE_OPERATION]
    assert drive.state == DriveState.OPERATION_ENABLED
    assert drive.damping_stop() == CONTROL_QUICK_STOP


def test_canopen_illegal_transition_and_fault_reset():
    drive = CanopenDrive()
    drive.apply_statusword(0x08)  # FAULT
    assert drive.command("fault_reset") == CONTROL_FAULT_RESET
    assert drive.state == DriveState.SWITCH_ON_DISABLED
    with pytest.raises(CanopenStateError):
        drive.command("enable_operation")


def test_canopen_frames_sdo_emcy_nmt():
    frame = CanFrame(0x123, b"\x01\x02")
    assert CanFrame.from_bytes(frame.to_bytes()) == frame
    with pytest.raises(ValueError):
        CanFrame(0x800, b"")
    with pytest.raises(ValueError):
        CanFrame(1, b"123456789")

    assert encode_nmt("start", 1).data == b"\x01\x01"
    with pytest.raises(ValueError):
        encode_nmt("explode")

    sdo = encode_sdo_download(0x6040, 0, 0x0F, size=2)
    assert sdo.can_id == 0x600
    assert sdo.data[0] == 0x2B  # 2-byte expedited download
    upload = CanFrame(0x580, bytes([0x43, 0x40, 0x60, 0x00]) + (1234).to_bytes(4, "little"))
    assert decode_sdo_response(upload) == (0x6040, 0, 1234)
    abort = CanFrame(0x580, bytes([0x80, 0x40, 0x60, 0x00]) + (0x06090030).to_bytes(4, "little"))
    with pytest.raises(RuntimeError, match="SDO abort"):
        decode_sdo_response(abort)

    emcy_frame = CanFrame(0x081, struct.pack("<HB", 0x2310, 1) + b"\x00\x00\x00")
    emcy = decode_emcy(emcy_frame)
    assert emcy.error_code == 0x2310
    assert emcy_class(emcy.error_code) == "current"


# ---------------------------------------------------------------------------
# EtherCAT
# ---------------------------------------------------------------------------

def test_ethercat_datagram_and_frame_roundtrip():
    dg = EthercatDatagram(EthercatCommand.APRD, index=1, address=0x1000, data=b"\x01\x02", working_counter=2)
    raw = dg.encode()
    dg2, consumed = EthercatDatagram.decode(raw)
    assert dg2 == dg
    assert consumed == len(raw)
    frame = EthercatFrame([dg, dg]).encode()
    decoded = EthercatFrame.decode(frame)
    assert len(decoded.datagrams) == 2
    assert decoded.datagrams[1].data == b"\x01\x02"
    with pytest.raises(EthercatWorkingCounterError):
        dg.validate_working_counter(3)
    with pytest.raises(ValueError):
        EthercatDatagram.decode(raw[:-1])


def test_ethercat_pdo_mapping():
    mapping = PdoMapping([PdoEntry("a", 3), PdoEntry("b", 5), PdoEntry("c", 8)])
    assert mapping.total_bits == 16
    assert mapping.byte_length == 2
    values = {"a": 5, "b": 17, "c": 200}
    assert mapping.unpack(mapping.pack(values)) == values
    with pytest.raises(ValueError):
        mapping.pack({"a": 8, "b": 0, "c": 0})
    with pytest.raises(KeyError):
        mapping.pack({"a": 1})


def test_ethercat_al_state_and_dc_time():
    assert request_al_state(AlState.INIT, AlState.PREOP) == AlState.PREOP
    with pytest.raises(EthercatAlStateError):
        request_al_state(AlState.INIT, AlState.OP)
    assert encode_al_control(AlState.SAFEOP) == b"\x04\x00"
    status = decode_al_status(b"\x14\x02\x00\x02")
    assert status.state == AlState.SAFEOP
    assert status.error is True
    assert status.error_code == 0x0200
    assert parse_dc_time(encode_dc_time(123456789)) == 123456789
    with pytest.raises(ValueError):
        parse_dc_time(b"\x00")


# ---------------------------------------------------------------------------
# SROS2
# ---------------------------------------------------------------------------

_PERMISSIONS = """<?xml version="1.0"?>
<permissions>
  <grant name="gate">
    <subject_name>CN=gate</subject_name>
    <validity><not_before>2020-01-01</not_before><not_after>2050-01-01</not_after></validity>
    <allow_rule>
      <domains><id>0</id></domains>
      <publish><topics><topic>cmd_vel</topic></topics></publish>
      <subscribe><topics><topic>odom</topic></topics></subscribe>
    </allow_rule>
    <default>DENY</default>
  </grant>
</permissions>
"""

_GOVERNANCE = """<?xml version="1.0"?>
<dds>
  <domain_access_rules><domain_rule>
    <domains><id>0</id></domains>
    <allow_unauthenticated_participants>false</allow_unauthenticated_participants>
    <enabling><allow>true</allow></enabling>
    <discovery_protection_kind>ENCRYPT</discovery_protection_kind>
    <read_access_protection_kind>ENCRYPT</read_access_protection_kind>
    <write_access_protection_kind>ENCRYPT</write_access_protection_kind>
  </domain_rule></domain_access_rules>
  <topic_access_rules><topic_rule>
    <topic_expression>cmd_vel</topic_expression>
    <read_access_protection_kind>ENCRYPT</read_access_protection_kind>
    <write_access_protection_kind>ENCRYPT</write_access_protection_kind>
  </topic_rule></topic_access_rules>
</dds>
"""


def test_sros2_permissions_and_governance(tmp_path):
    perm_path = tmp_path / "permissions.xml"
    gov_path = tmp_path / "governance.xml"
    perm_path.write_text(_PERMISSIONS, encoding="utf-8")
    gov_path.write_text(_GOVERNANCE, encoding="utf-8")

    policy = parse_permissions(perm_path, name="gate")
    assert policy.default_allow is False
    assert policy.allows("cmd_vel", "publish") is True
    assert policy.allows("odom", "subscribe") is True
    assert policy.allows("other", "publish") is False

    policy = parse_governance(gov_path, policy)
    assert policy.unauthenticated_participants_allowed is False
    assert policy.is_encrypted("cmd_vel", "write") is True
    assert policy.is_encrypted("odom", "read") is True
    check = verify_enclave(policy, command_topics=["cmd_vel"], sensor_topics=["odom"])
    assert check.ok is True


def test_sros2_missing_governance_and_keypair_fail_closed(tmp_path):
    perm_path = tmp_path / "permissions.xml"
    perm_path.write_text(_PERMISSIONS, encoding="utf-8")
    policy = parse_permissions(perm_path)
    check = verify_enclave(policy, command_topics=["cmd_vel"])
    assert check.ok is False
    assert any("governance" in f for f in check.failures)
    assert validate_keypair(tmp_path / "missing.pem", tmp_path / "missing2.pem") is False
    loaded, load_check = load_enclave(tmp_path)
    assert loaded is None
    assert load_check.ok is False


def test_sros2_rejects_dtd(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text('<!DOCTYPE x [<!ENTITY e "boom">]><permissions>&e;</permissions>', encoding="utf-8")
    with pytest.raises(EnclaveError):
        parse_permissions(bad)


# ---------------------------------------------------------------------------
# Zenoh
# ---------------------------------------------------------------------------

def test_zenoh_locator_validation():
    secure = ZenohLocator.parse("tls/robot.example.com:7447")
    assert secure.is_encrypted() is True
    assert secure.is_loopback() is False
    assert ZenohConfig(locators=[secure]).validate() == []

    plain = ZenohLocator.parse("tcp/10.0.0.5:7447")
    assert ZenohConfig(locators=[plain]).validate()
    assert ZenohConfig(locators=[plain], allow_plaintext_remote=True).validate() == []
    assert ZenohConfig(locators=[ZenohLocator.parse("tcp/127.0.0.1:7447")]).validate() == []
    with pytest.raises(ZenohConfigError):
        ZenohLocator.parse("carrier-pigeon/x")
    with pytest.raises(ZenohConfigError):
        ZenohConfig(locators=[plain]).require_valid()


def test_zenoh_topic_mapping_qos_and_plan():
    assert ros_topic_to_keyexpr("/ns/cmd_vel", prefix="robot") == "robot/ns/cmd_vel"
    assert keyexpr_to_ros_topic("robot/ns/cmd_vel") == "/robot/ns/cmd_vel"
    with pytest.raises(ZenohConfigError):
        ros_topic_to_keyexpr("/ns/*")

    best_effort = map_ros_qos("best_effort")
    assert best_effort.congestion_control == "drop"
    realtime = map_ros_qos("reliable", deadline_ms=5.0)
    assert realtime.express is True
    assert realtime.priority == 7

    routes = plan_bridge(["/cmd_vel", "/odom"], command_topics=["/cmd_vel"])
    assert [r.ros_topic for r in routes] == ["/cmd_vel", "/odom"]
    assert routes[0].direction == "bidirectional"
    assert routes[1].direction == "ros_to_zenoh"


# ---------------------------------------------------------------------------
# Open-RMF fleet logic
# ---------------------------------------------------------------------------

def test_rmf_bidding_and_assignment():
    robot = RobotState("r1", (0.0, 0.0), battery_pct=80.0, capabilities={"lift"})
    task = FleetTask("t1", (1.0, 0.0), (2.0, 0.0), required_capabilities={"lift"}, deadline_s=100.0)
    b = bid(task, robot)
    assert b.feasible is True
    assert b.cost > 0.0

    low_battery = RobotState("r2", (0.0, 0.0), battery_pct=5.0)
    assert bid(task, low_battery).feasible is False
    no_capability = RobotState("r3", (0.0, 0.0), battery_pct=100.0)
    assert bid(task, no_capability).feasible is False

    res = award([task], [robot, low_battery])
    assert res.assignments == {"t1": "r1"}

    tight = FleetTask("t2", (1.0, 0.0), (2.0, 0.0), required_capabilities={"lift"}, deadline_s=0.01)
    assert award([tight], [robot]).unassigned == ["t2"]


def test_rmf_deconfliction_resolves_by_priority():
    paths = {"a": [(0.0, 0.0), (1.0, 0.0)], "b": [(0.1, 0.0), (1.1, 0.0)]}
    conflicts = deconflict(paths, min_separation=0.5)
    assert conflicts
    delays = resolve_conflicts(conflicts, {"a": 10, "b": 1})
    assert len(delays) == 1
    assert delays[0].robot == "b"
    assert delays[0].steps == 1
    no_conflict = deconflict({"a": [(0.0, 0.0)], "b": [(5.0, 5.0)]})
    assert no_conflict == []
