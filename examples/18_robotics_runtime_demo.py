"""R27 robotics runtime demo: RTA + fleet CBF + fieldbus + shielded RL.

Runs with zero hardware and zero network: in-memory CAN sender, toy corridor
environment and a synthetic fleet.  Each section wires a module that used to be
reachable only from tests.

Run: python examples/18_robotics_runtime_demo.py
"""

from __future__ import annotations

import json

from aetheris_microbrains.core.canopen_transport import CanopenDrive
from aetheris_microbrains.core.conformal_safety import (
    AdaptiveConformalSafetyFilter,
    AdaptiveConformalThreshold,
    PageHinkleyDriftDetector,
)
from aetheris_microbrains.core.fieldbus_transport import CanopenTransport
from aetheris_microbrains.core.runtime_assurance import (
    RecoveryFunction,
    RuntimeAssuranceArchitecture,
    SafetyMonitor,
)
from aetheris_microbrains.core.safety_protocols import (
    FsoeConnection,
    FsoeFrame,
    SrdoEncoder,
    SrdoPair,
    SrdoReceiver,
)
from aetheris_microbrains.core.shielded_rl import (
    DiscreteShield,
    ShieldedPolicyImprovement,
    TabularSoftmaxPolicy,
)
from aetheris_microbrains.hosts.fleet_coordinator import FleetCoordinator, FleetRobot
from aetheris_microbrains.hosts.rmf_fleet_adapter import FleetTask


class Corridor:
    """Tiny deterministic corridor: 1 -> 0 is a hazard, 4 is the goal."""

    def __init__(self) -> None:
        self.s = 1

    def reset(self) -> int:
        self.s = 1
        return self.s

    def step(self, action: int):
        nxt = max(0, min(4, self.s + (int(action) - 1)))
        reward = -1.0 if nxt == 0 else (1.0 if nxt == 4 else -0.01)
        done = nxt in (0, 4)
        self.s = nxt
        return nxt, reward, done


def main() -> int:
    # 1) Fleet: assignment + Zenoh route plan + delay-aware CBF control.
    fleet = FleetCoordinator(
        [FleetRobot("r1", (0.0, 0.0), capabilities={"lift"}), FleetRobot("r2", (0.6, 0.0))],
        min_separation=0.5,
    )
    plan = fleet.plan([FleetTask("t1", (1.0, 0.0), (2.0, 0.0), required_capabilities={"lift"})])
    print("fleet assignment:", plan.assignments)
    ctrl = fleet.control("r1", [0.0, 0.0], velocity=[0.0, 0.0], neighbor_velocities={"r2": (0.0, 0.0)})
    print("fleet control:", json.dumps(ctrl.to_dict(), default=str))

    # 2) RTA: safety monitor, simplex recovery and fail-closed decisions.
    rta = RuntimeAssuranceArchitecture(
        [SafetyMonitor("clearance", lambda s: float(s[0]) - 0.2)],
        RecoveryFunction(lambda s: [0.0, 0.0], within_authority=lambda s, a: abs(float(a[0])) <= 1.0),
    )
    print("rta nominal:", rta.step([0.5], [0.1, 0.0]).mode)
    print("rta blocked:", rta.step([0.1], [0.1, 0.0]).mode)

    # 3) Drift-aware conformal safety.
    filt = AdaptiveConformalSafetyFilter(
        AdaptiveConformalThreshold(alpha=0.1, gamma=0.02, drift_detector=PageHinkleyDriftDetector())
    )
    for score in [0.0] * 30 + [1.0] * 30:
        filt.observe(score)
    print("conformal:", json.dumps(filt.drift_stop_certificate(robot="demo")))

    # 4) Fieldbus damping stop over an in-memory CAN bus.
    sent = []
    drive = CanopenDrive(node_id=1)
    drive.apply_statusword(0x27)  # operation enabled
    transport = CanopenTransport(drive, sent.append)
    transport.emergency_damping_stop()
    print("fieldbus frames:", len(sent), "state:", transport.health()["state"])

    # 5) FSoE black channel (CRC inheritance) + CANopen Safety SRDO redundancy.
    connection = FsoeConnection(connection_id=0x1234, watchdog_s=0.1)
    first = connection.receive(
        FsoeFrame(command=0x01, data=b"\x01\x02", connection_id=0x1234, sequence=0).encode(0),
        now_s=0.0,
    )
    second = connection.receive(
        FsoeFrame(command=0x01, data=b"\x03\x04", connection_id=0x1234, sequence=1).encode(first["crc0"]),
        now_s=0.01,
    )
    print("fsoe:", {"first_ok": first["ok"], "second_ok": second["ok"], "crc0": hex(second["crc0"])})
    pair = SrdoPair(0x180, 0x183)
    primary, secondary = SrdoEncoder(pair).encode(b"\x0A\x0B")
    srdo_receiver = SrdoReceiver(pair)
    srdo_receiver.feed(primary, 0.0)
    print("srdo:", srdo_receiver.feed(secondary, 0.01))

    # 6) Shielded policy improvement on the toy corridor.
    policy = TabularSoftmaxPolicy(5, 3, lr=0.2, seed=0)
    shield = DiscreteShield(lambda s, a: not (s == 1 and a == 0), fallback_fn=lambda s: 1, candidates=(0, 1, 2))
    report = ShieldedPolicyImprovement(policy, shield).train(Corridor(), episodes=100, horizon=10)
    print("shielded RL:", report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
