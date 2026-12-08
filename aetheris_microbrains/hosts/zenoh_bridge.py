"""Zenoh bridge planning and validation for ROS 2 robot fleets (pure stdlib).

Zenoh is increasingly used as a low-latency, WAN-friendly RMW and fleet link.
This module does not speak Zenoh on the wire; it validates a deployment
configuration, translates ROS topic names to Zenoh key expressions, and maps
ROS QoS to Zenoh QoS so a bridge (or an installer) can be generated and audited
deterministically.

Security posture is fail-closed: remote locators must use TLS unless the
operator explicitly opts into plaintext, and wildcard key expressions are
rejected for command topics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

_PROTOCOLS = {"tcp", "udp", "tls", "quic", "ws", "unixsock-stream"}
_SECURE_PROTOCOLS = {"tls", "quic"}


class ZenohConfigError(ValueError):
    """Raised for an unsafe or malformed Zenoh configuration."""


@dataclass(frozen=True)
class ZenohLocator:
    protocol: str
    host: str
    port: Optional[int] = None

    @classmethod
    def parse(cls, text: str) -> "ZenohLocator":
        raw = str(text or "").strip()
        if "/" not in raw:
            raise ZenohConfigError(f"locator must be <protocol>/<host>[:port], got {text!r}")
        proto, rest = raw.split("/", 1)
        proto = proto.lower()
        if proto not in _PROTOCOLS:
            raise ZenohConfigError(f"unsupported Zenoh protocol {proto!r}")
        host, port = rest, None
        # IPv6 forms are bracketed: tcp/[::1]:7447
        if rest.startswith("["):
            close = rest.find("]")
            if close < 0:
                raise ZenohConfigError(f"unterminated IPv6 literal in {text!r}")
            host = rest[1:close]
            tail = rest[close + 1 :]
            if tail.startswith(":"):
                port = int(tail[1:])
        elif ":" in rest:
            host, port_text = rest.rsplit(":", 1)
            port = int(port_text)
        if not host:
            raise ZenohConfigError("locator host must not be empty")
        if port is not None and not 0 < port < 65536:
            raise ZenohConfigError(f"port out of range: {port}")
        return cls(protocol=proto, host=host, port=port)

    def is_loopback(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")

    def is_encrypted(self) -> bool:
        return self.protocol in _SECURE_PROTOCOLS


@dataclass
class ZenohConfig:
    locators: List[ZenohLocator] = field(default_factory=list)
    mode: str = "peer"
    scouting_multicast: bool = True
    shared_memory: bool = True
    allow_plaintext_remote: bool = False

    def validate(self) -> List[str]:
        """Return problems; empty means the configuration is acceptable."""
        problems: List[str] = []
        if self.mode not in ("peer", "client", "router"):
            problems.append(f"invalid Zenoh mode {self.mode!r}")
        if not self.locators:
            problems.append("no locators configured")
        for loc in self.locators:
            if not loc.is_encrypted() and not loc.is_loopback() and not self.allow_plaintext_remote:
                problems.append(f"remote locator {loc.protocol}/{loc.host} is not encrypted (set allow_plaintext_remote=True to override)")
        if self.mode == "client" and not any(loc.protocol in ("tcp", "tls") for loc in self.locators):
            problems.append("client mode requires a tcp/tls locator")
        return problems

    def require_valid(self) -> None:
        problems = self.validate()
        if problems:
            raise ZenohConfigError("; ".join(problems))


def ros_topic_to_keyexpr(topic: str, *, prefix: str = "") -> str:
    """Translate ``/ns/topic`` into a Zenoh key expression (no wildcards)."""
    raw = str(topic or "").strip()
    if not raw:
        raise ZenohConfigError("empty ROS topic")
    if "*" in raw or "?" in raw:
        raise ZenohConfigError(f"wildcards are not allowed in a bridged topic: {topic!r}")
    key = raw.strip("/").replace("//", "/")
    if not key:
        raise ZenohConfigError("ROS topic reduces to an empty key expression")
    return f"{prefix.strip('/')}/{key}" if prefix.strip("/") else key


def keyexpr_to_ros_topic(keyexpr: str) -> str:
    key = str(keyexpr or "").strip().strip("/")
    if not key:
        raise ZenohConfigError("empty key expression")
    return "/" + key


@dataclass(frozen=True)
class ZenohQos:
    congestion_control: str  # "block" | "drop"
    priority: int  # 1 (lowest) .. 7 (highest) for real-time data
    express: bool
    reliability: str  # "reliable" | "best_effort"


def map_ros_qos(reliability: str = "reliable", depth: int = 10, deadline_ms: Optional[float] = None) -> ZenohQos:
    """Map a ROS 2 QoS profile to Zenoh congestion/priority settings."""
    rel = str(reliability).lower()
    if rel not in ("reliable", "best_effort"):
        raise ZenohConfigError(f"unknown reliability {reliability!r}")
    if depth < 1:
        raise ZenohConfigError("history depth must be >= 1")
    real_time = deadline_ms is not None and float(deadline_ms) <= 20.0
    return ZenohQos(
        congestion_control="block" if rel == "reliable" else "drop",
        priority=7 if real_time else 5,
        express=real_time,
        reliability="reliable" if rel == "reliable" else "best_effort",
    )


@dataclass(frozen=True)
class BridgeRoute:
    ros_topic: str
    keyexpr: str
    direction: str  # "ros_to_zenoh" | "zenoh_to_ros" | "bidirectional"
    qos: ZenohQos

    def to_dict(self) -> Dict[str, object]:
        return {
            "ros_topic": self.ros_topic,
            "keyexpr": self.keyexpr,
            "direction": self.direction,
            "qos": {
                "congestion_control": self.qos.congestion_control,
                "priority": self.qos.priority,
                "express": self.qos.express,
                "reliability": self.qos.reliability,
            },
        }


def plan_bridge(
    topics: Iterable[str],
    *,
    prefix: str = "robot",
    command_topics: Sequence[str] = (),
    deadline_ms: Optional[float] = None,
) -> List[BridgeRoute]:
    """Build a deterministic route plan; command topics become bidirectional."""
    commands = {str(t).strip().lstrip("/") for t in command_topics}
    routes: List[BridgeRoute] = []
    for topic in sorted({str(t) for t in topics}):
        key = ros_topic_to_keyexpr(topic, prefix=prefix)
        norm = topic.strip().lstrip("/")
        is_cmd = norm in commands
        routes.append(
            BridgeRoute(
                ros_topic="/" + norm,
                keyexpr=key,
                direction="bidirectional" if is_cmd else "ros_to_zenoh",
                qos=map_ros_qos(deadline_ms=deadline_ms),
            )
        )
    return routes
