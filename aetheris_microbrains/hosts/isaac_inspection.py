"""Bounded observation transport and opt-in simulator backends for v9.

Providers own simulation only. No raw controller or effort interface is exposed.
"""

from importlib.metadata import entry_points
import os
from .jetson_orin_runtime import inventory

PROFILES = ("inspection-replay", "isaac-inspection", "orin-isaac-hil")
CASES = (
    "clear",
    "glare",
    "occlusion",
    "ambiguous",
    "delayed",
    "lost_ack",
    "conflict",
    "shared_drift",
    "pressure",
    "reset",
    "disconnect",
    "gap",
    "stale",
    "revoked",
)
GROUP = "aetheris.inspection_v9"


def providers(profile):
    pin = os.environ.get("AETHERIS_INSPECTION_PROVIDER")
    return [
        p for p in entry_points(group=GROUP) if p.name == profile and p.value == pin
    ]


def availability(profile):
    info = inventory(profile)
    missing = []
    if profile not in (*PROFILES, "orin-nano-8gb"):
        raise ValueError("unknown profile")
    if profile.startswith("orin") and not info["orin_detected"]:
        missing.append("Jetson Orin Nano")
    if profile == "isaac-inspection" and not info["packages"]["isaacsim"]:
        missing.append("isaacsim")
    if profile in PROFILES[1:] and os.getenv("AETHERIS_INSPECTION_PROVIDER"):
        if len(providers(profile)) != 1:
            missing.append(f"one pinned {GROUP} provider for {profile}")
    elif profile == "orin-isaac-hil":
        from .inspection_hil import missing as prerequisites

        missing.extend(prerequisites())
    return dict(info, missing=missing, available=not missing)


def backend(profile):
    if profile == "inspection-replay":
        return Replay
    if profile not in PROFILES or not availability(profile)["available"]:
        raise ValueError("profile unavailable")
    if os.getenv("AETHERIS_INSPECTION_PROVIDER"):
        return providers(profile)[0].load()
    if profile == "isaac-inspection":
        from .inspection_stage import IsaacInspection

        return IsaacInspection
    from .inspection_hil import Client

    return Client


def admit(profile, manifest):
    if (
        profile not in PROFILES
        or manifest.get("schema") != "inspection/1"
        or manifest.get("profile") != profile
        or manifest.get("simulation_only") is not True
        or type(manifest.get("writers")) is not int
        or manifest["writers"] != 1
        or manifest.get("views") != ["front", "left", "right"]
        or any(
            type(manifest.get(k)) is not str or not manifest[k]
            for k in (
                "engine",
                "revision",
                "sensor",
                "calibration",
                "reference_calibration",
                "reference",
                "lineage",
                "clock",
                "epoch",
                "producer",
            )
        )
    ):
        raise ValueError("invalid deployment")
    if profile != "inspection-replay":
        if manifest["engine"] != "isaacsim" or not all(
            manifest.get(k)
            for k in (
                "scene_hash",
                "runtime",
                "device",
                "transport",
                "power_profile",
                "conformance_hash",
            )
        ):
            raise ValueError("missing simulator evidence")
        if manifest["transport"] in ("ros2", "nitros"):
            from .isaac_ros_nitros import verify_isaac_ros_nitros_graph

            topic = "/inspection/view"
            result = verify_isaac_ros_nitros_graph(
                manifest["graph"],
                actuator_topics=(topic,),
                require_nitros=manifest["transport"] == "nitros",
            )
            if (
                not result["ok"]
                or result["actuator_publishers"].get(topic) != [manifest["producer"]]
                or manifest["ros_distro"] != "jazzy"
                or manifest["interface"] != "position"
            ):
                raise ValueError("invalid simulated ROS graph")


def fresh(frame, manifest, now):
    if any(
        type(frame.get(k)) is not int
        for k in (
            "device_ms",
            "offset_ms",
            "acquired_ms",
            "arrival_ms",
            "valid_until_ms",
            "uncertainty_ms",
        )
    ):
        return False
    t = frame["acquired_ms"]
    return (
        frame["clock"] == manifest["clock"]
        and frame["epoch"] == manifest["epoch"]
        and frame["device_ms"] + frame["offset_ms"] == t
        and 0 <= t <= frame["arrival_ms"] <= now <= frame["valid_until_ms"]
        and 0 <= frame["uncertainty_ms"] <= 20
        and now - t + frame["uncertainty_ms"] <= 150
    )


class Replay:
    """One deterministic fixture family. Only observe() exposes sensor results."""

    def __init__(self, seed, case):
        if case not in CASES:
            raise ValueError("unknown case")
        self.case = case
        self.side = "right" if seed % 2 else "left"
        self.value = 80 + seed % 40
        self.manifest = dict(
            schema="inspection/1",
            profile=PROFILES[0],
            engine="analytical",
            simulation_only=True,
            writers=1,
            revision="fixture/1",
            sensor="camera",
            reference="gauge",
            calibration="lens-1",
            reference_calibration="instrument-1",
            lineage="pump-fixture",
            clock="sim",
            epoch=f"run-{seed}",
            producer="sim-head",
            views=["front", "left", "right"],
            model="synthetic-hints",
        )

    def observe(self, request):
        case = self.case
        seq = request["seq"]
        pose = request["pose"]
        t = request["issued_ms"] + (
            20 if request["action"] in ("front", "refresh") else 70
        )
        epoch = self.manifest["epoch"]
        if seq > 1 and case == "reset":
            epoch += ".reset"
        if seq > 1 and case == "disconnect":
            raise TimeoutError("simulated partition")
        good = case in (
            "clear",
            "conflict",
            "lost_ack",
            "shared_drift",
            "revoked",
            "stale",
        ) or (case != "ambiguous" and pose == self.side)
        cue = (
            "clear"
            if good
            else ("blocked" if case == "ambiguous" else "glare-" + self.side)
        )
        stamp = dict(
            epoch=epoch,
            clock="sim",
            device_ms=t,
            offset_ms=0,
            acquired_ms=t,
            arrival_ms=t + 2,
            valid_until_ms=t + 200,
            uncertainty_ms=1,
        )
        frame = dict(
            stamp,
            seq=seq,
            pose=pose,
            calibration="lens-1",
            source="camera",
            asset=request["asset"] if good else None,
            cue=cue,
            unit="kPa",
            value=self.value if good else None,
            radius=1,
        )
        if case == "stale" and seq == 1:
            frame.update(valid_until_ms=t + 1)
        reference = dict(
            stamp,
            source="gauge",
            calibration="lens-1" if case == "shared_drift" else "instrument-1",
            asset=request["asset"],
            unit="kPa",
            value=self.value + (10 if case == "conflict" else 0),
            radius=1,
        )
        hint = {k: frame[k] for k in ("asset", "pose", "seq", "epoch", "calibration")}
        hint.update(view=self.side, latency_ms=2001 if case == "delayed" else 4)
        applied = dict(request, producer="sim-head", epoch=epoch, applied_ms=t - 1)
        if case == "gap" and seq == 2:
            applied = None
        return dict(
            frame=frame,
            reference=reference,
            admitted=request,
            applied=applied,
            now_ms=t + 6,
            hint=hint,
            health=dict(
                temperature_c=55,
                free_mb=100 if case == "pressure" else 2000,
                frame_gap_ms=20,
                throttled=False,
            ),
            energy_mj=(t + 6 - request["issued_ms"]) * 8,
        )

    def close(self):
        pass
