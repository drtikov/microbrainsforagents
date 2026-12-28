"""Read-only hardware discovery. No CUDA context or ROS node is created."""

from importlib.util import find_spec
from pathlib import Path
import platform
import math


def model_name():
    path = Path("/proc/device-tree/model")
    try:
        return path.read_text().strip("\x00\n")
    except OSError:
        return ""


def inventory(profile):
    device = model_name()
    packages = {
        name: find_spec(name) is not None
        for name in (
            "isaacsim",
            "isaaclab",
            "rclpy",
            "tensorrt",
            "mujoco",
            "torch",
            "newton",
            "warp",
            "pxr",
            "mcap",
        )
    }
    orin = "orin nano" in device.lower() and platform.machine().lower() in (
        "aarch64",
        "arm64",
    )
    return dict(
        profile=profile,
        device=device or platform.machine(),
        packages=packages,
        orin_detected=orin,
        hardware_required=profile != "inspection-replay",
        mode="inventory",
        physical_dispatch=False,
    )


def pressure(sample):
    """Thresholds are advisory pilot limits, not device specifications."""
    if not isinstance(sample, dict) or not sample:
        return True
    for name in ("free_mb", "temperature_c", "frame_gap_ms"):
        value = sample.get(name)
        if type(value) not in (int, float) or not math.isfinite(value):
            return True
    return (
        sample["free_mb"] < 768
        or sample["temperature_c"] >= 80
        or not 0 <= sample["frame_gap_ms"] <= 150
        or sample.get("throttled") is not False
    )


def telemetry(frame_gap_ms):
    """Best-effort Linux measurements. Absent sensors disable optional hints."""
    try:
        memory = Path("/proc/meminfo").read_text().split("MemAvailable:")[1]
        temperatures = [
            int(p.read_text()) / 1000
            for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")
        ]
        return dict(
            free_mb=int(memory.split()[0]) // 1024,
            frame_gap_ms=frame_gap_ms,
            temperature_c=max(temperatures),
            throttled=None,
        )
    except (OSError, ValueError, IndexError):
        return None


class EdgeHealth:
    def __init__(self):
        self.degraded = False
        self.healthy = 0

    def observe(self, sample):
        if pressure(sample):
            self.healthy = 0
            self.degraded = True
        elif self.degraded:
            self.healthy += 1
            if self.healthy >= 3 and sample.get("probe_ok") is True:
                self.degraded = False
        return not self.degraded
