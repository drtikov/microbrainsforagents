"""NVIDIA Jetson Thor / IGX Thor RT Doctor & Holoscan Sensor Bridge PTP Guard (pure stdlib).

Provides:
1. ``audit_jetson_thor_readiness``: Audits RT core isolation (``PREEMPT_RT``, ``isolcpus``,
   ``SCHED_FIFO``), TDP thermal/power + battery cutoff headroom, native ``aarch64`` TCB
   readiness, PTP clock sync offset, and Blackwell ``sm_arch`` match from either live
   Linux probes or an offline captured telemetry JSON snapshot.
2. ``HoloscanFrameFreshnessGuard``: Stateful multi-sensor guard for Holoscan Sensor
   Bridge (CoE / RoCEv2) frames enforcing strict monotonic ``frame_seq``, zero link-loss
   drops, bounded PTP age-of-information, and bounded cross-sensor skew.

Verification Scope:
    Pure-stdlib readiness auditor and frame-header guard. Verified locally using
    captured telemetry snapshots and synthetic frame headers; live Jetson Thor
    ``PREEMPT_RT`` kernels, ``ptp4l`` hardware clocks, and Holoscan CoE/RoCEv2 NIC
    streaming remain hardware-gated and unverified without target hardware.
"""

from __future__ import annotations

import math
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.rust_shim import find_aetheris_gate_cdylib


def _probe_live_thor_snapshot() -> Dict[str, Any]:
    cmdline = ""
    try:
        p = Path("/proc/cmdline")
        if p.is_file():
            cmdline = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        cmdline = ""
    uname_rel = platform.release()
    arch = platform.machine().lower()
    shm_ok = False
    try:
        shm_ok = Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK)
    except OSError:
        shm_ok = False
    return {
        "arch": arch,
        "kernel_release": uname_rel,
        "preempt_rt": "PREEMPT_RT" in uname_rel.upper() or "rt" in uname_rel.lower().split("-"),
        "isolcpus": "isolcpus=" in cmdline,
        "sched_fifo_enabled": False,
        "aetheris_gate_cdylib": bool(find_aetheris_gate_cdylib()),
        "shm_writable": shm_ok,
        "power_w": None,
        "gpu_temp_c": None,
        "battery_v": None,
        "v_cutoff_v": 36.0,
        "ptp_offset_us": None,
        "sm_arch": None,
        "live_probe": True,
    }


def audit_jetson_thor_readiness(
    snapshot: Optional[Mapping[str, Any]] = None,
    *,
    max_ptp_offset_us: float = 500.0,
    max_tdp_w: float = 130.0,
    max_gpu_temp_c: float = 85.0,
    min_battery_margin_v: float = 1.5,
    expected_sm_arch: Tuple[str, ...] = ("sm_100", "sm_101"),
) -> Dict[str, Any]:
    """Audit Jetson Thor / IGX Thor RT isolation, thermal/power, TCB, and PTP invariants."""
    data = dict(snapshot) if snapshot is not None else _probe_live_thor_snapshot()
    passed: List[str] = []
    failed: List[str] = []
    warnings: List[str] = []

    # 1) RT core isolation
    if bool(data.get("preempt_rt")) and bool(data.get("isolcpus")) and bool(data.get("sched_fifo_enabled")):
        passed.append("rt_core_isolation")
    else:
        missing = [
            k for k in ("preempt_rt", "isolcpus", "sched_fifo_enabled") if not bool(data.get(k))
        ]
        failed.append(f"rt_core_isolation:missing={','.join(missing)}")

    # 2) Thermal, TDP & battery cutoff headroom
    tp_ok = True
    pwr = data.get("power_w")
    if pwr is None:
        warnings.append("thermal_power:power_w_unavailable")
    elif not math.isfinite(float(pwr)) or float(pwr) > float(max_tdp_w):
        tp_ok = False
        failed.append(f"tdp_exceeded:{pwr}>{max_tdp_w}")

    temp = data.get("gpu_temp_c")
    if temp is None:
        warnings.append("thermal_power:gpu_temp_c_unavailable")
    elif not math.isfinite(float(temp)) or float(temp) >= float(max_gpu_temp_c):
        tp_ok = False
        failed.append(f"gpu_temp_high:{temp}>={max_gpu_temp_c}")

    bat = data.get("battery_v")
    vcut = float(data.get("v_cutoff_v", 36.0))
    if bat is None:
        warnings.append("thermal_power:battery_v_unavailable")
    elif not math.isfinite(float(bat)) or (float(bat) - vcut) < float(min_battery_margin_v):
        tp_ok = False
        failed.append(f"battery_margin_low:{bat}-{vcut}<{min_battery_margin_v}")
    if tp_ok and (pwr is not None or temp is not None or bat is not None):
        passed.append("thermal_power_headroom")

    # 3) Native aarch64 TCB readiness
    arch = str(data.get("arch") or "").lower()
    if arch in ("aarch64", "arm64") and bool(data.get("aetheris_gate_cdylib")) and bool(data.get("shm_writable")):
        passed.append("native_tcb_ready")
    else:
        failed.append(
            f"native_tcb_ready:arch={arch or 'unknown'},cdylib={bool(data.get('aetheris_gate_cdylib'))},shm={bool(data.get('shm_writable'))}"
        )

    # 4) PTP clock sync
    ptp = data.get("ptp_offset_us")
    if ptp is None:
        warnings.append("ptp_sync:ptp_offset_us_unavailable")
    elif math.isfinite(float(ptp)) and abs(float(ptp)) <= float(max_ptp_offset_us):
        passed.append("ptp_sync")
    else:
        failed.append(f"ptp_offset_exceeded:{ptp}us>{max_ptp_offset_us}us")

    # 5) Blackwell sm_arch check
    sm = str(data.get("sm_arch") or "").strip().lower()
    exp_set = {s.lower() for s in expected_sm_arch}
    if not sm:
        warnings.append("blackwell_sm_match:sm_arch_unavailable")
    elif sm in exp_set:
        passed.append("blackwell_sm_match")
    else:
        failed.append(f"blackwell_sm_mismatch:{sm}")

    return {
        "schema": "aetheris-jetson-thor-doctor/v1",
        "ok": not failed,
        "live_probe": bool(data.get("live_probe", False)),
        "passed_checks": passed,
        "failed_checks": failed,
        "warnings": warnings,
    }


class HoloscanFrameFreshnessGuard:
    """Multi-sensor PTP freshness, sequence monotonicity, and skew guard for Holoscan Sensor Bridge."""

    def __init__(
        self,
        required_sensors: Sequence[str],
        *,
        max_aoi_ms: float = 25.0,
        max_skew_ms: float = 5.0,
        max_seq_gap: int = 1,
    ) -> None:
        self.required_sensors = tuple(str(s) for s in required_sensors)
        if not self.required_sensors:
            raise ValueError("required_sensors must be non-empty")
        self.max_aoi_ns = int(max(0.0, float(max_aoi_ms)) * 1_000_000.0)
        self.max_skew_ns = int(max(0.0, float(max_skew_ms)) * 1_000_000.0)
        self.max_seq_gap = max(1, int(max_seq_gap))
        self._last_seq: Dict[str, int] = {}
        self._last_ts_ns: Dict[str, int] = {}

    def reset(self) -> None:
        self._last_seq.clear()
        self._last_ts_ns.clear()

    def verify_frames(
        self,
        frames: Sequence[Mapping[str, Any]],
        *,
        now_ptp_ns: int,
    ) -> Dict[str, Any]:
        """Validate a batch of Holoscan CoE/RoCEv2 sensor frame headers fail-closed."""
        if not isinstance(now_ptp_ns, (int, float)) or not math.isfinite(float(now_ptp_ns)) or now_ptp_ns < 0:
            return {"ok": False, "action": "stop_damping", "reason": "holoscan_invalid_clock"}
        now_ns = int(now_ptp_ns)
        seen_ts: Dict[str, int] = {}

        for fr in frames:
            sid = str(fr.get("sensor_id") or "").strip()
            if not sid:
                return {"ok": False, "action": "stop_damping", "reason": "holoscan_missing_sensor_id"}
            raw_ts = fr.get("ptp_timestamp_ns")
            raw_seq = fr.get("frame_seq")
            loss = int(fr.get("link_loss_count") or 0)

            if loss > 0:
                return {"ok": False, "action": "stop_damping", "reason": f"holoscan_packet_drop:{sid}:loss={loss}"}
            if raw_ts is None or not math.isfinite(float(raw_ts)) or int(raw_ts) < 0:
                return {"ok": False, "action": "stop_damping", "reason": f"holoscan_invalid_timestamp:{sid}"}
            if raw_seq is None or not isinstance(raw_seq, int) or isinstance(raw_seq, bool) or raw_seq < 0:
                return {"ok": False, "action": "stop_damping", "reason": f"holoscan_invalid_seq:{sid}"}

            ts_ns = int(raw_ts)
            if sid in self._last_seq:
                prev_seq = self._last_seq[sid]
                if raw_seq <= prev_seq:
                    return {"ok": False, "action": "stop_damping", "reason": f"holoscan_non_monotonic_seq:{sid}"}
                if (raw_seq - prev_seq) > self.max_seq_gap:
                    return {"ok": False, "action": "stop_damping", "reason": f"holoscan_packet_drop:{sid}:gap={raw_seq - prev_seq}"}

            if ts_ns > now_ns + 1_000_000:
                return {"ok": False, "action": "stop_damping", "reason": f"holoscan_future_timestamp:{sid}"}
            if (now_ns - ts_ns) > self.max_aoi_ns:
                return {"ok": False, "action": "stop_damping", "reason": f"holoscan_stale_frame:{sid}"}

            self._last_seq[sid] = raw_seq
            self._last_ts_ns[sid] = ts_ns
            seen_ts[sid] = ts_ns

        missing = [s for s in self.required_sensors if s not in seen_ts]
        if missing:
            return {"ok": False, "action": "stop_damping", "reason": f"holoscan_missing_sensor:{','.join(missing)}"}

        req_ts = [seen_ts[s] for s in self.required_sensors]
        skew_ns = max(req_ts) - min(req_ts)
        if skew_ns > self.max_skew_ns:
            return {
                "ok": False,
                "action": "stop_damping",
                "reason": f"holoscan_sensor_desync:skew_ms={skew_ns / 1_000_000.0:.3f}",
                "skew_ms": round(skew_ns / 1_000_000.0, 4),
            }

        return {
            "ok": True,
            "action": "allow",
            "reason": "ok",
            "skew_ms": round(skew_ns / 1_000_000.0, 4),
            "sensors": list(self.required_sensors),
        }


__all__ = [
    "HoloscanFrameFreshnessGuard",
    "audit_jetson_thor_readiness",
]
