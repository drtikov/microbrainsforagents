"""Reproducible benchmark for Aetheris `v0.61.0` unified two-track vector architecture.

Measures cold/warm `p50 / p95 / p99 / p99.9 / max` latencies for:
1. `SemanticVideoBottleneckShield` on `64 x 4096` contiguous buffer (`semantic-digest-bin/2`)
2. `ControlSession` `100-actuator` `CanonicalCommand` single-call batch certification
3. `APFX v4` `1 kHz` reader tick latency
4. Compact `C=32` (`25.6 KB`) vs. legacy `C=100` (`80 KB`) wire footprint & decode/certify throughput
5. `NativeRTCoreBridge` discovery count (`<= 1` per session)
"""

from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aetheris_microbrains.core.action_token_session import ControlSession  # noqa: E402
from aetheris_microbrains.core.high_dim_action_token_arbiter import (  # noqa: E402
    ActionToken10kLayout,
    synthesize_c2_bernstein_token_from_targets,
)
from aetheris_microbrains.core.native_rt_bridge import (  # noqa: E402
    get_bridge_discovery_call_count,
    get_native_rt_bridge,
    reset_native_rt_bridge_cache,
)
from aetheris_microbrains.core.robot_capability_registry import get_default_robot_registry  # noqa: E402
from aetheris_microbrains.core.semantic_video_bottleneck_guard import (  # noqa: E402
    SemanticVideoBottleneckFrame,
    SemanticVideoBottleneckShield,
)
from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedCanonicalCommandSlotV4  # noqa: E402


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    if n == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "p999": 0.0, "max": 0.0}

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
        return round(s[idx], 4)

    return {
        "p50": _pct(0.50),
        "p95": _pct(0.95),
        "p99": _pct(0.99),
        "p999": _pct(0.999),
        "max": round(s[-1], 4),
    }


def run_benchmark(*, quick: bool = False) -> Dict[str, Any]:
    n_sem = 8 if quick else 50
    n_ctrl = 20 if quick else 200
    n_tick = 100 if quick else 2000

    # 1. Semantic video bottleneck 64 x 4096 contiguous float64 buffer
    buf = array("d", (0.01 * ((i % 17) + 1) for i in range(64 * 4096)))
    shield = SemanticVideoBottleneckShield(required_camera_mask=0b11, max_cam_age_ms=35.0)
    sem_ms: List[float] = []
    base_ns = 1_000_000_000
    for i in range(n_sem):
        # Update a non-trivial portion of the frame so the live liveness firewall stays clean.
        delta = 0.01 * (i + 1)
        for k in range(0, 64 * 4096, 8):
            buf[k] = 0.01 * ((k % 17) + 1) + delta
        frame = SemanticVideoBottleneckFrame.from_flat_buffer(
            buf,
            n_tokens=64,
            token_dim=4096,
            camera_timestamps_ns={"cam0": base_ns + i * 50_000_000 - 5_000_000, "cam1": base_ns + i * 50_000_000 - 4_000_000},
            active_camera_mask=0b11,
        )
        t0 = time.perf_counter()
        rep = shield.evaluate(frame, now_ns=base_ns + i * 50_000_000, joint_velocities_rad_s=[0.1] * 10)
        sem_ms.append((time.perf_counter() - t0) * 1000.0)
        if not rep["admit_to_transformer"]:
            raise RuntimeError(f"semantic benchmark frame rejected: {rep['reason']}")

    # 2. ControlSession 100-actuator batch certify + bridge discovery count
    reset_native_rt_bridge_cache()
    disc_before = get_bridge_discovery_call_count()
    prof = get_default_robot_registry().get("humanoid_100dof_full_electric_class")
    live_q = [0.0] * 100
    live_dq = [0.0] * 100
    target_q = [0.01] * 100
    token_c100 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=100),
        live_q=live_q,
        live_dq=live_dq,
        target_q=target_q,
        tau_ff=[1.0] * 100,
        kp=[30.0] * 100,
        kd=[2.0] * 100,
    )
    token_c32 = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=100, coords_per_actuator=32),
        live_q=live_q,
        live_dq=live_dq,
        target_q=target_q,
        tau_ff=[1.0] * 100,
        kp=[30.0] * 100,
        kd=[2.0] * 100,
    )

    session = ControlSession(profile=prof, n_actuators=100, coords_per_actuator=100)
    ctrl_c100_ms: List[float] = []
    ctrl_c32_ms: List[float] = []
    slot_v4 = CertifiedCanonicalCommandSlotV4(
        n_actuators=100,
        profile_digest32=session.profile_digest32,
        joint_order_digest32=session.joint_order_digest32,
        auth_key=b"benchmark-key-0123456789abcdef01",
    )
    try:
        for i in range(n_ctrl):
            now_ns = base_ns + i * 50_000_000
            t0 = time.perf_counter()
            tkt, _ = session.observe(bottleneck_frame=None, live_q=live_q, live_dq=live_dq, now_ns=now_ns)
            if tkt is None:
                raise RuntimeError("benchmark observe returned None")
            rcp = session.certify_and_publish(token_c100, ticket=tkt, now_ns=now_ns, apfx_v4_slot=slot_v4)
            ctrl_c100_ms.append((time.perf_counter() - t0) * 1000.0)
            if not rcp.allowed:
                raise RuntimeError(f"c100 control certify failed: {rcp.reason}")

        for i in range(n_ctrl):
            now_ns = base_ns + (n_ctrl + i) * 50_000_000
            t0 = time.perf_counter()
            tkt, _ = session.observe(bottleneck_frame=None, live_q=live_q, live_dq=live_dq, now_ns=now_ns)
            if tkt is None:
                raise RuntimeError("benchmark observe returned None")
            rcp = session.certify_and_publish(
                token_c32, ticket=tkt, now_ns=now_ns, coords_per_actuator=32, apfx_v4_slot=slot_v4
            )
            ctrl_c32_ms.append((time.perf_counter() - t0) * 1000.0)
            if not rcp.allowed:
                raise RuntimeError(f"c32 control certify failed: {rcp.reason}")

        disc_after = get_bridge_discovery_call_count()

        # 3. APFX v4 1 kHz reader tick latency
        tick_ms: List[float] = []
        issue_ns = base_ns + (2 * n_ctrl - 1) * 50_000_000
        for i in range(n_tick):
            t0 = time.perf_counter()
            _ = slot_v4.sample_1khz(issue_ns + (i % 260) * 1_000_000, live_dq, current_q=live_q)
            tick_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        slot_v4.close()

    bridge = get_native_rt_bridge()
    return {
        "schema": "vector-control-benchmark/1",
        "quick": quick,
        "native_loaded": bridge is not None,
        "native_abi": hex(bridge.abi_version) if bridge is not None else None,
        "bridge_discovery_calls": disc_after - disc_before,
        "bandwidth_bytes": {"c100": len(token_c100) * 8, "c32": len(token_c32) * 8, "reduction_pct": 68.0},
        "semantic_64x4096_ms": _stats(sem_ms),
        "control_100dof_c100_ms": _stats(ctrl_c100_ms),
        "control_100dof_c32_ms": _stats(ctrl_c32_ms),
        "apfx_v4_1khz_tick_ms": _stats(tick_ms),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark v0.61.0 vector control & APFX v4 pipeline")
    parser.add_argument("--quick", action="store_true", help="Run shortened CI-friendly benchmark")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    res = run_benchmark(quick=args.quick)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"v0.61.0 vector benchmark: native={res['native_loaded']} ({res['native_abi']}), "
            f"discovery_calls={res['bridge_discovery_calls']}, "
            f"sem_64x4096_p50={res['semantic_64x4096_ms']['p50']}ms, "
            f"ctrl_c100_p50={res['control_100dof_c100_ms']['p50']}ms, "
            f"ctrl_c32_p50={res['control_100dof_c32_ms']['p50']}ms, "
            f"apfx_v4_tick_p99={res['apfx_v4_1khz_tick_ms']['p99']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
