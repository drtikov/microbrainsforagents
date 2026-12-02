import json
import math
import os
import subprocess
import time
from pathlib import Path

import pytest

from aetheris_microbrains.core.robotics_intelligence_layer import (
    ChunkDriftMonitor, LeRobotPolicyWrapper, RoboticsIntelligenceLayer,
    keep_out_sphere, run_robo_cert, select_compute_tier, speed_limit, workspace_box,
)


def _ril():
    return RoboticsIntelligenceLayer(
        {"workspace": workspace_box([0, 0, 0], [1, 1, 1]),
         "human": keep_out_sphere([0.5, 0.5, 0.5], 0.1),
         "speed": speed_limit(1.0)},
        max_state_age_ms=50.0, min_confidence=0.5,
    )


GOOD = [{"pos": [0.2, 0.2, 0.2], "vel": [0.1, 0, 0]}, {"pos": [0.8, 0.2, 0.2], "vel": [0.1, 0, 0]}]


def test_admits_good_plan_on_fresh_state():
    v = _ril().review(GOOD, state_observed_at_s=100.0, confidence=0.9, now_s=100.01)
    assert v.admitted and v.action == "admit" and v.min_slack > 0


def test_rejects_constraint_violation_with_step_index():
    bad = GOOD + [{"pos": [0.5, 0.5, 0.5], "vel": [0, 0, 0]}]
    v = _ril().review(bad, state_observed_at_s=100.0, confidence=0.9, now_s=100.0)
    assert v.action == "reject" and v.violated_step == 2 and "human" in v.violated_constraints


def test_escalates_on_stale_state_and_low_confidence():
    r = _ril()
    assert r.review(GOOD, state_observed_at_s=100.0, confidence=0.9, now_s=100.5).action == "escalate"
    assert r.review(GOOD, state_observed_at_s=100.0, confidence=0.3, now_s=100.0).action == "escalate"
    assert r.review(GOOD, state_observed_at_s=None, confidence=0.9, now_s=100.0).action == "escalate"


def test_crashing_constraint_fails_closed():
    r = _ril()
    r.add_constraint("broken", lambda s: 1 / 0)
    v = r.review(GOOD, state_observed_at_s=1.0, confidence=0.9, now_s=1.0)
    assert v.action == "reject" and "broken" in v.violated_constraints


def test_compute_tier_ladder():
    assert select_compute_tier(novelty=0.1, confidence=0.9) == "local"
    assert select_compute_tier(novelty=0.3, confidence=0.7) == "specialist"
    assert select_compute_tier(novelty=0.6, confidence=0.7) == "ensemble"
    assert select_compute_tier(novelty=0.9, confidence=0.7) == "vla"
    assert select_compute_tier(novelty=0.1, confidence=0.1) == "escalate"


def test_reconcile_finds_first_divergence_and_flight_log_chain():
    r = _ril()
    exp = [[0, 0], [0.1, 0], [0.2, 0], [0.3, 0]]
    obs = [[0, 0], [0.1, 0], [0.4, 0], [0.9, 0]]
    rep = r.reconcile(exp, obs, preconditions={"box_grasped": False, "path_clear": True})
    assert rep.diverged and rep.first_divergent_step == 2
    assert rep.broken_preconditions == ["box_grasped"] and rep.recommendation == "safe_stop"
    ok = r.reconcile(exp, exp)
    assert not ok.diverged and ok.recommendation == "continue"
    assert r.recorder.total_recorded == 2
    s = r.summary()
    assert math.isclose(s["admit_rate"], 0.0) or s["reviews"] == 0


def test_from_unitree_enforces_joint_and_tilt_limits():
    from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

    spec = UNITREE_ROBOT_SPECS["go2"]
    r = RoboticsIntelligenceLayer.from_unitree("Go2")
    ok = [{"q": list(spec.nominal_stand_q), "dq": [0.5] * 12, "tau": [1.0] * 12, "tilt_rad": 0.1}]
    assert r.review(ok, state_observed_at_s=10.0, confidence=0.9, now_s=10.005).admitted
    bad_calf = [{"q": [0.0] * 12, "dq": [0.5] * 12, "tau": [1.0] * 12, "tilt_rad": 0.1}]
    assert r.review(bad_calf, state_observed_at_s=10.0, confidence=0.9, now_s=10.005).violated_constraints == ["joint_limits"]
    bad_tilt = [{"q": list(spec.nominal_stand_q), "dq": [0.5] * 12, "tau": [1.0] * 12, "tilt_rad": 1.2}]
    v = r.review(bad_tilt, state_observed_at_s=10.0, confidence=0.9, now_s=10.005)
    assert v.action == "reject" and v.violated_constraints == ["tilt_cone"]


def test_chunk_drift_monitor_and_lerobot_wrapper():
    class _FakePolicy:
        def select_action(self, obs):
            return [{"pos": [0.2, 0.2, 0.2], "vel": [0.1, 0, 0]}, {"pos": [0.3, 0.2, 0.2], "vel": [0.1, 0, 0]}]

    wrap = LeRobotPolicyWrapper(_FakePolicy(), _ril(), ChunkDriftMonitor(initial_q_hat=0.05))
    res = wrap.propose_and_review({"image": None}, state_observed_at_s=10.0, now_s=10.01)
    assert res["admitted"] and len(res["plan"]) == 2
    assert not wrap.check_chunk_step(0, [0.2, 0.2], [0.21, 0.2]).abort
    assert wrap.check_chunk_step(1, [0.3, 0.2], [0.6, 0.2]).abort


def test_robo_cert_passes_all_fault_injection_scenarios():
    rep = run_robo_cert()
    assert rep["ok"] and rep["passed"] == rep["total"] == 5 and rep["flight_frames"] == 4


def test_asup_heartbeat_encode_decode_and_writer(tmp_path):
    from aetheris_microbrains.core.shm_sensorimotor_bus import (
        ASUP_FRAME_BYTES,
        SupervisorHeartbeatWriter,
        decode_asup_frame,
        encode_asup_frame,
    )

    odd = encode_asup_frame(seq=3, last_beat_ns=123456, status=0, timeout_ms=50.0)
    assert len(odd) == ASUP_FRAME_BYTES
    assert decode_asup_frame(odd) is None

    hb_path = tmp_path / "hb.asup"
    with SupervisorHeartbeatWriter(hb_path, timeout_ms=80.0) as w:
        seq1 = w.beat(status=0)
        seq2 = w.beat(status=0)
        assert seq1 == 2 and seq2 == 4
        decoded = decode_asup_frame(hb_path.read_bytes())
        assert decoded is not None and decoded["seq"] == 4 and decoded["timeout_ms"] == 80.0


def test_rt_supervisor_binary_stale_and_torn_frame_failover(tmp_path):
    from aetheris_microbrains.core.shm_sensorimotor_bus import (
        SupervisorHeartbeatWriter,
        encode_asup_frame,
    )

    repo_root = Path(__file__).resolve().parents[2]
    exe_name = "aetheris-rt-supervisor.exe" if os.name == "nt" else "aetheris-rt-supervisor"
    bin_path = None
    for profile in ("debug", "release"):
        cand = repo_root / "rust" / "aetheris-gate" / "target" / profile / exe_name
        if cand.is_file():
            bin_path = cand
            break
    if bin_path is None:
        pytest.skip("aetheris-rt-supervisor binary not compiled")

    # Scenario A: healthy writer beating -> no stop marker emitted within max_ticks
    hb_ok = tmp_path / "ok.asup"
    stop_ok = tmp_path / "ok_stop.json"
    with SupervisorHeartbeatWriter(hb_ok, timeout_ms=150.0) as w:
        proc = subprocess.Popen(
            [str(bin_path), "--heartbeat-file", str(hb_ok), "--stop-file", str(stop_ok),
             "--interval-ms", "10", "--max-ticks", "8"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        while proc.poll() is None:
            w.beat()
            time.sleep(0.01)
        assert proc.returncode == 0
        assert not stop_ok.exists()

    # Scenario B: stopped writer -> heartbeat_timeout latches DAMPING_STOP
    hb_stale = tmp_path / "stale.asup"
    stop_stale = tmp_path / "stale_stop.json"
    with SupervisorHeartbeatWriter(hb_stale, timeout_ms=80.0) as w:
        w.beat()
    res_b = subprocess.run(
        [str(bin_path), "--heartbeat-file", str(hb_stale), "--stop-file", str(stop_stale),
         "--interval-ms", "10", "--max-ticks", "60"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert res_b.returncode == 0
    payload_b = json.loads(stop_stale.read_text(encoding="utf-8"))
    assert payload_b["action"] == "DAMPING_STOP" and payload_b["reason"] == "heartbeat_timeout"

    # Scenario C: torn odd-seq frame left in file -> unreadable_or_torn_frame_timeout latches DAMPING_STOP
    hb_torn = tmp_path / "torn.asup"
    stop_torn = tmp_path / "torn_stop.json"
    hb_torn.write_bytes(encode_asup_frame(seq=7, last_beat_ns=time.time_ns(), status=0, timeout_ms=80.0))
    res_c = subprocess.run(
        [str(bin_path), "--heartbeat-file", str(hb_torn), "--stop-file", str(stop_torn),
         "--interval-ms", "10", "--max-ticks", "60", "--timeout-ms", "80.0"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert res_c.returncode == 0
    payload_c = json.loads(stop_torn.read_text(encoding="utf-8"))
    assert payload_c["action"] == "DAMPING_STOP" and payload_c["reason"] == "unreadable_or_torn_frame_timeout"


def test_ril_fail_closed_on_missing_fields_wrong_dims_and_nan_inf():
    from aetheris_microbrains.core.robotics_intelligence_layer import joint_bounds_check, tilt_limit
    from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

    spec = UNITREE_ROBOT_SPECS["go2"]
    ril = RoboticsIntelligenceLayer.from_unitree("Go2")
    # Missing mandatory dq/tau/tilt_rad must reject, never return 0.0 slack
    v_missing = ril.review([{"q": list(spec.nominal_stand_q)}], state_observed_at_s=10.0, confidence=0.9, now_s=10.0)
    assert v_missing.action == "reject"
    assert set(v_missing.violated_constraints) == {"joint_vel", "joint_torque", "tilt_cone"}

    # Truncated joint vector (3 instead of 12) must reject instead of silent zip()
    v_short = ril.review(
        [{"q": list(spec.nominal_stand_q[:3]), "dq": [0.0] * 12, "tau": [0.0] * 12, "tilt_rad": 0.0}],
        state_observed_at_s=10.0, confidence=0.9, now_s=10.0,
    )
    assert v_short.action == "reject" and v_short.violated_constraints == ["joint_limits"]

    # NaN / Inf in vector or scalar must reject
    v_nan = ril.review(
        [{"q": [math.nan] + list(spec.nominal_stand_q[1:]), "dq": [0.0] * 12, "tau": [0.0] * 12, "tilt_rad": 0.0}],
        state_observed_at_s=10.0, confidence=0.9, now_s=10.0,
    )
    assert v_nan.action == "reject" and "joint_limits" in v_nan.violated_constraints

    # Explicit required=False allows optional omission cleanly
    opt_ril = RoboticsIntelligenceLayer({
        "q": joint_bounds_check([0.0, 0.0], [1.0, 1.0]),
        "tilt": tilt_limit(0.5, required=False),
    })
    assert opt_ril.review([{"q": [0.2, 0.3]}], state_observed_at_s=10.0, confidence=0.9, now_s=10.0).admitted


def test_ril_with_meta_compute_router():
    from aetheris_microbrains.core.meta_compute_router import MetaComputeRouter

    router = MetaComputeRouter(seed=0)
    for _ in range(25):
        router.update("robot:n1", "local", True)
    ril = RoboticsIntelligenceLayer({"speed": speed_limit(1.0)}, meta_router=router)
    v = ril.review([{"vel": [0.1, 0.0, 0.0]}], state_observed_at_s=10.0, confidence=0.9, novelty=0.1, now_s=10.0, risk="low")
    assert v.admitted and v.tier in ("local", "specialist", "ensemble", "frontier")


def test_ril_recovery_hysteresis_and_fault_latch():
    ril = RoboticsIntelligenceLayer({"speed": speed_limit(1.0)}, recovery_hysteresis_steps=3)
    good = [{"vel": [0.2, 0.0, 0.0]}]
    bad = [{"vel": [2.0, 0.0, 0.0]}]

    assert ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).admitted
    assert ril.review(bad, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).action == "reject"
    assert ril.fault_latched

    # Two clean steps are held back while hysteresis streak < 3
    h1 = ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0)
    h2 = ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0)
    assert not h1.admitted and h1.reason == "recovery_hysteresis:1/3"
    assert not h2.admitted and h2.reason == "recovery_hysteresis:2/3"

    # A new fault resets the streak
    assert ril.review(bad, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).action == "reject"
    assert ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).reason == "recovery_hysteresis:1/3"
    assert ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).reason == "recovery_hysteresis:2/3"
    assert ril.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).admitted
    assert not ril.fault_latched

    # latch_on_fault stays escalated until explicit reset_fault_latch()
    latched = RoboticsIntelligenceLayer({"speed": speed_limit(1.0)}, latch_on_fault=True)
    assert latched.review(bad, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).action == "reject"
    v_latched = latched.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0)
    assert not v_latched.admitted and v_latched.reason == "fault_latched_reset_required"
    latched.reset_fault_latch()
    assert latched.review(good, state_observed_at_s=10.0, confidence=0.9, now_s=10.0).admitted
