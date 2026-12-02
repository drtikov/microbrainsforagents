import os
import socket
import struct
import subprocess
import time
from pathlib import Path

import pytest

from aetheris_microbrains.core.capability_tokens import (
    CapabilityCaveat,
    attenuate_capability,
    mint_root_capability,
)
from aetheris_microbrains.core.domain_envelopes import (
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    capsule_clearance_check,
)
from aetheris_microbrains.core.robotics_policy_synthesizer import run_fleet_immunity_cycle
from aetheris_microbrains.core.rust_shim import NativeRTGateLib
from aetheris_microbrains.core.state_freshness import sha256_text
from aetheris_microbrains.core.unitree_safety_bridge import unitree_crc32
from aetheris_microbrains.hosts.ros2_lifecycle_node import AetherisSafetyLifecycleNode


def _find_bin(name: str) -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    exe = f"{name}.exe" if os.name == "nt" else name
    for profile in ("release", "debug"):
        cand = repo_root / "rust" / "aetheris-gate" / "target" / profile / exe
        if cand.is_file():
            return cand
    return None


def test_rt_supervisor_sends_udp_lowcmd_damping_with_matching_unitree_crc32(tmp_path):
    bin_path = _find_bin("aetheris-rt-supervisor")
    if bin_path is None:
        pytest.skip("aetheris-rt-supervisor binary not compiled")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(5.0)
    port = sock.getsockname()[1]

    hb = tmp_path / "stale_udp.asup"
    hb.write_bytes(b"\x00" * 32)  # invalid magic -> triggers unreadable_or_torn_frame_timeout

    res = subprocess.run(
        [
            str(bin_path),
            "--heartbeat-file", str(hb),
            "--timeout-ms", "40.0",
            "--interval-ms", "5",
            "--max-ticks", "40",
            "--udp-target", f"127.0.0.1:{port}",
            "--udp-slots", "12",
            "--udp-kd", "3.0",
            "--udp-burst", "2",
        ],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert res.returncode == 0
    pkt, _ = sock.recvfrom(4096)
    sock.close()
    assert len(pkt) == 4 + 12 * 28 + 16 + 4
    n_words = (len(pkt) - 4) // 4
    words = struct.unpack(f"<{n_words}I", pkt[:-4])
    got_crc = struct.unpack("<I", pkt[-4:])[0]
    assert got_crc == unitree_crc32(words)


def test_rt_supervisor_udp_ack_and_unacknowledged_failure(tmp_path):
    import json
    import threading

    bin_path = _find_bin("aetheris-rt-supervisor")
    if bin_path is None:
        pytest.skip("aetheris-rt-supervisor binary not compiled")

    hb = tmp_path / "ack_stale.asup"
    hb.write_bytes(b"\x00" * 32)
    stop_ok = tmp_path / "stop_ack_ok.json"

    # Case 1: UDP listener sends ACK back -> exit code 0 & udp_ack_received=True
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(5.0)
    port = srv.getsockname()[1]

    def _ack_once():
        _, addr = srv.recvfrom(4096)
        srv.sendto(b"ACK", addr)

    t = threading.Thread(target=_ack_once, daemon=True)
    t.start()
    res_ok = subprocess.run(
        [
            str(bin_path), "--heartbeat-file", str(hb), "--stop-file", str(stop_ok),
            "--timeout-ms", "30.0", "--interval-ms", "5", "--max-ticks", "40",
            "--udp-target", f"127.0.0.1:{port}", "--udp-burst", "1",
            "--require-udp-ack", "--ack-timeout-ms", "200",
        ],
        capture_output=True, text=True, timeout=10,
    )
    t.join(timeout=2)
    srv.close()
    assert res_ok.returncode == 0
    assert json.loads(stop_ok.read_text(encoding="utf-8"))["udp_ack_received"] is True

    # Case 2: No ACK returned with --require-udp-ack -> exit code 3 & udp_delivery_ok=False
    srv2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv2.bind(("127.0.0.1", 0))
    port2 = srv2.getsockname()[1]
    stop_fail = tmp_path / "stop_ack_fail.json"
    res_fail = subprocess.run(
        [
            str(bin_path), "--heartbeat-file", str(hb), "--stop-file", str(stop_fail),
            "--timeout-ms", "30.0", "--interval-ms", "5", "--max-ticks", "40",
            "--udp-target", f"127.0.0.1:{port2}", "--udp-burst", "1",
            "--require-udp-ack", "--ack-timeout-ms", "40",
        ],
        capture_output=True, text=True, timeout=10,
    )
    srv2.close()
    assert res_fail.returncode == 3
    fail_meta = json.loads(stop_fail.read_text(encoding="utf-8"))
    assert fail_meta["udp_ack_received"] is False and fail_meta["udp_delivery_ok"] is False


def test_rust_fk_and_ril_capsule_clearance():
    offsets = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    axes = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    radii = [0.05, 0.05]

    lib = NativeRTGateLib.get()
    if lib is not None and hasattr(lib._lib, "aetheris_rt_fk_min_clearance"):
        rust_clr = lib.fk_min_clearance(offsets, axes, [1.57079632679, 0.0], radii, [0.0, 2.0, -0.5], [0.0, 2.0, 0.5], 0.1)
        assert abs(rust_clr - (-0.15)) < 1e-6

    chk = capsule_clearance_check(offsets, axes, radii, [0.0, 2.0, -0.5], [0.0, 2.0, 0.5], 0.1, min_clearance=0.05)
    ril = RoboticsIntelligenceLayer({"arm_human": chk}, max_state_age_ms=100.0)
    assert ril.review([{"q": [1.57079632679, 0.0]}], state_observed_at_s=10.0, confidence=0.9, now_s=10.0).action == "reject"
    assert ril.review([{"q": [0.0, 0.0]}], state_observed_at_s=10.0, confidence=0.9, now_s=10.0).admitted


def test_mujoco_go2_floating_benchmark():
    import importlib.util
    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("ex15", repo_root / "examples" / "15_mujoco_unitree_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.run(steps=900, trials=1)
    assert rep["joint_limit_violations"] == 0
    assert rep["t0_to_t1_ms"] >= 0.0 and rep["simulated_settling_ms"] >= rep["t0_to_t1_ms"]
    if rep.get("scenarios"):
        adv = rep["scenarios"]["adversarial_joint_spike"]
        assert adv["guarded_mean_violations"] < adv["baseline_mean_violations"]
        assert adv["guarded_mean_violations"] == 0.0


def test_ros2_lifecycle_node_transitions_and_safe_stop():
    node = AetherisSafetyLifecycleNode(max_linear_vel_mps=1.0, max_state_age_ms=50.0)
    assert node.state == "unconfigured"
    assert node.filter_cmd_vel([0.2, 0, 0], state_observed_at_s=10.0, now_s=10.0).allowed is False

    node.configure()
    node.activate()
    assert node.filter_cmd_vel([0.4, 0, 0], state_observed_at_s=10.0, now_s=10.01).allowed is True

    # Stale state forces safe_stop and zeroed twist
    stopped = node.filter_cmd_vel([0.4, 0, 0], state_observed_at_s=10.0, now_s=10.5)
    assert stopped.allowed is False and node.state == "safe_stop" and stopped.linear == (0.0, 0.0, 0.0)


def test_fleet_immunity_cycle_promotes_and_rejects_regression(tmp_path):
    # Incident log with speeding ticks -> overspeed patch
    inc_rec = FlightDataRecorder(capacity=64)
    for i in range(10):
        status = "clamp_overspeed" if i >= 7 else "ok"
        vx = 2.5 if i >= 7 else 0.3
        inc_rec.record(tick=i, timestamp_ns=i * 1000, state={"vel": [vx, 0, 0]}, u_nominal=[vx], u_filtered=[0.3],
                       min_barrier_slack=-0.1 if i >= 7 else 0.5, aci_q_hat=0.0, token_id=None, status=status)
    inc_path = tmp_path / "incident.jsonl"
    inc_rec.trigger_dump(inc_path, reason="overspeed")

    # Clean nominal log with slow safe motion
    nom_rec = FlightDataRecorder(capacity=64)
    for i in range(10):
        nom_rec.record(tick=i, timestamp_ns=i * 1000, state={"vel": [0.2, 0, 0]}, u_nominal=[0.2], u_filtered=[0.2],
                       min_barrier_slack=0.6, aci_q_hat=0.0, token_id=None, status="ok")
    nom_path = tmp_path / "nominal.jsonl"
    nom_rec.trigger_dump(nom_path, reason="nominal")

    res_ok = run_fleet_immunity_cycle(inc_path, nominal_log_paths=[nom_path], signing_key="test-key")
    assert res_ok["promoted"] is True and bool(res_ok["fleet_bundle"].get("signature"))

    # Nominal log faster than incident's safe percentile triggers regression block
    fast_nom = FlightDataRecorder(capacity=64)
    for i in range(10):
        fast_nom.record(tick=i, timestamp_ns=i * 1000, state={"vel": [1.8, 0, 0]}, u_nominal=[1.8], u_filtered=[1.8],
                        min_barrier_slack=0.5, aci_q_hat=0.0, token_id=None, status="ok")
    fast_path = tmp_path / "fast_nom.jsonl"
    fast_nom.trigger_dump(fast_path, reason="fast_nominal")

    res_reg = run_fleet_immunity_cycle(inc_path, nominal_log_paths=[fast_path], signing_key="test-key", max_false_intervention_rate=0.05)
    assert res_reg["promoted"] is False and not res_reg["fleet_bundle"].get("signature")


def test_all_six_cross_domain_envelopes():
    now = 1000.0

    # 1. Energy BESS
    bess = EnergyGridBessEnvelope()
    assert bess.evaluate(power_kw=100.0, chiller_kw=50.0, soc=0.5, temp_c=30.0, observed_at_s=now, now_s=now).allowed
    assert bess.evaluate(power_kw=300.0, chiller_kw=50.0, soc=0.5, temp_c=55.0, observed_at_s=now, now_s=now).filtered[0] == 0.0

    # 2. Cloud SRE
    sre = CloudSreEnvelope()
    tok = attenuate_capability(
        mint_root_capability("secret", subject="sre"),
        CapabilityCaveat(allowed_tools=["scale_deployment"], expires_at=now + 60),
    )
    assert sre.evaluate(action_verb="scale_deployment", namespace="staging", replica_delta=2,
                        expected_state_sha256="h1", actual_state_sha256="h1", observed_at_s=now, now_s=now,
                        capability_token=tok, root_secret="secret").allowed
    assert not sre.evaluate(action_verb="scale_deployment", namespace="staging", replica_delta=2,
                            expected_state_sha256="h1", actual_state_sha256="stale", observed_at_s=now, now_s=now).allowed

    # 3. Quant Execution
    qe = QuantExecutionEnvelope(max_abs_weight=0.3, max_gross_leverage=0.8)
    ok_q = qe.evaluate(proposed_weights=[0.5, 0.5], predicted_vol=[0.02], realized_vol=[0.02], observed_at_s=now, now_s=now)
    assert ok_q.allowed and sum(abs(x) for x in ok_q.filtered) <= 0.8 + 1e-6
    assert qe.evaluate(proposed_weights=[0.2, 0.2], predicted_vol=[0.02], realized_vol=[0.20], observed_at_s=now, now_s=now, step_index=1).action == "escalate"

    # 4. Browser DOM
    dom = BrowserDomFirewall()
    html = "<button>Search</button>"
    assert dom.evaluate(action="click", target_label="search", dom_text=html, expected_dom_sha256=sha256_text(html), observed_at_s=now, now_s=now).allowed
    assert dom.evaluate(action="click", target_label="checkout_pay", dom_text=html, expected_dom_sha256=sha256_text(html), observed_at_s=now, now_s=now).action == "escalate"
    assert dom.evaluate(action="click", target_label="search", dom_text=html, expected_dom_sha256="wrong", observed_at_s=now, now_s=now).action == "escalate"

    # 5. Wet Lab
    lab = WetLabProtocolEnvelope()
    assert lab.evaluate(protocol_code="vol = 100", reagents=["water"], dispense_ul=100.0, target_temp_c=37.0, observed_at_s=now, now_s=now).allowed
    assert lab.evaluate(protocol_code="import os\nos.system('x')", reagents=["water"], dispense_ul=100.0, target_temp_c=37.0, observed_at_s=now, now_s=now).action == "deny"
    assert lab.evaluate(protocol_code="vol = 100", reagents=["bleach", "ammonia"], dispense_ul=100.0, target_temp_c=37.0, observed_at_s=now, now_s=now).action == "deny"

    # 6. Physiological AID
    aid = PhysiologicalControlEnvelope()
    assert aid.evaluate(proposed_basal_u_hr=1.0, proposed_bolus_u=1.0, glucose_mgdl=130.0, iob_u=1.0, observed_at_s=now, now_s=now).allowed
    hypo = aid.evaluate(proposed_basal_u_hr=1.0, proposed_bolus_u=2.0, glucose_mgdl=70.0, iob_u=1.0, observed_at_s=now, now_s=now)
    assert hypo.filtered == [0.0, 0.0]
    stale = aid.evaluate(proposed_basal_u_hr=1.0, proposed_bolus_u=2.0, glucose_mgdl=130.0, iob_u=1.0, observed_at_s=now - 600.0, now_s=now)
    assert stale.action == "escalate" and stale.filtered == [0.5, 0.0]


def test_microbrain_server_rejects_deep_json_nan_and_unbounded_dynamic_brain_load():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from aetheris_microbrains.core import microbrain_server

    with TestClient(microbrain_server.app) as client:
        deep_body = "[" * 5000 + "]" * 5000
        r_deep = client.post("/microbrain/gate", content=deep_body, headers={"content-type": "application/json"})
        assert r_deep.status_code == 400

        r_nan = client.post("/microbrain/gate", content='{"state": [NaN], "scene": []}', headers={"content-type": "application/json"})
        assert r_nan.status_code == 400

        before = len(microbrain_server._brain_cache)
        r_unknown = client.post("/microbrain/load/nonexistent_random_brain_xyz")
        assert r_unknown.status_code == 404
        assert len(microbrain_server._brain_cache) == before
