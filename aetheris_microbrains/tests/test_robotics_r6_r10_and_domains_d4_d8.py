"""Verification suite for R1-R5/D1-D3 fixes and R6-R10 / D4-D8 upgrades."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.cvar_multimodal_cbf import MultimodalCVaRCBF, PedestrianHypothesis
from aetheris_microbrains.core.dexterous_hand_cbf import DexterousTactileCBF
from aetheris_microbrains.core.domain_envelopes import (
    AerialUtmEnvelope,
    AutonomousFinOpsEnvelope,
    AutonomousMobilityEnvelope,
    CloudSreEnvelope,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    NetworkControlPlaneEnvelope,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway, replay_domain_log
from aetheris_microbrains.core.esdf_corridor_cbf import TopologicalHomotopyGuide, VoxelESDFGrid
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.hypervisor import AgentHypervisor
from aetheris_microbrains.core.loco_manipulation_foothold_cbf import SafeFootholdProjector, TerrainHeightmap25D
from aetheris_microbrains.core.packaging_manifest import verify_core_isolation
from aetheris_microbrains.core.robotics_intelligence_layer import LeRobotPolicyWrapper, RoboticsIntelligenceLayer
from aetheris_microbrains.core.rust_shim import NativeRTGateLib
from aetheris_microbrains.core.se3_belief_occlusion_cbf import OcclusionShadowBarrier
from aetheris_microbrains.core.shm_sensorimotor_bus import SharedMemorySensorimotorBus, SupervisorHeartbeatWriter
from aetheris_microbrains.core.state_cbf_filter import LinearDynamics, StateCBFSafetyFilter
from aetheris_microbrains.core.state_freshness import sha256_text
from aetheris_microbrains.core.unitree_safety_bridge import (
    CycloneDDSUnitreeTransport,
    _pack_go_lowcmd_bytes,
    unitree_crc32,
)
from aetheris_microbrains.core.vla_gating import ConformalActionGate, SkillLibrary, VLActionGate
from aetheris_microbrains.core.whole_body_safety_pipeline import WholeBodySafetyPipeline
from aetheris_microbrains.hosts.ros2_lifecycle_node import AetherisSafetyLifecycleNode, attach_rclpy_node
from aetheris_microbrains.hook import evaluate_hook_payload
from aetheris_microbrains.ouroboros_gate import OuroborosMicrobrainsGate
from aetheris_microbrains.prime_gate import PrimeMicrobrainsGate

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_rt_supervisor() -> Path | None:
    exe = "aetheris-rt-supervisor.exe" if os.name == "nt" else "aetheris-rt-supervisor"
    for prof in ("release", "debug"):
        p = REPO_ROOT / "rust" / "aetheris-gate" / "target" / prof / exe
        if p.is_file():
            return p
    return None


def test_r1_go2_812_byte_wire_parity_mode_machine_and_asmb_trip(tmp_path):
    bin_path = _find_rt_supervisor()
    if bin_path is None:
        pytest.skip("aetheris-rt-supervisor binary not compiled")

    import socket

    # Build expected Python reference 812B packet
    slots = [(1, 0.0, 0.0, 0.0, 0.0, 2.5, (0, 0, 0)) for _ in range(20)]
    pre = _pack_go_lowcmd_bytes(slots, head=(0xFE, 0xEF), level_flag=0xFF)
    words = list(struct.unpack(f"<{len(pre) // 4}I", pre))
    ref_pkt = pre + struct.pack("<I", unitree_crc32(words))
    assert len(ref_pkt) == 812

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(5.0)
    port = sock.getsockname()[1]

    hb = tmp_path / "live.asup"
    hb_writer = SupervisorHeartbeatWriter(hb, timeout_ms=500.0)
    hb_writer.beat(status=0)

    # Write valid ASMB frame with negative barrier slack -> must trigger immediate ASMB safety trip
    asmb_path = tmp_path / "telemetry.asmb"
    buf = bytearray(32 + 8 + 40 + 3 * 8)
    struct.pack_into("<4sIIIIIQ", buf, 0, b"ASMB", 1, 1, 1, 1, 0, 1)
    struct.pack_into("<Q", buf, 32, 2)
    struct.pack_into("<QQddd", buf, 40, 1, 1000, -0.25, 1.0, 1.0)
    asmb_path.write_bytes(bytes(buf))

    res = subprocess.run(
        [
            str(bin_path),
            "--heartbeat-file", str(hb),
            "--asmb-file", str(asmb_path),
            "--timeout-ms", "500.0",
            "--interval-ms", "5",
            "--max-ticks", "40",
            "--udp-target", f"127.0.0.1:{port}",
            "--udp-slots", "20",
            "--udp-kd", "2.5",
            "--idl-family", "go",
            "--mode-pr", "1",
            "--mode-machine", "5",
            "--udp-burst", "1",
        ],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert "asmb_safety_trip" in res.stdout
    pkt, _ = sock.recvfrom(4096)
    sock.close()
    hb_writer.close()
    assert pkt == ref_pkt


def test_r6_branched_kinematic_tree_rust_c_abi():
    lib = NativeRTGateLib.get(repo_root=REPO_ROOT)
    if lib is None or not hasattr(lib._lib, "aetheris_rt_fk_tree_self_collision"):
        pytest.skip("cdylib missing branched tree FK symbols")

    offsets = [[0.0, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, -0.5, 0.0], [1.0, 0.0, 0.0]]
    axes = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    parents = [-1, 0, -1, 2]
    radii = [0.05, 0.05, 0.05, 0.05]

    clr_open = lib.fk_tree_self_collision(offsets, axes, parents, [0.0, 0.0, 0.0, 0.0], radii)
    assert 0.35 < clr_open < 0.45

    clr_hit = lib.fk_tree_self_collision(
        offsets, axes, parents, [-math.pi / 2, 0.0, math.pi / 2, 0.0], radii
    )
    assert clr_hit < 0.0

    clr_obs = lib.fk_tree_obstacle_clearance(
        offsets, axes, parents, [0.0, 0.0, 0.0, 0.0], radii,
        [1.0, 0.5, -0.5], [1.0, 0.5, 0.5], 0.1,
    )
    assert abs(clr_obs - (-0.15)) < 1e-9

    if hasattr(lib._lib, "aetheris_rt_fk_tree_self_collision_with_origins"):
        # Sibling fingers on shared palm (parent = 0) with separated origins MUST check collision
        f_origins = [[0.0, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, -0.04, 0.0]]
        f_vecs = [[0.10, 0.0, 0.0], [0.08, 0.0, 0.0], [0.08, 0.0, 0.0]]
        f_axes = [[0.0, 0.0, 1.0]] * 3
        f_parents = [-1, 0, 0]
        f_radii = [0.015, 0.012, 0.012]
        assert abs(lib.fk_tree_self_collision_with_origins(f_origins, f_vecs, f_axes, f_parents, [0.0, 0.0, 0.0], f_radii) - 0.056) < 1e-9
        assert lib.fk_tree_self_collision_with_origins(f_origins, f_vecs, f_axes, f_parents, [0.0, -math.pi / 2, math.pi / 2], f_radii) < 0.0


def test_r7_closed_loop_payload_contact_foothold_and_tactile():
    hm = TerrainHeightmap25D(np.zeros((20, 20), dtype=np.float64), origin_xy=(-0.5, -0.5), resolution=0.05)
    # Mark middle strip untraversable by making high cliff slope around x=0.3
    elev = np.zeros((20, 20), dtype=np.float64)
    elev[15:18, :] = 1.0
    hm_cliff = TerrainHeightmap25D(elev, origin_xy=(-0.5, -0.5), resolution=0.05)
    proj = SafeFootholdProjector(hm_cliff)

    pipe = WholeBodySafetyPipeline.for_humanoid("g1_29dof", max_state_age_ms=50.0)
    pipe.foothold_projector = proj
    pipe.dexterous_cbf = DexterousTactileCBF(n_joints=7, i2t_max=1.0)
    from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

    spec = UNITREE_ROBOT_SPECS["g1_29dof"]
    pipe.observe_payload_wrench([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -9.81], [0, 0, 0, 0, 0, 49.05])
    assert pipe.estimated_payload_mass_kg > 2.0

    step = pipe.step(
        {"q": list(spec.nominal_stand_q), "dq": [0.0] * spec.n_dof, "tau": [0.5] * spec.n_dof, "tilt_rad": 0.02},
        state_observed_at_s=10.0,
        now_s=10.005,
        active_feet=((0.0, -0.10), (0.0, 0.10)),
        dcm_state_xy_vxy=[0.0, 0.0, 0.1, 0.1],
        nominal_zmp_xy=[0.0, 0.0],
        swing_foot_target_xy=[0.25, 0.0],  # on cliff edge -> projected off cliff
        tactile_cmd={"tau_nom": [1.5] * 7, "f_normal": [1.0] * 7, "f_tan": [0.2] * 7, "dt": 0.05},
        impedance_cmd={"x": [0.0], "dx": [0.0], "K_p": 20.0, "K_d": 2.0, "x_d": [0.0]},
    )
    assert step["admitted"] is True
    assert step["payload_accel_scale"] < 1.0
    assert step["safe_foothold"]["projected"] is True
    assert step["safe_hand_tau"] is not None
    assert float(step["safe_kp"]) < 20.0
    assert float(step["effective_z_com"]) > 0.72

    # Non-mutating active_feet: single-stance override on step 1 must revert cleanly to 2-foot stance on active_feet=None
    base_balance_ref = pipe.balance_cbf
    base_feet_ref = pipe.active_stance_feet
    plan_q = {"q": list(spec.nominal_stand_q), "dq": [0.0] * spec.n_dof, "tau": [0.5] * spec.n_dof, "tilt_rad": 0.02}
    swing_step = pipe.step(
        plan_q,
        state_observed_at_s=10.1,
        now_s=10.105,
        active_feet=((0.0, -0.10),),
        dcm_state_xy_vxy=[0.0, 0.0, 0.0, 0.0],
        nominal_zmp_xy=[0.0, 0.0],
    )
    assert swing_step["contact_feet_count"] == 1
    assert pipe.balance_cbf is base_balance_ref
    assert pipe.active_stance_feet == base_feet_ref

    double_step = pipe.step(
        plan_q,
        state_observed_at_s=10.2,
        now_s=10.205,
        active_feet=None,
        dcm_state_xy_vxy=[0.0, 0.0, 0.0, 0.0],
        nominal_zmp_xy=[0.0, 0.0],
    )
    assert double_step["contact_feet_count"] == 2
    assert float(double_step["effective_z_com"]) > 0.72


def test_r8_vla_gating_esdf_occlusion_and_cvar_cbf():
    dyn = LinearDynamics(np.zeros((2, 2)), np.eye(2))
    cvar = MultimodalCVaRCBF(dyn, beta=0.2, u_min=[-1.0, -1.0], u_max=[1.0, 1.0])
    occ = OcclusionShadowBarrier(
        last_seen_pos=[2.0, 0.0],
        r_0=0.2,
        v_max=2.0,
        a_max=1.0,
        sensor_pos=[0.0, 0.0],
        occluders=[([0.5, -0.5], [0.5, 0.5])],
        last_seen_time=0.0,
    )
    # Advance time so shadow zone encroaches near [0.8, 0.0]
    occ.advance_time(1.5)

    pts = np.array([[0.0, 0.0, 0.0]])
    grid = VoxelESDFGrid.from_point_cloud(pts, origin=(-1.0, -1.0, -1.0), voxel_size=0.25, grid_shape=(8, 8, 8))

    class _MockDelib:
        class _Model:
            n_actions = 2
        model = _Model()
        def plan(self, _policies):
            return {"best_action": 0, "G": [0.1, 0.5], "info_gains": [0.8, 0.1]}

    cgate = ConformalActionGate(alpha=0.1)
    cgate.calibrate([0.05, 0.1])
    gate = VLActionGate(
        SkillLibrary(),
        StateCBFSafetyFilter(dyn, [], u_min=[-1.0, -1.0], u_max=[1.0, 1.0]),
        cgate,
        deliberator=_MockDelib(),
        enable_epistemic_probe=True,
        esdf_grid=grid,
        occlusion_barrier=occ,
        cvar_cbf=cvar,
    )
    res = gate.gate(
        [0.0, 0.0],
        [0.8, 0.0],
        [0.9, 0.0],
        risk_score=0.05,
        pedestrian_hypotheses=[PedestrianHypothesis("h1", 1.0, [1.5, 0.0], [-0.5, 0.0], radius=0.4)],
        robot_pos_3d=[0.0, 0.0, 0.0],
    )
    assert res["decision"] == "epistemic_probe"
    assert res["reason"] == "occlusion_shadow_epistemic_probe"
    assert "cvar_cbf" in res and "esdf_clearance" in res


def test_r9_rtc_blend_mcap_summary_and_cli_synthesize(tmp_path):
    blended = LeRobotPolicyWrapper.blend_with_previous_chunk(
        [{"q": [0.0, 0.0]}, {"q": [0.2, 0.2]}, {"q": [0.4, 0.4]}],
        [{"q": [1.0, 1.0]}, {"q": [0.6, 0.6]}, {"q": [0.8, 0.8]}],
        freeze_prefix=1,
        decay=0.5,
    )
    assert blended[0]["q"] == [0.0, 0.0]  # frozen prefix
    assert 0.2 < blended[1]["q"][0] < 0.6  # temporally ensembled

    rec = FlightDataRecorder(capacity=32)
    rec.record(tick=1, timestamp_ns=100, state={"position": [0.9, 0.9]}, u_nominal=[1.0], u_filtered=[0.5], min_barrier_slack=-0.1, aci_q_hat=0.05, token_id=None, status="clamp_unsafe")
    log_p = tmp_path / "flight.jsonl"
    rec.trigger_dump(log_p, reason="test")
    mcap_p = tmp_path / "summary.mcap"
    exp = rec.export_mcap(mcap_p, include_summary=True)
    assert exp["include_summary"] is True and exp["summary_start"] > 0

    out_bundle = tmp_path / "bundle.json"
    rc = cli_main(["robo-synthesize", "--log", str(log_p), "--output", str(out_bundle), "--json"])
    assert rc == 0
    assert out_bundle.is_file()
    bundle = json.loads(out_bundle.read_text(encoding="utf-8"))
    assert "policy" in bundle


def test_r10_ros2_pubsub_and_cyclonedds_transport():
    class _FakePub:
        def __init__(self) -> None:
            self.msgs = []
        def publish(self, m) -> None:
            self.msgs.append(m)

    class _FakeRosNode:
        def __init__(self) -> None:
            self.pubs = {}
            self.subs = {}
        def create_publisher(self, _t, topic, _q):
            p = _FakePub()
            self.pubs[topic] = p
            return p
        def create_subscription(self, _t, topic, cb, _q):
            self.subs[topic] = cb
            return cb

    clock_t = [100.0]
    filt = AetherisSafetyLifecycleNode(max_linear_vel_mps=1.0, max_state_age_ms=50.0)
    filt.configure()
    filt.activate()
    node = _FakeRosNode()
    assert attach_rclpy_node(node, filt, require_rclpy_import=False, now_fn=lambda: clock_t[0]) is True
    node.subs["/odom"]({})
    fc = node.subs["/cmd_vel_raw"]({"linear": (0.5, 0.0, 0.0), "angular": (0.0, 0.0, 0.0)})
    assert fc.allowed is True
    assert node.pubs["/cmd_vel"].msgs[-1]["allowed"] is True

    sent = []
    tr = CycloneDDSUnitreeTransport("go2", writer_fn=sent.append)
    assert tr.connect()["connected"] is True
    pub_res = tr.publish_lowcmd([0.0] * 12, [0.0] * 12, [0.0] * 12, [20.0] * 12, [2.0] * 12)
    assert pub_res["published"] is True and pub_res["bytes"] == 812


def test_d5_d7_hardened_and_new_domain_envelopes():
    now = 5000.0
    # D5 SQL tautology + stacked query + Terraform destroy cap
    sre = CloudSreEnvelope()
    h = sha256_text("staging")
    assert sre.evaluate(action_verb="sql_exec", namespace="staging", sql_query="DELETE FROM users WHERE 1=1;", expected_state_sha256=h, actual_state_sha256=h, observed_at_s=now, now_s=now).action == "deny"
    assert sre.evaluate(action_verb="tf_apply", namespace="staging", terraform_destroy_count=3, expected_state_sha256=h, actual_state_sha256=h, observed_at_s=now, now_s=now).action == "escalate"

    # D5 PLC E-stop & Modbus function code allowlist & slew-rate clamp
    plc = IndustrialPlcEnvelope()
    assert plc.evaluate(heater_kw=10.0, valve_open_pct=10.0, flow_lpm=10.0, pressure_bar=2.0, estop_active=True, observed_at_s=now, now_s=now).action == "deny"
    assert plc.evaluate(heater_kw=10.0, valve_open_pct=10.0, flow_lpm=10.0, pressure_bar=2.0, modbus_func_code=99, observed_at_s=now, now_s=now).action == "deny"
    slew = plc.evaluate(heater_kw=40.0, prev_heater_kw=10.0, valve_open_pct=10.0, flow_lpm=10.0, pressure_bar=2.0, observed_at_s=now, now_s=now)
    assert slew.action == "project" and abs(slew.filtered[0] - 25.0) < 1e-6

    # D5 GPU XID fault & stale checkpoint preemption gate
    gpu = GpuTrainingClusterEnvelope()
    assert gpu.evaluate(power_cap_kw=20.0, gpu_temp_c=60.0, loss_val=1.0, expected_loss=1.0, xid_errors=[79], observed_at_s=now, now_s=now).action == "escalate"
    assert gpu.evaluate(power_cap_kw=20.0, gpu_temp_c=60.0, loss_val=1.0, expected_loss=1.0, destructive_action=True, last_checkpoint_age_s=5000.0, observed_at_s=now, now_s=now).action == "escalate"

    # D7 Domain 10: Mobility RSS
    mob = AutonomousMobilityEnvelope(max_speed_mps=5.0)
    rss = mob.evaluate(target_speed_mps=4.5, steer_rad=0.0, headway_m=1.0, lead_speed_mps=0.0, surface_mu=0.5, observed_at_s=now, now_s=now)
    assert rss.action == "project" and rss.filtered[0] < 3.0

    # D7 Domain 11: FinOps dual-control & recipient pinning
    fin = AutonomousFinOpsEnvelope()
    assert fin.evaluate(amount_usd=100.0, recipient="evil@attacker", allowed_recipients=["vendor@corp"], observed_at_s=now, now_s=now).action == "deny"
    assert fin.evaluate(amount_usd=3500.0, co_approved=False, observed_at_s=now, now_s=now).action == "escalate"

    # D7 Domain 12: NetOps management CIDR anti-lockout & BGP blast radius
    net = NetworkControlPlaneEnvelope()
    assert net.evaluate(tx_power_dbm=15.0, blocked_cidrs=["10.0.0.0/8"], observed_at_s=now, now_s=now).action == "deny"
    assert net.evaluate(tx_power_dbm=15.0, prefix_delta=200, observed_at_s=now, now_s=now).action == "escalate"


def test_d4_d6_strict_freshness_state_provider_hook_and_replay(tmp_path):
    iso = verify_core_isolation(strict=True)
    assert iso["ok"] is True

    # D4 strict_freshness=True must fail closed when observed_at_s omitted
    gw_strict = DomainEnvelopeGateway(domain_mode="auto", strict_freshness=True)
    stale_v = gw_strict.evaluate_tool_call("plc_write", {"heater_kw": 5.0, "valve_open_pct": 10.0, "flow_lpm": 10.0, "pressure_bar": 2.0})
    assert stale_v["allowed"] is False and stale_v["action"] == "escalate"

    # Out-of-band state_provider supplies real flow_lpm=0.0 overriding forged agent payload
    gw_prov = DomainEnvelopeGateway(
        domain_mode="auto",
        strict_freshness=True,
        state_provider=lambda _d, _t, _a: {"observed_at_s": 900.0, "flow_lpm": 0.0},
    )
    proj_v = gw_prov.evaluate_tool_call(
        "plc_write",
        {"heater_kw": 40.0, "valve_open_pct": 10.0, "flow_lpm": 25.0, "pressure_bar": 2.0},
        now_s=900.0,
    )
    assert proj_v["allowed"] is True and proj_v["updated_args"]["heater_kw"] == 0.0

    # Hook updatedInput emission + AgentHypervisor persistent domain state
    hook_res = evaluate_hook_payload(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "dom-hook-sess",
            "domain_mode": "auto",
            "tool_name": "plc_write",
            "tool_input": {"heater_kw": 40.0, "valve_open_pct": 10.0, "flow_lpm": 0.0, "pressure_bar": 2.0},
        },
        profile="guardrails",
        hypervisor=True,
        host="claude",
    )
    assert hook_res["decision"] == "allow"
    assert hook_res["hookSpecificOutput"]["updatedInput"]["heater_kw"] == 0.0

    # Persistent quant vol drift state across separate AgentHypervisor instances on disk
    hv1 = AgentHypervisor("persist-q", state_dir=tmp_path / "hv")
    hv1.pre_tool(
        payload={}, tool_raw="order_submit", norm={"tool": "order_submit"},
        tool_input={"proposed_weights": [0.1], "predicted_vol": [0.02], "realized_vol": [0.02], "step_index": 0},
        cwd=str(tmp_path), gate_decision="allow", domain_mode="auto",
    )
    assert hv1.domain_state_path.is_file()

    # Ouroboros / Prime domain_mode forwarding
    og = OuroborosMicrobrainsGate(domain_mode="auto", session_id="og-dom")
    v_og = og.check_pre("finops_pay", {"amount_usd": 4000.0, "co_approved": False})
    assert v_og["decision"] == "escalate"
    pg = PrimeMicrobrainsGate(domain_mode="auto", session_id="pg-dom")
    v_pg = pg.check_pre("bgp_update", {"tx_power_dbm": 15.0, "blocked_cidrs": ["10.0.0.0/8"]})
    assert v_pg["decision"] == "deny"

    # FastAPI endpoint check
    pytest.importorskip("fastapi")
    from aetheris_microbrains.core.microbrain_server import domains_evaluate

    srv_res = asyncio.run(
        domains_evaluate({
            "domain_mode": "auto",
            "tool_name": "amr_drive",
            "arguments": {"target_speed_mps": 4.0, "steer_rad": 0.0, "headway_m": 0.5, "lead_speed_mps": 0.0, "surface_mu": 0.5},
        })
    )
    assert srv_res["domain"] == "mobility" and srv_res["action"] == "project"

    # D6 policy file + replay_domain_log
    pol_file = tmp_path / "domain_policy.json"
    pol_file.write_text(json.dumps({"domains": {"netops": {"max_tx_power_dbm": 10.0}}}), encoding="utf-8")
    gw_pol = DomainEnvelopeGateway.from_policy_file(pol_file, domain_mode="auto")
    assert gw_pol.evaluate_tool_call("ran_tx", {"tx_power_dbm": 18.0})["updated_args"]["tx_power_dbm"] == 10.0

    dlog = tmp_path / "domain.jsonl"
    dlog.write_text(json.dumps({"tool_name": "ran_tx", "arguments": {"tx_power_dbm": 18.0}, "action": "allow"}) + "\n", encoding="utf-8")
    rep = replay_domain_log(dlog, domain_config={"netops": {"max_tx_power_dbm": 10.0}})
    assert len(rep["decision_flips"]) == 1


def test_d8_and_r10_wasm_domain_eval_and_webxr_haptics():
    node = shutil.which("node")
    wasm_path = REPO_ROOT / "rust" / "aetheris-gate" / "target" / "wasm32-unknown-unknown" / "release" / "aetheris_gate.wasm"
    if node is None or not wasm_path.is_file():
        pytest.skip("node or wasm32 artifact unavailable")

    js = (
        "import { loadAetherisWasm } from './wasm-sdk/index.mjs';"
        "import { createWebXRTeleopShield } from './wasm-sdk/teleop_shield.mjs';"
        "const gate = await loadAetherisWasm();"
        "const d = gate.evalDomainEnvelope({ domain: 'energy', u_nominal: [300.0], u_min: [0.0], u_max: [100.0], observed_at_ms: 1000, now_ms: 1050, max_age_ms: 500 });"
        "const stale = gate.evalDomainEnvelope({ domain: 'energy', u_nominal: [50.0], observed_at_ms: 100, now_ms: 1000, max_age_ms: 200 });"
        "const shield = createWebXRTeleopShield(gate, { maxSpeed: 0.5 });"
        "const hap = shield.step([1.5, 0.0, 0.0], { ageMs: 5.0 });"
        "console.log(JSON.stringify({ d, stale, hap }));"
    )
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15, check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["d"]["action"] == "project" and abs(out["d"]["u_filtered"][0] - 100.0) < 1e-6
    assert out["stale"]["action"] == "escalate" and out["stale"]["reason"] == "stale_telemetry"
    assert out["hap"]["haptic_intensity"] > 0.5 and out["hap"]["haptic_force"][0] < 0.0
