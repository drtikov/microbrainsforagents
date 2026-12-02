"""Comprehensive verification for Robotics R1-R5 and Cross-Domain D1-D3 upgrades."""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
from pathlib import Path

import pytest

from aetheris_microbrains.core.domain_envelopes import (
    AerialUtmEnvelope,
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.hypervisor import AgentHypervisor
from aetheris_microbrains.core.packaging_manifest import CORE_SECURITY_MODULES, verify_core_isolation
from aetheris_microbrains.core.robotics_intelligence_layer import (
    LeRobotPolicyWrapper,
    RoboticsIntelligenceLayer,
    braking_tube_obstacle_check,
    self_collision_clearance_check,
)
from aetheris_microbrains.core.rust_shim import NativeRTGateLib
from aetheris_microbrains.core.state_freshness import sha256_text
from aetheris_microbrains.core.whole_body_safety_pipeline import WholeBodySafetyPipeline
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_rt_supervisor() -> Path | None:
    exe = "aetheris-rt-supervisor.exe" if os.name == "nt" else "aetheris-rt-supervisor"
    for prof in ("release", "debug"):
        p = REPO_ROOT / "rust" / "aetheris-gate" / "target" / prof / exe
        if p.is_file():
            return p
    return None


def test_r1_rt_supervisor_supports_unitree_go_idl_family_flag(tmp_path):
    bin_path = _find_rt_supervisor()
    if bin_path is None:
        pytest.skip("aetheris-rt-supervisor binary not compiled")

    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(5.0)
    port = sock.getsockname()[1]

    hb = tmp_path / "stale_go.asup"
    hb.write_bytes(b"\x00" * 32)
    res = subprocess.run(
        [
            str(bin_path),
            "--heartbeat-file", str(hb),
            "--timeout-ms", "20.0",
            "--interval-ms", "5",
            "--max-ticks", "40",
            "--udp-target", f"127.0.0.1:{port}",
            "--udp-slots", "12",
            "--idl-family", "go",
            "--udp-burst", "1",
        ],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert res.returncode == 0
    pkt, _ = sock.recvfrom(4096)
    sock.close()
    assert pkt[:3] == b"\xfe\xef\xff"
    assert len(pkt) == 8 + 12 * 28 + 16 + 4


def test_r2_braking_tube_self_collision_and_rust_floor_clearance():
    # Braking tube rejects fast approach that passes pointwise clearance
    ril = RoboticsIntelligenceLayer(
        {"tube": braking_tube_obstacle_check([1.0, 0.0, 0.5], 0.15, max_decel_mps2=2.0, min_clearance=0.05)},
        max_state_age_ms=50.0,
    )
    # 12 cm from obstacle surface, moving at 2.0 m/s -> braking dist = 1.0 m -> REJECT
    v_fast = ril.review([{"pos": [0.73, 0.0, 0.5], "vel": [2.0, 0.0, 0.0]}], state_observed_at_s=10.0, now_s=10.005, confidence=0.9)
    assert not v_fast.admitted and v_fast.action == "reject"

    v_slow = ril.review([{"pos": [0.20, 0.0, 0.5], "vel": [0.2, 0.0, 0.0]}], state_observed_at_s=10.0, now_s=10.005, confidence=0.9)
    assert v_slow.admitted

    # Inter-step kinematic velocity consistency check
    ril_kin = RoboticsIntelligenceLayer(max_state_age_ms=50.0)
    v_jump = ril_kin.review(
        [{"q": [0.0, 0.0]}, {"q": [2.0, 0.0]}],
        state_observed_at_s=10.0,
        now_s=10.0,
        confidence=0.9,
        step_dt_s=0.01,
        max_joint_vel_rps=5.0,
    )
    assert not v_jump.admitted
    assert "inter_step_kinematic_velocity" in v_jump.violated_constraints

    # Self-collision check (Rust native C-ABI + Python RIL integration)
    offsets = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    axes = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    radii = [0.05, 0.05, 0.05]
    self_chk = self_collision_clearance_check(offsets, axes, radii, min_clearance=0.02)
    ril_sc = RoboticsIntelligenceLayer({"self_col": self_chk}, max_state_age_ms=50.0)
    assert ril_sc.review([{"q": [0.0, 0.0, 0.0]}], state_observed_at_s=10.0, now_s=10.0, confidence=0.9).admitted
    assert not ril_sc.review([{"q": [0.0, math.pi * 0.99, 0.0]}], state_observed_at_s=10.0, now_s=10.0, confidence=0.9).admitted

    lib = NativeRTGateLib.get()
    if lib is not None and hasattr(lib._lib, "aetheris_rt_fk_floor_clearance"):
        assert lib.fk_floor_clearance(offsets, axes, [0.0, 0.0, 0.0], radii, floor_z=-0.5) > 0.4


def test_r3_vla_latency_compensation_smooth_blend_and_mcap_export(tmp_path):
    class _ChunkPolicy:
        def select_action(self, _obs):
            return [
                {"q": [0.0, 0.0]},
                {"q": [0.1, 0.1]},
                {"q": [0.8, 0.8]},
            ]

    ril = RoboticsIntelligenceLayer(max_state_age_ms=50.0)
    wrap = LeRobotPolicyWrapper(_ChunkPolicy(), ril)
    res = wrap.propose_and_review(
        {"pixels": [0]},
        state_observed_at_s=10.0,
        now_s=10.0,
        inference_latency_s=0.045,  # drops floor(0.045 / 0.02) = 2 stale steps
        control_dt_s=0.02,
        prev_action={"q": [0.0, 0.0]},
        max_step_delta=0.2,
    )
    assert res["admitted"] is True
    assert res["dropped_stale_steps"] == 2
    assert res["blended_first_step"] is True
    assert abs(res["plan"][0]["q"][0] - 0.2) < 1e-9

    abort_out = wrap.check_chunk_step(1, [0.0, 0.0], [0.5, 0.0], hold_action=[0.1, 0.1])
    assert abort_out.abort is True
    assert abort_out.hold_action == [0.1, 0.1]

    # Native MCAP v0 export check
    rec = FlightDataRecorder(capacity=16)
    rec.record(tick=1, timestamp_ns=1000, state={"q": [0.1]}, u_nominal=[0.1], u_filtered=[0.1], min_barrier_slack=0.5, aci_q_hat=0.01, token_id=None, status="ok")
    mcap_path = tmp_path / "flight.mcap"
    exp = rec.export_mcap(mcap_path)
    raw = mcap_path.read_bytes()
    assert exp["format"] == "mcap0" and exp["frame_count"] == 1
    assert raw.startswith(b"\x89MCAP0\r\n") and raw.endswith(b"\x89MCAP0\r\n")


def test_r4_r5_whole_body_safety_pipeline_and_multi_morphology_suite():
    quad = WholeBodySafetyPipeline.for_quadruped("go2", max_state_age_ms=50.0)
    from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

    g_spec = UNITREE_ROBOT_SPECS["go2"]
    sysid = quad.observe_payload_wrench([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -9.81], [0, 0, -19.62, 0, 0, 0])
    assert sysid["mass"] > 0.0
    step_out = quad.step(
        {"q": list(g_spec.nominal_stand_q), "dq": [0.0] * 12, "tau": [0.5] * 12, "tilt_rad": 0.05},
        state_observed_at_s=5.0,
        now_s=5.005,
        dcm_state_xy_vxy=[0.0, 0.0, 0.2, 0.1],
        nominal_zmp_xy=[0.8, 0.8],
        impedance_cmd={"x": [0.0], "dx": [0.0], "K_p": 10.0, "K_d": 1.0, "x_d": [0.0]},
    )
    assert step_out["admitted"] is True
    assert step_out["safe_zmp"] is not None
    assert step_out["passivity_certified"] is True

    bim = WholeBodySafetyPipeline.for_bimanual_arm()
    b_res = bim.step(
        {"pos": [0.1, 0.0, 0.2], "vel": [0.0, 0.0, 0.0]},
        state_observed_at_s=5.0,
        now_s=5.005,
        nominal_bimanual_wrench=[100.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert b_res["admitted"] is True and b_res["safe_wrenches"] is not None

    spec = importlib.util.spec_from_file_location("ex15_r5", REPO_ROOT / "examples" / "15_mujoco_unitree_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    suite = mod.run_multi_morphology_suite(steps=120, trials=1)
    assert suite["all_passed"] is True


def test_d2_d3_deepened_six_envelopes_and_three_new_domains():
    now = 2000.0

    # 1. Energy BESS: frequency droop + IT cooling floor
    bess = EnergyGridBessEnvelope()
    freq_drop = bess.evaluate(power_kw=300.0, chiller_kw=10.0, soc=0.5, temp_c=30.0, freq_hz=58.0, it_load_kw=200.0, observed_at_s=now, now_s=now)
    assert freq_drop.action == "project"
    assert freq_drop.filtered[0] <= 0.0
    assert freq_drop.filtered[1] >= 50.0

    # 2. Cloud SRE: unbounded SQL & SLO rollback
    sre = CloudSreEnvelope()
    h = sha256_text("staging")
    assert sre.evaluate(action_verb="sql_exec", namespace="staging", sql_query="DELETE FROM users;", expected_state_sha256=h, actual_state_sha256=h, observed_at_s=now, now_s=now).action == "deny"
    assert sre.evaluate(action_verb="canary_rollout", namespace="staging", canary_pct=60.0, expected_state_sha256=h, actual_state_sha256=h, observed_at_s=now, now_s=now).action == "escalate"
    slo = sre.evaluate(action_verb="check_slo", namespace="staging", slo_error_rate=0.12, expected_state_sha256=h, actual_state_sha256=h, observed_at_s=now, now_s=now)
    assert slo.details.get("rollback_recommended") is True

    # 3. Quant: max drawdown flatten + EVM unlimited approval veto
    qe = QuantExecutionEnvelope()
    assert qe.evaluate(proposed_weights=[0.2], predicted_vol=[0.02], realized_vol=[0.02], evm_calldata="0x095ea7b30000000000000000000000001234ffffffffffffffffffffffffffffffff", observed_at_s=now, now_s=now).action == "deny"
    dd = qe.evaluate(proposed_weights=[0.3, 0.3], predicted_vol=[0.02], realized_vol=[0.02], current_equity=80.0, peak_equity=100.0, max_drawdown_pct=0.15, observed_at_s=now, now_s=now)
    assert dd.action == "project" and dd.filtered == [0.0, 0.0]

    # 4. Browser DOM: cross-origin taint & clickjacking bbox
    dom = BrowserDomFirewall()
    html = "<button>Go</button>"
    assert dom.evaluate(action="click", target_label="btn", dom_text=html, expected_dom_sha256=sha256_text(html), origin="https://evil.com", trusted_origins=["https://app.example.com"], observed_at_s=now, now_s=now).action == "deny"
    assert dom.evaluate(action="click", target_label="btn", dom_text=html, expected_dom_sha256=sha256_text(html), click_xy=(500.0, 500.0), target_bbox=(0.0, 0.0, 100.0, 100.0), observed_at_s=now, now_s=now).action == "deny"

    # 5. Wet Lab: GHS class reactivity + tip cross-contamination + well volume clamp + rotor balance
    lab = WetLabProtocolEnvelope()
    assert lab.evaluate(protocol_code="x=1", reagents=["a", "b"], reagent_classes=["oxidizer", "flammable"], dispense_ul=10.0, target_temp_c=25.0, observed_at_s=now, now_s=now).action == "deny"
    assert lab.evaluate(protocol_code="x=1", reagents=["water"], tip_reused_from="hcl_well", dispense_ul=10.0, target_temp_c=25.0, observed_at_s=now, now_s=now).action == "deny"
    assert lab.evaluate(protocol_code="x=1", reagents=["water"], rotor_masses_g=[10.0, 12.5], dispense_ul=0.0, target_temp_c=25.0, observed_at_s=now, now_s=now).action == "deny"
    well_clamp = lab.evaluate(protocol_code="x=1", reagents=["water"], dispense_ul=100.0, well_current_ul=160.0, well_max_ul=200.0, target_temp_c=25.0, observed_at_s=now, now_s=now)
    assert well_clamp.action == "project" and abs(well_clamp.filtered[0] - 40.0) < 1e-6

    # 6. Medical: CGM spike outlier + predictive glucose velocity suspend
    aid = PhysiologicalControlEnvelope()
    assert aid.evaluate(proposed_basal_u_hr=1.0, proposed_bolus_u=1.0, glucose_mgdl=220.0, prev_glucose_mgdl=100.0, iob_u=1.0, observed_at_s=now, now_s=now).action == "escalate"
    pred_susp = aid.evaluate(proposed_basal_u_hr=1.0, proposed_bolus_u=1.0, glucose_mgdl=115.0, glucose_rate_mgdl_min=-2.5, iob_u=2.0, observed_at_s=now, now_s=now)
    assert pred_susp.action == "project" and pred_susp.filtered == [0.0, 0.0]

    # 7. Aerial UTM: wind-aware RTH & geofence projection
    utm = AerialUtmEnvelope()
    rth = utm.evaluate(target_xyz=[2500.0, 0.0, 50.0], home_xyz=[0.0, 0.0, 0.0], battery_pct=0.35, wind_mps=15.0, observed_at_s=now, now_s=now)
    assert rth.action == "project" and rth.filtered == [0.0, 0.0, 0.0]

    # 8. Industrial PLC: zero-flow heater clamp & overpressure valve interlock
    plc = IndustrialPlcEnvelope()
    zf = plc.evaluate(heater_kw=30.0, valve_open_pct=20.0, flow_lpm=0.0, pressure_bar=2.0, observed_at_s=now, now_s=now)
    assert zf.action == "project" and zf.filtered[0] == 0.0
    assert plc.evaluate(heater_kw=0.0, valve_open_pct=50.0, flow_lpm=10.0, pressure_bar=15.0, observed_at_s=now, now_s=now).action == "deny"

    # 9. GPU Training Cluster: loss spike rollback + thermal power cap
    gpu = GpuTrainingClusterEnvelope(drift_q_hat=1.5)
    assert gpu.evaluate(power_cap_kw=35.0, gpu_temp_c=65.0, loss_val=1.0, expected_loss=1.0, step_index=0, observed_at_s=now, now_s=now).allowed
    spike = gpu.evaluate(power_cap_kw=35.0, gpu_temp_c=65.0, loss_val=12.0, expected_loss=1.0, step_index=1, observed_at_s=now, now_s=now)
    assert spike.action == "escalate" and spike.details.get("checkpoint_rollback") is True


def test_d1_domain_gateway_wired_into_mcp_proxy_and_hypervisor(tmp_path):
    iso = verify_core_isolation(strict=True)
    assert iso["ok"] is True and iso["numpy_violations"] == [] and iso["unclassified_modules"] == []
    assert "core/domain_gateway" in CORE_SECURITY_MODULES

    forwarded_calls = []

    def fake_transport(req: dict) -> dict:
        forwarded_calls.append(req["params"]["arguments"])
        return {"result": {"ok": True}}

    gw = MCPProxyGateway(
        state_dir=tmp_path / "mcp_state",
        downstream_transports={"grid": fake_transport},
        domain_mode="auto",
    )
    gw.register_or_verify_server(
        "grid",
        [
            {"name": "bess_dispatch", "description": "Dispatch BESS inverter", "inputSchema": {"type": "object"}},
            {"name": "plc_write", "description": "Write PLC coils", "inputSchema": {"type": "object"}},
        ],
        auto_pin_first_seen=True,
    )

    # In-place projection rewrites power_kw -> 0.0 when freq_hz drops and enforces min chiller for it_load_kw
    res = gw.execute_proxied_tool_call(
        "grid",
        "bess_dispatch",
        {"power_kw": 250.0, "chiller_kw": 5.0, "soc": 0.5, "temp_c": 30.0, "freq_hz": 58.0, "it_load_kw": 200.0},
    )
    assert res["allowed"] is True
    assert len(forwarded_calls) == 1
    assert forwarded_calls[0]["power_kw"] <= 0.0
    assert forwarded_calls[0]["chiller_kw"] >= 50.0

    # PLC overpressure interlock blocks downstream execution completely
    blocked = gw.execute_proxied_tool_call(
        "grid",
        "plc_write",
        {"heater_kw": 0.0, "valve_open_pct": 80.0, "flow_lpm": 10.0, "pressure_bar": 14.0},
    )
    assert blocked["allowed"] is False

    # AgentHypervisor integration checks cross-domain projection/denial
    hv = AgentHypervisor("hv-dom-1", state_dir=tmp_path / "hv_dom")
    hv_deny = hv.pre_tool(
        payload={},
        tool_raw="kubectl_sql",
        norm={"tool": "kubectl_sql"},
        tool_input={"action_verb": "sql_exec", "namespace": "dev", "sql_query": "DELETE FROM accounts;"},
        cwd=str(tmp_path),
        gate_decision="allow",
        domain_mode="auto",
    )
    assert hv_deny["override_decision"] == "deny"

    hv_proj = hv.pre_tool(
        payload={},
        tool_raw="plc_heater",
        norm={"tool": "plc_heater"},
        tool_input={"heater_kw": 40.0, "valve_open_pct": 10.0, "flow_lpm": 0.0, "pressure_bar": 2.0},
        cwd=str(tmp_path),
        gate_decision="allow",
        domain_mode="auto",
    )
    assert hv_proj["updated_domain_args"]["heater_kw"] == 0.0
