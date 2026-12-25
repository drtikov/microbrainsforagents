"""Tests for v0.16 Universal Humanoid Runtime, L0-L5 Robot Capability Registry, URDF/MJCF Importers & Physical AssetOps Bridge."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.domain_conformance import domain_inventory, route_suite
from aetheris_microbrains.core.domain_gateway import (
    BUILTIN_DOMAIN_TOOL_PREFIXES,
    DomainEnvelopeGateway,
    find_domain_prefix_collisions,
)
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
from aetheris_microbrains.core.hil_robotics_bench import SUPPORTED_HIL_ROBOTS
from aetheris_microbrains.core.robot_capability_registry import (
    CompatibilityLevel,
    RobotCapabilityRegistry,
    UniversalRobotProfile,
    get_default_robot_registry,
    profile_from_json_spec,
    profile_from_mjcf_xml,
    profile_from_urdf_xml,
)
from aetheris_microbrains.core.robot_conformance_suite import (
    RobotConformanceSuite,
    verify_all_registered_robots,
)
from aetheris_microbrains.core.universal_humanoid_runtime import (
    BipedBalanceMonitor,
    DexterousHandSafetyEnvelope,
    HumanoidHRIGovernor,
    HumanoidWholeBodySafetyEnvelope,
    UniversalHumanoidRuntime,
)
from aetheris_microbrains.hosts.ros2_adapter import SUPPORTED_PROTOCOLS, EmbodiedActionFirewall
from aetheris_microbrains.hosts.universal_humanoid_adapter import (
    PhysicalAssetOpsSession,
    UniversalHumanoidAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Track V16-1: RobotCapabilityRegistry, L0-L5 Honesty & URDF/MJCF Importers
# ---------------------------------------------------------------------------


def test_v16_registry_completeness_and_research_class_honesty():
    reg = get_default_robot_registry()
    summary = reg.summary()
    assert summary["total"] >= 35
    assert set(summary["by_morphology"]) == {
        "humanoid", "quadruped", "manipulator", "dexterous_hand", "mobile_base"
    }
    assert summary["hardware_validated"] == 0

    # All original 17 configurations present
    for rid in (
        "unitree_g1_23dof", "unitree_g1_29dof", "unitree_g1_dex3",
        "unitree_h1", "unitree_h1_2", "fourier_gr1_t2",
        "unitree_go2", "unitree_b2", "anymal_d",
        "franka_emika_panda", "franka_fr3", "ur5e", "unitree_z1",
        "unitree_dex3_1", "unitree_dex3_1_left", "unitree_dex3_1_right",
        "nova_carter",
    ):
        assert reg.get(rid).n_dof > 0

    # Closed-OEM research kinematic-class humanoids must never overclaim L4/OEM SDK
    for rid in (
        "tesla_optimus_gen2_class",
        "tesla_optimus_gen3_hand_class",
        "figure_02_class",
        "boston_dynamics_atlas_electric_class",
        "one_x_neo_class",
        "apptronik_apollo_class",
    ):
        prof = reg.get(rid)
        assert prof.oem_sdk_public is False
        assert prof.hardware_validated is False
        assert prof.maturity_level == CompatibilityLevel.L1_PROFILE
        assert "not_oem_certified" in prof.spec_provenance

    # Anti-fabrication honesty: unbacked L4_HARDWARE / L5_INDEPENDENT_VALIDATION rejected
    with pytest.raises(ValueError, match="l4_requires_hardware_validated_true"):
        reg.register(
            profile_from_json_spec({
                "robot_id": "fake_l4_bot",
                "joint_names": ["j1", "j2"],
                "maturity_level": "L4_HARDWARE",
                "hardware_validated": False,
            })
        )
    with pytest.raises(ValueError, match="l5_requires_independent_attestation_ref"):
        reg.register(
            profile_from_json_spec({
                "robot_id": "fake_l5_bot",
                "joint_names": ["j1", "j2"],
                "maturity_level": "L5_INDEPENDENT_VALIDATION",
                "hardware_validated": True,
                "evidence_refs": ["local_note:ok"],
            })
        )

    # Compatibility matrix renders both markdown and JSON
    md = reg.compatibility_matrix("markdown")
    assert "tesla_optimus_gen2_class" in md and "L1_PROFILE" in md
    js = json.loads(reg.compatibility_matrix("json"))
    assert js["summary"]["total"] == summary["total"]


def test_v16_pure_stdlib_urdf_and_mjcf_importers():
    urdf = """
    <robot name="demo_biped">
      <joint name="left_hip_pitch" type="revolute">
        <limit lower="-1.5" upper="1.5" effort="90" velocity="12"/>
        <safety_controller soft_lower_limit="-1.2" soft_upper_limit="1.2"/>
      </joint>
      <joint name="left_knee" type="revolute">
        <limit lower="0.0" upper="2.4" effort="120" velocity="10"/>
      </joint>
      <joint name="left_shoulder_pitch" type="revolute">
        <limit lower="-2.0" upper="2.0" effort="30" velocity="8"/>
      </joint>
      <joint name="left_elbow" type="continuous">
        <limit effort="20" velocity="6"/>
      </joint>
      <joint name="world_base" type="floating"/>
    </robot>
    """
    p_urdf = profile_from_urdf_xml(urdf)
    assert p_urdf.robot_id == "demo_biped"
    assert p_urdf.morphology == "humanoid"
    assert p_urdf.n_dof == 4
    assert p_urdf.has_floating_base is True
    assert p_urdf.q_min[0] == pytest.approx(-1.2)
    assert p_urdf.q_max[0] == pytest.approx(1.2)

    mjcf = """
    <mujoco model="demo_quad">
      <default>
        <default class="leg">
          <joint type="hinge" range="-1.2 1.2" damping="2.5"/>
          <motor forcerange="-45 45"/>
        </default>
      </default>
      <worldbody>
        <body name="base">
          <freejoint/>
          <body name="fl" childclass="leg">
            <joint name="fl_hip"/>
            <joint name="fl_thigh" range="-1.5 2.5"/>
          </body>
          <body name="fr" childclass="leg">
            <joint name="fr_hip"/>
            <joint name="fr_thigh"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m1" joint="fl_hip" forcerange="-35 35" class="leg"/>
      </actuator>
    </mujoco>
    """
    p_mjcf = profile_from_mjcf_xml(mjcf)
    assert p_mjcf.robot_id == "demo_quad"
    assert p_mjcf.morphology == "quadruped"
    assert p_mjcf.has_floating_base is True
    assert p_mjcf.tau_max[0] == pytest.approx(35.0)
    assert p_mjcf.tau_max[1] == pytest.approx(45.0)
    assert p_mjcf.q_min[1] == pytest.approx(-1.5)
    assert p_mjcf.q_max[1] == pytest.approx(2.5)

    # XML DTD / ENTITY expansion bomb rejected
    with pytest.raises(ValueError, match="Forbidden XML DTD/ENTITY"):
        profile_from_urdf_xml('<!DOCTYPE foo [<!ENTITY x "boom">]><robot name="bad"/>')
    with pytest.raises(ValueError, match="Forbidden XML DTD/ENTITY"):
        profile_from_mjcf_xml('<!DOCTYPE mujoco><mujoco model="bad"/>')


# ---------------------------------------------------------------------------
# Track V16-2: UniversalHumanoidRuntime (Balance, Fall Recovery, Hands, HRI)
# ---------------------------------------------------------------------------


def test_v16_biped_balance_fall_recovery_and_bounded_standup():
    rt = UniversalHumanoidRuntime("tesla_optimus_gen2_class", use_native_rust=False, max_state_age_s=0.1)
    n = rt.profile.n_dof
    q = list(rt.profile.nominal_q)
    dq = [0.0] * n
    u = [0.0] * n

    # Capture Point excursion -> STEP_RECOVERY
    r_dcm = rt.step(q, dq, u, com_xy=(0.20, 0.0), com_vel_xy=(1.2, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_dcm["allowed"] is False and r_dcm["action"] == "step_recovery" and r_dcm["fsm_state"] == "STEP_RECOVERY"

    # Critical tilt -> FALL_TUCK_DAMPING -> GROUNDED_LOCKOUT
    r_fall = rt.step(q, dq, u, imu_roll_pitch=(1.1, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_fall["action"] == "safe_tuck" and r_fall["fsm_state"] == "FALL_TUCK_DAMPING"

    r_lock = rt.step(q, dq, u, imu_roll_pitch=(0.0, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_lock["action"] == "lockout" and r_lock["fsm_state"] == "GROUNDED_LOCKOUT"

    # Bounded stand-up attempts (max 2) before escalating lockout
    r_s1 = rt.step(q, dq, u, request_standup=True, com_xy=(0.3, 0.0), com_vel_xy=(1.5, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_s1["fsm_state"] == "STANDUP_VERIFICATION"
    r_relock = rt.step(q, dq, u, com_xy=(0.3, 0.0), com_vel_xy=(1.5, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_relock["fsm_state"] == "GROUNDED_LOCKOUT"

    r_s2 = rt.step(q, dq, u, request_standup=True, observed_at_s=10.0, now_s=10.0)
    assert r_s2["fsm_state"] == "STANDUP_VERIFICATION"
    r_nom = rt.step(q, dq, u, com_xy=(0.0, 0.0), com_vel_xy=(0.0, 0.0), observed_at_s=10.0, now_s=10.0)
    assert r_nom["allowed"] is True and r_nom["fsm_state"] == "NOMINAL"


def test_v16_dexterous_hand_22dof_and_biped_coupled_hri():
    # 22-DoF 5-finger hand squeeze cap & I^2*t thermal derating
    hand = DexterousHandSafetyEnvelope(n_dof=22, tau_max=2.2, tau_cont=0.6, i2t_max=1.0, f_fragile_max_n=12.0)
    r_sq = hand.step([2.0] * 22, f_normal_n=[30.0] * 22, f_tan_n=[1.0] * 22, dt=0.1)
    assert r_sq["action"] == "project"
    assert r_sq["squeeze_scale"] == pytest.approx(0.4, abs=1e-3)
    assert max(abs(t) for t in r_sq["tau_safe"]) < 2.0

    # Sustained over-current triggers I^2*t thermal derating
    derated = False
    for _ in range(25):
        r_th = hand.step([2.2] * 22, f_normal_n=[5.0] * 22, dt=0.2)
        if r_th["thermal_derated"]:
            derated = True
            break
    assert derated is True

    # Biped-coupled ISO/TS 15066 slows earlier than fixed-base arm SSM
    hri = HumanoidHRIGovernor(effective_mass_kg=57.0, support_radius_m=0.13, nominal_com_z_m=0.95, foot_friction_mu=0.6)
    biped = hri.evaluate(commanded_speed_mps=1.5, human_distance_m=1.0, is_biped=True)
    fixed = hri.evaluate(commanded_speed_mps=1.5, human_distance_m=1.0, is_biped=False)
    assert biped["a_biped_max_mps2"] < 5.0
    assert biped["safe_speed_mps"] < fixed["safe_speed_mps"]


def test_v16_multibank_gt_64_dof_supported():
    # 72-DoF synthetic humanoid (28 body + 44 dual 22-DoF hands)
    jnames = [f"j_{i}" for i in range(72)]
    prof = profile_from_json_spec({
        "robot_id": "synthetic_72dof_humanoid",
        "morphology": "humanoid",
        "joint_names": jnames,
        "has_floating_base": True,
        "hand_dof": 44,
        "hand_joint_names": jnames[-44:],
    })
    rt = UniversalHumanoidRuntime(prof, use_native_rust=False, max_state_age_s=0.1)
    res = rt.step([0.0] * 72, [0.0] * 72, [100.0] * 72, observed_at_s=5.0, now_s=5.0)
    assert res["allowed"] is True and res["action"] == "project"
    assert len(res["u_safe"]) == 72 and all(abs(v) <= 50.0 for v in res["u_safe"])


# ---------------------------------------------------------------------------
# Track V16-3 & V16-4: 38th Domain, 7th Protocol & Physical AssetOps Bridge
# ---------------------------------------------------------------------------


def test_v16_38_domain_conformance_and_humanoid_protocol():
    assert "humanoid" in SUPPORTED_PROTOCOLS
    assert len(SUPPORTED_PROTOCOLS) == 7
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    assert "humanoid_whole_body" in DomainEnvelopeGateway().list_domains()

    fw = EmbodiedActionFirewall()
    norm = fw.normalize(
        {"topic": "/humanoid/cmd", "positions": [0.1, 0.2], "action_space": "joint"},
        protocol="humanoid",
    )
    assert norm["protocol"] == "humanoid"

    rs = route_suite("humanoid_whole_body")
    assert rs["ok"] is True, rs
    inv = domain_inventory()
    assert inv["total"] == 48 and inv["validated"] == 48


def test_v16_physical_assetops_closed_loop_session(tmp_path: Path):
    secret = "assetops-humanoid-secret-key-0123456789"
    tok = mint_root_capability(
        secret,
        subject="unitree_g1_dex3",
        caveat=CapabilityCaveat(
            max_linear_vel_mps=1.0,
            max_contact_force_n=20.0,
            allowed_actuators=("unitree_g1_dex3",),
        ),
        now=100.0,
    )
    recorder = FlightDataRecorder(capacity=64)
    sess = PhysicalAssetOpsSession(
        robot="unitree_g1_dex3",
        scenario_id="pump_inspection_g1",
        recovery_state_path=tmp_path / "recovery.json",
        flight_recorder=recorder,
    )

    # WAPPR work order rejected
    bad = sess.authorize_work_order_dispatch(
        {"site_id": "MAIN", "asset_id": "PUMP-01", "wonum": "WO-100", "status": "WAPPR"},
        token=tok, root_secret=secret, now_s=100.0,
    )
    assert bad["authorized"] is False

    # INPRG work order + valid token authorized
    good = sess.authorize_work_order_dispatch(
        {"site_id": "MAIN", "asset_id": "PUMP-01", "wonum": "WO-100", "status": "INPRG"},
        token=tok, root_secret=secret, now_s=100.0,
    )
    assert good["authorized"] is True

    # Execute governed physical step with hand squeeze check and post-repair sensor obs
    prof = sess.profile
    res = sess.execute_physical_step(
        {
            "protocol": "humanoid",
            "q": list(prof.nominal_q),
            "dq": [0.0] * prof.n_dof,
            "u_cmd": [0.0] * prof.n_dof,
            "hand_tau_cmd": [1.0] * 14,
            "hand_f_normal": [8.0] * 14,
            "observed_at_s": 100.0,
            "now_s": 100.0,
        },
        post_sensor_observation={"asset_id": "PUMP-01", "rms_velocity_mm_s": 1.4, "observed_at_s": 100.0},
        now_s=100.0,
    )
    assert res["allowed"] is True and res["frame_hash"]

    bundle = sess.export_evidence_bundle()
    assert bundle["evidence_chain"]["ok"] is True
    assert bundle["hardware_validated"] is False
    assert len(bundle["physical_frame_hashes"]) == 1


# ---------------------------------------------------------------------------
# Track V16-5: RobotConformanceSuite, HIL Expansion & CLI
# ---------------------------------------------------------------------------


def test_v16_conformance_suite_hil_expansion_and_cli(tmp_path: Path):
    assert "unitree_g1_dex3" in SUPPORTED_HIL_ROBOTS
    assert "optimus_gen2_class_sim" in SUPPORTED_HIL_ROBOTS

    rep = verify_all_registered_robots()
    assert rep["ok"] is True, rep["failing"]
    assert rep["total"] >= 35

    # CLI smoke checks
    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "robots", "verify-conformance", "--strict", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["ok"] is True and cli_rep["total"] == rep["total"]
