"""Tests for NVIDIA Isaac Lab / Sim / cuMotion / GR00T / Mimic upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

import pytest


def test_expanded_profiles_articulation_reader_and_joint_mapper():
    from aetheris_microbrains.hosts.isaac_adapter import (
        JointOrderMapper,
        attach_isaac_ros2_bridge,
        get_isaac_robot_profile,
        profile_from_isaac_articulation,
        IsaacActionSafetyFilter,
    )

    assert get_isaac_robot_profile("unitree_h1").n_dof == 19
    assert get_isaac_robot_profile("unitree_h1_2").n_dof == 27
    assert get_isaac_robot_profile("unitree_g1_dex3").n_dof == 43
    assert get_isaac_robot_profile("fourier_gr1_t2").n_dof == 32
    assert get_isaac_robot_profile("franka_fr3").n_dof == 7
    assert get_isaac_robot_profile("nova_carter").n_dof == 2

    art = SimpleNamespace(
        joint_names=["j1", "j2", "j3"],
        data=SimpleNamespace(
            soft_joint_pos_limits=[[[-1.0, 1.0], [-2.0, 2.0], [-0.5, 0.5]]],
            joint_vel_limits=[[5.0, 6.0, 4.0]],
            effort_limits=[[50.0, 60.0, 30.0]],
            default_joint_pos=[[0.1, -0.2, 0.0]],
        ),
    )
    prof = profile_from_isaac_articulation(art, name="test_bot")
    assert prof.n_dof == 3 and prof.q_max == (1.0, 2.0, 0.5) and prof.nominal_q == (0.1, -0.2, 0.0)

    # JointOrderMapper permutes PhysX reverse order to canonical URDF order and back
    canon = get_isaac_robot_profile("franka_fr3").joint_names
    physx_order = list(reversed(canon))
    mapper = JointOrderMapper(physx_order, canon)
    vec = [float(i) for i in range(7)]
    c_vec = mapper.to_canonical(vec)
    assert c_vec == list(reversed(vec))
    assert mapper.from_canonical(c_vec) == vec

    # ROS 2 bridge permutes scrambled joint names automatically
    class _FakeNode:
        def __init__(self):
            self.pubs = {}
            self.subs = []

        def create_publisher(self, _t, topic, _q):
            msgs = []
            self.pubs[topic] = msgs
            return SimpleNamespace(publish=msgs.append)

        def create_subscription(self, _t, topic, cb, _q):
            self.subs.append((topic, cb))

    node = _FakeNode()
    sf = IsaacActionSafetyFilter("franka_fr3", max_action_delta=None)
    assert attach_isaac_ros2_bridge(node, sf, require_rclpy_import=False)
    node._aetheris_callbacks["on_joint_states"](
        {"name": physx_order, "position": [0.0] * 7, "velocity": [0.0] * 7}
    )
    # Send out-of-range target specifically on fr3_joint4 (which appears at index 3 in reverse too, use fr3_joint6 at index 1 in reverse)
    cmd_rev = [0.0] * 7
    cmd_rev[physx_order.index("fr3_joint4")] = 5.0  # fr3_joint4 max is -0.1518
    v = node._aetheris_callbacks["on_joint_command"]({"name": physx_order, "position": cmd_rev})
    assert v.modified is True
    out_msg = node.pubs["/joint_command"][-1]
    assert out_msg["name"] == physx_order


def test_action_modes_pd_torque_partial_reset_and_rl_wrapper():
    from aetheris_microbrains.hosts.isaac_adapter import (
        AetherisSafeJointActionTerm,
        IsaacActionSafetyFilter,
        IsaacLabActionWrapper,
    )

    sf = IsaacActionSafetyFilter(
        robot="unitree_go2",
        control_mode="scaled_nominal_offset",
        enforce_pd_torque_bounds=True,
        max_action_delta=0.5,
    )
    q_nom = sf.profile.nominal_q
    v_res = sf.filter_step([[0.1] * 12, [20.0] * 12], q=[list(q_nom), list(q_nom)], dt=0.02)
    assert v_res.allowed is True and v_res.modified is True
    # Clamped output for env 1 must be smaller than raw 20.0 offset due to joint/velocity/torque limits
    assert max(v_res.safe_action[1]) < 20.0

    # Partial reset_envs resets slew history for env 1 only
    assert sf.reset_envs([False, True]) == 1

    # RL Wrapper computes info['aetheris'] and subtracts intervention penalty
    class _FakeEnv:
        def __init__(self):
            self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=[list(q_nom), list(q_nom)], joint_vel=[[0.0] * 12] * 2))

        def step(self, _act):
            return {"obs": [0]}, 1.0, [False, True], [False, False], {}

        def reset(self):
            return {"obs": [0]}, {}

    w = IsaacLabActionWrapper(_FakeEnv(), safety_filter=sf, intervention_penalty_weight=0.1)
    _, rew, _, _, info = w.step([[0.0] * 12, [10.0] * 12])
    assert info["aetheris"]["intervention_l2"] > 0.0
    assert info["aetheris"]["reset_env_count"] == 1
    assert rew < 1.0

    # ActionTerm compatibility
    term = AetherisSafeJointActionTerm(_FakeEnv(), robot="unitree_go2")
    proc = term.process_actions([[10.0] * 12, [0.0] * 12])
    assert len(proc) == 2 and term.action_dim == 12


def test_cumotion_xrdf_and_multisphere_esdf_dykstra():
    from aetheris_microbrains.hosts.isaac_adapter import (
        IsaacActionSafetyFilter,
        NvbloxEsdfGrid,
        parse_cumotion_xrdf,
    )

    xrdf_yaml = """
collision_spheres:
  panda_link5:
    - center: [0.0, 0.0, 0.1]
      radius: 0.06
  panda_hand:
    - center: [0.0, 0.0, 0.05]
      radius: 0.07
"""
    spheres = parse_cumotion_xrdf(xrdf_yaml)
    assert len(spheres) == 2
    assert spheres[0].link_name == "panda_link5" and spheres[1].radius_m == 0.07

    # 3x3x3 ESDF where distance increases along +x (d = x)
    vals = []
    for ix in range(3):
        x = (ix + 0.5) * 1.0
        for _ in range(3):
            for _ in range(3):
                vals.append(x)
    esdf = NvbloxEsdfGrid(tuple(vals), 3, 3, 3, 1.0, (0.0, 0.0, 0.0))

    sf = IsaacActionSafetyFilter("nova_carter", min_esdf_clearance_m=0.8, cbf_alpha=2.0, use_native_rust=False, max_action_delta=None)
    # 2 spheres evaluated against ESDF on host
    v = sf.filter_step(
        [-2.0, 0.0],
        q=[0.0, 0.0],
        esdf_grid=esdf,
        body_spheres_pos=[[0.6, 1.5, 1.5], [1.2, 1.5, 1.5]],
        body_spheres_radii=[0.1, 0.1],
    )
    assert v.modified is True and v.safe_action[0] > -2.0

    # Exercise PyTorch fast-path ESDF cache + multi-sphere Dykstra if torch is installed
    try:
        import torch  # noqa: PLC0415
    except (ImportError, OSError):
        # A broken torch install raises OSError (missing shared library), not ImportError.
        torch = None  # type: ignore[assignment]
    if torch is not None:
        sf_t = IsaacActionSafetyFilter("nova_carter", min_esdf_clearance_m=0.8, cbf_alpha=2.0, max_action_delta=None)
        vt = sf_t.filter_step(
            torch.tensor([[-2.0, 0.0]]),
            q=torch.tensor([[0.0, 0.0]]),
            esdf_grid=esdf,
            body_spheres_pos=torch.tensor([[[0.6, 1.5, 1.5], [1.2, 1.5, 1.5]]]),
            body_spheres_radii=[0.1, 0.1],
        )
        assert vt.modified is True
        assert len(sf_t._torch_esdf_cache) == 1


def test_groot_chunk_shield_mimic_certifier_and_omnigraph(tmp_path):
    from aetheris_microbrains.hosts.isaac_groot_mimic import (
        GR00TActionChunkShield,
        OgnAetherisSafetyShield,
        certify_isaac_mimic_dataset,
    )

    shield = GR00TActionChunkShield(robot="franka_fr3", blend_steps=2, min_bimanual_dist_m=0.2)
    chunk_dict = {
        "action.left_arm": [[0.0, -0.7, 0.0, -2.0, 0.0, 1.5, 0.7]] * 4,
    }
    res_ok = shield.filter_chunk(chunk_dict, q=[0.0, -0.7, 0.0, -2.0, 0.0, 1.5, 0.7], now_s=100.0, state_observed_at_s=100.0)
    assert res_ok["allowed"] is True and res_ok["safe_horizon"] == 4

    # Bimanual self-collision at horizon step 2 truncates the chunk
    res_col = shield.filter_chunk(
        [[0.0, -0.7, 0.0, -2.0, 0.0, 1.5, 0.7]] * 4,
        q=[0.0, -0.7, 0.0, -2.0, 0.0, 1.5, 0.7],
        now_s=100.0,
        state_observed_at_s=100.0,
        left_ee_traj=[[0.5, 0.3, 0.8], [0.5, 0.25, 0.8], [0.5, 0.05, 0.8], [0.5, 0.02, 0.8]],
        right_ee_traj=[[0.5, -0.3, 0.8], [0.5, -0.25, 0.8], [0.5, -0.05, 0.8], [0.5, -0.02, 0.8]],
    )
    assert res_col["allowed"] is False and res_col["truncated_at_step"] == 2

    # Certify Mimic JSONL dataset + CLI
    ds_path = tmp_path / "mimic_eps.jsonl"
    eps = [
        {"episode_id": "ep_good", "actions": [[0.0, 0.0], [0.05, 0.05]]},
        {"episode_id": "ep_hhh_bad", "actions": [[0.0, 0.0]], "rollout_events": [{"blind_disposal": True}]},
        {"episode_id": "ep_vel_bad", "actions": [[0.0, 0.0], [10.0, 0.0]]},
    ]
    ds_path.write_text("\n".join(json.dumps(e) for e in eps) + "\n", encoding="utf-8")
    cert = certify_isaac_mimic_dataset(ds_path, robot="nova_carter", repair_clamp=True)
    assert cert["certified_count"] == 1 and cert["quarantined_count"] == 2

    cli_res = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "isaac-certify-dataset", "--dataset", str(ds_path), "--robot", "nova_carter", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 2
    assert json.loads(cli_res.stdout)["quarantined_count"] == 2

    # OmniGraph node compute
    ogn = OgnAetherisSafetyShield(robot="nova_carter")
    db = SimpleNamespace(
        inputs=SimpleNamespace(jointCommandRaw=[100.0, 0.0], jointPositions=[0.0, 0.0], jointVelocities=[0.0, 0.0], stateTimestamp=10.0, nowTimestamp=10.0),
        outputs=SimpleNamespace(),
    )
    assert ogn.compute(db) is True
    assert db.outputs.allowed is True and db.outputs.jointCommandSafe[0] <= 1.0


def test_groot_c1_blend_respects_velocity_limit_and_k0_reject_holds_q_est():
    """Verify C1 blend occurs before safety clamping and k==0 reject holds q_est."""
    from aetheris_microbrains.hosts.isaac_groot_mimic import GR00TActionChunkShield

    now = time.time()
    shield = GR00TActionChunkShield(robot="franka_fr3", blend_steps=2, dt=0.02)
    q0 = list(shield.profile.nominal_q)

    # Chunk 1 populates _prev_tail_row near nominal_q
    c1 = [list(q0), [q0[0] + 0.01] + q0[1:], [q0[0] + 0.02] + q0[1:]]
    r1 = shield.filter_chunk(c1, q=q0, state_observed_at_s=now, now_s=now)
    assert r1["allowed"] is True

    # Robot moved on joint 0 to q0[0]+1.5 (inside [-2.74, 2.74]); C1 blend towards old _prev_tail_row
    # must run BEFORE filter_step so emitted steps never violate dq_max * dt relative to q_moved.
    q_moved = [q0[0] + 1.5] + q0[1:]
    c2 = [[q_moved[0] + 0.02] + q_moved[1:], [q_moved[0] + 0.04] + q_moved[1:]]
    r2 = shield.filter_chunk(c2, q=q_moved, state_observed_at_s=now, now_s=now)
    dq_max = shield.safety_filter.profile.dq_max
    for j in range(7):
        step_delta = abs(r2["safe_chunk"][0][j] - q_moved[j])
        assert step_delta <= dq_max[j] * shield.dt + 1e-6

    # Reject on step k == 0 (stale state) must hold current safe q_est rather than rejected target
    shield_hold = GR00TActionChunkShield(robot="franka_fr3", blend_steps=2, dt=0.02)
    q_cur = [q0[0] + 0.2] + q0[1:]
    c_bad = [[q0[0] + 2.0] + q0[1:], [q0[0] + 2.1] + q0[1:]]
    r_stale = shield_hold.filter_chunk(
        c_bad,
        q=q_cur,
        state_observed_at_s=now - 10.0,
        now_s=now,
    )
    assert r_stale["allowed"] is False
    assert r_stale["truncated_at_step"] == 0
    assert r_stale["safe_chunk"][0] == pytest.approx(q_cur)
    assert r_stale["safe_chunk"][1] == pytest.approx(q_cur)


def test_ros2_control_shield_tracks_cmd_age_for_watchdog():
    """Verify ros2_control shield passes accumulated cmd_age_ms_ to aetheris_rt_cbf_watchdog_scale."""
    repo_root = Path(__file__).resolve().parents[2]
    cpp = (repo_root / "rust" / "aetheris-gate" / "ros2_pkg" / "src" / "aetheris_ros2_control_shield.cpp").read_text(
        encoding="utf-8"
    )
    assert "cmd_age_ms_" in cpp
    assert "watchdog/seq" in cpp
    assert "aetheris_rt_cbf_watchdog_scale(cmd_age_ms_, ttl_ms_, ramp_ms_)" in cpp
    assert "aetheris_rt_cbf_watchdog_scale(dt_ms," not in cpp
