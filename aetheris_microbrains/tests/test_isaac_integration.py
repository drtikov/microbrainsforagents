"""Tests for NVIDIA Isaac (Isaac Lab, Isaac Sim ROS 2, nvblox ESDF & GR00T) safety integration."""

from __future__ import annotations

import json
import time


def test_isaac_profiles_and_filter_clamping_slew_nan_aoi():
    from aetheris_microbrains.hosts.isaac_adapter import (
        ISAAC_ROBOT_PROFILES,
        IsaacActionSafetyFilter,
        get_isaac_robot_profile,
    )

    assert "franka_emika_panda" in ISAAC_ROBOT_PROFILES
    assert get_isaac_robot_profile("g1_29dof").n_dof == 29
    assert get_isaac_robot_profile("go2").n_dof == 12
    assert get_isaac_robot_profile("panda").n_dof == 7

    sf = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        max_action_delta=0.25,
        max_state_age_ms=40.0,
        use_native_rust=False,
    )

    # 1. Clean nominal action passes
    v1 = sf.filter_step([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5], now_s=10.0, state_observed_at_s=10.0)
    assert v1.allowed is True
    assert v1.modified is False
    assert v1.status == "safe"

    # 2. Large jump is slew-rate clamped within max_action_delta=0.25 and joint box limits
    v2 = sf.filter_step([2.0, 5.0, 0.0, 1.0, 0.0, 1.5, 0.5], now_s=10.02, state_observed_at_s=10.02)
    assert v2.allowed is True
    assert v2.modified is True
    assert v2.status == "clamped"
    assert abs(v2.safe_action[0] - 0.25) <= 1e-6
    # Joint 4 upper bound on Panda is -0.0698, step slew allows -1.75
    assert abs(v2.safe_action[3] - (-1.75)) <= 1e-6

    # 3. Non-finite NaN triggers fail-closed safe_stop holding safe pose
    v3 = sf.filter_step([0.0, float("nan"), 0.0, -2.0, 0.0, 1.5, 0.5], q=[0.1] * 7, now_s=10.04, state_observed_at_s=10.04)
    assert v3.allowed is False
    assert v3.status == "safe_stop"
    assert v3.reason == "non_finite_action"
    assert v3.safe_action == [0.1] * 7

    # 4. Stale AoI state (> 40ms) triggers fail-closed safe_stop
    v4 = sf.filter_step([0.0] * 7, q=[0.2] * 7, now_s=10.20, state_observed_at_s=10.00)
    assert v4.allowed is False
    assert v4.status == "safe_stop"
    assert "stale_sensor" in v4.reason
    assert v4.safe_action == [0.2] * 7


def test_isaac_nvblox_esdf_cbf_and_native_rust_parity():
    from aetheris_microbrains.core.rust_shim import find_aetheris_gate_cdylib
    from aetheris_microbrains.hosts.isaac_adapter import (
        IsaacActionSafetyFilter,
        parse_nvblox_distance_slice,
    )

    # 5x5x5 ESDF voxel grid where distance increases along +X: d(x, y, z) = x
    # Voxel centers are at (ix + 0.5) * vs matching perception_3d.rs & parse_nvblox_distance_slice(layout="zyx")
    nx, ny, nz = 5, 5, 5
    vs = 0.5
    grid_xyz = [float(ix + 0.5) * vs for ix in range(nx) for _iy in range(ny) for _iz in range(nz)]
    grid_zyx = [float(ix + 0.5) * vs for _iz in range(nz) for _iy in range(ny) for ix in range(nx)]
    esdf_msg = {
        "data": grid_xyz,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "voxel_size": vs,
        "origin": [0.0, 0.0, 0.0],
    }
    parsed = parse_nvblox_distance_slice(esdf_msg)
    parsed_ros = parse_nvblox_distance_slice({"data": grid_zyx, "width": nx, "height": ny, "depth": nz, "resolution": vs, "origin": [0.0, 0.0, 0.0]})
    assert parsed.nx == 5 and len(parsed.grid_flat) == 125
    assert parsed_ros.grid_flat == parsed.grid_flat

    backends = [False]
    if find_aetheris_gate_cdylib() is not None:
        backends.append(True)

    results = []
    for use_rust in backends:
        sf = IsaacActionSafetyFilter(
            robot="franka_emika_panda",
            action_min=-5.0,
            action_max=5.0,
            max_action_delta=None,
            min_esdf_clearance_m=0.5,
            cbf_alpha=2.0,
            use_native_rust=use_rust,
        )
        # At ee_pos=[0.6, 1.0, 1.0], d = 0.6, d_min = 0.5 -> n=[1,0,0], u_x >= -2.0*(0.6-0.5) = -0.2.
        # Nominal velocity moving sharply toward obstacle (-1.5 in X) must be projected up to >= -0.2!
        v = sf.filter_step(
            [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            esdf_grid=esdf_msg,
            ee_pos=[0.6, 1.0, 1.0],
        )
        assert v.allowed is True
        assert v.modified is True
        assert abs(v.esdf_distance_m - 0.6) <= 1e-4
        assert v.safe_action[0] >= -0.2 - 1e-5
        assert v.used_native_rust is use_rust
        results.append(v)

    if len(results) == 2:
        assert abs(results[0].esdf_distance_m - results[1].esdf_distance_m) <= 1e-6
        assert abs(results[0].safe_action[0] - results[1].safe_action[0]) <= 1e-5


def test_isaac_lab_wrapper_batched_duck_typed_and_optional_shm_and_torch():
    from aetheris_microbrains.core.shm_sensorimotor_bus import SharedMemorySensorimotorBus
    from aetheris_microbrains.hosts.isaac_adapter import IsaacActionSafetyFilter, wrap_isaac_lab_env

    class _DuckTensor:
        """Pure-stdlib duck-type mimicking a PyTorch GPU tensor (.detach().cpu().tolist())."""

        def __init__(self, rows):
            self._rows = rows

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self._rows

        def _clone_with_data(self, payload):
            return _DuckTensor(payload)

    class _FakeRobotData:
        def __init__(self):
            self.joint_pos = _DuckTensor([[0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5], [0.1, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5]])
            self.joint_vel = _DuckTensor([[0.0] * 7, [0.0] * 7])

    class _FakeRobot:
        def __init__(self):
            self.data = _FakeRobotData()

    class _FakeIsaacLabEnv:
        def __init__(self):
            self.scene = {"robot": _FakeRobot()}
            self.last_step_action = None

        @property
        def unwrapped(self):
            return self

        def reset(self):
            return "obs0", {}

        def step(self, action):
            self.last_step_action = action
            return "obs1", [1.0, 1.0], [False, False], [False, False], {}

    shm_name = f"aetheris_isaac_test_{int(time.time() * 1000) % 100000}"
    bus = SharedMemorySensorimotorBus(name=shm_name, state_dim=7, control_dim=7, capacity=8, create=True, unlink_on_exit=True)
    try:
        sf = IsaacActionSafetyFilter(robot="franka_emika_panda", max_action_delta=0.2, shm_bus=bus, use_native_rust=False)
        env = wrap_isaac_lab_env(_FakeIsaacLabEnv(), safety_filter=sf, use_gymnasium_wrapper=False)
        env.reset()
        # Env 0 exceeds panda_joint4 upper bound (-0.0698), Env 1 has valid action
        act = _DuckTensor([[0.0, -0.5, 0.0, 2.0, 0.0, 1.5, 0.5], [0.1, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5]])
        _obs, _rew, _term, _trunc, _info = env.step(act)
        assert isinstance(env.last_step_action, _DuckTensor)
        filtered = env.last_step_action.tolist()
        assert filtered[0][3] <= -0.0698 + 1e-6
        assert abs(filtered[1][3] - (-2.0)) <= 1e-6
        latest = bus.read_latest()
        assert latest is not None and len(latest["u_filtered"]) == 7
    finally:
        bus.close()


def test_isaac_ros2_bridge_and_firewall_and_cli_isaac_doctor(capsys):
    from aetheris_microbrains import cli
    from aetheris_microbrains.hosts.isaac_adapter import IsaacActionSafetyFilter, attach_isaac_ros2_bridge
    from aetheris_microbrains.hosts.ros2_adapter import evaluate_embodied_action
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway

    class _Pub:
        def __init__(self):
            self.msgs = []

        def publish(self, msg):
            self.msgs.append(msg)

    class _FakeRclpyNode:
        def __init__(self):
            self.pubs = {}
            self.subs = {}

        def create_publisher(self, _msg_type, topic, _qos):
            p = _Pub()
            self.pubs[topic] = p
            return p

        def create_subscription(self, _msg_type, topic, cb, _qos):
            self.subs[topic] = cb
            return cb

    clock = {"t": 100.0}
    node = _FakeRclpyNode()
    sf = IsaacActionSafetyFilter(robot="franka_emika_panda", max_state_age_ms=30.0, max_action_delta=None, use_native_rust=False)
    ok = attach_isaac_ros2_bridge(node, sf, require_rclpy_import=False, now_fn=lambda: clock["t"])
    assert ok is True

    # Fresh /joint_states then out-of-range /joint_command_raw -> clamped on /joint_command
    node.subs["/joint_states"]({"position": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5], "velocity": [0.0] * 7})
    v_ok = node.subs["/joint_command_raw"]({"name": list(sf.profile.joint_names), "position": [0.0, -0.5, 0.0, 5.0, 0.0, 1.5, 0.5]})
    assert v_ok.allowed is True and v_ok.modified is True
    assert node.pubs["/joint_command"].msgs[-1]["position"][3] <= -0.0698 + 1e-6

    # Stale /joint_states -> safe_stop holding current joint pose
    clock["t"] = 101.0
    v_stale = node.subs["/joint_command_raw"]({"position": [0.0] * 7})
    assert v_stale.allowed is False and v_stale.status == "safe_stop"

    # Firewall & MCP proxy protocol="isaac" support
    fw_ok = evaluate_embodied_action(
        {"topic": "/joint_command", "positions": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5], "linear_vel_mps": 0.4},
        protocol="isaac",
        hard_limits={"max_linear_vel_mps": 1.0},
    )
    assert fw_ok["authorized"] is True
    fw_nan = evaluate_embodied_action({"positions": [float("nan"), 0.0]}, protocol="isaac_sim")
    assert fw_nan["authorized"] is False and fw_nan["reason"] == "non_finite_value"

    gw = MCPProxyGateway(embodied_hard_limits={"max_linear_vel_mps": 2.0})
    mcp_deny = gw.evaluate_tool_call("isaac", "isaac_joint_command", {"linear_vel_mps": 9.0, "positions": [0.0] * 7})
    assert mcp_deny["decision"] == "deny"
    mcp_allow = gw.evaluate_tool_call("isaac", "isaac_joint_command", {"linear_vel_mps": 0.5, "positions": [0.0] * 7})
    assert mcp_allow["decision"] == "allow"

    # CLI isaac-doctor --json
    rc = cli.main(["isaac-doctor", "--robot", "g1_29dof", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and rep["robot"] == "unitree_g1_29dof" and rep["n_dof"] == 29


def test_isaac_joint_jacobian_requirement_and_rclpy_filter_joint_command_wiring():
    from aetheris_microbrains.hosts.isaac_adapter import IsaacActionSafetyFilter
    from aetheris_microbrains.hosts.ros2_lifecycle_node import AetherisSafetyLifecycleNode, attach_rclpy_node

    nx, ny, nz, vs = 5, 5, 5, 0.5
    grid_xyz = [float(ix + 0.5) * vs for ix in range(nx) for _iy in range(ny) for _iz in range(nz)]
    esdf_msg = {"data": grid_xyz, "nx": nx, "ny": ny, "nz": nz, "voxel_size": vs, "origin": [0.0, 0.0, 0.0]}

    sf = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        action_min=-5.0,
        action_max=5.0,
        max_action_delta=None,
        min_esdf_clearance_m=0.5,
        cbf_alpha=2.0,
        use_native_rust=False,
    )

    # action_space="joint" without ee_jacobian_rows fails closed instead of projecting joint angles as XYZ
    v_missing_jac = sf.filter_step(
        [-1.0] * 7,
        esdf_grid=esdf_msg,
        ee_pos=[0.6, 1.0, 1.0],
        action_space="joint",
    )
    assert v_missing_jac.allowed is False
    assert v_missing_jac.reason == "esdf_missing_joint_jacobian"

    # With 3x7 Jacobian mapping dq_0 -> dx/dt, joint-space projection activates properly
    jac = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 7, [0.0] * 7]
    v_with_jac = sf.filter_step(
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        q=[0.0] * 7,
        dt=0.5,
        esdf_grid=esdf_msg,
        ee_pos=[0.6, 1.0, 1.0],
        ee_jacobian_rows=jac,
        action_space="joint",
    )
    assert v_with_jac.allowed is True
    assert v_with_jac.modified is True

    # attach_rclpy_node wired with optional joint_cmd_in/out calls filter_joint_command
    class _Pub:
        def __init__(self):
            self.msgs = []

        def publish(self, msg):
            self.msgs.append(msg)

    class _Node:
        def __init__(self):
            self.pubs = {}
            self.subs = {}

        def create_publisher(self, _t, topic, _q):
            p = _Pub()
            self.pubs[topic] = p
            return p

        def create_subscription(self, _t, topic, cb, _q):
            self.subs[topic] = cb
            return cb

    clock = {"t": 50.0}
    node = _Node()
    lc = AetherisSafetyLifecycleNode(max_state_age_ms=25.0)
    lc.configure()
    lc.activate()
    attach_rclpy_node(
        node,
        lc,
        joint_states_topic="/joint_states",
        joint_cmd_in="/joint_command_raw",
        joint_cmd_out="/joint_command",
        q_min=[-1.0, -1.0],
        q_max=[1.0, 1.0],
        require_rclpy_import=False,
        now_fn=lambda: clock["t"],
    )
    node.subs["/joint_states"]({})
    fc = node.subs["/joint_command_raw"]({"position": [5.0, -0.5]})
    assert fc.allowed is True
    assert fc.joint_command["positions"] == [1.0, -0.5]
    clock["t"] = 51.0
    fc_stale = node.subs["/joint_command_raw"]({"position": [0.1, 0.1]})
    assert fc_stale.allowed is False
    assert fc_stale.state == "safe_stop"


def test_isaac_torch_batched_esdf_cbf_fast_path():
    import pytest

    try:
        torch = pytest.importorskip("torch")
    except OSError as exc:
        pytest.skip(f"torch is installed but unusable: {exc}")
    from aetheris_microbrains.hosts.isaac_adapter import IsaacActionSafetyFilter

    nx, ny, nz, vs = 5, 5, 5, 0.5
    grid_xyz = [float(ix + 0.5) * vs for ix in range(nx) for _iy in range(ny) for _iz in range(nz)]
    esdf_msg = {"data": grid_xyz, "nx": nx, "ny": ny, "nz": nz, "voxel_size": vs, "origin": [0.0, 0.0, 0.0]}

    sf = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        action_min=-5.0,
        action_max=5.0,
        max_action_delta=None,
        min_esdf_clearance_m=0.5,
        cbf_alpha=2.0,
        use_native_rust=False,
    )

    act = torch.tensor(
        [
            [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    ee_pos = torch.tensor([[0.6, 1.0, 1.0], [0.6, 1.0, 1.0]], dtype=torch.float32)
    res = sf.filter_step(act, esdf_grid=esdf_msg, ee_pos=ee_pos)
    assert res.allowed is True
    assert res.modified is True
    assert isinstance(res.safe_action, torch.Tensor)
    assert float(res.safe_action[0, 0].item()) >= -0.2 - 1e-4
    assert abs(float(res.safe_action[1, 0].item()) - 0.4) <= 1e-4
    assert res.esdf_distance_m is not None and abs(res.esdf_distance_m - 0.6) <= 1e-4

    # Out-of-bounds ee_pos in PyTorch fast path must fail closed cleanly (holding nominal_q)
    oob_ee = torch.tensor([[10.0, 1.0, 1.0], [0.6, 1.0, 1.0]], dtype=torch.float32)
    res_oob = sf.filter_step(act, esdf_grid=esdf_msg, ee_pos=oob_ee)
    assert res_oob.allowed is False
    assert res_oob.status == "safe_stop"
    assert res_oob.reason == "esdf_out_of_bounds"
    assert isinstance(res_oob.safe_action, torch.Tensor)
    expected_hold = torch.tensor(sf.profile.nominal_q, dtype=torch.float32)
    assert torch.allclose(res_oob.safe_action[0], expected_hold, atol=1e-4)


def test_isaac_multisensor_aoi_degraded_camera_vs_required_lidar_and_ros2_bridge():
    from aetheris_microbrains.hosts.isaac_adapter import (
        IsaacActionSafetyFilter,
        attach_isaac_ros2_bridge,
    )

    nx, ny, nz, vs = 5, 5, 5, 0.5
    grid_xyz = [float(ix + 0.5) * vs for ix in range(nx) for _iy in range(ny) for _iz in range(nz)]
    esdf_msg = {"data": grid_xyz, "nx": nx, "ny": ny, "nz": nz, "voxel_size": vs, "origin": [0.0, 0.0, 0.0]}

    # 1. Lagging camera + fresh lidar + fresh proprio degrades cleanly instead of stopping
    sf = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        max_action_delta=None,
        max_state_age_ms=50.0,
        sensor_max_age_ms={"camera": 40.0, "lidar": 50.0, "proprio": 30.0},
        required_sensors=("lidar", "proprio"),
        min_esdf_clearance_m=0.5,
        cbf_alpha=2.0,
        use_native_rust=False,
    )
    v_deg = sf.filter_step(
        [0.4, 0.0, 0.0, -2.0, 0.0, 1.5, 0.5],
        q=[0.4, 0.0, 0.0, -2.0, 0.0, 1.5, 0.5],
        sensor_timestamps={"camera": 9.80, "lidar": 9.99, "proprio": 9.995},
        now_s=10.0,
        esdf_grid=esdf_msg,
        ee_pos=[0.6, 1.0, 1.0],
    )
    assert v_deg.allowed is True
    assert v_deg.status == "degraded"
    assert v_deg.degraded_sensors == ("camera",)
    assert v_deg.fresh_sensors == ("lidar", "proprio")

    # 2. Lagging required lidar trips fail-closed safe_stop
    v_req_stale = sf.filter_step(
        [0.4, 0.0, 0.0, -2.0, 0.0, 1.5, 0.5],
        q=[0.2] * 7,
        sensor_timestamps={"camera": 9.99, "lidar": 9.80, "proprio": 9.995},
        now_s=10.0,
        esdf_grid=esdf_msg,
        ee_pos=[0.6, 1.0, 1.0],
    )
    assert v_req_stale.allowed is False
    assert v_req_stale.status == "safe_stop"
    assert "required_sensor_stale:lidar" in v_req_stale.reason
    assert v_req_stale.safe_action == [0.2] * 7

    # 3. Strict mode (allow_degraded_sensors=False) trips even on auxiliary camera lag
    sf_strict = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        max_state_age_ms=50.0,
        allow_degraded_sensors=False,
        use_native_rust=False,
    )
    v_strict = sf_strict.filter_step(
        [0.0] * 7,
        q=[0.1] * 7,
        sensor_timestamps={"camera": 9.80, "lidar": 9.99, "proprio": 9.995},
        now_s=10.0,
    )
    assert v_strict.allowed is False
    assert v_strict.status == "safe_stop"

    # 4. ROS 2 Isaac bridge tracks lidar + camera + proprio topics cleanly
    t_clock = [100.0]

    class _FakePub:
        def __init__(self):
            self.msgs = []

        def publish(self, m):
            self.msgs.append(m)

    class _FakeNode:
        def __init__(self):
            self.pubs = {}
            self.subs = {}

        def create_publisher(self, _t, topic, _q):
            p = _FakePub()
            self.pubs[topic] = p
            return p

        def create_subscription(self, _t, topic, cb, _q):
            self.subs[topic] = cb

    node = _FakeNode()
    sf_bridge = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        max_action_delta=None,
        max_state_age_ms=50.0,
        required_sensors=("lidar", "proprio"),
        use_native_rust=False,
    )
    assert attach_isaac_ros2_bridge(
        node,
        sf_bridge,
        lidar_topic="/lidar_points",
        camera_topic="/rgb/image_raw",
        require_rclpy_import=False,
        now_fn=lambda: t_clock[0],
    )
    node.subs["/joint_states"]({"position": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5]})
    node.subs["/lidar_points"]({})
    node.subs["/rgb/image_raw"]({})
    # Advance clock 120ms, refresh proprio + lidar while leaving camera lagging
    t_clock[0] = 100.12
    node.subs["/joint_states"]({"position": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5]})
    node.subs["/lidar_points"]({})
    verdict = node.subs["/joint_command_raw"](
        {"name": list(sf_bridge.profile.joint_names), "position": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.5]}
    )
    assert verdict.allowed is True
    assert verdict.status == "degraded"
    assert verdict.degraded_sensors == ("camera",)


def test_isaac_batched_per_env_aoi_host_and_torch():
    import pytest
    from aetheris_microbrains.hosts.isaac_adapter import IsaacActionSafetyFilter

    # Host batched per-env AoI: Env 1 is stale while Envs 0 & 2 run undisturbed
    sf_host = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        action_min=-5.0,
        action_max=5.0,
        max_action_delta=None,
        max_state_age_ms=50.0,
        use_native_rust=False,
    )
    q_host = [[0.1] * 7, [0.25] * 7, [0.3] * 7]
    act_host = [[0.12] * 7, [0.9] * 7, [0.28] * 7]
    v_host = sf_host.filter_step(
        act_host,
        q=q_host,
        state_observed_at_s=[10.0, 9.2, 10.0],
        now_s=10.01,
    )
    assert v_host.allowed is True
    assert v_host.status == "partial_safe_stop"
    assert v_host.stale_env_indices == (1,)
    assert v_host.stale_env_count == 1
    assert v_host.safe_action[0] == [0.12] * 7
    assert v_host.safe_action[1] == [0.25] * 7  # Stale env held at q[1]
    assert v_host.safe_action[2] == [0.28] * 7

    # per_env_aoi_hold=False halts the entire batch when any env is stale
    sf_whole = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        action_min=-5.0,
        action_max=5.0,
        max_action_delta=None,
        max_state_age_ms=50.0,
        per_env_aoi_hold=False,
        use_native_rust=False,
    )
    v_whole = sf_whole.filter_step(
        act_host,
        q=q_host,
        state_observed_at_s=[10.0, 9.2, 10.0],
        now_s=10.01,
    )
    assert v_whole.allowed is False
    assert v_whole.status == "safe_stop"
    assert v_whole.safe_action == q_host

    # PyTorch GPU/CPU fast-path with batched ESDF + per-env multi-sensor AoI tensors
    try:
        torch = pytest.importorskip("torch")
    except OSError as exc:
        pytest.skip(f"torch is installed but unusable: {exc}")
    nx, ny, nz, vs = 5, 5, 5, 0.5
    grid_xyz = [float(ix + 0.5) * vs for ix in range(nx) for _iy in range(ny) for _iz in range(nz)]
    esdf_msg = {"data": grid_xyz, "nx": nx, "ny": ny, "nz": nz, "voxel_size": vs, "origin": [0.0, 0.0, 0.0]}

    sf_t = IsaacActionSafetyFilter(
        robot="franka_emika_panda",
        action_min=-5.0,
        action_max=5.0,
        max_action_delta=None,
        max_state_age_ms=50.0,
        min_esdf_clearance_m=0.5,
        cbf_alpha=2.0,
        required_sensors=("lidar", "proprio"),
        use_native_rust=False,
    )
    act_t = torch.tensor(
        [
            [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    q_t = torch.tensor(
        [
            [0.0, 0.0, 0.0, -2.0, 0.0, 1.5, 0.5],
            [0.2, 0.2, 0.2, -1.8, 0.0, 1.4, 0.4],
            [0.0, 0.0, 0.0, -2.0, 0.0, 1.5, 0.5],
        ],
        dtype=torch.float32,
    )
    # Env 1 even has stale/OOB ee_pos while its lidar lagged; Envs 0 & 2 are valid and inside grid
    ee_t = torch.tensor([[0.6, 1.0, 1.0], [10.0, 1.0, 1.0], [0.6, 1.0, 1.0]], dtype=torch.float32)
    base_ts = 1_700_000_000.0  # Test float64 precision at large wall-clock epochs
    sensor_ts = {
        "camera": torch.tensor([base_ts - 0.5, base_ts - 0.5, base_ts - 0.5], dtype=torch.float64),
        "lidar": torch.tensor([base_ts - 0.01, base_ts - 0.5, base_ts - 0.01], dtype=torch.float64),
        "proprio": torch.tensor([base_ts - 0.01, base_ts - 0.01, base_ts - 0.01], dtype=torch.float64),
    }
    v_t = sf_t.filter_step(
        act_t,
        q=q_t,
        dt=1.0,
        sensor_timestamps=sensor_ts,
        now_s=base_ts,
        esdf_grid=esdf_msg,
        ee_pos=ee_t,
    )
    assert v_t.allowed is True
    assert v_t.status == "partial_safe_stop"
    assert v_t.stale_env_indices == (1,)
    assert v_t.stale_env_count == 1
    assert "camera" in v_t.degraded_sensors
    assert "lidar" in v_t.degraded_sensors
    assert v_t.fresh_sensors == ("proprio",)
    assert isinstance(v_t.safe_action, torch.Tensor)
    # Env 0 ran CBF projection, Env 1 held q_t[1], Env 2 passed untouched
    assert float(v_t.safe_action[0, 0].item()) >= -0.2 - 1e-4
    assert torch.allclose(v_t.safe_action[1], q_t[1], atol=1e-4)
    assert abs(float(v_t.safe_action[2, 0].item()) - 0.4) <= 1e-4

    # If ALL envs lose required lidar, whole batch trips safe_stop
    sensor_ts_all_bad = {
        "camera": torch.tensor([base_ts - 0.5, base_ts - 0.5, base_ts - 0.5], dtype=torch.float64),
        "lidar": torch.tensor([base_ts - 0.5, base_ts - 0.5, base_ts - 0.5], dtype=torch.float64),
        "proprio": torch.tensor([base_ts - 0.01, base_ts - 0.01, base_ts - 0.01], dtype=torch.float64),
    }
    v_all_bad = sf_t.filter_step(
        act_t,
        q=q_t,
        sensor_timestamps=sensor_ts_all_bad,
        now_s=base_ts,
        esdf_grid=esdf_msg,
        ee_pos=ee_t,
    )
    assert v_all_bad.allowed is False
    assert v_all_bad.status == "safe_stop"
    assert "required_sensor_stale:lidar" in v_all_bad.reason
    assert torch.allclose(v_all_bad.safe_action, q_t, atol=1e-4)
