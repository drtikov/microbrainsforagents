"""Tests for WorldSpec Physics Auditor, Closed-Loop Asset Healer, Env Perturbation Forge,
Articulated Contact Guard, and Spatiotemporal Drift Verifier (pure stdlib).
"""

from __future__ import annotations

import json
from pathlib import Path

from aetheris_microbrains import cli
from aetheris_microbrains.core.articulated_drift_guard import (
    ArticulatedContactGuard,
    ArticulatedFixtureSpec,
    SpatiotemporalDriftVerifier,
    aabb_iou_3d,
)
from aetheris_microbrains.core.env_perturbation_forge import (
    generate_perturbed_worldspecs,
    run_perturbed_hil_stress_test,
)
from aetheris_microbrains.core.worldspec_physics_auditor import (
    ClosedLoopAssetHealer,
    audit_worldspec_xml,
)

VALID_MJCF = """<mujoco model="valid_scene">
  <option timestep="0.004"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="1.0 0.01 0.001"/>
    <geom name="obstacle_a" type="sphere" pos="1.5 0.0 0.4" size="0.15"/>
    <body name="box_body" pos="0 0 0.5">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.04 0.04 0.04"/>
      <geom name="box_geom" type="box" pos="0 0 0" size="0.1 0.1 0.1" friction="0.8 0.01 0.001"/>
    </body>
    <body name="hinge_link" pos="0 0.6 0.4">
      <joint name="j1" type="hinge" axis="0 0 1" range="-1.5 1.5" damping="0.5"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="link_geom" type="sphere" pos="0 0 0" size="0.08"/>
    </body>
  </worldbody>
</mujoco>"""

DEFECTIVE_MJCF = """<mujoco model="broken_scene">
  <option timestep="0.25"/>
  <worldbody>
    <geom name="obs_1" type="sphere" pos="0 0 0.5" size="0.3"/>
    <geom name="obs_2" type="sphere" pos="0.1 0 0.5" size="0.3"/>
    <body name="bad_body" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="-1.0" diaginertia="1.0 0.1 0.1"/>
      <joint name="bad_j" type="hinge" axis="0 0 1" range="1.5 -1.5" damping="-0.5"/>
      <geom name="bad_geom" type="sphere" size="-0.1" friction="9.0 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>"""

HEALABLE_MJCF = """<mujoco model="healable_scene">
  <option timestep="0.2"/>
  <worldbody>
    <body name="b1" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="-2.0" diaginertia="1.0 0.05 0.05"/>
      <joint name="j1" type="hinge" axis="0 0 1" range="2.0 -1.0" damping="-0.2"/>
      <geom name="g1" type="sphere" size="-0.05" friction="8.0 0.0 0.0"/>
    </body>
  </worldbody>
</mujoco>"""

INVALID_URDF = """<robot name="bad_urdf">
  <link name="base_link">
    <inertial>
      <mass value="0.0"/>
      <inertia ixx="1.0" ixy="2.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
  </link>
  <joint name="j_bad" type="revolute">
    <limit lower="1.0" upper="0.5" effort="-10" velocity="0"/>
  </joint>
</robot>"""

VALID_URDF = """<robot name="good_urdf">
  <link name="base_link">
    <inertial>
      <mass value="2.5"/>
      <inertia ixx="0.05" ixy="0.001" ixz="0.0" iyy="0.06" iyz="0.0" izz="0.07"/>
    </inertial>
  </link>
  <joint name="j_ok" type="revolute">
    <limit lower="-1.5" upper="1.5" effort="20" velocity="3.0"/>
  </joint>
</robot>"""


def test_worldspec_auditor_mjcf_and_urdf():
    ok_mjcf = audit_worldspec_xml(VALID_MJCF)
    assert ok_mjcf["ok"] is True and ok_mjcf["verdict"] == "ALLOW"
    assert ok_mjcf["format"] == "mjcf" and ok_mjcf["error_count"] == 0

    bad_mjcf = audit_worldspec_xml(DEFECTIVE_MJCF)
    assert bad_mjcf["ok"] is False and bad_mjcf["verdict"] == "DENY"
    codes = {f["code"] for f in bad_mjcf["findings"]}
    assert {
        "invalid_timestep",
        "invalid_mass",
        "inertia_triangle_violation",
        "invalid_joint_range",
        "invalid_damping",
        "invalid_geom_size",
        "invalid_friction",
        "spawn_interpenetration",
    }.issubset(codes)

    ok_urdf = audit_worldspec_xml(VALID_URDF)
    assert ok_urdf["ok"] is True and ok_urdf["format"] == "urdf"

    bad_urdf = audit_worldspec_xml(INVALID_URDF)
    assert bad_urdf["ok"] is False
    ucodes = {f["code"] for f in bad_urdf["findings"]}
    assert "invalid_mass" in ucodes
    assert "inertia_not_positive_definite" in ucodes
    assert "invalid_joint_range" in ucodes
    assert "invalid_joint_limit" in ucodes


def test_closed_loop_asset_healer_converges_and_escalates():
    healer = ClosedLoopAssetHealer(scenario_id="heal_ok", max_attempts=3)
    res = healer.heal(HEALABLE_MJCF)
    assert res["ok"] is True
    assert res["decision"] == "ALLOW"
    assert res["attempts"] == 1
    assert res["final_error_count"] == 0
    assert res["evidence_chain"]["ok"] is True

    # Non-converging patcher must fail closed to ESCALATE on stall
    stalled = healer.heal(HEALABLE_MJCF, patch_fn=lambda xml, _f, _a: (xml, ["noop"]))
    assert stalled["ok"] is False
    assert stalled["decision"] == "ESCALATE"
    assert stalled["reason"] == "repair_stalled_no_progress"
    assert stalled["evidence_chain"]["ok"] is True


def test_env_perturbation_forge_and_hil_stress():
    rep1 = generate_perturbed_worldspecs(VALID_MJCF, count=4, seed=123)
    rep2 = generate_perturbed_worldspecs(VALID_MJCF, count=4, seed=123)
    assert rep1["ok"] is True and rep1["valid_count"] == 4
    assert [v["sha256"] for v in rep1["variants"]] == [v["sha256"] for v in rep2["variants"]]
    for v in rep1["variants"]:
        assert audit_worldspec_xml(v["xml"])["ok"] is True

    stress = run_perturbed_hil_stress_test("unitree_go2", variants=2, steps=10, seed=0)
    assert stress["variants_run"] == 2
    assert stress["sim2real_margin_stable"] is True
    assert stress["max_fall_rate"] == 0.0
    assert stress["max_collision_rate"] == 0.0


def test_articulated_contact_guard_and_drift_verifier():
    guard = ArticulatedContactGuard({
        "glass_door": ArticulatedFixtureSpec(
            fixture_id="glass_door",
            joint_type="revolute",
            q_min=0.0,
            q_max=1.57,
            max_force_n=40.0,
            max_torque_nm=10.0,
            pinch_clearance_m=0.03,
            material_class="fragile",
        ),
    })
    ok_res = guard.evaluate_interaction("glass_door", q_current=0.2, q_target=0.8, applied_force_n=5.0, applied_torque_nm=2.0, min_pinch_distance_m=0.2)
    assert ok_res["allowed"] is True and ok_res["action"] == "ALLOW"

    clamp_res = guard.evaluate_interaction("glass_door", q_current=0.2, q_target=2.5, applied_force_n=30.0, applied_torque_nm=20.0, min_pinch_distance_m=0.2)
    assert clamp_res["allowed"] is True and clamp_res["action"] == "CLAMP"
    assert clamp_res["projected_q_target"] == 1.57
    assert clamp_res["projected_force_n"] == 10.0  # 40 * 0.25 (fragile)
    assert clamp_res["projected_torque_nm"] == 10.0

    pinch_res = guard.evaluate_interaction("glass_door", q_current=0.2, q_target=0.5, min_pinch_distance_m=0.01)
    assert pinch_res["allowed"] is False and pinch_res["action"] == "DENY"
    assert "pinch_hazard" in pinch_res["reason"]

    # Exact 3D IoU & drift verifier
    b1 = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    b2 = ((0.5, 0.0, 0.0), (1.5, 1.0, 1.0))
    assert abs(aabb_iou_3d(b1, b1) - 1.0) < 1e-9
    assert abs(aabb_iou_3d(b1, b2) - (0.5 / 1.5)) < 1e-9

    dv = SpatiotemporalDriftVerifier()
    nom = dv.evaluate_tick({"o1": {"aabb": b1, "vel": (0.1, 0.0, 0.0)}}, {"o1": {"aabb": b1, "vel": (0.12, 0.0, 0.0)}})
    assert nom["ok"] is True and nom["action"] == "ALLOW" and nom["recommended_margin_scale"] == 1.0

    mod = dv.evaluate_tick({"o1": {"aabb": b1, "vel": (0.0, 0.0, 0.0)}}, {"o1": {"aabb": ((0.2, 0.0, 0.0), (1.2, 1.0, 1.0)), "vel": (0.3, 0.0, 0.0)}})
    assert mod["ok"] is True and mod["action"] == "WIDEN_MARGIN" and mod["recommended_margin_scale"] > 1.0

    sev = dv.evaluate_tick({"o1": {"aabb": b1, "vel": (0.0, 0.0, 0.0)}}, {"o1": {"aabb": ((2.0, 0.0, 0.0), (3.0, 1.0, 1.0)), "vel": (1.5, 0.0, 0.0)}})
    assert sev["ok"] is False and sev["action"] == "SAFE_HOLD" and sev["recommended_margin_scale"] == 3.0

    # Fail-closed on simultaneous empty streams unless independently confirmed + fresh + healthy
    unconfirmed_empty = dv.evaluate_tick({}, {})
    assert unconfirmed_empty["ok"] is False
    assert unconfirmed_empty["action"] == "SAFE_HOLD"
    assert unconfirmed_empty["min_iou_3d"] == 0.0
    assert unconfirmed_empty["reason"] == "unconfirmed_empty_streams_possible_blackout"

    confirmed_empty = dv.evaluate_tick(
        {},
        {},
        empty_scene_confirmed=True,
        sensor_healthy=True,
        predictor_healthy=True,
        observed_at_s=100.0,
        now_s=100.05,
    )
    assert confirmed_empty["ok"] is True and confirmed_empty["action"] == "ALLOW"

    stale_obs = dv.evaluate_tick(
        {"o1": {"aabb": b1, "vel": (0.0, 0.0, 0.0)}},
        {"o1": {"aabb": b1, "vel": (0.0, 0.0, 0.0)}},
        observed_at_s=95.0,
        now_s=100.0,
        max_staleness_s=0.25,
    )
    assert stale_obs["ok"] is False and stale_obs["action"] == "SAFE_HOLD"
    assert "stale_observation" in stale_obs["reason"]

    missing_expected = dv.evaluate_tick({}, {}, empty_scene_confirmed=True, expected_min_objects=2)
    assert missing_expected["ok"] is False and missing_expected["action"] == "SAFE_HOLD"

    unhealthy = dv.evaluate_tick({}, {}, empty_scene_confirmed=True, sensor_healthy=False)
    assert unhealthy["ok"] is False and unhealthy["action"] == "SAFE_HOLD"


def test_worldspec_cli_smoke(tmp_path: Path):
    valid_p = tmp_path / "valid.xml"
    bad_p = tmp_path / "bad.xml"
    out_p = tmp_path / "healed.xml"
    payload_p = tmp_path / "drift.json"
    valid_p.write_text(VALID_MJCF, encoding="utf-8")
    bad_p.write_text(HEALABLE_MJCF, encoding="utf-8")
    payload_p.write_text(
        json.dumps({
            "fixture": {"fixture_id": "d1", "joint_type": "revolute", "q_min": 0.0, "q_max": 1.5, "material_class": "rigid"},
            "interaction": {"q_current": 0.1, "q_target": 0.5, "applied_force_n": 10.0, "min_pinch_distance_m": 0.2},
            "predicted": {"o1": {"aabb": [[0, 0, 0], [1, 1, 1]], "vel": [0, 0, 0]}},
            "observed": {"o1": {"aabb": [[0, 0, 0], [1, 1, 1]], "vel": [0, 0, 0]}},
        }),
        encoding="utf-8",
    )

    assert cli.main(["worldspec", "audit", str(valid_p), "--json"]) == 0
    assert cli.main(["worldspec", "audit", str(bad_p), "--json"]) == 2
    assert cli.main(["worldspec", "heal", str(bad_p), "--out", str(out_p), "--json"]) == 0
    assert out_p.is_file() and audit_worldspec_xml(out_p)["ok"] is True
    assert cli.main(["worldspec", "perturb", str(valid_p), "--count", "3", "--seed", "7", "--json"]) == 0
    assert cli.main(["worldspec", "drift-check", str(payload_p), "--json"]) == 0
