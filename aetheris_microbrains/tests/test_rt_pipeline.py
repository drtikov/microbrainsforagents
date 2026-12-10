"""Tests for the composed aetheris-rt reference pipeline."""

from __future__ import annotations

import uuid

import numpy as np
import pytest

from aetheris_microbrains.core.esdf_corridor_cbf import VoxelESDFGrid
from aetheris_microbrains.core.rt_pipeline import AetherisRTPipeline
from aetheris_microbrains.core.shm_sensorimotor_bus import SharedMemorySensorimotorBus
from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

SPEC = UNITREE_ROBOT_SPECS["go2"]
STAGES = [
    "freshness", "esdf_cbf", "iso15066", "mode_crossfade",
    "health", "asup_transport", "actuation_clamp", "flight_recorder",
]


def _grid() -> VoxelESDFGrid:
    """A wall at x = 0.5 in a 10^3 grid of 0.1 m voxels."""
    points = np.array([[0.5, y * 0.1, z * 0.1] for y in range(10) for z in range(10)])
    return VoxelESDFGrid.from_point_cloud(points, origin=(0.0, 0.0, 0.0), voxel_size=0.1, grid_shape=(10, 10, 10))


def _kwargs(**overrides):
    base = dict(
        position=[0.9, 0.5, 0.5],
        velocity=[0.1, 0.0, 0.0],
        tau_nominal=[0.0] * SPEC.n_dof,
        q=list(SPEC.nominal_stand_q),
        dq=[0.0] * SPEC.n_dof,
        projected_gravity_xyz=[0.0, 0.0, -1.0],
        observed_at_s=100.0,
        now_s=100.0,
    )
    base.update(overrides)
    return base


def test_safe_tick_runs_every_stage():
    pipe = AetherisRTPipeline("go2", esdf_grid=_grid())
    res = pipe.step(**_kwargs())
    assert res.admitted is True
    assert res.stop_reason == ""
    assert [s.name for s in res.stages] == STAGES
    assert len(res.action) == SPEC.n_dof
    assert np.all(np.isfinite(res.action))
    assert np.max(np.abs(res.action)) <= np.max(SPEC.tau_max) + 1e-9
    assert pipe.recorder.total_recorded >= 1


def test_torque_is_clamped_to_unitree_limits():
    pipe = AetherisRTPipeline("go2")
    huge = [10.0 * float(t) for t in SPEC.tau_max]
    res = pipe.step(**_kwargs(tau_nominal=huge))
    assert res.admitted is True
    assert np.allclose(res.action, np.asarray(SPEC.tau_max, dtype=float))


def test_stale_state_stops_with_finite_damping():
    pipe = AetherisRTPipeline("go2")
    res = pipe.step(**_kwargs(observed_at_s=0.0))
    assert res.admitted is False
    assert res.stop_reason.startswith("stale_state")
    assert np.all(np.isfinite(res.action))
    assert next(s for s in res.stages if s.name == "actuation_clamp").status == "damping_stop"


def test_esdf_collision_stops():
    pipe = AetherisRTPipeline("go2", esdf_grid=_grid(), robot_radius_m=0.15)
    res = pipe.step(**_kwargs(position=[0.52, 0.5, 0.5]))
    assert res.admitted is False
    assert "esdf" in res.stop_reason
    assert np.all(np.isfinite(res.action))


def test_human_too_close_stops():
    pipe = AetherisRTPipeline("go2")
    res = pipe.step(**_kwargs(velocity=[0.5, 0.0, 0.0], human_distance_m=0.0))
    assert res.admitted is False
    assert "iso15066" in res.stop_reason


def test_motor_disconnect_forces_damping_mode():
    pipe = AetherisRTPipeline("go2")
    res = pipe.step(**_kwargs(disconnect_mask=1))
    assert res.admitted is False
    assert res.degraded is True
    assert res.mode == "damping"
    assert res.stop_reason.startswith("mode_fault")


def test_health_quarantine_stops():
    pipe = AetherisRTPipeline("go2")
    for _ in range(4):
        pipe.health.record_failure("rt_pipeline", now_s=100.0)
    res = pipe.step(**_kwargs())
    assert res.admitted is False
    assert res.stop_reason == "health_quarantined"


def test_no_esdf_grid_is_skipped_explicitly():
    pipe = AetherisRTPipeline("go2")
    res = pipe.step(**_kwargs())
    assert res.admitted is True
    assert next(s for s in res.stages if s.name == "esdf_cbf").status == "skipped"


def test_invalid_input_fails_closed():
    pipe = AetherisRTPipeline("go2")
    res = pipe.step(**_kwargs(position=[float("nan"), 0.0, 0.0]))
    assert res.admitted is False
    assert res.stop_reason == "invalid_input"
    assert np.all(np.isfinite(res.action))


def test_shm_bus_publish():
    name = f"aetheris_rt_test_{uuid.uuid4().hex}"
    bus = SharedMemorySensorimotorBus(
        name, state_dim=SPEC.n_dof, control_dim=SPEC.n_dof, capacity=4, unlink_on_exit=True,
    )
    try:
        pipe = AetherisRTPipeline("go2", bus=bus)
        res = pipe.step(**_kwargs())
        assert res.admitted is True
        stage = next(s for s in res.stages if s.name == "asup_transport")
        assert stage.status == "ok"
        assert stage.detail["shm_published"] is True
        latest = bus.read_latest()
        assert latest is not None
    finally:
        bus.close()
        bus.unlink()


def test_pipeline_parameter_validation():
    with pytest.raises(KeyError):
        AetherisRTPipeline("robot-that-does-not-exist")
    with pytest.raises(ValueError):
        AetherisRTPipeline("go2", max_state_age_ms=float("nan"))
