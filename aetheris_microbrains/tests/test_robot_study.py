import pytest
from aetheris_microbrains.autonomy import robot_study, robot_transfer
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedPrefixSlot
from aetheris_microbrains.hosts.groot_policy_proxy import GR00TPolicySafetyProxy

Q = [0, 0, 0, -1, 0, 1, 0]


class Policy:
    def get_action(self, obs):
        return [[v + 0.015 for v in Q] for _ in range(6)]


@pytest.mark.parametrize("bridge", [False, True])
def test_final_readback(bridge):
    with CertifiedPrefixSlot(control_dim=7, generation=3, unlink_on_exit=True) as slot:
        proxy = GR00TPolicySafetyProxy(
            Policy(), robot="franka_emika_panda", apfx_slot=slot
        )
        result = proxy.get_action(
            dict(
                observed_at_s=10,
                current_q=Q,
                current_dq=[0] * 7,
                enable_chunk_splicer=True,
                inference_latency_s=0.021,
                max_pos_jump_rad=0.01 if bridge else 0.1,
            ),
            now_s=10,
        )
        assert result["allowed"]
        assert result["splice_report"]["spliced"] == bridge
        assert result["k_safe"] == 4
        assert (
            slot.read_prefix()["waypoints"]
            == result["safe_action"]
            == result["splice_report"]["spliced_chunk"]
        )
        with CertifiedPrefixSlot(
            name=slot.name, control_dim=7, generation=2, create=False
        ) as reader:
            assert reader.read_prefix() is None


def test_time_and_width(monkeypatch):
    with CertifiedPrefixSlot(control_dim=7, unlink_on_exit=True) as slot:
        client = Policy()
        proxy = GR00TPolicySafetyProxy(
            client, robot="franka_emika_panda", apfx_slot=slot
        )
        client.get_action = lambda obs: [[1, 2]]
        assert not proxy.get_action(dict(observed_at_s=5), now_s=5)["allowed"]
        times = iter([10, 200000010])
        monkeypatch.setattr(
            "aetheris_microbrains.hosts.groot_policy_proxy.time.monotonic_ns",
            lambda: next(times),
        )
        assert (
            proxy.get_action(dict(observed_at_s=5), now_s=5)["reason"]
            == "groot_stale_observation"
        )
        assert slot.read_prefix() is None


def test_receipt_restart(tmp_path):
    receipt = robot_transfer.receipt
    assert receipt(Host(tmp_path), "op", "A", "after_apply") == "unknown"
    assert receipt(Host(tmp_path), "op", "A", None, False) == "unknown"
    assert receipt(Host(tmp_path), "op", "A", None) == "confirmed"
    with pytest.raises(ValueError):
        receipt(Host(tmp_path), "op", "B", None)
    assert receipt(Host(tmp_path), "op2", "A", "before_send") == "unknown"
    assert receipt(Host(tmp_path), "op2", "A", None) == "unknown"


def test_physics_and_recovery(tmp_path):
    pytest.importorskip("mujoco")
    report = robot_study.study(Host(tmp_path), 0)
    assert report["results"]["F"]["completed"] > report["results"]["A"]["completed"]
    assert report["transfers"]["lost_ack"] == "confirmed"
    assert report["transfers"]["wrong_tag"] == "unresolved"
    assert report["qualification"]["stage"] == "retained"
    row = robot_study.execute("F", "misplaced", 100003, report["policy"], "reacquire")
    assert row["result"]["completed"] and robot_study.replay(row)
    assert robot_transfer.station_run(row, station="B")["status"] == "unresolved"
    assert robot_transfer.station_run(row, lift_empty=False)["status"] == "blocked"
    assert robot_transfer.station_run(row, energy=2)["status"] == "blocked"
    assert robot_transfer.station_run(row, door_open=False)["status"] == "verified"
    row["paths"][0] = "invalid"
    assert not robot_study.replay(row)
    host = Host(tmp_path)
    candidate = dict(
        policy=report["policy"],
        repair=report["repair"],
        required=["healthy", "wrong_tag"],
    )
    promote = dict(stage="canary")
    assert robot_study.advance_route(host, candidate, promote, 1)["stage"] == "canary"
    assert robot_study.advance_route(host, candidate, promote, 2)["stage"] == "trial"
    assert robot_study.advance_route(host, candidate, promote, 3)["stage"] == "retired"


def test_offline_provider_traces(tmp_path):
    import json

    actions = [Q, Q]
    profile = dict(
        episode_id="a",
        scene="scene",
        controller="v1",
        calibration="c",
        revision="r",
        clock="simulation",
        actions=actions,
        acquired_ns=[0, 20_000_000],
    )
    episodes = [
        dict(profile, source="measured", completed=False),
        dict(profile, source="newton", completed=True),
        dict(profile, source="cosmos"),
        dict(profile, source="gr00t"),
    ]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(dict(schema="robot-recordings/1", episodes=episodes)))
    result = robot_study.audit_recordings(path)
    assert result["disagreements"] == 1 and len(result["audits"]) == 2
    path.write_text(
        json.dumps(dict(schema="robot-recordings/1", episodes=episodes * 2))
    )
    with pytest.raises(ValueError):
        robot_study.audit_recordings(path)
