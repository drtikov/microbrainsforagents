import json
from copy import deepcopy
import pytest
import aetheris_microbrains as mb
from aetheris_microbrains import cli
from aetheris_microbrains.core.bounded_recovery import BoundedRecoveryController
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger
from aetheris_microbrains.core.meta_compute_router import MetaComputeRouter
from aetheris_microbrains.core.economics_ledger import (
    record_decision_estimate,
    summarize_savings,
)
from aetheris_microbrains.physics_preview import review_motion

ID = dict(subject="asset", scope="episode", revision="r1")
POLICY = dict(ID, source="sensor", maintenance_source="reviewer", clock="utc")


def event(i, kind):
    return dict(
        ID,
        event_id=str(i),
        kind=kind,
        clock="utc",
        mode="live",
        observed_at_s=i,
        received_at_s=i,
        source="reviewer" if kind == "maintenance" else "sensor",
        document_id="doc",
    )


def events():
    return [
        event(i, k)
        for i, k in enumerate(
            ("alarm", "disconnect", "connect", "normal", "normal", "maintenance")
        )
    ]


def timeline(rows, cutoff=5, **kwargs):
    return mb.recovery_timeline(rows, cutoff_s=cutoff, **dict(POLICY, **kwargs))


def test_as_of(tmp_path, capsys):
    rows = events()
    assert [timeline(rows, i)["alarm"] for i in range(6)] == [
        "active",
        "unknown",
        "unknown",
        "pending",
        "cleared",
        "cleared",
    ]
    assert timeline(rows, 2)["connection"] == "online"
    assert not timeline(rows, 4)["maintenance_documented"]
    assert timeline(rows)["recovery_supported"]
    assert timeline(rows, 3) == timeline(rows[:4], 3)
    assert timeline(rows[::-1]) == timeline(rows)
    rows[3]["received_at_s"] = 6
    assert not timeline(rows)["recovery_supported"]
    rows[3]["recorded_at_s"] = 7
    assert not timeline(rows, 6)["recovery_supported"]
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps(dict(POLICY, events=rows, cutoff_s=7)))
    assert cli.main(["decision-review", "timeline", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["recovery_supported"]


@pytest.mark.parametrize("mode", ["replay", "simulation"])
def test_mode(mode):
    rows = [dict(e, mode=mode) for e in events()]
    assert not timeline(rows)["fresh"]
    report = timeline(rows, mode=mode)
    assert report["alarm"] == "cleared" and not report["recovery_supported"]


def test_duplicate_expired_and_disconnected():
    rows = events()
    assert not timeline(rows, 500)["fresh"]
    assert not timeline(rows, after_s=3)["recovery_supported"]
    assert not timeline(rows, max_gap_s=0.5)["recovery_supported"]
    assert not timeline(rows[:4] + [rows[3], rows[5]])["recovery_supported"]
    assert timeline(rows + [dict(rows[4], kind="alarm")])["invalid"]
    assert not timeline(rows + [event(6, "disconnect")], 6)["recovery_supported"]
    assert not timeline(rows + [event(6, "alarm")], 6)["maintenance_documented"]
    assert not timeline(rows[:2] + rows[3:])["recovery_supported"]
    assert not timeline(rows[:4] + [dict(rows[4], clock="wrong"), rows[5]])[
        "recovery_supported"
    ]


def test_temporal_terminal_close():
    b = BoundedRecoveryController()
    b.record_outcome("repair", {}, success=True, now_s=1)
    b.record_observation(
        "asset", dict(status="healthy", rms_velocity_mm_s=1.0, observed_at_s=4), now_s=4
    )
    options = dict(POLICY)
    del options["subject"]

    def close(rows):
        return b.evaluate_action(
            "close_workorder",
            dict(asset_id="asset"),
            now_s=5,
            is_terminal_close=True,
            temporal=dict(options, events=rows),
        )

    assert not close(events()[:-1])["allowed"]
    assert close(events())["allowed"]


@pytest.mark.parametrize(
    "change", [dict(received_at_s=11), dict(mode="simulation"), dict(mode="replay")]
)
def test_claim_origin(change):
    ledger = DeploymentEvidenceLedger()
    ledger.record(
        step_index=1,
        server="s",
        tool_name="read",
        raw_arguments={},
        forwarded=True,
        policy_decision="ALLOW",
        reason_code="test",
        timestamp_s=10,
        observation=dict(
            ID,
            kind="post_repair_check",
            observed_at_s=9,
            complete=True,
            check_id="r",
            passed=True,
            **change,
        ),
    )
    r = ledger.verify_claims(
        [dict(ID, predicate="repair_verified", check_id="r")],
        now_s=10,
        max_age_s=3,
        expected_head=ledger.verify_chain()["head_hash"],
        trusted_sources={"repair_verified": [("s", "read")]},
    )
    assert not r["all_verified"]


COST = dict(
    compute=1,
    tokens=2,
    delay=3,
    human=4,
    downtime=5,
    failure=50,
    recovery=50,
    failure_probability=0.1,
    failure_upper=0.2,
)


def test_costs(tmp_path):
    opts = dict(gate_decision="allow", allowed=["a", "b", "unknown"], unit="USD")
    report = mb.compare_costs(
        dict(
            a=COST,
            b=dict(COST, compute=2, failure_upper=0.15),
            cheap=dict(COST, compute=0),
        ),
        **opts,
    )
    assert report["selected"] == "b"
    assert report["candidates"]["a"]["expected"] == 25
    assert report["candidates"]["a"]["conservative"] == 35
    assert report["excluded"] == {
        "cheap": "policy",
        "unknown": "missing_or_invalid_cost",
    }
    assert (
        mb.compare_costs({"a": dict(COST, human=float("nan"))}, **opts)["decision"]
        == "escalate"
    )
    assert (
        mb.compare_costs({}, **dict(opts, gate_decision="deny"))["decision"] == "deny"
    )
    path = tmp_path / "ledger"
    record_decision_estimate(report, ledger_path=path)
    assert json.loads(path.read_text())["event_kind"] == "decision_estimate"
    assert summarize_savings(ledger_path=path)["events"] == 0


def test_external():
    rows = events()
    rows[4]["external_observation"] = True
    assert not timeline(rows)["recovery_supported"]


def test_router():
    router = MetaComputeRouter()
    r = router.compare_costs(
        "task",
        risk="high",
        gate_decision="allow",
        estimates={k: dict(COST, failure_upper=0.9) for k in router.tiers},
    )
    assert (
        r["selected"] in router.allowed_tiers("high")
        and router.spent == 0
        and not router._post
    )
    assert (
        router.compare_costs("task", risk="low", gate_decision="deny", estimates={})[
            "selected"
        ]
        is None
    )


def experiment():
    agents = [
        dict(
            agent_id=k,
            position=[x, 0],
            velocity=[0, 0],
            radius=0.1,
            u_min=[-1, -1],
            u_max=[1, 1],
        )
        for x, k in enumerate("ab")
    ]
    state = dict(
        source="fixture",
        agents=agents,
        clock="test",
        mode="simulation",
        received_at_s=1,
        observed_at_s=1,
        recorded_at_s=1,
    )
    idle = {"a": [0, 0], "b": [0, 0]}
    return dict(
        state=state,
        actions={"idle": idle, "move": {"a": [0, 1], "b": [0, 1]}, "outside": idle},
        allowed=["idle", "move"],
        gate_decision="allow",
        cutoff_s=1,
        max_age_s=1,
        clock="test",
        mode="simulation",
        baseline="idle",
        goals={"a": [0, 1], "b": [1, 1]},
    )


def test_preview():
    pytest.importorskip("numpy")
    e = experiment()
    original = deepcopy(e)
    r = mb.preview_actions(**e)
    assert r == mb.preview_actions(**e) and e == original
    assert r["excluded"] == ["outside"] and r["runs"]["move"]["goal_error_delta"] < 0
    assert set(r["frontier"]) == {"idle", "move"}
    assert not mb.preview_actions(**dict(e, cutoff_s=3))["eligible"]
    assert not mb.preview_actions(**dict(e, gate_decision="deny"))["runs"]
    e["state"]["agents"][1]["position"] = [0.1, 0]
    review = review_motion(
        experiment=e, estimates={"idle": COST, "move": COST}, unit="USD"
    )
    assert not review["preview"]["eligible"] and review["costs"]["selected"] is None
