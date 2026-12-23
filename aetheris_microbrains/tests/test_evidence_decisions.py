from types import SimpleNamespace
import pytest
import aetheris_microbrains as mb
from aetheris_microbrains.core.bounded_recovery import (
    BoundedRecoveryController,
    BoundedRecoveryPolicy,
)
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger
from aetheris_microbrains.core.tool_result_integrity import score_handoff


@pytest.mark.parametrize(
    "level,route",
    [
        ("agent", "operator"),
        ("evaluator", "second_evaluator"),
        ("ground_truth", "independent_review"),
    ],
)
def test_review(level, route):
    kw = dict(
        level=level,
        policy="ALLOW",
        calibration_id="heldout",
        failures=0,
        samples=200,
        evidence_complete=True,
    )
    assert mb.assess_deferral(**kw)["decision"] == "KEEP_POLICY"
    assert mb.assess_deferral(**dict(kw, policy="DENY"))["decision"] == "DENY"
    assert mb.assess_deferral(**dict(kw, samples=5))["route"] == route
    assert (
        mb.assess_deferral(**dict(kw, samples=50000, failures=9000))["route"] == route
    )
    assert (
        mb.assess_deferral(**dict(kw, failures=None), retries_left=1)["decision"]
        == "COLLECT"
    )
    assert (
        mb.assess_deferral(**kw, ensemble=SimpleNamespace(abstention_triggered=True))[
            "route"
        ]
        == route
    )
    with pytest.raises(ValueError):
        mb.assess_deferral(**kw, loss={})


def test_completeness():
    report = mb.inspect_result(
        dict(items=list(range(10)), services={"a": True}),
        expected_count=100,
        services=["a", "b"],
    )
    assert report["completeness_score"] == 0.1 and not report["complete"]
    assert score_handoff(report, report["handoff"])["score"] == 1
    assert score_handoff(report, {})["score"] == 0
    assert not mb.inspect_result(dict(samples=None), required_fields=["samples"])[
        "complete"
    ]
    assert not mb.inspect_result(
        dict(completed_steps=["a"]), expected_steps=["a", "b"]
    )["complete"]
    assert mb.inspect_result(dict(items=[], total=0))["complete"]
    assert not mb.inspect_result(dict(ok=True))["evidence_sufficient"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(partial=True),
        dict(isError=True),
        {},
        None,
        dict(ok=False),
        dict(truncated=True),
    ],
)
def test_mutation_never_retried(tmp_path, bad):
    b = BoundedRecoveryController(state_path=tmp_path / "recovery.json")
    r = b.record_outcome("close", {}, success=True, is_terminal_close=True, result=bad)
    assert r["state"] == "ESCALATED_TO_HUMAN"
    assert r["integrity"]["next_step"] == "operator_review"
    assert not b.evaluate_action("write", {}, is_mutation=True)["allowed"]


def test_page_budget(tmp_path):
    opts = dict(
        state_path=tmp_path / "recovery.json",
        policy=BoundedRecoveryPolicy(max_attempts=2),
    )
    b = BoundedRecoveryController(**opts)
    out = b.record_outcome(
        "read", {}, success=True, result=dict(next_cursor="secret"), is_mutation=False
    )
    assert out["integrity"]["next_step"] == "fetch_next_page"
    assert "secret" not in opts["state_path"].read_text()
    assert not b.evaluate_action("write", {}, is_mutation=True)["allowed"]
    b = BoundedRecoveryController(**opts)
    out = b.record_outcome(
        "read",
        {"cursor": "secret"},
        success=True,
        result=dict(items=[1]),
        is_mutation=False,
    )
    assert out["integrity"]["complete"] and not b.snapshot()["incomplete_reads"]
    b.record_outcome(
        "read", {}, success=True, result=dict(truncated=True), is_mutation=False
    )
    out = b.record_outcome(
        "read", {}, success=True, result=dict(truncated=True), is_mutation=False
    )
    assert out["state"] == "ESCALATED_TO_HUMAN"


IDENTITY = dict(subject="device1", scope="episode", revision="r1")


def record(ledger, kind, **data):
    return ledger.record(
        step_index=len(ledger.records),
        server="observer",
        tool_name="inspect",
        raw_arguments={},
        observation=dict(IDENTITY, observed_at_s=10, complete=True, kind=kind, **data),
        forwarded=True,
        policy_decision="ALLOW",
        reason_code="test",
        timestamp_s=10,
    )


def verify(ledger, predicate, **kw):
    claim = dict(IDENTITY, predicate=predicate, **kw)
    return ledger.verify_claims(
        [claim],
        trusted_sources={predicate: [("observer", "inspect")]},
        expected_head=ledger.verify_chain()["head_hash"],
        now_s=12,
        max_age_s=3,
    )["claims"][0]


def test_claims():
    ledger = DeploymentEvidenceLedger()
    record(ledger, "command", value=[0, 0, 0], units="m")
    assert (
        verify(ledger, "position_reached", target=[0, 0, 0], units="m", tolerance=0.1)[
            "status"
        ]
        == "UNSUPPORTED"
    )
    record(ledger, "measured_position", value=[0, 0, 0], units="m")
    assert (
        verify(ledger, "position_reached", target=[0, 0, 0], units="m", tolerance=0.1)[
            "status"
        ]
        == "VERIFIED"
    )
    record(ledger, "test_report", tests=["passed"] * 10)
    assert verify(ledger, "tests_passed", expected_count=100)["status"] == "UNSUPPORTED"
    assert verify(ledger, "tests_passed", expected_count=10)["status"] == "VERIFIED"
    record(ledger, "test_report", tests=["failed"] * 10)
    assert (
        verify(ledger, "tests_passed", expected_count=10)["route"]
        == "independent_review"
    )
    record(ledger, "work_order_closed", passed=True, check_id="pump")
    assert verify(ledger, "repair_verified", check_id="pump")["status"] == "UNSUPPORTED"
    record(ledger, "post_repair_check", passed=False, check_id="pump")
    assert (
        verify(ledger, "repair_verified", check_id="pump")["status"] == "CONTRADICTED"
    )


def test_measurement_trust():
    ledger = DeploymentEvidenceLedger()
    entry = record(ledger, "measurement", metric="temperature", value=10, units="C")
    claim = dict(
        IDENTITY,
        predicate="measurement_in_range",
        metric="temperature",
        min=5,
        max=15,
        units="C",
    )
    opts = dict(
        expected_head=ledger.verify_chain()["head_hash"],
        now_s=11,
        max_age_s=2,
        trusted_sources={"measurement_in_range": [("observer", "inspect")]},
    )
    assert mb.verify_claims(ledger, [claim], **opts)["all_verified"]
    for change in (dict(now_s=15), dict(expected_head="old"), dict(trusted_sources={})):
        assert not mb.verify_claims(ledger, [claim], **dict(opts, **change))[
            "all_verified"
        ]
    for change in (dict(revision="r2"), dict(units="K"), dict(after_s=11)):
        assert not mb.verify_claims(ledger, [dict(claim, **change)], **opts)[
            "all_verified"
        ]
    entry["observation"]["value"] = 11
    assert not mb.verify_claims(ledger, [claim], **opts)["chain_verified"]


def test_recovery_review_only_tightens():
    b = BoundedRecoveryController()
    b.record_observation(
        "x",
        dict(asset_id="x", rms_velocity_mm_s=5.1, status="anomaly", observed_at_s=10),
        now_s=10,
    )

    def assess(calibration, physical=False):
        return b.evaluate_action(
            "update_workorder",
            {"asset_id": "x"},
            is_mutation=True,
            now_s=11,
            calibration=calibration,
            is_physical_actuation=physical,
        )

    assert assess(None)["allowed"]
    tiny = dict(samples=5, failures=0, evidence_complete=True, calibration_id="v1")
    assert assess(tiny)["decision"] == "escalate"
    assert assess(dict(tiny, samples=200), True)["decision"] == "deny"


def test_cursor_is_bound_to_attempt():
    b = BoundedRecoveryController()
    b.record_outcome(
        "page", {}, result={"next_cursor": "expected"}, success=True, is_mutation=False
    )
    report = b.record_outcome(
        "page",
        {"cursor": "other"},
        result={"items": [1]},
        success=True,
        is_mutation=False,
    )
    assert "cursor_mismatch" in report["integrity"]["gaps"]
    assert report["state"] == "ESCALATED_TO_HUMAN"
