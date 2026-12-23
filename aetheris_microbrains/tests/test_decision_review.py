import hashlib
import json

import pytest
from aetheris_microbrains import cli
from aetheris_microbrains.core.bounded_recovery import BoundedRecoveryController
from aetheris_microbrains.core.deployment_evidence import DeploymentEvidenceLedger
from aetheris_microbrains.decision_review import (
    capture,
    capture_estimate,
    episode,
    outcomes,
    COMPONENTS,
)
from aetheris_microbrains.physics_preview import review_motion
from aetheris_microbrains.tests.test_temporal_decisions import COST, experiment


def closure(
    votes=(True,),
    change=None,
    external=False,
    pin=None,
    missing_provider=False,
    wrong_op=False,
):
    ledger = DeploymentEvidenceLedger()
    sources = {k: ("host", k) for k in ("maintenance", "sensor", "check")}
    for i, kind in enumerate(
        ["normal", "normal", "maintenance"] + ["post_repair_check"] * len(votes), 2
    ):
        role = {"normal": "sensor", "maintenance": "maintenance"}.get(kind, "check")
        obs = dict(
            kind=kind,
            subject="asset",
            scope="op",
            revision="v",
            clock="utc",
            mode="live",
            received_at_s=i,
            observed_at_s=i,
            complete=True,
            document_id="doc",
            check_id="functional",
        )
        if role == "check":
            obs["passed"] = votes[i - 5]
            obs.update(change or {})
        ledger.record(
            step_index=i,
            server="host",
            tool_name=role,
            raw_arguments={},
            forwarded=True,
            policy_decision="ALLOW",
            reason_code="test",
            timestamp_s=i,
            observation=obs,
        )
    b = BoundedRecoveryController(
        strict_close=dict(
            scope="op",
            revision="v",
            clock="utc",
            sources=sources,
            checks=["functional"],
        ),
        evidence_provider=None
        if missing_provider
        else lambda: (
            ledger,
            pin or ledger.verify_chain()["head_hash"],
            external,
        ),
    )
    args = dict(asset_id="asset", operation_id="op")
    b.record_outcome("repair", args, success=True, now_s=1)
    b.record_observation(
        "asset", dict(status="healthy", rms_velocity_mm_s=1.0, observed_at_s=4), now_s=4
    )
    if wrong_op:
        args["operation_id"] = "different"
    return b.evaluate_action("close_workorder", args, is_terminal_close=True, now_s=7)


def test_historical_review():
    from aetheris_microbrains.core.temporal_evidence import review_closure

    ledger = DeploymentEvidenceLedger()

    def add(i, kind):
        role = {"maintenance": "maintenance", "post_repair_check": "check"}.get(
            kind, "sensor"
        )
        ledger.record(
            step_index=i,
            server="host",
            tool_name=role,
            raw_arguments={},
            forwarded=True,
            policy_decision="ALLOW",
            reason_code="test",
            timestamp_s=i,
            observation=dict(
                subject="asset",
                scope="op",
                revision="v",
                clock="utc",
                mode="live",
                kind=kind,
                complete=True,
                received_at_s=i,
                observed_at_s=i,
                document_id="doc",
                check_id="functional",
                passed=True,
            ),
        )

    for i, k in enumerate(("normal", "normal", "maintenance", "post_repair_check"), 2):
        add(i, k)
    opts = dict(
        expected_head=ledger.verify_chain()["head_hash"],
        subject="asset",
        scope="op",
        revision="v",
        clock="utc",
        sources={k: ("host", k) for k in ("maintenance", "sensor", "check")},
        checks=["functional"],
        after_s=1,
        cutoff_s=5,
        max_age_s=20,
        external_observation=False,
    )
    before = review_closure(ledger, **opts)
    assert before["closure_supported"]
    add(6, "alarm")
    with pytest.raises(ValueError):
        review_closure(ledger, **opts)
    assert review_closure(ledger.pinned_prefix(opts["expected_head"]), **opts) == before


def test_close():
    assert closure()["allowed"]
    assert not closure(missing_provider=True)["allowed"]
    assert not closure(wrong_op=True)["allowed"]
    failed = closure((False,))
    assert not failed["allowed"] and failed["timeline"]["alarm"] == "cleared"
    assert closure((False, True))["timeline"]["checks"][0]["status"] == "CONFLICTING"
    for opts in (dict(votes=()), dict(pin="wrong"), dict(external=True)):
        assert not closure(**opts)["allowed"]


@pytest.mark.parametrize(
    "change",
    [
        dict(revision="wrong"),
        dict(received_at_s=9),
        dict(mode="replay"),
        dict(mode=None),
        dict(observed_at_s=1),
        dict(clock="other"),
        dict(external_observation=True),
    ],
)
def test_bad_provenance(change):
    assert not closure(change=change)["allowed"]


def test_stress():
    pytest.importorskip("numpy")
    e = dict(experiment(), min_progress=0.025)
    kw = dict(experiment=e, estimates={"idle": COST, "move": COST}, unit="USD")
    assert review_motion(**kw)["preview"]["eligible"] == ["move"]
    r = review_motion(
        **kw,
        regimes=[dict(delay_steps=5), dict(saturation=0.2), dict(dropout_steps=[2, 3])],
    )
    assert r["unstable"] and r["costs"]["selected"] is None
    assert r["stress"][0]["progress_error"]["move"] < 0
    assert r["preview"]["runs"]["idle"]["feasible"]


def record(path, *, external=False):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder

    with Recorder.open(path, metadata=dict(external_observation=external)) as rec:
        for i, status in enumerate(
            ("success", "failure", "pending", "conflict", "cancelled", "unobservable")
        ):
            key = dict(decision_id=str(i), operation_id="op")
            capture_estimate(
                rec,
                ledger_path=path.parent / "estimates.jsonl",
                **key,
                as_of_s=1,
                until_s=9,
                risk="low",
                gate_decision="allow",
                allowed=["a", "b"],
                estimates=dict(a=COST, b=dict(COST, compute=12)),
                unit="USD",
                price_revision="p1",
                evidence=["obs"],
                policy_revision="v",
                probability_source="fixture",
                purpose="inspection",
                rejections={"c": "policy"},
            )
            if status == "cancelled":
                capture(rec, "outcome", **key, status=status, at_s=3)
                continue
            capture(rec, "execution", **key, action="b", at_s=2)
            if status == "pending":
                continue
            y = dict(
                **key,
                action="b",
                at_s=3,
                status="failure" if status == "conflict" else status,
                handoff_ok=True,
                resolved=i == 0,
                unit="USD",
                price_revision="p1",
                actual=dict.fromkeys(COMPONENTS, 1) if i == 0 else {},
            )
            if i == 5:
                y.update(
                    status="success",
                    tool_result={
                        "items": [1],
                        "has_more": True,
                        "next_page": "2",
                        "complete": False,
                    },
                )
            capture(rec, "outcome", **y)
            capture(rec, "outcome", **y)
            if status == "conflict":
                capture(rec, "outcome", **dict(y, status="success"))
    return dict(
        root=str(path),
        expected_sha256=hashlib.sha256(
            (path / "events.jsonl").read_bytes()
        ).hexdigest(),
    )


def test_episodes(tmp_path, capsys):
    kw = record(tmp_path / "run")
    e = episode(**kw, decision_id="0")
    assert e["execution"]["action"] == "b" and e["recommendation"]["selected"] == "a"
    partial = episode(**kw, decision_id="5")
    assert (
        partial["status"] == "unobservable" and partial["blocker"] == "partial_result"
    )
    r = outcomes(**kw)
    g = r["groups"][0]
    assert (
        g["count"] == 6
        and g["followup_coverage"] == 2 / 6
        and g["statuses"]["conflicting"] == 1
    )
    assert (
        g["mae"]["compute"] == 11
        and g["priced_count"] == 1
        and g["incomplete_costs"] == 1
    )
    assert (
        g["failure_rate"] == 0.5
        and g["completion_rate"] == 0.5
        and g["handoff_rate"] == 1
    )
    assert (
        g["inspections"]["resolution_rate"] == 0.5
        and g["inspections"]["completed"] == 2
    )
    assert r["verified_savings"] is None
    p = tmp_path / "query.json"
    p.write_text(json.dumps(kw))
    assert cli.main(["decision-review", "outcomes", str(p)]) == 0
    assert json.loads(capsys.readouterr().out) == r
    with pytest.raises(ValueError):
        outcomes(**dict(kw, expected_sha256="bad"))
    with pytest.raises(ValueError):
        outcomes(**record(tmp_path / "foreign", external=True))


def test_probes():
    pytest.importorskip("numpy")
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.world import replay

    r = replay.run("go2", "analytical", tick=21, explain=True)
    assert r["divergence"]["counts"] == dict(
        matched=91, unresolved=13, fallback_reproduced=16
    )
    assert r["explanation"]["controlled_review"]["units"] == "Nm"
    signatures = r["explanation"]["admission_signatures"]
    assert len(signatures["effort_diff"]) == 4 and len(signatures["stack"]) == 1
    assert not signatures["causation_established"]
    rows = replay.panda_ablation("analytical", steps=12)
    assert len(rows) == 24 and not any(x["completed"] for x in rows)
