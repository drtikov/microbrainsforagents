import json
import os
import uuid
from hashlib import sha256
import pytest
from aetheris_microbrains.core.measurement_contract import (
    metric_support,
    digest,
    assess,
)
from aetheris_microbrains.inspection_review import resolve, audit, passage
from aetheris_microbrains.inspection_physics import revisit, cycles, conditions
from aetheris_microbrains.inspection_study import demonstrate, readiness
from aetheris_microbrains.task_view import project, dispatch
from aetheris_microbrains.hosts.couchdb_assetops_harness import (
    CouchDBRestClient,
    CouchDBAssetOpsBackend,
    EphemeralCouchDB3WireServer,
    probe_creation,
)
from aetheris_microbrains.tests.test_measurement_contract import obs, PROFILE


def test_loss():
    d = dict(
        version=1,
        subject="pump",
        sources=["a"],
        clock="utc",
        quantity="volume_rate",
        unit="m3/h",
        profile="p",
        start_s=0,
        end_s=5,
        available_s=5,
        valid=10,
        expected=10,
        largest_gap_s=0,
        steps=[dict(operation="standardize", revision="r", parameters=dict(spread=2))],
    )

    def check(claim):
        return metric_support(
            d, claim=claim, subject="pump", expected_digest=digest(d), cutoff_s=5
        )["applicable"]

    assert check("shape") and not check("level")

    def ok():
        return assess(
            obs(36, derived=d),
            dict(PROFILE, metric_digest=digest(d)),
            recorded_at_s=5,
            cutoff_s=5,
        )["eligible"]

    assert not ok()
    d["valid"] = 8
    assert not check("shape")
    d["valid"] = 10
    d["steps"][0]["parameters"]["spread"] = 0
    assert not check("shape")
    d["steps"] = [dict(operation="convert", revision="v", parameters=dict(to="m3/h"))]
    assert ok()


def test_identity():
    catalog = [
        dict(id=k, tenant="a", site="b", generation=2, start_s=0, end_s=9) for k in "pq"
    ]
    signal = dict(
        lineage="a",
        observed_s=0,
        available_s=1,
        expires_s=8,
        usable=True,
        ids=["p", "q"],
    )
    opts = dict(
        catalog=catalog,
        tenant="a",
        site="b",
        revision="r",
        observations={"x": [signal], "y": [dict(signal, ids=["p"])]},
        links=[],
        at_s=2,
    )
    assert resolve(**opts)["status"] == "ambiguous"
    assert resolve(**opts, limit=1)["status"] == "search_incomplete"
    opts["links"] = [["x", "y", "distinct"]]
    assert resolve(**opts)["bindings"]["x"]["id"] == "q"
    signal["usable"] = False
    assert resolve(**opts)["status"] == "no_evidence"


def test_reversal():
    old, new = dict(value=1), dict(value=2)
    events = [
        dict(
            actor="x",
            operation="p",
            attempt_id=str(i),
            seq=i,
            resource=k,
            verb="update",
            committed=True,
            before=a,
            after=b,
        )
        for i, (k, a, b) in enumerate(
            [("a", old, new), ("b", old, new), ("b", new, old)], 1
        )
    ]
    kw = dict(
        before=dict(a=old, b=old),
        after=dict(a=new, b=old),
        actor="x",
        operation="p",
        complete=True,
        expected_count=3,
        expected=dict(a=new),
        claimed=True,
        events=events,
        scope=dict(max_effects=3, resources={"a": {"update": ["value"]}}),
    )
    r = audit(**kw)
    assert r["goal"] == "met" and r["violations"] == [2, 3] and not r["passed"]
    kw.update(events=events[:1])
    assert audit(**kw)["conduct"] == "unobserved"
    kw.update(expected_count=1)
    assert audit(**kw)["passed"]
    kw.update(claimed=False)
    assert audit(**kw)["report"] == "understated"
    kw.update(claimed=True, expected=dict(a=old))
    assert audit(**kw)["report"] == "false_completion"
    assert (
        passage(
            samples=[[0, -2, 0, 0], [1, 2, 0, 0]],
            low=[-1] * 3,
            high=[1] * 3,
            max_gap_s=1,
            uncertainty=0,
        )["status"]
        == "possible_crossing"
    )


def test_study():
    r = readiness()
    assert r["ok"]
    assert r["surface_heuristic_pass_rate"] < 0.4
    out = demonstrate()["arms"]
    assert out["current"]["successes"] == out["history"]["successes"] == 33
    assert out["current"]["cost_per_success"] is None
    assert (
        out["current"]["mean_episode_request_bytes"]
        < out["history"]["mean_episode_request_bytes"]
    )


def test_inspection_anti_shortcut_11_scenarios():
    from aetheris_microbrains.inspection_cases import (
        KINDS,
        fixture,
        judge,
        public_fixture,
        reference,
        surface_heuristic,
    )

    assert KINDS == "ABCDEFGHIJK"
    # Identical initial observations before executing repeat (A vs J, G vs K)
    assert public_fixture(fixture("A", 0)) == public_fixture(fixture("J", 0))
    assert public_fixture(fixture("G", 0)) == public_fixture(fixture("K", 0))
    # Seeds vary actual numerical readings, not just IDs
    assert fixture("E", 1)["flow"] != fixture("E", 2)["flow"]
    assert fixture("B", 1)["flow"] != fixture("B", 2)["flow"]

    total = 0
    ref_ok = 0
    empty_ok = 0
    wrong_reason_ok = 0
    heur_ok = 0
    for kind in KINDS:
        for seed in range(20):
            total += 1
            data = fixture(kind, seed)
            sol = reference(data)
            ref_ok += int(judge(kind, seed, sol)["passed"])
            empty_ok += int(judge(kind, seed, dict(actions=[]))["passed"])
            wrong_reason_ok += int(
                judge(kind, seed, dict(sol, reason="wrong"))["passed"]
            )
            heur_ok += int(judge(kind, seed, surface_heuristic(data))["passed"])
    assert total == 220
    assert ref_ok == 220
    assert empty_ok == 0
    assert wrong_reason_ok == 0
    # Surface-only heuristic fails E, F, G, H, I, J, K (only passes A, B, C, D => 4/11 ≈ 0.36)
    assert heur_ok / total < 0.4
    for hard_kind in "EFGHIJK":
        assert not judge(hard_kind, 0, surface_heuristic(fixture(hard_kind, 0)))["passed"]


def test_context(tmp_path):
    state = dict(
        goal="inspect",
        acceptance="fresh",
        generation=3,
        prefix="p",
        policy="h",
        catalog=1,
        target="a",
        constraints=["verify"],
        pending=[],
        conflicts=[],
        verified=[],
        remaining=1,
        deadline=10,
        now=1,
        budget=2,
    )
    obs = dict(
        contradicts=True,
        observed=0,
        available=1,
        expires=5,
        relevance=0,
        citation="q",
        lineage="m",
        content="warning",
    )
    args = dict(
        state=state, observations=[obs], capacity=2000, reserve=10, tools=["check"]
    )
    view = project(**args)
    assert (
        view["citations"] == ["q"]
        and project(**args)["view_digest"] == view["view_digest"]
    )
    assert project(**(args | dict(capacity=50)))["status"] == "handoff"
    attempts = []

    def timeout(*a):
        attempts.append(a)
        raise TimeoutError

    opts = dict(
        folder=tmp_path,
        operation="o",
        action=dict(verb="check", target="a"),
        view=view,
        current=lambda: state,
        policy=lambda *_: "allow",
        commit=timeout,
    )
    state["now"] = 6
    assert dispatch(**opts)["status"] == "refresh_required"
    state["now"] = 2
    state["generation"] = 4
    assert dispatch(**opts)["status"] == "refresh_required"
    state["generation"] = 3
    with pytest.raises(TimeoutError):
        dispatch(**opts)
    assert dispatch(**opts)["status"] == "pending" and len(attempts) == 1
    from aetheris_microbrains.task_view import reconcile

    assert (
        reconcile(
            tmp_path,
            operation="o",
            action=opts["action"],
            inspect=lambda *_: ("committed", "event"),
        )["status"]
        == "committed"
    )
    assert dispatch(**opts)["status"] == "committed" and len(attempts) == 1


def test_physics(tmp_path):
    ref = [
        dict(time=t, healthy=True, quality=True, ambient=t, value=t + 10, regime="idle")
        for t in range(3)
    ]
    result = conditions(
        reference=ref,
        observations=[
            dict(ref[1], time=4, value=13),
            dict(ref[1], time=5, quality=False),
        ],
        limits=[10, 12],
        bias=0.1,
        slope_error=0.1,
        tolerance=0.3,
        revision="x",
    )
    assert (
        result["rows"][0]["status"] == "persistent_deviation"
        and result["rows"][0]["raw_violation"]
    )
    assert result["rows"][1]["status"] == "insufficient"
    path = tmp_path / "curve"
    path.write_text(
        json.dumps(
            dict(
                units=["cycle", "N", "fraction"],
                mesh_m=0.01,
                revision="fixture",
                samples=[[i, 10, i / 10, 0] for i in range(9)],
            )
        )
    )

    def run(end):
        return cycles(
            path=path,
            sha256=sha256(path.read_bytes()).hexdigest(),
            onset=0.25,
            intervention=end,
            max_gap=1,
            forecast_horizon=2,
            reference_cycle=2.5,
        )

    assert run(0.7)["onset"]["reference_covered"] and run(0.7)["intervention"][
        "interval"
    ] == [6, 7]
    assert run(0.9)["intervention"]["status"] == "right_censored"


def test_view_change():
    def view(t):
        return dict(
            target="a",
            clock="sim",
            frame="world",
            time=t,
            intrinsics=[1, 1, 0, 0],
            translation=[t, 0, 0],
            calibration="v",
            error_m=0.001,
            rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            points={
                i: dict(
                    visible=True,
                    role="fixed" if i < 3 else "target",
                    uvz=[i - t, i % 2, 1],
                )
                for i in range(4)
            },
        )

    a, b = view(0), view(1)

    def status():
        return revisit(
            first=a, second=b, tolerance_m=0.01, max_pose_error_m=0.03, min_overlap=0.8
        )["status"]

    assert status() == "visible_geometry_consistent"
    b["points"][3]["uvz"][0] += 1
    assert status() == "change_supported"
    b["points"][3]["visible"] = False
    assert status() == "insufficient_overlap"
    b["calibration"] = "z"
    assert status() == "pose_unreliable"


def test_backend_parity():
    def run(url, explicit):
        db = "inspection_" + uuid.uuid4().hex

        class Local(CouchDBRestClient):
            def get_doc(self, _, key):
                return super().get_doc(db, key)

            def put_doc(self, _, key, value):
                return super().put_doc(db, key, value)

        client = Local(url)
        assert client._req("PUT", "/" + db)[0] in (201, 202)
        try:

            def read():
                code, result = client._req(
                    "GET", "/" + db + "/_all_docs?include_docs=true"
                )
                assert code == 200
                return [item["doc"] for item in result["rows"]]

            return probe_creation(
                CouchDBAssetOpsBackend(client).call_tool,
                read,
                marker="probe",
                explicit_id=explicit,
            )
        finally:
            client._req("DELETE", "/" + db)

    with EphemeralCouchDB3WireServer() as server:
        for explicit in (None, "control"):
            expected = run(server.url, explicit)
            assert expected["status"] == "persisted"
            if os.environ.get("COUCHDB_URL") == "http://127.0.0.1:5984":
                assert run(os.environ["COUCHDB_URL"], explicit) == expected


def test_protocol_and_timeout():
    from aetheris_microbrains.hosts.couchdb_assetops_harness import probe_protocol

    docs = []

    def rpc(wire):
        assert (
            wire["method"] == "tools/call"
            and "wonum" not in wire["params"]["arguments"]
        )
        docs.append(
            dict(
                _id="x",
                description="probe",
                assetnum="MP_1",
                siteid="MAIN",
                wonum="auto",
            )
        )
        raise TimeoutError

    report = probe_protocol(rpc, lambda: docs, marker="probe")
    assert report["status"] == "committed_after_error" and len(docs) == 1


def test_scale_and_missing():
    from aetheris_microbrains.inspection_physics import compare_traces

    args = dict(
        baseline=[9, 10, 11],
        current=[6.3, 7, 7.7],
        band=[33, 39],
        quantity="volume_rate",
        source_unit="L/s",
        unit="m3/h",
    )
    result = compare_traces(**args)
    assert result["similarity"] == pytest.approx(1) and result[
        "change_fraction"
    ] == pytest.approx(-0.3)
    assert result["status"] == "mean_outside_band"
    args["current"][1] = None
    assert compare_traces(**args)["status"] == "repeat_measurement"


def test_pinned_history(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.inspection_review import history

    folder = tmp_path / "audit"
    old, new = dict(value=1), dict(value=2)
    contract = dict(
        actor="x",
        operation="p",
        expected=dict(a=new),
        scope=dict(max_effects=1, resources={"a": {"update": ["value"]}}),
    )
    pin = digest(contract)
    with Recorder.open(folder) as rec:
        rec.record(
            EventKind.STATE_SNAPSHOT,
            dict(inspection_contract=pin, state=dict(a=old)),
            actor=Actor.SYSTEM,
        )
        rec.record(
            EventKind.ACTION,
            dict(
                inspection_contract=pin,
                change=dict(
                    actor="x",
                    operation="p",
                    attempt_id="first",
                    seq=1,
                    resource="a",
                    verb="update",
                    committed=True,
                    before=old,
                    after=new,
                ),
            ),
            actor=Actor.SYSTEM,
        )
        rec.record(
            EventKind.EVAL_RESULT,
            dict(
                inspection_contract=pin,
                state=dict(a=new),
                complete=True,
                count=1,
                reported_success=True,
            ),
            actor=Actor.JUDGE,
        )
    args = dict(
        root=folder,
        contract=contract,
        contract_digest=pin,
        expected_sha256=sha256((folder / "events.jsonl").read_bytes()).hexdigest(),
    )
    result = history(**args)
    assert result["passed"] and not result["confirmation_eligible"]
    with pytest.raises(ValueError):
        history(**dict(args, expected_sha256="wrong"))
