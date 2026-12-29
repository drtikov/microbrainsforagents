"""Cross-deployment recovery, independent exports and receiver vetoes."""

from contextlib import closing
import sqlite3
import sys

import pytest

from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_evidence import (
    Orders,
    export_bundle,
    verify_bundle,
    trace,
)
from aetheris_microbrains.autonomy.robot_missions import mission
from aetheris_microbrains.autonomy.robot_qualification import family_components
from aetheris_microbrains.autonomy.verification import digest
from aetheris_microbrains.hosts.isaac_inspection import Replay
from aetheris_microbrains.core.independent_scenario_verifier import revision_changes


class Upgraded(Replay):
    def __init__(self, *args):
        super().__init__(*args)
        self.manifest["revision"] = "fixture/2"

    def observe(self, request):
        raise AssertionError("repeated movement")


def test_lost_receipt_then_upgrade(tmp_path, monkeypatch):
    host = Host(tmp_path)
    apply = Orders.apply

    def crash(receiver, op, data):
        apply(receiver, op, data)
        raise SystemExit(13)

    monkeypatch.setattr(Orders, "apply", crash)
    with pytest.raises(SystemExit):
        mission(host, "inspection-replay", Replay, 22, "lost_ack", generation=1)
    for gen in (2, 3):
        recovered = mission(
            host, "inspection-replay", Upgraded, 22, "lost_ack", generation=gen
        )
        assert recovered["prior_execution"] and recovered["state"] == "verified"
    key = recovered["mission"]
    bundle = export_bundle(host, key)
    assert len(bundle["history"]) == 1 and verify_bundle(bundle, digest(bundle))
    bundle["history"] *= 2
    assert not verify_bundle(bundle, digest(bundle))
    with closing(sqlite3.connect(tmp_path / "v9-orders.sqlite")) as db, db:
        db.execute("UPDATE orders SET asset='other'")
        db.execute("UPDATE orders SET asset='pump-22'")
    assert not trace(host, key)["consistent"]


def test_current_receipt_requires_receiver_history(tmp_path):
    host = Host(tmp_path)
    result = mission(host, "inspection-replay", Replay, 4, "clear")
    key = result["mission"]
    assert trace(host, key)["consistent"]
    with closing(sqlite3.connect(tmp_path / "v9-orders.sqlite")) as db, db:
        db.execute("DROP TABLE order_changes")
    assert not trace(host, key)["consistent"]


def test_stale_writer_rejected_before_commit(tmp_path):
    host = Host(tmp_path)
    first, second = [Orders(host, "execution", "pump") for _ in range(2)]
    first.fence("intent", 1)
    second.fence("intent", 2)
    payload = dict(asset="pump", mission="execution", version=1, expected_version=0)
    with pytest.raises(PermissionError):
        first.apply("op", payload)
    assert not second.history()
    second.apply("op", payload)
    assert len(second.history()) == 1


def test_legacy_orphan_binding_recovers_on_upgrade(tmp_path):
    from aetheris_microbrains.autonomy.mission_store import Journal
    from aetheris_microbrains.autonomy.robot_missions import deployment_id

    host = Host(tmp_path)
    journal = Journal(host)
    intent = digest(
        ["pump-order/1", "inspection-replay", "pilot", 3, "clear", "C", "close", 0]
    )
    old_deployment = deployment_id(Replay(3, "clear").manifest, {})
    orphan = digest(["inspection/2", intent, old_deployment])
    journal.append(intent, None, "bound", execution=orphan)

    class Replacement(Replay):
        def __init__(self, *args):
            super().__init__(*args)
            self.manifest["revision"] = "fixture/2"

    result = mission(host, "inspection-replay", Replacement, 3, "clear")
    assert result["state"] == "verified" and result["mission"] != orphan
    assert journal.read(orphan)[0][0]["kind"] == "superseded"
    with pytest.raises(ValueError, match="stale mission generation"):
        journal.append(orphan, None, "inspection")


def test_bundle_replays_authority_and_requires_complete_pairs(tmp_path):
    host = Host(tmp_path)
    result = mission(host, "inspection-replay", Replay, 4, "clear")
    bundle = export_bundle(host, result["mission"])
    assert verify_bundle(bundle, digest(bundle))
    bundle["effects"][0]["request"]["audience"] = "other"
    assert not verify_bundle(bundle, digest(bundle))
    bundle["events"].pop(-2)
    head = None
    for seq, event in enumerate(bundle["events"]):
        head = digest([bundle["mission"], seq, head, event])
    bundle["head"] = head
    assert not verify_bundle(bundle, digest(bundle))
    malformed = {"schema": "inspection-receipt/1", "events": [None]}
    assert not verify_bundle(malformed, digest(malformed))


def test_verify_bundle_commits_to_expected_issuer_and_subject(tmp_path):
    host = Host(tmp_path)
    result = mission(host, "inspection-replay", Replay, 4, "clear")
    bundle = export_bundle(host, result["mission"])
    pin = digest(bundle)
    assert verify_bundle(bundle, pin, expected_issuer="fixture", expected_subject="observer")
    assert not verify_bundle(bundle, pin, expected_issuer="other-issuer")
    assert not verify_bundle(bundle, pin, expected_subject="other-subject")
    assert not verify_bundle(bundle, pin, expected_issuer="", expected_subject="observer")
    assert not verify_bundle(bundle, pin, expected_issuer="fixture", expected_subject="")


def test_initialization_transaction_rolls_back_binding(tmp_path):
    from aetheris_microbrains.autonomy.mission_store import Journal

    journal = Journal(Host(tmp_path))
    journal.append("occupied", None, "inspection")
    with pytest.raises(ValueError, match="stale mission generation"):
        journal.append_batch(
            ("intent", None, "bound", {"execution": "occupied"}),
            ("occupied", None, "inspection", {}),
        )
    assert journal.read("intent") == ([], None)


def test_python_hil_fallback_refuses_nonfinite_slack():
    from aetheris_microbrains.core.hil_robotics_bench import (
        _stdlib_dykstra_cbf_or_brake,
    )

    nominal = [2.0] * 4
    bounds = [3.0] * 4
    minimum = [-3.0] * 4
    velocity = [0.0] * 4
    extreme = sys.float_info.max
    good = [0.0] * 4
    bad = [extreme, extreme, -extreme, -extreme]
    assert _stdlib_dykstra_cbf_or_brake(
        [good], [-1.0], nominal, minimum, bounds, velocity, max_iters=0
    )["verified_safe"]
    rejected = _stdlib_dykstra_cbf_or_brake(
        [good, bad], [-1.0, 0.0], nominal, minimum, bounds, velocity, max_iters=0
    )
    assert not rejected["verified_safe"] and rejected["backup_engaged"]


def test_transitive_family_components():
    rows = [
        dict(root="a", ancestry=["design"]),
        dict(root="b", ancestry=["design", "sensor"]),
        dict(root="c", ancestry=["sensor"]),
        dict(root="d", ancestry=["unrelated"]),
    ]
    components = family_components(rows)
    assert components["a"] == components["b"] == components["c"] != components["d"]
    with pytest.raises(ValueError):
        family_components(rows + [dict(root="unknown")])


def test_restored_or_deleted_neighbor_is_visible():
    before = {"order": ("a", 1, "before"), "neighbor": ("b", 1, "unchanged")}
    after = {"order": ("a", 2, "after"), "neighbor": ("b", 3, "unchanged")}
    assert revision_changes(before, after) == {"order": 1, "neighbor": 2}
    del after["neighbor"]
    assert revision_changes(before, after)["neighbor"] is None


def test_optional_provider_interoperability(monkeypatch):
    pytest.importorskip("cryptography")
    from aetheris_microbrains.core import ed25519_and_uri_guard as ed

    seed = bytes(range(32))
    message = b"inspection-receipt/1"
    expected = ed.ed25519_sign_python(seed, message)
    public = ed.ed25519_public_key_python(seed)
    monkeypatch.setenv("AETHERIS_ED25519_PROVIDER", "cryptography")
    assert ed.ed25519_public_key_from_seed(seed) == public
    assert ed.ed25519_sign(seed, message) == expected
    assert ed.ed25519_verify(public, message, expected)
    assert not ed.ed25519_verify(public, message + b".", expected)
    monkeypatch.setenv("AETHERIS_ED25519_PROVIDER", "missing")
    with pytest.raises(ValueError):
        ed.ed25519_sign(seed, message)
