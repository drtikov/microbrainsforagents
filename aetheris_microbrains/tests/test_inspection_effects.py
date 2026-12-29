"""Cross-deployment recovery, independent exports and receiver vetoes."""

from contextlib import closing
import sqlite3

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
