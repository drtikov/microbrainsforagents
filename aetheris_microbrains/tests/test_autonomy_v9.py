"""Hardware-free conformance checks, including dependency-free CLI subprocesses."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from copy import deepcopy
import pytest

from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_missions import mission
from aetheris_microbrains.autonomy.robot_evidence import (
    trace,
    supported,
    record,
)
from aetheris_microbrains.autonomy.supervisor_v9 import cycle
from aetheris_microbrains.autonomy.robot_trials_v9 import study, ARMS
from aetheris_microbrains.autonomy.inspection_transfer import (
    inventory_visit,
    manipulation_prefix,
    handoff,
    Resource,
    compare_engines,
)
from aetheris_microbrains.hosts import isaac_inspection as sim
from aetheris_microbrains.hosts.inspection_hil import Gateway
from aetheris_microbrains.hosts.jetson_orin_runtime import EdgeHealth
from aetheris_microbrains.hosts.cosmos_edge import validate_hint

PROFILE = "inspection-replay"


def cli(tmp_path, *args):
    cmd = "from aetheris_microbrains.cli import main; import sys;sys.exit(main(['autonomy',*sys.argv[1:]]))"
    proc = subprocess.run(
        [sys.executable, "-S", "-c", cmd, *args, "--json"],
        capture_output=True,
        text=True,
        env=dict(os.environ, AETHERIS_STATE_DIR=str(tmp_path)),
        timeout=60,
    )
    return proc.returncode, json.loads(proc.stdout)


def test_dependency_free_cli_and_offline(tmp_path):
    code, info = cli(tmp_path, "robot-inventory")
    assert code == 0 and info["available"] and not info["hardware_required"]
    code, result = cli(tmp_path, "supervisor-v9", "--once")
    assert code == 0 and result["consistent"] and result["verified"] == 7
    rows = {r["case"]: r for r in result["missions"]}
    assert rows["clear"]["views"] == ["front"]
    assert rows["glare"]["views"] == ["front", "right"]
    assert rows["stale"]["views"] == ["front", "refresh"]
    assert rows["delayed"]["discarded_hints"] and rows["pressure"]["discarded_hints"]
    for case in ("ambiguous", "revoked", "conflict", "shared_drift"):
        assert rows[case]["state"] == "abstained"
    for case in ("disconnect", "reset", "gap"):
        assert rows[case]["state"] == "isolated"
    code, audit = cli(
        tmp_path,
        "robot-trace-v9",
        "--offline",
        "--mission",
        rows["lost_ack"]["mission"],
    )
    assert code == 0 and audit["consistent"]
    assert cli(tmp_path, "robot-trace-v9", "--offline", "--mission", "absent")[0] == 1
    code, unavailable = cli(
        tmp_path, "supervisor-v9", "--profile", "isaac-inspection", "--once"
    )
    assert code == 2 and "isaacsim" in unavailable["missing"]


def test_resume_after_receiver_commit(tmp_path):
    host = Host(tmp_path)
    script = """
import os,sys
from aetheris_microbrains.autonomy.robot_missions import mission, Orders
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.hosts.isaac_inspection import Replay
apply = Orders.apply
def crash(self, op, data):
    apply(self, op, data)
    os._exit(13)
Orders.apply = crash
mission(Host(sys.argv[1]), "inspection-replay", Replay, 22, "lost_ack")
"""
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script, str(tmp_path)], timeout=30
    )
    assert proc.returncode == 13
    result = mission(Host(tmp_path), PROFILE, None, 22, "lost_ack")
    assert result["state"] == "verified" and result["reason"] == "receipt_reconciled"
    key = result["mission"]
    assert trace(host, key)["consistent"]
    with closing(sqlite3.connect(tmp_path / "v9-orders.sqlite")) as db, db:
        assert db.execute("SELECT COUNT(*) FROM orders").fetchone() == (1,)
        db.execute("UPDATE orders SET asset='other'")
    assert not trace(host, key)["consistent"]


def test_interrupt_after_request_never_repeats(tmp_path):
    class Interrupted(sim.Replay):
        def observe(self, request):
            raise SystemExit(14)

    host = Host(tmp_path)
    with pytest.raises(SystemExit):
        mission(host, PROFILE, Interrupted, 8, "glare")
    assert mission(host, PROFILE, None, 8, "glare")["state"] == "isolated"


def test_reconstructed_evidence_rejects_rewritten_feedback(tmp_path):
    host = Host(tmp_path)
    r = mission(host, PROFILE, sim.Replay, 2, "glare")
    audit = trace(host, r["mission"])
    c = dict(
        mission=r["mission"],
        profile=PROFILE,
        deployment=audit["deployment"],
        asset=r["asset"],
    )
    assert supported(c, audit["observations"])
    assert not supported(c, audit["observations"][1:])
    for section, key, value in [
        ("applied", "pose", "right"),
        ("frame", "asset", "other"),
        ("reference", "calibration", "lens-1"),
        ("frame", "seq", 3),
        ("frame", "epoch", "old"),
        ("frame", "uncertainty_ms", 90),
        ("reference", "value", False),
    ]:
        rows = deepcopy(audit["observations"])
        row = rows[-1]
        row["response"][section][key] = value
        row["flight"] = record(row["request"], row["response"])
        assert not supported(c, rows)
    with host.registry.transaction(True) as db:
        db.execute(
            "DELETE FROM mission_events WHERE stream=? AND seq=1", (r["mission"],)
        )
    with pytest.raises(ValueError):
        trace(host, r["mission"])


def test_study_is_paired_and_cannot_promote_fixture(tmp_path):
    report = study(Host(tmp_path), PROFILE, 0)
    assert report["test_registry_restored"]
    assert report["consistent"] and set(report["scores"]) == set(ARMS)
    assert all(v["assigned"] == len(sim.CASES) for v in report["scores"].values())
    assert report["decision"] == dict(
        stage="retained", reason="insufficient_independent_families", families=1
    )
    assert report["scores"]["A"]["verified"] < report["scores"]["B"]["verified"]


def test_optional_batch_and_prediction_contracts():
    from aetheris_microbrains.hosts.cosmos_edge import forecast_score
    from aetheris_microbrains.hosts.cosmos_osmo_bridge import inspection_workflow

    image = "worker@sha256:" + "1" * 64
    steps = inspection_workflow(image)["workflow"]["tasks"]
    assert "--once" in steps[0]["command"] and "resources" not in steps[0]
    assert steps[1]["depends_on"] == ["supervisor-v9"]
    assert (
        inspection_workflow(image, "isaac-inspection")["workflow"]["tasks"][0][
            "resources"
        ]["gpu"]
        == 1
    )
    row = dict(
        family="pump",
        observed_source="simulator",
        split="heldout",
        resolved=True,
        persistence=0,
        paired=None,
        cosmos=0.5,
    )
    scores = forecast_score([row])
    assert (
        scores[0]["wrong_confident"] == 1
        and scores[1]["coverage"] == 0
        and scores[2]["brier"] == 0.25
    )
    with pytest.raises(ValueError):
        forecast_score([dict(row, observed_source="generated")])


def test_jazzy_transport_rejects_duplicate_producer():
    topic = "/inspection/view"
    publisher = dict(topic=topic, qos_reliability="RELIABLE")
    node = dict(name="aetheris_safety_controller", publishers=[publisher])
    graph = dict(composable_container=dict(use_intra_process_comms=True, nodes=[node]))
    manifest = dict(
        sim.Replay(1, "clear").manifest,
        profile="isaac-inspection",
        engine="isaacsim",
        scene_hash="s",
        runtime="mock",
        device="mock",
        power_profile="mock",
        conformance_hash="mock",
        transport="nitros",
        ros_distro="jazzy",
        interface="position",
        graph=graph,
        producer=node["name"],
    )
    sim.admit("isaac-inspection", manifest)
    node["publishers"].append(publisher)
    with pytest.raises(ValueError):
        sim.admit("isaac-inspection", manifest)


def test_optional_provider_only_on_explicit_selection(monkeypatch, tmp_path):
    class Provider(sim.Replay):
        def __init__(self, *args):
            super().__init__(*args)
            self.manifest.update(
                profile="isaac-inspection",
                engine="isaacsim",
                scene_hash="fixture",
                runtime="mock",
                device="mock",
                transport="mock",
                power_profile="mock",
                conformance_hash="mock",
            )

    class Point:
        name = "isaac-inspection"
        value = "fixture:Provider"

        def load(self):
            return Provider

    monkeypatch.setattr(sim, "entry_points", lambda **kw: [Point()])
    monkeypatch.setenv("AETHERIS_INSPECTION_PROVIDER", "fixture:Provider")
    monkeypatch.setattr(
        sim, "inventory", lambda profile: dict(packages=dict(isaacsim=True))
    )
    assert sim.backend(PROFILE) is sim.Replay
    assert sim.backend("isaac-inspection") is Provider
    result = cycle(Host(tmp_path), "isaac-inspection", 5)
    assert result["consistent"] and result["verified"] == 7


def test_gateway_owner_sequence_and_epoch():
    gateway = Gateway(sim.Replay)
    session = "0" * 32
    m = gateway.handle(session, "start", dict(seed=3, case="clear"))
    req = dict(
        seq=1,
        asset="pump-3",
        pose="front",
        epoch=m["epoch"],
        issued_ms=1000,
        action="front",
    )
    with pytest.raises(ValueError):
        gateway.handle("1" * 32, "observe", req)
    with pytest.raises(ValueError):
        gateway.handle(session, "observe", dict(req, epoch="old"))
    assert gateway.handle(session, "observe", req)["frame"]["asset"] == "pump-3"
    with pytest.raises(ValueError):
        gateway.handle(session, "observe", req)
    gateway.handle(session, "close", {})


def test_mutual_tls_loopback(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    import datetime
    import ipaddress
    import threading
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from aetheris_microbrains.hosts.inspection_hil import Client, gateway_server

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(minutes=5))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    (tmp_path / "cert").write_bytes(cert.public_bytes(pem))
    (tmp_path / "key").write_bytes(
        key.private_bytes(
            pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    for var, filename in (("CA", "cert"), ("CERT", "cert"), ("KEY", "key")):
        monkeypatch.setenv("AETHERIS_HIL_" + var, str(tmp_path / filename))
    with gateway_server(("127.0.0.1", 0), sim.Replay) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv(
                "AETHERIS_HIL_HOST", "127.0.0.1:" + str(server.server_port)
            )
            client = Client(4, "clear")
            packet = client.observe(
                dict(
                    seq=1,
                    asset="pump-4",
                    pose="front",
                    epoch=client.manifest["epoch"],
                    issued_ms=1000,
                    expires_ms=1150,
                    action="front",
                )
            )
            assert packet["frame"]["asset"] == "pump-4"
            client.close()
        finally:
            server.shutdown()
            worker.join(timeout=3)


def test_advisory_only_and_recovery_window():
    h = EdgeHealth()
    sample = dict(free_mb=2048, temperature_c=56, frame_gap_ms=3, throttled=False)
    assert not h.observe(dict(sample, free_mb=100))
    assert not h.observe(sample) and not h.observe(sample)
    assert h.observe(dict(sample, probe_ok=True))
    frame = dict(epoch="1", pose="left", asset=None, seq=1, calibration="c")
    hint = dict(frame, latency_ms=1, view="right")
    assert validate_hint(hint, frame) == "right"
    for field in ("epoch", "seq", "pose", "asset", "calibration", "latency_ms", "view"):
        assert validate_hint(dict(hint, **{field: "bad"}), frame) is None


def test_transfer_requires_independent_evidence_and_current_map():
    route = dict(cells=[(0, 0), (0, 1)], generation=4)
    snapshot = dict(
        generation=4,
        localized=True,
        cells={(0, 0): "free", (0, 1): "free"},
        origin=(0, 0),
        shelf_pose=(0, 1),
        shelf="s",
        item="box",
    )
    cam = dict(count=2, item="box", source="camera")
    visit = dict(
        generation=4,
        stopped=True,
        pose=(0, 1),
        shelf="s",
        camera=cam,
        scale=dict(cam, source="gauge"),
    )
    assert inventory_visit(route, snapshot, visit)
    assert not inventory_visit(route, dict(snapshot, generation=5), visit)
    assert not inventory_visit(route, dict(snapshot, cells={}), visit)
    assert not inventory_visit(route, snapshot, dict(visit, scale=cam))
    r = Resource()
    gen = r.request("a", 0)
    assert r.enter("a", gen, 1)

    def transfer(lineage):
        return handoff(
            r,
            "a",
            gen,
            "b",
            2,
            {"c1"},
            lineage,
            connected=True,
            empty=True,
            settled=True,
        )

    assert transfer({"c1"}) is None and transfer({"c2"}) == 2


def test_simulated_manipulation_and_comparison():
    profile = dict(
        embodiment="arm",
        decoder="v1",
        joints=["j"],
        limits=[(-1, 1)],
        units="rad",
        generation=1,
        frame="base",
        gripper="open",
        horizon=2,
        margin_mm=10,
        max_force_n=8,
    )
    chunk = dict(profile, actions=[[0.3], [0.4]], transform="w")
    scene = dict(
        generation=1,
        transform="w",
        contact=False,
        intervened=False,
        overhead="a",
        wrist="b",
        age_ms=5,
        clearance_mm=20,
        gripper_known=True,
        force_n=3,
    )
    assert manipulation_prefix(chunk, profile, scene) == (0.3,)
    for key, value in [
        ("generation", 2),
        ("contact", True),
        ("transform", "old"),
        ("clearance_mm", 0),
    ]:
        with pytest.raises(ValueError):
            manipulation_prefix(chunk, profile, dict(scene, **{key: value}))
    left = dict(
        scene="s",
        intent="x",
        engine="a",
        contact_order=[1],
        ranking=[1],
        dwell_ms=2,
        slip_mm=1,
        action_error=0,
    )
    assert compare_engines(
        left,
        dict(left, engine="b", slip_mm=3),
        dict(dwell_ms=1, slip_mm=1, action_error=0.5),
    )["incident"]
