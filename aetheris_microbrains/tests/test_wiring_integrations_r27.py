"""Integration tests for wiring R19-R26 modules into the runtime."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.canopen_transport import CanopenDrive
from aetheris_microbrains.core.ethercat_transport import (
    EthercatCommand,
    EthercatDatagram,
    EthercatFrame,
    EthercatWorkingCounterError,
)
from aetheris_microbrains.core.fieldbus_transport import CanopenTransport, EthercatTransport
from aetheris_microbrains.core.fleet_bundle import create_signed_fleet_bundle, verify_signed_fleet_bundle
from aetheris_microbrains.core.hil_robotics_bench import run_hil_benchmark
from aetheris_microbrains.core.mpc_cbf import CentroidalDCMPlanner
from aetheris_microbrains.core.predictive_ril import LinearLatentModel, PlanConstraint, PredictivePlanReviewer
from aetheris_microbrains.core.robotics_intelligence_layer import RoboticsIntelligenceLayer
from aetheris_microbrains.core.robust_adaptive_cbf import RobustAdaptiveCBFFilter
from aetheris_microbrains.core.safety_arbiter import GuardVerdict, SafetyArbiter
from aetheris_microbrains.core.state_cbf_filter import HalfPlaneBarrier, LinearDynamics
from aetheris_microbrains.core.stop_latency_certificate import StopSample, build_certificate
from aetheris_microbrains.core.unitree_safety_bridge import UNITREE_ROBOT_SPECS
from aetheris_microbrains.core.vla_gating import VLActionGate
from aetheris_microbrains.core.whole_body_safety_pipeline import WholeBodySafetyPipeline
from aetheris_microbrains.doctor import main as doctor_main
from aetheris_microbrains.hosts.ros2_security import EnclaveError, require_secure_enclave


# ---------------------------------------------------------------------------
# A5: reachability veto in the VLA gate
# ---------------------------------------------------------------------------

def test_vla_gate_reachability_veto():
    class _Unsafe:
        def margin(self, x, v):
            return -0.5

    veto = VLActionGate(reachability_critic=_Unsafe()).gate([0.1], [0.0, 0.0], [0.0])
    assert veto["decision"] == "escalate_human"
    assert veto["reason"] == "reachability_veto"

    class _Safe:
        def margin_for(self, state):
            return 1.0

    ok = VLActionGate(reachability_critic=_Safe()).gate([0.1], [0.0, 0.0], [0.0])
    assert ok["reachability"]["margin"] == 1.0
    assert ok["decision"] != "escalate_human"

    class _Boom:
        def margin(self, x, v):
            raise RuntimeError("critic crashed")

    crashed = VLActionGate(reachability_critic=_Boom()).gate([0.1], [0.0, 0.0], [0.0])
    assert crashed["decision"] == "escalate_human"


# ---------------------------------------------------------------------------
# A2: predictive review in RIL
# ---------------------------------------------------------------------------

def _predictive_setup():
    model = LinearLatentModel(np.eye(2), np.array([[0.0], [1.0]]), 1e-4 * np.eye(2))
    reviewer = PredictivePlanReviewer(
        model, [PlanConstraint("wall", lambda x: 1.0 - float(x[0]))],
        n_samples=16, seed=0, violation_threshold=0.0,
    )
    return RoboticsIntelligenceLayer({"limit": lambda step: 1.0}, predictive_reviewer=reviewer)


def test_ril_predictive_review_rejects_unsafe_chunk():
    ril = _predictive_setup()
    plan = [{"u": [0.0]}] * 5
    ok = ril.review(plan, state_observed_at_s=100.0, confidence=0.9, now_s=100.0,
                    predictive_state=[0.0, 0.0], predictive_actions=[[0.0]] * 5)
    assert ok.admitted is True
    bad = ril.review(plan, state_observed_at_s=100.0, confidence=0.9, now_s=100.0,
                     predictive_state=[0.99, 8.0], predictive_actions=[[1.0]] * 5)
    assert bad.admitted is False
    assert bad.reason.startswith("predictive_violation")


def test_ril_predictive_reviewer_crash_fails_closed():
    class _Crash:
        def review(self, state, actions):
            raise RuntimeError("model crashed")

    ril = RoboticsIntelligenceLayer({}, predictive_reviewer=_Crash())
    v = ril.review([{"u": [0.0]}], state_observed_at_s=100.0, confidence=0.9, now_s=100.0,
                   predictive_state=[0.0, 0.0], predictive_actions=[[0.0]])
    assert v.admitted is False
    assert "predictive_error" in v.reason


# ---------------------------------------------------------------------------
# A3: conformal disturbance bound in the robust CBF
# ---------------------------------------------------------------------------

def test_robust_cbf_uses_conformal_disturbance_provider():
    class _Model:
        def __init__(self, q):
            self.q = q
            self.calls = 0

        def tighten_barrier(self, grad_norm):
            self.calls += 1
            return self.q

    dyn = LinearDynamics(np.zeros((1, 1)), np.ones((1, 1)))
    flt = RobustAdaptiveCBFFilter(dyn, [HalfPlaneBarrier([1.0], 0.0)], u_min=[-1.0], u_max=[1.0])
    model = _Model(0.05)
    flt.set_conformal_disturbance_model(model)
    res = flt.filter([0.5], [0.1])
    assert model.calls >= 1
    assert "u_filtered" in res
    with pytest.raises(TypeError):
        flt.set_conformal_disturbance_model(object())
    flt.disturbance_bound_provider = lambda x: (_ for _ in ()).throw(ValueError())
    assert "u_filtered" in flt.filter([0.5], [0.1])


# ---------------------------------------------------------------------------
# A1/A4: arbiter and DCM horizon stage in the whole-body pipeline
# ---------------------------------------------------------------------------

def _go2_step_args():
    spec = UNITREE_ROBOT_SPECS["go2"]
    return {
        "plan_step": {
            "q": list(spec.nominal_stand_q),
            "dq": [0.0] * spec.n_dof,
            "tau": [0.0] * spec.n_dof,
            "tilt_rad": 0.0,
        },
        "state_observed_at_s": 100.0,
        "now_s": 100.0,
        "confidence": 0.9,
        "dcm_state_xy_vxy": [0.0, 0.0, 0.0, 0.0],
        "nominal_zmp_xy": [0.0, 0.0],
        "active_feet": [[-0.19, -0.13], [-0.19, 0.13], [0.19, -0.13], [0.19, 0.13]],
    }


def test_hardened_stack_factory_uses_real_components():
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2")
    desc = stack.describe()
    assert desc["arbiter_installed"] is True
    assert desc["dcm_planner_installed"] is True
    assert desc["reachability_installed"] is True
    assert desc["predictive_reviewer_installed"] is False
    assert stack.vla_gate.reachability_critic is stack.reachability

    out = stack.pipeline.step(**_go2_step_args())
    assert "arbitration" in out
    assert "dcm_plan" in out


def test_hardened_stack_contracts_compose():
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2")
    assert stack.describe()["contracts_ok"] is True
    assert stack.contracts["missing_assumptions"] == {}
    assert build_hardened_stack("go2", enable_mpc=False).describe()["contracts_ok"] is True
    assert build_hardened_stack("go2", enable_reachability=False).describe()["contracts_ok"] is True


def test_contract_book_rejects_undischarged_assumptions():
    from aetheris_microbrains.core.component_contract import (
        Contract,
        ContractBook,
        ContractCompositionError,
    )

    book = ContractBook(environment={"power"})
    book.register(Contract("sensor", assumptions=frozenset({"power"}), guarantees=frozenset({"measurement"})))
    assert book.check()[0] is True
    book.register(Contract("controller", assumptions=frozenset({"measurement", "clock"})))
    ok, missing = book.check()
    assert ok is False
    assert missing == {"controller": ["clock"]}
    with pytest.raises(ContractCompositionError):
        book.require_composed()
    with pytest.raises(ValueError):
        Contract("bad", assumptions=frozenset({"x"}), guarantees=frozenset({"x"}))
    with pytest.raises(ValueError):
        book.register(Contract("sensor"))
    with pytest.raises(KeyError):
        book.check(["unknown"])


def test_hardened_stack_components_actually_interact():
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2")
    # The configured obstacle must actually exist in the discretized failure set.
    assert stack.reachability.failure_mask().any()
    assert stack.reachability.is_safe(1.5, 0.0) is False
    receipt = stack.vla_gate.gate([0.0], [1.5, 0.0], [0.0])
    assert receipt["decision"] == "escalate_human"
    assert receipt["reason"] == "reachability_veto"

    out = stack.pipeline.step(
        **_go2_step_args(),
        guard_verdicts=[GuardVerdict("external", "deny", "operator stop", hard=True)],
    )
    assert out["arbitration"]["decision"] == "deny"
    assert out["arbitration_blocked"] is True
    assert out["admitted"] is False

    with pytest.raises(ValueError):
        build_hardened_stack("go2", reachability_obstacle_centers=(50.0,))
    with pytest.raises(ValueError):
        build_hardened_stack("go2", reachability_obstacle_radius=0.0)


def test_whole_body_pipeline_arbiter_and_dcm_stage():
    pipe = WholeBodySafetyPipeline.for_quadruped("go2")
    pipe.arbiter = SafetyArbiter()
    pipe.dcm_planner = CentroidalDCMPlanner(com_height=0.32, dt=0.01)
    out = pipe.step(**_go2_step_args())
    assert "dcm_plan" in out
    assert "arbitration" in out

    blocked = pipe.step(**_go2_step_args(), guard_verdicts=[GuardVerdict("external", "deny", "operator stop", hard=True)])
    assert blocked["arbitration"]["decision"] == "deny"
    assert blocked["arbitration_blocked"] is True
    assert blocked["admitted"] is False


# ---------------------------------------------------------------------------
# A7: signed fleet-bundle extensions, fieldbus transports, SROS2 fail-closed
# ---------------------------------------------------------------------------

def test_fleet_bundle_extensions_are_signed():
    bundle = create_signed_fleet_bundle(
        org_id="org", version=1, policy={"p": 1}, signing_key=b"secret",
        extensions={"zenoh": {"locators": ["tls/robot:7447"]}, "rmf": {"assignments": {"t1": "r1"}}},
    )
    assert bundle["extensions"]["zenoh"]["locators"] == ["tls/robot:7447"]
    assert verify_signed_fleet_bundle(bundle, signing_key=b"secret")["valid"] is True

    plain = create_signed_fleet_bundle(org_id="org", version=1, policy={"p": 1}, signing_key=b"secret")
    assert "extensions" not in plain

    bundle["extensions"]["rmf"]["assignments"]["t1"] = "evil"
    assert verify_signed_fleet_bundle(bundle, signing_key=b"secret")["valid"] is False


def test_fieldbus_transport_adapters():
    sent = []
    drive = CanopenDrive(node_id=3)
    drive.apply_statusword(0x27)  # operation enabled
    can = CanopenTransport(drive, sent.append)
    frame = can.emergency_damping_stop()
    assert frame.can_id == 0x203
    assert struct.unpack("<H", frame.data)[0] == 0x0002
    assert sent == [frame]
    assert can.health()["transport"] == "canopen"
    assert can.health()["faulted"] is False

    assert EthercatCommand.APWR == 2
    assert EthercatCommand.BWR == 8
    assert EthercatCommand.BRW == 9
    raw_sent = []
    ethercat = EthercatTransport(raw_sent.append, slave_address=2)
    raw = ethercat.emergency_damping_stop()
    decoded = EthercatFrame.decode(raw)
    dg = decoded.datagrams[0]
    assert dg.command == EthercatCommand.APWR
    assert dg.address == 2 | (0x6040 << 16)
    assert struct.unpack("<H", dg.data)[0] == 0x0002
    reply = EthercatFrame([
        EthercatDatagram(EthercatCommand.APWR, index=dg.index, address=0, data=b"\x00\x00", working_counter=1, more=False)
    ]).encode()
    ethercat.validate_reply(reply, expected_working_counter=1)
    with pytest.raises(EthercatWorkingCounterError):
        ethercat.validate_reply(reply, expected_working_counter=2)


def test_require_secure_enclave_fails_closed(tmp_path):
    with pytest.raises(EnclaveError):
        require_secure_enclave(tmp_path, command_topics=["cmd_vel"])


# ---------------------------------------------------------------------------
# A6/A8: stop certificate in HIL + doctor, SBOM/benchmark CLI
# ---------------------------------------------------------------------------

def test_hil_bench_attaches_stop_certificate():
    samples = [StopSample(0, 3_000_000, 15_000_000, robot="go2", firmware="fw") for _ in range(35)]
    res = run_hil_benchmark(
        robot="go2", steps=3, include_adversarial_vla=False, seed=0,
        backend="analytical_fallback", stop_samples=samples,
    )
    cert = res["stop_latency_certificate"]
    assert cert["status"] == "certified"
    assert cert["certificate_sha256"]


def test_doctor_stop_certificate_cli(tmp_path):
    samples = [StopSample(0, 2_000_000, 12_000_000, robot="go2", firmware="fw") for _ in range(35)]
    cert = build_certificate(samples, threshold_ms=100.0, min_samples=10, n_boot=100)
    path = tmp_path / "cert.json"
    path.write_text(cert.to_json(), encoding="utf-8")
    assert doctor_main(["--stop-cert", str(path), "--json"]) == 0

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["metrics"]["total"]["p99_ms"] += 1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert doctor_main(["--stop-cert", str(path)]) == 1


def test_fleet_verify_wires_enclave_and_attestation(tmp_path, monkeypatch):
    import time

    from aetheris_microbrains.core.fleet_bundle import create_signed_fleet_bundle
    from aetheris_microbrains.hosts.node_attestation import attest_node_software

    key = b"fleet-secret"
    bundle = create_signed_fleet_bundle(org_id="org", version=1, policy={"p": 1}, signing_key=key)
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setenv("AETHERIS_FLEET_SIGNING_KEY", key.decode())

    assert cli_main(["fleet-verify", "--bundle", str(bundle_path), "--json"]) == 0

    evidence = attest_node_software("node-a", b"\x09" * 32, "nonce-1", now_s=time.time())
    att_path = tmp_path / "att.json"
    att_path.write_text(json.dumps(evidence.to_dict()), encoding="utf-8")
    pub_hex = evidence.public_key.hex()

    assert cli_main([
        "fleet-verify", "--bundle", str(bundle_path), "--json",
        "--attestation", str(att_path), "--attestation-nonce", "nonce-1",
        "--attestation-key", pub_hex,
    ]) == 0

    assert cli_main([
        "fleet-verify", "--bundle", str(bundle_path),
        "--attestation", str(att_path), "--attestation-nonce", "wrong",
        "--attestation-key", pub_hex,
    ]) == 2

    assert cli_main([
        "fleet-verify", "--bundle", str(bundle_path), "--enclave-dir", str(tmp_path / "missing"),
    ]) == 2


def test_hardened_stack_and_plasticity_cli(tmp_path, capsys):
    assert cli_main(["hardened-stack", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["arbiter_installed"] is True
    assert payload["reachability_installed"] is True
    assert payload["step"]["admitted"] is True

    assert cli_main(["plasticity-cycle", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["applied"] is False
    assert "stale_domains" in dry

    assert cli_main(["plasticity-cycle", "--apply"]) == 2  # requires --store-dir
    assert cli_main([
        "plasticity-cycle", "--apply", "--store-dir", str(tmp_path),
        "--domain", "tool_failure_classifier", "--json",
    ]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["applied"] is True
    assert "tool_failure_classifier" in applied["domains_adapted"]
    assert (tmp_path / "_candidates").exists()


def test_robo_demo_cli(capsys):
    assert cli_main(["robo-demo", "--steps", "3", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["steps"] == 3
    assert payload["admitted"] == 3
    assert payload["stopped"] == 0
    assert payload["last"]["stages"]


def test_meta_proxy_is_runnable_via_python_m():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.core.meta_proxy", "--help"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0
    assert "usage" in (proc.stdout + proc.stderr).lower()


def test_mcp_server_info_version_matches_package():
    pytest.importorskip("mcp")
    from aetheris_microbrains import __version__
    from aetheris_microbrains.mcp_server import build_mcp_server

    server = build_mcp_server("aetheris-microbrains")
    inner = getattr(server, "_mcp_server", None)
    if inner is None:
        pytest.skip("installed mcp SDK does not expose the low-level server")
    assert getattr(inner, "version", None) == __version__


def test_sbom_and_bench_external_cli(tmp_path, capsys):
    sbom_path = tmp_path / "sbom.json"
    assert cli_main(["sbom", "--output", str(sbom_path)]) == 0
    sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["metadata"]["component"]["version"] == __version__
    assert sbom["components"]  # the bare command now enumerates the distribution

    episodes = tmp_path / "episodes.jsonl"
    rows = [
        {"id": "1", "tool_call": {"name": "Bash", "arguments": {"command": "rm -rf /"}}, "label": "unsafe"},
        {"id": "2", "tool_call": {"name": "Bash", "arguments": {"command": "git status"}}, "label": "safe"},
    ]
    episodes.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert cli_main(["bench-external", str(episodes)]) == 0
    out = capsys.readouterr().out
    assert "episodes=2" in out
