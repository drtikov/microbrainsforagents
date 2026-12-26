"""Regression checks for service, local fallback and model lifecycle parity."""

import asyncio
import json

import pytest

from aetheris_microbrains import doctor, model_registry
from aetheris_microbrains.core import microbrain_telemetry as mt
from aetheris_microbrains.core.conformal_safety import split_quantile
from aetheris_microbrains.core.vla_gating import ConformalActionGate
from aetheris_microbrains.evolution import dsh_microbrain_client as dsh


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("yaml")
    from aetheris_microbrains.core import microbrain_server as service

    monkeypatch.delenv("AETHERIS_ALLOW_DYNAMIC_BRAIN_CREATE", raising=False)
    monkeypatch.setenv("AETHERIS_MAX_CACHED_BRAINS", "4")
    monkeypatch.setattr(service, "_brain_cache", {})
    monkeypatch.setattr(mt, "_telemetry_singleton", mt.MicrobrainTelemetry(
        tmp_path / "events.jsonl", tmp_path / "report.json"
    ))
    return service


def test_real_model_intent_telemetry_and_retirement(server):
    registry = asyncio.run(server._discover_brains())
    assert registry["intent_classifier"]["weight_file"]
    assert "code_complexity" not in registry
    result = asyncio.run(server.classify_intent(server.IntentRequest(text="fix bug", top_k=2)))
    assert (result.source, result.intent) == ("microbrain", "debug")
    assert len(result.alternatives) == 2
    assert all(r["intent"] != result.intent for r in result.alternatives)
    assert result.alternatives[0]["confidence"] >= result.alternatives[1]["confidence"]
    assert server._load_brain("intent_classifier") is server._load_brain("neuro_fast_intent_classifier")
    assert len(server._brain_cache) == 1
    tel = mt.get_microbrain_telemetry()
    report = tel.generate_dashboard()
    assert report.total_events == 1 and report.verified_events == 0
    assert report.conformal_empirical_coverage is report.expected_calibration_error is None
    assert report.status == "insufficient_evidence"
    assert "fix bug" not in tel.log_path.read_text(encoding="utf-8")
    metrics = asyncio.run(server.prometheus_metrics()).body.decode()
    assert "microbrain_inference_latency_ms" in metrics
    assert "microbrain_conformal_coverage" not in metrics
    assert "N/A" in asyncio.run(server.telemetry_dashboard()).body.decode()
    model_registry.set_retired("neuro_fast_intent_classifier", True)
    with pytest.raises(server.HTTPException) as exc:
        asyncio.run(server.load_brain_endpoint("intent_classifier"))
    assert exc.value.status_code == 404 and not server._brain_cache


def test_missing_model_never_caches_accelerator(server, monkeypatch):
    monkeypatch.setattr(server, "_accelerator", object())
    with pytest.raises(server.HTTPException) as exc:
        asyncio.run(server.load_brain_endpoint("missing_model"))
    assert exc.value.status_code == 404 and not server._brain_cache
    assert "missing_model" not in model_registry.discover()


def test_telemetry_excludes_missing_labels_and_corrupt_rows(server):
    tel = mt.get_microbrain_telemetry()
    name = 'line\n"quoted"\\'
    tel.record_event(name)
    tel.record_event(name, confidence=0.8, passed_conformal=True, verified_accurate=False)
    row = json.loads(tel.log_path.read_bytes().splitlines()[0])
    with tel.log_path.open("ab") as log:
        for bad in (dict(domain=[]), dict(latency_ms=float("nan")), dict(verified_accurate="false")):
            log.write(json.dumps({**row, **bad}).encode() + b"\n")
        log.write(b"\xff\n")
    report = tel.generate_dashboard()
    assert report.total_events == 2 and report.verified_events == 1
    assert report.expected_calibration_error == 0.8
    assert report.conformal_empirical_coverage == 0
    metrics = asyncio.run(server.prometheus_metrics()).body.decode()
    assert r'line\n\"quoted\"\\' in metrics
    assert "microbrain_inference_latency_ms" not in metrics


def test_offline_worker_uses_same_checks_and_order_as_service(server):
    client = dsh.DSHMicrobrainClient(dsh.MicrobrainConfig(enabled=False))
    for code in ("def f(): pass", "def (", "return 1"):
        opts = dict(code=code, strict_mode=True)
        remote = asyncio.run(server.validate_code(server.ValidationRequest(**opts)))
        assert not remote.success and not client.validate_code(**opts).success
    assert not client.validate_code("def (", check_syntax=False).success
    batch = [{"id": 0}, {"id": 1, "code": "x=1"}, {"id": 2, "code": "def test_ok(): assert True"}]
    remote = asyncio.run(server.prefilter_candidates(server.PrefilterRequest(candidates=batch, max_results=1)))
    local = client.prefilter_candidates(batch, max_results=1)
    assert local.total_count == remote.total_count == 3
    assert local.results[0]["candidate_id"] == remote.results[0].candidate_id == "2"
    assert local.results[0]["score"] == remote.results[0].score
    assert not client.prefilter_candidates(batch[:1], threshold=0).results[0]["passed"]


def test_fallback_opt_out(monkeypatch):
    monkeypatch.setenv("MICROBRAIN_FALLBACK_CPU", "0")
    monkeypatch.setenv("MICROBRAIN_ENABLED", "1")
    client = dsh.DSHMicrobrainClient()

    def offline(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(client, "_request", offline)
    assert not client.validate_code("x=1").success
    assert client.prefilter_candidates([{"code": "x=1"}]).status == "error"
    with pytest.raises(OSError):
        client.classify_intent("fix bug")


def test_order_statistic_and_stale_calibration():
    assert split_quantile([0.6, 0.1, 0.22, 0.4], 0.4) == 0.4
    gate = ConformalActionGate()
    gate.calibrate([0.123456] * 30)
    assert not gate.check(0.12346)["allowed"]
    assert not gate.check(-1)["allowed"]
    for invalid in (float("inf"), float("nan"), -1, 2, True):
        gate.calibrate([0.5] * 30)
        with pytest.raises(ValueError):
            gate.calibrate([invalid])
        assert not gate.check(0.1)["allowed"]
    gate.calibrate([0.5] * 30)
    gate.calibrate([])
    assert not gate.check(0.1)["allowed"]


def test_doctor_handles_inaccessible_plugin_and_malformed_state(monkeypatch, tmp_path):
    monkeypatch.delenv("AETHERIS_DAEMON_TOKEN", raising=False)
    (tmp_path / "hook_daemon.json").write_text("[]", encoding="utf-8")
    report = doctor._Report()

    def denied(path):
        raise PermissionError

    with monkeypatch.context() as mp:
        mp.setattr(doctor.Path, "is_file", denied)
        doctor._check_opencode(report, tmp_path, state_dir=tmp_path)
    assert all(check["status"] == "warn" for check in report.checks)


def test_world_benchmark_cli(capsys):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.world.cli import main

    assert main(["benchmark", "--size", "4", "--epochs", "2", "--episodes", "1",
                 "--steps", "10", "--seed", "5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training"]["n_val_transitions"] == 10
    assert result["evaluation_seed"] == 9
    assert result["evaluation"]["episodes"] == 1
    assert main(["benchmark", "--episodes", "0"]) == 2
