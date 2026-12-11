"""Tests for the unified evidence dashboard."""

from __future__ import annotations

import json
from pathlib import Path


from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.evidence_dashboard import build_evidence_dashboard, dashboard_to_markdown
from aetheris_microbrains.core.stop_latency_certificate import StopSample, build_certificate

REPO = Path(__file__).resolve().parents[2]


def _certificate(tmp_path: Path) -> Path:
    samples = [StopSample(0, 3_000_000, 15_000_000, robot="go2", firmware="fw") for _ in range(35)]
    cert = build_certificate(samples, threshold_ms=100.0, min_samples=10, n_boot=100)
    path = tmp_path / "cert.json"
    path.write_text(cert.to_json(), encoding="utf-8")
    return path


def test_dashboard_sections_and_levels():
    dashboard = build_evidence_dashboard(REPO)
    assert dashboard["schema"] == "aetheris-evidence-dashboard/v1"
    sections = dashboard["sections"]
    assert sections["core_isolation"]["status"] == "pass"
    assert sections["core_isolation"]["unclassified"] == 0
    assert sections["decision_golden"]["status"] == "pass"
    assert sections["stop_latency"]["status"] == "unavailable"
    assert sections["independent_verification"]["evidence_level"] == "E0"
    summary = dashboard["summary"]
    assert summary["e4_e5_available"] is False
    assert summary["claimed_max_evidence_level"] in ("E1", "E2", "E3")
    assert summary["failing"] == []
    markdown = dashboard_to_markdown(dashboard)
    assert "not a certification" in markdown.lower()
    assert "| core_isolation |" in markdown


def test_dashboard_includes_stop_certificate(tmp_path):
    path = _certificate(tmp_path)
    dashboard = build_evidence_dashboard(REPO, stop_cert_path=str(path))
    stop = dashboard["sections"]["stop_latency"]
    assert stop["status"] == "pass"
    assert stop["evidence_level"] == "E3"
    assert stop["certificate_status"] == "certified"

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["metrics"]["total"]["p99_ms"] += 1.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    tampered = build_evidence_dashboard(REPO, stop_cert_path=str(path))
    assert tampered["sections"]["stop_latency"]["status"] == "fail"
    assert tampered["sections"]["stop_latency"]["evidence_level"] == "E0"


def test_evidence_cli(tmp_path, capsys):
    assert cli_main(["evidence", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "aetheris-evidence-dashboard/v1"

    out = tmp_path / "dashboard.md"
    assert cli_main(["evidence", "--output", str(out)]) == 0
    assert "Evidence Dashboard" in out.read_text(encoding="utf-8")
