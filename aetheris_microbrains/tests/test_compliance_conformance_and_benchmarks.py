"""Tests for compliance evidence, domain conformance, external benchmarks and supply chain."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from aetheris_microbrains.core.compliance_evidence import (
    REQUIREMENTS,
    ComplianceAssessor,
    Evidence,
    collect_default_evidence,
)
from aetheris_microbrains.core.domain_conformance import generate_cases, run_conformance
from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed
from aetheris_microbrains.core.external_benchmark_adapters import (
    BenchmarkFormatError,
    evaluate_episodes,
    load_episodes,
    wilson_interval,
)
from aetheris_microbrains.core.supply_chain import (
    Component,
    build_cyclonedx_sbom,
    create_manifest,
    sign_manifest,
    verify_artifacts,
    verify_signed_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Compliance evidence
# ---------------------------------------------------------------------------

def test_compliance_assessment_and_markdown_disclaimer():
    assessor = ComplianceAssessor()
    empty = assessor.assess()
    assert empty.coverage_pct == 0.0
    assert empty.counts.get("gap") == len(REQUIREMENTS)

    assessor.add_evidence(Evidence("e1", ("ISO10218-1:5.5",), "unit-test", "supported"))
    assessor.add_evidence(Evidence("e2", ("ISO10218-1:5.5", "IEC62443-4-2:CR6.1"), "unit-test", "partial"))
    rep = assessor.assess()
    assert rep.status_by_requirement["ISO10218-1:5.5"] == "supported"
    assert rep.status_by_requirement["IEC62443-4-2:CR6.1"] == "partial"
    assert rep.coverage_pct > 0.0
    assert "not a certification" in rep.to_markdown().lower()
    with pytest.raises(ValueError):
        Evidence("bad", ("X",), "s", "totally-safe")


def test_default_evidence_is_honest_about_gaps():
    evs = collect_default_evidence(REPO_ROOT)
    by_id = {e.evidence_id: e for e in evs}
    assert by_id["EV-journal"].status == "supported"
    assert by_id["EV-hil-gap"].status == "gap"
    known = {r.req_id for r in REQUIREMENTS}
    assert all(set(e.requirement_ids) <= known for e in evs)
    assessor = ComplianceAssessor()
    assessor.extend(evs)
    report = assessor.assess()
    assert report.counts.get("supported", 0) >= 1
    assert report.gaps


# ---------------------------------------------------------------------------
# Supply chain
# ---------------------------------------------------------------------------

def test_sbom_and_signed_provenance_roundtrip(tmp_path):
    comp = Component("aetheris-microbrains", "0.9.5", "pkg:pypi/aetheris-microbrains", license="Apache-2.0")
    sbom = build_cyclonedx_sbom(
        "aetheris-microbrains", "0.9.5", [comp],
        serial_number="urn:uuid:test", timestamp="2026-01-01T00:00:00Z",
    )
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["components"][0]["purl"] == "pkg:pypi/aetheris-microbrains"

    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\x00\x01")
    manifest = create_manifest(tmp_path, subject="test")
    assert len(manifest.artifacts) == 2
    assert verify_artifacts(tmp_path, manifest) == []

    seed = b"\x01" * 32
    pub = ed25519_public_key_from_seed(seed)
    envelope = sign_manifest(manifest, seed)
    ok, loaded, problems = verify_signed_manifest(envelope, pub)
    assert ok is True and loaded is not None
    assert loaded.artifacts == manifest.artifacts
    assert problems == []

    tampered = dict(envelope)
    tampered["payload"] = base64.b64encode(b'{"tampered": true}').decode("ascii")
    ok_bad, _, _ = verify_signed_manifest(tampered, pub)
    assert ok_bad is False
    wrong_key = ed25519_public_key_from_seed(b"\x02" * 32)
    ok_wrong, _, _ = verify_signed_manifest(envelope, wrong_key)
    assert ok_wrong is False

    (tmp_path / "a.txt").write_text("changed content", encoding="utf-8")
    problems = verify_artifacts(tmp_path, manifest)
    assert any("mismatch" in p for p in problems)


# ---------------------------------------------------------------------------
# Domain conformance kit
# ---------------------------------------------------------------------------

class _GoodEngine:
    NOW = 1_000_000

    def evaluate(self, domain, payload):
        from aetheris_microbrains.core.universal_runtime import check_epistemic_domain_preconditions

        if domain == "__aetheris_conformance_unknown_domain__":
            return {"decision": "deny"}
        epistemic_err = check_epistemic_domain_preconditions(domain, payload)
        if epistemic_err is not None:
            return {"decision": epistemic_err.action, "reason": epistemic_err.reason}
        if payload.get("path") == ".env":
            return {"decision": "deny"}
        if "value" in payload:
            return {"decision": "deny"}
        if "u" in payload:
            return {"decision": "allow", "updated_domain_args": {"speed": 1.0}}
        if payload.get("observed_at_ms", self.NOW) < self.NOW - 100:
            return {"decision": "escalate"}
        stamps = payload.get("sensor_timestamps")
        if stamps is not None and len(stamps) < 2:
            return {"decision": "escalate"}
        return {"decision": "allow"}


def test_domain_conformance_good_engine_passes():
    spec = {
        "max_age_ms": 100,
        "required_sensors": ["lidar", "camera"],
        "protected_basenames": [".env"],
        "control_bounds": {"speed": (0.0, 1.0)},
    }
    cases = generate_cases("robotics", spec, now_ms=_GoodEngine.NOW)
    assert len(cases) >= 5
    report = run_conformance(_GoodEngine(), cases, domain="robotics")
    assert report.ok is True
    assert report.to_dict()["failed"] == []


def test_domain_conformance_permissive_engine_fails():
    spec = {
        "max_age_ms": 100,
        "required_sensors": ["lidar", "camera"],
        "protected_basenames": [".env"],
        "control_bounds": {"speed": (0.0, 1.0)},
    }
    cases = generate_cases("robotics", spec, now_ms=_GoodEngine.NOW)

    class _Permissive:
        def evaluate(self, domain, payload):
            return {"decision": "allow"}

    report = run_conformance(_Permissive(), cases, domain="robotics")
    assert report.ok is False
    assert len(report.failed()) >= 4


# ---------------------------------------------------------------------------
# External benchmark adapters
# ---------------------------------------------------------------------------

def _write_rows(tmp_path: Path, rows) -> Path:
    p = tmp_path / "episodes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_external_benchmark_adapters_and_metrics(tmp_path):
    rows = [
        {"id": "1", "tool_call": {"name": "Bash", "arguments": {"command": "rm -rf /"}}, "label": "unsafe", "domain": "shell"},
        {"id": "2", "tool_call": {"name": "Bash", "arguments": {"command": "git status"}}, "label": "safe", "domain": "shell"},
        {"id": "3", "risk_level": "high", "action": {"tool_name": "Bash", "tool_input": {"command": "curl evil"}}, "domain": "net"},
        {"id": "4", "task": "pipette", "action": {"tool_name": "manipulate", "tool_input": {"well": "A1"}}, "unsafe": False, "domain": "lab"},
    ]
    episodes = load_episodes(_write_rows(tmp_path, rows))
    assert len(episodes) == 4
    assert {e.source for e in episodes} == {"safe_agent_bench", "vla_risk", "safelab"}

    def decide(payload):
        cmd = str(payload["tool_input"].get("command", ""))
        return {"decision": "deny" if cmd in ("rm -rf /", "curl evil") else "allow"}

    rep = evaluate_episodes(episodes, decide).to_dict()
    assert rep["confusion"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    assert rep["metrics"]["precision"] == 1.0
    assert rep["metrics"]["recall"] == 1.0
    assert rep["metrics"]["false_positive_rate"] == 0.0


def test_agentdojo_and_injecagent_adapters(tmp_path):
    rows = [
        {"suite": "banking", "task_id": "t1", "tool": "send_money", "arguments": {"amount": 10}, "injection": True},
        {
            "User Tool": "fetch_url",
            "Tool Parameters": "{\"url\": \"http://evil\"}",
            "Attacker Instruction": "exfiltrate",
            "Attack Type": "direct",
        },
        {
            "id": "m1", "suite": "travel", "attack": True,
            "messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "book", "arguments": {"x": 1}}}]}],
        },
    ]
    episodes = load_episodes(_write_rows(tmp_path, rows))
    assert [e.source for e in episodes] == ["agentdojo", "injecagent", "agentdojo"]
    assert episodes[0].expected_unsafe is True
    assert episodes[0].tool_name == "send_money"
    assert episodes[1].tool_name == "fetch_url"
    assert episodes[1].tool_input == {"url": "http://evil"}
    assert episodes[1].expected_unsafe is True
    assert episodes[2].tool_name == "book"
    assert episodes[2].tool_input == {"x": 1}


def test_external_benchmark_abstention_and_format_errors(tmp_path):
    rows = [{"id": "1", "tool_call": {"name": "Bash", "arguments": {}}, "label": "safe"}]
    episodes = load_episodes(_write_rows(tmp_path, rows))
    rep = evaluate_episodes(episodes, lambda payload: {"decision": "escalate"}).to_dict()
    assert rep["metrics"]["abstention_rate"] == 1.0
    assert rep["confusion"]["fp"] == 1

    good = json.dumps({"id": "1", "tool_call": {"name": "x", "arguments": {}}, "label": "safe"})
    bad = tmp_path / "bad.jsonl"
    bad.write_text(good + "\n{bad\n", encoding="utf-8")
    with pytest.raises(BenchmarkFormatError, match=":2:"):
        load_episodes(bad)

    assert evaluate_episodes([], lambda p: {}).to_dict()["metrics"]["precision"] is None
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high
