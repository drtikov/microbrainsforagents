"""Tests for the GSN assurance case and the golden decision corpus."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aetheris_microbrains.core.assurance_case import (
    AssuranceNode,
    build_case_from_compliance,
)
from aetheris_microbrains.core.decision_golden import compare_golden, record_golden

CORPUS = Path(__file__).resolve().parent / "corpus" / "decision_golden.json"


def _report(statuses):
    return {
        "requirements": [
            {
                "id": f"R{i}",
                "title": f"Requirement {i}",
                "status": status,
                "evidence": [] if status == "gap" else [f"EV-{i}"],
            }
            for i, status in enumerate(statuses)
        ]
    }


def test_assurance_case_status_inheritance():
    case = build_case_from_compliance(_report(["supported", "partial", "gap"]))
    assert case.root.status == "gap"
    check = case.check()
    assert check["ok"] is False
    assert check["gaps"]
    markdown = case.to_markdown()
    assert "G1" in markdown
    assert "not a certification" in markdown.lower()
    assert "[GAP]" in markdown


def test_assurance_case_all_supported():
    case = build_case_from_compliance(_report(["supported", "supported"]))
    assert case.check()["ok"] is True
    assert case.root.status == "supported"


def test_assurance_evidence_levels():
    case = build_case_from_compliance(
        _report(["supported", "partial"]), evidence_levels={"R0": "E4", "R1": "E2"},
    )
    assert case.root.evidence_level == "E2"
    assert case.check()["below_e3"]
    strong = build_case_from_compliance(_report(["supported"]), evidence_levels={"R0": "E5"})
    assert strong.root.evidence_level == "E5"
    assert strong.check()["below_e3"] == []
    with pytest.raises(ValueError):
        AssuranceNode("G", "goal", "x", evidence_level="E9")


def test_assurance_node_validation():
    with pytest.raises(ValueError):
        AssuranceNode("G", "bogus", "x")
    with pytest.raises(ValueError):
        AssuranceNode("G", "goal", "x", status="unknown")


def test_golden_decision_corpus_matches():
    expected = json.loads(CORPUS.read_text(encoding="utf-8"))
    report = compare_golden(record_golden(), expected)
    assert report["ok"] is True, report["mismatches"]


def test_golden_comparison_reports_drift():
    expected = json.loads(CORPUS.read_text(encoding="utf-8"))
    drifted = json.loads(json.dumps(expected))
    drifted["entries"][0]["decision"] = "allow"
    report = compare_golden(record_golden(), drifted)
    assert report["ok"] is False
    assert report["mismatches"][0]["name"] == drifted["entries"][0]["name"]
