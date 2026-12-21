"""Unified evidence dashboard across the whole runtime.

Aggregates the artifacts the repository already produces into one machine-
readable view with explicit evidence levels:

``E1`` unit -> ``E2`` integration -> ``E3`` reproducible benchmark ->
``E4`` independent verification -> ``E5`` operational confirmation.

The dashboard never upgrades a level it cannot justify: a section without an
artifact is ``unavailable`` at ``E0``, static evidence is ``E1``, executed
integration checks are ``E2``, and measured/reproducible results are ``E3``.
Independent (E4) and operational (E5) evidence requires external parties and
is reported as unavailable here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .assurance_case import build_case_from_compliance
from .compliance_evidence import ComplianceAssessor, collect_default_evidence
from .decision_golden import compare_golden, record_golden
from .packaging_manifest import verify_core_isolation
from .stop_latency_certificate import verify_certificate_file
from .supply_chain import default_distribution_components

_LEVELS = ("E0", "E1", "E2", "E3", "E4", "E5")
DISCLAIMER = "Evidence summary only - not a certification or an independent audit."


def _level(value: str) -> str:
    return value if value in _LEVELS else "E0"


def _package_version() -> str:
    try:
        from .. import __version__

        return str(__version__)
    except Exception:  # pragma: no cover - defensive import
        return "0.0.0"


def _stop_certificate(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {"status": "unavailable", "evidence_level": "E0", "reason": "no certificate supplied"}
    ok, payload = verify_certificate_file(path)
    if payload is None:
        return {"status": "fail", "evidence_level": "E0", "reason": "unreadable certificate"}
    if not ok:
        return {"status": "fail", "evidence_level": "E0", "reason": "certificate seal invalid"}
    cert_status = str(payload.get("status"))
    samples = int(payload.get("sample_count") or 0)
    level = "E3" if (cert_status == "certified" and samples >= 30) else "E1"
    return {
        "status": "pass" if cert_status == "certified" else "warn",
        "evidence_level": level,
        "certificate_status": cert_status,
        "sample_count": samples,
    }


def _robot_conformance_section() -> Dict[str, Any]:
    try:
        from .robot_conformance_suite import verify_all_registered_robots

        rep = verify_all_registered_robots()
        return {
            "status": "pass" if rep["ok"] else "fail",
            "evidence_level": "E2",
            "total": rep["total"],
            "passed": rep["passed"],
            "failing": rep["failing"],
            "by_level": rep["summary"]["by_level"],
            "hardware_validated": rep["summary"]["hardware_validated"],
        }
    except Exception as exc:  # pragma: no cover - defensive import
        return {"status": "unavailable", "evidence_level": "E0", "reason": type(exc).__name__}


def _golden_parity(repo_root: Path) -> Dict[str, Any]:
    corpus = repo_root / "aetheris_microbrains" / "tests" / "corpus" / "decision_golden.json"
    if not corpus.is_file():
        return {"status": "unavailable", "evidence_level": "E0", "reason": "golden corpus not found"}
    expected = json.loads(corpus.read_text(encoding="utf-8"))
    report = compare_golden(record_golden(), expected)
    return {
        "status": "pass" if report["ok"] else "fail",
        "evidence_level": "E3",
        "compared": report["compared"],
        "mismatches": report["mismatches"],
    }


def build_evidence_dashboard(
    repo_root: Optional[Path] = None,
    *,
    stop_cert_path: Optional[str] = None,
    evidence_levels: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    package_dir = root / "aetheris_microbrains"

    isolation = verify_core_isolation(package_dir, strict=True)
    assessor = ComplianceAssessor()
    assessor.extend(collect_default_evidence(root))
    compliance = assessor.assess()
    case = build_case_from_compliance(compliance.to_dict(), evidence_levels=evidence_levels)
    components = default_distribution_components(
        _package_version(), package_dir=package_dir, repo_root=root,
    )

    sections: Dict[str, Dict[str, Any]] = {
        "core_isolation": {
            "status": "pass" if isolation["ok"] else "fail",
            "evidence_level": "E2",
            "core_modules": isolation["core_count"],
            "lab_modules": isolation["lab_count"],
            "unclassified": len(isolation.get("unclassified_modules") or []),
            "numpy_violations": isolation.get("numpy_violations") or [],
        },
        "compliance": {
            "status": "pass" if compliance.counts.get("gap", 0) == 0 else "warn",
            "evidence_level": "E1",
            "coverage_pct": round(compliance.coverage_pct, 2),
            "counts": dict(compliance.counts),
            "gaps": len(compliance.gaps),
        },
        "assurance_case": {
            "status": "pass" if case.check()["ok"] else "warn",
            "evidence_level": _level(case.root.evidence_level),
            **case.check(),
        },
        "supply_chain": {
            "status": "pass" if components else "fail",
            "evidence_level": "E2",
            "components": len(components),
            "signed_manifest_supported": True,
        },
        "stop_latency": _stop_certificate(stop_cert_path),
        "decision_golden": _golden_parity(root),
        "robot_conformance": _robot_conformance_section(),
        "cross_runtime_parity": {
            "status": "external",
            "evidence_level": "E0",
            "reason": "requires node and the wasm32 artifact (CI rust-wasm job)",
        },
        "independent_verification": {
            "status": "unavailable",
            "evidence_level": "E0",
            "reason": "E4/E5 require an external auditor or field operation",
        },
    }
    declared = [s["evidence_level"] for s in sections.values()]
    summary = {
        "sections": len(sections),
        "passing": sum(1 for s in sections.values() if s["status"] == "pass"),
        "failing": [name for name, s in sections.items() if s["status"] == "fail"],
        "warning": [name for name, s in sections.items() if s["status"] in ("warn", "external", "unavailable")],
        "claimed_max_evidence_level": max(declared, key=_LEVELS.index),
        "e4_e5_available": any(_LEVELS.index(lvl) >= 4 for lvl in declared),
    }
    return {
        "schema": "aetheris-evidence-dashboard/v1",
        "generated_at_s": round(time.time(), 6),
        "package_version": _package_version(),
        "disclaimer": DISCLAIMER,
        "summary": summary,
        "sections": sections,
    }


def dashboard_to_markdown(dashboard: Mapping[str, Any]) -> str:
    lines = [
        "# Aetheris Evidence Dashboard",
        "",
        f"> {dashboard.get('disclaimer', DISCLAIMER)}",
        "",
        f"Package version: `{dashboard.get('package_version')}`  |  "
        f"max claimed level: **{dashboard.get('summary', {}).get('claimed_max_evidence_level')}**  |  "
        f"E4/E5 available: **{dashboard.get('summary', {}).get('e4_e5_available')}**",
        "",
        "| Section | Status | Evidence | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for name, section in sorted((dashboard.get("sections") or {}).items()):
        detail = {
            k: v for k, v in section.items()
            if k not in ("status", "evidence_level") and not isinstance(v, (list, dict))
        }
        extra = ""
        if section.get("reason"):
            extra = str(section["reason"])
        elif detail:
            extra = ", ".join(f"{k}={v}" for k, v in sorted(detail.items()))
        lines.append(f"| {name} | {section.get('status')} | {section.get('evidence_level')} | {extra} |")
    lines += [
        "",
        "Evidence levels: E1 unit, E2 integration, E3 reproducible benchmark, E4 independent, E5 operational.",
        "",
    ]
    return "\n".join(lines)
