"""Machine-readable compliance evidence mapping for robot safety claims.

This is a *gap-analysis* tool, not a certification authority.  It maps
software evidence the repo can actually produce (tests, journal, capability
tokens, ISO/TS 15066 math, Rust TCB proofs, ...) onto an indicative subset of
ISO 10218-1/-2:2025 and IEC 62443 requirements, and it reports what is
supported, partial, or entirely missing.

The clause identifiers and titles below are short paraphrases for engineering
traceability - always consult the official standards text before relying on
them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

STATUS_ORDER = {"not_applicable": 0, "gap": 1, "partial": 2, "supported": 3}
DISCLAIMER = "Gap analysis only - this is not a certification or a conformity assessment."


@dataclass(frozen=True)
class Requirement:
    req_id: str
    framework: str
    clause: str
    title: str
    evidence_kinds: Tuple[str, ...] = ()


REQUIREMENTS: Tuple[Requirement, ...] = (
    Requirement("ISO10218-1:5.2", "ISO 10218-1:2025", "5.2", "Risk assessment informs safety functions", ("analysis", "test")),
    Requirement("ISO10218-1:5.4", "ISO 10218-1:2025", "5.4", "Safety-related control system performance (PL/SIL)", ("architecture", "test", "certificate")),
    Requirement("ISO10218-1:5.5", "ISO 10218-1:2025", "5.5", "Protective stop functions", ("code", "test", "hil")),
    Requirement("ISO10218-1:5.6", "ISO 10218-1:2025", "5.6", "Emergency stop and enabling device", ("code", "test", "hil")),
    Requirement("ISO10218-1:5.7", "ISO 10218-1:2025", "5.7", "Speed and force limiting for collaborative operation", ("code", "test", "hil")),
    Requirement("ISO10218-1:5.8", "ISO 10218-1:2025", "5.8", "Cybersecurity risk management for robot safety", ("architecture", "test")),
    Requirement("ISO10218-2:5.2", "ISO 10218-2:2025", "5.2", "Robot system integration and safety functions", ("architecture", "test")),
    Requirement("ISO10218-2:5.3", "ISO 10218-2:2025", "5.3", "Collaborative workspace and manual load limits", ("code", "test")),
    Requirement("ISO10218-2:5.4", "ISO 10218-2:2025", "5.4", "Verification and validation of the robot system", ("test", "hil", "certificate")),
    Requirement("IEC62443-4-2:CR1.1", "IEC 62443-4-2", "CR 1.1", "Human user identification and authentication", ("architecture", "test")),
    Requirement("IEC62443-4-2:CR3.1", "IEC 62443-4-2", "CR 3.1", "Communication integrity", ("architecture", "test")),
    Requirement("IEC62443-4-2:CR4.1", "IEC 62443-4-2", "CR 4.1", "Communication confidentiality", ("architecture", "test")),
    Requirement("IEC62443-4-2:CR6.1", "IEC 62443-4-2", "CR 6.1", "Audit log accessibility and integrity", ("code", "test")),
    Requirement("IEC62443-4-2:CR7.1", "IEC 62443-4-2", "CR 7.1", "Denial-of-service protection / availability", ("code", "test")),
    Requirement("IEC62443-4-1:SM-9", "IEC 62443-4-1", "SM-9", "Security update management (SBOM, signed releases)", ("process", "artifact")),
)

_VALID_STATUS = frozenset(STATUS_ORDER)


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    requirement_ids: Tuple[str, ...]
    source: str
    status: str
    detail: str = ""
    artifact: str = ""

    def __post_init__(self) -> None:
        if self.status not in _VALID_STATUS:
            raise ValueError(f"invalid evidence status {self.status!r}; expected one of {sorted(_VALID_STATUS)}")


@dataclass
class ComplianceReport:
    requirements: List[Requirement] = field(default_factory=list)
    status_by_requirement: Dict[str, str] = field(default_factory=dict)
    evidence_by_requirement: Dict[str, List[str]] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    coverage_pct: float = 0.0
    gaps: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "disclaimer": DISCLAIMER,
            "counts": dict(self.counts),
            "coverage_pct": round(self.coverage_pct, 2),
            "gaps": list(self.gaps),
            "requirements": [
                {
                    "id": r.req_id,
                    "framework": r.framework,
                    "clause": r.clause,
                    "title": r.title,
                    "status": self.status_by_requirement.get(r.req_id, "gap"),
                    "evidence": self.evidence_by_requirement.get(r.req_id, []),
                }
                for r in self.requirements
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            "# Compliance Evidence Gap Analysis",
            "",
            f"> {DISCLAIMER}",
            "",
            f"Coverage (supported): {self.coverage_pct:.1f}%  |  "
            + "  ".join(f"{k}={v}" for k, v in sorted(self.counts.items())),
            "",
            "| Requirement | Framework | Clause | Status | Evidence |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in self.requirements:
            status = self.status_by_requirement.get(r.req_id, "gap")
            ev = ", ".join(self.evidence_by_requirement.get(r.req_id, [])) or "-"
            lines.append(f"| {r.title} | {r.framework} | {r.clause} | {status} | {ev} |")
        lines += ["", "## Gaps", ""]
        lines += [f"- {g}" for g in self.gaps] if self.gaps else ["- none recorded (this does not imply conformity)"]
        return "\n".join(lines) + "\n"


class ComplianceAssessor:
    """Collect evidence and resolve one status per requirement."""

    def __init__(self, requirements: Sequence[Requirement] = REQUIREMENTS):
        self.requirements = list(requirements)
        self._evidence: List[Evidence] = []

    def add_evidence(self, evidence: Evidence) -> None:
        self._evidence.append(evidence)

    def extend(self, evidence: Iterable[Evidence]) -> None:
        self._evidence.extend(evidence)

    def assess(self) -> ComplianceReport:
        known = {r.req_id for r in self.requirements}
        by_req: Dict[str, List[Evidence]] = {rid: [] for rid in known}
        for ev in self._evidence:
            for rid in ev.requirement_ids:
                if rid in known:
                    by_req[rid].append(ev)
        report = ComplianceReport(requirements=self.requirements)
        for req in self.requirements:
            evs = by_req[req.req_id]
            status = max((e.status for e in evs), key=lambda s: STATUS_ORDER[s], default="gap")
            report.status_by_requirement[req.req_id] = status
            report.evidence_by_requirement[req.req_id] = [e.evidence_id for e in evs]
        counts: Dict[str, int] = {}
        for status in report.status_by_requirement.values():
            counts[status] = counts.get(status, 0) + 1
        report.counts = counts
        applicable = [s for s in report.status_by_requirement.values() if s != "not_applicable"]
        supported = sum(1 for s in applicable if s == "supported")
        report.coverage_pct = 100.0 * supported / len(applicable) if applicable else 0.0
        report.gaps = [
            f"{req.req_id} ({req.title}): {report.status_by_requirement[req.req_id]}"
            for req in self.requirements
            if report.status_by_requirement.get(req.req_id) in ("gap", "partial")
        ]
        return report


def collect_default_evidence(root: Union[str, Path]) -> List[Evidence]:
    """File-existence evidence from the repository (honest about the limits)."""
    root_p = Path(root)
    out: List[Evidence] = []

    def add(eid: str, reqs: Tuple[str, ...], rel: str, status: str, detail: str) -> None:
        exists = (root_p / rel).exists()
        out.append(
            Evidence(
                evidence_id=eid,
                requirement_ids=reqs,
                source=rel,
                status=status if exists else "gap",
                detail=detail if exists else f"missing artifact {rel}",
                artifact=rel if exists else "",
            )
        )

    add("EV-watchdog", ("ISO10218-1:5.5", "IEC62443-4-2:CR7.1"), "aetheris_microbrains/core/unitree_safety_bridge.py", "partial", "damping-stop watchdog + external supervisor; no physical stop measurement")
    add("EV-iso15066", ("ISO10218-1:5.7", "ISO10218-2:5.3"), "aetheris_microbrains/core/robotics_iso15066_and_horizon.py", "partial", "SSM/PFL math and parity tests; no ISO certification or hardware braking validation")
    add("EV-rt-tcb", ("ISO10218-1:5.4",), "rust/aetheris-rt-core/src/formal_proofs.rs", "partial", "no_std TCB + Kani harnesses; PL/SIL rating not established")
    add("EV-ifc", ("ISO10218-1:5.8", "IEC62443-4-2:CR3.1"), "aetheris_microbrains/core/ifc_journal.py", "partial", "IFC taint lattice and journal; DDS-Security is only validated by hosts/ros2_security.py")
    add("EV-caps", ("IEC62443-4-2:CR1.1",), "aetheris_microbrains/core/capability_tokens.py", "partial", "capability tokens; no user identity provider")
    add("EV-journal", ("IEC62443-4-2:CR6.1",), "aetheris_microbrains/core/flight_recorder.py", "supported", "hash-chained flight recorder and MCAP export")
    add("EV-sandbox", ("IEC62443-4-2:CR7.1",), "aetheris_microbrains/core/os_sandbox.py", "partial", "OS sandbox primitives; deployment hardening not assessed")
    add("EV-mcp", ("ISO10218-1:5.8",), "aetheris_microbrains/core/mcp_security.py", "partial", "MCP pinning and injection scanning")
    add("EV-sros2", ("IEC62443-4-2:CR4.1",), "aetheris_microbrains/hosts/ros2_security.py", "partial", "SROS2 enclave validation; DDS-Security deployment not tested")
    add("EV-supply", ("IEC62443-4-1:SM-9",), "aetheris_microbrains/core/supply_chain.py", "partial", "SBOM + signed provenance; release signing process not yet operational")
    tests_dir = root_p / "aetheris_microbrains" / "tests"
    n_tests = len(list(tests_dir.glob("test_*.py"))) if tests_dir.is_dir() else 0
    out.append(
        Evidence(
            evidence_id="EV-tests",
            requirement_ids=("ISO10218-2:5.4", "ISO10218-1:5.2"),
            source="aetheris_microbrains/tests",
            status="partial" if n_tests else "gap",
            detail=f"{n_tests} test modules; physical T0/T1/T2 validation remains open",
            artifact="aetheris_microbrains/tests" if n_tests else "",
        )
    )
    out.append(
        Evidence(
            evidence_id="EV-hil-gap",
            requirement_ids=("ISO10218-1:5.4", "ISO10218-2:5.4", "ISO10218-1:5.6"),
            source="hil",
            status="gap",
            detail="no physical robot stop-latency certificate has been measured",
        )
    )
    return out
