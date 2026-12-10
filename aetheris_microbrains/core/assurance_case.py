"""GSN-style assurance case generated from the evidence graph.

Turns the compliance report (plus its evidence references) into a
Goal-Structuring-Notation-style argument:

``G1 goal -> S1 strategy -> G_requirement -> Solution(evidence)``

Status is inherited honestly: a goal is ``supported`` only when all of its
children are, ``gap`` when any child is a gap, and ``partial`` otherwise. The
output is an *argument draft*, never a certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

_KINDS = frozenset({"goal", "strategy", "solution", "context", "assumption"})
_STATUSES = frozenset({"supported", "partial", "gap"})
# E1 unit -> E2 integration -> E3 reproducible benchmark -> E4 independent -> E5 operational.
EVIDENCE_LEVELS = ("E1", "E2", "E3", "E4", "E5")
_LEVEL_RANK = {"": 0, **{level: idx + 1 for idx, level in enumerate(EVIDENCE_LEVELS)}}


def min_evidence_level(levels: Iterable[str]) -> str:
    """Weakest declared level (empty when nothing is declared)."""
    declared = [str(level) for level in levels if str(level)]
    if not declared:
        return ""
    return min(declared, key=lambda level: _LEVEL_RANK.get(level, 0))
DISCLAIMER = "Assurance argument draft only - not a certification or a conformity assessment."


def _aggregate(statuses: Iterable[str]) -> str:
    values = list(statuses)
    if not values:
        return "gap"
    if "gap" in values:
        return "gap"
    if "partial" in values:
        return "partial"
    return "supported"


@dataclass(frozen=True)
class AssuranceNode:
    """One GSN element with an explicit, inherited status."""

    node_id: str
    kind: str
    text: str
    status: str = "partial"
    evidence_ref: str = ""
    evidence_level: str = ""
    children: Tuple["AssuranceNode", ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"invalid node kind {self.kind!r}; expected {sorted(_KINDS)}")
        if self.status not in _STATUSES:
            raise ValueError(f"invalid node status {self.status!r}; expected {sorted(_STATUSES)}")
        level = str(self.evidence_level)
        if level and level not in EVIDENCE_LEVELS:
            raise ValueError(f"invalid evidence_level {level!r}; expected one of {EVIDENCE_LEVELS}")
        object.__setattr__(self, "evidence_level", level)
        object.__setattr__(self, "children", tuple(self.children))

    def walk(self) -> Iterable["AssuranceNode"]:
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "kind": self.kind,
            "text": self.text,
            "status": self.status,
            "evidence_ref": self.evidence_ref,
            "evidence_level": self.evidence_level,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class AssuranceCase:
    root: AssuranceNode
    system_name: str = "Aetheris Microbrains"

    def nodes(self) -> List[AssuranceNode]:
        return list(self.root.walk())

    def gaps(self) -> List[AssuranceNode]:
        return [n for n in self.nodes() if n.status == "gap"]

    def partial(self) -> List[AssuranceNode]:
        return [n for n in self.nodes() if n.status == "partial"]

    def check(self) -> Dict[str, Any]:
        gaps = self.gaps()
        return {
            "ok": not gaps,
            "root_status": self.root.status,
            "root_evidence_level": self.root.evidence_level,
            "gaps": [n.node_id for n in gaps],
            "partial": [n.node_id for n in self.partial()],
            "below_e3": [n.node_id for n in self.nodes() if n.evidence_level in ("E1", "E2")],
            "node_count": len(self.nodes()),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-assurance-case/v1",
            "system": self.system_name,
            "disclaimer": DISCLAIMER,
            "root": self.root.to_dict(),
            "check": self.check(),
        }

    def to_markdown(self) -> str:
        lines = [f"# Assurance Case - {self.system_name}", "", f"> {DISCLAIMER}", ""]

        def render(node: AssuranceNode, depth: int) -> None:
            prefix = "  " * depth
            marker = {"supported": "[supported]", "partial": "[partial]", "gap": "[GAP]"}[node.status]
            lines.append(f"{prefix}- **{node.node_id}** ({node.kind}) {marker} {node.text}")
            for child in node.children:
                render(child, depth + 1)

        render(self.root, 0)
        return "\n".join(lines) + "\n"


def build_case_from_compliance(
    report: Mapping[str, Any],
    *,
    system_name: str = "Aetheris Microbrains",
    evidence_levels: Optional[Mapping[str, str]] = None,
) -> AssuranceCase:
    """Build the G1/S1/Gn/Sn argument from ``ComplianceReport.to_dict()``.

    ``evidence_levels`` maps a requirement id to its declared E1-E5 level;
    goals inherit it and strategies/root take the weakest child level.
    """
    levels = dict(evidence_levels or {})
    requirements = list(report.get("requirements") or [])
    goal_children: List[AssuranceNode] = []
    for idx, req in enumerate(requirements):
        status = str(req.get("status", "gap"))
        req_id = str(req.get("id"))
        level = str(levels.get(req_id, ""))
        evidence = [str(e) for e in (req.get("evidence") or [])]
        solutions: Tuple[AssuranceNode, ...] = tuple(
            AssuranceNode(
                f"Sn{idx}_{j}", "solution", f"Evidence {eid}",
                status="supported", evidence_ref=eid, evidence_level=level,
            )
            for j, eid in enumerate(evidence)
        )
        if not solutions:
            solutions = (
                AssuranceNode(f"Sn{idx}_none", "solution", "No evidence recorded", status="gap", evidence_level=""),
            )
        goal_children.append(
            AssuranceNode(
                f"Gn{idx}",
                "goal",
                f"{req_id}: {req.get('title')}",
                status=status,
                evidence_level=level,
                children=solutions,
            )
        )
    strategy = AssuranceNode(
        "S1",
        "strategy",
        "Argument over the identified safety and security requirements",
        status=_aggregate(c.status for c in goal_children),
        evidence_level=min_evidence_level(c.evidence_level for c in goal_children),
        children=tuple(goal_children),
    )
    root = AssuranceNode(
        "G1",
        "goal",
        f"{system_name} is acceptably safe for its declared operating envelope",
        status=_aggregate([strategy.status]),
        evidence_level=strategy.evidence_level,
        children=(strategy,),
    )
    return AssuranceCase(root=root, system_name=system_name)
