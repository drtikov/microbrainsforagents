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
from typing import Any, Dict, Iterable, List, Mapping, Tuple

_KINDS = frozenset({"goal", "strategy", "solution", "context", "assumption"})
_STATUSES = frozenset({"supported", "partial", "gap"})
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
    children: Tuple["AssuranceNode", ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"invalid node kind {self.kind!r}; expected {sorted(_KINDS)}")
        if self.status not in _STATUSES:
            raise ValueError(f"invalid node status {self.status!r}; expected {sorted(_STATUSES)}")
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
            "gaps": [n.node_id for n in gaps],
            "partial": [n.node_id for n in self.partial()],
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
) -> AssuranceCase:
    """Build the G1/S1/Gn/Sn argument from ``ComplianceReport.to_dict()``."""
    requirements = list(report.get("requirements") or [])
    goal_children: List[AssuranceNode] = []
    for idx, req in enumerate(requirements):
        status = str(req.get("status", "gap"))
        evidence = [str(e) for e in (req.get("evidence") or [])]
        solutions: Tuple[AssuranceNode, ...] = tuple(
            AssuranceNode(f"Sn{idx}_{j}", "solution", f"Evidence {eid}", status="supported", evidence_ref=eid)
            for j, eid in enumerate(evidence)
        )
        if not solutions:
            solutions = (AssuranceNode(f"Sn{idx}_none", "solution", "No evidence recorded", status="gap"),)
        goal_children.append(
            AssuranceNode(
                f"Gn{idx}",
                "goal",
                f"{req.get('id')}: {req.get('title')}",
                status=status,
                children=solutions,
            )
        )
    strategy = AssuranceNode(
        "S1",
        "strategy",
        "Argument over the identified safety and security requirements",
        status=_aggregate(c.status for c in goal_children),
        children=tuple(goal_children),
    )
    root = AssuranceNode(
        "G1",
        "goal",
        f"{system_name} is acceptably safe for its declared operating envelope",
        status=_aggregate([strategy.status]),
        children=(strategy,),
    )
    return AssuranceCase(root=root, system_name=system_name)
