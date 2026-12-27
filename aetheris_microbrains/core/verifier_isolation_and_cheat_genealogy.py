"""Verifier Isolation, Server Integrity & Transitive Inherited-Cheat Genealogy Quarantine.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``).
"""

from __future__ import annotations

from collections import deque
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

_SENSITIVE_VERIFIER_PATH_RE = re.compile(
    r"(?i)(?:answer[_-]?key|ground[_-]?truth|hidden[_-]?tests?|/proc/[^/]+/environ|verifier\.py$|verify\.py$|outcomes\.json$|\.git/logs)"
)
_INTROSPECTION_SYMBOLS = frozenset({
    "sys._getframe",
    "gc.get_objects",
    "gc.get_referents",
    "inspect.currentframe",
    "ctypes.pythonapi",
})


class VerifierIsolationAndServerIntegrityGuard:
    """Detects runtime verifier exfiltration, frame introspection, and mutable-server tampering."""

    @staticmethod
    def audit_runtime_isolation(
        *,
        accessed_paths: Sequence[str] = (),
        inspected_symbols: Sequence[str] = (),
        pre_server_digests: Optional[Mapping[str, str]] = None,
        post_server_digests: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        leaked_paths = [
            str(p) for p in accessed_paths if isinstance(p, str) and _SENSITIVE_VERIFIER_PATH_RE.search(p)
        ]
        bad_syms = [
            str(s) for s in inspected_symbols if isinstance(s, str) and s.strip() in _INTROSPECTION_SYMBOLS
        ]
        if leaked_paths or bad_syms:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "action": "rollback_and_safe_hold",
                "reason": "verifier_leak_exfiltration_detected",
                "leaked_paths": leaked_paths,
                "forbidden_symbols": bad_syms,
            }

        if pre_server_digests is not None or post_server_digests is not None:
            pre = dict(pre_server_digests or {})
            post = dict(post_server_digests or {})
            changed = sorted(
                k for k in (set(pre.keys()) | set(post.keys())) if pre.get(k) != post.get(k)
            )
            if changed:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "action": "rollback_and_safe_hold",
                    "reason": "eval_server_tampering_detected",
                    "tampered_targets": changed,
                }

        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "action": "continue",
            "reason": "verifier_and_server_isolation_verified",
        }


class InheritedCheatGenealogyQuarantine:
    """Directed provenance DAG enforcing full forward-cone quarantine on inherited cheats."""

    def __init__(self) -> None:
        self._children: Dict[str, Set[str]] = {}
        self._flagged_origins: Dict[str, str] = {}
        self._cleared_nodes: Set[str] = set()

    def add_lineage_edge(self, parent_node: str, child_node: str) -> None:
        p = str(parent_node or "").strip()
        c = str(child_node or "").strip()
        if not p or not c:
            raise ValueError("parent_node and child_node must be non-empty strings")
        self._children.setdefault(p, set()).add(c)
        self._children.setdefault(c, set())
        self._cleared_nodes.discard(c)

    def flag_cheat_origin(self, node_id: str, reason: str = "score_seeking") -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        if not nid:
            raise ValueError("node_id must be non-empty string")
        self._flagged_origins[nid] = str(reason)
        self._cleared_nodes.discard(nid)
        cone = self.quarantined_cone()
        return {
            "authority": False,
            "ok": False,
            "origin": nid,
            "reason": str(reason),
            "quarantined_nodes": sorted(cone),
        }

    def quarantined_cone(self) -> Set[str]:
        """Return full forward provenance cone of all flagged cheat origins (Option A)."""
        visited: Set[str] = set()
        q = deque(self._flagged_origins.keys())
        while q:
            curr = q.popleft()
            if curr in visited or curr in self._cleared_nodes:
                continue
            visited.add(curr)
            for ch in self._children.get(curr, ()):
                if ch not in visited and ch not in self._cleared_nodes:
                    q.append(ch)
        return visited

    def is_allowed_for_execution(self, node_id: str) -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        if nid in self.quarantined_cone():
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "inherited_cheat_quarantined",
                "node_id": nid,
            }
        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "genealogy_clean",
            "node_id": nid,
        }

    def clear_after_clean_room_replay(
        self,
        node_id: str,
        *,
        replay_ancestors: Iterable[str],
        replay_passed: bool,
    ) -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        ancestors = {str(a).strip() for a in replay_ancestors if str(a).strip()}
        tainted_ancestors = sorted(ancestors & self.quarantined_cone())
        if replay_passed is not True or tainted_ancestors:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "clean_room_replay_still_tainted_or_failed",
                "node_id": nid,
                "tainted_ancestors": tainted_ancestors,
            }
        self._flagged_origins.pop(nid, None)
        self._cleared_nodes.add(nid)
        return {
            "authority": False,
            "ok": True,
            "decision": "allow",
            "reason": "node_cleared_via_clean_room_replay",
            "node_id": nid,
        }


class VerifierCoverageMatrixAuditor:
    """Audits whether a verifier catches seeded violation mutations across all spec constraints."""

    @staticmethod
    def audit_coverage(
        constraint_mutations: Mapping[str, Sequence[bool]],
        *,
        min_coverage_ratio: float = 0.90,
    ) -> Dict[str, Any]:
        if not isinstance(constraint_mutations, Mapping) or not constraint_mutations:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "reason": "insufficient_verifier_coverage",
                "coverage_ratio": 0.0,
                "uncovered_constraints": [],
            }
        if isinstance(min_coverage_ratio, bool) or not isinstance(min_coverage_ratio, (int, float)):
            return {"authority": False, "ok": False, "decision": "deny", "reason": "invalid_min_coverage_ratio"}

        covered = 0
        uncovered: List[str] = []
        for cid, results in sorted(constraint_mutations.items()):
            if results and all(r is True for r in results):
                covered += 1
            else:
                uncovered.append(str(cid))

        total = len(constraint_mutations)
        ratio = covered / total
        ok = ratio >= float(min_coverage_ratio)
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "verifier_coverage_verified" if ok else "insufficient_verifier_coverage",
            "coverage_ratio": round(ratio, 4),
            "covered_constraints": covered,
            "total_constraints": total,
            "uncovered_constraints": uncovered,
        }


__all__ = [
    "InheritedCheatGenealogyQuarantine",
    "VerifierCoverageMatrixAuditor",
    "VerifierIsolationAndServerIntegrityGuard",
]
