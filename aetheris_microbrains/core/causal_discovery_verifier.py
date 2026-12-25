"""Pearlian Causal DAG Identifiability & Interventional DoE Verifier (pure stdlib).

Zero NumPy, zero NetworkX, zero bare ``assert`` statements (``python -O`` safe).
Provides exact graph-theoretic causal identification for ``sci_discovery``,
``clinical``, ``biomanufacturing_gmp``, ``agtech``, and ``database_data_eng``:

  1. :class:`CausalDAG`: Validated acyclic causal graph supporting observed nodes,
     latent/unobserved confounders, and bidirected latent arcs ``u <-> v``, with
     an exact ancestral moral-graph **d-separation** oracle.
  2. :class:`CausalIdentificationVerifier`:
     - Pearl's **Backdoor Adjustment Criterion** (rejects unobserved adjusters,
       post-treatment descendants, and unblocked backdoor paths);
     - Pearl's **Frontdoor Adjustment Criterion**;
     - **Collider-Bias & Post-Treatment Selection Firewall**;
     - **Minimal-Cost Interventional ``do(X)`` Design Solver** across competing
       Markov-equivalent candidate DAGs.
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union


def _dec_cost(val: Union[Decimal, int, float, str]) -> Decimal:
    if isinstance(val, bool):
        raise ValueError("cost must not be boolean")
    try:
        d = Decimal(str(val))
    except InvalidOperation as exc:
        raise ValueError(f"invalid cost {val!r}") from exc
    if not d.is_finite() or d < Decimal("0"):
        raise ValueError("cost must be finite and >= 0")
    return d


class CausalDAG:
    """Directed Acyclic Graph with latent confounders and exact d-separation."""

    def __init__(
        self,
        *,
        nodes: Iterable[str],
        directed_edges: Iterable[Tuple[str, str]],
        unobserved_nodes: Iterable[str] = (),
        bidirected_edges: Iterable[Tuple[str, str]] = (),
    ) -> None:
        node_set: Set[str] = {str(n).strip() for n in nodes if str(n).strip()}
        unobs_set: Set[str] = {str(n).strip() for n in unobserved_nodes if str(n).strip()}
        node_set |= unobs_set

        edges: List[Tuple[str, str]] = []
        for u_raw, v_raw in directed_edges:
            u, v = str(u_raw).strip(), str(v_raw).strip()
            if not u or not v:
                raise ValueError("edge endpoints must be non-empty")
            if u == v:
                raise ValueError(f"self-loop forbidden in CausalDAG: {u!r}")
            node_set.add(u)
            node_set.add(v)
            edges.append((u, v))

        # Expand bidirected confounders u <-> v into explicit unobserved latent fork L -> u, L -> v
        for idx, (u_raw, v_raw) in enumerate(bidirected_edges):
            u, v = str(u_raw).strip(), str(v_raw).strip()
            if not u or not v or u == v:
                raise ValueError(f"invalid bidirected confounder edge: {(u_raw, v_raw)!r}")
            node_set.add(u)
            node_set.add(v)
            latent_name = f"__latent_{idx}_{min(u, v)}_{max(u, v)}__"
            while latent_name in node_set:
                latent_name += "_"
            node_set.add(latent_name)
            unobs_set.add(latent_name)
            edges.append((latent_name, u))
            edges.append((latent_name, v))

        self.nodes: FrozenSet[str] = frozenset(node_set)
        self.unobserved_nodes: FrozenSet[str] = frozenset(unobs_set)
        self.children_map: Dict[str, Set[str]] = {n: set() for n in self.nodes}
        self.parents_map: Dict[str, Set[str]] = {n: set() for n in self.nodes}
        for u, v in edges:
            self.children_map[u].add(v)
            self.parents_map[v].add(u)
        self.directed_edges: Tuple[Tuple[str, str], ...] = tuple(sorted(set(edges)))
        self._verify_acyclic()

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> "CausalDAG":
        if not isinstance(spec, Mapping):
            raise ValueError("DAG spec must be a mapping")
        return cls(
            nodes=spec.get("nodes") or (),
            directed_edges=[tuple(e) for e in (spec.get("directed_edges") or spec.get("edges") or ())],
            unobserved_nodes=spec.get("unobserved_nodes") or (),
            bidirected_edges=[tuple(e) for e in (spec.get("bidirected_edges") or ())],
        )

    def _verify_acyclic(self) -> None:
        in_deg = {n: len(self.parents_map[n]) for n in self.nodes}
        q = deque(sorted(n for n, d in in_deg.items() if d == 0))
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            for v in sorted(self.children_map[u]):
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)
        if visited != len(self.nodes):
            raise ValueError("CausalDAG contains a directed cycle")

    def ancestors(self, targets: Iterable[str]) -> Set[str]:
        """Return proper ancestors of ``targets`` (excluding targets unless reachable from another target)."""
        acc: Set[str] = set()
        q = deque(targets)
        while q:
            curr = q.popleft()
            if curr not in self.nodes:
                raise ValueError(f"unknown node in CausalDAG: {curr!r}")
            for p in self.parents_map[curr]:
                if p not in acc:
                    acc.add(p)
                    q.append(p)
        return acc

    def descendants(self, targets: Iterable[str]) -> Set[str]:
        """Return proper descendants of ``targets``."""
        acc: Set[str] = set()
        q = deque(targets)
        while q:
            curr = q.popleft()
            if curr not in self.nodes:
                raise ValueError(f"unknown node in CausalDAG: {curr!r}")
            for c in self.children_map[curr]:
                if c not in acc:
                    acc.add(c)
                    q.append(c)
        return acc

    def mutilate_outgoing(self, removed_sources: Iterable[str]) -> "CausalDAG":
        """Return ``G_{\\underline{X}}`` with all outgoing edges from ``removed_sources`` deleted."""
        rem = {str(x).strip() for x in removed_sources}
        kept_edges = [(u, v) for (u, v) in self.directed_edges if u not in rem]
        return CausalDAG(
            nodes=self.nodes,
            directed_edges=kept_edges,
            unobserved_nodes=self.unobserved_nodes,
        )

    def mutilate_incoming(self, intervened_nodes: Iterable[str]) -> "CausalDAG":
        """Return interventional graph ``G_{\\overline{X}}`` under ``do(X)`` (incoming edges to ``X`` severed)."""
        rem = {str(x).strip() for x in intervened_nodes}
        kept_edges = [(u, v) for (u, v) in self.directed_edges if v not in rem]
        return CausalDAG(
            nodes=self.nodes,
            directed_edges=kept_edges,
            unobserved_nodes=self.unobserved_nodes,
        )

    def is_d_separated(
        self,
        x_nodes: Union[str, Iterable[str]],
        y_nodes: Union[str, Iterable[str]],
        conditioned: Iterable[str] = (),
    ) -> bool:
        """Exact Lauritzen-Dawid ancestral moral-graph test for ``X _||_ Y | Z``."""
        xs = {x_nodes} if isinstance(x_nodes, str) else {str(n) for n in x_nodes}
        ys = {y_nodes} if isinstance(y_nodes, str) else {str(n) for n in y_nodes}
        zs = {str(n) for n in conditioned}
        for n in xs | ys | zs:
            if n not in self.nodes:
                raise ValueError(f"unknown node in d-separation query: {n!r}")
        if (xs & ys) - zs:
            return False

        # 1. Ancestral closure An(X u Y u Z)
        seed = xs | ys | zs
        anc_subgraph = seed | self.ancestors(seed)

        # 2. Moralize: connect all co-parents of every node in ancestral subgraph, then drop edge orientations
        undirected: Dict[str, Set[str]] = {n: set() for n in anc_subgraph}
        for v in anc_subgraph:
            pars = [p for p in self.parents_map[v] if p in anc_subgraph]
            for p in pars:
                undirected[p].add(v)
                undirected[v].add(p)
            for i in range(len(pars)):
                for j in range(i + 1, len(pars)):
                    undirected[pars[i]].add(pars[j])
                    undirected[pars[j]].add(pars[i])

        # 3. Remove conditioned set Z and test undirected reachability between X \ Z and Y \ Z
        start = [n for n in xs if n not in zs]
        goal = {n for n in ys if n not in zs}
        if not start or not goal:
            return True

        seen: Set[str] = set(start)
        q = deque(start)
        while q:
            u = q.popleft()
            if u in goal:
                return False
            for nxt in undirected[u]:
                if nxt not in zs and nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return True

    def find_colliders_conditioned(self, conditioned: Iterable[str]) -> List[str]:
        """Return nodes ``c`` with in-degree >= 2 where ``c`` or a descendant of ``c`` is in ``conditioned``."""
        zs = {str(n) for n in conditioned}
        active_colliders: List[str] = []
        for n in sorted(self.nodes):
            if len(self.parents_map[n]) >= 2:
                if n in zs or bool(self.descendants([n]) & zs):
                    active_colliders.append(n)
        return active_colliders


class CausalIdentificationVerifier:
    """Tier-0 firewall verifying causal adjustment sets and optimal do(X) interventions."""

    @staticmethod
    def verify_backdoor(
        dag: CausalDAG,
        *,
        treatment: str,
        outcome: str,
        adjustment_set: Iterable[str] = (),
    ) -> Dict[str, Any]:
        x = str(treatment).strip()
        y = str(outcome).strip()
        z_set = {str(z).strip() for z in adjustment_set if str(z).strip()}
        if x not in dag.nodes or y not in dag.nodes or x == y:
            raise ValueError(f"invalid treatment/outcome pair: {(x, y)!r}")
        for z in z_set:
            if z not in dag.nodes:
                raise ValueError(f"unknown adjustment variable: {z!r}")

        unobs_used = sorted(z_set & set(dag.unobserved_nodes))
        if unobs_used:
            return {
                "ok": False,
                "criterion": "backdoor",
                "decision": "deny",
                "reason": f"unobserved_variable_in_adjustment_set:{','.join(unobs_used)}",
            }

        desc_x = dag.descendants([x])
        post_treatment = sorted(z_set & (desc_x | {x, y}))
        if post_treatment:
            return {
                "ok": False,
                "criterion": "backdoor",
                "decision": "deny",
                "reason": f"post_treatment_or_outcome_conditioning_forbidden:{','.join(post_treatment)}",
            }

        g_under_x = dag.mutilate_outgoing([x])
        separated = g_under_x.is_d_separated(x, y, z_set)
        if not separated:
            colliders = g_under_x.find_colliders_conditioned(z_set)
            reason = (
                f"collider_bias_opened_backdoor_path:{','.join(colliders)}"
                if colliders and g_under_x.is_d_separated(x, y, ())
                else "unblocked_backdoor_confounding_path"
            )
            return {
                "ok": False,
                "criterion": "backdoor",
                "decision": "deny",
                "reason": reason,
            }

        return {
            "ok": True,
            "criterion": "backdoor",
            "decision": "allow",
            "reason": "backdoor_criterion_satisfied",
            "adjustment_set": sorted(z_set),
        }

    @staticmethod
    def verify_frontdoor(
        dag: CausalDAG,
        *,
        treatment: str,
        outcome: str,
        mediator_set: Iterable[str],
    ) -> Dict[str, Any]:
        x = str(treatment).strip()
        y = str(outcome).strip()
        m_set = {str(m).strip() for m in mediator_set if str(m).strip()}
        if not m_set:
            return {"ok": False, "criterion": "frontdoor", "decision": "deny", "reason": "empty_frontdoor_mediator_set"}
        if x not in dag.nodes or y not in dag.nodes or x == y:
            raise ValueError(f"invalid treatment/outcome pair: {(x, y)!r}")
        if m_set & set(dag.unobserved_nodes):
            return {"ok": False, "criterion": "frontdoor", "decision": "deny", "reason": "unobserved_frontdoor_mediator"}
        if m_set & {x, y}:
            return {"ok": False, "criterion": "frontdoor", "decision": "deny", "reason": "mediator_overlaps_treatment_or_outcome"}

        # 1. M intercepts all directed paths from X to Y
        q = deque([x])
        seen = {x}
        while q:
            u = q.popleft()
            if u == y:
                return {
                    "ok": False,
                    "criterion": "frontdoor",
                    "decision": "deny",
                    "reason": "frontdoor_unintercepted_direct_path",
                }
            for c in dag.children_map[u]:
                if c not in m_set and c not in seen:
                    seen.add(c)
                    q.append(c)

        # 2. No unblocked backdoor path from X to M
        g_under_x = dag.mutilate_outgoing([x])
        if not g_under_x.is_d_separated(x, m_set, ()):
            return {
                "ok": False,
                "criterion": "frontdoor",
                "decision": "deny",
                "reason": "frontdoor_x_to_mediator_confounded",
            }

        # 3. All backdoor paths from M to Y are blocked by X
        g_under_m = dag.mutilate_outgoing(m_set)
        if not g_under_m.is_d_separated(m_set, y, {x}):
            return {
                "ok": False,
                "criterion": "frontdoor",
                "decision": "deny",
                "reason": "frontdoor_mediator_to_outcome_confounded",
            }

        return {
            "ok": True,
            "criterion": "frontdoor",
            "decision": "allow",
            "reason": "frontdoor_criterion_satisfied",
            "mediator_set": sorted(m_set),
        }

    @classmethod
    def verify_causal_claim(
        cls,
        dag: Union[CausalDAG, Mapping[str, Any]],
        *,
        treatment: str,
        outcome: str,
        adjustment_set: Iterable[str] = (),
        mediator_set: Iterable[str] = (),
        interventional_do: bool = False,
    ) -> Dict[str, Any]:
        """Verify whether a causal effect claim ``X -> Y`` is structurally identified."""
        g = dag if isinstance(dag, CausalDAG) else CausalDAG.from_dict(dag)
        if interventional_do:
            # Under physical do(X), incoming edges to X are severed; still must not condition on post-treatment/colliders!
            g_do = g.mutilate_incoming([treatment])
            return cls.verify_backdoor(g_do, treatment=treatment, outcome=outcome, adjustment_set=adjustment_set)

        m_list = [str(m).strip() for m in mediator_set if str(m).strip()]
        if m_list:
            fd = cls.verify_frontdoor(g, treatment=treatment, outcome=outcome, mediator_set=m_list)
            if fd["ok"]:
                return fd
        return cls.verify_backdoor(g, treatment=treatment, outcome=outcome, adjustment_set=adjustment_set)

    @staticmethod
    def select_minimal_do_interventions(
        *,
        candidate_dags: Sequence[Union[CausalDAG, Mapping[str, Any]]],
        target_cause: str,
        target_effect: str,
        intervention_costs: Mapping[str, Union[Decimal, int, float, str]],
    ) -> Dict[str, Any]:
        """Select lowest-cost single ``do(V)`` intervention separating causal vs. non-causal DAGs."""
        if len(candidate_dags) < 2:
            raise ValueError("at least 2 candidate_dags are required for interventional discrimination")
        parsed = [d if isinstance(d, CausalDAG) else CausalDAG.from_dict(d) for d in candidate_dags]
        src = str(target_cause).strip()
        dst = str(target_effect).strip()

        best_var: Optional[str] = None
        best_cost: Optional[Decimal] = None
        evaluated: List[Dict[str, Any]] = []

        for var_raw, raw_cost in sorted(intervention_costs.items()):
            v = str(var_raw).strip()
            cost = _dec_cost(raw_cost)
            signatures: Set[Tuple[bool, bool]] = set()
            valid = True
            for g in parsed:
                if v not in g.nodes or src not in g.nodes or dst not in g.nodes:
                    valid = False
                    break
                if v in g.unobserved_nodes:
                    valid = False
                    break
                g_do = g.mutilate_incoming([v])
                # Observable interventional response signature: (dst in Desc(v), src in Desc(v))
                desc_v = g_do.descendants([v])
                signatures.add((dst in desc_v, src in desc_v))
            if not valid:
                continue
            discriminates_all = len(signatures) == len(parsed)
            discriminates_some = len(signatures) > 1
            evaluated.append(
                {
                    "variable": v,
                    "cost": str(cost),
                    "distinct_signatures": len(signatures),
                    "discriminates_all": discriminates_all,
                    "discriminates_some": discriminates_some,
                }
            )
            if discriminates_all and (best_cost is None or (cost, v) < (best_cost, best_var or "")):
                best_cost = cost
                best_var = v

        if best_var is None:
            # Fallback to best partial discriminator if no single variable separates every graph
            for item in evaluated:
                if item["discriminates_some"]:
                    c = Decimal(item["cost"])
                    if best_cost is None or (c, item["variable"]) < (best_cost, best_var or ""):
                        best_cost = c
                        best_var = item["variable"]

        ok = best_var is not None
        return {
            "ok": ok,
            "decision": "allow" if ok else "escalate",
            "recommended_do_variable": best_var,
            "cost": str(best_cost) if best_cost is not None else None,
            "reason": (
                f"minimal_do_intervention_selected:{best_var}"
                if ok
                else "no_single_intervention_discriminates_candidates"
            ),
            "candidates_evaluated": evaluated,
        }


__all__ = [
    "CausalDAG",
    "CausalIdentificationVerifier",
]
