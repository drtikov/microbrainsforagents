"""3-Valued Metric Temporal Logic (MTLf) Obligation Monitor & Workflow DAG Verifier (pure stdlib).

Zero external dependencies, zero bare ``assert`` statements (all invariants remain
active under ``python -O``), exact ``Decimal`` timestamps for deadline algebra:

  1. :class:`PrecedenceContract`: ``not action W pre`` (optional staleness window
     and argument binding key).
  2. :class:`BoundedResponseObligation`: ``G(trigger -> F_[0, max_sec] discharge)``
     bounded by both step count and elapsed ``Decimal`` seconds.
  3. :class:`PersistenceUntil`: ``hold U release`` enforcing a held invariant until
     its matching release action executes.
  4. :class:`TemporalObligationMonitor`: Stateful 3-valued finite-trace monitor
     (``SATISFIED``, ``PENDING_OBLIGATION``, ``VIOLATED``) with ``Stop``-gate
     readiness checking and JSON snapshot persistence.
  5. :class:`WorkflowDAGVerifier`: Bounded acyclic conditional plan verifier
     enforcing acyclicity, total branch coverage, exact ``Decimal`` worst-case
     cumulative path cost, and temporal cleanup completeness across all edges
     (including ``on_error`` paths).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

NumericLike = Union[Decimal, int, float, str]

STATUS_SATISFIED = "SATISFIED"
STATUS_PENDING_OBLIGATION = "PENDING_OBLIGATION"
STATUS_VIOLATED = "VIOLATED"


def _to_dec(value: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal string: {value!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")


def _matches_prefix(tool_name: str, prefix: str) -> bool:
    t = str(tool_name or "").strip().lower()
    p = str(prefix or "").strip().lower()
    return bool(p) and t.startswith(p)


def _bind_value(args: Mapping[str, Any], bind_key: Optional[str]) -> str:
    if not bind_key:
        return "*"
    raw = args.get(bind_key)
    return "*" if raw is None else str(raw).strip()


@dataclass(frozen=True)
class PrecedenceContract:
    """Requires ``prerequisite_tool_prefix`` to succeed before ``guarded_tool_prefix``."""

    contract_id: str
    prerequisite_tool_prefix: str
    guarded_tool_prefix: str
    max_staleness_s: Optional[Decimal] = None
    bind_key: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.contract_id).strip():
            raise ValueError("contract_id must be non-empty")
        if self.max_staleness_s is not None:
            ms = _to_dec(self.max_staleness_s, label="max_staleness_s")
            if ms < Decimal("0"):
                raise ValueError("max_staleness_s must be >= 0")
            object.__setattr__(self, "max_staleness_s", ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "prerequisite_tool_prefix": self.prerequisite_tool_prefix,
            "guarded_tool_prefix": self.guarded_tool_prefix,
            "max_staleness_s": str(self.max_staleness_s) if self.max_staleness_s is not None else None,
            "bind_key": self.bind_key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PrecedenceContract":
        return cls(
            contract_id=str(data["contract_id"]),
            prerequisite_tool_prefix=str(data["prerequisite_tool_prefix"]),
            guarded_tool_prefix=str(data["guarded_tool_prefix"]),
            max_staleness_s=data.get("max_staleness_s"),
            bind_key=data.get("bind_key"),
        )


@dataclass(frozen=True)
class BoundedResponseObligation:
    """Requires ``discharge_tool_prefix`` after ``trigger_tool_prefix`` within step/time deadlines."""

    obligation_id: str
    trigger_tool_prefix: str
    discharge_tool_prefix: str
    max_steps: int
    max_sec: Decimal
    bind_key: Optional[str] = None
    compensator_tool: Optional[str] = None

    def __post_init__(self) -> None:
        if not str(self.obligation_id).strip():
            raise ValueError("obligation_id must be non-empty")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be int >= 1")
        ms = _to_dec(self.max_sec, label="max_sec")
        if ms < Decimal("0"):
            raise ValueError("max_sec must be >= 0")
        object.__setattr__(self, "max_sec", ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "trigger_tool_prefix": self.trigger_tool_prefix,
            "discharge_tool_prefix": self.discharge_tool_prefix,
            "max_steps": self.max_steps,
            "max_sec": str(self.max_sec),
            "bind_key": self.bind_key,
            "compensator_tool": self.compensator_tool,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoundedResponseObligation":
        return cls(
            obligation_id=str(data["obligation_id"]),
            trigger_tool_prefix=str(data["trigger_tool_prefix"]),
            discharge_tool_prefix=str(data["discharge_tool_prefix"]),
            max_steps=int(data["max_steps"]),
            max_sec=data["max_sec"],
            bind_key=data.get("bind_key"),
            compensator_tool=data.get("compensator_tool"),
        )


@dataclass(frozen=True)
class PersistenceUntil:
    """Enforces ``args[hold_predicate_key] == expected_hold_value`` until ``release_tool_prefix``."""

    contract_id: str
    hold_predicate_key: str
    expected_hold_value: Any
    release_tool_prefix: str
    trigger_tool_prefix: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "hold_predicate_key": self.hold_predicate_key,
            "expected_hold_value": self.expected_hold_value,
            "release_tool_prefix": self.release_tool_prefix,
            "trigger_tool_prefix": self.trigger_tool_prefix,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PersistenceUntil":
        return cls(
            contract_id=str(data["contract_id"]),
            hold_predicate_key=str(data["hold_predicate_key"]),
            expected_hold_value=data["expected_hold_value"],
            release_tool_prefix=str(data["release_tool_prefix"]),
            trigger_tool_prefix=data.get("trigger_tool_prefix"),
        )


class TemporalObligationMonitor:
    """Stateful 3-valued finite-trace MTLf monitor over tool execution traces."""

    def __init__(
        self,
        *,
        precedence_contracts: Sequence[PrecedenceContract] = (),
        response_obligations: Sequence[BoundedResponseObligation] = (),
        persistence_contracts: Sequence[PersistenceUntil] = (),
    ) -> None:
        self.precedence_contracts: List[PrecedenceContract] = list(precedence_contracts)
        self.response_obligations: List[BoundedResponseObligation] = list(response_obligations)
        self.persistence_contracts: List[PersistenceUntil] = list(persistence_contracts)
        self.step: int = 0
        # (contract_id, bind_val) -> Decimal timestamp_s
        self._satisfied_prereqs: Dict[str, Decimal] = {}
        # key "{obligation_id}::{bind_val}" -> open record dict
        self._open_obligations: Dict[str, Dict[str, Any]] = {}
        # contract_id -> bool active
        self._active_persistence: Dict[str, bool] = {
            c.contract_id: (c.trigger_tool_prefix is None) for c in self.persistence_contracts
        }
        self._expired_violations: List[Dict[str, Any]] = []

    def _collect_expired(self, now_dec: Decimal) -> List[Dict[str, Any]]:
        expired: List[Dict[str, Any]] = []
        spec_map = {o.obligation_id: o for o in self.response_obligations}
        for key, rec in sorted(self._open_obligations.items()):
            spec = spec_map.get(rec["obligation_id"])
            if spec is None:
                continue
            opened_step = int(rec["opened_step"])
            opened_at = _to_dec(rec["opened_at_s"], label="opened_at_s")
            steps_elapsed = self.step - opened_step
            sec_elapsed = now_dec - opened_at
            if steps_elapsed > spec.max_steps or sec_elapsed > spec.max_sec:
                expired.append(
                    {
                        "key": key,
                        "obligation_id": spec.obligation_id,
                        "bind_value": rec["bind_value"],
                        "opened_step": opened_step,
                        "opened_at_s": str(opened_at),
                        "steps_elapsed": steps_elapsed,
                        "sec_elapsed": str(sec_elapsed),
                        "max_steps": spec.max_steps,
                        "max_sec": str(spec.max_sec),
                        "discharge_tool_prefix": spec.discharge_tool_prefix,
                        "compensator_tool": spec.compensator_tool,
                    }
                )
        return expired

    def check_pre_step(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
        *,
        now_s: NumericLike,
    ) -> Dict[str, Any]:
        arg_map = args if isinstance(args, Mapping) else {}
        now_dec = _to_dec(now_s, label="now_s")
        expired = self._collect_expired(now_dec)
        compensators = [e["compensator_tool"] for e in expired if e.get("compensator_tool")]

        # 1. Fail closed on expired response obligations (unless executing their own discharge/compensator)
        if expired:
            t_low = str(tool_name or "").strip().lower()
            is_recovery = any(
                (e.get("discharge_tool_prefix") and t_low.startswith(str(e["discharge_tool_prefix"]).lower()))
                or (e.get("compensator_tool") and t_low.startswith(str(e["compensator_tool"]).lower()))
                for e in expired
            )
            if not is_recovery:
                return {
                    "ok": False,
                    "decision": "deny",
                    "status": STATUS_VIOLATED,
                    "reason": f"obligation_deadline_expired:{expired[0]['obligation_id']}",
                    "expired_obligations": expired,
                    "compensators_due": compensators,
                }

        # 2. Check PrecedenceContract prerequisites
        for pc in self.precedence_contracts:
            if _matches_prefix(tool_name, pc.guarded_tool_prefix):
                bval = _bind_value(arg_map, pc.bind_key)
                pkey = f"{pc.contract_id}::{bval}"
                ts = self._satisfied_prereqs.get(pkey)
                if ts is None:
                    return {
                        "ok": False,
                        "decision": "deny",
                        "status": STATUS_VIOLATED,
                        "reason": f"precedence_prerequisite_missing:{pc.contract_id}",
                        "expired_obligations": expired,
                        "compensators_due": compensators,
                    }
                if pc.max_staleness_s is not None and (now_dec - ts) > pc.max_staleness_s:
                    return {
                        "ok": False,
                        "decision": "deny",
                        "status": STATUS_VIOLATED,
                        "reason": f"precedence_prerequisite_stale:{pc.contract_id}",
                        "expired_obligations": expired,
                        "compensators_due": compensators,
                    }

        # 3. Check active PersistenceUntil invariants (allow release tool itself)
        for p_con in self.persistence_contracts:
            if not self._active_persistence.get(p_con.contract_id, False):
                continue
            if _matches_prefix(tool_name, p_con.release_tool_prefix):
                continue
            if p_con.hold_predicate_key in arg_map and arg_map[p_con.hold_predicate_key] != p_con.expected_hold_value:
                return {
                    "ok": False,
                    "decision": "deny",
                    "status": STATUS_VIOLATED,
                    "reason": f"persistence_invariant_violated:{p_con.contract_id}",
                    "expired_obligations": expired,
                    "compensators_due": compensators,
                }

        return {
            "ok": True,
            "decision": "allow",
            "status": STATUS_PENDING_OBLIGATION if self._open_obligations else STATUS_SATISFIED,
            "reason": "temporal_pre_step_ok",
            "expired_obligations": expired,
            "compensators_due": compensators,
        }

    def record_post_step(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
        *,
        succeeded: bool,
        now_s: NumericLike,
    ) -> Dict[str, Any]:
        arg_map = args if isinstance(args, Mapping) else {}
        now_dec = _to_dec(now_s, label="now_s")
        self.step += 1

        if succeeded:
            for pc in self.precedence_contracts:
                if _matches_prefix(tool_name, pc.prerequisite_tool_prefix):
                    bval = _bind_value(arg_map, pc.bind_key)
                    self._satisfied_prereqs[f"{pc.contract_id}::{bval}"] = now_dec

            for p_con in self.persistence_contracts:
                if p_con.trigger_tool_prefix and _matches_prefix(tool_name, p_con.trigger_tool_prefix):
                    self._active_persistence[p_con.contract_id] = True
                if _matches_prefix(tool_name, p_con.release_tool_prefix):
                    self._active_persistence[p_con.contract_id] = False

            for ob in self.response_obligations:
                bval = _bind_value(arg_map, ob.bind_key)
                key = f"{ob.obligation_id}::{bval}"
                if _matches_prefix(tool_name, ob.discharge_tool_prefix):
                    self._open_obligations.pop(key, None)
                elif ob.compensator_tool and _matches_prefix(tool_name, ob.compensator_tool):
                    self._open_obligations.pop(key, None)
                elif _matches_prefix(tool_name, ob.trigger_tool_prefix):
                    self._open_obligations[key] = {
                        "obligation_id": ob.obligation_id,
                        "bind_value": bval,
                        "opened_step": self.step,
                        "opened_at_s": str(now_dec),
                        "discharge_tool_prefix": ob.discharge_tool_prefix,
                        "compensator_tool": ob.compensator_tool,
                    }

        expired = self._collect_expired(now_dec)
        if expired:
            self._expired_violations = expired
        status = (
            STATUS_VIOLATED
            if expired
            else (STATUS_PENDING_OBLIGATION if self._open_obligations else STATUS_SATISFIED)
        )
        return {
            "step": self.step,
            "status": status,
            "open_obligations": list(self._open_obligations.values()),
            "expired_obligations": expired,
        }

    def check_completion_readiness(self, *, now_s: NumericLike) -> Dict[str, Any]:
        now_dec = _to_dec(now_s, label="now_s")
        expired = self._collect_expired(now_dec)
        open_list = list(self._open_obligations.values())
        if expired:
            comps = [e["compensator_tool"] for e in expired if e.get("compensator_tool")]
            ids = ", ".join(e["obligation_id"] for e in expired)
            return {
                "ready": False,
                "status": STATUS_VIOLATED,
                "reason": "obligation_deadline_expired",
                "open_obligations": open_list,
                "expired_obligations": expired,
                "compensators_due": comps,
                "obligation_discharge_hint": (
                    f"Expired temporal obligation(s): {ids}. Execute compensator(s): {comps or 'manual_recovery'}."
                ),
            }
        if open_list:
            hints = [
                f"{rec['obligation_id']} (discharge via '{rec['discharge_tool_prefix']}')"
                for rec in open_list
            ]
            return {
                "ready": False,
                "status": STATUS_PENDING_OBLIGATION,
                "reason": "pending_temporal_obligations",
                "open_obligations": open_list,
                "expired_obligations": [],
                "compensators_due": [],
                "obligation_discharge_hint": "Discharge open obligation(s) before stopping: " + "; ".join(hints),
            }
        return {
            "ready": True,
            "status": STATUS_SATISFIED,
            "reason": "all_temporal_obligations_satisfied",
            "open_obligations": [],
            "expired_obligations": [],
            "compensators_due": [],
            "obligation_discharge_hint": "",
        }

    def export_state(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "precedence_contracts": [c.to_dict() for c in self.precedence_contracts],
            "response_obligations": [o.to_dict() for o in self.response_obligations],
            "persistence_contracts": [p.to_dict() for p in self.persistence_contracts],
            "satisfied_prereqs": {k: str(v) for k, v in self._satisfied_prereqs.items()},
            "open_obligations": dict(self._open_obligations),
            "active_persistence": dict(self._active_persistence),
        }

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> "TemporalObligationMonitor":
        mon = cls(
            precedence_contracts=[
                PrecedenceContract.from_dict(x) for x in (data.get("precedence_contracts") or ())
            ],
            response_obligations=[
                BoundedResponseObligation.from_dict(x) for x in (data.get("response_obligations") or ())
            ],
            persistence_contracts=[
                PersistenceUntil.from_dict(x) for x in (data.get("persistence_contracts") or ())
            ],
        )
        mon.load_state(data)
        return mon

    def load_state(self, data: Mapping[str, Any]) -> None:
        if "step" in data:
            self.step = int(data["step"])
        if isinstance(data.get("satisfied_prereqs"), Mapping):
            self._satisfied_prereqs = {
                str(k): _to_dec(v, label="prereq_ts") for k, v in data["satisfied_prereqs"].items()
            }
        if isinstance(data.get("open_obligations"), Mapping):
            self._open_obligations = {
                str(k): dict(v) for k, v in data["open_obligations"].items() if isinstance(v, Mapping)
            }
        if isinstance(data.get("active_persistence"), Mapping):
            self._active_persistence = {
                str(k): bool(v) for k, v in data["active_persistence"].items()
            }


class WorkflowDAGVerifier:
    """Static verifier for bounded acyclic conditional workflow DAGs with cleanup obligations."""

    MAX_NODES = 64
    MAX_DEPTH = 16

    @classmethod
    def verify_dag(
        cls,
        dag: Mapping[str, Any],
        *,
        max_total_cost: Optional[NumericLike] = None,
        max_depth: int = MAX_DEPTH,
    ) -> Dict[str, Any]:
        if not isinstance(dag, Mapping):
            return {"ok": False, "decision": "deny", "reason": "workflow_dag_must_be_mapping"}
        raw_nodes = dag.get("nodes")
        if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)) or not raw_nodes:
            return {"ok": False, "decision": "deny", "reason": "workflow_dag_missing_nodes"}
        if len(raw_nodes) > cls.MAX_NODES:
            return {"ok": False, "decision": "deny", "reason": f"workflow_dag_too_large:{len(raw_nodes)}>{cls.MAX_NODES}"}

        node_map: Dict[str, Dict[str, Any]] = {}
        for idx, raw in enumerate(raw_nodes):
            if not isinstance(raw, Mapping) or not str(raw.get("id") or "").strip():
                return {"ok": False, "decision": "deny", "reason": f"invalid_dag_node:{idx}"}
            nid = str(raw["id"]).strip()
            if nid in node_map:
                return {"ok": False, "decision": "deny", "reason": f"duplicate_dag_node_id:{nid}"}
            try:
                cost = _to_dec(raw.get("cost", "0"), label=f"node[{nid}].cost")
                if cost < Decimal("0"):
                    raise ValueError("negative_node_cost")
            except ValueError as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_node_cost:{exc}"}
            branches = list(raw.get("branches") or ())
            node_map[nid] = {
                "id": nid,
                "tool": str(raw.get("tool") or ""),
                "cost": cost,
                "branches": branches,
                "on_error": str(raw["on_error"]).strip() if raw.get("on_error") else None,
                "opens_obligation": str(raw["opens_obligation"]).strip() if raw.get("opens_obligation") else None,
                "discharges_obligation": (
                    str(raw["discharges_obligation"]).strip() if raw.get("discharges_obligation") else None
                ),
            }

        root_id = str(dag.get("root") or next(iter(node_map.keys()))).strip()
        if root_id not in node_map:
            return {"ok": False, "decision": "deny", "reason": f"unknown_dag_root:{root_id}"}

        # 1. Validate edges & branch completeness
        adj: Dict[str, List[str]] = {}
        for nid, nd in node_map.items():
            targets: List[str] = []
            branches = nd["branches"]
            if branches:
                has_else = False
                for br in branches:
                    if not isinstance(br, Mapping) or not str(br.get("next") or "").strip():
                        return {"ok": False, "decision": "deny", "reason": f"invalid_branch_in_node:{nid}"}
                    tgt = str(br["next"]).strip()
                    if tgt not in node_map:
                        return {"ok": False, "decision": "deny", "reason": f"dangling_branch_target:{nid}->{tgt}"}
                    when_s = str(br.get("when") or "").strip().lower()
                    if when_s in ("else", "default", "*"):
                        has_else = True
                    targets.append(tgt)
                if not has_else:
                    return {"ok": False, "decision": "deny", "reason": f"incomplete_branch_coverage:{nid}"}
            if nd["on_error"] is not None:
                if nd["on_error"] not in node_map:
                    return {"ok": False, "decision": "deny", "reason": f"dangling_error_target:{nid}->{nd['on_error']}"}
                targets.append(nd["on_error"])
            adj[nid] = list(dict.fromkeys(targets))

        # 2. Cycle detection (DFS 3-color) & topological order
        color: Dict[str, int] = {}
        topo_rev: List[str] = []

        def _dfs_cycle(u: str) -> bool:
            color[u] = 1
            for v in adj[u]:
                c = color.get(v, 0)
                if c == 1:
                    return True
                if c == 0 and _dfs_cycle(v):
                    return True
            color[u] = 2
            topo_rev.append(u)
            return False

        if _dfs_cycle(root_id):
            return {"ok": False, "decision": "deny", "reason": "workflow_dag_cycle_detected"}

        topo = list(reversed(topo_rev))

        # 3. Worst-case depth & cumulative Decimal cost DP
        best_depth: Dict[str, int] = {root_id: 1}
        best_cost: Dict[str, Decimal] = {root_id: node_map[root_id]["cost"]}
        for u in topo:
            d_u = best_depth.get(u, 1)
            c_u = best_cost.get(u, node_map[u]["cost"])
            for v in adj[u]:
                cand_d = d_u + 1
                cand_c = c_u + node_map[v]["cost"]
                if cand_d > best_depth.get(v, 0):
                    best_depth[v] = cand_d
                if cand_c > best_cost.get(v, Decimal("-1")):
                    best_cost[v] = cand_c

        max_path_depth = max(best_depth.values())
        max_path_cost = max(best_cost.values())
        if max_path_depth > max_depth:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"workflow_dag_depth_exceeded:{max_path_depth}>{max_depth}",
            }
        if max_total_cost is not None:
            cap = _to_dec(max_total_cost, label="max_total_cost")
            if max_path_cost > cap:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": f"workflow_dag_cost_budget_exceeded:{max_path_cost}>{cap}",
                }

        # 4. Obligation cleanup completeness over ALL reachable root-to-leaf paths (memoized by (node, open_set))
        seen_states: Set[Tuple[str, FrozenSet[str]]] = set()
        leaked: List[Dict[str, Any]] = []

        def _check_paths(u: str, open_obs: FrozenSet[str]) -> None:
            if leaked:
                return
            st_key = (u, open_obs)
            if st_key in seen_states:
                return
            seen_states.add(st_key)
            nd = node_map[u]
            cur = set(open_obs)
            if nd["discharges_obligation"]:
                cur.discard(nd["discharges_obligation"])
            if nd["opens_obligation"]:
                cur.add(nd["opens_obligation"])
            next_obs = frozenset(cur)
            if not adj[u]:
                if next_obs:
                    leaked.append({"leaf_node": u, "undischarged": sorted(next_obs)})
                return
            for v in adj[u]:
                _check_paths(v, next_obs)

        _check_paths(root_id, frozenset())
        if leaked:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"workflow_dag_undischarged_obligation_at_leaf:{leaked[0]['leaf_node']}:{leaked[0]['undischarged']}",
                "leaked_obligations": leaked,
            }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "workflow_dag_verified",
            "node_count": len(topo),
            "max_path_depth": max_path_depth,
            "max_cumulative_cost": str(max_path_cost),
        }


__all__ = [
    "BoundedResponseObligation",
    "PersistenceUntil",
    "PrecedenceContract",
    "STATUS_PENDING_OBLIGATION",
    "STATUS_SATISFIED",
    "STATUS_VIOLATED",
    "TemporalObligationMonitor",
    "WorkflowDAGVerifier",
]
