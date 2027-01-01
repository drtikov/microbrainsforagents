"""Transactional Multi-Slot `CausalEffectDAG` Coordinator (`v0.58.0`).

Orchestrates bounded (<=16 node) acyclic effect workflows across heterogeneous routes
(`local_orders_sqlite_v2`, `http_change_feed_v1`, `physical_workcell_v1`) with:
  - Strict ascending canonical multi-resource lock acquisition (deadlock freedom)
  - Cryptographic predecessor `effect-bundle/3` artifact digest pinning inside `BEGIN IMMEDIATE`
  - Non-compensating blast-radius freeze (`FROZEN_AMBIGUITY` / `FROZEN_VIOLATION`): blocks
    both downstream steps and `RELEASE_INTERLOCK` teardown nodes under uncertainty.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.causal_effect_dag import (
    CausalEffectDAGSpec,
    DagNodeRole,
    build_effect_dag_bundle_v1,
    canonicalize_multi_resource_locks,
    evaluate_dag_node_gate,
)
from ..core.causal_effect_kernel import EffectOutcome, canonical_digest, canonical_encode
from ..core.effect_bundle import BundleOutcome, verify_effect_bundle_v3
from .effect_coordinator import EffectCoordinator


def inspect_dag_status(host: Any, *, dag_id: Optional[str] = None) -> Dict[str, Any]:
    """Read-only status inspector for `effect_dags` and `effect_dag_nodes` (`--offline`)."""
    if not host.registry.path.is_file():
        return {"schema": "effect-dag-status/1", "dags": []}
    dags: List[Dict[str, Any]] = []
    with host.registry.transaction(False) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_dags'").fetchone():
            return {"schema": "effect-dag-status/1", "dags": []}
        if dag_id is not None:
            rows = db.execute("SELECT * FROM effect_dags WHERE dag_id=?", (str(dag_id),)).fetchall()
        else:
            rows = db.execute("SELECT * FROM effect_dags ORDER BY created_at ASC").fetchall()
        for r in rows:
            did = str(r["dag_id"])
            nodes = [
                {
                    "node_idx": int(nr["node_idx"]),
                    "node_key": str(nr["node_key"]),
                    "slot_id": nr["slot_id"],
                    "node_role": str(nr["node_role"]),
                    "parent_mask": int(nr["parent_mask"]),
                    "parent_bundle_pins": json.loads(str(nr["parent_bundle_pins_json"] or "{}")),
                    "node_state": str(nr["node_state"]),
                }
                for nr in db.execute(
                    "SELECT * FROM effect_dag_nodes WHERE dag_id=? ORDER BY node_idx ASC", (did,)
                ).fetchall()
            ]
            dags.append(
                {
                    "dag_id": did,
                    "tenant": str(r["tenant"]),
                    "site": str(r["site"]),
                    "workflow_request_id": str(r["workflow_request_id"]),
                    "spec_digest": str(r["spec_digest"]),
                    "dag_state": str(r["dag_state"]),
                    "freeze_reason": str(r["freeze_reason"]),
                    "nodes": nodes,
                }
            )
    return {"schema": "effect-dag-status/1", "dags": dags}


class EffectDAGCoordinator:
    """Host-owned multi-slot DAG orchestrator enforcing predecessor pins & blast-radius freeze."""

    def __init__(self, host: Any) -> None:
        self.host = host
        self.coordinator = EffectCoordinator(host)

    def acquire_multi_resource_locks_in_tx(
        self,
        db: Any,
        *,
        slot_id: str,
        fence_generation: int,
        lock_keys: Sequence[str],
        now: float,
    ) -> Tuple[bool, str]:
        """Acquire all locks in canonical ascending SHA-256 rank order or fail without partial holds."""
        ranked, rc = canonicalize_multi_resource_locks(lock_keys)
        if rc != 0 or not ranked:
            return False, f"invalid_lock_rank_order:{rc}"
        # Pre-check every lock before mutating any row
        for rkey, _ in ranked:
            row = db.execute("SELECT slot_id, lock_state FROM effect_locks WHERE resource_key=?", (rkey,)).fetchone()
            if row is not None and str(row["slot_id"]) != str(slot_id):
                return False, f"resource_locked:{rkey}:{row['lock_state']}"
        for rkey, _ in ranked:
            db.execute(
                "INSERT INTO effect_locks(resource_key, slot_id, fence_generation, acquired_at, lock_state) "
                "VALUES(?,?,?,?, 'ACTIVE') ON CONFLICT(resource_key) DO UPDATE SET "
                "fence_generation=excluded.fence_generation, lock_state='ACTIVE' WHERE slot_id=excluded.slot_id",
                (rkey, str(slot_id), int(fence_generation), float(now)),
            )
        return True, "locks_acquired"

    def enroll_dag(self, spec: CausalEffectDAGSpec, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        did = spec.dag_id()
        spec_json = canonical_encode(spec.to_dict())
        spec_dig = spec.spec_digest()
        with self.host.registry.transaction(True) as db:
            existing = db.execute("SELECT dag_id, spec_digest, dag_state FROM effect_dags WHERE dag_id=?", (did,)).fetchone()
            if existing is not None:
                if str(existing["spec_digest"]) != spec_dig:
                    return {"ok": False, "reason": "dag_spec_conflict", "dag_id": did}
                return {"ok": True, "dag_id": did, "dag_state": str(existing["dag_state"]), "already_enrolled": True}
            db.execute(
                "INSERT INTO effect_dags("
                "dag_id, tenant, site, workflow_request_id, spec_json, spec_digest, "
                "dag_state, freeze_reason, created_at, updated_at"
                ") VALUES(?,?,?,?,?,?, 'ACTIVE', '', ?, ?)",
                (did, spec.tenant, spec.site, spec.workflow_request_id, spec_json, spec_dig, ts, ts),
            )
            for idx, node in enumerate(spec.nodes):
                db.execute(
                    "INSERT INTO effect_dag_nodes("
                    "dag_id, node_idx, node_key, slot_id, node_role, parent_mask, "
                    "parent_bundle_pins_json, node_state"
                    ") VALUES(?,?,?,NULL,?,?, '{}', 'PLANNED')",
                    (did, idx, node.node_key, node.node_role, int(spec.parent_masks[node.node_key])),
                )
        return {"ok": True, "dag_id": did, "dag_state": "ACTIVE", "spec_digest": spec_dig}

    def bind_node_slot(self, dag_id: str, node_key: str, slot_id: str, node_state: str) -> None:
        with self.host.registry.transaction(True) as db:
            db.execute(
                "UPDATE effect_dag_nodes SET slot_id=?, node_state=? WHERE dag_id=? AND node_key=?",
                (str(slot_id), str(node_state), str(dag_id), str(node_key)),
            )

    def _compute_masks(
        self,
        spec: CausalEffectDAGSpec,
        dag_id: str,
    ) -> Tuple[int, int, int, int, int, Dict[str, str], Dict[str, str]]:
        committed_mask = 0
        pin_mask = 0
        ambig_mask = 0
        viol_mask = 0
        aborted_mask = 0
        node_states: Dict[str, str] = {}
        verified_pins: Dict[str, str] = {}

        with self.host.registry.transaction(False) as db:
            rows = db.execute(
                "SELECT node_idx, node_key, slot_id, node_state FROM effect_dag_nodes "
                "WHERE dag_id=? ORDER BY node_idx ASC",
                (str(dag_id),),
            ).fetchall()
            for r in rows:
                idx = int(r["node_idx"])
                nk = str(r["node_key"])
                sid = r["slot_id"]
                cur_st = str(r["node_state"])
                bit = 1 << idx
                if sid:
                    eff = db.execute("SELECT state FROM cek_effects WHERE slot_id=?", (str(sid),)).fetchone()
                    bind = db.execute(
                        "SELECT final_disposition FROM effect_bindings WHERE slot_id=?", (str(sid),)
                    ).fetchone()
                    exp = db.execute(
                        "SELECT publication_state, artifact_path, artifact_digest, verdict_outcome "
                        "FROM effect_exports WHERE slot_id=?",
                        (str(sid),),
                    ).fetchone()
                    rec = db.execute(
                        "SELECT parked FROM effect_recovery WHERE slot_id=?", (str(sid),)
                    ).fetchone()
                    eff_st = str(eff[0]) if eff is not None else ""
                    fin_disp = str(bind[0] or "") if bind is not None else ""
                    pub_st = str(exp["publication_state"] or "") if exp is not None else ""
                    verdict = str(exp["verdict_outcome"] or "") if exp is not None else ""
                    art_path = str(exp["artifact_path"] or "") if exp is not None else ""
                    art_dig = str(exp["artifact_digest"] or "") if exp is not None else ""
                    parked = int(rec[0] or 0) == 1 if rec is not None else False

                    if eff_st == EffectOutcome.ISOLATED_VIOLATION or verdict == BundleOutcome.ISOLATED_VIOLATION:
                        viol_mask |= bit
                        cur_st = "ISOLATED_VIOLATION"
                    elif parked or eff_st in (EffectOutcome.IN_DOUBT_FENCED, EffectOutcome.DISPATCHED):
                        ambig_mask |= bit
                        cur_st = "IN_DOUBT_FENCED"
                    elif eff is None and cur_st == "ISOLATED_VIOLATION":
                        viol_mask |= bit
                    elif eff is None and cur_st in ("IN_DOUBT_FENCED", "PARKED_AMBIGUOUS"):
                        ambig_mask |= bit
                    elif fin_disp in ("CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"):
                        aborted_mask |= bit
                        cur_st = fin_disp
                    elif eff_st == EffectOutcome.COMMITTED and fin_disp == "COMMITTED_VERIFIED":
                        committed_mask |= bit
                        cur_st = "COMMITTED_VERIFIED"
                        if pub_st == "PUBLISHED" and verdict == BundleOutcome.VERIFIED and art_dig and art_path:
                            ap = Path(art_path)
                            if ap.is_file():
                                obj = json.loads(ap.read_text(encoding="utf-8"))
                                if canonical_digest(obj) == art_dig:
                                    asg = db.execute(
                                        "SELECT profile_pin_json FROM effect_assignments "
                                        "WHERE slot_id=? ORDER BY created_at ASC LIMIT 1",
                                        (str(sid),),
                                    ).fetchone()
                                    pp_obj = json.loads(str(asg[0])) if (asg is not None and asg[0]) else None
                                    rep = verify_effect_bundle_v3(
                                        obj,
                                        art_dig,
                                        profile_pin=pp_obj,
                                        strict=bool(pp_obj is not None),
                                    )
                                    if rep.get("outcome") == BundleOutcome.VERIFIED:
                                        pin_mask |= bit
                                        verified_pins[nk] = art_dig
                else:
                    if cur_st == "ISOLATED_VIOLATION":
                        viol_mask |= bit
                    elif cur_st in ("IN_DOUBT_FENCED", "PARKED_AMBIGUOUS"):
                        ambig_mask |= bit
                node_states[nk] = cur_st

        return committed_mask, pin_mask, ambig_mask, viol_mask, aborted_mask, node_states, verified_pins

    def step_dag(
        self,
        spec: CausalEffectDAGSpec,
        *,
        executors: Mapping[str, Callable[[Any, Dict[str, str]], Dict[str, Any]]],
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Advance ready DAG nodes strictly under predecessor-pin & non-compensating freeze gates."""
        ts = float(time.time() if now is None else now)
        did = spec.dag_id()
        self.enroll_dag(spec, now=ts)

        node_count = len(spec.nodes)
        coupled_all = (1 << node_count) - 1
        committed_m, pin_m, ambig_m, viol_m, aborted_m, node_states, verified_pins = self._compute_masks(spec, did)

        decisions: Dict[str, Dict[str, Any]] = {}
        executed: List[str] = []
        dag_state = "ACTIVE"
        freeze_reason = ""

        if viol_m != 0:
            dag_state = "FROZEN_VIOLATION"
            freeze_reason = "node_isolated_violation"
        elif ambig_m != 0:
            dag_state = "FROZEN_AMBIGUITY"
            freeze_reason = "upstream_or_coupled_indoubt_freeze"

        for nk in spec.topo_order:
            nspec = next(x for x in spec.nodes if x.node_key == nk)
            idx = spec.key_to_idx[nk]
            st = node_states.get(nk, "PLANNED")
            if st in ("COMMITTED_VERIFIED", "CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED", "ISOLATED_VIOLATION", "IN_DOUBT_FENCED"):
                continue
            coupled_mask = (coupled_all ^ (1 << idx)) if nspec.node_role == DagNodeRole.RELEASE_INTERLOCK else 0
            gate = evaluate_dag_node_gate(
                node_count=node_count,
                target_node=idx,
                is_release_interlock=(nspec.node_role == DagNodeRole.RELEASE_INTERLOCK),
                parent_mask=spec.parent_masks[nk],
                coupled_group_mask=coupled_mask,
                committed_verified_mask=committed_m,
                bundle_pin_verified_mask=pin_m,
                ambiguous_in_doubt_mask=ambig_m,
                violation_mask=viol_m,
                aborted_closed_mask=aborted_m,
            )
            decisions[nk] = gate
            if not gate["dispatch_allowed"]:
                continue

            parent_pins = {p: verified_pins[p] for p in nspec.parents if p in verified_pins}
            with self.host.registry.transaction(True) as db:
                db.execute(
                    "UPDATE effect_dag_nodes SET parent_bundle_pins_json=? WHERE dag_id=? AND node_key=?",
                    (canonical_encode(parent_pins), did, nk),
                )
            fn = executors.get(nk)
            if fn is None:
                continue
            res = fn(nspec, parent_pins)
            executed.append(nk)
            if res.get("slot_id"):
                new_st = str(res.get("node_state") or res.get("state") or "EXECUTED")
                self.bind_node_slot(did, nk, str(res["slot_id"]), new_st)
            # Refresh masks after each step so subsequent nodes immediately see violations/ambiguity
            committed_m, pin_m, ambig_m, viol_m, aborted_m, node_states, verified_pins = self._compute_masks(spec, did)
            if viol_m != 0:
                dag_state = "FROZEN_VIOLATION"
                freeze_reason = "node_isolated_violation"
                break
            if ambig_m != 0:
                dag_state = "FROZEN_AMBIGUITY"
                freeze_reason = "upstream_or_coupled_indoubt_freeze"
                break

        if dag_state == "ACTIVE" and len(spec.nodes) > 0:
            if all(node_states.get(n.node_key) == "COMMITTED_VERIFIED" for n in spec.nodes):
                dag_state = "COMPLETED_VERIFIED"

        with self.host.registry.transaction(True) as db:
            db.execute(
                "UPDATE effect_dags SET dag_state=?, freeze_reason=?, updated_at=? WHERE dag_id=?",
                (dag_state, freeze_reason, ts, did),
            )
            for nk, st in node_states.items():
                db.execute(
                    "UPDATE effect_dag_nodes SET node_state=? WHERE dag_id=? AND node_key=?",
                    (st, did, nk),
                )

        return {
            "ok": dag_state == "COMPLETED_VERIFIED",
            "dag_id": did,
            "dag_state": dag_state,
            "freeze_reason": freeze_reason,
            "executed": executed,
            "decisions": decisions,
            "node_states": node_states,
            "verified_pins": verified_pins,
        }

    def export_dag_bundle_v1(
        self,
        spec: CausalEffectDAGSpec,
        *,
        profile_pins: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        did = spec.dag_id()
        node_entries: Dict[str, Dict[str, Any]] = {}
        eff_pins: Dict[str, Mapping[str, Any]] = dict(profile_pins or {})
        with self.host.registry.transaction(False) as db:
            rows = db.execute(
                "SELECT node_key, slot_id, parent_bundle_pins_json, node_state "
                "FROM effect_dag_nodes WHERE dag_id=? ORDER BY node_idx ASC",
                (did,),
            ).fetchall()
            for r in rows:
                nk = str(r["node_key"])
                sid = r["slot_id"]
                ppins = json.loads(str(r["parent_bundle_pins_json"] or "{}"))
                b_obj = None
                b_pin = ""
                if sid:
                    exp = db.execute(
                        "SELECT artifact_path, artifact_digest FROM effect_exports WHERE slot_id=?", (str(sid),)
                    ).fetchone()
                    if exp is not None and exp["artifact_path"] and Path(str(exp["artifact_path"])).is_file():
                        b_obj = json.loads(Path(str(exp["artifact_path"])).read_text(encoding="utf-8"))
                        b_pin = str(exp["artifact_digest"] or canonical_digest(b_obj))
                    if nk not in eff_pins:
                        asg = db.execute(
                            "SELECT profile_pin_json FROM effect_assignments "
                            "WHERE slot_id=? ORDER BY created_at ASC LIMIT 1",
                            (str(sid),),
                        ).fetchone()
                        if asg is not None and asg[0]:
                            eff_pins[nk] = json.loads(str(asg[0]))
                node_entries[nk] = {
                    "bundle": b_obj,
                    "pin": b_pin,
                    "parent_bundle_pins": ppins,
                    "node_state": str(r["node_state"]),
                }
        bundle = build_effect_dag_bundle_v1(spec=spec, node_entries=node_entries, profile_pins=eff_pins)
        out_path = self.host.root / f"effect_dag_bundle_v1_{did[:16]}.json"
        out_path.write_text(canonical_encode(bundle), encoding="utf-8")
        return {"ok": bundle["result"]["outcome"] == BundleOutcome.VERIFIED, "bundle": bundle, "path": str(out_path)}


__all__ = ["EffectDAGCoordinator", "inspect_dag_status"]
