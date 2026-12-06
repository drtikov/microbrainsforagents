"""Mini-OS 17: Federated Transactional Orchestration & Serializable Saga WAL Recovery (pure stdlib).

Coordinates autonomous agents operating across distinct domains (e.g., industrial `plc` +
`energy` grid + `supply_chain` + `finops`) via cryptographically signed `ResourceLeaseContract`
allocations, non-mutating staged `PREPARE` across `UniversalDomainEngine` participants,
kernel commit authority, and LIFO Saga compensation with serializable WAL recovery descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union
import uuid

from .minios_runtime import SagaJournal


@dataclass(frozen=True)
class ResourceLeaseContract:
    """Signed cross-domain capability & resource allocation lease."""

    lease_id: str
    issuer_domain: str
    consumer_domain: str
    resource_type: str
    quantity: float
    unit: str
    expires_at_s: float
    signature: str


def _canonical_lease_bytes(
    *,
    lease_id: str,
    issuer_domain: str,
    consumer_domain: str,
    resource_type: str,
    quantity: float,
    unit: str,
    expires_at_s: float,
) -> bytes:
    body = {
        "lease_id": str(lease_id),
        "issuer_domain": str(issuer_domain),
        "consumer_domain": str(consumer_domain),
        "resource_type": str(resource_type),
        "quantity": round(float(quantity), 6),
        "unit": str(unit),
        "expires_at_s": round(float(expires_at_s), 3),
    }
    return b"aetheris-resource-lease-v1|" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def mint_resource_lease(
    *,
    issuer_domain: str,
    consumer_domain: str,
    resource_type: str,
    quantity: float,
    unit: str,
    expires_at_s: float,
    root_secret: Union[str, bytes],
    lease_id: Optional[str] = None,
) -> ResourceLeaseContract:
    """Create an HMAC-SHA256 signed inter-domain resource lease."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        raise ValueError("root_secret must be non-empty")
    if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or not math.isfinite(float(quantity)) or float(quantity) <= 0.0:
        raise ValueError("quantity must be positive and finite")
    lid = str(lease_id or f"lease-{uuid.uuid4().hex[:12]}")
    msg = _canonical_lease_bytes(
        lease_id=lid,
        issuer_domain=issuer_domain,
        consumer_domain=consumer_domain,
        resource_type=resource_type,
        quantity=float(quantity),
        unit=unit,
        expires_at_s=float(expires_at_s),
    )
    sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return ResourceLeaseContract(
        lease_id=lid,
        issuer_domain=str(issuer_domain),
        consumer_domain=str(consumer_domain),
        resource_type=str(resource_type),
        quantity=float(quantity),
        unit=str(unit),
        expires_at_s=float(expires_at_s),
        signature=sig,
    )


def verify_resource_lease(
    lease: Optional[ResourceLeaseContract],
    root_secret: Union[str, bytes],
    *,
    now_s: Optional[float] = None,
    expected_consumer: Optional[str] = None,
    expected_resource_type: Optional[str] = None,
    min_quantity: float = 0.0,
) -> Dict[str, Any]:
    """Fail-closed verification of a cross-domain ResourceLeaseContract."""
    if lease is None:
        return {"ok": False, "reason": "missing_resource_lease"}
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        return {"ok": False, "reason": "missing_root_secret"}
    ts = float(time.time() if now_s is None else now_s)
    if ts > float(lease.expires_at_s):
        return {"ok": False, "reason": "resource_lease_expired"}
    if expected_consumer and str(lease.consumer_domain) != str(expected_consumer):
        return {"ok": False, "reason": f"lease_consumer_mismatch:{lease.consumer_domain}!={expected_consumer}"}
    if expected_resource_type and str(lease.resource_type) != str(expected_resource_type):
        return {"ok": False, "reason": f"lease_resource_mismatch:{lease.resource_type}!={expected_resource_type}"}
    if float(lease.quantity) + 1e-12 < float(min_quantity):
        return {"ok": False, "reason": f"insufficient_lease_quantity:{lease.quantity}<{min_quantity}"}

    msg = _canonical_lease_bytes(
        lease_id=lease.lease_id,
        issuer_domain=lease.issuer_domain,
        consumer_domain=lease.consumer_domain,
        resource_type=lease.resource_type,
        quantity=lease.quantity,
        unit=lease.unit,
        expires_at_s=lease.expires_at_s,
    )
    expected_sig = hmac.new(key, msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(str(lease.signature), expected_sig):
        return {"ok": False, "reason": "invalid_resource_lease_signature"}
    return {"ok": True, "reason": "ok", "lease_id": lease.lease_id}


@dataclass
class FederatedActionStep:
    """Single domain participant in a federated transactional orchestration run."""

    step_id: str
    domain: str
    tool_name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    required_lease: Optional[ResourceLeaseContract] = None
    expected_resource_type: Optional[str] = None
    min_lease_quantity: float = 0.0
    executor: Optional[Callable[[Dict[str, Any]], Any]] = None
    undo: Optional[Callable[[], Any]] = None
    compensation_spec: Optional[Dict[str, Any]] = None  # Serializable {"action": str, "args": {...}} for WAL recovery


class CrossDomainFederationBus:
    """Coordinates staged cross-domain orchestration with non-mutating PREPARE and serializable Saga WAL recovery."""

    def __init__(
        self,
        *,
        gateway: Any,
        root_secret: Union[str, bytes],
        kernel_client: Optional[Any] = None,
        saga_wal_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.gateway = gateway
        self.root_secret = root_secret
        self.kernel = kernel_client
        self.saga_wal_path: Optional[Path] = Path(saga_wal_path) if saga_wal_path is not None else None

    def _append_saga_wal(self, rec: Mapping[str, Any]) -> None:
        if self.saga_wal_path is None:
            return
        self.saga_wal_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"ts": round(time.time(), 6), **dict(rec)}, sort_keys=True, separators=(",", ":")) + "\n"
        with self.saga_wal_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def execute_federated_transaction(
        self,
        *,
        session_id: str,
        steps: Sequence[FederatedActionStep],
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if now_s is None else now_s)
        tx_id = f"fed-{uuid.uuid4().hex[:12]}"
        if self.kernel is not None:
            k_begin = self.kernel.tx_begin(session_id, tx_id=tx_id)
            tx_id = str(k_begin.get("tx_id") or tx_id)

        from .universal_runtime import UniversalDomainEngine

        prepared_steps: List[Dict[str, Any]] = []
        domain_commits: List[Callable[[], None]] = []
        # Phase 1: Non-mutating PREPARE (verify leases & stage domain evaluations without committing state)
        for step in steps:
            if step.required_lease is not None:
                l_res = verify_resource_lease(
                    step.required_lease,
                    self.root_secret,
                    now_s=ts,
                    expected_consumer=step.domain,
                    expected_resource_type=step.expected_resource_type,
                    min_quantity=step.min_lease_quantity,
                )
                if not l_res["ok"]:
                    if self.kernel is not None:
                        self.kernel.tx_rollback(tx_id, reason=str(l_res["reason"]))
                    return {
                        "committed": False,
                        "phase": "prepare",
                        "tx_id": tx_id,
                        "failed_step": step.step_id,
                        "domain": step.domain,
                        "reason": str(l_res["reason"]),
                        "step_results": prepared_steps,
                        "compensations": [],
                    }

            # Require undo or compensation_spec when executing side effects on require_saga domains
            envelopes = getattr(self.gateway, "envelopes", None) or {}
            target_env = envelopes.get(step.domain)
            requires_saga = bool(getattr(getattr(target_env, "spec", None), "require_saga", False))
            has_comp = step.undo is not None or step.compensation_spec is not None
            if requires_saga and step.executor is not None and not has_comp:
                if self.kernel is not None:
                    self.kernel.tx_rollback(tx_id, reason="saga_undo_required_for_domain")
                return {
                    "committed": False,
                    "phase": "prepare",
                    "tx_id": tx_id,
                    "failed_step": step.step_id,
                    "domain": step.domain,
                    "reason": "saga_undo_required_for_domain",
                    "step_results": prepared_steps,
                    "compensations": [],
                }

            eval_args = dict(step.args)
            if has_comp or step.executor is None:
                eval_args.setdefault("saga_registered", True)
                eval_args.setdefault("saga_id", tx_id)

            if isinstance(target_env, UniversalDomainEngine):
                if "observed_at_s" not in eval_args and not getattr(self.gateway, "strict_freshness", False):
                    eval_args["observed_at_s"] = ts
                prep_eval = target_env.prepare(step.tool_name, eval_args, now_s=ts)
                if prep_eval.allowed:
                    domain_commits.append(prep_eval.commit)
                v_obj = prep_eval.verdict
                upd = dict(eval_args)
                if v_obj.action == "project" and isinstance(v_obj.filtered, Mapping):
                    upd.update(v_obj.filtered)
                verdict = {
                    "matched": True,
                    "domain": step.domain,
                    "allowed": bool(v_obj.allowed),
                    "action": v_obj.action,
                    "reason": v_obj.reason,
                    "updated_args": upd if v_obj.action == "project" else None,
                    "verdict": v_obj.to_dict(),
                }
            elif hasattr(self.gateway, "_eval_specific_domain"):
                verdict = self.gateway._eval_specific_domain(step.domain, step.tool_name, eval_args, now_s=ts)
            else:
                verdict = self.gateway.evaluate_tool_call(step.tool_name, eval_args, now_s=ts)

            updated_args = dict(verdict.get("updated_args") if isinstance(verdict.get("updated_args"), Mapping) else step.args)
            step_rec = {
                "step_id": step.step_id,
                "domain": step.domain,
                "tool_name": step.tool_name,
                "allowed": bool(verdict.get("allowed", False)),
                "action": str(verdict.get("action") or "allow"),
                "reason": str(verdict.get("reason") or "ok"),
                "updated_args": updated_args,
            }
            prepared_steps.append(step_rec)
            if not step_rec["allowed"]:
                if self.kernel is not None:
                    self.kernel.tx_rollback(tx_id, reason=f"{step.step_id}:{step_rec['reason']}")
                return {
                    "committed": False,
                    "phase": "prepare",
                    "tx_id": tx_id,
                    "failed_step": step.step_id,
                    "domain": step.domain,
                    "reason": step_rec["reason"],
                    "step_results": prepared_steps,
                    "compensations": [],
                }

        if self.kernel is not None:
            digest = hashlib.sha256(
                json.dumps([s["step_id"] for s in prepared_steps], separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            self.kernel.tx_prepare(
                tx_id,
                vfs_merkle_root=digest,
                saga_steps=[s.step_id for s in steps if s.undo is not None],
            )

        # Phase 2: COMMIT (write INTENT + undo BEFORE side effects; LIFO Saga compensation on any error)
        saga = SagaJournal()
        exec_outputs: List[Dict[str, Any]] = []
        self._append_saga_wal({"event": "TX_PREPARED", "tx_id": tx_id, "steps": [s.step_id for s in steps]})
        try:
            for step, prep in zip(steps, prepared_steps):
                if step.undo is not None:
                    saga.record(step.step_id, step.undo, domain=step.domain)
                self._append_saga_wal(
                    {
                        "event": "STEP_INTENT",
                        "tx_id": tx_id,
                        "step_id": step.step_id,
                        "domain": step.domain,
                        "has_undo": step.undo is not None,
                        "compensation_spec": step.compensation_spec,
                    }
                )
                out = step.executor(prep["updated_args"]) if step.executor is not None else None
                self._append_saga_wal({"event": "STEP_EXECUTED", "tx_id": tx_id, "step_id": step.step_id})
                exec_outputs.append({"step_id": step.step_id, "domain": step.domain, "output": out})

            # Commit kernel transaction FIRST so WAL TX_COMMITTED stays strictly aligned with kernel decision
            if self.kernel is not None:
                self.kernel.tx_commit(tx_id)
        except Exception as exc:
            comp = saga.compensate_all()
            self._append_saga_wal(
                {"event": "TX_COMPENSATED", "tx_id": tx_id, "error": str(exc), "compensations": comp}
            )
            if self.kernel is not None:
                try:
                    self.kernel.tx_rollback(tx_id, reason=f"commit_exception:{exc}")
                except Exception:
                    pass
            return {
                "committed": False,
                "phase": "commit",
                "tx_id": tx_id,
                "error": str(exc),
                "step_results": prepared_steps,
                "compensations": comp,
            }

        # Commit staged domain states/FSMs only after side effects AND kernel commit succeeded
        for commit_fn in domain_commits:
            commit_fn()
        self._append_saga_wal({"event": "TX_COMMITTED", "tx_id": tx_id})
        return {
            "committed": True,
            "phase": "commit",
            "tx_id": tx_id,
            "step_results": prepared_steps,
            "executions": exec_outputs,
            "compensations": [],
        }


def recover_incomplete_federated_transactions(
    saga_wal_path: Union[str, Path],
    compensator_registry: Mapping[str, Callable[[Dict[str, Any]], Any]],
) -> Dict[str, Any]:
    """Crash recovery worker: execute serializable WAL `compensation_spec` handlers in LIFO order for unfinished txs."""
    p = Path(saga_wal_path)
    if not p.is_file():
        return {"ok": True, "recovered_txs": [], "outcomes": []}

    intents_by_tx: Dict[str, List[Dict[str, Any]]] = {}
    terminal_txs: set[str] = set()
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        ev = str(rec.get("event") or "")
        tid = str(rec.get("tx_id") or "")
        if not tid:
            continue
        if ev == "STEP_INTENT":
            intents_by_tx.setdefault(tid, []).append(rec)
        elif ev in {"TX_COMMITTED", "TX_COMPENSATED", "TX_RECOVERED_COMPENSATED"}:
            terminal_txs.add(tid)

    recovered_txs: List[str] = []
    outcomes: List[Dict[str, Any]] = []
    for tid, intents in intents_by_tx.items():
        if tid in terminal_txs:
            continue
        tx_outcomes: List[Dict[str, Any]] = []
        for intent in reversed(intents):
            spec = intent.get("compensation_spec")
            if not isinstance(spec, Mapping):
                tx_outcomes.append({"step_id": intent.get("step_id"), "ok": False, "error": "missing_compensation_spec"})
                continue
            action = str(spec.get("action") or "")
            fn = compensator_registry.get(action)
            if fn is None:
                tx_outcomes.append({"step_id": intent.get("step_id"), "ok": False, "error": f"unknown_compensator:{action}"})
                continue
            try:
                fn(dict(spec.get("args") or {}))
                tx_outcomes.append({"step_id": intent.get("step_id"), "action": action, "ok": True})
            except Exception as exc:
                tx_outcomes.append({"step_id": intent.get("step_id"), "action": action, "ok": False, "error": str(exc)})
        recovered_txs.append(tid)
        outcomes.append({"tx_id": tid, "compensations": tx_outcomes})
        term = json.dumps(
            {"ts": round(time.time(), 6), "event": "TX_RECOVERED_COMPENSATED", "tx_id": tid, "compensations": tx_outcomes},
            sort_keys=True,
            separators=(",", ":"),
        )
        with p.open("a", encoding="utf-8") as fh:
            fh.write(term + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    return {"ok": True, "recovered_txs": recovered_txs, "outcomes": outcomes}


__all__ = [
    "CrossDomainFederationBus",
    "FederatedActionStep",
    "ResourceLeaseContract",
    "mint_resource_lease",
    "recover_incomplete_federated_transactions",
    "verify_resource_lease",
]
