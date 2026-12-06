"""Mini-OS 17: Cross-Domain Autonomous Federation Bus & Multi-Domain 2PC (pure stdlib).

Coordinates autonomous agents operating across distinct domains (e.g., industrial `plc` +
`energy` grid + `supply_chain` + `finops`) via cryptographically signed `ResourceLeaseContract`
allocations and atomic 2-Phase Commit + LIFO Saga compensation.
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
    """Single domain participant in a multi-domain 2PC federation transaction."""

    step_id: str
    domain: str
    tool_name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    required_lease: Optional[ResourceLeaseContract] = None
    expected_resource_type: Optional[str] = None
    min_lease_quantity: float = 0.0
    executor: Optional[Callable[[Dict[str, Any]], Any]] = None
    undo: Optional[Callable[[], Any]] = None


class CrossDomainFederationBus:
    """Coordinates cross-domain 2PC commits with lease attestation, WAL intent, and LIFO Saga rollback."""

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

        prepared_steps: List[Dict[str, Any]] = []
        # Phase 1: PREPARE (verify leases & evaluate every domain envelope without executing side effects)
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

            # Require undo handler when executing side effects on require_saga domains (P1-3)
            envelopes = getattr(self.gateway, "envelopes", None) or {}
            target_env = envelopes.get(step.domain)
            requires_saga = bool(getattr(getattr(target_env, "spec", None), "require_saga", False))
            if requires_saga and step.executor is not None and step.undo is None:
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
            if step.undo is not None or step.executor is None:
                eval_args.setdefault("saga_registered", True)
                eval_args.setdefault("saga_id", tx_id)

            if hasattr(self.gateway, "_eval_specific_domain"):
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
                    }
                )
                out = step.executor(prep["updated_args"]) if step.executor is not None else None
                self._append_saga_wal({"event": "STEP_EXECUTED", "tx_id": tx_id, "step_id": step.step_id})
                exec_outputs.append({"step_id": step.step_id, "domain": step.domain, "output": out})
        except Exception as exc:
            comp = saga.compensate_all()
            self._append_saga_wal(
                {"event": "TX_COMPENSATED", "tx_id": tx_id, "error": str(exc), "compensations": comp}
            )
            if self.kernel is not None:
                self.kernel.tx_rollback(tx_id, reason=f"commit_exception:{exc}")
            return {
                "committed": False,
                "phase": "commit",
                "tx_id": tx_id,
                "error": str(exc),
                "step_results": prepared_steps,
                "compensations": comp,
            }

        self._append_saga_wal({"event": "TX_COMMITTED", "tx_id": tx_id})
        if self.kernel is not None:
            self.kernel.tx_commit(tx_id)
        return {
            "committed": True,
            "phase": "commit",
            "tx_id": tx_id,
            "step_results": prepared_steps,
            "executions": exec_outputs,
            "compensations": [],
        }


__all__ = [
    "CrossDomainFederationBus",
    "FederatedActionStep",
    "ResourceLeaseContract",
    "mint_resource_lease",
    "verify_resource_lease",
]
