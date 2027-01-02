"""Unattended Effect Service with Dual-Clock Skew Guard & 3-Lane Scheduler (`v0.57.0`).

Discovers and finishes unfinished work directly from `delivery.sqlite` without
requiring client resubmission:
  - Lane P (Publish, min quota 8): publishes pinned committed `effect-bundle/3` artifacts.
  - Lane F (Finalize, min quota 8): records unique `effect_credits`, updates `effect_assignments`,
    appends `mission_events` via `Journal.append_batch_in_tx`, and emits `v3_outbox` notification.
  - Lane R (Reconcile, base quota 16 + surplus): cancels stale proven-unsent reservations or
    reconciles dispatched/in-doubt slots using declarative `RouteCatalog` (`?mode=rw`).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from ..core.causal_effect_kernel import EffectOutcome
from . import operations
from .effect_coordinator import EffectCoordinator, EffectRouteConfig, inspect_effect_backlog
from .effect_publication import EffectPublicationWorker
from .effect_recovery import EffectRecoveryWorker
from .effect_routes import RouteCatalog
from .mission_store import Journal
from .verification import digest


class ServiceClockAnchor:
    """Pairs persisted UTC deadlines with monotonic elapsed time to catch NTP/VM jumps."""

    def __init__(self, *, max_clock_jump_s: float = 5.0) -> None:
        self.max_clock_jump_s = float(max_clock_jump_s)
        self.boot_wall_s = time.time()
        self.boot_monotonic_ns = time.monotonic_ns()
        self.incarnation = f"svc:{os.getpid()}:{self.boot_monotonic_ns}"

    def check_skew(self, wall_now: Optional[float] = None) -> Dict[str, Any]:
        cur_wall = float(time.time() if wall_now is None else wall_now)
        if wall_now is not None:
            # Explicit synthetic clock supplied by tests/harness
            return {"ok": True, "now": cur_wall, "skew_s": 0.0, "clock_discontinuity": False}
        expected_wall = self.boot_wall_s + (time.monotonic_ns() - self.boot_monotonic_ns) / 1e9
        skew = abs(cur_wall - expected_wall)
        discontinuity = skew > self.max_clock_jump_s
        return {
            "ok": not discontinuity,
            "now": cur_wall,
            "skew_s": round(skew, 6),
            "clock_discontinuity": discontinuity,
        }


class AssignmentFinalizer:
    """Commits unique `effect_credits`, assignment disposition, journal terminal, and outbox in ONE tx."""

    def __init__(self, host: Any) -> None:
        self.host = host

    def select_due_assignments(self, *, now: float, limit: int = 8) -> List[str]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_assignments'").fetchone():
                return []
            rows = db.execute(
                "SELECT a.assignment_id FROM effect_assignments a "
                "JOIN effect_bindings b ON b.slot_id = a.slot_id "
                "LEFT JOIN effect_exports e ON e.slot_id = a.slot_id "
                "WHERE a.disposition='OPEN' "
                "  AND (e.publication_state='PUBLISHED' "
                "       OR b.final_disposition IN ('CANCELLED_PRE_DISPATCH', 'ABORTED_RETRIES_CLOSED') "
                "       OR a.deadline_at <= ?) "
                "ORDER BY a.created_at ASC LIMIT ?",
                (float(now), int(limit)),
            ).fetchall()
            return [str(r[0]) for r in rows]

    def finalize_one(self, assignment_id: str, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        journal = Journal(self.host, actor="effect-service")
        with self.host.registry.transaction(True) as db:
            a = db.execute(
                "SELECT * FROM effect_assignments WHERE assignment_id=?", (str(assignment_id),)
            ).fetchone()
            if a is None:
                return {"ok": False, "reason": "unknown_assignment"}
            if str(a["disposition"]) != "OPEN":
                return {
                    "ok": True,
                    "assignment_id": str(assignment_id),
                    "disposition": str(a["disposition"]),
                    "earned_new_completion": False,
                }
            slot_id = str(a["slot_id"])
            bind = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (slot_id,)).fetchone()
            exp = db.execute("SELECT * FROM effect_exports WHERE slot_id=?", (slot_id,)).fetchone()
            if bind is None or exp is None:
                return {"ok": False, "reason": "missing_slot_records"}

            final_disp = str(bind["final_disposition"] or "")
            pub_state = str(exp["publication_state"] or "")
            verdict = str(exp["verdict_outcome"] or "")
            deadline_at = float(a["deadline_at"] or ts)
            awarded = False
            new_disp = "OPEN"
            term_reason = ""

            if pub_state == "PUBLISHED":
                if verdict == "verified" and ts <= deadline_at:
                    cur = db.execute(
                        "INSERT OR IGNORE INTO effect_credits("
                        "slot_id, assignment_id, originating_execution_id, evidence_revision, "
                        "artifact_digest, awarded_at"
                        ") VALUES(?,?,?,?,?,?)",
                        (
                            slot_id,
                            str(assignment_id),
                            str(a["originating_execution_id"]),
                            int(exp["evidence_revision"]),
                            str(exp["artifact_digest"] or ""),
                            ts,
                        ),
                    )
                    awarded = cur.rowcount == 1
                    new_disp = "CREDITED" if awarded else "UNCREDITED_EVIDENCE"
                    term_reason = "verified_and_credited" if awarded else "already_credited_for_slot"
                elif verdict == "isolated_violation":
                    new_disp = "ISOLATED_VIOLATION"
                    term_reason = "verdict_isolated_violation"
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_routes_config'").fetchone():
                        db.execute(
                            "UPDATE effect_routes_config SET route_suspended=1, updated_at=? "
                            "WHERE route_id=? AND route_version=?",
                            (ts, str(bind["route_id"]), int(bind["route_version"])),
                        )
                elif ts > deadline_at:
                    new_disp = "MISSED_DEADLINE"
                    term_reason = "published_after_deadline"
                else:
                    new_disp = "UNCREDITED_EVIDENCE"
                    term_reason = f"verdict_{verdict or 'unresolved'}"
            elif final_disp in ("CANCELLED_PRE_DISPATCH", "ABORTED_RETRIES_CLOSED"):
                new_disp = "ABSTAINED"
                term_reason = final_disp.lower()
            elif ts > deadline_at:
                new_disp = "MISSED_DEADLINE"
                term_reason = "deadline_expired"
            else:
                return {"ok": False, "reason": "not_ready_to_finalize", "assignment_id": str(assignment_id)}

            db.execute(
                "UPDATE effect_assignments SET disposition=?, terminal_reason=?, finalized_at=? "
                "WHERE assignment_id=? AND disposition='OPEN'",
                (new_disp, term_reason, ts, str(assignment_id)),
            )
            ev_id = digest(["effect_finalized/1", slot_id, str(assignment_id), new_disp])
            operations.publish(
                db,
                "effect_finalized",
                slot_id,
                event_id=ev_id,
                assignment_id=str(assignment_id),
                disposition=new_disp,
                reason=term_reason,
                earned_new_completion=awarded,
            )
            stream_key = a["mission_stream_key"]
            if stream_key:
                last_row = db.execute(
                    "SELECT seq, head, body FROM mission_events WHERE stream=? ORDER BY seq DESC LIMIT 1",
                    (str(stream_key),),
                ).fetchone()
                if last_row is not None:
                    last_body = json.loads(last_row["body"])
                    if last_body.get("kind") != "terminal":
                        term_state = "verified" if new_disp == "CREDITED" else (
                            "abstained" if new_disp == "ABSTAINED" else "isolated"
                        )
                        journal.append_batch_in_tx(
                            db,
                            (
                                str(stream_key),
                                str(last_row["head"]),
                                "terminal",
                                {
                                    "mission": str(stream_key),
                                    "asset": str(bind["target_resource"]),
                                    "state": term_state,
                                    "reason": term_reason,
                                    "assignment_id": str(assignment_id),
                                    "earned_new_completion": awarded,
                                },
                            ),
                        )
            return {
                "ok": True,
                "assignment_id": str(assignment_id),
                "slot_id": slot_id,
                "disposition": new_disp,
                "reason": term_reason,
                "earned_new_completion": awarded,
                "event_id": ev_id,
            }


class EffectService:
    """Autonomous 3-lane host recovery service (Publish | Finalize | Reconcile)."""

    def __init__(
        self,
        host: Any,
        *,
        clock_anchor: Optional[ServiceClockAnchor] = None,
        owner_incarnation: Optional[str] = None,
    ) -> None:
        self.host = host
        self.clock = clock_anchor or ServiceClockAnchor()
        self.owner_incarnation = str(owner_incarnation or self.clock.incarnation)
        self.routes = RouteCatalog(host)
        self.coordinator = EffectCoordinator(host)
        self.publisher = EffectPublicationWorker(host, owner_incarnation=self.owner_incarnation)
        self.finalizer = AssignmentFinalizer(host)

    def _select_due_reconcile(self, *, now: float, limit: int) -> List[Dict[str, Any]]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_recovery'").fetchone():
                return []
            rows = db.execute(
                "SELECT b.slot_id, b.route_id, b.route_version, b.receiver_namespace, b.receiver_id, "
                "b.originating_execution_id, c.state, r.sends_used, r.next_probe_at, r.lease_expires_at "
                "FROM effect_recovery r "
                "JOIN effect_bindings b ON b.slot_id = r.slot_id "
                "JOIN cek_effects c ON c.slot_id = r.slot_id "
                "WHERE b.final_disposition IS NULL AND r.parked = 0 "
                "  AND ( "
                "    (c.state = 'reserved_and_burned' AND r.sends_used = 0 AND r.lease_expires_at <= ?) "
                "    OR (c.state IN ('dispatched', 'in_doubt_fenced') AND r.next_probe_at <= ? "
                "        AND (r.owner_lease IS NULL OR r.lease_expires_at <= ?)) "
                "  ) "
                "ORDER BY r.next_probe_at ASC, b.route_id ASC, b.slot_id ASC LIMIT ?",
                (float(now), float(now), float(now), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def _compute_next_due_s(self, *, now: float, default_wait_s: float = 30.0) -> float:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_recovery'").fetchone():
                return default_wait_s
            p_row = db.execute(
                "SELECT MIN(next_probe_at) FROM effect_recovery r "
                "JOIN effect_bindings b ON b.slot_id = r.slot_id "
                "WHERE b.final_disposition IS NULL AND r.parked = 0"
            ).fetchone()
            e_row = db.execute(
                "SELECT MIN(next_attempt_at) FROM effect_exports "
                "WHERE export_ready = 1 AND publication_state IN ('PENDING', 'FAILED_RETRYABLE')"
            ).fetchone()
            candidates = [default_wait_s]
            for r in (p_row, e_row):
                if r is not None and r[0] is not None:
                    candidates.append(max(0.05, float(r[0]) - float(now)))
            return min(candidates)

    def tick(
        self,
        *,
        now: Optional[float] = None,
        max_items: int = 32,
        allow_sends: bool = True,
    ) -> Dict[str, Any]:
        skew = self.clock.check_skew(wall_now=now)
        ts = float(skew["now"])
        eff_allow_sends = bool(allow_sends and not skew["clock_discontinuity"])
        cap = max(3, int(max_items))
        pub_quota = min(8, cap)
        fin_quota = min(8, cap - pub_quota)
        published: List[Dict[str, Any]] = []
        finalized: List[Dict[str, Any]] = []
        reconciled: List[Dict[str, Any]] = []

        # Lane P: committed, pinned exports (zero mutation transport)
        for sid in self.publisher.select_due_exports(now=ts, limit=pub_quota):
            bind = self.coordinator.get_binding_by_slot(sid)
            recv_path = None
            if bind is not None:
                handle = self.routes.resolve(bind)
                if handle is not None:
                    recv_path = handle.receiver_path
            published.append(self.publisher.publish_one(sid, now=ts, receiver_path=recv_path))

        # Lane F: published or closed assignments -> unique effect_credits + Journal terminal
        for aid in self.finalizer.select_due_assignments(now=ts, limit=fin_quota):
            finalized.append(self.finalizer.finalize_one(aid, now=ts))

        # Lane R: surplus capacity goes to due uncommitted slots
        rec_quota = max(1, cap - len(published) - len(finalized))
        for item in self._select_due_reconcile(now=ts, limit=rec_quota):
            sid = str(item["slot_id"])
            st = str(item["state"])
            route_cfg = EffectRouteConfig(
                route_id=str(item["route_id"]),
                route_version=int(item["route_version"]),
                receiver_namespace=str(item["receiver_namespace"]),
            )
            coord = EffectCoordinator(self.host, route=route_cfg)
            worker = EffectRecoveryWorker(
                coord,
                worker_id="effect-service",
                owner_incarnation=self.owner_incarnation,
            )
            if st == EffectOutcome.RESERVED_AND_BURNED and int(item["sends_used"]) == 0:
                reconciled.append(worker.recover_pre_dispatch_reservation(slot_id=sid, now=ts))
                continue
            handle = self.routes.resolve(item)
            if handle is None:
                reconciled.append(
                    {"ok": False, "slot_id": sid, "reason": "route_or_receiver_unavailable", "lock_retained": True}
                )
                continue
            retry_fn = None
            can_retry = bool(eff_allow_sends and handle.allow_auto_retry and not handle.route_suspended)
            if can_retry and handle.adapter_kind == "http_change_feed_v1":
                def _make_http_retry(h_ref: Any, slot_ref: str, coord_ref: Any = coord) -> Any:
                    def _do_retry(claim: Dict[str, Any]) -> Dict[str, Any]:
                        b_now = coord_ref.get_binding_by_slot(slot_ref)
                        if b_now is None:
                            raise ConnectionError("binding_missing_for_retry")
                        return h_ref.receiver.apply_close_order(
                            slot_id=slot_ref,
                            attempt_id=str(claim["attempt_id"]),
                            fence_generation=int(claim["fence_generation"]),
                            resource_key=str(b_now["target_resource"]),
                            expected_revision=int(b_now["expected_revision"]),
                            payload=json.loads(str(b_now.get("payload_json") or "{}")),
                            if_match=str(b_now.get("expected_rev_token") or "") or None,
                        )
                    return _do_retry
                retry_fn = _make_http_retry(handle, sid, coord)
            reconciled.append(
                worker.reconcile_slot(
                    slot_id=sid,
                    reconciling_execution_id=str(item["originating_execution_id"]),
                    receiver=handle.receiver,
                    trusted_receiver_pubkeys_hex=[handle.trusted_pubkey_hex],
                    now=ts,
                    retry_apply_fn=retry_fn,
                    has_valid_authority_for_retry=can_retry,
                    force_close_retries=not can_retry,
                    respect_next_probe_at=True,
                    concurrency_limit=handle.concurrency_limit,
                )
            )

        # Follow-up micro-pass for newly committed/closed slots from Lane R so a single `--once` tick converges
        for sid in self.publisher.select_due_exports(now=ts, limit=8):
            bind = self.coordinator.get_binding_by_slot(sid)
            recv_path = None
            if bind is not None:
                handle = self.routes.resolve(bind)
                if handle is not None:
                    recv_path = handle.receiver_path
            published.append(self.publisher.publish_one(sid, now=ts, receiver_path=recv_path))
        for aid in self.finalizer.select_due_assignments(now=ts, limit=8):
            finalized.append(self.finalizer.finalize_one(aid, now=ts))

        return {
            "schema": "effect-service-tick/1",
            "now": ts,
            "owner_incarnation": self.owner_incarnation,
            "clock_discontinuity": bool(skew["clock_discontinuity"]),
            "allow_sends": eff_allow_sends,
            "published": published,
            "finalized": finalized,
            "reconciled": reconciled,
            "next_due_in_s": round(self._compute_next_due_s(now=ts), 4),
            "backlog": inspect_effect_backlog(self.host, now=ts)["counts"],
        }


__all__ = ["AssignmentFinalizer", "EffectService", "ServiceClockAnchor"]
