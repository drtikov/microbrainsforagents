"""Idempotent content-addressed `effect-bundle/3` publication worker (`v0.57.0`).

Publishes ONLY committed, pinned exports (`cek_effects.state='committed'` AND
`effect_exports.export_ready=1`). Uses zero mutation transports. Adopts existing
matching artifacts after crashes and isolates digest conflicts without resending.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.atomic import atomic_replace
from ..core.causal_effect_kernel import canonical_digest, canonical_encode
from ..core.effect_bundle import verify_effect_bundle_v3
from ..core.effect_evaluator_cli import collect_and_build_effect_bundle_v3


class EffectPublicationWorker:
    """Publishes frozen `effect-bundle/3` artifacts idempotently using CAS export leases."""

    def __init__(
        self,
        host: Any,
        *,
        owner_incarnation: str,
        lease_ttl_s: float = 30.0,
    ) -> None:
        self.host = host
        self.owner_incarnation = str(owner_incarnation)
        self.lease_ttl_s = float(lease_ttl_s)

    def select_due_exports(self, *, now: float, limit: int = 8) -> List[str]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_exports'").fetchone():
                return []
            rows = db.execute(
                "SELECT e.slot_id FROM effect_exports e "
                "JOIN cek_effects c ON c.slot_id = e.slot_id "
                "WHERE c.state='committed' AND e.export_ready=1 "
                "  AND e.publication_state IN ('PENDING', 'FAILED_RETRYABLE') "
                "  AND e.next_attempt_at <= ? "
                "  AND (e.pub_owner_incarnation IS NULL OR e.pub_lease_expires_at <= ?) "
                "ORDER BY e.next_attempt_at ASC, e.slot_id ASC LIMIT ?",
                (float(now), float(now), int(limit)),
            ).fetchall()
            return [str(r[0]) for r in rows]

    def claim_export_lease(self, slot_id: str, *, now: float) -> Optional[Dict[str, Any]]:
        ts = float(now)
        with self.host.registry.transaction(True) as db:
            row = db.execute(
                "SELECT e.*, c.state AS eff_state FROM effect_exports e "
                "JOIN cek_effects c ON c.slot_id = e.slot_id "
                "WHERE e.slot_id=?",
                (str(slot_id),),
            ).fetchone()
            if row is None:
                return None
            if (
                str(row["eff_state"]) != "committed"
                or int(row["export_ready"]) != 1
                or str(row["publication_state"]) not in ("PENDING", "FAILED_RETRYABLE")
                or float(row["next_attempt_at"]) > ts
            ):
                return None
            if row["pub_owner_incarnation"] and float(row["pub_lease_expires_at"]) > ts:
                return None
            new_seq = int(row["pub_claim_seq"]) + 1
            cur = db.execute(
                "UPDATE effect_exports SET pub_owner_incarnation=?, pub_claim_seq=?, "
                "pub_lease_expires_at=?, attempt_count=attempt_count+1, updated_at=? "
                "WHERE slot_id=? AND pub_claim_seq=? AND export_ready=1 "
                "AND publication_state IN ('PENDING', 'FAILED_RETRYABLE')",
                (
                    self.owner_incarnation,
                    new_seq,
                    ts + self.lease_ttl_s,
                    ts,
                    str(slot_id),
                    int(row["pub_claim_seq"]),
                ),
            )
            if cur.rowcount != 1:
                return None
            assign = db.execute(
                "SELECT profile_pin_json, required_claims_json FROM effect_assignments "
                "WHERE slot_id=? ORDER BY created_at ASC LIMIT 1",
                (str(slot_id),),
            ).fetchone()
            return {
                "slot_id": str(slot_id),
                "evidence_revision": int(row["evidence_revision"]),
                "pub_claim_seq": new_seq,
                "frozen_input_digest": row["frozen_input_digest"],
                "outbox_max_seq": int(row["outbox_max_seq"]),
                "outbox_event_head": str(row["outbox_event_head"]),
                "receiver_barrier_cursor": int(row["receiver_barrier_cursor"]),
                "profile_pin": json.loads(assign["profile_pin_json"]) if assign else None,
                "required_claims": json.loads(assign["required_claims_json"]) if assign else [],
            }

    def publish_one(
        self,
        slot_id: str,
        *,
        now: Optional[float] = None,
        receiver_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        lease = self.claim_export_lease(slot_id, now=ts)
        if lease is None:
            return {"ok": False, "reason": "export_not_due_or_not_ready", "slot_id": str(slot_id)}

        reg_path = self.host.root / "delivery.sqlite"
        recv_path = receiver_path if receiver_path is not None else (self.host.root / "v9-orders.sqlite")
        has_remote_window = False
        if not recv_path.is_file():
            with self.host.registry.transaction(False) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_remote_windows'").fetchone():
                    has_remote_window = (
                        db.execute(
                            "SELECT 1 FROM effect_remote_windows WHERE slot_id=?", (str(slot_id),)
                        ).fetchone()
                        is not None
                    )
            if not has_remote_window:
                self._mark_retryable(slot_id, lease["pub_claim_seq"], "receiver_missing", ts)
                return {"ok": False, "reason": "receiver_missing", "slot_id": str(slot_id)}

        profile_pin = lease["profile_pin"]
        bundle = collect_and_build_effect_bundle_v3(
            registry_db=reg_path,
            receiver_db=recv_path,
            slot_id=str(slot_id),
            profile_pin=profile_pin,
        )
        if bundle is None:
            self._mark_retryable(slot_id, lease["pub_claim_seq"], "collector_returned_none", ts)
            return {"ok": False, "reason": "collector_returned_none", "slot_id": str(slot_id)}

        bundle_digest = canonical_digest(bundle)
        report = verify_effect_bundle_v3(
            bundle,
            bundle_digest,
            profile_pin=profile_pin,
            require_claims=tuple(lease["required_claims"]),
            strict=bool(profile_pin is not None),
        )
        verdict = str(report.get("outcome") or "unresolved_evidence")

        rev = int(lease["evidence_revision"])
        target_path = self.host.root / f"effect_bundle_v3_{slot_id}_rev{rev}_{bundle_digest[:16]}.json"
        alias_path = self.host.root / f"effect_bundle_v3_{slot_id[:16]}.json"
        raw = canonical_encode(bundle)

        try:
            if target_path.is_file():
                existing_obj = json.loads(target_path.read_text(encoding="utf-8"))
                if canonical_digest(existing_obj) != bundle_digest:
                    self._mark_isolated(slot_id, lease["pub_claim_seq"], "artifact_digest_conflict", ts)
                    return {"ok": False, "reason": "artifact_digest_conflict", "slot_id": str(slot_id)}
            else:
                self._atomic_write_fsync(target_path, raw)
            # Keep short alias synced for existing tooling/tests
            if not alias_path.is_file() or canonical_digest(json.loads(alias_path.read_text(encoding="utf-8"))) != bundle_digest:
                self._atomic_write_fsync(alias_path, raw)
        except (OSError, ValueError) as exc:
            self._mark_retryable(slot_id, lease["pub_claim_seq"], f"write_error:{type(exc).__name__}", ts)
            return {"ok": False, "reason": f"write_error:{type(exc).__name__}", "slot_id": str(slot_id)}

        with self.host.registry.transaction(True) as db:
            cur = db.execute(
                "UPDATE effect_exports SET artifact_path=?, artifact_digest=?, publication_state='PUBLISHED', "
                "verdict_outcome=?, last_error='', pub_owner_incarnation=NULL, pub_lease_expires_at=0, "
                "updated_at=? WHERE slot_id=? AND pub_owner_incarnation=? AND pub_claim_seq=? "
                "AND evidence_revision=?",
                (
                    str(target_path),
                    bundle_digest,
                    verdict,
                    ts,
                    str(slot_id),
                    self.owner_incarnation,
                    int(lease["pub_claim_seq"]),
                    rev,
                ),
            )
            if cur.rowcount != 1:
                return {"ok": False, "reason": "export_lease_lost", "slot_id": str(slot_id)}
        try:
            from ..core.clawmetry_bridge import emit_effect_bundle_if_enabled

            eff_disp = "COMMITTED_VERIFIED" if verdict == "verified" else ("ISOLATED_VIOLATION" if verdict == "isolated_violation" else "PARKED_AMBIGUOUS")
            bundle_with_digest = dict(bundle)
            bundle_with_digest["artifact_digest"] = bundle_digest
            emit_effect_bundle_if_enabled(bundle_with_digest, disposition=eff_disp)
        except Exception as cm_exc:
            import logging as _logging

            _logging.getLogger(__name__).debug("clawmetry effect bundle emit skipped: %s", cm_exc)
        return {
            "ok": True,
            "slot_id": str(slot_id),
            "artifact_path": str(target_path),
            "artifact_digest": bundle_digest,
            "verdict_outcome": verdict,
            "publication_state": "PUBLISHED",
        }

    def _atomic_write_fsync(self, target_path: Path, raw: str) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".eb3.", dir=str(target_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            verify_obj = json.loads(Path(tmp_name).read_text(encoding="utf-8"))
            if canonical_digest(verify_obj) != canonical_digest(json.loads(raw)):
                raise ValueError("written_artifact_digest_mismatch")
            atomic_replace(tmp_name, target_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _mark_retryable(self, slot_id: str, claim_seq: int, err: str, ts: float) -> None:
        with self.host.registry.transaction(True) as db:
            db.execute(
                "UPDATE effect_exports SET publication_state='FAILED_RETRYABLE', last_error=?, "
                "next_attempt_at=?, pub_owner_incarnation=NULL, pub_lease_expires_at=0, updated_at=? "
                "WHERE slot_id=? AND pub_owner_incarnation=? AND pub_claim_seq=?",
                (str(err), ts + 5.0, ts, str(slot_id), self.owner_incarnation, int(claim_seq)),
            )

    def _mark_isolated(self, slot_id: str, claim_seq: int, err: str, ts: float) -> None:
        with self.host.registry.transaction(True) as db:
            db.execute(
                "UPDATE effect_exports SET publication_state='ISOLATED_CONFLICT', last_error=?, "
                "pub_owner_incarnation=NULL, pub_lease_expires_at=0, updated_at=? "
                "WHERE slot_id=? AND pub_owner_incarnation=? AND pub_claim_seq=?",
                (str(err), ts, str(slot_id), self.owner_incarnation, int(claim_seq)),
            )


__all__ = ["EffectPublicationWorker"]
