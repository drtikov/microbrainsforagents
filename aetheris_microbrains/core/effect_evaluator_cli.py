"""Airgapped read-only collector and verifier for `effect-bundle/3` (v0.56.0).

Pure Python standard library (zero NumPy, zero bare `assert` statements; safe under `python -O -I -S`).
Reads committed SQLite rows strictly via `?mode=ro` + `PRAGMA query_only=ON`.
Never calls the coordinator, never mints credentials, never synthesizes events from verdicts,
and blocks outbound sockets when invoked as a standalone subprocess (`--offline`).
"""

from __future__ import annotations

import argparse
import json
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    KleeneVerdict,
    build_effect_bundle_v3,
    verify_effect_bundle_v3,
)


def _open_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA query_only=ON")
    return conn


def collect_and_build_effect_bundle_v3(
    *,
    registry_db: Path,
    receiver_db: Optional[Path] = None,
    slot_id: Optional[str] = None,
    legacy_operation: Optional[str] = None,
    profile_pin: Optional[Mapping[str, Any]] = None,
    environment_class: str = "cpu_replay",
) -> Optional[Dict[str, Any]]:
    """Collect raw committed evidence from registry + receiver (or signed remote window) read-only."""
    if not registry_db.is_file():
        return None
    phys_witness: Optional[Dict[str, Any]] = None
    remote_win_row: Optional[Dict[str, Any]] = None
    with closing(_open_ro(registry_db)) as rdb:
        rdb.execute("BEGIN")
        if not rdb.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone():
            return None
        if slot_id is not None:
            bind = rdb.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (str(slot_id),)).fetchone()
        elif legacy_operation is not None:
            bind = rdb.execute(
                "SELECT * FROM effect_bindings WHERE legacy_operation=?", (str(legacy_operation),)
            ).fetchone()
        else:
            return None
        if bind is None:
            return None
        sid = str(bind["slot_id"])
        eff = rdb.execute("SELECT * FROM cek_effects WHERE slot_id=?", (sid,)).fetchone()
        ev_rows = rdb.execute(
            "SELECT seq, slot_id, execution_id, kind, body_json, prev_hash, event_hash "
            "FROM cek_events WHERE slot_id=? ORDER BY seq ASC",
            (sid,),
        ).fetchall()
        events: List[Dict[str, Any]] = [
            {
                "seq": int(r["seq"]),
                "slot_id": str(r["slot_id"]),
                "execution_id": str(r["execution_id"]),
                "kind": str(r["kind"]),
                "body": json.loads(r["body_json"]),
                "prev_hash": str(r["prev_hash"]),
                "event_hash": str(r["event_hash"]),
            }
            for r in ev_rows
        ]
        tok_consumed = False
        if eff is not None and eff["token_id"]:
            tok_consumed = (
                rdb.execute(
                    "SELECT 1 FROM cek_consumed_tokens WHERE token_id=? AND slot_id=?",
                    (str(eff["token_id"]), sid),
                ).fetchone()
                is not None
            )
        has_attempts = (
            rdb.execute("SELECT COUNT(*) FROM effect_attempts WHERE slot_id=?", (sid,)).fetchone()[0]
        )
        pinned_barrier = None
        pinned_max_seq = None
        if rdb.execute("SELECT 1 FROM sqlite_master WHERE name='effect_exports'").fetchone():
            exp_row = rdb.execute(
                "SELECT receiver_barrier_cursor, outbox_max_seq FROM effect_exports WHERE slot_id=?", (sid,)
            ).fetchone()
            if exp_row is not None:
                if exp_row[0] is not None:
                    pinned_barrier = int(exp_row[0])
                if exp_row[1] is not None and int(exp_row[1]) > 0:
                    pinned_max_seq = int(exp_row[1])

        if pinned_max_seq is not None:
            ev_rows = [r for r in ev_rows if int(r["seq"]) <= pinned_max_seq]
            events = [e for e in events if int(e["seq"]) <= pinned_max_seq]

        # Deep grant & revocation coverage replay when legacy v8_grants / v8_log exist
        has_v8_log = rdb.execute("SELECT 1 FROM sqlite_master WHERE name='v8_log'").fetchone() is not None
        revocation_coverage_ok = bool(tok_consumed)
        auth_status = KleeneVerdict.PASS if (tok_consumed and has_attempts >= 1) else KleeneVerdict.UNKNOWN
        if has_v8_log and bind["legacy_operation"]:
            log_rows = rdb.execute(
                "SELECT body FROM v8_log ORDER BY seq ASC"
            ).fetchall()
            found_res = False
            for lr in log_rows:
                try:
                    lbody = json.loads(lr["body"])
                except ValueError:
                    continue
                if lbody.get("operation") == str(bind["legacy_operation"]) and lbody.get("kind") == "reserved":
                    found_res = True
                    gid = str(lbody.get("grant") or "")
                    if gid:
                        grow = rdb.execute("SELECT revoked FROM v8_grants WHERE id=?", (gid,)).fetchone()
                        if grow is None:
                            revocation_coverage_ok = False
                            auth_status = KleeneVerdict.UNKNOWN
                        elif int(grow[0] or 0) == 1:
                            revocation_coverage_ok = True
                            auth_status = KleeneVerdict.FAIL
                    break
            if not found_res and auth_status == KleeneVerdict.PASS:
                # Enrolled non-mission MCP route without legacy v8_log entry uses registry token burn
                revocation_coverage_ok = bool(tok_consumed)

        # Deep mission_events observation check when stream exists
        evidence_refs = json.loads(bind["evidence_refs_json"])
        obs_supported = bool(evidence_refs) and has_attempts >= 1
        if rdb.execute("SELECT 1 FROM sqlite_master WHERE name='mission_events'").fetchone():
            # If an assignment links a mission stream, verify observation rows are still present!
            if rdb.execute("SELECT 1 FROM sqlite_master WHERE name='effect_assignments'").fetchone():
                ar = rdb.execute(
                    "SELECT mission_stream_key FROM effect_assignments WHERE slot_id=? LIMIT 1", (sid,)
                ).fetchone()
                if ar is not None and ar[0]:
                    obs_cnt = int(
                        rdb.execute(
                            "SELECT COUNT(*) FROM mission_events WHERE stream=?", (str(ar[0]),)
                        ).fetchone()[0]
                    )
                    if obs_cnt == 0:
                        obs_supported = None  # pruned/missing history -> UNKNOWN (never coerced to PASS)

        if rdb.execute("SELECT 1 FROM sqlite_master WHERE name='effect_physical_witnesses'").fetchone():
            pw_row = rdb.execute(
                "SELECT witness_json FROM effect_physical_witnesses WHERE slot_id=?", (sid,)
            ).fetchone()
            if pw_row is not None and pw_row[0]:
                phys_witness = json.loads(str(pw_row[0]))

        if rdb.execute("SELECT 1 FROM sqlite_master WHERE name='effect_remote_windows'").fetchone():
            rw_row = rdb.execute(
                "SELECT * FROM effect_remote_windows WHERE slot_id=?", (sid,)
            ).fetchone()
            if rw_row is not None:
                remote_win_row = dict(rw_row)

    ns = str(bind["receiver_namespace"])
    baseline_cursor = int(bind["baseline_cursor"])
    protected_scope = json.loads(bind["protected_scope_json"])
    if remote_win_row is not None:
        from .evidence_provenance_kernel import EvidenceProvenanceKernel

        changes = json.loads(str(remote_win_row.get("changes_json") or "[]"))
        receipt = (
            json.loads(str(remote_win_row["receipt_json"]))
            if remote_win_row.get("receipt_json")
            else None
        )
        floor_cursor = int(remote_win_row["retention_floor_cursor"])
        barrier_cursor = int(remote_win_row["barrier_cursor"])
        sig_win_raw = remote_win_row.get("signed_window_receipt_json")
        sig_ok = False
        if sig_win_raw:
            sig_win = json.loads(str(sig_win_raw))
            pinned_pk = str(remote_win_row.get("trusted_pubkey_hex") or "").strip().lower()
            if isinstance(profile_pin, Mapping) and profile_pin.get("trusted_receiver_pubkey_hex"):
                pinned_pk = str(profile_pin["trusted_receiver_pubkey_hex"]).strip().lower()
            ver = EvidenceProvenanceKernel.verify_signed_receipt(
                sig_win,
                expected_kind="remote_change_window_v1",
                trusted_pubkeys_hex=[pinned_pk] if pinned_pk else [],
            )
            sig_ok = bool(
                ver.get("ok")
                and str((ver.get("payload") or {}).get("changes_digest") or "") == canonical_digest(changes)
                and str((ver.get("payload") or {}).get("receiver_epoch") or "") == str(bind["receiver_epoch"])
            )
        grade_ok = str(remote_win_row.get("capability_grade") or "") in (
            "R2_MVCC_CAS_CHANGE_FEED",
            "R3_COOPERATING_FENCED_FEED",
        )
        complete_cov = bool(
            int(remote_win_row.get("complete_coverage") or 0) == 1
            and grade_ok
            and sig_ok
            and str(remote_win_row.get("receiver_epoch") or "") == str(bind["receiver_epoch"])
            and floor_cursor <= baseline_cursor <= barrier_cursor
        )
        meta = {
            "receiver_id": str(remote_win_row["receiver_id"]),
            "receiver_epoch": str(remote_win_row["receiver_epoch"]),
        }
    else:
        if receiver_db is None or not receiver_db.is_file():
            return None
        with closing(_open_ro(receiver_db)) as o_db:
            o_db.execute("BEGIN")
            if not o_db.execute("SELECT 1 FROM sqlite_master WHERE name='receiver_meta'").fetchone():
                return None
            meta_row = o_db.execute("SELECT * FROM receiver_meta WHERE namespace=?", (ns,)).fetchone()
            if meta_row is None:
                return None
            meta = dict(meta_row)
            floor_cursor = int(meta["retention_floor_cursor"])
            max_row = o_db.execute(
                "SELECT COALESCE(MAX(cursor_seq), 0) FROM order_changes_v2 WHERE namespace=?",
                (ns,),
            ).fetchone()
            max_cursor = int(max_row[0] if max_row else 0)
            barrier_cursor = (
                pinned_barrier
                if (pinned_barrier is not None and baseline_cursor <= pinned_barrier <= max_cursor)
                else max_cursor
            )
            rcpt_row = o_db.execute(
                "SELECT * FROM order_receipts WHERE namespace=? AND slot_id=?",
                (ns, sid),
            ).fetchone()
            receipt = dict(rcpt_row) if rcpt_row is not None else None
            changes = [
                dict(r)
                for r in o_db.execute(
                    "SELECT cursor_seq, namespace, resource_key, verb, old_revision, new_revision, "
                    "old_payload_sha256, new_payload_sha256, slot_id, generation, receipt_nonce, attributed "
                    "FROM order_changes_v2 WHERE namespace=? AND cursor_seq>? AND cursor_seq<=? "
                    "ORDER BY cursor_seq ASC",
                    (ns, baseline_cursor, barrier_cursor),
                ).fetchall()
            ]
            complete_cov = (
                str(meta["receiver_epoch"]) == str(bind["receiver_epoch"])
                and floor_cursor <= baseline_cursor <= barrier_cursor
            )

    claimed = eff is not None and str(eff["state"]) == "committed"
    eff_env = str(
        profile_pin.get("environment_class")
        if (isinstance(profile_pin, Mapping) and profile_pin.get("environment_class"))
        else environment_class
    )
    assignment = {
        "allowed_resources": list(protected_scope),
        "policy_digest": str(bind["profile_digest"]),
        "environment_class": eff_env,
    }
    identity = {
        "binding_key": str(bind["binding_key"]),
        "slot_id": sid,
        "intent_id": str(bind["intent_id"]),
        "originating_execution_id": str(bind["originating_execution_id"]),
        "target_resource": str(bind["target_resource"]),
        "expected_revision": int(bind["expected_revision"]),
        "new_revision": int(bind["expected_revision"]) + 1,
        "payload_sha256": str(bind["payload_sha256"]),
        "claimed_completed": claimed,
        "attempts_recorded": int(has_attempts),
        "prior_execution": False,
    }
    authority = {
        "status": auth_status,
        "token_consumed_in_registry": bool(tok_consumed),
        "revocation_coverage_complete": bool(revocation_coverage_ok),
    }
    lifecycle = {"events": events}
    receiver = {
        "receiver_id": str(meta["receiver_id"]),
        "receiver_epoch": str(meta["receiver_epoch"]),
        "baseline_cursor": baseline_cursor,
        "barrier_cursor": barrier_cursor,
        "retention_floor_cursor": floor_cursor,
        "complete_coverage": complete_cov,
        "receipt": receipt,
        "changes": changes,
    }
    observations = {
        "pre_dispatch_supported": obs_supported,
        "evidence_refs": evidence_refs,
        "physical_witness": phys_witness,
    }
    return build_effect_bundle_v3(
        assignment=assignment,
        identity=identity,
        authority=authority,
        lifecycle=lifecycle,
        receiver=receiver,
        observations=observations,
        profile_pin=profile_pin,
    )


def _block_network() -> None:
    def _deny_socket(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("network_disabled_in_offline_evaluator")

    socket.socket = _deny_socket  # type: ignore[assignment,misc]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Airgapped read-only effect-bundle/3 collector & verifier")
    parser.add_argument("--registry", type=Path, help="Path to host delivery.sqlite")
    parser.add_argument("--receiver", type=Path, help="Path to receiver v9-orders.sqlite")
    parser.add_argument("--slot-id", default=None)
    parser.add_argument("--legacy-operation", default=None)
    parser.add_argument("--bundle", type=Path, default=None, help="Verify an existing bundle JSON file")
    parser.add_argument("--dag-bundle", type=Path, default=None, help="Verify an existing effect-dag-bundle/1 JSON file")
    parser.add_argument("--pin", default=None, help="Expected canonical SHA-256 digest of bundle")
    parser.add_argument("--profile-pin", type=Path, default=None, help="External assignment profile pin JSON")
    parser.add_argument("--require-claim", action="append", default=[])
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--trust-anchor", default=None)
    args = parser.parse_args(argv)

    if args.offline:
        _block_network()

    profile_pin: Optional[Dict[str, Any]] = None
    if args.profile_pin is not None:
        profile_pin = json.loads(args.profile_pin.read_text(encoding="utf-8"))

    if args.dag_bundle is not None:
        from .causal_effect_dag import verify_effect_dag_bundle_v1

        dag_obj = json.loads(args.dag_bundle.read_text(encoding="utf-8"))
        pin = str(args.pin or canonical_digest({k: v for k, v in dag_obj.items() if k != "result"}))
        report = verify_effect_dag_bundle_v1(dag_obj, pin)
        report["pin"] = pin
        print(json.dumps(report, sort_keys=True))
        outcome = report.get("outcome")
        if outcome == BundleOutcome.VERIFIED:
            return 0
        if outcome == BundleOutcome.ISOLATED_VIOLATION:
            return 2
        if outcome == BundleOutcome.UNRESOLVED_EVIDENCE:
            return 3
        return 4

    if args.bundle is not None:
        bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        pin = str(args.pin or "")
    else:
        if args.registry is None:
            print(json.dumps({"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["missing_registry_path"]}))
            return 4
        bundle = collect_and_build_effect_bundle_v3(
            registry_db=args.registry,
            receiver_db=args.receiver,
            slot_id=args.slot_id,
            legacy_operation=args.legacy_operation,
            profile_pin=profile_pin,
        )
        if bundle is None:
            print(json.dumps({"ok": False, "outcome": BundleOutcome.INVALID_BUNDLE, "reasons": ["slot_not_found"]}))
            return 4
        pin = canonical_digest(bundle)

    report = verify_effect_bundle_v3(
        bundle,
        pin,
        profile_pin=profile_pin,
        trusted_pubkey_hex=args.trust_anchor,
        require_claims=args.require_claim,
        strict=bool(args.strict),
    )
    report["pin"] = pin
    print(json.dumps(report, sort_keys=True))
    outcome = report.get("outcome")
    if outcome == BundleOutcome.VERIFIED:
        return 0
    if outcome == BundleOutcome.ISOLATED_VIOLATION:
        return 2
    if outcome == BundleOutcome.UNRESOLVED_EVIDENCE:
        return 3
    return 4


if __name__ == "__main__":
    sys.exit(main())
