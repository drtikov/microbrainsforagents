"""Pure-stdlib HTTP/1.1 Change-Feed Receiver Adapter & MVCC Fence-Tombstone Client (`v0.58.0`).

Adapts remote HTTP/REST/CouchDB-style services (`R0`–`R3`) to the `Orders`-compatible protocol
used by `EffectCoordinator`, `EffectRecoveryWorker`, and `EffectPublicationWorker`.
Persists Ed25519-signed `/v1/changes` barrier windows in `effect_remote_windows` inside
`delivery.sqlite` so the airgapped evaluator (`python -I -S --offline`) verifies remote
`effect-bundle/3` artifacts with zero outbound network sockets.
"""

from __future__ import annotations

import http.client
import json
import time
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from ..core.causal_effect_kernel import canonical_digest
from .http_workorder_service import GRADE_CODES, GRADE_R3

MAX_HTTP_RESPONSE_BYTES = 1_048_576


def _validate_endpoint_url(endpoint_url: str) -> Tuple[str, str, int]:
    parsed = urlparse(str(endpoint_url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported receiver URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError(f"missing hostname in receiver endpoint_url: {endpoint_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, parsed.hostname, int(port)


class HttpChangeFeedReceiver:
    """Remote HTTP receiver adapter supporting `R3` native fences and `R2` MVCC Fence-Tombstones."""

    def __init__(
        self,
        *,
        host: Any,
        endpoint_url: str,
        namespace: str,
        capability_grade: str,
        trusted_pubkey_hex: str,
        timeout_s: float = 3.0,
    ) -> None:
        self.host = host
        self.scheme, self.hostname, self.port = _validate_endpoint_url(endpoint_url)
        self.endpoint_url = f"{self.scheme}://{self.hostname}:{self.port}"
        self.namespace = str(namespace)
        self.capability_grade = str(capability_grade)
        self.trusted_pubkey_hex = str(trusted_pubkey_hex or "").lower()
        self.timeout_s = float(timeout_s)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self.hostname, self.port, timeout=self.timeout_s)
        hdrs: Dict[str, str] = {"Accept": "application/json", "Connection": "close"}
        if headers:
            for k, v in headers.items():
                hdrs[str(k)] = str(v)
        raw_body: Optional[bytes] = None
        if body is not None:
            raw_body = json.dumps(dict(body), sort_keys=True, separators=(",", ":")).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
            hdrs["Content-Length"] = str(len(raw_body))
        try:
            conn.request(method, path, body=raw_body, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
            if len(raw) > MAX_HTTP_RESPONSE_BYTES:
                raise ConnectionError("remote_response_exceeds_size_cap")
            data = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(data, dict):
                data = {}
            return int(resp.status), data
        except (http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
            raise ConnectionError(f"http_receiver_transport_error:{type(exc).__name__}:{exc}") from exc
        finally:
            conn.close()

    def begin_observation(self, namespace: Optional[str] = None, resource_key: Optional[str] = None) -> Dict[str, Any]:
        ns = str(namespace or self.namespace)
        code, meta = self._request_json("GET", f"/v1/meta/{ns}")
        if code != 200 or not meta.get("ok"):
            raise ConnectionError(f"http_meta_probe_failed:{code}")
        grade = str(meta.get("capability_grade") or "")
        rev_token = "0-init"
        expected_rev = 0
        if resource_key and GRADE_CODES.get(grade, 0) >= 1:
            ocode, order = self._request_json("GET", f"/v1/orders/{ns}/{resource_key}")
            if ocode == 200 and order.get("ok"):
                expected_rev = int(order.get("revision") or 0)
                rev_token = str(order.get("rev_token") or "0-init")
        return {
            "receiver_id": str(meta["receiver_id"]),
            "receiver_epoch": str(meta["receiver_epoch"]),
            "baseline_cursor": int(meta.get("head_cursor") or 0),
            "expected_revision": expected_rev,
            "expected_rev_token": rev_token,
            "capability_grade": grade,
            "signer_pubkey_hex": str(meta.get("signer_pubkey_hex") or "").lower(),
        }

    def fetch_and_persist_window(
        self,
        *,
        slot_id: str,
        namespace: Optional[str] = None,
        receipt: Optional[Mapping[str, Any]] = None,
        barrier_cursor: Optional[int] = None,
    ) -> Dict[str, Any]:
        ns = str(namespace or self.namespace)
        bind = None
        with self.host.registry.transaction(False) as db:
            row = db.execute("SELECT * FROM effect_bindings WHERE slot_id=?", (str(slot_id),)).fetchone()
            if row is not None:
                bind = dict(row)
        baseline = int(bind["baseline_cursor"]) if bind is not None else 0
        recv_id = str(bind["receiver_id"]) if bind is not None else ""
        recv_epoch = str(bind["receiver_epoch"]) if bind is not None else ""
        grade = self.capability_grade
        now = time.time()

        if GRADE_CODES.get(grade, 0) < 2:
            # R0/R1 cannot supply a contiguous signed change feed -> honest incomplete_coverage=0!
            with self.host.registry.transaction(True) as db:
                db.execute(
                    "INSERT INTO effect_remote_windows("
                    "slot_id, receiver_id, receiver_epoch, capability_grade, baseline_cursor, "
                    "barrier_cursor, retention_floor_cursor, complete_coverage, receipt_json, "
                    "changes_json, signed_window_receipt_json, trusted_pubkey_hex, recorded_at"
                    ") VALUES(?,?,?,?,?,?,?,0,?,?,NULL,?,?) "
                    "ON CONFLICT(slot_id) DO UPDATE SET "
                    "complete_coverage=0, receipt_json=excluded.receipt_json, recorded_at=excluded.recorded_at",
                    (
                        str(slot_id),
                        recv_id,
                        recv_epoch,
                        grade,
                        baseline,
                        baseline,
                        baseline,
                        json.dumps(dict(receipt), sort_keys=True) if receipt else None,
                        "[]",
                        self.trusted_pubkey_hex,
                        now,
                    ),
                )
            return {"ok": True, "complete_coverage": False, "capability_grade": grade}

        q = f"/v1/changes/{ns}?since={baseline}"
        if barrier_cursor is not None:
            q += f"&to={int(barrier_cursor)}"
        code, win = self._request_json("GET", q)
        if code != 200 or not win.get("ok"):
            return {"ok": False, "complete_coverage": False, "reason": f"changes_http_{code}"}

        floor_c = int(win.get("retention_floor_cursor") or 0)
        bar_c = int(win.get("barrier_cursor") or baseline)
        complete = (
            str(win.get("receiver_epoch") or "") == recv_epoch
            and floor_c <= baseline <= bar_c
            and win.get("signed_window_receipt") is not None
        )
        with self.host.registry.transaction(True) as db:
            db.execute(
                "INSERT INTO effect_remote_windows("
                "slot_id, receiver_id, receiver_epoch, capability_grade, baseline_cursor, "
                "barrier_cursor, retention_floor_cursor, complete_coverage, receipt_json, "
                "changes_json, signed_window_receipt_json, trusted_pubkey_hex, recorded_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(slot_id) DO UPDATE SET "
                "barrier_cursor=excluded.barrier_cursor, retention_floor_cursor=excluded.retention_floor_cursor, "
                "complete_coverage=excluded.complete_coverage, receipt_json=COALESCE(excluded.receipt_json, receipt_json), "
                "changes_json=excluded.changes_json, signed_window_receipt_json=excluded.signed_window_receipt_json, "
                "recorded_at=excluded.recorded_at",
                (
                    str(slot_id),
                    str(win["receiver_id"]),
                    str(win["receiver_epoch"]),
                    str(win["capability_grade"]),
                    baseline,
                    bar_c,
                    floor_c,
                    1 if complete else 0,
                    json.dumps(dict(receipt), sort_keys=True) if receipt is not None else None,
                    json.dumps(win.get("changes") or [], sort_keys=True, separators=(",", ":")),
                    json.dumps(win.get("signed_window_receipt"), sort_keys=True, separators=(",", ":")),
                    self.trusted_pubkey_hex,
                    now,
                ),
            )
        return {
            "ok": True,
            "complete_coverage": complete,
            "barrier_cursor": bar_c,
            "capability_grade": str(win["capability_grade"]),
        }

    def apply_close_order(
        self,
        *,
        slot_id: str,
        attempt_id: str,
        fence_generation: int,
        resource_key: str,
        expected_revision: int,
        payload: Mapping[str, Any],
        if_match: Optional[str] = None,
        fault_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        hdrs: Dict[str, str] = {}
        eff_match = if_match
        if not eff_match:
            with self.host.registry.transaction(False) as db:
                row = db.execute(
                    "SELECT expected_rev_token FROM effect_bindings WHERE slot_id=?", (str(slot_id),)
                ).fetchone()
                if row is not None and row[0]:
                    eff_match = str(row[0])
        if eff_match:
            hdrs["If-Match"] = eff_match
        if fault_mode:
            hdrs["X-Fault-Mode"] = str(fault_mode)

        code, resp = self._request_json(
            "PUT",
            f"/v1/orders/{self.namespace}/{resource_key}",
            body={
                "slot_id": str(slot_id),
                "attempt_id": str(attempt_id),
                "fence_generation": int(fence_generation),
                "expected_revision": int(expected_revision),
                "payload": dict(payload),
            },
            headers=hdrs,
        )
        if code >= 500:
            raise ConnectionError(f"http_5xx:{code}")
        if code == 409:
            raise PermissionError(f"http_409:{resp.get('error', 'conflict')}")
        if code != 200 or not resp.get("ok"):
            raise ConnectionError(f"http_unexpected:{code}")

        rcpt = dict(resp["receipt"])
        rcpt["payload_sha256"] = str(rcpt.get("payload_sha256") or canonical_digest(dict(payload)))
        self.fetch_and_persist_window(
            slot_id=str(slot_id),
            namespace=self.namespace,
            receipt=rcpt,
            barrier_cursor=int(resp.get("head_cursor") or rcpt.get("applied_cursor") or 0),
        )
        return rcpt

    def fence_and_probe(
        self,
        *,
        namespace: str,
        resource_key: str,
        slot_id: str,
        expected_epoch: str,
        new_generation: int,
    ) -> Dict[str, Any]:
        ns = str(namespace or self.namespace)
        if GRADE_CODES.get(self.capability_grade, 0) < 2:
            return {
                "ok": False,
                "outcome": "grade_does_not_support_fenced_probe",
                "capability_grade": self.capability_grade,
            }

        if self.capability_grade == GRADE_R3:
            code, resp = self._request_json(
                "POST",
                f"/v1/fence_probe/{ns}",
                body={
                    "resource_key": str(resource_key),
                    "slot_id": str(slot_id),
                    "expected_epoch": str(expected_epoch),
                    "new_generation": int(new_generation),
                },
            )
            if code != 200 or not resp.get("ok"):
                return {"ok": False, "outcome": f"r3_probe_http_{code}"}
            self.fetch_and_persist_window(
                slot_id=str(slot_id),
                namespace=ns,
                receipt=resp.get("receipt"),
                barrier_cursor=int(resp.get("barrier_cursor") or 0),
            )
            return resp

        # R2: Atomic MVCC Fence-Tombstone CAS (`If-Match: rev_0 -> rev_1_fenced`)
        if_match = "0-init"
        with self.host.registry.transaction(False) as db:
            row = db.execute(
                "SELECT expected_rev_token FROM effect_bindings WHERE slot_id=?", (str(slot_id),)
            ).fetchone()
            if row is not None and row[0]:
                if_match = str(row[0])

        code, resp = self._request_json(
            "PUT",
            f"/v1/orders/{ns}/{resource_key}/_mvcc_fence",
            body={
                "slot_id": str(slot_id),
                "expected_epoch": str(expected_epoch),
                "new_generation": int(new_generation),
            },
            headers={"If-Match": if_match},
        )
        if code == 409:
            # Attempt 1 may have committed just before our tombstone CAS — retry probe read-only.
            code2, resp2 = self._request_json(
                "PUT",
                f"/v1/orders/{ns}/{resource_key}/_mvcc_fence",
                body={
                    "slot_id": str(slot_id),
                    "expected_epoch": str(expected_epoch),
                    "new_generation": int(new_generation),
                },
                headers={"If-Match": str(resp.get("current_rev_token") or "")},
            )
            if code2 == 200 and resp2.get("ok"):
                code, resp = code2, resp2
            else:
                return {"ok": False, "outcome": "mvcc_tombstone_cas_conflict"}
        if code != 200 or not resp.get("ok"):
            return {"ok": False, "outcome": f"r2_mvcc_fence_http_{code}"}

        if resp.get("fenced_tombstone_installed") and resp.get("new_expected_revision") is not None:
            # Rebind slot's expected revision & rev_token atomically to post-tombstone revision for Attempt 2.
            with self.host.registry.transaction(True) as db:
                db.execute(
                    "UPDATE effect_bindings SET expected_revision=?, expected_rev_token=? WHERE slot_id=?",
                    (
                        int(resp["new_expected_revision"]),
                        str(resp.get("new_rev_token") or ""),
                        str(slot_id),
                    ),
                )
        self.fetch_and_persist_window(
            slot_id=str(slot_id),
            namespace=ns,
            receipt=resp.get("receipt"),
            barrier_cursor=int(resp.get("barrier_cursor") or 0),
        )
        return resp


__all__ = ["HttpChangeFeedReceiver"]
