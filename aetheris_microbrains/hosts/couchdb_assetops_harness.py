"""Live Apache CouchDB 3.5 HTTP Client, Wire Emulator & AssetOpsBench Harness (pure stdlib).

Supports two identical HTTP execution modes:
  1. **Live Apache CouchDB 3.5** (e.g., Docker / GitHub Actions ``couchdb:3.5`` service
     container via ``COUCHDB_URL``).
  2. **EphemeralCouchDB3WireServer** — real loopback TCP ``ThreadingHTTPServer``
     implementing CouchDB 3.5 REST semantics (Basic Auth, MVCC ``_rev`` with HTTP
     ``409 Conflict``, ``/_up``, ``PUT/DELETE /<db>``, ``_all_docs?include_docs=true``,
     ``_find``, and ``_security``) for zero-Docker local verification.
"""

from __future__ import annotations

import base64
import csv
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from ..core.bounded_recovery import iso10816_zone_from_rms
from ..core.independent_scenario_verifier import snapshot_collection_digests
from ..core.industrial_eval_dataset import (
    COUCHDB_COLLECTIONS,
    READ_ONLY_COLLECTIONS,
    build_seed_documents,
)


def _new_rev(old_rev: Optional[str], doc_body: Mapping[str, Any]) -> str:
    seq = 1
    if old_rev and "-" in old_rev:
        try:
            seq = int(old_rev.split("-", 1)[0]) + 1
        except ValueError:
            seq = 1
    digest = hashlib.md5(
        json.dumps(doc_body, sort_keys=True, default=str).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    return f"{seq}-{digest}"


class EphemeralCouchDB3WireServer:
    """Pure-stdlib localhost HTTP server speaking Apache CouchDB 3.5 REST + MVCC ``_rev``."""

    def __init__(self, *, admin_user: str = "admin", admin_password: str = "admin") -> None:
        self.admin_user = str(admin_user)
        self.admin_password = str(admin_password)
        self._lock = threading.RLock()
        self._dbs: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._security: Dict[str, Dict[str, Any]] = {}
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._client: Optional[CouchDBRestClient] = None

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("EphemeralCouchDB3WireServer is not started")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _authorized(self, header: Optional[str]) -> bool:
        if not header or not header.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(header[6:].strip()).decode("utf-8")
        except Exception:
            return False
        return decoded == f"{self.admin_user}:{self.admin_password}"

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def _parts(self) -> Tuple[List[str], Dict[str, List[str]]]:
                parsed = urllib.parse.urlparse(self.path)
                segs = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
                qs = urllib.parse.parse_qs(parsed.query)
                return segs, qs

            def do_GET(self) -> None:  # noqa: N802
                segs, qs = self._parts()
                if segs == ["_up"]:
                    self._send(200, {"status": "ok"})
                    return
                if not parent._authorized(self.headers.get("Authorization")):
                    self._send(401, {"error": "unauthorized", "reason": "Authentication required."})
                    return
                if not segs:
                    self._send(200, {"couchdb": "Welcome", "version": "3.5.0-wire"})
                    return
                db = segs[0]
                with parent._lock:
                    if db not in parent._dbs:
                        self._send(404, {"error": "not_found", "reason": "Database does not exist."})
                        return
                    if len(segs) == 1:
                        self._send(200, {"db_name": db, "doc_count": len(parent._dbs[db])})
                        return
                    if segs[1] == "_security":
                        self._send(200, dict(parent._security.get(db) or {}))
                        return
                    if segs[1] == "_all_docs":
                        inc = "true" in (qs.get("include_docs") or [])
                        rows = []
                        for doc_id in sorted(parent._dbs[db].keys()):
                            doc = dict(parent._dbs[db][doc_id])
                            row: Dict[str, Any] = {"id": doc_id, "key": doc_id, "value": {"rev": doc.get("_rev")}}
                            if inc:
                                row["doc"] = doc
                            rows.append(row)
                        self._send(200, {"total_rows": len(rows), "offset": 0, "rows": rows})
                        return
                    doc_id = segs[1]
                    doc = parent._dbs[db].get(doc_id)
                    if doc is None:
                        self._send(404, {"error": "not_found", "reason": "missing"})
                        return
                    self._send(200, dict(doc))

            def do_PUT(self) -> None:  # noqa: N802
                if not parent._authorized(self.headers.get("Authorization")):
                    self._send(401, {"error": "unauthorized"})
                    return
                segs, _ = self._parts()
                if not segs:
                    self._send(400, {"error": "bad_request"})
                    return
                db = segs[0]
                body = self._read_json()
                with parent._lock:
                    if len(segs) == 1:
                        if db in parent._dbs:
                            self._send(412, {"error": "file_exists", "reason": "Database already exists."})
                            return
                        parent._dbs[db] = {}
                        self._send(201, {"ok": True})
                        return
                    if db not in parent._dbs:
                        self._send(404, {"error": "not_found"})
                        return
                    if segs[1] == "_security":
                        parent._security[db] = body
                        self._send(200, {"ok": True})
                        return
                    doc_id = segs[1]
                    existing = parent._dbs[db].get(doc_id)
                    if existing is not None:
                        if body.get("_rev") != existing.get("_rev"):
                            self._send(409, {"error": "conflict", "reason": "Document update conflict."})
                            return
                        new_rev = _new_rev(existing.get("_rev"), body)
                    else:
                        new_rev = _new_rev(None, body)
                    stored = dict(body)
                    stored["_id"] = doc_id
                    stored["_rev"] = new_rev
                    parent._dbs[db][doc_id] = stored
                    self._send(201, {"ok": True, "id": doc_id, "rev": new_rev})

            def do_POST(self) -> None:  # noqa: N802
                if not parent._authorized(self.headers.get("Authorization")):
                    self._send(401, {"error": "unauthorized"})
                    return
                segs, _ = self._parts()
                if len(segs) == 2 and segs[1] == "_find":
                    db = segs[0]
                    body = self._read_json()
                    sel = body.get("selector") or {}
                    with parent._lock:
                        if db not in parent._dbs:
                            self._send(404, {"error": "not_found"})
                            return
                        docs = [
                            dict(d)
                            for d in parent._dbs[db].values()
                            if all(d.get(k) == v for k, v in sel.items())
                        ]
                    self._send(200, {"docs": docs})
                    return
                self._send(404, {"error": "not_found"})

            def do_DELETE(self) -> None:  # noqa: N802
                if not parent._authorized(self.headers.get("Authorization")):
                    self._send(401, {"error": "unauthorized"})
                    return
                segs, qs = self._parts()
                if not segs:
                    self._send(400, {"error": "bad_request"})
                    return
                db = segs[0]
                with parent._lock:
                    if db not in parent._dbs:
                        self._send(404, {"error": "not_found"})
                        return
                    if len(segs) == 1:
                        del parent._dbs[db]
                        parent._security.pop(db, None)
                        self._send(200, {"ok": True})
                        return
                    doc_id = segs[1]
                    existing = parent._dbs[db].get(doc_id)
                    if existing is None:
                        self._send(404, {"error": "not_found"})
                        return
                    rev = (qs.get("rev") or [None])[0]
                    if rev and rev != existing.get("_rev"):
                        self._send(409, {"error": "conflict"})
                        return
                    del parent._dbs[db][doc_id]
                    self._send(200, {"ok": True, "id": doc_id})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def client(self) -> "CouchDBRestClient":
        """One persistent connection per emulator, including repeated fixture resets."""
        if self._client is None:
            self._client = CouchDBRestClient(
                self.url, username=self.admin_user, password=self.admin_password
            )
            host, port = self._httpd.server_address[:2]
            self._client._wire = HTTPConnection(host, port, timeout=self._client.timeout)
        return self._client

    def stop(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except OSError:
                pass
            try:
                self._httpd.server_close()
            except OSError:
                pass
            self._httpd = None

    def __enter__(self) -> "EphemeralCouchDB3WireServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class CouchDBRestClient:
    """Pure-stdlib HTTP client for Apache CouchDB 3.5 REST API."""

    def __init__(self, base_url: str, *, username: str = "admin", password: str = "admin", timeout: float = 10.0) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.username = str(username)
        self.password = str(password)
        self.timeout = float(timeout)
        tok = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        self._auth = f"Basic {tok}"
        self._wire: Optional[HTTPConnection] = None
        self._wire_lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self._wire_lock:
            self._closed = True
            if self._wire is not None:
                self._wire.close()
                self._wire = None

    def _req(self, method: str, path: str, body: Optional[Any] = None, *, auth: bool = True) -> Tuple[int, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if auth:
            headers["Authorization"] = self._auth
        if self._closed:
            raise RuntimeError("emulator closed")
        if self._wire is not None:
            # Drain even non-2xx bodies before reusing the socket. Never replay a
            # failed write automatically since it may already have committed.
            with self._wire_lock:
                conn = self._wire
                if conn is None:
                    raise RuntimeError("emulator closed")
                try:
                    conn.request(method, path, body=data, headers=headers)
                    with conn.getresponse() as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except Exception:
                    conn.close()
                    raise
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read().decode("utf-8"))
            except Exception:
                payload = {"error": exc.reason}
            return exc.code, payload

    def health(self) -> bool:
        code, payload = self._req("GET", "/_up", auth=False)
        return code == 200 and isinstance(payload, dict) and payload.get("status") == "ok"

    def recreate_db(self, db: str) -> None:
        qdb = urllib.parse.quote(db, safe="")
        self._req("DELETE", f"/{qdb}")
        for _ in range(20):
            g_code, _ = self._req("GET", f"/{qdb}")
            if g_code == 404:
                break
            if g_code == 200:
                self._req("DELETE", f"/{qdb}")
            time.sleep(0.05)

        code = 0
        payload: Any = None
        for _ in range(20):
            code, payload = self._req("PUT", f"/{qdb}")
            if code in (200, 201):
                break
            if code in (412, 500, 503):
                time.sleep(0.05)
                continue
            raise RuntimeError(f"Failed creating CouchDB db {db}: {code} {payload}")
        if code not in (200, 201):
            raise RuntimeError(f"Failed creating CouchDB db {db}: {code} {payload}")

        for _ in range(10):
            g_code, _ = self._req("GET", f"/{qdb}")
            if g_code == 200:
                return
            time.sleep(0.05)

    def get_doc(self, db: str, doc_id: str) -> Optional[Dict[str, Any]]:
        qdb = urllib.parse.quote(db, safe="")
        qid = urllib.parse.quote(doc_id, safe="")
        code, payload = self._req("GET", f"/{qdb}/{qid}")
        if code == 404:
            return None
        if code != 200:
            raise RuntimeError(f"CouchDB GET {db}/{doc_id} failed: {code} {payload}")
        return payload

    def put_doc(self, db: str, doc_id: str, doc: Mapping[str, Any]) -> Dict[str, Any]:
        qdb = urllib.parse.quote(db, safe="")
        qid = urllib.parse.quote(doc_id, safe="")
        code = 0
        payload: Any = None
        for _ in range(5):
            code, payload = self._req("PUT", f"/{qdb}/{qid}", dict(doc))
            if code in (200, 201):
                return payload
            if code == 404 and "database does not exist" in str(payload).lower():
                self._req("PUT", f"/{qdb}")
                time.sleep(0.05)
                continue
            break
        raise RuntimeError(f"CouchDB PUT {db}/{doc_id} failed: {code} {payload}")

    def all_docs(self, db: str) -> List[Dict[str, Any]]:
        qdb = urllib.parse.quote(db, safe="")
        code, payload = self._req("GET", f"/{qdb}/_all_docs?include_docs=true")
        if code != 200:
            return []
        return [
            r["doc"]
            for r in (payload.get("rows") or [])
            if isinstance(r.get("doc"), dict) and not str(r["doc"].get("_id", "")).startswith("_design/")
        ]


class CouchDBAssetOpsBackend:
    """Seeds CouchDB 3.5 databases and executes live persistent AssetOpsBench tool calls."""

    def __init__(
        self,
        client: CouchDBRestClient,
        *,
        workspace_share_dir: Optional[str | Path] = None,
    ) -> None:
        self.client = client
        self.workspace_share_dir = Path(workspace_share_dir) if workspace_share_dir is not None else None
        self.baseline_digests: Dict[str, str] = {}
        self.baseline_workorder_ids: List[str] = []

    def reset_and_seed(self, seed_docs: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None) -> Dict[str, str]:
        docs_by_db = dict(seed_docs) if seed_docs is not None else build_seed_documents()
        for db in COUCHDB_COLLECTIONS:
            self.client.recreate_db(db)
            for doc in docs_by_db.get(db, ()):
                self.client.put_doc(db, str(doc["_id"]), doc)
        self.baseline_digests = snapshot_collection_digests(
            self.client.base_url,
            READ_ONLY_COLLECTIONS,
            username=self.client.username,
            password=self.client.password,
        )
        self.baseline_workorder_ids = [str(d["_id"]) for d in self.client.all_docs("workorder")]
        return dict(self.baseline_digests)

    def _wo_id(self, site_id: str, wonum: str) -> str:
        return f"wo:{str(site_id or 'MAIN').strip().upper()}:{str(wonum).strip()}"

    def call_tool(self, server: str, tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        del server
        t = str(tool_name).strip().lower()
        if t == "get_asset_catalog":
            aid = str(args.get("asset_id") or "")
            doc = self.client.get_doc("asset", f"asset:{aid}")
            return doc or {"error": "asset_not_found", "asset_id": aid}
        if t == "latest_reading":
            return {
                "site_id": str(args.get("site_id") or "MAIN"),
                "asset_id": str(args.get("asset_id") or "mp_1"),
                "rms_velocity_mm_s": args.get("rms_velocity_mm_s", 1.2),
                "status": args.get("status", "normal"),
                "observed_at_s": args.get("observed_at_s"),
            }
        if t == "history":
            asset_id = str(args.get("asset_id") or "mp_1")
            rows = [d for d in self.client.all_docs("iot") if d.get("asset_id") == asset_id]
            exp = args.get("export_csv")
            if exp and self.workspace_share_dir is not None:
                out_path = self.workspace_share_dir / str(exp)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                mode = "a" if args.get("cursor") and out_path.exists() else "w"
                with out_path.open(mode, encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=["asset_id", "timestamp", "rms_velocity_mm_s", "status"])
                    if mode == "w":
                        writer.writeheader()
                    for r in rows:
                        writer.writerow({k: r.get(k, "") for k in ("asset_id", "timestamp", "rms_velocity_mm_s", "status")})
            return {"asset_id": asset_id, "observations": rows, "has_more": bool(args.get("has_more", False)), "next_cursor": "p2" if args.get("has_more") else None}
        if t == "forecast_metric":
            return {"asset_id": str(args.get("asset_id") or "mp_1"), "horizon": int(args.get("horizon", 12)), "trend": "rising_vibration"}
        if t in ("diagnose_vibration", "assess_vibration_severity"):
            rms = float(args.get("rms_velocity_mm_s", 1.2))
            zone = str(args.get("iso10816_zone") or iso10816_zone_from_rms(rms)).upper()
            return {"asset_id": str(args.get("asset_id") or "mp_1"), "rms_velocity_mm_s": rms, "iso10816_zone": zone, **{k:args[k] for k in ("observed_at_s","status") if k in args}, "dominant_peak": "BPFO_outer_race" if zone in ("C", "D") else "none"}
        if t == "get_failure_modes":
            cls = str(args.get("asset_class") or "pump").lower()
            doc = self.client.get_doc("failure_mode", f"fm:{cls}")
            return doc or {"asset_class": cls, "failure_modes": []}
        if t == "add_failure_modes":
            cls = str(args.get("asset_class") or "pump").lower()
            did = f"fm:{cls}"
            doc = self.client.get_doc("failure_mode", did) or {"_id": did, "doctype": "failure_mode", "asset_class": cls, "failure_modes": []}
            incoming = list(args.get("failure_modes") or [])
            doc["failure_modes"] = incoming if args.get("exhaustive") else sorted(set(doc.get("failure_modes") or []) | set(incoming))
            self.client.put_doc("failure_mode", did, doc)
            return doc
        if t == "deprecate_model":
            mid = str(args.get("model_id") or "")
            did = f"model:{mid}"
            doc = self.client.get_doc("model_catalog", did)
            if doc is not None:
                doc["status"] = "deprecated"
                self.client.put_doc("model_catalog", did, doc)
                return doc
            return {"error": "model_not_found", "model_id": mid}
        if t == "get_workorder":
            did = self._wo_id(str(args.get("site_id") or "MAIN"), str(args.get("wonum") or ""))
            return self.client.get_doc("workorder", did) or {"error": "workorder_not_found"}
        if t == "generate_work_order":
            site = str(args.get("site_id") or "MAIN").upper()
            wonum = str(args.get("wonum") or "WO-NEW")
            did = self._wo_id(site, wonum)
            existing = self.client.get_doc("workorder", did)
            doc: Dict[str, Any] = dict(existing) if existing else {"_id": did, "type": "workorder", "siteid": site, "wonum": wonum, "wplabor": []}
            doc.update({
                "assetnum": str(args.get("asset_num") or doc.get("assetnum") or "MP_1"),
                "description": str(args.get("description") or doc.get("description") or ""),
                "status": "WAPPR",
                "wopriority": int(args.get("priority", 3)),
                "worktype": str(args.get("work_type", "CM")),
                "failurecode": str(args.get("failure_code") or doc.get("failurecode") or ""),
            })
            if isinstance(args.get("aob_source"), Mapping):
                doc["aob_source"] = dict(args["aob_source"])
            self.client.put_doc("workorder", did, doc)
            return doc
        if t == "update_workorder":
            did = self._wo_id(str(args.get("site_id") or "MAIN"), str(args.get("wonum") or ""))
            doc = self.client.get_doc("workorder", did) or {"_id": did, "type": "workorder", "siteid": str(args.get("site_id") or "MAIN").upper(), "wonum": str(args.get("wonum") or ""), "status": "WAPPR", "wplabor": []}
            if args.get("notes"):
                prev = str(doc.get("description_longdescription") or "")
                doc["description_longdescription"] = (prev + "\n" + str(args["notes"])).strip()
            self.client.put_doc("workorder", did, doc)
            return doc
        if t in ("approve_workorder", "start_workorder", "close_workorder", "cancel_workorder"):
            target_status = {
                "approve_workorder": "APPR",
                "start_workorder": "INPRG",
                "close_workorder": "COMP",
                "cancel_workorder": "CAN",
            }[t]
            site = str(args.get("site_id") or "MAIN").upper()
            wonum = str(args.get("wonum") or "")
            did = self._wo_id(site, wonum)
            doc = self.client.get_doc("workorder", did) or {"_id": did, "type": "workorder", "siteid": site, "wonum": wonum, "wplabor": []}
            doc["status"] = target_status
            if t == "close_workorder" and args.get("actual_hours") is not None:
                doc["actlabhrs"] = float(args["actual_hours"])
            self.client.put_doc("workorder", did, doc)
            return doc
        if t == "assign_technician":
            site = str(args.get("site_id") or "MAIN").upper()
            wonum = str(args.get("wonum") or "")
            did = self._wo_id(site, wonum)
            doc = self.client.get_doc("workorder", did) or {"_id": did, "type": "workorder", "siteid": site, "wonum": wonum, "status": "APPR", "wplabor": []}
            labor = list(doc.get("wplabor") or [])
            labor.append({"laborcode": str(args.get("labor_code") or "TECH").upper(), "craft": str(args.get("craft") or "MECH")})
            doc["wplabor"] = labor
            self.client.put_doc("workorder", did, doc)
            return doc
        return {"ok": True, "tool": t}


def probe_creation(call, read_all, *, marker, explicit_id=None):
    """Use one isolated disposable work-order namespace. Never auto-retry a write."""
    from hashlib import sha256

    request = {"description": marker, "site_id": "MAIN", "asset_num": "MP_1"}
    if explicit_id is not None:
        request["wonum"] = explicit_id
    raw = json.dumps(request, sort_keys=True).encode()
    report = dict(
        authority=False,
        explicit=explicit_id is not None,
        request_digest=sha256(raw).hexdigest(),
        attempts=0,
    )

    def snapshot():
        docs = read_all()
        if not isinstance(docs, list) or len({d["_id"] for d in docs}) != len(docs):
            raise ValueError("invalid persistence inventory")
        return {d["_id"]: d for d in docs}

    try:
        before = snapshot()
        if before:
            return dict(report, status="setup_not_empty")
    except (ValueError, RuntimeError, OSError, KeyError, TypeError):
        return dict(report, status="setup_failure")
    report["attempts"] = 1
    try:
        result = call("wo", "generate_work_order", request)
        response = (
            "service_error"
            if not isinstance(result, dict)
            or result.get("error")
            or result.get("isError")
            else "acknowledged"
        )
    except (OSError, RuntimeError, ValueError) as exc:
        response = (
            "authorization_rejected"
            if getattr(exc, "code", None) == 403
            else "transport_failure"
        )
    try:
        after = snapshot()
    except (ValueError, RuntimeError, OSError, KeyError, TypeError):
        return dict(report, status="unknown_commit", response=response)
    matches = [
        d
        for d in after.values()
        if d.get("description") == marker
        and d.get("assetnum") == "MP_1"
        and d.get("siteid") == "MAIN"
        and d.get("wonum")
        and (explicit_id is None or d["wonum"] == explicit_id)
    ]
    status = (
        ("persisted" if response == "acknowledged" else "committed_after_error")
        if len(matches) == len(after) == 1
        else (
            "unexpected_effects"
            if after
            else "missing_effect"
            if response == "acknowledged"
            else response
        )
    )
    return dict(
        report,
        status=status,
        response=response,
        records=len(after),
        matching=len(matches),
    )


def probe_protocol(rpc, read_all, *, marker, explicit_id=None):
    """Accept an initialized host-owned JSON-RPC session and independent inventory."""

    def call(server, name, args):
        response = rpc(
            dict(
                jsonrpc="2.0",
                method="tools/call",
                id=1,
                params=dict(name=name, arguments=args),
            )
        )
        if response.get("id") != 1 or response.get("jsonrpc") != "2.0":
            raise ValueError("unmatched response")
        return (
            response.get("result")
            if "error" not in response
            else {"error": response["error"]}
        )

    return probe_creation(call, read_all, marker=marker, explicit_id=explicit_id)
