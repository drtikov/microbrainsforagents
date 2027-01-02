"""Zero-Friction ClawMetry Bridge, Proof-Carrying Telemetry Outbox & OCSF/Evidence Pack Exporter (`v0.59.0`).

Pure stdlib, zero bare `assert`. Provides:
1. Local ClawMetry endpoint auto-discovery (`AETHERIS_CLAWMETRY_ENDPOINT` ->
   `CLAWMETRY_DASHBOARD_BASE` / `CLAWMETRY_URL` -> `~/.clawmetry/server.json` ->
   `http://127.0.0.1:8900`, fallback `:4318`) and routing/auth header construction.
2. Durable SQLite WAL `telemetry_outbox` implementing `telemetry-attestation/1`:
   monotonic `(stream_epoch, stream_seq)`, SHA-256 hash chain from `GENESIS_HASH`,
   explicit drop accounting (`dropped_total`), fast-open circuit breaker, HTTP `503
   Retry-After` respect, Ed25519 signed `telemetry-checkpoint/1`, and airgap
   offline stream verification backed by the `#![no_std]` Rust/Python TCB.
3. `OCSF 1.8.0` Detection Finding (`class_uid: 2004`) JSONL export compatible with
   `clawmetry/ocsf_bridge.py`.
4. `clawmetry-evidence-pack/v1` export & verification with HMAC-SHA256 + asymmetric
   Ed25519 detached receipt and 64 KiB entry truncation digest stubs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify
from .native_rt_bridge import eval_telemetry_stream_continuity_py
from .otel_exporter import push_otlp_http, push_otlp_logs_http
from .runtime_paths import get_state_dir
from .secrets import redact_secrets

GENESIS_HASH = "0" * 64
TELEMETRY_ATTESTATION_SCHEMA = "telemetry-attestation/1"
TELEMETRY_CHECKPOINT_SCHEMA = "telemetry-checkpoint/1"
OCSF_VERSION = "1.8.0"
OCSF_DETECTION_FINDING_CLASS_UID = 2004
CLAWMETRY_PACK_FORMAT = "clawmetry-evidence-pack/v1"
CLAWMETRY_MANIFEST_FORMAT = "clawmetry-session-manifest/v1"
MAX_PACK_ENTRY_BYTES = 64 * 1024
DEFAULT_CLAWMETRY_PORT = 8900
DEFAULT_OTLP_FALLBACK_PORT = 4318


def _package_version() -> str:
    try:
        from .. import __version__

        return str(__version__ or "0.59.0")
    except Exception:
        return "0.59.0"


def canonical_json_bytes(data: Any) -> bytes:
    """Canonical JSON matching `clawmetry.evidence_pack.canonical_json`."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): _redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_obj(x) for x in value]
    return value


def _extract_rejected_count(res: Dict[str, Any]) -> int:
    """Count refused OTLP items reported inside `partialSuccess` (camelCase or snake_case)."""
    if not isinstance(res, dict):
        return 0
    ps = res.get("partial_success")
    if not isinstance(ps, dict):
        return 0
    total = 0
    for key in (
        "rejectedSpans",
        "rejected_spans",
        "rejectedLogRecords",
        "rejected_log_records",
        "rejectedDataPoints",
        "rejected_data_points",
    ):
        val = ps.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            total += max(0, int(val))
        except (TypeError, ValueError):
            continue
    return total


def _extract_claim_status(val: Any) -> str:
    """Handle both real `effect-bundle/3` string claims (`"pass"`) and dict claims (`{"status": "pass"}`)."""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        return str(val.get("status") or "").strip()
    return ""


def _canonical_base_payload(payload_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Strip chain/envelope metadata fields so enqueue and verify hash the exact same dict."""
    return {
        k: v
        for k, v in payload_obj.items()
        if k not in ("stream_epoch", "stream_seq", "prev_hash", "record_hash", "effect_bundle_digest")
    }


def _compute_chain_hash(
    *,
    prev_hash: str,
    stream_epoch: str,
    stream_seq: int,
    journal_hash: str,
    payload_digest: str,
    effect_bundle_digest: str,
) -> str:
    material = f"{prev_hash}|{stream_epoch}|{int(stream_seq)}|{journal_hash}|{payload_digest}|{effect_bundle_digest}"
    return _sha256_hex(material.encode("utf-8"))


def get_clawmetry_config_path(state_dir: Optional[Path | str] = None) -> Path:
    base = Path(state_dir).expanduser() if state_dir is not None else get_state_dir()
    return base / "clawmetry_config.json"


def load_clawmetry_config(state_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    path = get_clawmetry_config_path(state_dir)
    if not path.is_file():
        return {"enabled": os.getenv("AETHERIS_CLAWMETRY_ENABLED") == "1"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception as exc:
        logging.getLogger(__name__).debug("clawmetry config load failed: %s", exc)
    return {"enabled": False}


def save_clawmetry_config(config: Dict[str, Any], state_dir: Optional[Path | str] = None) -> Path:
    path = get_clawmetry_config_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def discover_clawmetry_endpoint(
    explicit: Optional[str] = None,
    *,
    server_info_path: Optional[Path | str] = None,
    environ: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Auto-discover local ClawMetry dashboard/OTLP base URL without requiring protobuf extras."""
    env = os.environ if environ is None else environ
    if explicit and str(explicit).strip():
        return {
            "endpoint": str(explicit).strip().rstrip("/"),
            "source": "explicit",
            "fallback_endpoint": f"http://127.0.0.1:{DEFAULT_OTLP_FALLBACK_PORT}",
        }
    for env_key in ("AETHERIS_CLAWMETRY_ENDPOINT", "CLAWMETRY_DASHBOARD_BASE", "CLAWMETRY_URL"):
        val = str(env.get(env_key) or "").strip()
        if val:
            return {
                "endpoint": val.rstrip("/"),
                "source": f"env:{env_key}",
                "fallback_endpoint": f"http://127.0.0.1:{DEFAULT_OTLP_FALLBACK_PORT}",
            }
    info_path = Path(server_info_path).expanduser() if server_info_path else (Path.home() / ".clawmetry" / "server.json")
    if info_path.is_file():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            port = int(info.get("port") or 0)
            if 0 < port < 65536:
                return {
                    "endpoint": f"http://127.0.0.1:{port}",
                    "source": f"server_json:{info_path}",
                    "fallback_endpoint": f"http://127.0.0.1:{DEFAULT_OTLP_FALLBACK_PORT}",
                }
        except Exception as exc:
            logging.getLogger(__name__).debug("clawmetry server.json read failed: %s", exc)
    return {
        "endpoint": f"http://127.0.0.1:{DEFAULT_CLAWMETRY_PORT}",
        "source": "default_loopback",
        "fallback_endpoint": f"http://127.0.0.1:{DEFAULT_OTLP_FALLBACK_PORT}",
    }


def build_clawmetry_headers(
    *,
    runtime: str = "aetheris-microbrains",
    environment: Optional[str] = None,
    environ: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build ClawMetry routing and optional auth headers (`x-clawmetry-runtime`, token/key)."""
    env = os.environ if environ is None else environ
    headers: Dict[str, str] = {"x-clawmetry-runtime": str(runtime or "aetheris-microbrains")}
    env_name = str(environment or env.get("AETHERIS_CLAWMETRY_ENV") or "").strip()
    if env_name:
        headers["x-clawmetry-env"] = env_name
    tok = str(env.get("CLAWMETRY_INGEST_TOKEN") or "").strip()
    if tok:
        headers["X-ClawMetry-Token"] = tok
    key = str(env.get("CLAWMETRY_KEY") or "").strip()
    if key:
        headers["x-clawmetry-key"] = key
    return headers


def probe_clawmetry_reachability(endpoint: str, *, timeout: float = 0.75) -> Dict[str, Any]:
    """Lightweight loopback GET probe for `aetheris clawmetry status`."""
    base = str(endpoint or "").strip().rstrip("/")
    if not base:
        return {"reachable": False, "endpoint": base, "error": "empty_endpoint"}
    req = urllib.request.Request(f"{base}/api/v1/runtimes", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:  # noqa: S310
            return {"reachable": True, "endpoint": base, "status": int(resp.status)}
    except urllib.error.HTTPError as exc:
        # 401/402/404 still prove a live HTTP listener is bound on the port.
        return {"reachable": True, "endpoint": base, "status": int(exc.code)}
    except Exception as exc:
        return {"reachable": False, "endpoint": base, "error": f"{type(exc).__name__}: {exc}"}


class ClawMetryTelemetryOutbox:
    """Durable SQLite WAL outbox implementing `telemetry-attestation/1` and fast-open retries."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        *,
        state_dir: Optional[Path | str] = None,
        max_rows: int = 50_000,
    ) -> None:
        if db_path is not None:
            self.db_path = Path(db_path).expanduser()
        else:
            base = Path(state_dir).expanduser() if state_dir is not None else get_state_dir()
            self.db_path = base / "clawmetry_telemetry.sqlite"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_rows = max(16, int(max_rows))
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_outbox (
                    stream_seq INTEGER PRIMARY KEY,
                    stream_epoch TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL,
                    journal_hash TEXT NOT NULL,
                    effect_bundle_digest TEXT NOT NULL,
                    enrolled_effect_ambiguous INTEGER NOT NULL DEFAULT 0,
                    claims_verified_outcome INTEGER NOT NULL DEFAULT 0,
                    signal_kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_ns INTEGER NOT NULL,
                    exported_at_ns INTEGER,
                    dead_letter_at_ns INTEGER,
                    flush_lease_until_ns INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                )
                """
            )
            cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(telemetry_outbox)").fetchall()
            }
            if "dead_letter_at_ns" not in cols:
                conn.execute("ALTER TABLE telemetry_outbox ADD COLUMN dead_letter_at_ns INTEGER")
            if "flush_lease_until_ns" not in cols:
                conn.execute(
                    "ALTER TABLE telemetry_outbox ADD COLUMN flush_lease_until_ns INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_checkpoints (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    stream_epoch TEXT NOT NULL,
                    max_seq INTEGER NOT NULL,
                    tip_hash TEXT NOT NULL,
                    dropped_total INTEGER NOT NULL,
                    pubkey_hex TEXT,
                    sig_hex TEXT,
                    created_ns INTEGER NOT NULL
                )
                """
            )
            row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'stream_epoch'").fetchone()
            if row is None:
                epoch = f"ep_{secrets.token_hex(8)}"
                conn.execute("INSERT INTO telemetry_meta(key, value) VALUES ('stream_epoch', ?)", (epoch,))
            conn.execute("INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('dropped_total', '0')")
            conn.execute("INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('rejected_total', '0')")
            conn.execute("INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('open_until_ts', '0')")
            conn.execute("INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('compacted_floor_seq', '0')")
            conn.execute(
                "INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('compacted_floor_hash', ?)",
                (GENESIS_HASH,),
            )
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception as rb_exc:
                logging.getLogger(__name__).debug("telemetry schema rollback skipped: %s", rb_exc)
            raise
        finally:
            conn.close()

    def _enqueue_record(
        self,
        *,
        entry: Dict[str, Any],
        signal_kind: str = "decision",
        journal_hash: Optional[str] = None,
        effect_bundle_digest: str = "",
        enrolled_effect_ambiguous: bool = False,
        claims_verified_outcome: bool = False,
    ) -> Dict[str, Any]:
        scrubbed = _redact_obj(dict(entry))
        base_payload = _canonical_base_payload(scrubbed)
        payload_bytes = canonical_json_bytes(base_payload)
        payload_digest = _sha256_hex(payload_bytes)
        j_hash = str(journal_hash or scrubbed.get("journal_hash") or scrubbed.get("input_sha256") or payload_digest)
        eff_digest = str(effect_bundle_digest or scrubbed.get("effect_bundle_digest") or "")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            total_rows = int(conn.execute("SELECT COUNT(*) FROM telemetry_outbox").fetchone()[0])
            if total_rows >= self.max_rows:
                # Compact strictly a contiguous prefix of exported, non-dead-lettered rows
                # starting from the lowest stream_seq, stopping at the first gap/pending/dead-letter row.
                max_row = conn.execute("SELECT MAX(stream_seq) FROM telemetry_outbox").fetchone()
                max_seq = int(max_row[0]) if (max_row and max_row[0] is not None) else 0
                compact_limit = max(1, self.max_rows // 4)
                prefix_rows = conn.execute(
                    "SELECT stream_seq, record_hash, exported_at_ns, dead_letter_at_ns "
                    "FROM telemetry_outbox ORDER BY stream_seq ASC LIMIT ?",
                    (compact_limit,),
                ).fetchall()
                evictable = []
                for r in prefix_rows:
                    if (
                        r["exported_at_ns"] is not None
                        and r["dead_letter_at_ns"] is None
                        and int(r["stream_seq"]) < max_seq
                    ):
                        evictable.append(r)
                    else:
                        break
                if evictable:
                    floor_seq = int(evictable[-1]["stream_seq"])
                    floor_hash = str(evictable[-1]["record_hash"])
                    conn.execute(
                        "INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('compacted_floor_seq', ?)",
                        (str(floor_seq),),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('compacted_floor_hash', ?)",
                        (floor_hash,),
                    )
                    conn.executemany(
                        "DELETE FROM telemetry_outbox WHERE stream_seq = ?",
                        [(int(r["stream_seq"]),) for r in evictable],
                    )
                    total_rows = int(conn.execute("SELECT COUNT(*) FROM telemetry_outbox").fetchone()[0])
            if total_rows >= self.max_rows:
                drop_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'dropped_total'").fetchone()
                dropped = int(drop_row[0]) + 1 if drop_row else 1
                conn.execute(
                    "INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('dropped_total', ?)",
                    (str(dropped),),
                )
                conn.execute("COMMIT")
                return {
                    "queued": False,
                    "dropped": True,
                    "dropped_total": dropped,
                    "reason": "outbox_capacity_reached",
                }
            epoch = str(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'stream_epoch'").fetchone()[0])
            last_row = conn.execute(
                "SELECT stream_seq, record_hash FROM telemetry_outbox ORDER BY stream_seq DESC LIMIT 1"
            ).fetchone()
            prev_seq = int(last_row["stream_seq"]) if last_row else 0
            prev_hash = str(last_row["record_hash"]) if last_row else GENESIS_HASH
            next_seq = prev_seq + 1
            dropped_total = int(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'dropped_total'").fetchone()[0])
            verdict, _complete, integrity_ok, flags = eval_telemetry_stream_continuity_py(
                expected_seq=next_seq,
                observed_seq=next_seq,
                prev_hash_matches=True,
                journal_hash_present=bool(j_hash.strip()),
                dropped_total=dropped_total,
                enrolled_effect_ambiguous=bool(enrolled_effect_ambiguous),
                claims_verified_outcome=bool(claims_verified_outcome),
            )
            if not integrity_ok:
                conn.execute("ROLLBACK")
                return {
                    "queued": False,
                    "dropped": False,
                    "verdict": verdict,
                    "flags": flags,
                    "reason": "telemetry_continuity_rejected",
                }

            rec_hash = _compute_chain_hash(
                prev_hash=prev_hash,
                stream_epoch=epoch,
                stream_seq=next_seq,
                journal_hash=j_hash,
                payload_digest=payload_digest,
                effect_bundle_digest=eff_digest,
            )
            scrubbed["stream_epoch"] = epoch
            scrubbed["stream_seq"] = next_seq
            scrubbed["prev_hash"] = prev_hash
            scrubbed["record_hash"] = rec_hash
            if eff_digest:
                scrubbed["effect_bundle_digest"] = eff_digest
            now_ns = time.time_ns()
            conn.execute(
                """
                INSERT INTO telemetry_outbox(
                    stream_seq, stream_epoch, prev_hash, record_hash, journal_hash,
                    effect_bundle_digest, enrolled_effect_ambiguous, claims_verified_outcome,
                    signal_kind, payload_json, created_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_seq,
                    epoch,
                    prev_hash,
                    rec_hash,
                    j_hash,
                    eff_digest,
                    1 if enrolled_effect_ambiguous else 0,
                    1 if claims_verified_outcome else 0,
                    str(signal_kind),
                    json.dumps(scrubbed, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                    now_ns,
                ),
            )
            conn.execute("COMMIT")
            return {
                "queued": True,
                "dropped": False,
                "stream_epoch": epoch,
                "stream_seq": next_seq,
                "record_hash": rec_hash,
                "dropped_total": dropped_total,
                "verdict": verdict,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception as rb_exc:
                logging.getLogger(__name__).debug("telemetry schema rollback skipped: %s", rb_exc)
            raise
        finally:
            conn.close()

    def enqueue_decision(
        self,
        entry: Dict[str, Any],
        *,
        journal_hash: Optional[str] = None,
        effect_bundle_digest: str = "",
        enrolled_effect_ambiguous: bool = False,
        claims_verified_outcome: bool = False,
    ) -> Dict[str, Any]:
        """Append a DLP-scrubbed decision record into the monotonic attestation outbox."""
        return self._enqueue_record(
            entry=entry,
            signal_kind="decision",
            journal_hash=journal_hash,
            effect_bundle_digest=effect_bundle_digest,
            enrolled_effect_ambiguous=enrolled_effect_ambiguous,
            claims_verified_outcome=claims_verified_outcome,
        )

    def enqueue_effect_bundle(
        self,
        bundle: Dict[str, Any],
        *,
        disposition: str = "",
    ) -> Dict[str, Any]:
        """Append an `effect-bundle/3` or `effect-dag-bundle/1` event into the outbox."""
        disp = str(disposition or bundle.get("disposition") or "").strip().upper()
        ambiguous = disp in ("IN_DOUBT_FENCED", "PARKED_AMBIGUOUS", "ISOLATED_VIOLATION", "FROZEN_AMBIGUITY")
        res_block = bundle.get("result") if isinstance(bundle.get("result"), dict) else {}
        claims = res_block.get("claims") if isinstance(res_block.get("claims"), dict) else (
            bundle.get("claims") if isinstance(bundle.get("claims"), dict) else {}
        )
        id_block = bundle.get("identity") if isinstance(bundle.get("identity"), dict) else {}
        subj_block = bundle.get("subject") if isinstance(bundle.get("subject"), dict) else {}
        int_block = bundle.get("integrity") if isinstance(bundle.get("integrity"), dict) else {}
        eff_digest = str(
            bundle.get("artifact_digest")
            or bundle.get("bundle_digest")
            or int_block.get("artifact_digest")
            or ""
        )
        slot_id = str(
            id_block.get("slot_id")
            or subj_block.get("slot_id")
            or bundle.get("session_id")
            or bundle.get("slot_id")
            or "effect-service"
        )
        pw_verdict = _extract_claim_status(claims.get("physical_transition_observed"))
        entry = {
            "tool": str(bundle.get("tool_name") or bundle.get("schema") or "effect_bundle"),
            "decision": "allow" if disp == "COMMITTED_VERIFIED" else ("deny" if "VIOLATION" in disp else "escalate"),
            "reason_code": f"effect_{disp.lower() or 'event'}",
            "host": "effect_service",
            "layer": "effect_finality",
            "session_id": slot_id,
            "effect_bundle_digest": eff_digest,
            "effect_disposition": disp,
            "physical_witness_verdict": pw_verdict,
            "timestamp": float(time.time()),
            "latency_ms": 0.0,
        }
        return self._enqueue_record(
            entry=entry,
            signal_kind="effect_bundle",
            journal_hash=eff_digest,
            effect_bundle_digest=eff_digest,
            enrolled_effect_ambiguous=ambiguous,
            claims_verified_outcome=(disp == "COMMITTED_VERIFIED"),
        )

    def status(self) -> Dict[str, Any]:
        conn = self._connect()
        try:
            epoch = str(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'stream_epoch'").fetchone()[0])
            dropped = int(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'dropped_total'").fetchone()[0])
            rej_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'rejected_total'").fetchone()
            rejected_total = int(rej_row[0]) if rej_row else 0
            floor_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'compacted_floor_seq'").fetchone()
            compacted_floor_seq = int(floor_row[0]) if floor_row else 0
            open_until = float(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'open_until_ts'").fetchone()[0])
            last_row = conn.execute(
                "SELECT stream_seq, record_hash FROM telemetry_outbox ORDER BY stream_seq DESC LIMIT 1"
            ).fetchone()
            pending = int(
                conn.execute(
                    "SELECT COUNT(*) FROM telemetry_outbox WHERE exported_at_ns IS NULL AND dead_letter_at_ns IS NULL"
                ).fetchone()[0]
            )
            dead_letter = int(
                conn.execute(
                    "SELECT COUNT(*) FROM telemetry_outbox WHERE dead_letter_at_ns IS NOT NULL"
                ).fetchone()[0]
            )
            exported = int(
                conn.execute("SELECT COUNT(*) FROM telemetry_outbox WHERE exported_at_ns IS NOT NULL").fetchone()[0]
            )
            return {
                "schema": TELEMETRY_ATTESTATION_SCHEMA,
                "db_path": str(self.db_path),
                "stream_epoch": epoch,
                "max_seq": int(last_row["stream_seq"]) if last_row else compacted_floor_seq,
                "tip_hash": str(last_row["record_hash"]) if last_row else GENESIS_HASH,
                "pending_count": pending,
                "dead_letter_count": dead_letter,
                "exported_count": exported,
                "dropped_total": dropped,
                "rejected_total": rejected_total,
                "compacted_floor_seq": compacted_floor_seq,
                "circuit_open": time.time() < open_until,
                "circuit_open_until_ts": open_until,
            }
        finally:
            conn.close()

    def load_entries(self, *, only_pending: bool = False, limit: int = 1000) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            sql = "SELECT payload_json FROM telemetry_outbox"
            if only_pending:
                sql += " WHERE exported_at_ns IS NULL"
            sql += " ORDER BY stream_seq ASC LIMIT ?"
            rows = conn.execute(sql, (max(1, int(limit)),)).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                try:
                    parsed = json.loads(str(r["payload_json"]))
                    if isinstance(parsed, dict):
                        out.append(parsed)
                except Exception as dec_exc:
                    logging.getLogger(__name__).debug("telemetry outbox json decode failed: %s", dec_exc)
                    continue
            return out
        finally:
            conn.close()

    def flush_to_clawmetry(
        self,
        *,
        endpoint: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 1.5,
        max_batch: int = 64,
        ignore_circuit: bool = False,
        service_name: str = "aetheris-microbrains",
    ) -> Dict[str, Any]:
        """Flush pending outbox entries to ClawMetry `/v1/traces` and `/v1/logs` with 503 circuit breaker."""
        conn = self._connect()
        try:
            open_until = float(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'open_until_ts'").fetchone()[0])
            if not ignore_circuit and time.time() < open_until:
                return {"ok": False, "skipped": True, "reason": "circuit_open", "open_until_ts": open_until}
            claim_now_ns = time.time_ns()
            lease_ttl_ns = int(max(5.0, float(timeout) * 4.0) * 1_000_000_000)
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT stream_seq, payload_json FROM telemetry_outbox "
                "WHERE exported_at_ns IS NULL AND dead_letter_at_ns IS NULL AND flush_lease_until_ns <= ? "
                "ORDER BY stream_seq ASC LIMIT ?",
                (claim_now_ns, max(1, int(max_batch))),
            ).fetchall()
            if not rows:
                conn.execute("COMMIT")
                return {"ok": True, "flushed_count": 0, "traces": None, "logs": None}
            entries: List[Dict[str, Any]] = []
            seqs: List[int] = []
            for r in rows:
                seqs.append(int(r["stream_seq"]))
                entries.append(json.loads(str(r["payload_json"])))
            conn.executemany(
                "UPDATE telemetry_outbox SET flush_lease_until_ns = ? WHERE stream_seq = ?",
                [(claim_now_ns + lease_ttl_ns, s) for s in seqs],
            )
            conn.execute("COMMIT")

            disc = discover_clawmetry_endpoint(explicit=endpoint)
            ep = disc["endpoint"]
            hdrs = headers if headers is not None else build_clawmetry_headers(runtime=service_name)
            t_res = push_otlp_http(entries, endpoint=ep, headers=hdrs, timeout=timeout, service_name=service_name)
            if not t_res.get("ok") and t_res.get("status") == 503:
                l_res: Dict[str, Any] = {"ok": False, "skipped": True, "reason": "traces_503_backoff"}
            else:
                l_res = push_otlp_logs_http(entries, endpoint=ep, headers=hdrs, timeout=timeout, service_name=service_name)
            rejected_t = _extract_rejected_count(t_res)
            rejected_l = _extract_rejected_count(l_res)
            rejected_batch = rejected_t + rejected_l
            partial_rejected = rejected_batch > 0
            perm_400 = (t_res.get("status") == 400) or (l_res.get("status") == 400)
            ok = bool(t_res.get("ok") and l_res.get("ok") and not partial_rejected)
            now_ns = time.time_ns()

            conn.execute("BEGIN IMMEDIATE")
            if ok:
                conn.executemany(
                    "UPDATE telemetry_outbox SET exported_at_ns = ?, flush_lease_until_ns = 0, "
                    "attempts = attempts + 1, last_error = NULL "
                    "WHERE stream_seq = ? AND exported_at_ns IS NULL",
                    [(now_ns, s) for s in seqs],
                )
                conn.execute("INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('open_until_ts', '0')")
            elif partial_rejected or perm_400:
                rej_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'rejected_total'").fetchone()
                inc_rej = rejected_batch if partial_rejected else len(seqs)
                new_rej = (int(rej_row[0]) if rej_row else 0) + inc_rej
                conn.execute(
                    "INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('rejected_total', ?)",
                    (str(new_rej),),
                )
                err = (
                    f"otlp_partial_rejected:traces={rejected_t},logs={rejected_l}"
                    if partial_rejected
                    else "otlp_http_400_dead_letter"
                )
                conn.executemany(
                    "UPDATE telemetry_outbox SET dead_letter_at_ns = ?, flush_lease_until_ns = 0, "
                    "attempts = attempts + 1, last_error = ? "
                    "WHERE stream_seq = ? AND exported_at_ns IS NULL",
                    [(now_ns, err, s) for s in seqs],
                )
            else:
                retry_s = max(
                    float(t_res.get("retry_after_s") or 0.0),
                    float(l_res.get("retry_after_s") or 0.0),
                    5.0,
                )
                err = str(t_res.get("error") or l_res.get("error") or "export_failed")[:240]
                conn.executemany(
                    "UPDATE telemetry_outbox SET flush_lease_until_ns = 0, attempts = attempts + 1, last_error = ? "
                    "WHERE stream_seq = ?",
                    [(err, s) for s in seqs],
                )
                conn.execute(
                    "INSERT OR REPLACE INTO telemetry_meta(key, value) VALUES ('open_until_ts', ?)",
                    (str(time.time() + retry_s),),
                )
            conn.execute("COMMIT")
            result: Dict[str, Any] = {
                "ok": ok,
                "endpoint": ep,
                "flushed_count": len(seqs) if ok else 0,
                "attempted_count": len(seqs),
                "traces": t_res,
                "logs": l_res,
            }
            if partial_rejected:
                result["partial_rejected"] = True
                result["rejected_count"] = rejected_batch
            return result
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception as rb_exc:
                logging.getLogger(__name__).debug("telemetry schema rollback skipped: %s", rb_exc)
            raise
        finally:
            conn.close()

    def emit_checkpoint(self, *, signing_seed32: Optional[bytes] = None) -> Dict[str, Any]:
        """Emit an optionally Ed25519-signed `telemetry-checkpoint/1` over the current tip."""
        st = self.status()
        checkpoint_body = {
            "schema": TELEMETRY_CHECKPOINT_SCHEMA,
            "stream_epoch": st["stream_epoch"],
            "max_seq": st["max_seq"],
            "tip_hash": st["tip_hash"],
            "dropped_total": st["dropped_total"],
            "created_ns": time.time_ns(),
        }
        pub_hex: Optional[str] = None
        sig_hex: Optional[str] = None
        if signing_seed32 is not None:
            seed = bytes(signing_seed32)
            pub = ed25519_public_key_from_seed(seed)
            sig = ed25519_sign(seed, canonical_json_bytes(checkpoint_body))
            pub_hex = pub.hex()
            sig_hex = sig.hex()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO telemetry_checkpoints(
                    stream_epoch, max_seq, tip_hash, dropped_total, pubkey_hex, sig_hex, created_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_body["stream_epoch"],
                    checkpoint_body["max_seq"],
                    checkpoint_body["tip_hash"],
                    checkpoint_body["dropped_total"],
                    pub_hex,
                    sig_hex,
                    checkpoint_body["created_ns"],
                ),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()
        out = dict(checkpoint_body)
        if pub_hex and sig_hex:
            out["pubkey_hex"] = pub_hex
            out["sig_hex"] = sig_hex
        return out

    def verify_stream_offline(
        self,
        *,
        expected_pubkey_hex: Optional[str] = None,
        use_native: bool = True,
    ) -> Dict[str, Any]:
        """Airgap-verify monotonic sequence gap-freeness, hash chain, drops, and Ed25519 checkpoint."""
        conn = self._connect()
        try:
            epoch = str(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'stream_epoch'").fetchone()[0])
            dropped = int(conn.execute("SELECT value FROM telemetry_meta WHERE key = 'dropped_total'").fetchone()[0])
            floor_seq_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'compacted_floor_seq'").fetchone()
            floor_hash_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'compacted_floor_hash'").fetchone()
            compacted_floor_seq = int(floor_seq_row[0]) if floor_seq_row else 0
            compacted_floor_hash = str(floor_hash_row[0]) if floor_hash_row else GENESIS_HASH
            rows = conn.execute(
                "SELECT * FROM telemetry_outbox ORDER BY stream_seq ASC"
            ).fetchall()
            prev_hash = compacted_floor_hash
            expected_seq = compacted_floor_seq + 1
            for r in rows:
                obs_seq = int(r["stream_seq"])
                stored_prev = str(r["prev_hash"])
                stored_hash = str(r["record_hash"])
                j_hash = str(r["journal_hash"])
                eff_digest = str(r["effect_bundle_digest"])
                payload_obj = json.loads(str(r["payload_json"]))
                base_payload = _canonical_base_payload(payload_obj)
                payload_digest = _sha256_hex(canonical_json_bytes(base_payload))
                recomputed = _compute_chain_hash(
                    prev_hash=prev_hash,
                    stream_epoch=epoch,
                    stream_seq=obs_seq,
                    journal_hash=j_hash,
                    payload_digest=payload_digest,
                    effect_bundle_digest=eff_digest,
                )
                prev_ok = (stored_prev == prev_hash) and (stored_hash == recomputed)
                verdict, _complete, integrity_ok, flags = eval_telemetry_stream_continuity_py(
                    expected_seq=expected_seq,
                    observed_seq=obs_seq,
                    prev_hash_matches=prev_ok,
                    journal_hash_present=bool(j_hash.strip()),
                    dropped_total=dropped,
                    enrolled_effect_ambiguous=bool(r["enrolled_effect_ambiguous"]),
                    claims_verified_outcome=bool(r["claims_verified_outcome"]),
                    use_native=use_native,
                )
                if not integrity_ok:
                    return {
                        "ok": False,
                        "attested_complete": False,
                        "verdict": verdict,
                        "flags": flags,
                        "failed_at_seq": obs_seq,
                        "expected_seq": expected_seq,
                        "dropped_total": dropped,
                    }
                prev_hash = stored_hash
                expected_seq += 1

            cp_row = conn.execute(
                "SELECT * FROM telemetry_checkpoints ORDER BY checkpoint_id DESC LIMIT 1"
            ).fetchone()
            checkpoint_verified: Optional[bool] = None
            if cp_row is not None and cp_row["sig_hex"] and cp_row["pubkey_hex"]:
                cp_body = {
                    "schema": TELEMETRY_CHECKPOINT_SCHEMA,
                    "stream_epoch": str(cp_row["stream_epoch"]),
                    "max_seq": int(cp_row["max_seq"]),
                    "tip_hash": str(cp_row["tip_hash"]),
                    "dropped_total": int(cp_row["dropped_total"]),
                    "created_ns": int(cp_row["created_ns"]),
                }
                pub_hex = str(expected_pubkey_hex or cp_row["pubkey_hex"])
                try:
                    sig_ok = ed25519_verify(
                        bytes.fromhex(pub_hex),
                        canonical_json_bytes(cp_body),
                        bytes.fromhex(str(cp_row["sig_hex"])),
                    )
                except Exception:
                    sig_ok = False
                checkpoint_verified = bool(
                    sig_ok
                    and cp_body["max_seq"] == (expected_seq - 1)
                    and cp_body["tip_hash"] == prev_hash
                    and cp_body["dropped_total"] == dropped
                )
                if not checkpoint_verified:
                    return {
                        "ok": False,
                        "attested_complete": False,
                        "local_integrity_verified": True,
                        "local_completeness_verified": bool(dropped == 0),
                        "delivery_complete": False,
                        "receiver_verified": False,
                        "checkpoint_authenticated": False,
                        "verdict": 2,
                        "reason": "checkpoint_signature_or_tip_mismatch",
                        "checkpoint_verified": False,
                        "checked_count": len(rows),
                    }
            pending_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM telemetry_outbox WHERE exported_at_ns IS NULL AND dead_letter_at_ns IS NULL"
                ).fetchone()[0]
            )
            dead_letter_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM telemetry_outbox WHERE dead_letter_at_ns IS NOT NULL"
                ).fetchone()[0]
            )
            exported_count = int(
                conn.execute("SELECT COUNT(*) FROM telemetry_outbox WHERE exported_at_ns IS NOT NULL").fetchone()[0]
            )
            rej_row = conn.execute("SELECT value FROM telemetry_meta WHERE key = 'rejected_total'").fetchone()
            rejected_total = int(rej_row[0]) if rej_row else 0
            local_complete = dropped == 0
            delivery_complete = bool(dropped == 0 and pending_count == 0 and dead_letter_count == 0)
            receiver_verified = bool(
                delivery_complete and rejected_total == 0 and (exported_count > 0 or compacted_floor_seq > 0)
            )
            attested_complete = local_complete
            return {
                "ok": True,
                "attested_complete": attested_complete,
                "local_integrity_verified": True,
                "local_completeness_verified": local_complete,
                "delivery_complete": delivery_complete,
                "receiver_verified": receiver_verified,
                "checkpoint_authenticated": bool(checkpoint_verified is True),
                "verdict": 0 if attested_complete else 5,
                "stream_epoch": epoch,
                "checked_count": len(rows),
                "compacted_floor_seq": compacted_floor_seq,
                "pending_count": pending_count,
                "dead_letter_count": dead_letter_count,
                "exported_count": exported_count,
                "rejected_total": rejected_total,
                "tip_hash": prev_hash,
                "dropped_total": dropped,
                "checkpoint_verified": checkpoint_verified,
            }
        finally:
            conn.close()


def emit_if_enabled(
    entry: Dict[str, Any],
    *,
    state_dir: Optional[Path | str] = None,
    effect_bundle_digest: str = "",
) -> Optional[Dict[str, Any]]:
    """Fail-open helper called from live hooks/daemons; zero overhead when disabled."""
    try:
        cfg = load_clawmetry_config(state_dir)
        if not cfg.get("enabled") and os.getenv("AETHERIS_CLAWMETRY_ENABLED") != "1":
            return None
        outbox = ClawMetryTelemetryOutbox(state_dir=state_dir)
        return outbox.enqueue_decision(entry, effect_bundle_digest=effect_bundle_digest)
    except Exception as exc:
        logging.getLogger(__name__).debug("clawmetry emit_if_enabled skipped: %s", exc)
        return None


def emit_effect_bundle_if_enabled(
    bundle: Dict[str, Any],
    *,
    disposition: str = "",
    state_dir: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Fail-open helper forwarding published `effect-bundle/3` proofs when ClawMetry is enabled."""
    try:
        cfg = load_clawmetry_config(state_dir)
        if not cfg.get("enabled") and os.getenv("AETHERIS_CLAWMETRY_ENABLED") != "1":
            return None
        outbox = ClawMetryTelemetryOutbox(state_dir=state_dir)
        return outbox.enqueue_effect_bundle(bundle, disposition=disposition)
    except Exception as exc:
        logging.getLogger(__name__).debug("clawmetry emit_effect_bundle_if_enabled skipped: %s", exc)
        return None


class ClawMetryFlushWorker:
    """Background daemon thread periodically flushing `ClawMetryTelemetryOutbox`."""

    def __init__(
        self,
        *,
        state_dir: Optional[Path | str] = None,
        endpoint: Optional[str] = None,
        interval_s: float = 5.0,
        max_batch: int = 64,
    ) -> None:
        self.state_dir = state_dir
        self.endpoint = endpoint
        self.interval_s = max(0.05, float(interval_s))
        self.max_batch = max(1, int(max_batch))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def flush_now(self) -> Dict[str, Any]:
        cfg = load_clawmetry_config(self.state_dir)
        if not cfg.get("enabled") and os.getenv("AETHERIS_CLAWMETRY_ENABLED") != "1":
            return {"ok": True, "skipped": True, "reason": "disabled", "flushed_count": 0}
        ep = self.endpoint or cfg.get("endpoint")
        outbox = ClawMetryTelemetryOutbox(state_dir=self.state_dir)
        return outbox.flush_to_clawmetry(endpoint=ep, max_batch=self.max_batch)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.flush_now()
            except Exception as exc:
                logging.getLogger(__name__).debug("clawmetry background flush error: %s", exc)
            self._stop.wait(self.interval_s)

    def start(self) -> "ClawMetryFlushWorker":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="aetheris-clawmetry-flush", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=float(timeout))


def maybe_start_clawmetry_flusher(
    *,
    state_dir: Optional[Path | str] = None,
    endpoint: Optional[str] = None,
    interval_s: float = 5.0,
) -> Optional[ClawMetryFlushWorker]:
    """Start `ClawMetryFlushWorker` only when ClawMetry streaming is enabled."""
    try:
        cfg = load_clawmetry_config(state_dir)
        if not cfg.get("enabled") and os.getenv("AETHERIS_CLAWMETRY_ENABLED") != "1":
            return None
        return ClawMetryFlushWorker(state_dir=state_dir, endpoint=endpoint, interval_s=interval_s).start()
    except Exception as exc:
        logging.getLogger(__name__).debug("clawmetry flusher startup skipped: %s", exc)
        return None


def journal_entry_to_ocsf_finding(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Map one decision journal entry to an OCSF 1.8.0 Detection Finding (`class_uid: 2004`)."""
    dec = str(entry.get("decision") or "unknown").strip().lower()
    if dec == "deny":
        sev_id, sev_name = 4, "High"
    elif dec in ("escalate", "ask"):
        sev_id, sev_name = 3, "Medium"
    else:
        sev_id, sev_name = 1, "Informational"
    ts_ms = int(float(entry.get("timestamp") or time.time()) * 1000)
    tool = _redact_obj(str(entry.get("tool") or "unknown"))
    reason = _redact_obj(str(entry.get("reason_code") or "none"))
    uid_src = f"{entry.get('input_sha256', '')}:{ts_ms}:{tool}:{reason}"
    return {
        "class_uid": OCSF_DETECTION_FINDING_CLASS_UID,
        "class_name": "Detection Finding",
        "category_uid": 2,
        "category_name": "Findings",
        "activity_id": 1,
        "activity_name": "Create",
        "type_uid": OCSF_DETECTION_FINDING_CLASS_UID * 100 + 1,
        "type_name": "Detection Finding: Create",
        "severity_id": sev_id,
        "severity": sev_name,
        "status_id": 1,
        "status": "New",
        "time": ts_ms,
        "metadata": {
            "version": OCSF_VERSION,
            "uid": _sha256_hex(uid_src.encode("utf-8"))[:24],
            "product": {
                "name": "Aetheris Microbrains",
                "vendor_name": "Aetheris",
                "version": _package_version(),
            },
        },
        "finding_info": {
            "title": f"Aetheris {dec}: {tool}",
            "desc": _redact_obj(str(entry.get("label") or f"decision={dec} reason={reason}")),
        },
        "unmapped": _redact_obj(
            {
                "host": str(entry.get("host") or "unknown"),
                "layer": str(entry.get("layer") or "unknown"),
                "reason_code": reason,
                "session_id": str(entry.get("session_id") or ""),
                "effect_bundle_digest": str(entry.get("effect_bundle_digest") or ""),
                "stream_seq": entry.get("stream_seq"),
            }
        ),
    }


def export_ocsf_jsonl(entries: Sequence[Dict[str, Any]], output_path: Path | str) -> Dict[str, Any]:
    """Write DLP-scrubbed OCSF 1.8.0 JSONL compatible with `clawmetry.ocsf_bridge.parse_ocsf_jsonl`."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            finding = journal_entry_to_ocsf_finding(entry)
            lines.append(json.dumps(finding, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {"written": True, "path": str(target), "finding_count": len(lines), "ocsf_version": OCSF_VERSION}


def export_clawmetry_evidence_pack_v1(
    session_meta: Dict[str, Any],
    entries: Iterable[Dict[str, Any]],
    output_dir: Path | str,
    *,
    hmac_key: Optional[bytes] = None,
    ed25519_seed32: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Build a `clawmetry-evidence-pack/v1` directory with optional Ed25519 detached receipt."""
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    identity = _redact_obj(
        {
            "session_id": session_meta.get("session_id") or "aetheris-session",
            "runtime": session_meta.get("runtime") or "aetheris-microbrains",
            "node_id": session_meta.get("node_id") or "local",
            "started_at": session_meta.get("started_at")
            or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "ended_at": session_meta.get("ended_at"),
        }
    )
    raw_entries: List[Dict[str, Any]] = [{"kind": "session", "event_id": "session-1", "payload": identity}]
    for idx, item in enumerate(entries, 1):
        if not isinstance(item, dict):
            continue
        payload = _redact_obj(dict(item))
        if len(canonical_json_bytes(payload)) > MAX_PACK_ENTRY_BYTES:
            payload = {
                "truncated": True,
                "sha256": _sha256_hex(canonical_json_bytes(payload)),
                "event_type": payload.get("tool") or payload.get("event_type"),
            }
        raw_entries.append({"kind": "event", "event_id": f"aetheris-{idx}", "payload": payload})

    records: List[Dict[str, Any]] = []
    prev_hash = GENESIS_HASH
    for seq, ent in enumerate(raw_entries, 1):
        rec = {
            "seq": seq,
            "event_id": ent["event_id"],
            "kind": ent["kind"],
            "payload": ent["payload"],
            "prev_hash": prev_hash,
        }
        rec["hash"] = _sha256_hex(canonical_json_bytes(rec))
        prev_hash = rec["hash"]
        records.append(rec)

    projected = []
    for rec in records:
        body = {k: v for k, v in rec.items() if k not in ("seq", "prev_hash", "hash")}
        projected.append(
            {
                "event_id": rec["event_id"],
                "seq": rec["seq"],
                "hash": rec["hash"],
                "content_sha256": _sha256_hex(canonical_json_bytes(body)),
            }
        )

    manifest = {
        "format": CLAWMETRY_MANIFEST_FORMAT,
        "pack_format": CLAWMETRY_PACK_FORMAT,
        "source": "records",
        "record_count": len(records),
        "tip_hash": prev_hash,
        "records": projected,
    }
    key_bytes = bytes(hmac_key) if hmac_key is not None else secrets.token_bytes(32)
    bundle_body = canonical_json_bytes({"manifest": manifest, "records": records})
    mac_hex = hmac.new(key_bytes, bundle_body, hashlib.sha256).hexdigest()

    bundle: Dict[str, Any] = {
        "format": CLAWMETRY_PACK_FORMAT,
        "manifest": manifest,
        "records": records,
        "signature": {"algorithm": "HMAC-SHA256", "value": mac_hex},
    }
    if ed25519_seed32 is not None:
        seed = bytes(ed25519_seed32)
        pub = ed25519_public_key_from_seed(seed)
        sig = ed25519_sign(seed, bundle_body)
        bundle["ed25519_receipt"] = {
            "algorithm": "Ed25519",
            "pubkey_hex": pub.hex(),
            "signature_hex": sig.hex(),
        }

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "dir": str(out),
        "record_count": len(records),
        "tip_hash": prev_hash,
        "ed25519_signed": ed25519_seed32 is not None,
        "manifest_sha256": _sha256_hex((out / "manifest.json").read_bytes()),
    }


def verify_clawmetry_evidence_pack_v1(
    pack_dir: Path | str,
    *,
    hmac_key: Optional[bytes] = None,
    expected_pubkey_hex: Optional[str] = None,
) -> Dict[str, Any]:
    """Offline verify `clawmetry-evidence-pack/v1` hash chain, HMAC, and Ed25519 receipt."""
    out = Path(pack_dir).expanduser()
    bundle_path = out / "bundle.json"
    if not bundle_path.is_file():
        return {"ok": False, "error": "missing_bundle_json"}
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    manifest = bundle.get("manifest")
    records = bundle.get("records")
    if not isinstance(manifest, dict) or not isinstance(records, list):
        return {"ok": False, "error": "malformed_bundle"}

    prev_hash = GENESIS_HASH
    for idx, rec in enumerate(records, 1):
        if int(rec.get("seq") or 0) != idx or str(rec.get("prev_hash") or "") != prev_hash:
            return {"ok": False, "error": "chain_break", "seq": idx}
        body = {k: v for k, v in rec.items() if k != "hash"}
        recomputed = _sha256_hex(canonical_json_bytes(body))
        if str(rec.get("hash") or "") != recomputed:
            return {"ok": False, "error": "record_hash_mismatch", "seq": idx}
        prev_hash = recomputed

    if str(manifest.get("tip_hash") or "") != prev_hash:
        return {"ok": False, "error": "manifest_tip_mismatch"}

    bundle_body = canonical_json_bytes({"manifest": manifest, "records": records})
    if hmac_key is not None:
        expected_mac = hmac.new(bytes(hmac_key), bundle_body, hashlib.sha256).hexdigest()
        got_mac = str((bundle.get("signature") or {}).get("value") or "")
        if not hmac.compare_digest(expected_mac, got_mac):
            return {"ok": False, "error": "hmac_mismatch"}

    ed_ok: Optional[bool] = None
    ed_receipt = bundle.get("ed25519_receipt")
    if isinstance(ed_receipt, dict) and ed_receipt.get("signature_hex"):
        pub_hex = str(expected_pubkey_hex or ed_receipt.get("pubkey_hex") or "")
        try:
            ed_ok = ed25519_verify(
                bytes.fromhex(pub_hex),
                bundle_body,
                bytes.fromhex(str(ed_receipt["signature_hex"])),
            )
        except Exception:
            ed_ok = False
        if not ed_ok:
            return {"ok": False, "error": "ed25519_signature_invalid"}

    return {
        "ok": True,
        "record_count": len(records),
        "tip_hash": prev_hash,
        "ed25519_verified": ed_ok,
    }


def export_atif_v2_to_otlp_spans(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Export ATIF v2.0 (`trajectories` or `events`) records into OTLP GenAI `resourceSpans`."""
    from .atif_attestation import OTEL_TRACE_NAMESPACE
    from .atif_v2_engine import consolidate_atif_events

    recs = list(records)
    if recs and recs[0].get("type") == "meta" and (recs[0].get("meta") or {}).get("document_type") == "events":
        recs = consolidate_atif_events(recs)

    spans: List[Dict[str, Any]] = []
    for rec in recs:
        rt = rec.get("type")
        if rt == "trajectory":
            tid = str(rec.get("trajectory_id") or "")
            sid = str(rec.get("session_id") or "")
            tmeta = rec.get("trajectory") or {}
            trace_ctx = ((tmeta.get("extensions") or {}).get(OTEL_TRACE_NAMESPACE)) or {}
            trace_id = str(trace_ctx.get("trace_id") or hashlib.sha256(tid.encode("utf-8")).hexdigest()[:32])
            span_id = str(trace_ctx.get("span_id") or hashlib.sha256(f"traj:{tid}".encode("utf-8")).hexdigest()[:16])
            attrs = [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "invoke_agent"}},
                {"key": "gen_ai.conversation.id", "value": {"stringValue": sid}},
                {"key": "aetheris.atif.trajectory_id", "value": {"stringValue": tid}},
            ]
            if tmeta.get("parent_trajectory_id"):
                attrs.append({"key": "aetheris.atif.parent_trajectory_id", "value": {"stringValue": str(tmeta["parent_trajectory_id"])}})
            spans.append({"traceId": trace_id, "spanId": span_id, "name": f"invoke_agent {tid}", "kind": 1, "attributes": attrs})
        elif rt == "step":
            tid = str(rec.get("trajectory_id") or "")
            sid = str(rec.get("session_id") or "")
            st = rec.get("step") or {}
            step_id = int(st.get("step_id") or 0)
            trace_ctx = ((st.get("extensions") or {}).get(OTEL_TRACE_NAMESPACE)) or {}
            trace_id = str(trace_ctx.get("trace_id") or hashlib.sha256(tid.encode("utf-8")).hexdigest()[:32])
            step_span_id = str(trace_ctx.get("span_id") or hashlib.sha256(f"step:{tid}:{step_id}".encode("utf-8")).hexdigest()[:16])
            s_attrs: List[Dict[str, Any]] = [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                {"key": "gen_ai.conversation.id", "value": {"stringValue": sid}},
                {"key": "aetheris.atif.trajectory_id", "value": {"stringValue": tid}},
                {"key": "aetheris.atif.step_id", "value": {"intValue": str(step_id)}},
            ]
            m = st.get("metrics")
            if isinstance(m, Mapping):
                if m.get("input_tokens") is not None:
                    s_attrs.append({"key": "gen_ai.usage.input_tokens", "value": {"intValue": str(int(m["input_tokens"]))}})
                if m.get("output_tokens") is not None:
                    s_attrs.append({"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(int(m["output_tokens"]))}})
            spans.append({"traceId": trace_id, "spanId": step_span_id, "name": f"step {step_id}", "kind": 3, "attributes": s_attrs})
            for act in st.get("actions") or []:
                if not isinstance(act, Mapping):
                    continue
                aid = str(act.get("action_id") or "")
                atrace = ((act.get("extensions") or {}).get(OTEL_TRACE_NAMESPACE)) or {}
                a_span = str(atrace.get("span_id") or hashlib.sha256(f"act:{tid}:{step_id}:{aid}".encode("utf-8")).hexdigest()[:16])
                a_attrs: List[Dict[str, Any]] = [
                    {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                    {"key": "gen_ai.tool.name", "value": {"stringValue": str(act.get("name") or "")}},
                    {"key": "gen_ai.tool.call.id", "value": {"stringValue": aid}},
                    {"key": "aetheris.atif.trajectory_id", "value": {"stringValue": tid}},
                    {"key": "aetheris.atif.step_id", "value": {"intValue": str(step_id)}},
                ]
                if act.get("is_error"):
                    a_attrs.append({"key": "error.type", "value": {"stringValue": "action_error"}})
                spans.append({"traceId": trace_id, "spanId": a_span, "parentSpanId": step_span_id, "name": f"execute_tool {act.get('name', '')}", "kind": 3, "attributes": a_attrs})

    return {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "aetheris-microbrains"}}]},
                "scopeSpans": [{"scope": {"name": "aetheris.atif_v2"}, "spans": spans}],
            }
        ]
    }


def synthesize_atif_v2_from_otlp_spans(otlp_payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Reconstruct ATIF v2.0 `trajectories` records from OTLP GenAI `resourceSpans`."""
    from .atif_attestation import attach_otel_trace_extension
    from .atif_v2_engine import ATIF_SCHEMA_VERSION, AtifEventStreamWriter, consolidate_atif_events, iter_atif_records
    import io as _io

    buf = _io.BytesIO()
    writer = AtifEventStreamWriter(buf)
    ev_idx = 0
    seen_trajs: set[str] = set()
    for rs in otlp_payload.get("resourceSpans") or []:
        for ss in rs.get("scopeSpans") or []:
            for sp in ss.get("spans") or []:
                attrs = {
                    str(a.get("key")): (
                        a["value"].get("stringValue")
                        if "stringValue" in (a.get("value") or {})
                        else int(a["value"].get("intValue", 0))
                    )
                    for a in (sp.get("attributes") or [])
                    if isinstance(a, Mapping)
                }
                op = str(attrs.get("gen_ai.operation.name") or "")
                tid = str(attrs.get("aetheris.atif.trajectory_id") or sp.get("traceId") or "otel-traj")
                sid = str(attrs.get("gen_ai.conversation.id") or "otel-session")
                trace_id = str(sp.get("traceId") or "")
                span_id = str(sp.get("spanId") or "")
                if tid not in seen_trajs:
                    seen_trajs.add(tid)
                    ev_idx += 1
                    tpayload: Dict[str, Any] = {"agent": {"name": "otel-import"}}
                    if attrs.get("aetheris.atif.parent_trajectory_id"):
                        tpayload["parent_trajectory_id"] = str(attrs["aetheris.atif.parent_trajectory_id"])
                    if trace_id and span_id:
                        attach_otel_trace_extension(tpayload, trace_id=trace_id, span_id=span_id)
                    writer.write_event(event_id=f"otel-{ev_idx}", session_id=sid, trajectory_id=tid, payload_kind="trajectory", payload=tpayload)
                if op == "chat":
                    ev_idx += 1
                    step_payload: Dict[str, Any] = {"source": "agent", "content": []}
                    if "gen_ai.usage.input_tokens" in attrs or "gen_ai.usage.output_tokens" in attrs:
                        step_payload["metrics"] = {
                            "input_tokens": int(attrs.get("gen_ai.usage.input_tokens") or 0),
                            "output_tokens": int(attrs.get("gen_ai.usage.output_tokens") or 0),
                        }
                    if trace_id and span_id:
                        attach_otel_trace_extension(step_payload, trace_id=trace_id, span_id=span_id)
                    writer.write_event(event_id=f"otel-{ev_idx}", session_id=sid, trajectory_id=tid, payload_kind="step", response_id=f"span_{span_id}", payload=step_payload)
                elif op == "execute_tool":
                    ev_idx += 1
                    aid = str(attrs.get("gen_ai.tool.call.id") or f"call_{ev_idx}")
                    act_payload: Dict[str, Any] = {
                        "action_id": aid,
                        "type": "tool",
                        "name": str(attrs.get("gen_ai.tool.name") or "tool"),
                        "is_error": "error.type" in attrs,
                    }
                    if trace_id and span_id:
                        attach_otel_trace_extension(act_payload, trace_id=trace_id, span_id=span_id)
                    writer.write_event(event_id=f"otel-{ev_idx}", session_id=sid, trajectory_id=tid, payload_kind="action", payload=act_payload)
    writer.close()
    parsed = list(iter_atif_records(buf.getvalue()))
    if not parsed:
        return [{"type": "meta", "meta": {"schema_version": ATIF_SCHEMA_VERSION, "document_type": "trajectories"}}]
    return consolidate_atif_events(parsed)
