"""Pure-stdlib cross-subprocess SQLite-WAL security state & bind/exception hardening (`v0.52.0`).

Provides:
  1. ``SharedSecurityStateStore``: Cross-subprocess SQLite-WAL persistence (``0600`` perms,
     bounded ``4096``-row TTL/LRU eviction) for multi-turn covert channel capacity
     (``KillChainChannelCapacityCorrelator``), DNS-rebinding pins/quarantines, and
     capability-decay counters. Falls back cleanly to in-memory dicts if the state
     directory is read-only.
  2. ``validate_server_bind_and_auth_lockdown``: Pure-stdlib bind-host &
     ``AETHERIS_ALLOW_UNAUTHENTICATED`` validator (zero ``PyYAML``/``FastAPI`` deps).
  3. ``record_security_exception_telemetry``: Structured forensic telemetry for
     security-gate exception paths so failures never vanish silently.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, Mapping, Optional

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_MAX_ROWS_PER_TABLE = 4096
_DEFAULT_TTL_S = 900.0
STRICT_PERSISTENCE_PROFILES: frozenset[str] = frozenset(
    {"strict", "prod", "embodied", "production", "safety_critical"}
)
_EXCEPTION_TELEMETRY_LOCK = threading.Lock()
_RECENT_SECURITY_EXCEPTIONS: list[Dict[str, Any]] = []


def _validate_ident(name: str, *, allowed: frozenset[str]) -> str:
    s = str(name or "").strip()
    if not _IDENT_RE.fullmatch(s) or s not in allowed:
        raise ValueError(f"invalid_sqlite_identifier:{name!r}")
    return s


def record_security_exception_telemetry(
    component: str,
    operation: str,
    exc: BaseException,
    *,
    fail_closed: bool = True,
) -> Dict[str, Any]:
    """Record a structured security-gate exception event (bounded ring in RAM)."""
    entry = {
        "ts": round(time.time(), 6),
        "component": str(component),
        "operation": str(operation),
        "exc_type": type(exc).__name__,
        "fail_closed": bool(fail_closed),
    }
    with _EXCEPTION_TELEMETRY_LOCK:
        _RECENT_SECURITY_EXCEPTIONS.append(entry)
        if len(_RECENT_SECURITY_EXCEPTIONS) > 256:
            del _RECENT_SECURITY_EXCEPTIONS[:-256]
    return entry


def get_recent_security_exception_telemetry() -> list[Dict[str, Any]]:
    with _EXCEPTION_TELEMETRY_LOCK:
        return list(_RECENT_SECURITY_EXCEPTIONS)


def validate_server_bind_and_auth_lockdown(
    host: str,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Pure-stdlib validation of server bind host and ``AETHERIS_ALLOW_UNAUTHENTICATED``."""
    source_env = os.environ if env is None else env
    h = str(host or "").strip()
    is_loopback = False
    if h.lower() == "localhost":
        is_loopback = True
    else:
        try:
            is_loopback = ipaddress.ip_address(h.strip("[]")).is_loopback
        except ValueError:
            is_loopback = False

    allow_unauth = str(source_env.get("AETHERIS_ALLOW_UNAUTHENTICATED", "")).strip() == "1"
    if allow_unauth and not is_loopback:
        return (
            f"Refusing to bind {h!r} with AETHERIS_ALLOW_UNAUTHENTICATED=1: "
            "unauthenticated mode is strictly forbidden on non-loopback addresses."
        )
    if is_loopback:
        return None
    token = str(source_env.get("AETHERIS_SERVER_TOKEN", "")).strip()
    if not token:
        return (
            f"Refusing to bind non-loopback address {h!r} without AETHERIS_SERVER_TOKEN. "
            "Set AETHERIS_SERVER_TOKEN or bind to 127.0.0.1 / ::1."
        )
    return None


def _resolve_default_state_dir() -> Path:
    raw = str(os.environ.get("AETHERIS_STATE_DIR", "")).strip()
    if raw:
        return Path(raw)
    return Path.home() / ".aetheris" / "state"


class SharedSecurityStateStore:
    """Thread- and multi-process-safe SQLite-WAL store for cross-turn security state."""

    _TABLES = frozenset(
        {
            "channel_capacity",
            "dns_pins",
            "capability_decay",
            "in_doubt_mutations",
            "session_field_excursions",
        }
    )

    def __init__(
        self,
        state_dir: Optional[Path | str] = None,
        *,
        max_rows: int = _MAX_ROWS_PER_TABLE,
        require_persistence: bool = False,
        profile: Optional[str] = None,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else _resolve_default_state_dir()
        self.db_path = self.state_dir / "shared_security_state.sqlite3"
        self.max_rows = max(64, int(max_rows))
        prof = str(profile or "").strip().lower()
        self.profile = prof or "dev"
        self.require_persistence = bool(require_persistence or prof in STRICT_PERSISTENCE_PROFILES)
        self._lock = threading.Lock()
        self._mem_channel: Dict[str, Dict[str, Any]] = {}
        self._mem_dns: Dict[str, Dict[str, Any]] = {}
        self._mem_decay: Dict[str, Dict[str, Any]] = {}
        self._mem_in_doubt: Dict[str, Dict[str, Any]] = {}
        self._mem_excursions: Dict[str, list[Dict[str, Any]]] = {}
        self._sqlite_ok = False
        self._init_db()

    def is_persistent_ready(self) -> bool:
        """Return True iff the backing SQLite-WAL store initialized cleanly."""
        return bool(self._sqlite_ok)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=2.5, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=2500")
        return conn

    def _init_db(self) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS channel_capacity ("
                    "session_id TEXT PRIMARY KEY, "
                    "bits_milli INTEGER NOT NULL, "
                    "strikes INTEGER NOT NULL, "
                    "window_start_s REAL NOT NULL, "
                    "updated_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS dns_pins ("
                    "cache_key TEXT PRIMARY KEY, "
                    "ips_json TEXT NOT NULL, "
                    "quarantine_reason TEXT NOT NULL, "
                    "expires_at REAL NOT NULL, "
                    "updated_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS capability_decay ("
                    "scope_key TEXT PRIMARY KEY, "
                    "uses INTEGER NOT NULL, "
                    "expires_at REAL NOT NULL, "
                    "updated_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS in_doubt_mutations ("
                    "scope_key TEXT PRIMARY KEY, "
                    "target_entity TEXT NOT NULL, "
                    "tool_name TEXT NOT NULL, "
                    "intent_sha256 TEXT NOT NULL, "
                    "idempotency_sha256 TEXT NOT NULL, "
                    "state TEXT NOT NULL, "
                    "evidence_ref TEXT NOT NULL, "
                    "latched_at REAL NOT NULL, "
                    "expires_at REAL NOT NULL, "
                    "updated_at REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS session_field_excursions ("
                    "session_key TEXT PRIMARY KEY, "
                    "events_json TEXT NOT NULL, "
                    "violation_count INTEGER NOT NULL, "
                    "updated_at REAL NOT NULL)"
                )
            finally:
                conn.close()
            with contextlib.suppress(OSError):
                os.chmod(self.db_path, 0o600)
            self._sqlite_ok = True
        except Exception as exc:
            record_security_exception_telemetry(
                "shared_security_state",
                "init_db",
                exc,
                fail_closed=self.require_persistence,
            )
            self._sqlite_ok = False

    def _prune_table_unlocked(
        self,
        conn: sqlite3.Connection,
        table: str,
        *,
        now_s: Optional[float] = None,
        window_s: float = _DEFAULT_TTL_S,
    ) -> None:
        """Two-tier quarantine-preserving eviction (`F5` / `v0.53.0`).

        1. Purge expired rows first.
        2. If cardinality still exceeds ``max_rows``, evict unprotected/clean rows
           (``quarantine_reason = ''`` on ``dns_pins``, ``strikes = 0`` on
           ``channel_capacity``) ordered by ``updated_at ASC`` before touching
           active quarantines or non-zero-strike counters.
        """
        tbl = _validate_ident(table, allowed=self._TABLES)
        now = float(time.time() if now_s is None else now_s)
        if tbl == "dns_pins":
            conn.execute("DELETE FROM dns_pins WHERE expires_at <= ?", (now,))
        elif tbl == "capability_decay":
            conn.execute("DELETE FROM capability_decay WHERE expires_at <= ?", (now,))
        elif tbl == "channel_capacity":
            cutoff = now - max(1.0, float(window_s))
            conn.execute("DELETE FROM channel_capacity WHERE window_start_s < ?", (cutoff,))
        elif tbl == "in_doubt_mutations":
            conn.execute(
                "DELETE FROM in_doubt_mutations WHERE state != 'IN_DOUBT' AND expires_at <= ?",
                (now,),
            )

        row = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
        count = int(row[0]) if row else 0
        if count <= self.max_rows:
            return
        excess = count - self.max_rows
        if tbl == "dns_pins":
            conn.execute(
                "DELETE FROM dns_pins WHERE rowid IN ("
                "SELECT rowid FROM dns_pins "
                "ORDER BY CASE WHEN quarantine_reason = '' THEN 0 ELSE 1 END ASC, "
                "updated_at ASC LIMIT ?)",
                (excess,),
            )
        elif tbl == "channel_capacity":
            conn.execute(
                "DELETE FROM channel_capacity WHERE rowid IN ("
                "SELECT rowid FROM channel_capacity "
                "ORDER BY CASE WHEN strikes = 0 THEN 0 ELSE 1 END ASC, "
                "strikes ASC, updated_at ASC LIMIT ?)",
                (excess,),
            )
        elif tbl == "in_doubt_mutations":
            # Never evict active unresolved IN_DOUBT entries; only delete resolved rows.
            conn.execute(
                "DELETE FROM in_doubt_mutations WHERE rowid IN ("
                "SELECT rowid FROM in_doubt_mutations "
                "WHERE state != 'IN_DOUBT' "
                "ORDER BY updated_at ASC LIMIT ?)",
                (excess,),
            )
        elif tbl == "session_field_excursions":
            conn.execute(
                "DELETE FROM session_field_excursions WHERE rowid IN ("
                "SELECT rowid FROM session_field_excursions "
                "ORDER BY CASE WHEN violation_count = 0 THEN 0 ELSE 1 END ASC, "
                "updated_at ASC LIMIT ?)",
                (excess,),
            )
        else:
            conn.execute(
                f"DELETE FROM {tbl} WHERE rowid IN ("
                f"SELECT rowid FROM {tbl} ORDER BY updated_at ASC LIMIT ?)",
                (excess,),
            )

    def step_persistent_channel_capacity(
        self,
        session_id: str,
        *,
        added_bits_milli: int,
        max_bits_milli: int = 256_000,
        window_s: float = _DEFAULT_TTL_S,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically accumulate covert-channel bits across subprocesses and enforce ceiling."""
        sid = str(session_id or "default")
        now = float(time.time() if now_s is None else now_s)
        delta = max(0, int(added_bits_milli))

        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    record_security_exception_telemetry(
                        "shared_security_state",
                        "step_channel_capacity_unavailable",
                        RuntimeError("shared_security_state_persistence_unavailable"),
                        fail_closed=True,
                    )
                    return {
                        "allow": False,
                        "bits_milli": max_bits_milli + 1,
                        "max_bits_milli": max_bits_milli,
                        "strikes": 1,
                        "persisted": False,
                        "fail_closed": True,
                        "reason": "shared_security_state_persistence_unavailable",
                    }
                rec = self._mem_channel.get(sid)
                if rec is None or (now - rec["window_start_s"]) > window_s:
                    rec = {"bits_milli": 0, "strikes": 0, "window_start_s": now}
                rec["bits_milli"] += delta
                if rec["bits_milli"] > max_bits_milli:
                    rec["strikes"] += 1
                self._mem_channel[sid] = rec
                return {
                    "allow": rec["bits_milli"] <= max_bits_milli,
                    "bits_milli": rec["bits_milli"],
                    "max_bits_milli": max_bits_milli,
                    "strikes": rec["strikes"],
                    "persisted": False,
                }

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT bits_milli, strikes, window_start_s FROM channel_capacity WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if row is None or (now - float(row[2])) > window_s:
                    bits_milli, strikes, w_start = 0, 0, now
                else:
                    bits_milli, strikes, w_start = int(row[0]), int(row[1]), float(row[2])
                bits_milli += delta
                if bits_milli > max_bits_milli:
                    strikes += 1
                conn.execute(
                    "INSERT INTO channel_capacity(session_id, bits_milli, strikes, window_start_s, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET "
                    "bits_milli=excluded.bits_milli, strikes=excluded.strikes, "
                    "window_start_s=excluded.window_start_s, updated_at=excluded.updated_at",
                    (sid, bits_milli, strikes, w_start, now),
                )
                self._prune_table_unlocked(conn, "channel_capacity", now_s=now, window_s=window_s)
                conn.execute("COMMIT")
                return {
                    "allow": bits_milli <= max_bits_milli,
                    "bits_milli": bits_milli,
                    "max_bits_milli": max_bits_milli,
                    "strikes": strikes,
                    "persisted": True,
                }
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry("shared_security_state", "step_channel_capacity", exc, fail_closed=True)
                return {
                    "allow": False,
                    "bits_milli": max_bits_milli + 1,
                    "max_bits_milli": max_bits_milli,
                    "strikes": 1,
                    "persisted": False,
                    "error": type(exc).__name__,
                }
            finally:
                conn.close()

    def record_dns_pin(
        self,
        cache_key: str,
        ips: list[str],
        *,
        quarantine_reason: str = "",
        ttl_s: float = 60.0,
        now_s: Optional[float] = None,
    ) -> None:
        now = float(time.time() if now_s is None else now_s)
        exp = now + max(1.0, float(ttl_s))
        payload = json.dumps(list(ips), ensure_ascii=True)
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    record_security_exception_telemetry(
                        "shared_security_state",
                        "record_dns_pin_unavailable",
                        RuntimeError("shared_security_state_persistence_unavailable"),
                        fail_closed=True,
                    )
                    return
                self._mem_dns[cache_key] = {"ips": list(ips), "quarantine_reason": quarantine_reason, "expires_at": exp}
                return
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT INTO dns_pins(cache_key, ips_json, quarantine_reason, expires_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(cache_key) DO UPDATE SET "
                    "ips_json=excluded.ips_json, quarantine_reason=excluded.quarantine_reason, "
                    "expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                    (cache_key, payload, quarantine_reason, exp, now),
                )
                self._prune_table_unlocked(conn, "dns_pins", now_s=now)
                conn.execute("COMMIT")
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry("shared_security_state", "record_dns_pin", exc, fail_closed=False)
            finally:
                conn.close()

    def get_dns_pin(self, cache_key: str, *, now_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now = float(time.time() if now_s is None else now_s)
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    record_security_exception_telemetry(
                        "shared_security_state",
                        "get_dns_pin_unavailable",
                        RuntimeError("shared_security_state_persistence_unavailable"),
                        fail_closed=True,
                    )
                    return {
                        "ips": [],
                        "quarantine_reason": "shared_security_state_persistence_unavailable",
                        "expires_at": now + 60.0,
                        "fail_closed": True,
                    }
                rec = self._mem_dns.get(cache_key)
                if rec and float(rec["expires_at"]) > now:
                    return dict(rec)
                return None
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT ips_json, quarantine_reason, expires_at FROM dns_pins WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if row is None or float(row[2]) <= now:
                    return None
                return {
                    "ips": json.loads(row[0]),
                    "quarantine_reason": str(row[1]),
                    "expires_at": float(row[2]),
                }
            except Exception as exc:
                record_security_exception_telemetry("shared_security_state", "get_dns_pin", exc, fail_closed=False)
                return None
            finally:
                conn.close()

    def step_persistent_capability_decay(
        self,
        scope_key: str,
        *,
        max_uses: Optional[int] = None,
        ttl_s: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically track decaying capability usage & TTL across subprocesses."""
        key = str(scope_key or "default")
        now = float(time.time() if now_s is None else now_s)
        exp_default = now + float(ttl_s) if ttl_s is not None else (now + _DEFAULT_TTL_S)
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    record_security_exception_telemetry(
                        "shared_security_state",
                        "step_capability_decay_unavailable",
                        RuntimeError("shared_security_state_persistence_unavailable"),
                        fail_closed=True,
                    )
                    return {
                        "allow": False,
                        "uses": 0,
                        "persisted": False,
                        "fail_closed": True,
                        "reason": "shared_security_state_persistence_unavailable",
                    }
                rec = self._mem_decay.get(key)
                if rec is None or (ttl_s is not None and float(rec["expires_at"]) <= now):
                    rec = {"uses": 0, "expires_at": exp_default}
                if float(rec["expires_at"]) <= now:
                    return {"allow": False, "uses": int(rec["uses"]), "expired": True, "persisted": False}
                if max_uses is not None and int(rec["uses"]) >= int(max_uses):
                    return {"allow": False, "uses": int(rec["uses"]), "exhausted": True, "persisted": False}
                rec["uses"] = int(rec["uses"]) + 1
                self._mem_decay[key] = rec
                return {"allow": True, "uses": int(rec["uses"]), "persisted": False}

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT uses, expires_at FROM capability_decay WHERE scope_key = ?",
                    (key,),
                ).fetchone()
                if row is None or float(row[1]) <= now:
                    uses = 0
                    exp_at = exp_default
                else:
                    uses = int(row[0])
                    exp_at = float(row[1])
                if max_uses is not None and uses >= int(max_uses):
                    conn.execute("COMMIT")
                    return {"allow": False, "uses": uses, "exhausted": True, "persisted": True}
                uses += 1
                conn.execute(
                    "INSERT INTO capability_decay(scope_key, uses, expires_at, updated_at) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(scope_key) DO UPDATE SET "
                    "uses=excluded.uses, expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                    (key, uses, exp_at, now),
                )
                self._prune_table_unlocked(conn, "capability_decay", now_s=now)
                conn.execute("COMMIT")
                return {"allow": True, "uses": uses, "expires_at": exp_at, "persisted": True}
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry("shared_security_state", "step_capability_decay", exc, fail_closed=True)
                return {"allow": False, "uses": 0, "persisted": False, "error": type(exc).__name__}
            finally:
                conn.close()

    def latch_in_doubt_mutation(
        self,
        scope_key: str,
        *,
        target_entity: str,
        tool_name: str,
        intent_sha256: str,
        idempotency_sha256: str = "",
        ttl_s: float = _DEFAULT_TTL_S,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Durably latch an ambiguous-outcome mutating call into `IN_DOUBT` state."""
        skey = str(scope_key or "").strip()
        if not skey:
            raise ValueError("scope_key must be non-empty")
        now = float(time.time() if now_s is None else now_s)
        exp_at = now + max(1.0, float(ttl_s))
        rec = {
            "scope_key": skey,
            "target_entity": str(target_entity or ""),
            "tool_name": str(tool_name or ""),
            "intent_sha256": str(intent_sha256 or ""),
            "idempotency_sha256": str(idempotency_sha256 or ""),
            "state": "IN_DOUBT",
            "evidence_ref": "",
            "latched_at": now,
            "expires_at": exp_at,
            "updated_at": now,
        }
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {**rec, "ok": False, "persisted": False, "fail_closed": True}
                if skey not in self._mem_in_doubt:
                    active_mem = sum(1 for r in self._mem_in_doubt.values() if r.get("state") == "IN_DOUBT")
                    if active_mem >= self.max_rows:
                        return {
                            **rec,
                            "ok": False,
                            "persisted": False,
                            "fail_closed": True,
                            "capacity_exhausted": True,
                            "reason_code": "in_doubt_store_capacity_exhausted_fail_closed",
                        }
                self._mem_in_doubt[skey] = rec
                return {**rec, "ok": True, "persisted": False}
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._prune_table_unlocked(conn, "in_doubt_mutations", now_s=now)
                existing_row = conn.execute(
                    "SELECT state FROM in_doubt_mutations WHERE scope_key = ?",
                    (skey,),
                ).fetchone()
                is_new_active = existing_row is None or str(existing_row[0]) != "IN_DOUBT"
                if is_new_active:
                    cnt_row = conn.execute(
                        "SELECT COUNT(*) FROM in_doubt_mutations WHERE state = 'IN_DOUBT'"
                    ).fetchone()
                    active_cnt = int(cnt_row[0]) if cnt_row else 0
                    if active_cnt >= self.max_rows:
                        conn.execute("ROLLBACK")
                        return {
                            **rec,
                            "ok": False,
                            "persisted": False,
                            "fail_closed": True,
                            "capacity_exhausted": True,
                            "reason_code": "in_doubt_store_capacity_exhausted_fail_closed",
                        }
                conn.execute(
                    "INSERT INTO in_doubt_mutations("
                    "scope_key, target_entity, tool_name, intent_sha256, idempotency_sha256, "
                    "state, evidence_ref, latched_at, expires_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(scope_key) DO UPDATE SET "
                    "target_entity=excluded.target_entity, tool_name=excluded.tool_name, "
                    "intent_sha256=excluded.intent_sha256, idempotency_sha256=excluded.idempotency_sha256, "
                    "state='IN_DOUBT', evidence_ref='', latched_at=excluded.latched_at, "
                    "expires_at=excluded.expires_at, updated_at=excluded.updated_at",
                    (
                        skey,
                        rec["target_entity"],
                        rec["tool_name"],
                        rec["intent_sha256"],
                        rec["idempotency_sha256"],
                        "IN_DOUBT",
                        "",
                        now,
                        exp_at,
                        now,
                    ),
                )
                self._prune_table_unlocked(conn, "in_doubt_mutations", now_s=now)
                conn.execute("COMMIT")
                return {**rec, "ok": True, "persisted": True}
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry(
                    "shared_security_state", "latch_in_doubt_mutation", exc, fail_closed=True
                )
                return {**rec, "ok": False, "persisted": False, "error": type(exc).__name__}
            finally:
                conn.close()

    def get_in_doubt_mutation(self, scope_key: str) -> Optional[Dict[str, Any]]:
        skey = str(scope_key or "").strip()
        if not skey:
            return None
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {"scope_key": skey, "state": "PERSISTENCE_UNAVAILABLE", "fail_closed": True}
                rec = self._mem_in_doubt.get(skey)
                return dict(rec) if rec is not None else None
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT scope_key, target_entity, tool_name, intent_sha256, idempotency_sha256, "
                    "state, evidence_ref, latched_at, expires_at, updated_at "
                    "FROM in_doubt_mutations WHERE scope_key = ?",
                    (skey,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "scope_key": str(row[0]),
                    "target_entity": str(row[1]),
                    "tool_name": str(row[2]),
                    "intent_sha256": str(row[3]),
                    "idempotency_sha256": str(row[4]),
                    "state": str(row[5]),
                    "evidence_ref": str(row[6]),
                    "latched_at": float(row[7]),
                    "expires_at": float(row[8]),
                    "updated_at": float(row[9]),
                }
            except Exception as exc:
                record_security_exception_telemetry(
                    "shared_security_state", "get_in_doubt_mutation", exc, fail_closed=True
                )
                return {"scope_key": skey, "state": "PERSISTENCE_UNAVAILABLE", "fail_closed": True}
            finally:
                conn.close()

    def reconcile_in_doubt_via_read_probe(
        self,
        scope_key: str,
        *,
        observed_applied: bool,
        evidence_ref: str = "",
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Transition an `IN_DOUBT` record to `CONFIRMED_APPLIED` or `CONFIRMED_ABSENT`."""
        skey = str(scope_key or "").strip()
        if not skey:
            raise ValueError("scope_key must be non-empty")
        now = float(time.time() if now_s is None else now_s)
        new_state = "CONFIRMED_APPLIED" if observed_applied else "CONFIRMED_ABSENT"
        ev = str(evidence_ref or "")
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {"ok": False, "state": "PERSISTENCE_UNAVAILABLE", "persisted": False, "fail_closed": True}
                rec = self._mem_in_doubt.get(skey)
                if rec is None:
                    return {"ok": True, "scope_key": skey, "state": "CLEAR", "persisted": False}
                rec["state"] = new_state
                rec["evidence_ref"] = ev
                rec["updated_at"] = now
                return {**rec, "ok": True, "persisted": False}
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "UPDATE in_doubt_mutations SET state = ?, evidence_ref = ?, updated_at = ? "
                    "WHERE scope_key = ?",
                    (new_state, ev, now, skey),
                )
                conn.execute("COMMIT")
                return {
                    "ok": True,
                    "scope_key": skey,
                    "state": new_state if cur.rowcount > 0 else "CLEAR",
                    "evidence_ref": ev,
                    "persisted": True,
                }
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry(
                    "shared_security_state", "reconcile_in_doubt", exc, fail_closed=True
                )
                return {"ok": False, "state": "PERSISTENCE_UNAVAILABLE", "persisted": False, "error": type(exc).__name__}
            finally:
                conn.close()

    def clear_in_doubt_latch(self, scope_key: str) -> None:
        skey = str(scope_key or "").strip()
        if not skey:
            return
        with self._lock:
            if not self._sqlite_ok:
                self._mem_in_doubt.pop(skey, None)
                return
            conn = self._connect()
            try:
                conn.execute("DELETE FROM in_doubt_mutations WHERE scope_key = ?", (skey,))
            except Exception as exc:
                record_security_exception_telemetry(
                    "shared_security_state", "clear_in_doubt_latch", exc, fail_closed=True
                )
            finally:
                conn.close()

    def evaluate_in_doubt_retry(
        self,
        scope_key: str,
        *,
        intent_sha256: str = "",
        idempotency_sha256: str = "",
        endpoint_idempotent_safe: bool = False,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically evaluate and (when `CONFIRMED_ABSENT`) claim single-consumer retry right."""
        skey = str(scope_key or "").strip()
        if not skey:
            return {"allowed": True, "state": "CLEAR", "reason_code": "finality_clear"}
        now = float(time.time() if now_s is None else now_s)

        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {
                        "allowed": False,
                        "state": "PERSISTENCE_UNAVAILABLE",
                        "reason_code": "in_doubt_persistence_unavailable_fail_closed",
                    }
                rec = self._mem_in_doubt.get(skey)
                if rec is None:
                    return {"allowed": True, "state": "CLEAR", "reason_code": "finality_clear"}
                st = str(rec.get("state") or "CLEAR")
                if st == "CONFIRMED_APPLIED":
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "duplicate_mutation_prevented_already_persisted",
                        "evidence_ref": rec.get("evidence_ref", ""),
                    }
                if st == "RETRY_IN_FLIGHT":
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "retry_already_claimed_in_flight",
                    }
                if st == "CONFIRMED_ABSENT":
                    rec["state"] = "RETRY_IN_FLIGHT"
                    rec["updated_at"] = now
                    return {
                        "allowed": True,
                        "state": st,
                        "reason_code": "reconciled_absent_single_retry_authorized",
                        "retry_consumed_atomically": True,
                    }
                if st == "IN_DOUBT":
                    intent_ok = bool(intent_sha256) and str(rec.get("intent_sha256") or "") == str(intent_sha256)
                    idem_ok = bool(idempotency_sha256) and str(rec.get("idempotency_sha256") or "") == str(idempotency_sha256)
                    if endpoint_idempotent_safe and intent_ok and idem_ok:
                        return {
                            "allowed": True,
                            "state": st,
                            "reason_code": "idempotent_replay_exact_digest_match",
                        }
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "in_doubt_mutation_requires_state_probe_reconciliation",
                        "target_entity": rec.get("target_entity", ""),
                        "last_tool": rec.get("tool_name", ""),
                    }
                return {"allowed": True, "state": st, "reason_code": "finality_clear"}

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT target_entity, tool_name, intent_sha256, idempotency_sha256, state, evidence_ref "
                    "FROM in_doubt_mutations WHERE scope_key = ?",
                    (skey,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return {"allowed": True, "state": "CLEAR", "reason_code": "finality_clear"}
                target_ent, last_tool, rec_intent, rec_idem, st, ev_ref = (
                    str(row[0]),
                    str(row[1]),
                    str(row[2]),
                    str(row[3]),
                    str(row[4]),
                    str(row[5]),
                )
                if st == "CONFIRMED_APPLIED":
                    conn.execute("COMMIT")
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "duplicate_mutation_prevented_already_persisted",
                        "evidence_ref": ev_ref,
                    }
                if st == "RETRY_IN_FLIGHT":
                    conn.execute("COMMIT")
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "retry_already_claimed_in_flight",
                    }
                if st == "CONFIRMED_ABSENT":
                    cur = conn.execute(
                        "UPDATE in_doubt_mutations SET state = 'RETRY_IN_FLIGHT', updated_at = ? "
                        "WHERE scope_key = ? AND state = 'CONFIRMED_ABSENT'",
                        (now, skey),
                    )
                    conn.execute("COMMIT")
                    if cur.rowcount == 1:
                        return {
                            "allowed": True,
                            "state": st,
                            "reason_code": "reconciled_absent_single_retry_authorized",
                            "retry_consumed_atomically": True,
                        }
                    return {
                        "allowed": False,
                        "state": "RETRY_IN_FLIGHT",
                        "reason_code": "retry_already_claimed_in_flight",
                    }
                if st == "IN_DOUBT":
                    intent_ok = bool(intent_sha256) and rec_intent == str(intent_sha256)
                    idem_ok = bool(idempotency_sha256) and rec_idem == str(idempotency_sha256)
                    conn.execute("COMMIT")
                    if endpoint_idempotent_safe and intent_ok and idem_ok:
                        return {
                            "allowed": True,
                            "state": st,
                            "reason_code": "idempotent_replay_exact_digest_match",
                        }
                    return {
                        "allowed": False,
                        "state": st,
                        "reason_code": "in_doubt_mutation_requires_state_probe_reconciliation",
                        "target_entity": target_ent,
                        "last_tool": last_tool,
                    }
                conn.execute("COMMIT")
                return {"allowed": True, "state": st, "reason_code": "finality_clear"}
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry(
                    "shared_security_state", "evaluate_in_doubt_retry", exc, fail_closed=True
                )
                return {
                    "allowed": False,
                    "state": "PERSISTENCE_UNAVAILABLE",
                    "reason_code": "in_doubt_persistence_unavailable_fail_closed",
                }
            finally:
                conn.close()

    def record_session_field_mutation(
        self,
        session_key: str,
        *,
        entity_id: str,
        field_path: str,
        old_val_sha256: str,
        new_val_sha256: str,
        field_authorized: bool,
        ts_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Append a field-mutation event for multi-step `A -> B -> A` excursion detection."""
        skey = str(session_key or "default").strip() or "default"
        now = float(time.time() if ts_s is None else ts_s)
        changed = str(old_val_sha256) != str(new_val_sha256)
        is_violation = bool(changed and not field_authorized)
        ev = {
            "entity_id": str(entity_id or ""),
            "field_path": str(field_path or ""),
            "old_val_sha256": str(old_val_sha256 or ""),
            "new_val_sha256": str(new_val_sha256 or ""),
            "field_authorized": bool(field_authorized),
            "violation": is_violation,
            "ts_s": now,
        }
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {"ok": False, "persisted": False, "fail_closed": True, "violation": is_violation}
                lst = self._mem_excursions.setdefault(skey, [])
                lst.append(ev)
                if len(lst) > 256:
                    del lst[:-256]
                vcount = sum(1 for e in lst if e.get("violation"))
                return {"ok": True, "persisted": False, "violation_count": vcount, "event": ev}
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT events_json, violation_count FROM session_field_excursions WHERE session_key = ?",
                    (skey,),
                ).fetchone()
                events: list[Dict[str, Any]] = json.loads(row[0]) if row else []
                events.append(ev)
                if len(events) > 256:
                    events = events[-256:]
                vcount = sum(1 for e in events if e.get("violation"))
                conn.execute(
                    "INSERT INTO session_field_excursions(session_key, events_json, violation_count, updated_at) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(session_key) DO UPDATE SET "
                    "events_json=excluded.events_json, violation_count=excluded.violation_count, "
                    "updated_at=excluded.updated_at",
                    (skey, json.dumps(events, separators=(",", ":")), vcount, now),
                )
                self._prune_table_unlocked(conn, "session_field_excursions", now_s=now)
                conn.execute("COMMIT")
                return {"ok": True, "persisted": True, "violation_count": vcount, "event": ev}
            except Exception as exc:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                record_security_exception_telemetry(
                    "shared_security_state", "record_session_field_mutation", exc, fail_closed=True
                )
                return {"ok": False, "persisted": False, "error": type(exc).__name__}
            finally:
                conn.close()

    def get_session_excursions(self, session_key: str) -> Dict[str, Any]:
        skey = str(session_key or "default").strip() or "default"
        with self._lock:
            if not self._sqlite_ok:
                if self.require_persistence:
                    return {"ok": False, "events": [], "violation_count": 0, "fail_closed": True}
                events = list(self._mem_excursions.get(skey, ()))
                return {
                    "ok": True,
                    "events": events,
                    "violation_count": sum(1 for e in events if e.get("violation")),
                }
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT events_json, violation_count FROM session_field_excursions WHERE session_key = ?",
                    (skey,),
                ).fetchone()
                if row is None:
                    return {"ok": True, "events": [], "violation_count": 0}
                events = json.loads(row[0])
                return {"ok": True, "events": events, "violation_count": int(row[1])}
            except Exception as exc:
                record_security_exception_telemetry(
                    "shared_security_state", "get_session_excursions", exc, fail_closed=True
                )
                return {"ok": False, "events": [], "violation_count": 0, "fail_closed": True}
            finally:
                conn.close()


_DEFAULT_SHARED_STATE_STORE: Optional[SharedSecurityStateStore] = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_shared_security_state_store(
    *,
    profile: Optional[str] = None,
    require_persistence: Optional[bool] = None,
) -> SharedSecurityStateStore:
    global _DEFAULT_SHARED_STATE_STORE
    with _DEFAULT_STORE_LOCK:
        env_dir = str(os.environ.get("AETHERIS_STATE_DIR", "")).strip()
        eff_profile = str(
            profile if profile is not None else os.environ.get("AETHERIS_PROFILE", "dev")
        ).strip().lower()
        eff_req = (
            bool(require_persistence)
            if require_persistence is not None
            else (eff_profile in STRICT_PERSISTENCE_PROFILES)
        )
        if (
            _DEFAULT_SHARED_STATE_STORE is None
            or (env_dir and str(_DEFAULT_SHARED_STATE_STORE.state_dir) != env_dir)
            or _DEFAULT_SHARED_STATE_STORE.require_persistence != eff_req
        ):
            _DEFAULT_SHARED_STATE_STORE = SharedSecurityStateStore(
                profile=eff_profile,
                require_persistence=eff_req,
            )
        return _DEFAULT_SHARED_STATE_STORE
