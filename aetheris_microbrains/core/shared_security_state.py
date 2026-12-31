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

    _TABLES = frozenset({"channel_capacity", "dns_pins", "capability_decay"})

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
