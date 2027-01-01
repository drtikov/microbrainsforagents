"""Declarative, restartable RouteCatalog for unattended effect recovery (`v0.57.0`).

Never serializes Python callables, dynamic import paths, or raw credentials.
Persists allowlisted adapter descriptors in `effect_routes_config` inside `delivery.sqlite`
and reopens local SQLite receivers strictly via `?mode=rw` (never creating an empty DB).
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .robot_evidence import Orders

ALLOWED_ADAPTER_KINDS = frozenset({"local_orders_sqlite_v2"})


@dataclass(frozen=True)
class RouteHandle:
    route_id: str
    route_version: int
    adapter_kind: str
    receiver_namespace: str
    receiver_path: Path
    trusted_pubkey_hex: str
    profile_pin: Dict[str, Any]
    profile_pin_digest: str
    allow_auto_retry: bool
    max_sends: int
    max_probes: int
    concurrency_limit: int
    route_suspended: bool
    receiver: Orders


class RouteCatalog:
    """Host-owned declarative route registry surviving arbitrary process restarts."""

    def __init__(self, host: Any) -> None:
        self.host = host

    def register_route(
        self,
        *,
        route_id: str,
        route_version: int = 1,
        adapter_kind: str = "local_orders_sqlite_v2",
        receiver_namespace: str = "orders_v1",
        receiver_relpath: str = "v9-orders.sqlite",
        trusted_pubkey_hex: str,
        profile_pin: Mapping[str, Any],
        profile_pin_digest: str,
        allow_auto_retry: bool = False,
        max_sends: int = 2,
        max_probes: int = 12,
        concurrency_limit: int = 8,
    ) -> Dict[str, Any]:
        kind = str(adapter_kind or "").strip()
        if kind not in ALLOWED_ADAPTER_KINDS:
            raise ValueError(f"unsupported adapter_kind: {kind!r}")
        rel = str(receiver_relpath or "").strip()
        if not rel or ".." in Path(rel).parts or Path(rel).is_absolute():
            raise ValueError(f"receiver_relpath must be a safe relative path, got: {rel!r}")
        pin_json = json.dumps(dict(profile_pin), sort_keys=True, separators=(",", ":"))
        with self.host.registry.transaction(True) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_routes_config'").fetchone():
                raise RuntimeError("effect_routes_config table missing; run EffectCoordinator migration")
            db.execute(
                "INSERT INTO effect_routes_config("
                "route_id, route_version, adapter_kind, receiver_namespace, receiver_relpath, "
                "trusted_pubkey_hex, profile_pin_json, profile_pin_digest, allow_auto_retry, "
                "max_sends, max_probes, concurrency_limit, route_suspended, updated_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,?) "
                "ON CONFLICT(route_id, route_version) DO UPDATE SET "
                "adapter_kind=excluded.adapter_kind, receiver_namespace=excluded.receiver_namespace, "
                "receiver_relpath=excluded.receiver_relpath, trusted_pubkey_hex=excluded.trusted_pubkey_hex, "
                "profile_pin_json=excluded.profile_pin_json, profile_pin_digest=excluded.profile_pin_digest, "
                "allow_auto_retry=excluded.allow_auto_retry, max_sends=excluded.max_sends, "
                "max_probes=excluded.max_probes, concurrency_limit=excluded.concurrency_limit, "
                "updated_at=excluded.updated_at",
                (
                    str(route_id),
                    int(route_version),
                    kind,
                    str(receiver_namespace),
                    rel,
                    str(trusted_pubkey_hex).lower(),
                    pin_json,
                    str(profile_pin_digest),
                    1 if allow_auto_retry else 0,
                    int(max_sends),
                    int(max_probes),
                    int(concurrency_limit),
                    time.time(),
                ),
            )
        return {"ok": True, "route_id": str(route_id), "route_version": int(route_version)}

    def suspend_route(self, route_id: str, route_version: int = 1) -> None:
        with self.host.registry.transaction(True) as db:
            db.execute(
                "UPDATE effect_routes_config SET route_suspended=1, updated_at=? WHERE route_id=? AND route_version=?",
                (time.time(), str(route_id), int(route_version)),
            )

    def get_route_config(self, route_id: str, route_version: int = 1) -> Optional[Dict[str, Any]]:
        with self.host.registry.transaction(False) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_routes_config'").fetchone():
                return None
            row = db.execute(
                "SELECT * FROM effect_routes_config WHERE route_id=? AND route_version=?",
                (str(route_id), int(route_version)),
            ).fetchone()
            return dict(row) if row is not None else None

    def resolve(self, binding: Mapping[str, Any]) -> Optional[RouteHandle]:
        """Resolve an exact declarative route and reopen its receiver strictly via `?mode=rw`."""
        route_id = str(binding.get("route_id") or "")
        route_version = int(binding.get("route_version") or 1)
        cfg = self.get_route_config(route_id, route_version)
        if cfg is None:
            return None
        if str(cfg["adapter_kind"]) not in ALLOWED_ADAPTER_KINDS:
            return None
        if str(cfg["receiver_namespace"]) != str(binding.get("receiver_namespace") or ""):
            return None
        db_path = self.host.root / str(cfg["receiver_relpath"])
        key_path = self.host.root / "v9-orders-receiver.key"
        expected_rid = str(binding.get("receiver_id") or "") or None
        try:
            receiver = Orders.reopen_existing(
                db_path,
                key_path,
                str(cfg["receiver_namespace"]),
                expected_receiver_id=expected_rid,
            )
        except (FileNotFoundError, RuntimeError, sqlite3.Error, OSError):
            return None
        return RouteHandle(
            route_id=route_id,
            route_version=route_version,
            adapter_kind=str(cfg["adapter_kind"]),
            receiver_namespace=str(cfg["receiver_namespace"]),
            receiver_path=db_path,
            trusted_pubkey_hex=str(cfg["trusted_pubkey_hex"]),
            profile_pin=json.loads(cfg["profile_pin_json"]),
            profile_pin_digest=str(cfg["profile_pin_digest"]),
            allow_auto_retry=bool(cfg["allow_auto_retry"]),
            max_sends=int(cfg["max_sends"]),
            max_probes=int(cfg["max_probes"]),
            concurrency_limit=int(cfg["concurrency_limit"]),
            route_suspended=bool(cfg["route_suspended"]),
            receiver=receiver,
        )


__all__ = ["ALLOWED_ADAPTER_KINDS", "RouteCatalog", "RouteHandle"]
