"""Organic Session-to-Recall Episode Compiler (pure stdlib, zero third-party deps).

Tracks failure tickets and subsequent edits inside a coding session under
``.aetheris/session_ledger/<session_id>.jsonl``. When a recognized validation
command later passes (``exit_code == 0``), compiles a self-contained SHA-256
hash-chained Black Box micro-episode under ``.aetheris/episodes/<episode_id>/``.

All organic episodes carry ``evidence_tier="organic_local_validation"`` and
``authority=False`` so they are immediately queryable for advisory recall and
incident scanning without inflating Sealed Trial or model-promotion evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .atomic import atomic_replace
from .secrets import redact_secrets

EVIDENCE_TIER_ORGANIC = "organic_local_validation"


def _safe_id(raw: str, *, fallback: str = "default") -> str:
    cleaned = "".join(ch for ch in str(raw or "") if ch.isalnum() or ch in ("-", "_", "."))[:80]
    return cleaned or fallback


def _ledger_path(workspace_root: Path | str, session_id: str) -> Path:
    sid = _safe_id(session_id)
    return Path(workspace_root).resolve() / ".aetheris" / "session_ledger" / f"{sid}.jsonl"


def _append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        atomic_replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _canonical_event_hash(prev_hash: str, event: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(event), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    h = hashlib.sha256()
    h.update(prev_hash.encode("utf-8"))
    h.update(b"\n")
    h.update(payload.encode("utf-8"))
    return h.hexdigest()


def record_session_failure(
    workspace_root: Path | str,
    session_id: str,
    failure_info: Mapping[str, Any],
    *,
    timestamp_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Append a secret-redacted failure ticket to the session ledger."""
    ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    ticket = {
        "kind": "failure",
        "ts_ms": ts,
        "signature": str(failure_info.get("signature") or "unknown:runtime_error"),
        "category": str(failure_info.get("category") or "runtime_error"),
        "domain": str(failure_info.get("domain") or "other"),
        "tool": str(failure_info.get("tool") or ""),
        "summary": redact_secrets(str(failure_info.get("summary") or ""))[:240],
    }
    _append_jsonl(_ledger_path(workspace_root, session_id), ticket)
    return ticket


def record_session_edit(
    workspace_root: Path | str,
    session_id: str,
    file_path: str,
    *,
    tool_name: str = "Edit",
    timestamp_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Record a workspace-relative edited path in the session ledger."""
    ws = Path(workspace_root).resolve()
    raw_p = Path(str(file_path or ""))
    try:
        resolved = (raw_p if raw_p.is_absolute() else (ws / raw_p)).resolve()
        rel = resolved.relative_to(ws).as_posix()
    except (OSError, ValueError):
        rel = str(file_path or "").replace("\\", "/")
    ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    entry = {
        "kind": "edit",
        "ts_ms": ts,
        "tool": str(tool_name or "Edit"),
        "path": rel,
    }
    _append_jsonl(_ledger_path(workspace_root, session_id), entry)
    return entry


def load_session_ledger(workspace_root: Path | str, session_id: str) -> List[Dict[str, Any]]:
    return _read_jsonl(_ledger_path(workspace_root, session_id))


def compile_organic_episode_on_validation_pass(
    workspace_root: Path | str,
    session_id: str,
    validation_cmd: str,
    *,
    exit_code: int = 0,
    timestamp_ms: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Compile open session failures + edits into a hash-chained micro-episode on validation pass."""
    if int(exit_code) != 0:
        return None
    from .lifecycle_engine import is_validation_command

    cmd_text = str(validation_cmd or "").strip()
    if not is_validation_command(cmd_text):
        return None

    lpath = _ledger_path(workspace_root, session_id)
    rows = _read_jsonl(lpath)
    failures = [r for r in rows if r.get("kind") == "failure"]
    if not failures:
        return None
    edits = [r for r in rows if r.get("kind") == "edit"]
    edited_paths = sorted({str(e.get("path") or "") for e in edits if e.get("path")})

    ws = Path(workspace_root).resolve()
    ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    ep_id = f"organic_{_safe_id(session_id)}_{ts}_{uuid.uuid4().hex[:6]}"
    ep_dir = ws / ".aetheris" / "episodes" / ep_id
    ep_dir.mkdir(parents=True, exist_ok=True)

    raw_events: List[Dict[str, Any]] = [
        {
            "seq": 0,
            "type": "RUN_START",
            "ts_ms": ts,
            "episode_id": ep_id,
            "session_id": _safe_id(session_id),
            "evidence_tier": EVIDENCE_TIER_ORGANIC,
            "authority": False,
        }
    ]
    seq = 1
    for fail in failures:
        raw_events.append(
            {
                "seq": seq,
                "type": "FAILURE",
                "ts_ms": int(fail.get("ts_ms") or ts),
                "signature": fail.get("signature"),
                "category": fail.get("category"),
                "domain": fail.get("domain"),
                "tool": fail.get("tool"),
                "summary": redact_secrets(str(fail.get("summary") or ""))[:240],
            }
        )
        seq += 1
    if edited_paths:
        raw_events.append(
            {
                "seq": seq,
                "type": "REPAIR_ACTION",
                "ts_ms": ts,
                "edited_paths": edited_paths,
                "edit_count": len(edits),
            }
        )
        seq += 1
    raw_events.append(
        {
            "seq": seq,
            "type": "EVAL_RESULT",
            "ts_ms": ts,
            "command": redact_secrets(cmd_text)[:240],
            "exit_code": 0,
            "status": "pass",
        }
    )
    seq += 1
    raw_events.append(
        {
            "seq": seq,
            "type": "RUN_END",
            "ts_ms": ts,
            "status": "repaired",
            "evidence_tier": EVIDENCE_TIER_ORGANIC,
            "authority": False,
        }
    )

    prev_hash = "0" * 64
    chained_lines: List[str] = []
    for ev in raw_events:
        ev_body = dict(ev)
        ev_body["prev_hash"] = prev_hash
        ev_hash = _canonical_event_hash(prev_hash, ev_body)
        ev_body["hash"] = ev_hash
        prev_hash = ev_hash
        chained_lines.append(json.dumps(ev_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False))

    events_path = ep_dir / "events.jsonl"
    _write_atomic_text(events_path, "\n".join(chained_lines) + "\n")

    meta = {
        "schema": "aetheris-organic-episode/v1",
        "episode_id": ep_id,
        "session_id": _safe_id(session_id),
        "evidence_tier": EVIDENCE_TIER_ORGANIC,
        "authority": False,
        "verified_confirmation": False,
        "failure_count": len(failures),
        "signatures": sorted({str(f.get("signature") or "") for f in failures if f.get("signature")}),
        "edited_paths": edited_paths,
        "validation_command": redact_secrets(cmd_text)[:240],
        "head_hash": prev_hash,
        "event_count": len(raw_events),
        "created_ts_ms": ts,
        "events_path": str(events_path),
    }
    _write_atomic_text(ep_dir / "meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")

    # Clear resolved ledger entries so subsequent passes do not duplicate the episode.
    try:
        lpath.unlink()
    except OSError:
        pass

    # Self-index verified organic episode directly into `.aetheris/recall/recall.db` (zero Pydantic).
    try:
        from ..recall.store import index_organic_episode

        idx_stats = index_organic_episode(ws, ep_dir, auto_approve=True)
        meta["recall_indexed"] = bool(idx_stats.get("indexed") or idx_stats.get("deduplicated"))
        meta["recall_item_ids"] = list(idx_stats.get("item_ids") or ())
        _write_atomic_text(ep_dir / "meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
    except Exception:
        meta["recall_indexed"] = False
        meta["recall_item_ids"] = []
    return meta


def verify_organic_episode_chain(episode_dir: Path | str) -> Dict[str, Any]:
    """Verify the SHA-256 hash chain and non-authoritative tier marker of an organic episode."""
    events_path = Path(episode_dir) / "events.jsonl"
    if not events_path.is_file():
        return {"ok": False, "reason": "missing_events_jsonl"}
    prev_hash = "0" * 64
    count = 0
    authority = True
    tier = ""
    for raw in events_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        ev = json.loads(raw)
        recorded = str(ev.pop("hash", ""))
        if str(ev.get("prev_hash", "")) != prev_hash:
            return {"ok": False, "reason": "prev_hash_mismatch", "seq": count}
        expected = _canonical_event_hash(prev_hash, ev)
        if recorded != expected:
            return {"ok": False, "reason": "hash_mismatch", "seq": count}
        if count == 0:
            authority = bool(ev.get("authority", True))
            tier = str(ev.get("evidence_tier") or "")
        prev_hash = recorded
        count += 1
    return {
        "ok": count >= 2,
        "event_count": count,
        "head_hash": prev_hash,
        "evidence_tier": tier,
        "authority": authority,
    }


def list_organic_episodes(workspace_root: Path | str) -> List[Dict[str, Any]]:
    """Return all organic episode metadata records in chronological order."""
    ep_root = Path(workspace_root).resolve() / ".aetheris" / "episodes"
    if not ep_root.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for child in sorted(ep_root.iterdir()):
        mp = child / "meta.json"
        if mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    out.append(data)
            except (OSError, ValueError):
                continue
    return out


__all__ = [
    "EVIDENCE_TIER_ORGANIC",
    "compile_organic_episode_on_validation_pass",
    "list_organic_episodes",
    "load_session_ledger",
    "record_session_edit",
    "record_session_failure",
    "verify_organic_episode_chain",
]
