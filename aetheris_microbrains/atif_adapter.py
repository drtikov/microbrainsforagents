"""Zero-Dep Colocated `atif.adapters` Plugin for Aetheris Microbrains (`ATIF-v2.0`).

Conforms structurally (`@runtime_checkable`) to Harbor Framework's ATIF v2.0 `Importer`,
`Exporter`, and `Discoverable` adapter protocols with zero `atif` or `pydantic` imports.
Registered via `[project.entry-points."atif.adapters"]`.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Mapping, Optional

from .core.atif_attestation import build_atif_approval_info
from .core.atif_canonical_replay import infer_or_extract_canonical_action
from .core.atif_v2_engine import (
    ATIF_SCHEMA_VERSION,
    AtifEventStreamWriter,
    consolidate_atif_events,
    iter_atif_records,
)


def _as_json_obj(line: bytes) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(line.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


class AetherisAtifAdapter:
    """Bidirectional zero-dep ATIF v2.0 adapter for Microbrains journals and flight packs."""

    format_id: str = "aetheris-microbrains"
    display_name: str = "Aetheris Microbrains Decision & Flight Journal"
    file_patterns = ("*decision_journal*.jsonl", "*.aetheris-pack.json", "*flight_data_pack*.tar*")

    def detect(self, sample: bytes, *, filename: Optional[str] = None) -> float:
        """Score `[0.0, 1.0]` probability that `sample` is a Microbrains journal or pack."""
        if not sample:
            return 0.0
        try:
            text = sample.decode("utf-8", errors="ignore")
        except Exception:
            return 0.0
        if '"schema_version": "ATIF-' in text or '"schema_version":"ATIF-' in text:
            return 0.0
        fname = (filename or "").lower()
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        if not first_line.startswith("{"):
            return 0.0
        if any(
            marker in text
            for marker in (
                "aetheris-flight-data-pack/v1",
                "clawmetry-evidence-pack/v1",
                "effect-bundle/",
                '"decision":',
                '"decision_journal"',
                '"reason_code":',
            )
        ):
            return 0.95
        if "decision_journal" in fname or "aetheris-pack" in fname:
            return 0.85
        return 0.0

    def import_stream(self, source: BinaryIO, dest: BinaryIO, **options: Any) -> None:
        """Convert Microbrains `decision_journal.jsonl` / pack JSON into ATIF v2.0 NDJSON."""
        raw_lines = [ln for ln in source.read().splitlines() if ln.strip()]
        session_id = str(options.get("session_id") or "aetheris-import-session")
        trajectory_id = str(options.get("trajectory_id") or "aetheris-traj-1")
        emit_events = bool(options.get("emit_events", False))

        event_lines: List[bytes] = []
        import io as _io

        buf = _io.BytesIO()
        writer = AtifEventStreamWriter(buf)
        writer.write_event(
            event_id="ev-0",
            session_id=session_id,
            trajectory_id=trajectory_id,
            payload_kind="trajectory",
            payload={"agent": {"name": "aetheris-microbrains"}},
        )
        ev_idx = 0
        for ln in raw_lines:
            obj = _as_json_obj(ln)
            if obj is None:
                continue
            ev_idx += 1
            if obj.get("format") == "clawmetry-evidence-pack/v1" and isinstance(obj.get("entries"), list):
                items = [x for x in obj["entries"] if isinstance(x, Mapping)]
            else:
                items = [obj]
            for item in items:
                tool_name = str(item.get("tool") or item.get("tool_name") or item.get("action") or "unknown")
                args = item.get("arguments") or item.get("tool_input")
                if not isinstance(args, Mapping):
                    args = {
                        k: item[k]
                        for k in ("command", "CommandLine", "cwd", "path", "file_path", "Path", "url", "method", "query", "content", "text", "channel")
                        if k in item and item[k] is not None
                    }
                act_id = str(item.get("action_id") or f"act_{ev_idx}")
                action_obj: Dict[str, Any] = {
                    "action_id": act_id,
                    "type": "tool",
                    "name": tool_name,
                    "arguments": dict(args),
                    "approval": build_atif_approval_info(item),
                }
                action_obj["canonical"] = infer_or_extract_canonical_action(action_obj)
                if item.get("output") is not None:
                    action_obj["output"] = [{"type": "text", "text": str(item["output"])}]
                if item.get("is_error") or str(item.get("decision") or "").lower() == "deny":
                    action_obj["is_error"] = True
                writer.write_event(
                    event_id=f"ev-{ev_idx}",
                    session_id=session_id,
                    trajectory_id=trajectory_id,
                    payload_kind="step",
                    response_id=f"resp_{ev_idx}",
                    payload={
                        "source": "agent",
                        "content": [{"type": "action", "action_id": act_id}],
                        "actions": [action_obj],
                    },
                )
                ev_idx += 1

        event_lines = buf.getvalue().splitlines(keepends=True)
        if emit_events:
            dest.writelines(event_lines)
        else:
            parsed = list(iter_atif_records(buf.getvalue()))
            consolidated = consolidate_atif_events(parsed)
            for rec in consolidated:
                dest.write((json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))

    def export_stream(self, source: BinaryIO, dest: BinaryIO, **options: Any) -> None:
        """Convert ATIF v2.0 (`events` or `trajectories`) into Microbrains replayable journal JSONL."""
        _ = options
        records = list(iter_atif_records(source))
        if records and records[0].get("type") == "meta" and (records[0].get("meta") or {}).get("document_type") == "events":
            records = consolidate_atif_events(records)
        for rec in records:
            if rec.get("type") != "step":
                continue
            tid = str(rec.get("trajectory_id") or "")
            st = rec.get("step") or {}
            for act in st.get("actions") or []:
                if not isinstance(act, Mapping):
                    continue
                appr = act.get("approval") if isinstance(act.get("approval"), Mapping) else {}
                raw_dec = str(appr.get("decision") or "approved").lower()
                mb_dec = "allow" if raw_dec == "approved" else ("deny" if raw_dec == "rejected" else "ask")
                entry = {
                    "schema": "aetheris-decision-journal/v1",
                    "source_format": ATIF_SCHEMA_VERSION,
                    "trajectory_id": tid,
                    "step_id": st.get("step_id"),
                    "action_id": act.get("action_id"),
                    "tool": act.get("name"),
                    "arguments": act.get("arguments") or {},
                    "canonical": infer_or_extract_canonical_action(act),
                    "decision": mb_dec,
                    "reason": str(appr.get("reason") or ""),
                    "is_error": bool(act.get("is_error", False)),
                }
                dest.write((json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))

    def discover(self, root: Optional[Path] = None) -> Iterator[Path]:
        """Yield candidate Microbrains decision journals and flight packs under `root`."""
        base = Path(root) if root is not None else Path.cwd()
        if not base.exists():
            return
        seen: set[Path] = set()
        for pat in self.file_patterns:
            for p in base.rglob(pat):
                if p.is_file() and p not in seen:
                    seen.add(p)
                    yield p


__all__ = ["AetherisAtifAdapter"]
