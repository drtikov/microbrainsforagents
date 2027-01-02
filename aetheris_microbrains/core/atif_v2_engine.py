"""Zero-Dep Tier-0 ATIF v2.0 Event Streamer, 3-Phase Consolidator & Archive Engine (pure stdlib).

Implements Harbor Framework's Agent Trajectory Interchange Format `ATIF-v2.0` (RFC 0004):
  1. Crash-tolerant append-only `.atif-e.jsonl` event producer (`AtifEventStreamWriter`)
     and bounded-memory streaming NDJSON reader (`iter_atif_records`, >=16 MiB line limit).
  2. Normative 3-Phase Stream Consolidation (`.atif-e.jsonl` -> `.atif.jsonl`):
     - Phase 1: off-`prev` `{session}`/`{trajectory}` patches, `head`/`prev[event_id]` DAG
       linearization, sibling branch extraction (`<traj_id>#<reason>-<k>`), Delta Mode
       (`parent_steps_excluded: true`) and Self-Contained Mode (`original_trajectory_id`).
     - Phase 2: 3-state turn machine (`IDLE` / `GENERATING` / `OBSERVED`) Rules `R2`–`R10`
       backed by `#![no_std]` Rust TCB (`0x003F_0001`) or bit-exact Python fallback,
       sticky `is_error`, non-folding barrier (`modified_fields | extensions | signature`),
       `R5` out-of-order `response_id` routing, `R9` late metrics, and `R10` branch splits.
     - Phase 3: derived `ContentPart.type` / `CanonicalAction.type`, strict Stage-1
       redaction -> Stage-2 `urn:sha256:<hex>` offloading -> Stage-3 inline truncation,
       lineage pointers, and provenance-deduped inclusive token rollups.
  3. Portable archive packager/verifier (`.atif.tar`, `.atif.tar.gz`, `.atif.tar.zst`)
     enforcing `atif.jsonl` as entry #0, content-addressed `blobs/sha256/<2>/<64>`, and
     strict path/symlink/hardlink/device rejection.

Zero NumPy, zero external dependencies, zero bare ``assert`` statements.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .native_rt_bridge import (
    eval_atif_turn_step_transition_py,
    verify_atif_inclusive_step_metrics_py,
    verify_atif_redaction_precedence_py,
)

ATIF_SCHEMA_VERSION = "ATIF-v2.0"
AETHERIS_PRODUCER_URN = "urn:air:aetheris:harness:microbrains"
MAX_ATIF_LINE_BYTES = 16 * 1024 * 1024

ATIF_STATE_IDLE = 0
ATIF_STATE_GENERATING = 1
ATIF_STATE_OBSERVED = 2

ATIF_EV_USER_OR_SYS_OR_COMPACT = 0
ATIF_EV_AGENT_SLICE = 1
ATIF_EV_ACTION_UPDATE = 2

_PAYLOAD_KEYS = ("session", "trajectory", "step", "action")
_SHA256_URN_PREFIX = "urn:sha256:"


def _utc_rfc3339_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest_lo64(hex_digest: str) -> int:
    clean = str(hex_digest or "").removeprefix(_SHA256_URN_PREFIX).strip().lower()
    if len(clean) >= 16:
        return int(clean[:16], 16)
    return int(hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16], 16)


def _package_version() -> str:
    try:
        from .. import __version__

        return str(__version__ or "0.63.0")
    except Exception:
        return "0.63.0"


def _infer_content_part_type(part: Mapping[str, Any]) -> str:
    explicit = part.get("type")
    if isinstance(explicit, str) and explicit:
        return explicit
    for candidate in ("text", "reasoning", "action", "media", "data", "refusal", "redacted_reasoning"):
        if candidate in part:
            return candidate
    if "action_id" in part:
        return "action"
    return "text"


def _infer_canonical_type(canonical: Mapping[str, Any]) -> str:
    explicit = canonical.get("type")
    if isinstance(explicit, str) and explicit:
        return explicit
    non_meta = [k for k in canonical.keys() if k not in ("type", "reason", "mcp")]
    if non_meta:
        return str(non_meta[0])
    if "mcp" in canonical:
        return "mcp_tool"
    return "extension"


def _normalize_canonical_in_place(action: Dict[str, Any]) -> None:
    canon = action.get("canonical")
    if isinstance(canon, dict):
        canon["type"] = _infer_canonical_type(canon)


def _normalize_content_parts(parts: Any) -> List[Dict[str, Any]]:
    if isinstance(parts, str):
        return [{"type": "text", "text": parts}]
    if not isinstance(parts, list):
        return []
    out: List[Dict[str, Any]] = []
    for raw in parts:
        if isinstance(raw, str):
            out.append({"type": "text", "text": raw})
        elif isinstance(raw, Mapping):
            item = copy.deepcopy(dict(raw))
            item["type"] = _infer_content_part_type(item)
            out.append(item)
    return out


def _part_has_nonfolding_barrier(part: Mapping[str, Any]) -> Tuple[bool, bool, bool]:
    has_mf = bool(part.get("modified_fields"))
    has_ext = bool(part.get("extensions"))
    reas = part.get("reasoning")
    has_sig = isinstance(reas, Mapping) and bool(reas.get("signature"))
    return has_mf, has_ext, has_sig


def _fold_content_parts(
    existing: List[Dict[str, Any]],
    incoming: List[Dict[str, Any]],
    *,
    step_has_barrier: bool = False,
) -> List[Dict[str, Any]]:
    """Fold adjacent streaming ContentParts unless a non-folding barrier applies."""
    result = list(existing)
    for part in incoming:
        if not result or step_has_barrier:
            result.append(part)
            continue
        prev = result[-1]
        p_mf, p_ext, p_sig = _part_has_nonfolding_barrier(prev)
        c_mf, c_ext, c_sig = _part_has_nonfolding_barrier(part)
        if p_mf or p_ext or p_sig or c_mf or c_ext or c_sig:
            result.append(part)
            continue
        if prev.get("type") == "text" and part.get("type") == "text":
            prev["text"] = str(prev.get("text", "")) + str(part.get("text", ""))
            continue
        if prev.get("type") == "reasoning" and part.get("type") == "reasoning":
            pr = prev.get("reasoning")
            cr = part.get("reasoning")
            if isinstance(pr, dict) and isinstance(cr, Mapping):
                pr["text"] = str(pr.get("text", "")) + str(cr.get("text", ""))
                continue
        result.append(part)
    return result


def _merge_top_level_dict(dst: Optional[Dict[str, Any]], src: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(dst) if isinstance(dst, dict) else {}
    for k, v in src.items():
        out[str(k)] = copy.deepcopy(v)
    return out


def _merge_action_record(dst: Dict[str, Any], patch: Mapping[str, Any], event_id: str, ts: str) -> None:
    """Normative ATIF v2.0 Rule R2 in-place Action merge (sticky `is_error`, max `end_time`)."""
    eids = list(dst.get("event_ids") or [])
    if event_id and event_id not in eids:
        eids.append(event_id)
    dst["event_ids"] = eids

    for k in ("type", "name", "executor", "task_id", "task_detached", "call_id"):
        if k in patch and patch[k] is not None:
            dst[k] = copy.deepcopy(patch[k])

    if "arguments" in patch and patch["arguments"] is not None:
        if isinstance(patch["arguments"], dict):
            dst["arguments"] = copy.deepcopy(patch["arguments"])
        elif isinstance(patch["arguments"], str) and isinstance(dst.get("arguments"), str):
            dst["arguments"] = dst["arguments"] + patch["arguments"]
        else:
            dst["arguments"] = copy.deepcopy(patch["arguments"])

    if "output" in patch and patch["output"] is not None:
        new_out = _normalize_content_parts(patch["output"])
        old_out = _normalize_content_parts(dst.get("output")) if dst.get("output") is not None else []
        dst["output"] = _fold_content_parts(old_out, new_out)

    # Sticky error monotonicity: once True, never clears.
    old_err = bool(dst.get("is_error", False))
    new_err = bool(patch.get("is_error", False))
    if old_err or new_err:
        dst["is_error"] = True

    if "approval" in patch and isinstance(patch["approval"], Mapping):
        dst["approval"] = _merge_top_level_dict(dst.get("approval"), patch["approval"])
    if "canonical" in patch and isinstance(patch["canonical"], Mapping):
        dst["canonical"] = _merge_top_level_dict(dst.get("canonical"), patch["canonical"])
        _normalize_canonical_in_place(dst)
    if "extensions" in patch and isinstance(patch["extensions"], Mapping):
        dst["extensions"] = _merge_top_level_dict(dst.get("extensions"), patch["extensions"])
    if "modified_fields" in patch and isinstance(patch["modified_fields"], Mapping):
        dst["modified_fields"] = _merge_top_level_dict(dst.get("modified_fields"), patch["modified_fields"])
    if "metrics" in patch and isinstance(patch["metrics"], Mapping):
        dst["metrics"] = copy.deepcopy(dict(patch["metrics"]))

    if "start_time" in patch and patch["start_time"]:
        if not dst.get("start_time") or str(patch["start_time"]) < str(dst["start_time"]):
            dst["start_time"] = str(patch["start_time"])
    if "end_time" in patch and patch["end_time"]:
        if not dst.get("end_time") or str(patch["end_time"]) > str(dst["end_time"]):
            dst["end_time"] = str(patch["end_time"])
    elif ts and (patch.get("output") is not None or new_err):
        if not dst.get("end_time") or str(ts) > str(dst["end_time"]):
            dst["end_time"] = str(ts)


def _is_late_metrics_or_stop_only(step_patch: Mapping[str, Any]) -> bool:
    if not step_patch:
        return False
    allowed = {"source", "metrics", "stop_reason", "finish_reason", "end_time", "timestamp"}
    if not set(step_patch.keys()).issubset(allowed):
        return False
    return ("metrics" in step_patch) or ("stop_reason" in step_patch) or ("finish_reason" in step_patch)


def normalize_inclusive_step_metrics(
    raw_metrics: Mapping[str, Any],
    *,
    provider: Optional[str] = None,
    use_native: bool = True,
) -> Dict[str, Any]:
    """Normalize provider-exclusive token usage into ATIF v2.0 inclusive `StepMetrics`."""
    out = copy.deepcopy(dict(raw_metrics))
    prov = str(provider or "").strip().lower()
    cache_read = int(out.get("cache_read_tokens") or 0)
    cache_write = int(out.get("cache_write_tokens") or 0)
    reasoning = int(out.get("reasoning_tokens") or 0)
    inp = int(out.get("input_tokens") or 0)
    outp = int(out.get("output_tokens") or 0)

    if prov in ("anthropic", "opencode", "exclusive"):
        inp = inp + cache_read + cache_write
    elif inp < cache_read + cache_write:
        inp = cache_read + cache_write
    if outp < reasoning:
        outp = reasoning

    verdict, ok, _, _ = verify_atif_inclusive_step_metrics_py(
        input_tokens=inp,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=outp,
        reasoning_tokens=reasoning,
        step_belongs_to_copied_prefix=False,
        prev_total_input=0,
        prev_total_output=0,
        use_native=use_native,
    )
    if not ok:
        raise ValueError(f"invalid ATIF v2.0 inclusive metrics (verdict={verdict})")

    out["input_tokens"] = inp
    out["output_tokens"] = outp
    if "cache_read_tokens" in raw_metrics or cache_read:
        out["cache_read_tokens"] = cache_read
    if "cache_write_tokens" in raw_metrics or cache_write:
        out["cache_write_tokens"] = cache_write
    if "reasoning_tokens" in raw_metrics or reasoning:
        out["reasoning_tokens"] = reasoning
    return out


class AtifEventStreamWriter:
    """Crash-tolerant append-only `.atif-e.jsonl` event stream writer."""

    def __init__(
        self,
        stream_or_path: Union[str, Path, BinaryIO],
        *,
        producer_name: str = "aetheris-microbrains",
        producer_identifier: str = AETHERIS_PRODUCER_URN,
        producer_version: Optional[str] = None,
        create_time: Optional[str] = None,
        append: bool = False,
    ) -> None:
        self._owns_fh = False
        if isinstance(stream_or_path, (str, Path)):
            p = Path(stream_or_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            mode = "ab" if append and p.exists() and p.stat().st_size > 0 else "wb"
            self._fh: BinaryIO = p.open(mode)
            self._owns_fh = True
            need_meta = mode == "wb"
        else:
            self._fh = stream_or_path
            need_meta = not append
        self._seq = 0
        self._closed = False
        if need_meta:
            self._write_line(
                {
                    "type": "meta",
                    "meta": {
                        "schema_version": ATIF_SCHEMA_VERSION,
                        "document_type": "events",
                        "create_time": create_time or _utc_rfc3339_now(),
                        "producer": {
                            "name": producer_name,
                            "identifier": producer_identifier,
                            "version": producer_version or _package_version(),
                        },
                    },
                }
            )

    def _write_line(self, record: Mapping[str, Any]) -> None:
        line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        if len(line) > MAX_ATIF_LINE_BYTES:
            raise ValueError(f"ATIF NDJSON line exceeds {MAX_ATIF_LINE_BYTES} bytes")
        self._fh.write(line)
        self._fh.flush()

    def write_event(
        self,
        *,
        event_id: str,
        session_id: Optional[str] = None,
        trajectory_id: Optional[str] = None,
        payload_kind: str,
        payload: Mapping[str, Any],
        timestamp: Optional[str] = None,
        seq: Optional[int] = None,
        response_id: Optional[str] = None,
        branch: Optional[Mapping[str, Any]] = None,
        transport_extensions: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append a single normative `EventRecord` line."""
        if payload_kind not in _PAYLOAD_KEYS:
            raise ValueError(f"invalid ATIF event payload_kind: {payload_kind!r}")
        if seq is None:
            self._seq += 1
            eff_seq = self._seq
        else:
            eff_seq = int(seq)
            if eff_seq > self._seq:
                self._seq = eff_seq
        ev: Dict[str, Any] = {
            "event_id": str(event_id),
            "timestamp": timestamp or _utc_rfc3339_now(),
            "seq": eff_seq,
            payload_kind: dict(payload),
        }
        if response_id is not None:
            ev["response_id"] = str(response_id)
        if branch is not None:
            ev["branch"] = dict(branch)
        if transport_extensions is not None:
            ev["extensions"] = dict(transport_extensions)
        rec: Dict[str, Any] = {"type": "event", "event": ev}
        if session_id is not None:
            rec["session_id"] = str(session_id)
        if trajectory_id is not None:
            rec["trajectory_id"] = str(trajectory_id)
        self._write_line(rec)
        return rec

    def write_extension(self, namespace: str, data: Mapping[str, Any]) -> Dict[str, Any]:
        rec: Dict[str, Any] = {"type": "extension", "namespace": str(namespace), "data": dict(data)}
        self._write_line(rec)
        return rec

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_fh:
                self._fh.close()

    def __enter__(self) -> "AtifEventStreamWriter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def iter_atif_records(
    stream_or_path: Union[str, Path, BinaryIO, bytes],
    *,
    ignore_truncated_eof: bool = True,
    max_line_bytes: int = MAX_ATIF_LINE_BYTES,
) -> Iterator[Dict[str, Any]]:
    """Stream ATIF v2.0 NDJSON records with crash-tolerant final-line handling."""
    if isinstance(stream_or_path, (str, Path)):
        p = Path(stream_or_path)
        with p.open("rb") as fh:
            yield from iter_atif_records(
                fh,
                ignore_truncated_eof=ignore_truncated_eof,
                max_line_bytes=max_line_bytes,
            )
        return
    if isinstance(stream_or_path, bytes):
        yield from iter_atif_records(
            io.BytesIO(stream_or_path),
            ignore_truncated_eof=ignore_truncated_eof,
            max_line_bytes=max_line_bytes,
        )
        return

    line_no = 0
    doc_type = ""
    while True:
        raw = stream_or_path.readline(max_line_bytes + 1)
        if not raw:
            break
        if len(raw) > max_line_bytes:
            raise ValueError(f"ATIF NDJSON line {line_no + 1} exceeds {max_line_bytes} bytes")
        ended_with_nl = raw.endswith(b"\n")
        stripped = raw.strip()
        if not stripped:
            continue
        line_no += 1
        try:
            obj = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if ignore_truncated_eof and (not ended_with_nl) and doc_type == "events":
                # Crash tolerance: ignore unterminated final line on streaming event logs.
                break
            if ignore_truncated_eof and doc_type == "events":
                # Peek whether this was the final physical line.
                nxt = stream_or_path.readline(16)
                if not nxt:
                    break
            raise ValueError(f"Malformed ATIF NDJSON line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"ATIF NDJSON line {line_no} is not a JSON object")
        if line_no == 1:
            if obj.get("type") != "meta" or not isinstance(obj.get("meta"), Mapping):
                raise ValueError("ATIF v2.0 line 1 must be a type='meta' record")
            if obj["meta"].get("schema_version") != ATIF_SCHEMA_VERSION:
                raise ValueError(f"Unsupported ATIF schema_version: {obj['meta'].get('schema_version')!r}")
            doc_type = str(obj["meta"].get("document_type") or "")
        yield obj


def _sanitize_and_offload_bytes(
    text: str,
    *,
    field_path: str,
    threshold_bytes: Optional[int],
    blob_store: Optional[Dict[str, bytes]],
    opaque_vault: Any,
    use_native: bool,
) -> Tuple[str, Optional[Dict[str, Any]], int]:
    """Execute strict Stage-1 Redact -> Stage-2 Offload -> Stage-3 Truncate pipeline."""
    raw_bytes = text.encode("utf-8")
    raw_digest = _sha256_hex(raw_bytes)
    seq = 0
    redact_seq = 0
    offload_seq = 0
    truncate_seq = 0
    redaction_entries: List[Dict[str, Any]] = []
    redaction_count = 0

    # Stage 1: Redact ($AETH_VH opaque handles) BEFORE hashing/offloading/truncating.
    redacted_text = text
    if opaque_vault is not None and hasattr(opaque_vault, "encapsulate_for_atif"):
        enc = opaque_vault.encapsulate_for_atif(text, field_prefix=field_path)
        if int(enc.get("redaction_count", 0)) > 0:
            redacted_text = str(enc["payload"])
            redaction_count = int(enc["redaction_count"])
            seq += 1
            redact_seq = seq
            mf = enc.get("modified_fields") or {}
            entry = mf.get(field_path)
            if isinstance(entry, Mapping):
                redaction_entries = list(entry.get("redactions") or [])

    redacted_bytes = redacted_text.encode("utf-8")
    has_offload = False
    has_trunc = False
    blob_urn = ""
    blob_hex = raw_digest
    final_text = redacted_text
    trunc_info: Optional[Dict[str, Any]] = None

    if threshold_bytes is not None and len(redacted_bytes) > int(threshold_bytes):
        # Stage 2: Offload FULL redacted bytes to content-addressed store.
        seq += 1
        offload_seq = seq
        blob_hex = _sha256_hex(redacted_bytes)
        blob_urn = f"{_SHA256_URN_PREFIX}{blob_hex}"
        if blob_store is not None:
            blob_store[blob_hex] = redacted_bytes
        has_offload = True

        # Stage 3: Truncate inline text.
        seq += 1
        truncate_seq = seq
        keep = max(16, int(threshold_bytes))
        final_text = redacted_bytes[:keep].decode("utf-8", errors="ignore")
        trunc_info = {
            "original_bytes": len(redacted_bytes),
            "strategy": "head",
            "blob": blob_urn,
        }
        has_trunc = True

    verdict, ok = verify_atif_redaction_precedence_py(
        redaction_count=redaction_count,
        redact_seq=redact_seq,
        offload_seq=offload_seq,
        truncate_seq=truncate_seq,
        raw_digest_lo64=_digest_lo64(raw_digest),
        blob_digest_lo64=_digest_lo64(blob_hex),
        has_offloaded_blob=has_offload,
        has_truncation=has_trunc,
        use_native=use_native,
    )
    if not ok:
        raise ValueError(f"ATIF redaction precedence violation at {field_path} (verdict={verdict})")

    mod_entry: Optional[Dict[str, Any]] = None
    if redaction_entries or trunc_info:
        mod_entry = {}
        if redaction_entries:
            mod_entry["redactions"] = redaction_entries
        if trunc_info:
            mod_entry["truncation"] = trunc_info
    return final_text, mod_entry, redaction_count


def _apply_phase3_redaction_and_offload(
    step: Dict[str, Any],
    *,
    threshold_bytes: Optional[int],
    blob_store: Optional[Dict[str, bytes]],
    opaque_vault: Any,
    use_native: bool,
) -> int:
    if opaque_vault is None and threshold_bytes is None:
        return 0
    total_redactions = 0
    for idx, part in enumerate(step.get("content") or []):
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            new_t, mod, rc = _sanitize_and_offload_bytes(
                part["text"],
                field_path=f"content[{idx}]",
                threshold_bytes=threshold_bytes,
                blob_store=blob_store,
                opaque_vault=opaque_vault,
                use_native=use_native,
            )
            part["text"] = new_t
            total_redactions += rc
            if mod is not None:
                mf = step.setdefault("modified_fields", {})
                mf[f"content[{idx}]"] = _merge_top_level_dict(mf.get(f"content[{idx}]"), mod)
    for act in step.get("actions") or []:
        if not isinstance(act, dict):
            continue
        for oidx, opart in enumerate(act.get("output") or []):
            if isinstance(opart, dict) and opart.get("type") == "text" and isinstance(opart.get("text"), str):
                new_t, mod, rc = _sanitize_and_offload_bytes(
                    opart["text"],
                    field_path=f"output[{oidx}]",
                    threshold_bytes=threshold_bytes,
                    blob_store=blob_store,
                    opaque_vault=opaque_vault,
                    use_native=use_native,
                )
                opart["text"] = new_t
                total_redactions += rc
                if mod is not None:
                    mf = act.setdefault("modified_fields", {})
                    mf[f"output[{oidx}]"] = _merge_top_level_dict(mf.get(f"output[{oidx}]"), mod)
    return total_redactions


def _run_phase2_turn_machine(
    events_chain: Sequence[Dict[str, Any]],
    *,
    use_native: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Run ATIF v2.0 Phase-2 turn state machine (`IDLE`/`GENERATING`/`OBSERVED`, Rules `R2`–`R10`)."""
    state = ATIF_STATE_IDLE
    steps: List[Dict[str, Any]] = []
    active_resp_id: Optional[str] = None
    open_resp_to_step_idx: Dict[str, int] = {}
    action_to_step_idx: Dict[str, Tuple[int, int]] = {}
    event_to_step_idx: Dict[str, int] = {}

    def _register_action(step_idx: int, action_obj: Dict[str, Any], ev_id: str, ts: str) -> None:
        aid = str(action_obj.get("action_id") or "")
        _normalize_canonical_in_place(action_obj)
        step = steps[step_idx]
        actions = step.setdefault("actions", [])
        if aid and aid in action_to_step_idx and action_to_step_idx[aid][0] == step_idx:
            aidx = action_to_step_idx[aid][1]
            _merge_action_record(actions[aidx], action_obj, ev_id, ts)
            return
        new_a = copy.deepcopy(action_obj)
        if ev_id:
            eids = list(new_a.get("event_ids") or [])
            if ev_id not in eids:
                eids.append(ev_id)
            new_a["event_ids"] = eids
        if "output" in new_a and new_a["output"] is not None:
            new_a["output"] = _normalize_content_parts(new_a["output"])
        aidx = len(actions)
        actions.append(new_a)
        if aid:
            action_to_step_idx[aid] = (step_idx, aidx)

    def _apply_step_slice(step_idx: int, patch: Mapping[str, Any], ev_id: str, ts: str, allow_fold: bool) -> None:
        step = steps[step_idx]
        eids = list(step.get("event_ids") or [])
        if ev_id and ev_id not in eids:
            eids.append(ev_id)
        step["event_ids"] = eids
        if ts and not step.get("timestamp"):
            step["timestamp"] = ts

        if "content" in patch and patch["content"] is not None:
            inc = _normalize_content_parts(patch["content"])
            cur = step.setdefault("content", [])
            step["content"] = _fold_content_parts(cur, inc, step_has_barrier=(not allow_fold))

        for act in patch.get("actions") or []:
            if isinstance(act, Mapping):
                _register_action(step_idx, dict(act), ev_id, ts)

        # Snapshot-replace metrics on step slices (normative ATIF v2.0 rule).
        if "metrics" in patch and isinstance(patch["metrics"], Mapping):
            step["metrics"] = copy.deepcopy(dict(patch["metrics"]))
        if "stop_reason" in patch and patch["stop_reason"] is not None:
            step["stop_reason"] = str(patch["stop_reason"])
        if "finish_reason" in patch and patch["finish_reason"] is not None:
            step["finish_reason"] = str(patch["finish_reason"])
        if "extensions" in patch and isinstance(patch["extensions"], Mapping):
            step["extensions"] = _merge_top_level_dict(step.get("extensions"), patch["extensions"])
        if "modified_fields" in patch and isinstance(patch["modified_fields"], Mapping):
            step["modified_fields"] = _merge_top_level_dict(step.get("modified_fields"), patch["modified_fields"])
        if "model_name" in patch and patch["model_name"] is not None:
            step["model_name"] = str(patch["model_name"])
        if ev_id:
            event_to_step_idx[ev_id] = step_idx

    for ev in events_chain:
        ev_id = str(ev.get("event_id") or "")
        ts = str(ev.get("timestamp") or "")
        resp_id = str(ev["response_id"]) if ev.get("response_id") is not None else None
        has_branch_jump = bool(ev.get("branch"))

        if "action" in ev and isinstance(ev["action"], Mapping):
            apatch = dict(ev["action"])
            aid = str(apatch.get("action_id") or "")
            has_out_or_err = (apatch.get("output") is not None) or bool(apatch.get("is_error", False))
            prev_err = False
            target_loc = action_to_step_idx.get(aid)
            if target_loc is not None:
                prev_err = bool(steps[target_loc[0]]["actions"][target_loc[1]].get("is_error", False))
            dec = eval_atif_turn_step_transition_py(
                curr_state=state,
                event_kind=ATIF_EV_ACTION_UPDATE,
                same_active_response_id=False,
                matches_earlier_open_response_id=False,
                has_branch_jump=has_branch_jump,
                action_has_output_or_error=has_out_or_err,
                prev_action_is_error=prev_err,
                new_action_is_error=bool(apatch.get("is_error", False)),
                late_metrics_or_stop_only=False,
                slice_has_modified_fields=bool(apatch.get("modified_fields")),
                slice_has_extensions=bool(apatch.get("extensions")),
                slice_has_signature=False,
                use_native=use_native,
            )
            if dec["verdict"] == 2:
                # Orphan action in IDLE -> attach safely to a synthetic agent step.
                step_idx = len(steps)
                steps.append({"step_id": step_idx + 1, "event_ids": [ev_id] if ev_id else [], "source": "agent", "content": [], "actions": []})
                _register_action(step_idx, apatch, ev_id, ts)
                state = ATIF_STATE_OBSERVED if has_out_or_err else ATIF_STATE_GENERATING
            else:
                if target_loc is not None:
                    s_idx, a_idx = target_loc
                    _merge_action_record(steps[s_idx]["actions"][a_idx], apatch, ev_id, ts)
                    if dec["sticky_is_error"]:
                        steps[s_idx]["actions"][a_idx]["is_error"] = True
                elif steps:
                    _register_action(len(steps) - 1, apatch, ev_id, ts)
                state = int(dec["next_state"])
            if ev_id and steps:
                event_to_step_idx[ev_id] = target_loc[0] if target_loc is not None else len(steps) - 1
            continue

        if "step" not in ev or not isinstance(ev["step"], Mapping):
            continue
        spatch = dict(ev["step"])
        source = str(spatch.get("source") or "agent")
        if source in ("user", "system", "compaction"):
            ev_kind = ATIF_EV_USER_OR_SYS_OR_COMPACT
        else:
            ev_kind = ATIF_EV_AGENT_SLICE

        same_active = (resp_id is not None) and (resp_id == active_resp_id)
        earlier_open = (resp_id is not None) and (not same_active) and (resp_id in open_resp_to_step_idx)
        late_only = _is_late_metrics_or_stop_only(spatch)
        parts_raw = spatch.get("content") if isinstance(spatch.get("content"), list) else []
        s_mf = bool(spatch.get("modified_fields")) or any(isinstance(p, Mapping) and bool(p.get("modified_fields")) for p in parts_raw)
        s_ext = bool(spatch.get("extensions")) or any(isinstance(p, Mapping) and bool(p.get("extensions")) for p in parts_raw)
        s_sig = any(isinstance(p, Mapping) and isinstance(p.get("reasoning"), Mapping) and bool(p["reasoning"].get("signature")) for p in parts_raw)

        dec = eval_atif_turn_step_transition_py(
            curr_state=state,
            event_kind=ev_kind,
            same_active_response_id=same_active,
            matches_earlier_open_response_id=earlier_open,
            has_branch_jump=has_branch_jump,
            action_has_output_or_error=False,
            prev_action_is_error=False,
            new_action_is_error=False,
            late_metrics_or_stop_only=late_only,
            slice_has_modified_fields=s_mf,
            slice_has_extensions=s_ext,
            slice_has_signature=s_sig,
            use_native=use_native,
        )

        if ev_kind == ATIF_EV_USER_OR_SYS_OR_COMPACT:
            step_idx = len(steps)
            new_step: Dict[str, Any] = {"step_id": step_idx + 1, "event_ids": [], "source": source}
            steps.append(new_step)
            _apply_step_slice(step_idx, spatch, ev_id, ts, allow_fold=False)
            active_resp_id = None
            state = ATIF_STATE_IDLE
            continue

        if dec["opens_new_step"]:
            step_idx = len(steps)
            new_step = {"step_id": step_idx + 1, "event_ids": [], "source": source}
            steps.append(new_step)
            _apply_step_slice(step_idx, spatch, ev_id, ts, allow_fold=False)
            active_resp_id = resp_id
            if resp_id is not None:
                open_resp_to_step_idx[resp_id] = step_idx
            state = int(dec["next_state"])
        else:
            if dec["rule_applied"] == 5 and resp_id is not None and resp_id in open_resp_to_step_idx:
                t_idx = open_resp_to_step_idx[resp_id]
            else:
                t_idx = len(steps) - 1
            _apply_step_slice(t_idx, spatch, ev_id, ts, allow_fold=bool(dec["allow_content_fold"]))
            state = int(dec["next_state"])

    return steps, event_to_step_idx


def _compute_final_metrics(
    steps: Sequence[Mapping[str, Any]],
    *,
    owner_trajectory_id: Optional[str] = None,
    use_native: bool = True,
) -> Dict[str, Any]:
    total_in = 0
    total_out = 0
    total_cache_read = 0
    total_cache_write = 0
    total_reasoning = 0
    total_steps = 0
    all_have_cost = True
    any_step_with_metrics = False
    cost_sum = 0.0

    for st in steps:
        orig = st.get("original_trajectory_id")
        is_copied = bool(orig and owner_trajectory_id and str(orig) != str(owner_trajectory_id))
        m = st.get("metrics")
        if not is_copied:
            total_steps += 1
        if not isinstance(m, Mapping):
            continue
        inp = int(m.get("input_tokens") or 0)
        cr = int(m.get("cache_read_tokens") or 0)
        cw = int(m.get("cache_write_tokens") or 0)
        outp = int(m.get("output_tokens") or 0)
        reas = int(m.get("reasoning_tokens") or 0)
        verdict, ok, next_in, next_out = verify_atif_inclusive_step_metrics_py(
            input_tokens=inp,
            cache_read_tokens=cr,
            cache_write_tokens=cw,
            output_tokens=outp,
            reasoning_tokens=reas,
            step_belongs_to_copied_prefix=is_copied,
            prev_total_input=total_in,
            prev_total_output=total_out,
            use_native=use_native,
        )
        if not ok:
            raise ValueError(f"invalid ATIF inclusive metrics during rollup (verdict={verdict})")
        total_in = next_in
        total_out = next_out
        if is_copied:
            continue
        any_step_with_metrics = True
        total_cache_read += cr
        total_cache_write += cw
        total_reasoning += reas
        if "cost_usd" in m and m["cost_usd"] is not None:
            cost_sum += float(m["cost_usd"])
        else:
            all_have_cost = False

    fm: Dict[str, Any] = {
        "total_steps": total_steps,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cache_read_tokens": total_cache_read,
        "total_cache_write_tokens": total_cache_write,
        "total_reasoning_tokens": total_reasoning,
    }
    if any_step_with_metrics and all_have_cost:
        fm["total_cost_usd"] = round(cost_sum, 8)
    return fm


def _walk_dag_chain(tip: Optional[str], prev_map: Mapping[str, Optional[str]], ev_by_id: Mapping[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    chain: List[Dict[str, Any]] = []
    cur = tip
    seen: set[str] = set()
    while cur is not None and cur in ev_by_id and cur not in seen:
        seen.add(cur)
        chain.append(ev_by_id[cur])
        cur = prev_map.get(cur)
    chain.reverse()
    return chain


def consolidate_atif_events(
    records: Iterable[Mapping[str, Any]],
    *,
    delta_branches: bool = True,
    offload_threshold_bytes: Optional[int] = None,
    blob_store: Optional[Dict[str, bytes]] = None,
    opaque_vault: Any = None,
    use_native: bool = True,
) -> List[Dict[str, Any]]:
    """Deterministically consolidate an ATIF v2.0 `"events"` stream into `"trajectories"` records."""
    meta_in: Dict[str, Any] = {}
    passthrough_exts: List[Dict[str, Any]] = []
    sessions: Dict[str, Dict[str, Any]] = {}
    traj_groups: Dict[Tuple[Optional[str], str], List[Dict[str, Any]]] = {}
    traj_order: List[Tuple[Optional[str], str]] = []

    for rec in records:
        rtype = rec.get("type")
        if rtype == "meta":
            meta_in = copy.deepcopy(dict(rec.get("meta") or {}))
        elif rtype == "extension":
            passthrough_exts.append(copy.deepcopy(dict(rec)))
        elif rtype == "event":
            ev = rec.get("event")
            if not isinstance(ev, Mapping):
                continue
            sid = rec.get("session_id")
            tid = rec.get("trajectory_id")
            if "session" in ev and isinstance(ev["session"], Mapping):
                skey = str(sid or ev["session"].get("session_id") or "default-session")
                sessions[skey] = _merge_top_level_dict(sessions.get(skey), ev["session"])
                continue
            if tid is None:
                continue
            key = (str(sid) if sid is not None else None, str(tid))
            if key not in traj_groups:
                traj_groups[key] = []
                traj_order.append(key)
            traj_groups[key].append(copy.deepcopy(dict(ev)))

    out_records: List[Dict[str, Any]] = []
    all_traj_records: List[Dict[str, Any]] = []
    all_step_records: List[Dict[str, Any]] = []
    warnings: List[str] = []
    session_metrics_steps: Dict[str, List[Dict[str, Any]]] = {}

    for sid, tid in traj_order:
        ev_list = traj_groups[(sid, tid)]
        shared_base: Dict[str, Any] = {}
        post_branch_patch: Dict[str, Any] = {}
        seen_branch = False
        last_seq: Optional[int] = None

        prev_map: Dict[str, Optional[str]] = {}
        ev_by_id: Dict[str, Dict[str, Any]] = {}
        head: Optional[str] = None
        displaced_tips: List[Tuple[str, str, str]] = []  # (parent_event_id, tip_event_id, reason)

        for ev in ev_list:
            seq = ev.get("seq")
            if isinstance(seq, int):
                if last_seq is not None and seq != last_seq + 1:
                    warnings.append(f"seq_gap:{tid}:{last_seq}->{seq}")
                last_seq = seq

            if "trajectory" in ev and isinstance(ev["trajectory"], Mapping):
                if seen_branch:
                    post_branch_patch = _merge_top_level_dict(post_branch_patch, ev["trajectory"])
                else:
                    shared_base = _merge_top_level_dict(shared_base, ev["trajectory"])
                continue

            eid = str(ev.get("event_id") or "")
            if not eid:
                continue
            ev_by_id[eid] = ev
            branch = ev.get("branch")
            if isinstance(branch, Mapping) and branch.get("after_event_id"):
                seen_branch = True
                target = str(branch["after_event_id"])
                reason = str(branch.get("reason") or "retry")
                if head is not None and head != target:
                    displaced_tips.append((target, head, reason))
                head = target

            prev_map[eid] = head
            head = eid

        trunk_chain = _walk_dag_chain(head, prev_map, ev_by_id)
        trunk_steps, trunk_ev_to_step = _run_phase2_turn_machine(trunk_chain, use_native=use_native)
        for st in trunk_steps:
            _apply_phase3_redaction_and_offload(
                st,
                threshold_bytes=offload_threshold_bytes,
                blob_store=blob_store,
                opaque_vault=opaque_vault,
                use_native=use_native,
            )

        trunk_meta = _merge_top_level_dict(shared_base, post_branch_patch)
        trunk_meta["final_metrics"] = _compute_final_metrics(trunk_steps, owner_trajectory_id=tid, use_native=use_native)
        trunk_meta.setdefault("trajectory_depth", 0)
        trunk_meta.setdefault("ancestor_trajectory_ids", [])

        child_ids: List[str] = []
        branch_records: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
        reason_counts: Dict[str, int] = {}

        for parent_eid, tip_eid, reason in displaced_tips:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            branch_tid = f"{tid}#{reason}-{reason_counts[reason]}"
            child_ids.append(branch_tid)

            full_b_chain = _walk_dag_chain(tip_eid, prev_map, ev_by_id)
            b_steps, _ = _run_phase2_turn_machine(full_b_chain, use_native=use_native)
            parent_step_id = trunk_ev_to_step.get(parent_eid, 0) + 1

            b_meta = copy.deepcopy(shared_base)
            b_meta["parent_trajectory_id"] = tid
            b_meta["parent_event_id"] = parent_eid
            b_meta["parent_step_id"] = parent_step_id
            b_meta["parent_reason"] = reason
            b_meta["ancestor_trajectory_ids"] = [tid]
            b_meta["trajectory_depth"] = 1
            b_meta.setdefault("status", "cancelled")

            if delta_branches:
                b_meta["parent_steps_excluded"] = True
                delta_steps = [s for s in b_steps if int(s["step_id"]) > parent_step_id]
                if delta_steps:
                    b_meta["first_step_id"] = int(delta_steps[0]["step_id"])
                emitted_b_steps = delta_steps
            else:
                b_meta["parent_steps_excluded"] = False
                for s in b_steps:
                    if int(s["step_id"]) <= parent_step_id:
                        s["original_trajectory_id"] = tid
                emitted_b_steps = b_steps

            for st in emitted_b_steps:
                _apply_phase3_redaction_and_offload(
                    st,
                    threshold_bytes=offload_threshold_bytes,
                    blob_store=blob_store,
                    opaque_vault=opaque_vault,
                    use_native=use_native,
                )
            b_meta["final_metrics"] = _compute_final_metrics(
                emitted_b_steps, owner_trajectory_id=branch_tid, use_native=use_native
            )
            branch_records.append((b_meta, emitted_b_steps))
            if sid is not None:
                session_metrics_steps.setdefault(sid, []).extend(emitted_b_steps)

        if child_ids:
            trunk_meta["child_trajectory_ids"] = child_ids

        if sid is not None:
            session_metrics_steps.setdefault(sid, []).extend(trunk_steps)

        t_rec: Dict[str, Any] = {"type": "trajectory", "trajectory_id": tid, "trajectory": trunk_meta}
        if sid is not None:
            t_rec["session_id"] = sid
        all_traj_records.append(t_rec)
        for st in trunk_steps:
            sr: Dict[str, Any] = {"type": "step", "trajectory_id": tid, "step": st}
            if sid is not None:
                sr["session_id"] = sid
            all_step_records.append(sr)

        for idx, (b_meta, b_steps) in enumerate(branch_records):
            btid = child_ids[idx]
            br: Dict[str, Any] = {"type": "trajectory", "trajectory_id": btid, "trajectory": b_meta}
            if sid is not None:
                br["session_id"] = sid
            all_traj_records.append(br)
            for st in b_steps:
                sr = {"type": "step", "trajectory_id": btid, "step": st}
                if sid is not None:
                    sr["session_id"] = sid
                all_step_records.append(sr)

    meta_out = {
        "schema_version": ATIF_SCHEMA_VERSION,
        "document_type": "trajectories",
        "create_time": meta_in.get("create_time") or _utc_rfc3339_now(),
        "producer": meta_in.get("producer")
        or {
            "name": "aetheris-microbrains",
            "identifier": AETHERIS_PRODUCER_URN,
            "version": _package_version(),
        },
        "manifest": {
            "trajectory_count": len(all_traj_records),
            "step_count": len(all_step_records),
            "session_count": len(sessions),
        },
    }
    if warnings:
        meta_out["consolidation_warnings"] = warnings
    out_records.append({"type": "meta", "meta": meta_out})

    for skey, sdata in sessions.items():
        s_copy = copy.deepcopy(sdata)
        if skey in session_metrics_steps:
            s_copy["final_metrics"] = _compute_final_metrics(
                session_metrics_steps[skey], owner_trajectory_id=None, use_native=use_native
            )
        out_records.append({"type": "session", "session_id": skey, "session": s_copy})

    # Emit each trajectory immediately followed by its contiguous ascending steps.
    steps_by_tid: Dict[str, List[Dict[str, Any]]] = {}
    for sr in all_step_records:
        steps_by_tid.setdefault(str(sr["trajectory_id"]), []).append(sr)
    for tr in all_traj_records:
        out_records.append(tr)
        for sr in steps_by_tid.get(str(tr["trajectory_id"]), []):
            out_records.append(sr)

    out_records.extend(passthrough_exts)
    return out_records


def validate_atif_document(records: Sequence[Mapping[str, Any]], *, use_native: bool = True) -> Dict[str, Any]:
    """Validate ATIF v2.0 record ordering, contiguous `step_id`, inclusive tokens, and lineage acyclicity."""
    errors: List[str] = []
    if not records:
        return {"ok": False, "errors": ["empty_document"], "document_type": ""}
    first = records[0]
    if first.get("type") != "meta" or not isinstance(first.get("meta"), Mapping):
        return {"ok": False, "errors": ["missing_line1_meta"], "document_type": ""}
    meta = first["meta"]
    if meta.get("schema_version") != ATIF_SCHEMA_VERSION:
        errors.append(f"invalid_schema_version:{meta.get('schema_version')}")
    doc_type = str(meta.get("document_type") or "")
    if doc_type not in ("events", "trajectories"):
        errors.append(f"invalid_document_type:{doc_type}")
        return {"ok": False, "errors": errors, "document_type": doc_type}

    if doc_type == "trajectories":
        parents: Dict[str, Optional[str]] = {}
        expected_step: Dict[str, int] = {}
        active_tid: Optional[str] = None
        for rec in records[1:]:
            rt = rec.get("type")
            if rt == "trajectory":
                tid = str(rec.get("trajectory_id") or "")
                tmeta = rec.get("trajectory") or {}
                if not tid:
                    errors.append("missing_trajectory_id")
                    continue
                active_tid = tid
                parents[tid] = str(tmeta["parent_trajectory_id"]) if tmeta.get("parent_trajectory_id") else None
                expected_step[tid] = int(tmeta.get("first_step_id") or 1)
            elif rt == "step":
                tid = str(rec.get("trajectory_id") or "")
                st = rec.get("step") or {}
                if tid != active_tid:
                    errors.append(f"non_contiguous_step_trajectory:{tid}")
                sid = int(st.get("step_id") or 0)
                exp = expected_step.get(tid, 1)
                if sid != exp:
                    errors.append(f"non_contiguous_step_id:{tid}:{sid}!={exp}")
                expected_step[tid] = sid + 1
                m = st.get("metrics")
                if isinstance(m, Mapping):
                    v, ok, _, _ = verify_atif_inclusive_step_metrics_py(
                        input_tokens=int(m.get("input_tokens") or 0),
                        cache_read_tokens=int(m.get("cache_read_tokens") or 0),
                        cache_write_tokens=int(m.get("cache_write_tokens") or 0),
                        output_tokens=int(m.get("output_tokens") or 0),
                        reasoning_tokens=int(m.get("reasoning_tokens") or 0),
                        step_belongs_to_copied_prefix=False,
                        prev_total_input=0,
                        prev_total_output=0,
                        use_native=use_native,
                    )
                    if not ok:
                        errors.append(f"invalid_inclusive_metrics:{tid}:{sid}:v={v}")

        for tid in parents:
            seen: set[str] = set()
            cur: Optional[str] = tid
            while cur is not None:
                if cur in seen:
                    errors.append(f"lineage_cycle:{tid}")
                    break
                seen.add(cur)
                cur = parents.get(cur)

    return {"ok": len(errors) == 0, "errors": errors, "document_type": doc_type}


def _detect_zstd_backend() -> str:
    try:
        import compression.zstd  # type: ignore[import-not-found]  # noqa: F401

        return "stdlib_zstd"
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]  # noqa: F401

        return "zstandard"
    except ImportError:
        pass
    if shutil.which("zstd"):
        return "zstd_cli"
    return "none"


def _is_unsafe_tar_member(info: tarfile.TarInfo) -> bool:
    name = info.name
    if not name or name.startswith("/") or name.startswith("\\") or ":" in name.split("/")[0]:
        return True
    norm_parts = name.replace("\\", "/").split("/")
    if ".." in norm_parts:
        return True
    if info.issym() or info.islnk() or info.ischr() or info.isblk() or info.isfifo() or info.isdev():
        return True
    return False


def pack_atif_archive(
    records: Sequence[Mapping[str, Any]],
    archive_path: Union[str, Path],
    *,
    blobs: Optional[Mapping[str, bytes]] = None,
    compression: str = "auto",
) -> Dict[str, Any]:
    """Pack ATIF v2.0 NDJSON (`atif.jsonl` strictly entry #0) + content-addressed blobs."""
    dest = Path(archive_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    jsonl_bytes = "".join(
        json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in records
    ).encode("utf-8")

    want_zst = compression == "zst" or (compression == "auto" and str(dest).endswith(".zst"))
    want_gz = compression == "gz" or (compression == "auto" and str(dest).endswith(".gz"))
    zstd_backend = _detect_zstd_backend() if want_zst else "none"
    if want_zst and zstd_backend == "none":
        dest = Path(str(dest)[:-4]) if str(dest).endswith(".zst") else dest
        want_zst = False

    def _populate_tar(tf: tarfile.TarFile) -> int:
        # ATIF v2.0 mandate: atif.jsonl MUST be entry #0.
        ti0 = tarfile.TarInfo(name="atif.jsonl")
        ti0.size = len(jsonl_bytes)
        tf.addfile(ti0, io.BytesIO(jsonl_bytes))
        count = 0
        for hex_digest, data in sorted((blobs or {}).items()):
            clean = str(hex_digest).removeprefix(_SHA256_URN_PREFIX).lower()
            actual = _sha256_hex(data)
            if actual != clean:
                raise ValueError(f"blob digest mismatch for {clean}: actual={actual}")
            bpath = f"blobs/sha256/{clean[:2]}/{clean}"
            ti = tarfile.TarInfo(name=bpath)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
            count += 1
        return count

    if want_gz:
        with tarfile.open(dest, mode="w:gz") as tf:
            blob_count = _populate_tar(tf)
        used_comp = "gz"
    elif want_zst:
        raw_tar = io.BytesIO()
        with tarfile.open(fileobj=raw_tar, mode="w:") as tf:
            blob_count = _populate_tar(tf)
        tar_bytes = raw_tar.getvalue()
        if zstd_backend == "stdlib_zstd":
            import compression.zstd as _zstd  # type: ignore[import-not-found]

            dest.write_bytes(_zstd.compress(tar_bytes))
        elif zstd_backend == "zstandard":
            import zstandard  # type: ignore[import-not-found]

            dest.write_bytes(zstandard.ZstdCompressor().compress(tar_bytes))
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".tar") as tmpf:
                tmpf.write(tar_bytes)
                tmp_path = Path(tmpf.name)
            try:
                subprocess.run(["zstd", "-q", "-f", str(tmp_path), "-o", str(dest)], check=True, timeout=60)
            finally:
                tmp_path.unlink(missing_ok=True)
        used_comp = "zst"
    else:
        with tarfile.open(dest, mode="w:") as tf:
            blob_count = _populate_tar(tf)
        used_comp = "none"

    return {
        "ok": True,
        "archive_path": str(dest),
        "compression": used_comp,
        "record_count": len(records),
        "blob_count": blob_count,
        "atif_jsonl_sha256": _sha256_hex(jsonl_bytes),
    }


def unpack_and_verify_atif_archive(archive_path: Union[str, Path]) -> Dict[str, Any]:
    """Safely read & verify an `.atif.tar`, `.atif.tar.gz`, or `.atif.tar.zst` archive."""
    src = Path(archive_path)
    raw_bytes = src.read_bytes()
    tar_stream: BinaryIO

    if str(src).endswith(".zst"):
        backend = _detect_zstd_backend()
        if backend == "stdlib_zstd":
            import compression.zstd as _zstd  # type: ignore[import-not-found]

            tar_stream = io.BytesIO(_zstd.decompress(raw_bytes))
        elif backend == "zstandard":
            import zstandard  # type: ignore[import-not-found]

            tar_stream = io.BytesIO(zstandard.ZstdDecompressor().decompress(raw_bytes))
        elif backend == "zstd_cli":
            out = subprocess.run(["zstd", "-q", "-d", "-c", str(src)], check=True, capture_output=True, timeout=60).stdout
            tar_stream = io.BytesIO(out)
        else:
            raise ValueError("zstd decompression backend unavailable")
        mode = "r:"
    elif str(src).endswith(".gz"):
        tar_stream = io.BytesIO(raw_bytes)
        mode = "r:gz"
    else:
        tar_stream = io.BytesIO(raw_bytes)
        mode = "r:"

    records: List[Dict[str, Any]] = []
    blobs: Dict[str, bytes] = {}
    entry0_is_atif = False
    has_unsafe = False
    errors: List[str] = []

    with tarfile.open(fileobj=tar_stream, mode=mode) as tf:
        members = tf.getmembers()
        if not members:
            return {
                "ok": False,
                "errors": ["empty_archive"],
                "entry0_is_atif_jsonl": False,
                "has_unsafe_path_or_link": False,
                "records": [],
                "blobs": {},
            }
        entry0_is_atif = members[0].name == "atif.jsonl" and members[0].isfile()
        if not entry0_is_atif:
            errors.append("entry0_not_atif_jsonl")
        for info in members:
            if _is_unsafe_tar_member(info):
                has_unsafe = True
                errors.append(f"unsafe_tar_entry:{info.name}")
                continue
            if not info.isfile():
                continue
            fobj = tf.extractfile(info)
            if fobj is None:
                continue
            data = fobj.read()
            if info.name == "atif.jsonl":
                records = list(iter_atif_records(data, ignore_truncated_eof=False))
            elif info.name.startswith("blobs/sha256/"):
                parts = info.name.split("/")
                if len(parts) != 4 or len(parts[2]) != 2 or len(parts[3]) != 64 or not parts[3].startswith(parts[2]):
                    has_unsafe = True
                    errors.append(f"invalid_blob_path:{info.name}")
                    continue
                actual = _sha256_hex(data)
                if actual != parts[3].lower():
                    errors.append(f"blob_digest_mismatch:{info.name}")
                    continue
                blobs[parts[3].lower()] = data

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "entry0_is_atif_jsonl": entry0_is_atif,
        "has_unsafe_path_or_link": has_unsafe,
        "records": records,
        "blobs": blobs,
    }


__all__ = [
    "AETHERIS_PRODUCER_URN",
    "ATIF_EV_ACTION_UPDATE",
    "ATIF_EV_AGENT_SLICE",
    "ATIF_EV_USER_OR_SYS_OR_COMPACT",
    "ATIF_SCHEMA_VERSION",
    "ATIF_STATE_GENERATING",
    "ATIF_STATE_IDLE",
    "ATIF_STATE_OBSERVED",
    "AtifEventStreamWriter",
    "MAX_ATIF_LINE_BYTES",
    "consolidate_atif_events",
    "iter_atif_records",
    "normalize_inclusive_step_metrics",
    "pack_atif_archive",
    "unpack_and_verify_atif_archive",
    "validate_atif_document",
]
