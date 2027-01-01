"""OpenTelemetry GenAI Semantic Conventions & OTLP/HTTP JSON Trace/Log Exporter (stdlib-only).

Converts Aetheris Microbrains decision journal records into OTLP/JSON (`v1/traces` and
`v1/logs`) payloads using GenAI semantic conventions (`gen_ai.operation.name`,
`gen_ai.tool.name`, `gen_ai.conversation.id`, `session.id`) plus `aetheris.*` attributes,
with pre-egress DLP secret scrubbing (`redact_secrets`), HTTP `503 Retry-After` awareness,
and ClawMetry vanilla OSS compatibility (zero protobuf extra required).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .mcp_security import safe_urlopen, validate_outbound_http_url
from .secrets import redact_secrets


def _package_version() -> str:
    try:
        from .. import __version__

        return str(__version__ or "0.59.0")
    except Exception:
        return "0.59.0"


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    return value


def _hex_id(seed: str, length_chars: int) -> str:
    if seed:
        return hashlib.sha256(seed.encode("utf-8", errors="ignore")).hexdigest()[:length_chars]
    return secrets.token_hex(length_chars // 2)


def _normalize_span_id(raw: Any) -> Optional[str]:
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) == 16 and all(c in "0123456789abcdefABCDEF" for c in s):
        return s.lower()
    return _hex_id(s, 16)


def _attr_value(val: Any) -> Dict[str, Any]:
    if isinstance(val, bool):
        return {"boolValue": val}
    if isinstance(val, int) and not isinstance(val, bool):
        return {"intValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": float(val)}
    return {"stringValue": str(_scrub(val))}


def _make_attrs(mapping: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"key": str(k), "value": _attr_value(v)} for k, v in mapping.items() if v is not None]


def _resolve_session_attrs(entry: Dict[str, Any]) -> Dict[str, str]:
    sess = str(
        entry.get("session_id")
        or entry.get("conversation_id")
        or entry.get("openclaw_session_id")
        or ""
    ).strip()
    out: Dict[str, str] = {}
    if sess:
        out["gen_ai.conversation.id"] = sess
        out["session.id"] = sess
        host = str(entry.get("host") or "").strip().lower()
        if host == "openclaw" or entry.get("openclaw_session_id"):
            out["openclaw.session_id"] = str(entry.get("openclaw_session_id") or sess)
    return out


def _common_entry_fields(entry: Dict[str, Any]) -> Dict[str, Any]:
    is_shadow = bool(entry.get("shadow_mode") or entry.get("shadow_decision") or entry.get("shadow_reason_code"))
    eff_dec = str(
        (entry.get("shadow_decision") if is_shadow else None)
        or entry.get("decision")
        or "unknown"
    ).strip().lower()
    eff_reason = str(
        (entry.get("shadow_reason_code") if is_shadow else None)
        or entry.get("reason_code")
        or "none"
    ).strip()
    tool = str(entry.get("tool") or entry.get("payload_tool") or "unknown").strip() or "unknown"
    ts_sec = float(entry.get("timestamp") or time.time())
    lat_ms = max(0.0, float(entry.get("latency_ms") or 0.0))
    start_ns = int(ts_sec * 1_000_000_000)
    end_ns = max(start_ns + 1, start_ns + int(lat_ms * 1_000_000))
    sess_seed = str(
        entry.get("session_id") or entry.get("conversation_id") or entry.get("openclaw_session_id") or ""
    ).strip()
    entry_trace_seed = str(entry.get("trace_id") or "").strip()
    sha_seed = str(entry.get("input_sha256") or "").strip()
    span_seed = str(entry.get("span_id") or "").strip()
    return {
        "is_shadow": is_shadow,
        "eff_dec": eff_dec,
        "eff_reason": eff_reason,
        "tool": tool,
        "ts_sec": ts_sec,
        "lat_ms": lat_ms,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "sess_seed": sess_seed,
        "entry_trace_seed": entry_trace_seed,
        "sha_seed": sha_seed,
        "span_seed": span_seed,
    }


def _build_entry_attrs(entry: Dict[str, Any], f: Dict[str, Any]) -> Dict[str, Any]:
    attrs_map: Dict[str, Any] = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": f["tool"],
        "aetheris.decision": f["eff_dec"],
        "aetheris.reason_code": _scrub(f["eff_reason"]),
        "aetheris.layer": str(entry.get("layer", "unknown")),
        "aetheris.latency_ms": float(f["lat_ms"]),
        "aetheris.shadow_mode": f["is_shadow"],
        "aetheris.host": str(entry.get("host") or "unknown"),
        "aetheris.input_sha256": f["sha_seed"] or "none",
    }
    attrs_map.update(_resolve_session_attrs(entry))
    if entry.get("avoided_tokens") is not None:
        attrs_map["aetheris.avoided_tokens"] = int(entry["avoided_tokens"])
    if entry.get("domain"):
        attrs_map["aetheris.domain"] = str(entry["domain"])
    if entry.get("domain_min_slack") is not None:
        attrs_map["aetheris.domain_min_slack"] = float(entry["domain_min_slack"])
    if entry.get("hypervisor_rollback") is not None:
        attrs_map["aetheris.hypervisor_rollback"] = bool(entry["hypervisor_rollback"])
    if entry.get("router_tier"):
        attrs_map["aetheris.router_tier"] = str(entry["router_tier"])
    if entry.get("subagent_id"):
        attrs_map["aetheris.subagent_id"] = str(entry["subagent_id"])
    if entry.get("stream_epoch") is not None:
        attrs_map["aetheris.stream.epoch"] = str(entry["stream_epoch"])
    if entry.get("stream_seq") is not None:
        attrs_map["aetheris.stream.seq"] = int(entry["stream_seq"])
    if entry.get("record_hash"):
        attrs_map["aetheris.stream.record_hash"] = str(entry["record_hash"])
    if entry.get("effect_bundle_digest"):
        attrs_map["aetheris.effect.bundle_digest"] = str(entry["effect_bundle_digest"])
    if entry.get("effect_disposition"):
        attrs_map["aetheris.effect.disposition"] = str(entry["effect_disposition"])
    if entry.get("physical_witness_verdict"):
        attrs_map["aetheris.physical.witness_verdict"] = str(entry["physical_witness_verdict"])
    if entry.get("approval_digest"):
        attrs_map["aetheris.approval.action_digest"] = str(entry["approval_digest"])
    return attrs_map


def journal_entry_to_otel_span(
    entry: Dict[str, Any],
    *,
    service_name: str = "aetheris-microbrains",
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert one decision journal entry into an OTLP/JSON Span dictionary."""
    del service_name
    f = _common_entry_fields(entry)
    resolved_trace_id = trace_id or _hex_id(f["sess_seed"] or f["entry_trace_seed"] or f["sha_seed"], 32)
    span_id = (
        _normalize_span_id(f["span_seed"])
        if f["span_seed"]
        else _hex_id(f"{f['sha_seed']}:{f['ts_sec']}:{f['tool']}" if f["sha_seed"] else "", 16)
    )
    parent_span_id = _normalize_span_id(
        entry.get("parent_span_id")
        or entry.get("parent_token")
        or entry.get("subagent_id")
    )
    attrs_map = _build_entry_attrs(entry, f)

    status = (
        {"code": 2, "message": str(_scrub(entry.get("label") or f["eff_reason"]))}
        if f["eff_dec"] == "deny"
        else {"code": 1}
    )

    span: Dict[str, Any] = {
        "traceId": resolved_trace_id,
        "spanId": span_id,
        "name": f"aetheris.gate.{f['tool']}",
        "kind": 1,  # SPAN_KIND_INTERNAL
        "startTimeUnixNano": str(f["start_ns"]),
        "endTimeUnixNano": str(f["end_ns"]),
        "attributes": _make_attrs(attrs_map),
        "status": status,
    }
    if parent_span_id:
        span["parentSpanId"] = parent_span_id
    return span


def journal_entry_to_otel_log_record(
    entry: Dict[str, Any],
    *,
    service_name: str = "aetheris-microbrains",
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert one decision journal entry into an OTLP/JSON LogRecord for `/v1/logs`."""
    del service_name
    f = _common_entry_fields(entry)
    resolved_trace_id = trace_id or _hex_id(f["sess_seed"] or f["entry_trace_seed"] or f["sha_seed"], 32)
    span_id = (
        _normalize_span_id(f["span_seed"])
        if f["span_seed"]
        else _hex_id(f"{f['sha_seed']}:{f['ts_sec']}:{f['tool']}" if f["sha_seed"] else "", 16)
    )
    attrs_map = _build_entry_attrs(entry, f)
    attrs_map["event.name"] = f"aetheris.gate.{f['eff_dec']}"

    if f["eff_dec"] == "deny":
        severity_num, severity_text = 17, "ERROR"
    elif f["eff_dec"] in ("escalate", "ask"):
        severity_num, severity_text = 13, "WARN"
    else:
        severity_num, severity_text = 9, "INFO"

    body_msg = _scrub(
        str(entry.get("label") or f"aetheris {f['eff_dec']} tool={f['tool']} reason={f['eff_reason']}")
    )
    return {
        "timeUnixNano": str(f["start_ns"]),
        "observedTimeUnixNano": str(f["end_ns"]),
        "severityNumber": severity_num,
        "severityText": severity_text,
        "body": {"stringValue": body_msg},
        "traceId": resolved_trace_id,
        "spanId": span_id,
        "attributes": _make_attrs(attrs_map),
    }


def build_otlp_trace_payload(
    entries: Sequence[Dict[str, Any]],
    *,
    service_name: Optional[str] = None,
    environment: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an OTLP/HTTP JSON `ExportTraceServiceRequest` (`resourceSpans`) payload."""
    svc = str(service_name or os.getenv("OTEL_SERVICE_NAME") or "aetheris-microbrains").strip()
    ver = _package_version()
    spans = [
        journal_entry_to_otel_span(e, service_name=svc)
        for e in entries
        if isinstance(e, dict)
    ]
    res_attrs: Dict[str, Any] = {
        "service.name": svc,
        "telemetry.sdk.name": "aetheris-microbrains-otel",
        "telemetry.sdk.language": "python",
        "telemetry.sdk.version": ver,
    }
    if environment:
        res_attrs["deployment.environment"] = str(environment)
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _make_attrs(res_attrs)},
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "aetheris_microbrains.core.otel_exporter",
                            "version": ver,
                        },
                        "spans": spans,
                    }
                ],
            }
        ]
    }


def build_otlp_logs_payload(
    entries: Sequence[Dict[str, Any]],
    *,
    service_name: Optional[str] = None,
    environment: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an OTLP/HTTP JSON `ExportLogsServiceRequest` (`resourceLogs`) payload."""
    svc = str(service_name or os.getenv("OTEL_SERVICE_NAME") or "aetheris-microbrains").strip()
    ver = _package_version()
    records = [
        journal_entry_to_otel_log_record(e, service_name=svc)
        for e in entries
        if isinstance(e, dict)
    ]
    res_attrs: Dict[str, Any] = {
        "service.name": svc,
        "telemetry.sdk.name": "aetheris-microbrains-otel",
        "telemetry.sdk.language": "python",
        "telemetry.sdk.version": ver,
    }
    if environment:
        res_attrs["deployment.environment"] = str(environment)
    return {
        "resourceLogs": [
            {
                "resource": {"attributes": _make_attrs(res_attrs)},
                "scopeLogs": [
                    {
                        "scope": {
                            "name": "aetheris_microbrains.core.otel_exporter",
                            "version": ver,
                        },
                        "logRecords": records,
                    }
                ],
            }
        ]
    }


def export_otlp_file(
    entries: Sequence[Dict[str, Any]],
    output_path: Path | str,
    *,
    service_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically write OTLP/HTTP JSON trace payload to `output_path`."""
    payload = build_otlp_trace_payload(entries, service_name=service_name)
    span_count = len(payload["resourceSpans"][0]["scopeSpans"][0]["spans"])
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {"written": True, "path": str(target), "span_count": span_count}


def _post_otlp_json(
    target_url: str,
    payload: Dict[str, Any],
    *,
    item_count: int,
    count_key: str,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 3.0,
) -> Dict[str, Any]:
    url_ok, url_res = validate_outbound_http_url(target_url)
    if not url_ok:
        return {"ok": False, "endpoint": target_url, "error": f"unsafe_otlp_endpoint:{url_res}", count_key: 0}
    target_url = url_res
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers: Dict[str, str] = {"Content-Type": "application/json"}
    if headers:
        for k, v in headers.items():
            req_headers[str(k)] = str(v)

    req = urllib.request.Request(target_url, data=body, headers=req_headers, method="POST")
    try:
        with safe_urlopen(req, timeout=float(timeout)) as resp:
            raw_body = b""
            try:
                raw_body = resp.read()
            except Exception:
                raw_body = b""
            partial = None
            if raw_body:
                try:
                    parsed = json.loads(raw_body.decode("utf-8", errors="ignore"))
                    if isinstance(parsed, dict) and "partialSuccess" in parsed:
                        partial = parsed["partialSuccess"]
                except Exception:
                    partial = None
            out: Dict[str, Any] = {
                "ok": 200 <= int(resp.status) < 300,
                "status": int(resp.status),
                "endpoint": target_url,
                count_key: item_count,
            }
            if partial is not None:
                out["partial_success"] = partial
            return out
    except urllib.error.HTTPError as exc:
        retry_after_s: Optional[float] = None
        if int(exc.code) == 503 and exc.headers is not None:
            ra = exc.headers.get("Retry-After")
            if ra:
                try:
                    retry_after_s = max(0.0, float(ra.strip()))
                except (TypeError, ValueError):
                    retry_after_s = 5.0
            else:
                retry_after_s = 5.0
        out = {
            "ok": False,
            "status": int(exc.code),
            "endpoint": target_url,
            "error": str(exc),
            count_key: item_count,
        }
        if retry_after_s is not None:
            out["retry_after_s"] = retry_after_s
        return out
    except Exception as exc:
        return {"ok": False, "endpoint": target_url, "error": f"{type(exc).__name__}: {exc}", count_key: item_count}


def push_otlp_http(
    entries: Sequence[Dict[str, Any]],
    *,
    endpoint: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 3.0,
    service_name: Optional[str] = None,
    environment: Optional[str] = None,
) -> Dict[str, Any]:
    """Push OTLP GenAI trace spans via OTLP/HTTP JSON POST (`/v1/traces`); never raises."""
    raw_ep = str(endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not raw_ep:
        return {"ok": False, "error": "missing_otlp_endpoint", "span_count": 0}
    target_url = raw_ep if raw_ep.rstrip("/").endswith("/v1/traces") else f"{raw_ep.rstrip('/')}/v1/traces"
    payload = build_otlp_trace_payload(entries, service_name=service_name, environment=environment)
    span_count = len(payload["resourceSpans"][0]["scopeSpans"][0]["spans"])
    return _post_otlp_json(
        target_url,
        payload,
        item_count=span_count,
        count_key="span_count",
        headers=headers,
        timeout=timeout,
    )


def push_otlp_logs_http(
    entries: Sequence[Dict[str, Any]],
    *,
    endpoint: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 3.0,
    service_name: Optional[str] = None,
    environment: Optional[str] = None,
) -> Dict[str, Any]:
    """Push OTLP/JSON governance log records via POST `/v1/logs`; never raises."""
    raw_ep = str(endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not raw_ep:
        return {"ok": False, "error": "missing_otlp_endpoint", "log_count": 0}
    base = raw_ep.rstrip("/")
    if base.endswith("/v1/traces"):
        base = base[: -len("/v1/traces")]
    target_url = base if base.endswith("/v1/logs") else f"{base}/v1/logs"
    payload = build_otlp_logs_payload(entries, service_name=service_name, environment=environment)
    log_count = len(payload["resourceLogs"][0]["scopeLogs"][0]["logRecords"])
    return _post_otlp_json(
        target_url,
        payload,
        item_count=log_count,
        count_key="log_count",
        headers=headers,
        timeout=timeout,
    )
