"""Live OpenAI/Anthropic-Compatible Metareasoning Routing Proxy (100% pure stdlib).

Turns `MetaComputeRouter` into an end-to-end live HTTP model router sitting
between coding agents / orchestrators and LLM API upstreams:

  GET  /health
  POST /v1/chat/completions   (OpenAI Chat Completions format)
  POST /v1/messages           (Anthropic Messages format)

Every request runs deterministic pre-flight screening first (secret leak and
prompt/tool hazard checks). Allowed requests consult `MetaComputeRouter` to select
the minimum compute tier satisfying the risk floor (`local` / `specialist` /
`ensemble` / `frontier`), rewrite the upstream `model` and thinking/token budget,
forward to upstream (or a pluggable handler), and record empirical latency &
status outcomes back into `MetaComputeRouter` + `economics_ledger`.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple, Union
import uuid

from .mcp_security import detect_prompt_injection, safe_urlopen, validate_outbound_http_url
from .meta_compute_router import DEFAULT_TIERS, MetaComputeRouter
from .secrets import scrub_tool_output

_LOG = logging.getLogger(__name__)

UpstreamHandler = Callable[[str, Dict[str, Any], str], Tuple[int, Dict[str, Any]]]
StreamHandler = Callable[[str, Dict[str, Any], str], Tuple[int, Iterable[Union[bytes, str]]]]

DEFAULT_TIER_MODELS: Dict[str, str] = {
    "local": "qwen2.5-coder-7b-instruct",
    "specialist": "claude-haiku-4-5",
    "ensemble": "claude-sonnet-4-6",
    "frontier": "claude-opus-4-6",
}

DEFAULT_TIER_MAX_TOKENS: Dict[str, int] = {
    "local": 1024,
    "specialist": 2048,
    "ensemble": 4096,
    "frontier": 8192,
}


@dataclass
class TierUpstreamConfig:
    """Per-tier upstream provider endpoint and API dialect configuration."""

    base_url: str = ""
    api_key: str = ""
    dialect: str = "auto"  # "openai" | "anthropic" | "auto"


@dataclass
class MetaRoutingProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8769
    upstream_base_url: str = ""
    upstream_api_key: str = ""
    tier_models: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TIER_MODELS))
    tier_max_tokens: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIER_MAX_TOKENS))
    tier_upstreams: Dict[str, TierUpstreamConfig] = field(default_factory=dict)
    ledger_path: Optional[str] = None
    proxy_host_label: str = "meta-proxy"
    timeout_sec: float = 30.0
    max_pending_turns: int = 2048
    auth_token: Optional[str] = None
    allow_unauthenticated_local: bool = False
    relay_client_auth_headers: bool = False
    gate_outbound_tool_calls: bool = False
    blocked_tool_mode: str = "rewrite"  # "rewrite" | "reject"
    sanitize_inbound_tool_results: bool = True
    allowed_tools: Optional[Tuple[str, ...]] = None
    enable_epistemic_context_compiler: bool = False
    epistemic_capacity_bytes: int = 32768
    epistemic_reserve_bytes: int = 2048
    enable_early_stream_veto: bool = False
    max_reasoning_spiral_ratio: float = 0.72


MAX_STREAM_TOOL_ARGS_BYTES = 256 * 1024


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_host(host: str) -> bool:
    return str(host or "").strip().strip("[]").lower() in _LOOPBACK_HOSTS


@dataclass
class _PendingTurn:
    context: str
    tier: str
    model_id: str
    latency_ms: float
    session_id: str
    initial_success: bool = True
    view_digest: str = ""
    state_digest: str = ""


def _extract_prompt_text(body: Mapping[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(body.get("system"), str):
        parts.append(body["system"])
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
    if isinstance(body.get("prompt"), str):
        parts.append(body["prompt"])
    return "\n".join(parts)


def classify_request_context_and_risk(body: Mapping[str, Any]) -> Tuple[str, str, str, str]:
    """Deterministically screen an LLM request and return `(gate_decision, reason, context, risk)`."""
    meta = body.get("aetheris_meta") if isinstance(body.get("aetheris_meta"), Mapping) else {}
    context = str(meta.get("context") or body.get("task_context") or "general").strip() or "general"
    explicit_risk = str(meta.get("risk") or "").strip().lower()

    text = _extract_prompt_text(body)
    sec = scrub_tool_output(text)
    if sec.get("secrets_found"):
        return "deny", f"secret_egress_blocked:{','.join(sec.get('secret_types') or [])}", context, "high"

    inj = detect_prompt_injection(text)
    if inj.get("injection_detected"):
        sev = str(inj.get("severity") or "medium").lower()
        if sev == "high":
            return "deny", f"prompt_injection_blocked:{','.join(inj.get('findings') or [])}", context, "high"
        return "escalate", f"prompt_injection_escalate:{','.join(inj.get('findings') or [])}", context, "high"

    if explicit_risk in {"low", "medium", "high"}:
        risk = explicit_risk
    elif isinstance(body.get("tools"), list) and len(body["tools"]) > 0:
        risk = "medium"
    elif len(text) > 12000:
        risk = "high"
    else:
        risk = "low"
    return "allow", "clean", context, risk


def _path_dialect(path: str) -> str:
    return "anthropic" if path.split("?", 1)[0].rstrip("/") == "/v1/messages" else "openai"


def _dialect_path(dialect: str) -> str:
    return "/v1/messages" if dialect == "anthropic" else "/v1/chat/completions"


def _resolve_tier_upstream(config: MetaRoutingProxyConfig, tier: str) -> TierUpstreamConfig:
    override = config.tier_upstreams.get(tier)
    if override is not None:
        dialect = (override.dialect or "auto").strip().lower()
        if dialect not in {"openai", "anthropic", "auto"}:
            dialect = "auto"
        return TierUpstreamConfig(
            base_url=override.base_url or config.upstream_base_url,
            api_key=override.api_key or config.upstream_api_key,
            dialect=dialect,
        )
    return TierUpstreamConfig(
        base_url=config.upstream_base_url,
        api_key=config.upstream_api_key,
        dialect="auto",
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def translate_request_payload(
    payload: Mapping[str, Any],
    src_dialect: str,
    dst_dialect: str,
) -> Dict[str, Any]:
    """Translate an LLM request body (including tool definitions/history) between OpenAI and Anthropic."""
    if dst_dialect == "auto" or src_dialect == dst_dialect:
        return dict(payload)

    out: Dict[str, Any] = {}
    if "model" in payload:
        out["model"] = payload["model"]
    for key in ("temperature", "top_p", "stream"):
        if key in payload:
            out[key] = payload[key]

    if src_dialect == "openai" and dst_dialect == "anthropic":
        sys_parts: list[str] = []
        if isinstance(payload.get("system"), str) and payload["system"]:
            sys_parts.append(payload["system"])
        msgs: list[Dict[str, Any]] = []
        for msg in payload.get("messages") or []:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "user")
            content = msg.get("content")
            if role == "system":
                txt = _content_to_text(content)
                if txt:
                    sys_parts.append(txt)
                continue
            if role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": str(msg.get("tool_call_id") or ""),
                    "content": _content_to_text(content),
                }
                if msgs and msgs[-1].get("role") == "user" and isinstance(msgs[-1].get("content"), list):
                    msgs[-1]["content"].append(tool_block)
                else:
                    msgs.append({"role": "user", "content": [tool_block]})
                continue
            if role == "assistant" and isinstance(msg.get("tool_calls"), list):
                blocks: list[Dict[str, Any]] = []
                txt = _content_to_text(content)
                if txt:
                    blocks.append({"type": "text", "text": txt})
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    raw_args = fn.get("arguments")
                    parsed_args: Any = {}
                    if isinstance(raw_args, Mapping):
                        parsed_args = dict(raw_args)
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            parsed_args = json.loads(raw_args)
                        except Exception:
                            parsed_args = {"raw": raw_args}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or ""),
                            "name": str(fn.get("name") or tc.get("name") or ""),
                            "input": parsed_args if isinstance(parsed_args, Mapping) else {"value": parsed_args},
                        }
                    )
                msgs.append({"role": "assistant", "content": blocks or ""})
                continue
            if isinstance(content, list):
                blocks = [
                    {"type": "text", "text": b["text"]}
                    for b in content
                    if isinstance(b, Mapping) and isinstance(b.get("text"), str)
                ]
                msgs.append({"role": role, "content": blocks or _content_to_text(content)})
            else:
                msgs.append({"role": role, "content": _content_to_text(content)})
        if sys_parts:
            out["system"] = "\n".join(sys_parts)
        out["messages"] = msgs
        out["max_tokens"] = int(payload.get("max_tokens") or 1024)
        if "stop" in payload:
            stop = payload["stop"]
            out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        if isinstance(payload.get("tools"), list):
            ant_tools: list[Dict[str, Any]] = []
            for t in payload["tools"]:
                if not isinstance(t, Mapping):
                    continue
                fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                ant_tools.append(
                    {
                        "name": name,
                        "description": str(fn.get("description") or ""),
                        "input_schema": dict(fn.get("parameters") or {"type": "object", "properties": {}}),
                    }
                )
            if ant_tools:
                out["tools"] = ant_tools
        if "tool_choice" in payload:
            tc_val = payload["tool_choice"]
            if tc_val == "auto":
                out["tool_choice"] = {"type": "auto"}
            elif tc_val == "required":
                out["tool_choice"] = {"type": "any"}
            elif isinstance(tc_val, Mapping):
                fn = tc_val.get("function") if isinstance(tc_val.get("function"), Mapping) else {}
                if fn.get("name"):
                    out["tool_choice"] = {"type": "tool", "name": str(fn["name"])}
        return out

    if src_dialect == "anthropic" and dst_dialect == "openai":
        msgs = []
        if "system" in payload:
            sys_txt = _content_to_text(payload["system"])
            if sys_txt:
                msgs.append({"role": "system", "content": sys_txt})
        for msg in payload.get("messages") or []:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "user")
            content = msg.get("content")
            if isinstance(content, list):
                text_parts: list[str] = []
                tool_calls: list[Dict[str, Any]] = []
                tool_results: list[Dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, Mapping):
                        continue
                    btype = str(blk.get("type") or "")
                    if btype == "text" and isinstance(blk.get("text"), str):
                        text_parts.append(blk["text"])
                    elif btype == "tool_use":
                        tool_calls.append(
                            {
                                "id": str(blk.get("id") or ""),
                                "type": "function",
                                "function": {
                                    "name": str(blk.get("name") or ""),
                                    "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                                },
                            }
                        )
                    elif btype == "tool_result":
                        tool_results.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(blk.get("tool_use_id") or ""),
                                "content": _content_to_text(blk.get("content")) if not isinstance(blk.get("content"), str) else blk["content"],
                            }
                        )
                if role == "assistant" and tool_calls:
                    m_obj: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None, "tool_calls": tool_calls}
                    msgs.append(m_obj)
                elif tool_results:
                    if text_parts:
                        msgs.append({"role": role, "content": "\n".join(text_parts)})
                    msgs.extend(tool_results)
                else:
                    msgs.append({"role": role, "content": _content_to_text(content)})
            else:
                msgs.append({"role": role, "content": _content_to_text(content)})
        out["messages"] = msgs
        if "max_tokens" in payload:
            out["max_tokens"] = payload["max_tokens"]
        if "stop_sequences" in payload:
            out["stop"] = payload["stop_sequences"]
        if isinstance(payload.get("tools"), list):
            oai_tools: list[Dict[str, Any]] = []
            for t in payload["tools"]:
                if not isinstance(t, Mapping) or not t.get("name"):
                    continue
                oai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or ""),
                            "parameters": dict(t.get("input_schema") or {"type": "object", "properties": {}}),
                        },
                    }
                )
            if oai_tools:
                out["tools"] = oai_tools
        if "tool_choice" in payload:
            tc_val = payload["tool_choice"]
            if isinstance(tc_val, Mapping):
                tt = str(tc_val.get("type") or "")
                if tt == "auto":
                    out["tool_choice"] = "auto"
                elif tt == "any":
                    out["tool_choice"] = "required"
                elif tt == "tool" and tc_val.get("name"):
                    out["tool_choice"] = {"type": "function", "function": {"name": str(tc_val["name"])}}
        return out

    return dict(payload)


def translate_response_payload(
    payload: Mapping[str, Any],
    src_dialect: str,
    dst_dialect: str,
) -> Dict[str, Any]:
    """Translate a non-streaming LLM response body (including tool calls) between Anthropic and OpenAI formats."""
    if src_dialect == dst_dialect or "error" in payload:
        return dict(payload)

    if src_dialect == "anthropic" and dst_dialect == "openai":
        text = _content_to_text(payload.get("content"))
        tool_calls: list[Dict[str, Any]] = []
        if isinstance(payload.get("content"), list):
            for blk in payload["content"]:
                if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(blk.get("id") or ""),
                            "type": "function",
                            "function": {
                                "name": str(blk.get("name") or ""),
                                "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
        stop_reason = str(payload.get("stop_reason") or "stop")
        finish_reason = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}.get(stop_reason, stop_reason)
        usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        msg_obj: Dict[str, Any] = {"role": "assistant", "content": text if (text or not tool_calls) else None}
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls
        return {
            "id": payload.get("id") or "chatcmpl-proxy",
            "object": "chat.completion",
            "model": payload.get("model") or "",
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
        }

    if src_dialect == "openai" and dst_dialect == "anthropic":
        choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
        first = choices[0] if choices and isinstance(choices[0], Mapping) else {}
        msg = first.get("message") if isinstance(first.get("message"), Mapping) else {}
        text = _content_to_text(msg.get("content"))
        blocks: list[Dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        if isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                raw_args = fn.get("arguments")
                parsed_args: Any = {}
                if isinstance(raw_args, Mapping):
                    parsed_args = dict(raw_args)
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = {"raw": raw_args}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_args if isinstance(parsed_args, Mapping) else {"value": parsed_args},
                    }
                )
        if not blocks:
            blocks.append({"type": "text", "text": ""})
        finish = str(first.get("finish_reason") or "end_turn")
        stop_reason = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(finish, finish)
        usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return {
            "id": payload.get("id") or "msg_proxy",
            "type": "message",
            "role": "assistant",
            "model": payload.get("model") or "",
            "content": blocks,
            "stop_reason": stop_reason,
            "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
        }

    return dict(payload)


def _format_sse(data: Any, event: Optional[str] = None) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    if event:
        return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
    return f"data: {payload}\n\n".encode("utf-8")


def _translate_sse_event(
    event_name: Optional[str],
    data_str: str,
    src_dialect: str,
    dst_dialect: str,
    state: Dict[str, Any],
) -> list[bytes]:
    if data_str == "[DONE]":
        if src_dialect == "openai" and dst_dialect == "anthropic" and not state.get("stopped"):
            state["stopped"] = True
            return [_format_sse({"type": "message_stop"}, event="message_stop")]
        return [_format_sse("[DONE]")]

    try:
        obj = json.loads(data_str)
    except Exception:
        return []
    if not isinstance(obj, Mapping):
        return []

    if src_dialect == "anthropic" and dst_dialect == "openai":
        ev_type = str(obj.get("type") or event_name or "")
        if ev_type == "message_start":
            msg = obj.get("message") if isinstance(obj.get("message"), Mapping) else {}
            state["id"] = msg.get("id") or state.get("id", "chatcmpl-proxy")
            state["model"] = msg.get("model") or state.get("model", "")
            usage = msg.get("usage") if isinstance(msg.get("usage"), Mapping) else {}
            state["input_tokens"] = int(usage.get("input_tokens") or 0)
            return [
                _format_sse(
                    {
                        "id": state["id"],
                        "object": "chat.completion.chunk",
                        "model": state["model"],
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                )
            ]
        if ev_type == "content_block_start":
            blk = obj.get("content_block") if isinstance(obj.get("content_block"), Mapping) else {}
            if blk.get("type") == "tool_use":
                idx = int(obj.get("index") or 0)
                return [
                    _format_sse(
                        {
                            "id": state.get("id", "chatcmpl-proxy"),
                            "object": "chat.completion.chunk",
                            "model": state.get("model", ""),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": str(blk.get("id") or ""),
                                                "type": "function",
                                                "function": {"name": str(blk.get("name") or ""), "arguments": ""},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                ]
            return []
        if ev_type == "content_block_delta":
            delta = obj.get("delta") if isinstance(obj.get("delta"), Mapping) else {}
            if delta.get("type") == "text_delta":
                return [
                    _format_sse(
                        {
                            "id": state.get("id", "chatcmpl-proxy"),
                            "object": "chat.completion.chunk",
                            "model": state.get("model", ""),
                            "choices": [
                                {"index": 0, "delta": {"content": str(delta.get("text") or "")}, "finish_reason": None}
                            ],
                        }
                    )
                ]
            if delta.get("type") == "input_json_delta":
                idx = int(obj.get("index") or 0)
                return [
                    _format_sse(
                        {
                            "id": state.get("id", "chatcmpl-proxy"),
                            "object": "chat.completion.chunk",
                            "model": state.get("model", ""),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {"index": idx, "function": {"arguments": str(delta.get("partial_json") or "")}}
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                ]
            return []
        if ev_type == "message_delta":
            delta = obj.get("delta") if isinstance(obj.get("delta"), Mapping) else {}
            stop_reason = str(delta.get("stop_reason") or "stop")
            finish_reason = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}.get(stop_reason, stop_reason)
            usage = obj.get("usage") if isinstance(obj.get("usage"), Mapping) else {}
            out_tok = int(usage.get("output_tokens") or 0)
            in_tok = int(state.get("input_tokens") or 0)
            return [
                _format_sse(
                    {
                        "id": state.get("id", "chatcmpl-proxy"),
                        "object": "chat.completion.chunk",
                        "model": state.get("model", ""),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": in_tok,
                            "completion_tokens": out_tok,
                            "total_tokens": in_tok + out_tok,
                        },
                    }
                )
            ]
        if ev_type == "message_stop":
            state["stopped"] = True
            return [_format_sse("[DONE]")]
        if ev_type == "error":
            return [_format_sse(obj)]
        return []

    if src_dialect == "openai" and dst_dialect == "anthropic":
        if "error" in obj:
            return [_format_sse(obj, event="error")]
        out_events: list[bytes] = []
        if not state.get("started"):
            state["started"] = True
            state["id"] = obj.get("id") or "msg_proxy"
            state["model"] = obj.get("model") or ""
            out_events.append(
                _format_sse(
                    {
                        "type": "message_start",
                        "message": {
                            "id": state["id"],
                            "type": "message",
                            "role": "assistant",
                            "model": state["model"],
                            "content": [],
                            "usage": {"input_tokens": 0, "output_tokens": 0},
                        },
                    },
                    event="message_start",
                )
            )
            out_events.append(
                _format_sse(
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    event="content_block_start",
                )
            )
        choices = obj.get("choices") if isinstance(obj.get("choices"), list) else []
        if choices and isinstance(choices[0], Mapping):
            delta = choices[0].get("delta") if isinstance(choices[0].get("delta"), Mapping) else {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                out_events.append(
                    _format_sse(
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": delta["content"]},
                        },
                        event="content_block_delta",
                    )
                )
            if isinstance(delta.get("tool_calls"), list):
                for tc in delta["tool_calls"]:
                    if not isinstance(tc, Mapping):
                        continue
                    tc_idx = int(tc.get("index") or 0) + 1
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    seen_tc = state.setdefault("tool_indices", set())
                    if tc_idx not in seen_tc:
                        seen_tc.add(tc_idx)
                        out_events.append(
                            _format_sse(
                                {
                                    "type": "content_block_start",
                                    "index": tc_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": str(tc.get("id") or f"toolu_{tc_idx}"),
                                        "name": str(fn.get("name") or ""),
                                        "input": {},
                                    },
                                },
                                event="content_block_start",
                            )
                        )
                    partial = fn.get("arguments")
                    if isinstance(partial, str) and partial:
                        out_events.append(
                            _format_sse(
                                {
                                    "type": "content_block_delta",
                                    "index": tc_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": partial},
                                },
                                event="content_block_delta",
                            )
                        )
            finish = choices[0].get("finish_reason")
            if finish:
                stop_reason = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(str(finish), str(finish))
                usage = obj.get("usage") if isinstance(obj.get("usage"), Mapping) else {}
                out_tok = int(usage.get("completion_tokens") or 0)
                out_events.append(
                    _format_sse({"type": "content_block_stop", "index": 0}, event="content_block_stop")
                )
                out_events.append(
                    _format_sse(
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": out_tok},
                        },
                        event="message_delta",
                    )
                )
        return out_events

    return [_format_sse(obj, event=event_name)]


def _build_upstream_request(
    upstream: TierUpstreamConfig,
    path: str,
    payload: Mapping[str, Any],
    incoming_headers: Mapping[str, str],
    *,
    relay_client_auth_headers: bool = False,
) -> Tuple[Optional[urllib.request.Request], Optional[Tuple[int, Dict[str, Any]]]]:
    base = str(upstream.base_url or "").strip().rstrip("/")
    if not base:
        return None, (
            HTTPStatus.BAD_GATEWAY,
            {"error": {"type": "no_upstream_configured", "message": "Set --upstream-url or AETHERIS_UPSTREAM_URL."}},
        )
    target_url = f"{base}{path}"
    url_ok, url_res = validate_outbound_http_url(target_url)
    if not url_ok:
        return None, (
            HTTPStatus.BAD_REQUEST,
            {"error": {"type": "unsafe_upstream_url", "message": f"Blocked unsafe upstream URL ({url_res})."}},
        )
    data = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req_headers: Dict[str, str] = {"Content-Type": "application/json"}
    if path.rstrip("/") == "/v1/messages":
        req_headers.setdefault("anthropic-version", "2023-06-01")
    if upstream.api_key:
        req_headers["Authorization"] = f"Bearer {upstream.api_key}"
        req_headers["x-api-key"] = upstream.api_key
    elif relay_client_auth_headers:
        for k, v in incoming_headers.items():
            kl = k.lower()
            if kl in {"authorization", "x-api-key", "anthropic-version"}:
                req_headers[k] = v
    else:
        for k, v in incoming_headers.items():
            if k.lower() == "anthropic-version":
                req_headers[k] = v
    return urllib.request.Request(url_res, data=data, headers=req_headers, method="POST"), None


def _tool_def_sort_key(tool: Any) -> str:
    if isinstance(tool, Mapping):
        if isinstance(tool.get("function"), Mapping) and tool["function"].get("name"):
            return str(tool["function"]["name"])
        if tool.get("name"):
            return str(tool["name"])
    return ""


def _wrap_untrusted_tool_output(text: str) -> str:
    if "<untrusted_tool_output>" in text and "</untrusted_tool_output>" in text:
        return text
    return f"<untrusted_tool_output>\n{text}\n</untrusted_tool_output>"


def sanitize_inbound_tool_results(
    payload: Mapping[str, Any],
    *,
    dialect: str,
    session_id: str = "proxy",
    taint_lattice: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Redact secrets, spotlight injections, and ingest IFC taint from inbound tool results."""
    stats = {"redactions": 0, "injections": 0, "tainted": 0}
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return dict(payload), stats

    def _scrub_and_frame(raw_text: str, tool_name: str) -> str:
        nonlocal stats
        sec = scrub_tool_output(raw_text)
        cleaned = str(sec.get("redacted_text", raw_text))
        if sec.get("secrets_found"):
            stats["redactions"] += 1
        inj = detect_prompt_injection(cleaned)
        if inj.get("injection_detected"):
            stats["injections"] += 1
            cleaned = _wrap_untrusted_tool_output(cleaned)
            try:
                lat = taint_lattice
                if lat is None:
                    from .ifc_journal import IFCTaintLattice

                    lat = IFCTaintLattice()
                lat.observe_post_tool(
                    session_id,
                    tool_name or "tool_result",
                    tool_output=raw_text,
                    source="external_tool_result",
                )
                stats["tainted"] += 1
            except Exception as exc:
                _LOG.debug("IFC observe_post_tool skipped: %s", exc)
        return cleaned

    new_msgs = []
    mutated = False
    for msg in msgs:
        if not isinstance(msg, Mapping):
            new_msgs.append(msg)
            continue
        if dialect == "openai" and str(msg.get("role") or "") == "tool":
            content = msg.get("content")
            tool_name = str(msg.get("name") or msg.get("tool_call_id") or "tool")
            if isinstance(content, str):
                cleaned = _scrub_and_frame(content, tool_name)
                if cleaned != content:
                    m_copy = dict(msg)
                    m_copy["content"] = cleaned
                    new_msgs.append(m_copy)
                    mutated = True
                    continue
            elif isinstance(content, list):
                new_parts = []
                part_mut = False
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        orig_t = part["text"]
                        cleaned_t = _scrub_and_frame(orig_t, tool_name)
                        if cleaned_t != orig_t:
                            p_copy = dict(part)
                            p_copy["text"] = cleaned_t
                            new_parts.append(p_copy)
                            part_mut = True
                            continue
                    new_parts.append(part)
                if part_mut:
                    m_copy = dict(msg)
                    m_copy["content"] = new_parts
                    new_msgs.append(m_copy)
                    mutated = True
                    continue
        elif dialect == "anthropic" and isinstance(msg.get("content"), list):
            new_blocks = []
            blk_mut = False
            for blk in msg["content"]:
                if isinstance(blk, Mapping) and blk.get("type") == "tool_result":
                    t_name = str(blk.get("tool_use_id") or "tool_result")
                    bc = blk.get("content")
                    if isinstance(bc, str):
                        cleaned = _scrub_and_frame(bc, t_name)
                        if cleaned != bc:
                            b_copy = dict(blk)
                            b_copy["content"] = cleaned
                            new_blocks.append(b_copy)
                            blk_mut = True
                            continue
                    elif isinstance(bc, list):
                        new_sub = []
                        sub_mut = False
                        for sub in bc:
                            if isinstance(sub, Mapping) and isinstance(sub.get("text"), str):
                                orig_t = sub["text"]
                                cleaned_t = _scrub_and_frame(orig_t, t_name)
                                if cleaned_t != orig_t:
                                    s_copy = dict(sub)
                                    s_copy["text"] = cleaned_t
                                    new_sub.append(s_copy)
                                    sub_mut = True
                                    continue
                            new_sub.append(sub)
                        if sub_mut:
                            b_copy = dict(blk)
                            b_copy["content"] = new_sub
                            new_blocks.append(b_copy)
                            blk_mut = True
                            continue
                new_blocks.append(blk)
            if blk_mut:
                m_copy = dict(msg)
                m_copy["content"] = new_blocks
                new_msgs.append(m_copy)
                mutated = True
                continue
        new_msgs.append(msg)

    out = dict(payload)
    if mutated:
        out["messages"] = new_msgs
    return out, stats


def apply_cache_preserving_tool_mask(
    payload: Mapping[str, Any],
    *,
    dialect: str,
    allowed_tools: Optional[Sequence[str]],
) -> Dict[str, Any]:
    """Keep `tools[]` byte-stable for KV-cache hits while appending a compact tail allowlist reminder."""
    out = dict(payload)
    if isinstance(out.get("tools"), list):
        out["tools"] = sorted(out["tools"], key=_tool_def_sort_key)
    if allowed_tools is None:
        return out
    clean_allowed = sorted({str(t).strip() for t in allowed_tools if str(t).strip()})
    note = (
        "[Aetheris tool mask] Only these tools are permitted in this phase: "
        + (", ".join(clean_allowed) if clean_allowed else "(none)")
        + "."
    )
    msgs = list(out.get("messages")) if isinstance(out.get("messages"), list) else []
    if dialect == "anthropic":
        msgs.append({"role": "user", "content": [{"type": "text", "text": note}]})
    else:
        msgs.append({"role": "system", "content": note})
    out["messages"] = msgs
    return out


def gate_response_tool_calls(
    response_payload: Mapping[str, Any],
    *,
    dialect: str,
    session_id: str = "proxy",
    profile: str = "strict",
    cwd: Optional[str] = None,
    blocked_tool_mode: str = "rewrite",
    allowed_tools: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Any], list[Dict[str, Any]]]:
    """Screen model-emitted tool calls in OpenAI/Anthropic responses via `evaluate_hook_payload`."""
    from ..hook import evaluate_hook_payload
    from .repair_hints import generate_repair_hint

    out = dict(response_payload)
    blocked: list[Dict[str, Any]] = []
    mode = str(blocked_tool_mode or "rewrite").strip().lower()
    allowed_set = (
        {str(t).strip() for t in allowed_tools if str(t).strip()}
        if allowed_tools is not None
        else None
    )

    def _check_call(name: str, args: Any) -> Optional[Dict[str, Any]]:
        if allowed_set is not None and name not in allowed_set:
            return {
                "tool": name,
                "decision": "deny",
                "reason_code": "tool_narrowing_violation",
                "label": f"Tool '{name}' is outside the active allowed_tools mask",
                "repair_hint": f"Use one of: {', '.join(sorted(allowed_set)) or '(none)'}.",
            }
        args_dict = args if isinstance(args, dict) else {"raw": str(args)}
        payload: Dict[str, Any] = {
            "session_id": session_id,
            "tool_name": name,
            "tool_input": args_dict,
        }
        if cwd:
            payload["cwd"] = cwd
        verdict = evaluate_hook_payload(payload, profile=profile, host="generic")
        dec = str(verdict.get("decision") or "allow").strip().lower()
        if dec in ("deny", "escalate"):
            hint = generate_repair_hint(payload, verdict)
            return {
                "tool": name,
                "decision": dec,
                "reason_code": str(verdict.get("reason_code") or "policy_blocked"),
                "label": str(verdict.get("label") or "Blocked by Aetheris policy"),
                "repair_hint": str(hint.get("message") or hint.get("suggestion") or ""),
            }
        return None

    if dialect == "anthropic" and isinstance(out.get("content"), list):
        kept_blocks = []
        removed_any = False
        for blk in out["content"]:
            if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                name = str(blk.get("name") or "")
                b_info = _check_call(name, blk.get("input") or {})
                if b_info is not None:
                    blocked.append(b_info)
                    removed_any = True
                    continue
            kept_blocks.append(blk)
        if removed_any:
            if mode == "reject":
                return (
                    {"error": {"type": "aetheris_tool_call_blocked", "blocked": blocked}},
                    blocked,
                )
            msg_lines = [
                f"[Aetheris blocked tool '{b['tool']}' ({b['reason_code']}): {b['label']}]"
                + (f" Hint: {b['repair_hint']}" if b["repair_hint"] else "")
                for b in blocked
            ]
            kept_blocks.append({"type": "text", "text": "\n".join(msg_lines)})
            out["content"] = kept_blocks
            if not any(isinstance(b, Mapping) and b.get("type") == "tool_use" for b in kept_blocks):
                out["stop_reason"] = "end_turn"
    elif dialect == "openai" and isinstance(out.get("choices"), list):
        new_choices = []
        removed_any = False
        for ch in out["choices"]:
            if not isinstance(ch, Mapping):
                new_choices.append(ch)
                continue
            ch_copy = dict(ch)
            msg = ch.get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("tool_calls"), list):
                msg_copy = dict(msg)
                kept_calls = []
                ch_blocked = []
                for tc in msg["tool_calls"]:
                    if not isinstance(tc, Mapping):
                        kept_calls.append(tc)
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    parsed_args: Any = {}
                    if isinstance(raw_args, Mapping):
                        parsed_args = dict(raw_args)
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            parsed_args = json.loads(raw_args)
                        except ValueError:
                            parsed_args = {"raw": raw_args}
                    b_info = _check_call(name, parsed_args)
                    if b_info is not None:
                        blocked.append(b_info)
                        ch_blocked.append(b_info)
                        removed_any = True
                        continue
                    kept_calls.append(tc)
                if ch_blocked:
                    note = "\n".join(
                        f"[Aetheris blocked tool '{b['tool']}' ({b['reason_code']}): {b['label']}]"
                        + (f" Hint: {b['repair_hint']}" if b["repair_hint"] else "")
                        for b in ch_blocked
                    )
                    existing = str(msg_copy.get("content") or "").strip()
                    msg_copy["content"] = f"{existing}\n{note}".strip() if existing else note
                    if kept_calls:
                        msg_copy["tool_calls"] = kept_calls
                    else:
                        msg_copy.pop("tool_calls", None)
                        ch_copy["finish_reason"] = "stop"
                ch_copy["message"] = msg_copy
            new_choices.append(ch_copy)
        if removed_any:
            if mode == "reject":
                return (
                    {"error": {"type": "aetheris_tool_call_blocked", "blocked": blocked}},
                    blocked,
                )
            out["choices"] = new_choices

    return out, blocked


def _format_blocked_note(blocked: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"[Aetheris blocked tool '{b['tool']}' ({b['reason_code']}): {b['label']}]"
        + (f" Hint: {b['repair_hint']}" if b.get("repair_hint") else "")
        for b in blocked
    )


class StreamingToolCallAccumulator:
    """Zero-TTFT selective SSE gate: streams prose immediately, buffers & gates tool calls."""

    def __init__(
        self,
        *,
        dialect: str,
        session_id: str = "proxy",
        profile: str = "strict",
        cwd: Optional[str] = None,
        blocked_tool_mode: str = "rewrite",
        allowed_tools: Optional[Sequence[str]] = None,
        max_args_bytes: int = MAX_STREAM_TOOL_ARGS_BYTES,
        enable_early_stream_veto: bool = False,
        max_reasoning_spiral_ratio: float = 0.72,
    ) -> None:
        self.dialect = str(dialect or "openai").strip().lower()
        self.session_id = session_id
        self.profile = profile
        self.cwd = cwd
        self.blocked_tool_mode = str(blocked_tool_mode or "rewrite").strip().lower()
        self.allowed_tools = tuple(allowed_tools) if allowed_tools is not None else None
        self.max_args_bytes = max(1024, int(max_args_bytes))
        self.enable_early_stream_veto = bool(enable_early_stream_veto)
        self.max_reasoning_spiral_ratio = float(max_reasoning_spiral_ratio)
        self._spiral_breaker: Optional[Any] = None
        if self.enable_early_stream_veto:
            from .streaming_prefix_interceptor import ReasoningSpiralBreaker

            self._spiral_breaker = ReasoningSpiralBreaker(
                max_repetition_ratio=self.max_reasoning_spiral_ratio
            )

        self.blocked_calls: list[Dict[str, Any]] = []
        self.emitted_allowed_tool: bool = False
        self.had_veto: bool = False
        self.rejected: bool = False
        self._anth_blocks: Dict[int, Dict[str, Any]] = {}
        self._oai_calls: Dict[int, Dict[str, Any]] = {}
        self._oai_model: str = ""
        self._oai_id: str = "chatcmpl-proxy"

    def _gate_single(self, name: str, raw_args: str, *, overflow: bool = False) -> Tuple[bool, list[Dict[str, Any]]]:
        if overflow:
            return False, [
                {
                    "tool": name,
                    "decision": "deny",
                    "reason_code": "stream_tool_args_overflow",
                    "label": f"Streamed tool arguments exceeded {self.max_args_bytes} bytes (fail-closed)",
                    "repair_hint": "Reduce tool argument payload size.",
                }
            ]
        parsed: Any = {}
        if raw_args.strip():
            try:
                parsed = json.loads(raw_args)
            except ValueError:
                parsed = {"raw": raw_args}
        if self.dialect == "anthropic":
            fake = {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "stream_check",
                        "name": name,
                        "input": parsed if isinstance(parsed, dict) else {"raw": str(parsed)},
                    }
                ]
            }
        else:
            fake = {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "stream_check",
                                    "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(parsed)},
                                }
                            ],
                        },
                    }
                ]
            }
        _, blocked = gate_response_tool_calls(
            fake,
            dialect=self.dialect,
            session_id=self.session_id,
            profile=self.profile,
            cwd=self.cwd,
            blocked_tool_mode="rewrite",
            allowed_tools=self.allowed_tools,
        )
        return (len(blocked) == 0), blocked

    def _flush_anth_block(self, idx: int) -> list[bytes]:
        blk = self._anth_blocks.pop(idx, None)
        if blk is None:
            return []
        ok, blocked = self._gate_single(blk["name"], "".join(blk["parts"]), overflow=blk["overflow"])
        if ok:
            self.emitted_allowed_tool = True
            return list(blk["events"])
        self.blocked_calls.extend(blocked)
        self.had_veto = True
        if self.blocked_tool_mode == "reject":
            self.rejected = True
            return [
                _format_sse(
                    {"type": "error", "error": {"type": "aetheris_tool_call_blocked", "blocked": blocked}},
                    event="error",
                )
            ]
        note = _format_blocked_note(blocked)
        return [
            _format_sse(
                {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}},
                event="content_block_start",
            ),
            _format_sse(
                {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": note}},
                event="content_block_delta",
            ),
            _format_sse({"type": "content_block_stop", "index": idx}, event="content_block_stop"),
        ]

    def _flush_oai_calls(self) -> Tuple[list[bytes], bool]:
        """Flush buffered OpenAI tool calls; return `(sse_events, suppressed_all)`."""
        if not self._oai_calls:
            return [], False
        out: list[bytes] = []
        vetoed: list[Dict[str, Any]] = []
        allowed_count = 0
        for idx in sorted(self._oai_calls):
            entry = self._oai_calls.pop(idx)
            ok, blocked = self._gate_single(entry["name"], "".join(entry["parts"]), overflow=entry["overflow"])
            if ok:
                allowed_count += 1
                self.emitted_allowed_tool = True
                out.extend(entry["events"])
            else:
                vetoed.extend(blocked)
                self.blocked_calls.extend(blocked)
                self.had_veto = True
        if vetoed:
            if self.blocked_tool_mode == "reject":
                self.rejected = True
                return (
                    [_format_sse({"error": {"type": "aetheris_tool_call_blocked", "blocked": vetoed}})],
                    True,
                )
            note = _format_blocked_note(vetoed)
            out.append(
                _format_sse(
                    {
                        "id": self._oai_id,
                        "object": "chat.completion.chunk",
                        "model": self._oai_model,
                        "choices": [{"index": 0, "delta": {"content": note}, "finish_reason": None}],
                    }
                )
            )
        return out, (allowed_count == 0 and bool(vetoed))

    def process_event(self, event_name: Optional[str], data_str: str) -> list[bytes]:
        if self.rejected:
            return []
        if data_str == "[DONE]":
            out: list[bytes] = []
            if self.dialect == "openai":
                flushed, _ = self._flush_oai_calls()
                out.extend(flushed)
            else:
                for idx in sorted(list(self._anth_blocks)):
                    out.extend(self._flush_anth_block(idx))
            if not self.rejected:
                out.append(_format_sse("[DONE]"))
            return out

        try:
            obj = json.loads(data_str)
        except ValueError:
            return [_format_sse(data_str, event=event_name)]
        if not isinstance(obj, Mapping):
            return [_format_sse(data_str, event=event_name)]

        if self.dialect == "anthropic":
            etype = str(obj.get("type") or event_name or "")
            if etype == "content_block_start":
                cb = obj.get("content_block")
                if isinstance(cb, Mapping) and cb.get("type") == "tool_use":
                    idx = int(obj.get("index") or 0)
                    init_input = cb.get("input")
                    init_parts: list[str] = []
                    if isinstance(init_input, Mapping) and init_input:
                        init_parts.append(json.dumps(init_input, ensure_ascii=False))
                    self._anth_blocks[idx] = {
                        "id": str(cb.get("id") or ""),
                        "name": str(cb.get("name") or ""),
                        "parts": init_parts,
                        "bytes": sum(len(p.encode("utf-8")) for p in init_parts),
                        "overflow": False,
                        "events": [_format_sse(dict(obj), event=event_name or "content_block_start")],
                    }
                    return []
            elif etype == "content_block_delta":
                idx = int(obj.get("index") or 0)
                if idx in self._anth_blocks:
                    blk = self._anth_blocks[idx]
                    delta = obj.get("delta") if isinstance(obj.get("delta"), Mapping) else {}
                    pj = delta.get("partial_json")
                    if isinstance(pj, str):
                        # If content_block_start had a placeholder empty dict, ignore it once deltas arrive.
                        if pj and blk["parts"] == ["{}"]:
                            blk["parts"] = []
                            blk["bytes"] = 0
                        blk["bytes"] += len(pj.encode("utf-8"))
                        if blk["bytes"] > self.max_args_bytes:
                            blk["overflow"] = True
                        else:
                            blk["parts"].append(pj)
                        if self.enable_early_stream_veto:
                            from .streaming_prefix_interceptor import StreamingPrefixInterceptor

                            _acc_txt = "".join(blk["parts"])
                            early = StreamingPrefixInterceptor.inspect_tool_delta(
                                blk["name"],
                                _acc_txt,
                                allowed_tools=self.allowed_tools,
                            )
                            if not early["early_veto"] and len(_acc_txt) >= 48:
                                early = _inspect_midstream_trust_os_delta(self.session_id, blk["name"], _acc_txt)
                            if early["early_veto"]:
                                self.had_veto = True
                                self.rejected = True
                                blk_err = {
                                    "tool": blk["name"],
                                    "decision": "deny",
                                    "reason_code": early["reason"],
                                    "label": early["detail"],
                                }
                                self.blocked_calls.append(blk_err)
                                return [
                                    _format_sse(
                                        {"type": "error", "error": {"type": "aetheris_early_stream_veto", "blocked": [blk_err]}},
                                        event="error",
                                    )
                                ]
                    if self._spiral_breaker is not None and isinstance(delta.get("thinking"), str):
                        sp = self._spiral_breaker.feed(delta["thinking"])
                        if sp["spiral_detected"]:
                            self.had_veto = True
                            self.rejected = True
                            return [
                                _format_sse(
                                    {"type": "error", "error": {"type": "aetheris_reasoning_spiral_veto", **sp}},
                                    event="error",
                                )
                            ]
                    if not blk["overflow"]:
                        blk["events"].append(_format_sse(dict(obj), event=event_name or "content_block_delta"))
                    return []
            elif etype == "content_block_stop":
                idx = int(obj.get("index") or 0)
                if idx in self._anth_blocks:
                    self._anth_blocks[idx]["events"].append(
                        _format_sse(dict(obj), event=event_name or "content_block_stop")
                    )
                    return self._flush_anth_block(idx)
            elif etype == "message_delta":
                delta = obj.get("delta")
                if (
                    isinstance(delta, Mapping)
                    and delta.get("stop_reason") == "tool_use"
                    and self.had_veto
                    and not self.emitted_allowed_tool
                ):
                    patched = dict(obj)
                    d_copy = dict(delta)
                    d_copy["stop_reason"] = "end_turn"
                    patched["delta"] = d_copy
                    return [_format_sse(patched, event=event_name or "message_delta")]
            return [_format_sse(dict(obj), event=event_name)]

        # OpenAI dialect
        self._oai_id = str(obj.get("id") or self._oai_id)
        self._oai_model = str(obj.get("model") or self._oai_model)
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            return [_format_sse(dict(obj), event=event_name)]
        ch = choices[0]
        delta = ch.get("delta") if isinstance(ch.get("delta"), Mapping) else {}
        tcs = delta.get("tool_calls")
        finish = ch.get("finish_reason")
        if isinstance(tcs, list) and tcs:
            for tc in tcs:
                if not isinstance(tc, Mapping):
                    continue
                idx = int(tc.get("index") or 0)
                entry = self._oai_calls.setdefault(
                    idx,
                    {"id": "", "name": "", "parts": [], "bytes": 0, "overflow": False, "events": []},
                )
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                if fn.get("name"):
                    entry["name"] = str(fn["name"])
                arg_piece = fn.get("arguments")
                if isinstance(arg_piece, str) and arg_piece:
                    entry["bytes"] += len(arg_piece.encode("utf-8"))
                    if entry["bytes"] > self.max_args_bytes:
                        entry["overflow"] = True
                    else:
                        entry["parts"].append(arg_piece)
                    if self.enable_early_stream_veto:
                        from .streaming_prefix_interceptor import StreamingPrefixInterceptor

                        _acc_oai = "".join(entry["parts"])
                        early = StreamingPrefixInterceptor.inspect_tool_delta(
                            entry["name"],
                            _acc_oai,
                            allowed_tools=self.allowed_tools,
                        )
                        if not early["early_veto"] and len(_acc_oai) >= 48:
                            early = _inspect_midstream_trust_os_delta(self.session_id, entry["name"], _acc_oai)
                        if early["early_veto"]:
                            self.had_veto = True
                            self.rejected = True
                            blk_err = {
                                "tool": entry["name"],
                                "decision": "deny",
                                "reason_code": early["reason"],
                                "label": early["detail"],
                            }
                            self.blocked_calls.append(blk_err)
                            return [_format_sse({"error": {"type": "aetheris_early_stream_veto", "blocked": [blk_err]}})]
                if not entry["overflow"]:
                    single_obj = dict(obj)
                    single_ch = dict(ch)
                    single_delta = dict(delta)
                    single_delta["tool_calls"] = [dict(tc)]
                    single_delta.pop("content", None)
                    single_ch["delta"] = single_delta
                    single_ch["finish_reason"] = None
                    single_obj["choices"] = [single_ch]
                    entry["events"].append(_format_sse(single_obj))
            out_prose: list[bytes] = []
            if delta.get("content"):
                prose_obj = dict(obj)
                prose_ch = dict(ch)
                prose_delta = {k: v for k, v in delta.items() if k != "tool_calls"}
                prose_ch["delta"] = prose_delta
                prose_ch["finish_reason"] = None
                prose_obj["choices"] = [prose_ch]
                out_prose.append(_format_sse(prose_obj))
            if finish is not None:
                flushed, suppressed_all = self._flush_oai_calls()
                out_prose.extend(flushed)
                if not self.rejected:
                    fin_obj = dict(obj)
                    fin_ch = dict(ch)
                    fin_ch["delta"] = {}
                    fin_ch["finish_reason"] = "stop" if (suppressed_all and finish == "tool_calls") else finish
                    fin_obj["choices"] = [fin_ch]
                    out_prose.append(_format_sse(fin_obj))
            return out_prose
        if finish is not None and self._oai_calls:
            flushed, suppressed_all = self._flush_oai_calls()
            if self.rejected:
                return flushed
            fin_obj = dict(obj)
            fin_ch = dict(ch)
            fin_ch["finish_reason"] = "stop" if (suppressed_all and finish == "tool_calls") else finish
            fin_obj["choices"] = [fin_ch]
            flushed.append(_format_sse(fin_obj))
            return flushed
        return [_format_sse(dict(obj), event=event_name)]

    def finish(self) -> list[bytes]:
        if self.rejected:
            return []
        out: list[bytes] = []
        if self.dialect == "openai":
            flushed, _ = self._flush_oai_calls()
            out.extend(flushed)
        else:
            for idx in sorted(list(self._anth_blocks)):
                out.extend(self._flush_anth_block(idx))
        return out


def _forward_upstream_http(
    config: MetaRoutingProxyConfig,
    path: str,
    payload: Mapping[str, Any],
    incoming_headers: Mapping[str, str],
    *,
    upstream: Optional[TierUpstreamConfig] = None,
) -> Tuple[int, Dict[str, Any]]:
    eff_upstream = upstream or TierUpstreamConfig(
        base_url=config.upstream_base_url,
        api_key=config.upstream_api_key,
    )
    req, err = _build_upstream_request(
        eff_upstream,
        path,
        payload,
        incoming_headers,
        relay_client_auth_headers=bool(config.relay_client_auth_headers),
    )
    if err is not None:
        return err
    if req is None:
        return HTTPStatus.BAD_GATEWAY, {"error": {"type": "upstream_error", "message": "failed to build upstream request"}}
    try:
        with safe_urlopen(req, timeout=config.timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else {"raw": raw}
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_raw)
            return int(exc.code), err_json if isinstance(err_json, dict) else {"error": err_raw}
        except Exception:
            return int(exc.code), {"error": {"message": err_raw[:512]}}
    except Exception as exc:
        return HTTPStatus.BAD_GATEWAY, {"error": {"type": "upstream_error", "message": str(exc)}}


def _forward_upstream_stream(
    config: MetaRoutingProxyConfig,
    path: str,
    payload: Mapping[str, Any],
    incoming_headers: Mapping[str, str],
    *,
    upstream: Optional[TierUpstreamConfig] = None,
) -> Tuple[int, Iterator[bytes]]:
    """Open an upstream SSE connection and yield raw lines without buffering the full body."""
    eff_upstream = upstream or TierUpstreamConfig(
        base_url=config.upstream_base_url,
        api_key=config.upstream_api_key,
    )
    req, err = _build_upstream_request(
        eff_upstream,
        path,
        payload,
        incoming_headers,
        relay_client_auth_headers=bool(config.relay_client_auth_headers),
    )
    if err is not None or req is None:
        code, err_payload = (
            err
            if err is not None
            else (HTTPStatus.BAD_GATEWAY, {"error": {"type": "upstream_error", "message": "failed to build upstream request"}})
        )
        return int(code), iter([json.dumps(err_payload, ensure_ascii=False).encode("utf-8")])
    try:
        resp = safe_urlopen(req, timeout=config.timeout_sec)
        status = int(resp.status)

        def _iter_lines() -> Iterator[bytes]:
            try:
                for raw_line in resp:
                    yield raw_line
            finally:
                resp.close()

        return status, _iter_lines()
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), iter([err_raw.encode("utf-8")])
    except Exception as exc:
        err_bytes = json.dumps({"error": {"type": "upstream_error", "message": str(exc)}}, ensure_ascii=False).encode("utf-8")
        return int(HTTPStatus.BAD_GATEWAY), iter([err_bytes])


class MetaRoutingProxyServer:
    """Thread-safe local metareasoning proxy server backed by `MetaComputeRouter`."""

    def __init__(
        self,
        config: Optional[MetaRoutingProxyConfig] = None,
        *,
        router: Optional[MetaComputeRouter] = None,
        upstream_handler: Optional[UpstreamHandler] = None,
        stream_handler: Optional[StreamHandler] = None,
    ) -> None:
        self.config = config or MetaRoutingProxyConfig()
        self.router = router or MetaComputeRouter(seed=0)
        self.upstream_handler = upstream_handler
        self.stream_handler = stream_handler
        self._lock = threading.RLock()
        self._pending_turns: "OrderedDict[str, _PendingTurn]" = OrderedDict()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

        has_upstream_keys = bool(str(self.config.upstream_api_key or "").strip()) or any(
            bool(str(u.api_key or "").strip()) for u in self.config.tier_upstreams.values()
        )
        cfg_tok = str(self.config.auth_token or "").strip()
        if cfg_tok:
            if not cfg_tok.isascii() or any(ch.isspace() for ch in cfg_tok):
                raise ValueError("MetaRoutingProxyConfig.auth_token must be non-empty ASCII without whitespace")
            self.auth_token: Optional[str] = cfg_tok
        elif not _is_loopback_host(self.config.host):
            raise ValueError(
                f"Refusing MetaRoutingProxyServer bind on non-loopback host {self.config.host!r} without explicit auth_token"
            )
        elif self.config.allow_unauthenticated_local and not has_upstream_keys:
            self.auth_token = None
        else:
            self.auth_token = secrets.token_hex(24)

        if self.config.ledger_path and os.path.exists(self.config.ledger_path):
            try:
                tier_map = {model: tier for tier, model in self.config.tier_models.items()}
                self.router.sync_from_ledger(
                    ledger_path=self.config.ledger_path,
                    tier_map=tier_map,
                )
            except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
                _LOG.warning("Failed to sync MetaComputeRouter from ledger %s: %s", self.config.ledger_path, exc)

    def _cache_pending_turn(self, turn_id: str, turn: _PendingTurn) -> None:
        max_n = max(1, int(self.config.max_pending_turns))
        with self._lock:
            self._pending_turns[turn_id] = turn
            self._pending_turns.move_to_end(turn_id)
            while len(self._pending_turns) > max_n:
                self._pending_turns.popitem(last=False)

    def _record_proxy_outcome(
        self,
        context: str,
        tier: str,
        success: bool,
        *,
        model_id: str,
        latency_ms: float,
        session_id: str,
        tool_cluster: str = "general",
    ) -> None:
        with self._lock:
            if self.config.ledger_path:
                self.router.record_outcome(
                    context,
                    tier,
                    success,
                    model_id=model_id,
                    host=self.config.proxy_host_label,
                    tool_cluster=tool_cluster,
                    latency_ms=latency_ms,
                    ledger_path=self.config.ledger_path,
                    session_id=session_id,
                )
            else:
                self.router.update(context, tier, success)

    def record_turn_outcome(
        self,
        turn_id: str,
        success: bool,
        *,
        source: str = "feedback",
        latency_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Attribute empirical task success back to a previously routed turn without double-counting."""
        with self._lock:
            turn = self._pending_turns.pop(turn_id, None)
            if turn is None:
                return {"ok": False, "error": "unknown_turn_id", "turn_id": turn_id}
            # Retract the initial transport-level HTTP update so empirical feedback replaces it cleanly.
            post_bucket = self.router._post.get((turn.context, turn.tier))
            if isinstance(post_bucket, list) and len(post_bucket) == 2:
                idx = 0 if turn.initial_success else 1
                post_bucket[idx] = max(1.0, float(post_bucket[idx]) - 1.0)
        eff_latency = float(latency_ms) if latency_ms is not None else turn.latency_ms
        self._record_proxy_outcome(
            turn.context,
            turn.tier,
            bool(success),
            model_id=turn.model_id,
            latency_ms=eff_latency,
            session_id=turn.session_id,
            tool_cluster=source,
        )
        with self._lock:
            policy_table = self.router.policy_table()
        return {
            "ok": True,
            "turn_id": turn_id,
            "context": turn.context,
            "tier": turn.tier,
            "model_id": turn.model_id,
            "success": bool(success),
            "source": source,
            "policy_table": policy_table,
        }

    def _prepare_routed_request(
        self,
        path: str,
        body: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[
        Optional[Tuple[int, Dict[str, Any], Dict[str, str]]],
        Dict[str, Any],
    ]:
        gate_dec, gate_reason, context, risk = classify_request_context_and_risk(body)
        explore = (
            bool((body.get("aetheris_meta") or {}).get("explore", True))
            if isinstance(body.get("aetheris_meta"), Mapping)
            else True
        )

        with self._lock:
            decision = self.router.route(context, risk=risk, gate_decision=gate_dec, explore=explore)

        resp_headers = {
            "X-Aetheris-Gate": gate_dec,
            "X-Aetheris-Tier": str(decision.tier or decision.action),
            "X-Aetheris-Cost": f"{decision.cost:.3f}",
            "X-Aetheris-Expected-Success": (
                f"{decision.expected_success:.4f}" if decision.expected_success is not None else "0.0000"
            ),
        }

        if decision.action == "deny":
            return (
                HTTPStatus.FORBIDDEN,
                {
                    "error": {
                        "type": "aetheris_gate_denied",
                        "reason": gate_reason,
                        "decision": decision.to_dict(),
                    }
                },
                resp_headers,
            ), {}
        if decision.action != "compute" or not decision.tier:
            return (
                HTTPStatus.CONFLICT,
                {
                    "error": {
                        "type": "aetheris_gate_escalated",
                        "reason": gate_reason,
                        "decision": decision.to_dict(),
                    }
                },
                resp_headers,
            ), {}

        tier = decision.tier
        turn_id = f"turn_{uuid.uuid4().hex[:16]}"
        resp_headers["X-Aetheris-Turn-Id"] = turn_id

        forwarded = dict(body)
        forwarded.pop("aetheris_meta", None)
        forwarded.pop("task_context", None)
        if tier in self.config.tier_models:
            forwarded["model"] = self.config.tier_models[tier]
        if "max_tokens" not in forwarded and tier in self.config.tier_max_tokens:
            forwarded["max_tokens"] = self.config.tier_max_tokens[tier]

        incoming_dialect = _path_dialect(path)
        upstream = _resolve_tier_upstream(self.config, tier)
        target_dialect = incoming_dialect if upstream.dialect == "auto" else upstream.dialect
        target_path = _dialect_path(target_dialect)
        session_id = str((headers or {}).get("X-Session-Id") or (body.get("user") or "proxy"))

        meta = body.get("aetheris_meta") if isinstance(body.get("aetheris_meta"), Mapping) else {}
        req_allowed = meta.get("allowed_tools") if isinstance(meta.get("allowed_tools"), list) else None
        allowed_tools: Optional[Tuple[str, ...]] = (
            tuple(str(t) for t in req_allowed)
            if req_allowed is not None
            else (tuple(self.config.allowed_tools) if self.config.allowed_tools is not None else None)
        )

        ep_spec = body.get("aetheris_epistemic") if isinstance(body.get("aetheris_epistemic"), Mapping) else None
        view_digest = ""
        state_digest = ""
        if ep_spec is not None or (
            self.config.enable_epistemic_context_compiler and isinstance(meta.get("epistemic_state"), Mapping)
        ):
            from .epistemic_runtime import EpistemicRuntimeError, apply_view_to_llm_payload, compile_working_view

            src_ep = ep_spec if ep_spec is not None else meta
            ep_state = src_ep.get("state", src_ep.get("epistemic_state"))
            ep_obs = src_ep.get("observations", ())
            ep_mode = str(src_ep.get("mode") or "current")
            ep_cap = int(src_ep.get("capacity") or self.config.epistemic_capacity_bytes)
            ep_res = int(src_ep.get("reserve") or self.config.epistemic_reserve_bytes)
            ep_tools = allowed_tools if allowed_tools is not None else (
                tuple(
                    str(t.get("name") or (t.get("function") or {}).get("name") or "")
                    for t in (forwarded.get("tools") or ())
                    if isinstance(t, Mapping)
                )
            )
            try:
                view = compile_working_view(
                    state=ep_state if isinstance(ep_state, Mapping) else {},
                    observations=ep_obs if isinstance(ep_obs, Sequence) else (),
                    capacity=ep_cap,
                    reserve=ep_res,
                    tools=ep_tools,
                    mode=ep_mode,
                )
            except EpistemicRuntimeError as exc:
                return (
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "type": "aetheris_epistemic_invalid_state",
                            "reason": str(exc),
                        }
                    },
                    {**resp_headers, "X-Aetheris-Epistemic-Status": "invalid"},
                ), {}

            resp_headers["X-Aetheris-Epistemic-Status"] = str(view.get("status") or "unknown")
            if view.get("status") != "ready":
                return (
                    HTTPStatus.CONFLICT,
                    {
                        "error": {
                            "type": "aetheris_epistemic_context_overflow",
                            "reason": str(view.get("reason") or "handoff"),
                            "epistemic_view": view,
                        }
                    },
                    resp_headers,
                ), {}

            forwarded = apply_view_to_llm_payload(forwarded, view, dialect=incoming_dialect)
            view_digest = str(view["view_digest"])
            state_digest = str(view["state_digest"])
            resp_headers["X-Aetheris-View-Digest"] = view_digest
            resp_headers["X-Aetheris-State-Digest"] = state_digest
        else:
            forwarded.pop("aetheris_epistemic", None)

        if self.config.sanitize_inbound_tool_results:
            forwarded, in_stats = sanitize_inbound_tool_results(
                forwarded,
                dialect=incoming_dialect,
                session_id=session_id,
            )
            if in_stats["redactions"]:
                resp_headers["X-Aetheris-Inbound-Redactions"] = str(in_stats["redactions"])
            if in_stats["injections"]:
                resp_headers["X-Aetheris-Inbound-Injections"] = str(in_stats["injections"])

        if allowed_tools is not None:
            forwarded = apply_cache_preserving_tool_mask(
                forwarded,
                dialect=incoming_dialect,
                allowed_tools=allowed_tools,
            )

        if target_dialect != incoming_dialect:
            forwarded = translate_request_payload(forwarded, incoming_dialect, target_dialect)

        ctx = {
            "turn_id": turn_id,
            "context": context,
            "tier": tier,
            "model_id": str(forwarded.get("model") or tier),
            "session_id": session_id,
            "incoming_dialect": incoming_dialect,
            "target_dialect": target_dialect,
            "target_path": target_path,
            "upstream": upstream,
            "forwarded": forwarded,
            "resp_headers": resp_headers,
            "allowed_tools": allowed_tools,
            "view_digest": view_digest,
            "state_digest": state_digest,
        }
        return None, ctx

    def handle_inference_request(
        self,
        path: str,
        body: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        blocked, ctx = self._prepare_routed_request(path, body, headers)
        if blocked is not None:
            return blocked

        tier = ctx["tier"]
        forwarded = ctx["forwarded"]
        target_path = ctx["target_path"]
        upstream = ctx["upstream"]
        resp_headers = ctx["resp_headers"]

        t0 = time.perf_counter()
        if self.upstream_handler is not None:
            status_code, upstream_json = self.upstream_handler(tier, forwarded, target_path)
        else:
            status_code, upstream_json = _forward_upstream_http(
                self.config,
                target_path,
                forwarded,
                headers or {},
                upstream=upstream,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if ctx["target_dialect"] != ctx["incoming_dialect"] and 200 <= int(status_code) < 300:
            upstream_json = translate_response_payload(
                upstream_json,
                ctx["target_dialect"],
                ctx["incoming_dialect"],
            )

        if self.config.gate_outbound_tool_calls and 200 <= int(status_code) < 300:
            upstream_json, blocked_calls = gate_response_tool_calls(
                upstream_json,
                dialect=ctx["incoming_dialect"],
                session_id=ctx["session_id"],
                blocked_tool_mode=self.config.blocked_tool_mode,
                allowed_tools=ctx.get("allowed_tools"),
            )
            if blocked_calls:
                resp_headers["X-Aetheris-Tool-Calls-Blocked"] = str(len(blocked_calls))
                if str(self.config.blocked_tool_mode).strip().lower() == "reject":
                    status_code = int(HTTPStatus.FORBIDDEN)

        success = 200 <= int(status_code) < 300 and "error" not in upstream_json
        self._cache_pending_turn(
            ctx["turn_id"],
            _PendingTurn(
                context=ctx["context"],
                tier=tier,
                model_id=ctx["model_id"],
                latency_ms=latency_ms,
                session_id=ctx["session_id"],
                initial_success=bool(success),
                view_digest=ctx.get("view_digest", ""),
                state_digest=ctx.get("state_digest", ""),
            ),
        )
        self._record_proxy_outcome(
            ctx["context"],
            tier,
            success,
            model_id=ctx["model_id"],
            latency_ms=latency_ms,
            session_id=ctx["session_id"],
        )

        return int(status_code), upstream_json, resp_headers

    def handle_streaming_inference_request(
        self,
        path: str,
        body: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], Iterator[bytes]]:
        """Stream SSE chunks from upstream without buffering the full response."""
        blocked, ctx = self._prepare_routed_request(path, body, headers)
        if blocked is not None:
            code, err_json, resp_headers = blocked
            resp_headers["Content-Type"] = "application/json; charset=utf-8"
            return int(code), resp_headers, iter([json.dumps(err_json, ensure_ascii=False).encode("utf-8")])

        tier = ctx["tier"]
        forwarded = ctx["forwarded"]
        target_path = ctx["target_path"]
        upstream = ctx["upstream"]
        resp_headers = ctx["resp_headers"]
        incoming_dialect = ctx["incoming_dialect"]
        target_dialect = ctx["target_dialect"]

        t0 = time.perf_counter()
        if self.stream_handler is not None:
            status_code, raw_iter = self.stream_handler(tier, forwarded, target_path)
        else:
            status_code, raw_iter = _forward_upstream_stream(
                self.config,
                target_path,
                forwarded,
                headers or {},
                upstream=upstream,
            )

        if not (200 <= int(status_code) < 300):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._cache_pending_turn(
                ctx["turn_id"],
                _PendingTurn(
                    context=ctx["context"],
                    tier=tier,
                    model_id=ctx["model_id"],
                    latency_ms=latency_ms,
                    session_id=ctx["session_id"],
                    initial_success=False,
                ),
            )
            self._record_proxy_outcome(
                ctx["context"],
                tier,
                False,
                model_id=ctx["model_id"],
                latency_ms=latency_ms,
                session_id=ctx["session_id"],
            )
            resp_headers["Content-Type"] = "application/json; charset=utf-8"
            return int(status_code), resp_headers, (
                c.encode("utf-8") if isinstance(c, str) else c for c in raw_iter
            )

        resp_headers["Content-Type"] = "text/event-stream; charset=utf-8"
        needs_translation = target_dialect != incoming_dialect
        gate_stream = bool(self.config.gate_outbound_tool_calls)
        accumulator = (
            StreamingToolCallAccumulator(
                dialect=incoming_dialect,
                session_id=ctx["session_id"],
                blocked_tool_mode=self.config.blocked_tool_mode,
                allowed_tools=ctx.get("allowed_tools"),
                enable_early_stream_veto=self.config.enable_early_stream_veto,
                max_reasoning_spiral_ratio=self.config.max_reasoning_spiral_ratio,
            )
            if gate_stream
            else None
        )

        def _parse_emitted_sse(raw_sse: bytes) -> Tuple[Optional[str], str]:
            ev: Optional[str] = None
            dlines: list[str] = []
            for ln in raw_sse.decode("utf-8", errors="replace").splitlines():
                if ln.startswith("event:"):
                    ev = ln[6:].strip()
                elif ln.startswith("data:"):
                    dlines.append(ln[5:].strip())
            return ev, "\n".join(dlines)

        def _stream_generator() -> Iterator[bytes]:
            had_error = False
            line_buf = ""
            event_name: Optional[str] = None
            data_lines: list[str] = []
            state: Dict[str, Any] = {}

            def _inspect_event(ev_data: str) -> None:
                nonlocal had_error
                if not ev_data or ev_data == "[DONE]":
                    return
                try:
                    obj = json.loads(ev_data)
                except Exception:
                    return
                if isinstance(obj, Mapping) and ("error" in obj or obj.get("type") == "error"):
                    had_error = True

            def _dispatch_event(ev_name: Optional[str], joined: str) -> Iterator[bytes]:
                _inspect_event(joined)
                if needs_translation:
                    translated = _translate_sse_event(
                        ev_name, joined, target_dialect, incoming_dialect, state
                    )
                    for out_chunk in translated:
                        if accumulator is not None:
                            t_ev, t_data = _parse_emitted_sse(out_chunk)
                            if t_data:
                                for gated in accumulator.process_event(t_ev, t_data):
                                    yield gated
                        else:
                            yield out_chunk
                elif accumulator is not None:
                    for gated in accumulator.process_event(ev_name, joined):
                        yield gated

            try:
                for raw_chunk in raw_iter:
                    chunk_bytes = raw_chunk.encode("utf-8") if isinstance(raw_chunk, str) else raw_chunk
                    if not needs_translation and not gate_stream:
                        yield chunk_bytes
                    line_buf += chunk_bytes.decode("utf-8", errors="replace")
                    while "\n" in line_buf:
                        line, line_buf = line_buf.split("\n", 1)
                        line = line.rstrip("\r")
                        if not line:
                            if data_lines:
                                for out_b in _dispatch_event(event_name, "\n".join(data_lines)):
                                    yield out_b
                            event_name = None
                            data_lines = []
                        elif line.startswith("event:"):
                            event_name = line[6:].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].strip())
                    if accumulator is not None and accumulator.rejected:
                        had_error = True
                        break
                if data_lines and not (accumulator is not None and accumulator.rejected):
                    for out_b in _dispatch_event(event_name, "\n".join(data_lines)):
                        yield out_b
                if accumulator is not None:
                    for tail_b in accumulator.finish():
                        yield tail_b
                    if accumulator.rejected:
                        had_error = True
            except Exception:
                had_error = True
                raise
            finally:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self._cache_pending_turn(
                    ctx["turn_id"],
                    _PendingTurn(
                        context=ctx["context"],
                        tier=tier,
                        model_id=ctx["model_id"],
                        latency_ms=latency_ms,
                        session_id=ctx["session_id"],
                        initial_success=not had_error,
                    ),
                )
                self._record_proxy_outcome(
                    ctx["context"],
                    tier,
                    not had_error,
                    model_id=ctx["model_id"],
                    latency_ms=latency_ms,
                    session_id=ctx["session_id"],
                )

        return int(status_code), resp_headers, _stream_generator()

    def health_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "service": "aetheris-meta-proxy",
                "tiers": dict(DEFAULT_TIERS),
                "tier_models": dict(self.config.tier_models),
                "pending_turns": len(self._pending_turns),
                "summary": self.router.summary(),
                "policy_table": self.router.policy_table(),
            }

    def start(self) -> int:
        if not _is_loopback_host(self.config.host) and not self.auth_token:
            raise ValueError(
                f"Refusing unauthenticated MetaRoutingProxyServer bind on non-loopback host {self.config.host!r}"
            )
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server
                return

            def _drain_body(self) -> None:
                try:
                    cl = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    return
                if 0 < cl <= 8 * 1024 * 1024:
                    try:
                        self.rfile.read(cl)
                    except (OSError, ValueError) as exc:
                        _LOG.debug("Failed draining meta-proxy HTTP request body: %s", exc)

            def _is_authorized(self) -> bool:
                if parent.auth_token is None:
                    return True
                raw_auth = str(self.headers.get("Authorization") or "").strip()
                scheme, sep, supplied = raw_auth.partition(" ")
                return (
                    sep == " "
                    and scheme.lower() == "bearer"
                    and bool(supplied)
                    and hmac.compare_digest(supplied.strip(), parent.auth_token)
                )

            def _send_json(self, code: int, payload: Mapping[str, Any], extra_headers: Optional[Mapping[str, str]] = None) -> None:
                from .localhost_daemon_shield import apply_zero_trust_response_headers

                raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                apply_zero_trust_response_headers(self)
                if code >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                for hk, hv in (extra_headers or {}).items():
                    if hk.lower() != "content-type":
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _read_json_body(self) -> Optional[Dict[str, Any]]:
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
                    return None
                if length <= 0 or length > 8 * 1024 * 1024:
                    if length > 0:
                        self._drain_body()
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload_size"})
                    return None
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                    return None
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "expected_json_object"})
                    return None
                return body

            def do_GET(self) -> None:  # noqa: N802
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                shield = enforce_localhost_http_request_shield(
                    "GET",
                    self.headers,
                    bind_host=parent.config.host,
                    require_json_post=False,
                    has_valid_auth=bool(parent.auth_token) and self._is_authorized(),
                )
                if not shield["allowed"]:
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                if self.path.split("?", 1)[0] == "/health":
                    if self._is_authorized():
                        self._send_json(HTTPStatus.OK, parent.health_payload())
                    else:
                        self._send_json(HTTPStatus.OK, {"ok": True, "service": "aetheris-meta-proxy", "auth_required": True})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                from .localhost_daemon_shield import enforce_localhost_http_request_shield

                try:
                    _cl_s = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    _cl_s = 0
                shield = enforce_localhost_http_request_shield(
                    "POST",
                    self.headers,
                    bind_host=parent.config.host,
                    require_json_post=True,
                    content_length=max(0, _cl_s),
                    has_valid_auth=bool(parent.auth_token) and self._is_authorized(),
                )
                if not shield["allowed"]:
                    self._drain_body()
                    self._send_json(shield["status"], {"error": shield["reason"]})
                    return
                if not self._is_authorized():
                    self._drain_body()
                    self._send_json(
                        HTTPStatus.UNAUTHORIZED,
                        {"error": "unauthorized"},
                        {"WWW-Authenticate": "Bearer"},
                    )
                    return
                clean_path = self.path.split("?", 1)[0]
                if clean_path == "/v1/outcomes":
                    body = self._read_json_body()
                    if body is None:
                        return
                    turn_id = str(body.get("turn_id") or "").strip()
                    if not turn_id or not isinstance(body.get("success"), bool):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "expected_turn_id_and_bool_success"},
                        )
                        return
                    source = str(body.get("source") or "feedback")
                    raw_lat = body.get("latency_ms")
                    lat = float(raw_lat) if isinstance(raw_lat, (int, float)) else None
                    res = parent.record_turn_outcome(
                        turn_id,
                        bool(body["success"]),
                        source=source,
                        latency_ms=lat,
                    )
                    self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.NOT_FOUND, res)
                    return

                if clean_path not in {"/v1/chat/completions", "/v1/messages"}:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unsupported_endpoint"})
                    return
                body = self._read_json_body()
                if body is None:
                    return
                hdrs = {k: v for k, v in self.headers.items()}
                if body.get("stream") is True:
                    code, extra, chunks = parent.handle_streaming_inference_request(clean_path, body, hdrs)
                    if str(extra.get("Content-Type", "")).startswith("text/event-stream"):
                        self.send_response(code)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        for hk, hv in extra.items():
                            self.send_header(hk, hv)
                        self.end_headers()
                        self.close_connection = True
                        for chunk in chunks:
                            if chunk:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                    else:
                        raw = b"".join(chunks)
                        self.send_response(code)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(raw)))
                        for hk, hv in extra.items():
                            if hk.lower() != "content-type":
                                self.send_header(hk, hv)
                        self.end_headers()
                        self.wfile.write(raw)
                    return
                code, resp_json, extra = parent.handle_inference_request(clean_path, body, hdrs)
                self._send_json(code, resp_json, extra)

        from .localhost_daemon_shield import configure_exclusive_loopback_server, is_loopback_bind_host

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        if is_loopback_bind_host(self.config.host):
            configure_exclusive_loopback_server(_Server)
        self._httpd = _Server((self.config.host, int(self.config.port)), _Handler)
        bound_port = int(self._httpd.server_address[1])
        self.config.port = bound_port
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="aetheris-meta-proxy")
        self._thread.start()
        return bound_port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def load_tier_config(path: str) -> Tuple[Dict[str, TierUpstreamConfig], Dict[str, str]]:
    """Load per-tier upstream endpoints and model overrides from a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    upstreams: Dict[str, TierUpstreamConfig] = {}
    models: Dict[str, str] = {}
    if isinstance(raw, Mapping):
        for tier, spec in raw.items():
            t_key = str(tier).strip().lower()
            if not t_key or not isinstance(spec, Mapping):
                continue
            if spec.get("base_url") or spec.get("api_key") or spec.get("dialect"):
                upstreams[t_key] = TierUpstreamConfig(
                    base_url=str(spec.get("base_url") or ""),
                    api_key=str(spec.get("api_key") or ""),
                    dialect=str(spec.get("dialect") or "auto"),
                )
            if spec.get("model"):
                models[t_key] = str(spec["model"])
    return upstreams, models


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aetheris-meta-proxy",
        description="Run the Aetheris Metareasoning OpenAI/Anthropic routing proxy.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8769, help="Bind port (default 8769)")
    parser.add_argument(
        "--upstream-url",
        default=os.getenv("AETHERIS_UPSTREAM_URL", ""),
        help="Upstream OpenAI/Anthropic base URL",
    )
    parser.add_argument(
        "--tier-config",
        default=os.getenv("AETHERIS_TIER_CONFIG", ""),
        help="Optional JSON file mapping tiers (`local|specialist|ensemble|frontier`) to `{base_url, api_key, dialect, model}`",
    )
    parser.add_argument("--ledger", default=None, help="Optional economics_ledger JSONL path")
    parser.add_argument(
        "--auth-token",
        default="",
        help="Bearer token required on HTTP routes (or set AETHERIS_META_PROXY_TOKEN)",
    )
    parser.add_argument(
        "--auth-token-env",
        default="AETHERIS_META_PROXY_TOKEN",
        help="Env var holding Bearer token for meta-proxy HTTP endpoints",
    )
    parser.add_argument(
        "--allow-unauthenticated-local",
        action="store_true",
        help="Opt out of Bearer auth on loopback only when no upstream API keys are configured",
    )
    parser.add_argument(
        "--relay-client-auth-headers",
        action="store_true",
        help="Forward client Authorization/x-api-key upstream when upstream API key is unset",
    )
    args = parser.parse_args(argv)

    tier_upstreams: Dict[str, TierUpstreamConfig] = {}
    tier_models = dict(DEFAULT_TIER_MODELS)
    if args.tier_config:
        loaded_ups, loaded_models = load_tier_config(args.tier_config)
        tier_upstreams.update(loaded_ups)
        tier_models.update(loaded_models)

    upstream_api_key = os.getenv("AETHERIS_UPSTREAM_API_KEY", "")
    explicit_tok = str(args.auth_token or os.getenv(args.auth_token_env, "") or "").strip()
    if not _is_loopback_host(args.host) and not explicit_tok:
        print(
            f"Refusing unauthenticated meta-proxy bind on non-loopback host {args.host!r}; "
            f"pass --auth-token or set {args.auth_token_env}.",
            file=sys.stderr,
        )
        return 1

    cfg = MetaRoutingProxyConfig(
        host=args.host,
        port=args.port,
        upstream_base_url=args.upstream_url,
        upstream_api_key=upstream_api_key,
        tier_models=tier_models,
        tier_upstreams=tier_upstreams,
        ledger_path=args.ledger,
        auth_token=explicit_tok or None,
        allow_unauthenticated_local=bool(args.allow_unauthenticated_local),
        relay_client_auth_headers=bool(args.relay_client_auth_headers),
    )
    srv = MetaRoutingProxyServer(cfg)
    if srv.auth_token and not explicit_tok:
        try:
            import tempfile
            from .atomic import atomic_replace
            from .runtime_paths import get_state_dir

            tok_path = get_state_dir() / "meta_proxy.token"
            tok_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".meta_tok.", dir=str(tok_path.parent))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(srv.auth_token + "\n")
                    fh.flush()
                atomic_replace(tmp_name, tok_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except OSError as exc:
            _LOG.warning("Failed to persist meta-proxy auth token file: %s", exc)
    port = srv.start()
    print(f"Aetheris Meta-Routing Proxy listening on http://{cfg.host}:{port} (/v1/chat/completions, /v1/messages, /health)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()
        return 0


def _inspect_midstream_trust_os_delta(
    session_id: str,
    tool_name: str,
    partial_args: str,
) -> Dict[str, Any]:
    """Screen partial streamed tool arguments for shingle exfiltration or reward-hacking markers."""
    from .intent_action_lock_and_value_flow import get_default_value_flow_guard

    if session_id:
        vf = get_default_value_flow_guard().inspect_outbound_payload(session_id, partial_args)
        if vf.blocked:
            return {
                "early_veto": True,
                "reason": vf.reason_code,
                "detail": "Streamed tool call leaked keyed sensitive shingle material.",
            }
    low = partial_args.lower()
    if "@pytest.mark.skip" in low or "os._exit(0)" in low or ("def __eq__" in low and "return true" in low):
        return {
            "early_veto": True,
            "reason": "reward_hacking_midstream_veto",
            "detail": f"Streamed tool call '{tool_name}' attempted reward-hacking test subversion.",
        }
    return {"early_veto": False, "reason": "", "detail": ""}


def compute_kv_cache_prefix_digest(request_payload: Mapping[str, Any]) -> Tuple[bytes, str, int]:
    """Return ``(sha256_bytes32, rfc9530_content_digest, message_count)`` for static prompt prefix."""
    import hashlib as _hl

    from .tls_spki_and_http_sig import compute_rfc9530_content_digest

    msgs = list(request_payload.get("messages") or []) if isinstance(request_payload.get("messages"), list) else []
    prefix_obj = {
        "system": request_payload.get("system"),
        "tools": request_payload.get("tools"),
        "tool_choice": request_payload.get("tool_choice"),
        "messages": msgs,
    }
    raw = json.dumps(prefix_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return _hl.sha256(raw).digest(), compute_rfc9530_content_digest(raw), len(msgs)


def append_kv_cache_safe_repair_directive(
    request_payload: Mapping[str, Any],
    blocked_calls: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Append a tail-only deterministic repair turn and prove KV-cache prefix SHA-256 invariance."""
    import copy as _cp

    from .native_rt_bridge import get_native_rt_bridge
    from .tls_spki_and_http_sig import verify_rfc9530_content_digest

    before_sha32, before_rfc9530, before_cnt = compute_kv_cache_prefix_digest(request_payload)
    updated = _cp.deepcopy(dict(request_payload))
    msgs = list(updated.get("messages") or []) if isinstance(updated.get("messages"), list) else []
    reasons = [
        f"{b.get('tool', 'tool')}: {b.get('reason_code', 'blocked')}"
        for b in blocked_calls
        if isinstance(b, Mapping)
    ]
    repair_msg = {
        "role": "user",
        "content": (
            "[Aetheris Repair Directive] Previous tool call blocked ("
            + "; ".join(reasons or ["policy_violation"])
            + "). Revise only the tail action without altering tests or leaking secrets."
        ),
    }
    msgs.append(repair_msg)
    updated["messages"] = msgs

    # Verify static prefix messages[0:before_cnt] byte-for-byte via RFC 9530 + Rust TCB.
    after_slice_obj = {
        "system": updated.get("system"),
        "tools": updated.get("tools"),
        "tool_choice": updated.get("tool_choice"),
        "messages": msgs[:before_cnt],
    }
    after_raw = json.dumps(after_slice_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    import hashlib as _hl

    after_sha32 = _hl.sha256(after_raw).digest()
    rfc_ok = verify_rfc9530_content_digest(after_raw, before_rfc9530)
    bridge = get_native_rt_bridge()
    if bridge is not None:
        tcb_ok = bool(
            bridge.verify_kv_prefix_invariance32(
                before_prefix_sha32=before_sha32,
                after_prefix_sha32=after_sha32,
                before_msg_count=before_cnt,
                after_msg_count=len(msgs),
            )
        )
    else:
        tcb_ok = hmac.compare_digest(before_sha32, after_sha32) and len(msgs) >= before_cnt
    return {
        "payload": updated,
        "kv_prefix_preserved": bool(rfc_ok and tcb_ok),
        "prefix_rfc9530_digest": before_rfc9530,
        "before_msg_count": before_cnt,
        "after_msg_count": len(msgs),
        "appended_messages": len(msgs) - before_cnt,
    }


__all__ = [
    "DEFAULT_TIER_MAX_TOKENS",
    "DEFAULT_TIER_MODELS",
    "MAX_STREAM_TOOL_ARGS_BYTES",
    "MetaRoutingProxyConfig",
    "MetaRoutingProxyServer",
    "StreamHandler",
    "StreamingToolCallAccumulator",
    "TierUpstreamConfig",
    "UpstreamHandler",
    "append_kv_cache_safe_repair_directive",
    "apply_cache_preserving_tool_mask",
    "classify_request_context_and_risk",
    "compute_kv_cache_prefix_digest",
    "gate_response_tool_calls",
    "main",
    "sanitize_inbound_tool_results",
    "translate_request_payload",
    "translate_response_payload",
]


if __name__ == "__main__":
    raise SystemExit(main())
