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
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .mcp_security import detect_prompt_injection
from .meta_compute_router import DEFAULT_TIERS, MetaComputeRouter
from .secrets import scrub_tool_output

UpstreamHandler = Callable[[str, Dict[str, Any], str], Tuple[int, Dict[str, Any]]]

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
class MetaRoutingProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8769
    upstream_base_url: str = ""
    upstream_api_key: str = ""
    tier_models: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TIER_MODELS))
    tier_max_tokens: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIER_MAX_TOKENS))
    ledger_path: Optional[str] = None
    proxy_host_label: str = "meta-proxy"
    timeout_sec: float = 30.0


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


def _forward_upstream_http(
    config: MetaRoutingProxyConfig,
    path: str,
    payload: Mapping[str, Any],
    incoming_headers: Mapping[str, str],
) -> Tuple[int, Dict[str, Any]]:
    base = config.upstream_base_url.rstrip("/")
    if not base:
        return (
            HTTPStatus.BAD_GATEWAY,
            {"error": {"type": "no_upstream_configured", "message": "Set --upstream-url or AETHERIS_UPSTREAM_URL."}},
        )
    target_url = f"{base}{path}"
    data = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
    req_headers: Dict[str, str] = {"Content-Type": "application/json"}
    if config.upstream_api_key:
        req_headers["Authorization"] = f"Bearer {config.upstream_api_key}"
        req_headers["x-api-key"] = config.upstream_api_key
    elif "authorization" in {k.lower(): v for k, v in incoming_headers.items()}:
        for k, v in incoming_headers.items():
            if k.lower() == "authorization":
                req_headers["Authorization"] = v
    req = urllib.request.Request(target_url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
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


class MetaRoutingProxyServer:
    """Thread-safe local metareasoning proxy server backed by `MetaComputeRouter`."""

    def __init__(
        self,
        config: Optional[MetaRoutingProxyConfig] = None,
        *,
        router: Optional[MetaComputeRouter] = None,
        upstream_handler: Optional[UpstreamHandler] = None,
    ) -> None:
        self.config = config or MetaRoutingProxyConfig()
        self.router = router or MetaComputeRouter(seed=0)
        self.upstream_handler = upstream_handler
        self._lock = threading.RLock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def handle_inference_request(
        self,
        path: str,
        body: Mapping[str, Any],
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        gate_dec, gate_reason, context, risk = classify_request_context_and_risk(body)
        explore = bool((body.get("aetheris_meta") or {}).get("explore", True)) if isinstance(body.get("aetheris_meta"), Mapping) else True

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
            )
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
            )

        tier = decision.tier
        forwarded = dict(body)
        forwarded.pop("aetheris_meta", None)
        forwarded.pop("task_context", None)
        if tier in self.config.tier_models:
            forwarded["model"] = self.config.tier_models[tier]
        if "max_tokens" not in forwarded and tier in self.config.tier_max_tokens:
            forwarded["max_tokens"] = self.config.tier_max_tokens[tier]

        t0 = time.perf_counter()
        if self.upstream_handler is not None:
            status_code, upstream_json = self.upstream_handler(tier, forwarded, path)
        else:
            status_code, upstream_json = _forward_upstream_http(self.config, path, forwarded, headers or {})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        success = 200 <= int(status_code) < 300 and "error" not in upstream_json
        session_id = str((headers or {}).get("X-Session-Id") or (body.get("user") or "proxy"))
        with self._lock:
            if self.config.ledger_path:
                self.router.record_outcome(
                    context,
                    tier,
                    success,
                    model_id=str(forwarded.get("model") or tier),
                    host=self.config.proxy_host_label,
                    latency_ms=latency_ms,
                    ledger_path=self.config.ledger_path,
                    session_id=session_id,
                )
            else:
                self.router.update(context, tier, success)

        return int(status_code), upstream_json, resp_headers

    def health_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "service": "aetheris-meta-proxy",
                "tiers": dict(DEFAULT_TIERS),
                "tier_models": dict(self.config.tier_models),
                "summary": self.router.summary(),
                "policy_table": self.router.policy_table(),
            }

    def start(self) -> int:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server
                return

            def _send_json(self, code: int, payload: Mapping[str, Any], extra_headers: Optional[Mapping[str, str]] = None) -> None:
                raw = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                for hk, hv in (extra_headers or {}).items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] == "/health":
                    self._send_json(HTTPStatus.OK, parent.health_payload())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                clean_path = self.path.split("?", 1)[0]
                if clean_path not in {"/v1/chat/completions", "/v1/messages"}:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unsupported_endpoint"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
                    return
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_payload_size"})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "expected_json_object"})
                    return
                hdrs = {k: v for k, v in self.headers.items()}
                code, resp_json, extra = parent.handle_inference_request(clean_path, body, hdrs)
                self._send_json(code, resp_json, extra)

        self._httpd = ThreadingHTTPServer((self.config.host, int(self.config.port)), _Handler)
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
    parser.add_argument("--ledger", default=None, help="Optional economics_ledger JSONL path")
    args = parser.parse_args(argv)

    cfg = MetaRoutingProxyConfig(
        host=args.host,
        port=args.port,
        upstream_base_url=args.upstream_url,
        upstream_api_key=os.getenv("AETHERIS_UPSTREAM_API_KEY", ""),
        ledger_path=args.ledger,
    )
    srv = MetaRoutingProxyServer(cfg)
    port = srv.start()
    print(f"Aetheris Meta-Routing Proxy listening on http://{cfg.host}:{port} (/v1/chat/completions, /v1/messages, /health)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()
        return 0


__all__ = [
    "DEFAULT_TIER_MAX_TOKENS",
    "DEFAULT_TIER_MODELS",
    "MetaRoutingProxyConfig",
    "MetaRoutingProxyServer",
    "classify_request_context_and_risk",
    "main",
]
