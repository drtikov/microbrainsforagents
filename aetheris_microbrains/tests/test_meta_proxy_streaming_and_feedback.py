import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from aetheris_microbrains.core.economics_ledger import read_savings_events
from aetheris_microbrains.core.meta_compute_router import MetaComputeRouter
from aetheris_microbrains.core.meta_proxy import (
    MetaRoutingProxyConfig,
    MetaRoutingProxyServer,
    TierUpstreamConfig,
)


def _http_post_json(url: str, payload: dict, *, auth_token: str | None = None) -> tuple[int, dict, dict]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return int(exc.code), json.loads(raw), {k.lower(): v for k, v in exc.headers.items()}


def test_startup_hydrates_posteriors_from_ledger_and_ignores_corrupt(tmp_path):
    ledger = tmp_path / "economics_ledger.jsonl"
    writer = MetaComputeRouter(seed=0)
    for _ in range(10):
        writer.record_outcome("easy_ctx", "local", True, model_id="qwen2.5-coder-7b-instruct", ledger_path=ledger)
        writer.record_outcome("hard_ctx", "local", False, model_id="qwen2.5-coder-7b-instruct", ledger_path=ledger)
        writer.record_outcome("hard_ctx", "frontier", True, model_id="claude-opus-4-6", ledger_path=ledger)

    srv = MetaRoutingProxyServer(
        MetaRoutingProxyConfig(ledger_path=str(ledger)),
        router=MetaComputeRouter(seed=0, value_of_success=5.0),
    )
    assert srv.router.route("easy_ctx", risk="low", gate_decision="allow", explore=False).tier == "local"
    assert srv.router.route("hard_ctx", risk="low", gate_decision="allow", explore=False).tier == "frontier"

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text("{not valid json\n", encoding="utf-8")
    srv_corrupt = MetaRoutingProxyServer(MetaRoutingProxyConfig(ledger_path=str(corrupt)))
    assert srv_corrupt.health_payload()["ok"] is True


def test_per_tier_upstream_and_cross_dialect_translation():
    seen: list[tuple[str, str, dict]] = []

    def handler(tier: str, payload: dict, path: str) -> tuple[int, dict]:
        seen.append((tier, path, dict(payload)))
        if path == "/v1/messages":
            return 200, {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "model": payload["model"],
                "content": [{"type": "text", "text": "hello from anthropic"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 11, "output_tokens": 7},
            }
        return 200, {
            "id": "chatcmpl_456",
            "object": "chat.completion",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello from openai"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
        }

    router = MetaComputeRouter(seed=0, value_of_success=5.0)
    router.update("ctx_anth", "local", True)
    for _ in range(5):
        router.update("ctx_oai", "ensemble", False)
        router.update("ctx_oai", "frontier", True)
    cfg = MetaRoutingProxyConfig(
        tier_upstreams={
            "local": TierUpstreamConfig(base_url="http://unused", dialect="anthropic"),
            "frontier": TierUpstreamConfig(base_url="http://unused", dialect="openai"),
        }
    )
    srv = MetaRoutingProxyServer(cfg, router=router, upstream_handler=handler)

    # OpenAI incoming -> Anthropic tier
    code, resp, hdrs = srv.handle_inference_request(
        "/v1/chat/completions",
        {
            "aetheris_meta": {"context": "ctx_anth", "explore": False},
            "messages": [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    assert code == 200
    assert hdrs["X-Aetheris-Turn-Id"].startswith("turn_")
    assert seen[-1][1] == "/v1/messages"
    assert seen[-1][2]["system"] == "Be terse."
    assert resp["object"] == "chat.completion"
    assert resp["choices"][0]["message"]["content"] == "hello from anthropic"
    assert resp["usage"]["total_tokens"] == 18

    # Anthropic incoming -> OpenAI tier (high risk floor + trained frontier posterior)
    code2, resp2, _ = srv.handle_inference_request(
        "/v1/messages",
        {
            "aetheris_meta": {"context": "ctx_oai", "risk": "high", "explore": False},
            "system": "Act as compiler.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "compile"}]}],
        },
    )
    assert code2 == 200
    assert seen[-1][0] == "frontier"
    assert seen[-1][1] == "/v1/chat/completions"
    assert seen[-1][2]["messages"][0] == {"role": "system", "content": "Act as compiler."}
    assert resp2["type"] == "message"
    assert resp2["content"][0]["text"] == "hello from openai"
    assert resp2["stop_reason"] == "end_turn"


def test_sse_streaming_openai_and_anthropic_over_http(tmp_path):
    ledger = tmp_path / "stream_ledger.jsonl"

    def stream_handler(tier: str, payload: dict, path: str):
        if path == "/v1/chat/completions":
            chunks = [
                b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"hi "},"finish_reason":null}]}\n\n',
                b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"there"},"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            return 200, iter(chunks)
        chunks = [
            b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-haiku-4-5","usage":{"input_tokens":4,"output_tokens":0}}}\n\n',
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"yo"}}\n\n',
            b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n',
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]
        return 200, iter(chunks)

    srv = MetaRoutingProxyServer(
        MetaRoutingProxyConfig(port=0, ledger_path=str(ledger)),
        stream_handler=stream_handler,
    )
    port = srv.start()
    try:
        # 1) OpenAI SSE stream
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "aetheris_meta": {"context": "stream_oai", "explore": False},
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv.auth_token}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            assert resp.headers.get("X-Aetheris-Turn-Id", "").startswith("turn_")
            body_text = resp.read().decode("utf-8")
        assert '"content":"hi "' in body_text or '"content": "hi "' in body_text
        assert "data: [DONE]" in body_text

        # 2) Anthropic SSE stream
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages",
            data=json.dumps(
                {
                    "aetheris_meta": {"context": "stream_anth", "explore": False},
                    "messages": [{"role": "user", "content": "yo"}],
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv.auth_token}"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5.0) as resp2:
            assert resp2.status == 200
            assert "text/event-stream" in resp2.headers.get("Content-Type", "")
            body2 = resp2.read().decode("utf-8")
        assert "event: content_block_delta" in body2
        assert "event: message_stop" in body2

        events = read_savings_events(ledger_path=ledger)
        assert len(events) == 2
        assert all(ev.get("starved") is False for ev in events)
    finally:
        srv.stop()


def test_sse_streaming_cross_dialect_and_real_upstream_http():
    captured_auth: list[str] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            captured_auth.append(self.headers.get("x-api-key", ""))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for ev in (
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"m9","model":"claude-opus-4-6","usage":{"input_tokens":3,"output_tokens":0}}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n',
                b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n',
                b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
            ):
                self.wfile.write(ev)
                self.wfile.flush()

    upstream_httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = int(upstream_httpd.server_address[1])
    up_thread = threading.Thread(target=upstream_httpd.serve_forever, daemon=True)
    up_thread.start()

    router = MetaComputeRouter(seed=0, value_of_success=5.0)
    for _ in range(5):
        router.update("x_dialect", "ensemble", False)
        router.update("x_dialect", "frontier", True)
    cfg = MetaRoutingProxyConfig(
        port=0,
        tier_upstreams={
            "frontier": TierUpstreamConfig(
                base_url=f"http://127.0.0.1:{up_port}",
                api_key="tier-secret-key",
                dialect="anthropic",
            )
        },
    )
    srv = MetaRoutingProxyServer(cfg, router=router)
    port = srv.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "aetheris_meta": {"context": "x_dialect", "risk": "high", "explore": False},
                    "messages": [{"role": "user", "content": "ping"}],
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {srv.auth_token}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            text = resp.read().decode("utf-8")
        assert captured_auth == ["tier-secret-key"]
        assert '"object": "chat.completion.chunk"' in text
        assert '"content": "ok"' in text
        assert '"finish_reason": "stop"' in text
        assert "data: [DONE]" in text
    finally:
        srv.stop()
        upstream_httpd.shutdown()
        upstream_httpd.server_close()


def test_closed_loop_outcomes_endpoint_and_bounded_cache(tmp_path):
    ledger = tmp_path / "feedback_ledger.jsonl"

    def ok_handler(tier: str, payload: dict, path: str) -> tuple[int, dict]:
        return 200, {"id": "1", "choices": [{"message": {"role": "assistant", "content": "done"}}]}

    srv = MetaRoutingProxyServer(
        MetaRoutingProxyConfig(port=0, ledger_path=str(ledger), max_pending_turns=2),
        router=MetaComputeRouter(seed=0),
        upstream_handler=ok_handler,
    )
    port = srv.start()
    try:
        # Unauthenticated calls must fail closed with 401
        code_unauth, _, _ = _http_post_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "unauth"}]},
        )
        assert code_unauth == 401
        code_unauth_out, _, _ = _http_post_json(
            f"http://127.0.0.1:{port}/v1/outcomes",
            {"turn_id": "turn_x", "success": False},
        )
        assert code_unauth_out == 401

        turn_ids: list[str] = []
        for idx in range(3):
            code, _, hdrs = _http_post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "aetheris_meta": {"context": "code_edit", "explore": False},
                    "messages": [{"role": "user", "content": f"task {idx}"}],
                },
                auth_token=srv.auth_token,
            )
            assert code == 200
            turn_ids.append(hdrs["x-aetheris-turn-id"])

        # First turn was evicted because max_pending_turns=2
        code_evicted, body_evicted, _ = _http_post_json(
            f"http://127.0.0.1:{port}/v1/outcomes",
            {"turn_id": turn_ids[0], "success": False},
            auth_token=srv.auth_token,
        )
        assert code_evicted == 404
        assert body_evicted["error"] == "unknown_turn_id"

        # Latest turn is attributed as task failure via PostToolUse feedback
        code_ok, body_ok, _ = _http_post_json(
            f"http://127.0.0.1:{port}/v1/outcomes",
            {"turn_id": turn_ids[-1], "success": False, "source": "PostToolUse", "latency_ms": 42.5},
            auth_token=srv.auth_token,
        )
        assert code_ok == 200
        assert body_ok["ok"] is True
        assert body_ok["success"] is False
        assert body_ok["source"] == "PostToolUse"

        events = read_savings_events(ledger_path=ledger)
        feedback_events = [ev for ev in events if ev.get("tool_cluster") == "code_edit|PostToolUse"]
        assert len(feedback_events) == 1
        assert feedback_events[0]["starved"] is True
        assert feedback_events[0]["latency_ms"] == 42.5
    finally:
        srv.stop()


def test_outcomes_no_double_counting_and_tool_calling_translation(tmp_path):
    from aetheris_microbrains.core.meta_proxy import (
        _translate_sse_event,
        load_tier_config,
        translate_request_payload,
        translate_response_payload,
    )

    router = MetaComputeRouter(seed=0)
    base_alpha, base_beta = list(router._cell("single_turn", "local"))

    def ok_handler(tier: str, payload: dict, path: str) -> tuple[int, dict]:
        return 200, {"id": "1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    srv = MetaRoutingProxyServer(
        MetaRoutingProxyConfig(port=0),
        router=router,
        upstream_handler=ok_handler,
    )
    _, _, hdrs = srv.handle_inference_request(
        "/v1/chat/completions",
        {"aetheris_meta": {"context": "single_turn", "risk": "low", "explore": False}, "messages": [{"role": "user", "content": "hi"}]},
    )
    turn_id = hdrs["X-Aetheris-Turn-Id"]
    # Before feedback: optimistic HTTP 200 added +1 alpha
    assert router._post[("single_turn", "local")][0] == base_alpha + 1.0
    # Empirical failure retracts the optimistic +1 alpha and adds +1 beta cleanly
    srv.record_turn_outcome(turn_id, False, source="test_fail")
    after_alpha, after_beta = router._post[("single_turn", "local")]
    assert after_alpha == base_alpha
    assert after_beta == base_beta + 1.0

    # Tool-calling translation OpenAI -> Anthropic and response/SSE back
    oai_req = {
        "model": "gpt-4",
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "x = 1"},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
    }
    ant_req = translate_request_payload(oai_req, "openai", "anthropic")
    assert ant_req["tools"][0]["name"] == "read_file"
    assert ant_req["tool_choice"] == {"type": "auto"}
    assert ant_req["messages"][0]["content"][0]["type"] == "tool_use"
    assert ant_req["messages"][1]["content"][0]["type"] == "tool_result"

    oai_resp = translate_response_payload(
        {"id": "m1", "content": [{"type": "tool_use", "id": "tu1", "name": "read_file", "input": {"path": "a.py"}}], "stop_reason": "tool_use", "usage": {"input_tokens": 5, "output_tokens": 2}},
        "anthropic",
        "openai",
    )
    assert oai_resp["choices"][0]["finish_reason"] == "tool_calls"
    assert oai_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"

    sse_state: dict = {}
    sse_out = _translate_sse_event("content_block_start", json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu1", "name": "read_file"}}), "anthropic", "openai", sse_state)
    assert sse_out and "tool_calls" in sse_out[0].decode("utf-8")

    cfg_path = tmp_path / "tiers.json"
    cfg_path.write_text(json.dumps({"local": {"base_url": "http://127.0.0.1:11434", "dialect": "openai", "model": "qwen2.5-coder"}}), encoding="utf-8")
    ups, mods = load_tier_config(str(cfg_path))
    assert ups["local"].base_url == "http://127.0.0.1:11434"
    assert mods["local"] == "qwen2.5-coder"
