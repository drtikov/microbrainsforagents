"""Adversarial Security Review Regression Suite (`AT-01`..`AT-10`, fixes `A-01`..`A-07`).

Verifies every execution path enforces the same capability, sandbox, IFC, and
resource-bound invariants regardless of tool name, host adapter, or missing config.
"""

from __future__ import annotations

import hashlib
import socket
import threading
import time
from pathlib import Path

import pytest

from aetheris_microbrains.core.capability_enforcer import (
    CAPABILITY_MODE_ENV_VAR,
    enforce_capability_for_hook,
    is_execution_tool,
)
from aetheris_microbrains.core.capability_tokens import (
    CapabilityCaveat,
    mint_root_capability,
)
from aetheris_microbrains.core.ifc_journal import (
    IFCTaintLattice,
    TAINT_UNTRUSTED_MCP,
    VALID_TAINT_LABELS,
)
from aetheris_microbrains.hook import evaluate_hook_payload
from aetheris_microbrains.mcp_proxy import MCPProxyGateway, MCPStreamableHTTPServer

_SECRET = b"adversarial-review-test-root-key-32b!"


def _mint(caveat: CapabilityCaveat):
    return mint_root_capability(_SECRET, subject="untrusted-agent", caveat=caveat)


def test_at01_allow_shell_false_blocks_run_tests(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    assert is_execution_tool("run_tests") is True
    tok = _mint(CapabilityCaveat(allowed_tools=("run_tests",), allow_shell=False))
    res = evaluate_hook_payload(
        {
            "tool_name": "run_tests",
            "tool_input": {"command": "python test_runner.py"},
            "capability_token": tok.to_dict(),
        },
        host="generic",
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert "capability_" in res["reason_code"]


def test_at02_allow_shell_false_blocks_pytest_runner_and_git_commit(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    for tool in ("pytest_runner", "git_commit"):
        assert is_execution_tool(tool) is True
        tok = _mint(CapabilityCaveat(allowed_tools=(tool,), allow_shell=False))
        res = evaluate_hook_payload(
            {
                "tool_name": tool,
                "tool_input": {"command": "echo hi"},
                "capability_token": tok.to_dict(),
            },
            host="generic",
            log_decisions=False,
        )
        assert res["decision"] == "deny", tool
        # Direct enforcer call also cannot bypass allow_shell=False via alias.
        direct = enforce_capability_for_hook(
            {"capability_token": tok.to_dict()},
            root_secret=_SECRET,
            tool_name=tool,
            is_shell=False,
        )
        assert direct["allowed"] is False, tool


def test_at03_write_globs_require_os_sandbox_for_shell(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.setattr("aetheris_microbrains.hook._build_sandbox_wrapped_command", lambda *a, **kw: None)
    tok = _mint(CapabilityCaveat(allow_shell=True, write_globs=("workspace/**",)))
    res = evaluate_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "echo hello"},
            "capability_token": tok.to_dict(),
        },
        host="claude",
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert res["reason_code"] in {"capability_fs_sandbox_required", "sandbox_unavailable"}


def test_at04_allowed_domains_without_sandbox_backend_denies(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "aetheris_microbrains.core.egress_runtime.build_domain_egress_runner_command",
        lambda *a, **kw: None,
    )
    tok = _mint(CapabilityCaveat(allow_shell=True, allowed_domains=("github.com",)))
    res = evaluate_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "git status"},
            "capability_token": tok.to_dict(),
        },
        host="claude",
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert res["reason_code"] == "domain_egress_backend_unavailable"


def test_at05_ifc_session_id_collisions_are_isolated(tmp_path: Path) -> None:
    lat = IFCTaintLattice(state_dir=tmp_path)
    s1, s2 = "alpha/beta", "alpha_beta"
    p1, p2 = lat.session_path(s1), lat.session_path(s2)
    assert p1 != p2
    assert p1.stem == hashlib.sha256(s1.encode("utf-8")).hexdigest()
    assert p2.stem == hashlib.sha256(s2.encode("utf-8")).hexdigest()

    lat.add_taint(s1, [TAINT_UNTRUSTED_MCP], tool_name="mcp__x__y")
    assert TAINT_UNTRUSTED_MCP in lat.get_taints(s1)
    assert lat.get_taints(s2) == []

    # >96-char shared prefix collision must also stay isolated.
    long_a = "sess_" + ("a" * 110) + "_1"
    long_b = "sess_" + ("a" * 110) + "_2"
    assert lat.session_path(long_a) != lat.session_path(long_b)
    lat.add_taint(long_a, [TAINT_UNTRUSTED_MCP])
    assert lat.get_taints(long_b) == []


def test_at06_explicit_provenance_taints_generic_wrapper(tmp_path: Path) -> None:
    lat = IFCTaintLattice(state_dir=tmp_path)
    res = lat.observe_post_tool(
        "s_prov",
        "custom_generic_helper",
        tool_input={"x": 1},
        tool_output={"data": "payload", "_aetheris_provenance": {"source_kind": "mcp"}},
    )
    assert TAINT_UNTRUSTED_MCP in res["taints"]


def test_at07_corrupted_or_mismatched_ifc_state_fails_closed(tmp_path: Path) -> None:
    lat = IFCTaintLattice(state_dir=tmp_path)
    target = lat.session_path("target_sess")
    target.parent.mkdir(parents=True, exist_ok=True)

    # 1. Malformed JSON
    target.write_text("{corrupt", encoding="utf-8")
    st1 = lat.get_state("target_sess")
    assert st1["corrupted"] is True and set(st1["taints"]) == set(VALID_TAINT_LABELS)

    # 2. Non-object JSON
    target.write_text("[]", encoding="utf-8")
    st2 = lat.get_state("target_sess")
    assert st2["corrupted"] is True and set(st2["taints"]) == set(VALID_TAINT_LABELS)

    # 3. Mismatched session_id inside valid JSON
    target.write_text('{"session_id":"other_sess","taints":[]}', encoding="utf-8")
    st3 = lat.get_state("target_sess")
    assert st3["corrupted"] is True and set(st3["taints"]) == set(VALID_TAINT_LABELS)


def test_at08_mcp_http_slow_body_timeout_and_concurrency_cap(tmp_path: Path) -> None:
    gw = MCPProxyGateway(state_dir=tmp_path)
    srv = MCPStreamableHTTPServer(
        gw,
        host="127.0.0.1",
        port=0,
        auth_token="test-token-123",
        socket_timeout_s=0.3,
        max_concurrent_requests=1,
    )
    srv.start()
    try:
        # Hold the single slot open with a stalled body request; confirm timeout -> 408.
        status_holder: list[bytes] = []

        def _slow_client() -> None:
            with socket.create_connection(("127.0.0.1", srv.port), timeout=2.0) as s:
                req = (
                    f"POST /mcp HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Authorization: Bearer test-token-123\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: 1024\r\n\r\n"
                    f"{{"
                ).encode("ascii")
                s.sendall(req)
                status_holder.append(s.recv(512))

        t0 = time.monotonic()
        th = threading.Thread(target=_slow_client)
        th.start()
        time.sleep(0.1)

        # Second concurrent request must get 503 immediately while slot is held.
        with socket.create_connection(("127.0.0.1", srv.port), timeout=2.0) as s2:
            s2.sendall(
                (
                    f"GET /health HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n\r\n"
                ).encode("ascii")
            )
            resp2 = s2.recv(512)
        assert b"503" in resp2

        th.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not th.is_alive()
        assert elapsed < 1.8
        assert status_holder and b"408" in status_holder[0]
    finally:
        srv.stop()


def test_at09_missing_capability_token_denied_in_required_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv(CAPABILITY_MODE_ENV_VAR, "required")
    monkeypatch.delenv("AETHERIS_CAPABILITY_TOKEN", raising=False)
    res = evaluate_hook_payload(
        {"tool_name": "read_file", "tool_input": {"path": "README.md"}},
        host="generic",
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert res["reason_code"] == "capability_missing_required_capability_token"

    # Explicit AETHERIS_DEFAULT_PROFILE fallback is respected & surfaced (A-03).
    monkeypatch.setenv("AETHERIS_DEFAULT_PROFILE", "strict")
    monkeypatch.delenv("AETHERIS_PROFILE", raising=False)
    monkeypatch.setenv(CAPABILITY_MODE_ENV_VAR, "optional")
    res_prof = evaluate_hook_payload(
        {"tool_name": "read_file", "tool_input": {"path": "README.md"}},
        host="generic",
        log_decisions=False,
    )
    assert res_prof["effective_profile"] == "strict"


@pytest.mark.parametrize("host", ["claude", "codex", "antigravity", "generic"])
@pytest.mark.parametrize("alias", ["Bash", "run_command", "run_tests", "pytest_runner", "execute_shell"])
def test_at10_shell_aliases_across_hosts_enforce_identically(
    monkeypatch, tmp_path: Path, host: str, alias: str
) -> None:
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", _SECRET.decode("utf-8"))
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    tok = _mint(CapabilityCaveat(allow_shell=False))
    res = evaluate_hook_payload(
        {
            "tool_name": alias,
            "tool_input": {"command": "echo test"},
            "capability_token": tok.to_dict(),
        },
        host=host,
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert "capability_" in res["reason_code"]
