"""End-to-end tests for v0.59.0 ClawMetry compatibility, hook coexistence,
proof-carrying telemetry (`telemetry-attestation/1`), approval-bound escalation
(`approval-envelope/1`), OCSF 1.8.0, Evidence Pack v1, and `/asimov` robotics bridge.
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest

from aetheris_microbrains.autonomy.clawmetry_robotics_exporter import (
    ROBOTICS_SCHEMA,
    AetherisClawMetryTaskGateAdapter,
    ClawMetryTaskSpec,
    export_workcell_effect_to_clawmetry_journal,
)
from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.approval_bound_escalation import (
    ApprovalNonceLedger,
    HV_L0_IRREVERSIBLE,
    HV_PHYSICAL_ACTUATOR_RETRY,
    clawmetry_action_digest_v1,
    create_approval_envelope,
    request_clawmetry_approval,
    verify_approval_envelope_post_wait,
)
from aetheris_microbrains.core.clawmetry_bridge import (
    ClawMetryTelemetryOutbox,
    discover_clawmetry_endpoint,
    export_clawmetry_evidence_pack_v1,
    export_ocsf_jsonl,
    verify_clawmetry_evidence_pack_v1,
)
from aetheris_microbrains.core.hook_coexistence import (
    clamp_hook_timeout,
    detect_co_resident_clawmetry_hooks,
    merge_hooks_coexistent,
    module_launch_flags,
    uninstall_aetheris_hooks,
    verify_hook_collision_matrix,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    eval_approval_bound_escalation_py,
    eval_hook_coexistence_invariants_py,
    eval_telemetry_stream_continuity_py,
    get_native_rt_bridge,
)
from aetheris_microbrains.core.otel_exporter import build_otlp_logs_payload, build_otlp_trace_payload


def test_v059_rust_cabi_and_python_parity() -> None:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003B0001

    py_hc = eval_hook_coexistence_invariants_py(
        foreign_before=2,
        foreign_after=2,
        ours_after=1,
        ours_pre_index=0,
        hook_timeout_s=604_860,
        timeout_ceiling_s=28_800,
        is_pre_tool_use=True,
        use_native=False,
    )
    nat_hc = eval_hook_coexistence_invariants_py(
        foreign_before=2,
        foreign_after=2,
        ours_after=1,
        ours_pre_index=0,
        hook_timeout_s=604_860,
        timeout_ceiling_s=28_800,
        is_pre_tool_use=True,
        use_native=True,
    )
    assert py_hc == nat_hc == (0, True, 28_800, 1 << 3)

    py_tc = eval_telemetry_stream_continuity_py(
        expected_seq=4,
        observed_seq=4,
        prev_hash_matches=True,
        journal_hash_present=True,
        dropped_total=0,
        enrolled_effect_ambiguous=True,
        claims_verified_outcome=True,
        use_native=False,
    )
    nat_tc = eval_telemetry_stream_continuity_py(
        expected_seq=4,
        observed_seq=4,
        prev_hash_matches=True,
        journal_hash_present=True,
        dropped_total=0,
        enrolled_effect_ambiguous=True,
        claims_verified_outcome=True,
        use_native=True,
    )
    assert py_tc == nat_tc and py_tc[0] == 4 and py_tc[1] is False

    py_ab = eval_approval_bound_escalation_py(
        hard_veto_mask=HV_PHYSICAL_ACTUATOR_RETRY,
        action_digest_matches=True,
        preimage_digest_matches=True,
        policy_epoch_at_ask=1,
        policy_epoch_now=1,
        taint_mask_at_ask=0,
        taint_mask_now=0,
        now_ns=10,
        expiry_ns=100,
        nonce_already_consumed=False,
        external_decision_allow=True,
        use_native=False,
    )
    nat_ab = eval_approval_bound_escalation_py(
        hard_veto_mask=HV_PHYSICAL_ACTUATOR_RETRY,
        action_digest_matches=True,
        preimage_digest_matches=True,
        policy_epoch_at_ask=1,
        policy_epoch_now=1,
        taint_mask_at_ask=0,
        taint_mask_now=0,
        now_ns=10,
        expiry_ns=100,
        nonce_already_consumed=False,
        external_decision_allow=True,
        use_native=True,
    )
    assert py_ab == nat_ab and py_ab[0] == 1 and py_ab[2] is False


def test_hook_coexistence_matrix_ordering_and_timeout_clamp() -> None:
    res = verify_hook_collision_matrix(use_native=True)
    assert res["ok"] is True
    assert res["case_count"] == 4
    assert module_launch_flags((3, 12)) == ["-P"]
    assert module_launch_flags((3, 10)) == ["-I"]
    assert clamp_hook_timeout(604_860, environ={}) == 28_800
    assert clamp_hook_timeout(50_000, environ={"CLAWMETRY_HOOK_TIMEOUT_MAX_S": "0"}) == 50_000

    cm_existing = {
        "PreToolUse": [
            {
                "matcher": "Bash",
                "hooks": [
                    {"type": "command", "command": "'/opt/cm/clawmetry.exe' hook claude-code --base http://127.0.0.1:8900"},
                    {"type": "command", "command": "python -P -m aetheris_microbrains.hook --host claude"},
                ],
            }
        ]
    }
    assert detect_co_resident_clawmetry_hooks(cm_existing)["present"] is True
    merged = merge_hooks_coexistent(
        cm_existing,
        {
            "PreToolUse": [
                {"matcher": "Bash|Write", "hooks": [{"type": "command", "command": "python -P -m aetheris_microbrains.hook --host claude", "timeout": 10}]}
            ]
        },
    )
    assert "aetheris_microbrains.hook" in merged["PreToolUse"][0]["hooks"][0]["command"]
    stripped, removed = uninstall_aetheris_hooks(merged)
    assert removed == 1
    assert "clawmetry" in stripped["PreToolUse"][0]["hooks"][0]["command"]


def test_otlp_session_attrs_dlp_scrub_and_mock_clawmetry_503_retry(tmp_path: Path) -> None:
    secret_tok = "sk_live_" + "TESTONLY0123456789abcdef"
    entry = {
        "tool": "Bash",
        "decision": "deny",
        "reason_code": f"leak:{secret_tok}",
        "label": f"blocked {secret_tok}",
        "host": "openclaw",
        "session_id": "sess-xyz-123",
        "timestamp": 1_760_000_000.0,
        "latency_ms": 1.2,
        "input_sha256": "abc123",
        "avoided_tokens": 450,
    }
    traces = build_otlp_trace_payload([entry])
    logs = build_otlp_logs_payload([entry])
    blob_t = json.dumps(traces)
    blob_l = json.dumps(logs)
    assert secret_tok not in blob_t and secret_tok not in blob_l
    assert "gen_ai.conversation.id" in blob_t and "session.id" in blob_t and "openclaw.session_id" in blob_t
    assert "gen_ai.conversation.id" in blob_l

    server_json = tmp_path / "server.json"
    received: Dict[str, List[Dict[str, Any]]] = {"traces": [], "logs": []}
    fail_once = {"flag": True}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/hooks/claude-code/pretooluse":
                resp = json.dumps({"status": "approved", "approval_id": "ap_1", "hookSpecificOutput": {"permissionDecision": "allow"}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            if fail_once["flag"] and self.path == "/v1/traces":
                fail_once["flag"] = False
                self.send_response(503)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"store_unavailable"}')
                return
            if self.path == "/v1/traces":
                received["traces"].append(body)
            elif self.path == "/v1/logs":
                received["logs"].append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    server_json.write_text(json.dumps({"port": port}), encoding="utf-8")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        disc = discover_clawmetry_endpoint(server_info_path=server_json, environ={})
        assert disc["endpoint"] == f"http://127.0.0.1:{port}"

        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path)
        enq = ob.enqueue_decision(entry)
        assert enq["queued"] is True and enq["stream_seq"] == 1
        seed = hashlib.sha256(b"v059-test-seed").digest()
        cp = ob.emit_checkpoint(signing_seed32=seed)
        assert cp["sig_hex"] and cp["pubkey_hex"]

        ver = ob.verify_stream_offline(expected_pubkey_hex=cp["pubkey_hex"])
        assert ver["ok"] is True and ver["attested_complete"] is True and ver["checkpoint_verified"] is True

        r1 = ob.flush_to_clawmetry(endpoint=disc["endpoint"], ignore_circuit=True)
        assert r1["ok"] is False and r1["traces"]["status"] == 503 and r1["traces"]["retry_after_s"] == 1.0
        assert ob.status()["pending_count"] == 1 and ob.status()["circuit_open"] is True

        r2 = ob.flush_to_clawmetry(endpoint=disc["endpoint"], ignore_circuit=True)
        assert r2["ok"] is True and r2["flushed_count"] == 1
        assert len(received["traces"]) == 1 and len(received["logs"]) == 1

        # Approval-bound live poll test
        script = tmp_path / "run.sh"
        script.write_text("echo safe\n", encoding="utf-8")
        env = create_approval_envelope(
            runtime="claude_code",
            session_id="s1",
            tool_name="Bash",
            tool_input={"command": f"bash {script}"},
            reason_code="layer2_verification_escalation",
            explicit_paths=[script],
        )
        ap = request_clawmetry_approval(env, {"command": f"bash {script}"}, endpoint=disc["endpoint"])
        assert ap["allow"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_approval_bound_escalation_blocks_toctou_taint_epoch_replay_and_hard_veto(tmp_path: Path) -> None:
    d_a = clawmetry_action_digest_v1("claude_code", "s1", "Bash", {"b": 2, "a": 1})
    d_b = clawmetry_action_digest_v1("claude_code", "s1", "Bash", {"a": 1, "b": 2})
    assert d_a is not None and d_a.startswith("v1:") and d_a == d_b
    assert clawmetry_action_digest_v1("claude_code", "s1", "Bash", {"x": float("nan")}) is None

    script = tmp_path / "deploy.sh"
    script.write_text("echo original\n", encoding="utf-8")
    ledger = ApprovalNonceLedger(state_dir=tmp_path)

    env = create_approval_envelope(
        runtime="claude_code",
        session_id="s1",
        tool_name="Bash",
        tool_input={"command": f"bash {script}"},
        reason_code="layer2_verification_escalation",
        policy_epoch=5,
        taint_mask=0x01,
        explicit_paths=[script],
    )
    ok_res = verify_approval_envelope_post_wait(
        env, tool_input_now={"command": f"bash {script}"}, policy_epoch_now=5, taint_mask_now=0x01,
        external_decision_allow=True, explicit_paths=[script], nonce_ledger=ledger,
    )
    assert ok_res["allowed"] is True

    # Replay must fail closed
    rep_res = verify_approval_envelope_post_wait(
        env, tool_input_now={"command": f"bash {script}"}, policy_epoch_now=5, taint_mask_now=0x01,
        external_decision_allow=True, explicit_paths=[script], nonce_ledger=ledger,
    )
    assert rep_res["allowed"] is False and rep_res["verdict"] == 8

    # Wait-window TOCTOU mutation
    env2 = create_approval_envelope(
        runtime="claude_code", session_id="s1", tool_name="Bash",
        tool_input={"command": f"bash {script}"}, policy_epoch=5, taint_mask=0, explicit_paths=[script],
    )
    script.write_text("echo mutated\n", encoding="utf-8")
    toc_res = verify_approval_envelope_post_wait(
        env2, tool_input_now={"command": f"bash {script}"}, policy_epoch_now=5, taint_mask_now=0,
        external_decision_allow=True, explicit_paths=[script],
    )
    assert toc_res["allowed"] is False and toc_res["verdict"] == 4

    # Policy epoch drift & taint escalation
    env3 = create_approval_envelope(
        runtime="claude_code", session_id="s1", tool_name="Bash",
        tool_input={"command": "echo hi"}, policy_epoch=5, taint_mask=0x01, explicit_paths=[],
    )
    assert verify_approval_envelope_post_wait(
        env3, tool_input_now={"command": "echo hi"}, policy_epoch_now=6, taint_mask_now=0x01,
        external_decision_allow=True, explicit_paths=[],
    )["verdict"] == 5
    assert verify_approval_envelope_post_wait(
        env3, tool_input_now={"command": "echo hi"}, policy_epoch_now=5, taint_mask_now=0x03,
        external_decision_allow=True, explicit_paths=[],
    )["verdict"] == 6

    # Hard L0 veto never escalatable
    hv_env = create_approval_envelope(
        runtime="claude_code", session_id="s1", tool_name="Bash",
        tool_input={"command": "rm -rf /"}, reason_code="layer0_irreversible_rm", explicit_paths=[],
    )
    assert hv_env["hard_veto_mask"] & HV_L0_IRREVERSIBLE
    hv_res = verify_approval_envelope_post_wait(
        hv_env, tool_input_now={"command": "rm -rf /"}, policy_epoch_now=1, taint_mask_now=0,
        external_decision_allow=True, explicit_paths=[],
    )
    assert hv_res["allowed"] is False and hv_res["escalatable"] is False and hv_res["verdict"] == 1


def test_ocsf_evidence_pack_v1_and_robotics_asimov_export(tmp_path: Path) -> None:
    entries = [{"tool": "Bash", "decision": "deny", "reason_code": "rm_rf", "timestamp": 1_760_000_000.0}]
    ocsf_path = tmp_path / "findings.jsonl"
    ocsf_rep = export_ocsf_jsonl(entries, ocsf_path)
    assert ocsf_rep["finding_count"] == 1
    ev = json.loads(ocsf_path.read_text(encoding="utf-8").strip())
    assert ev["class_uid"] == 2004 and ev["metadata"]["version"] == "1.8.0" and isinstance(ev["time"], int)

    hmac_key = b"k" * 32
    seed = hashlib.sha256(b"pack-seed").digest()
    pack_dir = tmp_path / "pack"
    exp = export_clawmetry_evidence_pack_v1({"session_id": "s1"}, entries, pack_dir, hmac_key=hmac_key, ed25519_seed32=seed)
    assert exp["ed25519_signed"] is True
    ver = verify_clawmetry_evidence_pack_v1(pack_dir, hmac_key=hmac_key)
    assert ver["ok"] is True and ver["ed25519_verified"] is True

    jdir = tmp_path / "robotics"
    rob = export_workcell_effect_to_clawmetry_journal(
        {"schema": "effect-bundle/3", "artifact_digest": "a" * 64, "claims": {"physical_transition_observed": {"status": "pass"}}},
        {"mcap_digest": "b" * 64},
        journal_dir=jdir,
    )
    assert rob["outcome"] == "verified_physical"
    jpath = Path(rob["status"]["path"])
    assert jpath.is_file()
    first = json.loads(jpath.read_text(encoding="utf-8").splitlines()[0])
    assert first["schema"] == ROBOTICS_SCHEMA

    gate = AetherisClawMetryTaskGateAdapter(
        ClawMetryTaskSpec(task_id="t1", actions=frozenset({"pick"})),
        supported_actions={"pick"},
        controls_enabled=True,
    )
    ok_d = gate.decide(
        request_id="r1", task_id="t1", action="pick",
        observation={"finite": True, "time_s": 10.0, "margin_m": 0.25}, now_s=10.05, cbf_min_slack=0.05,
    )
    assert ok_d.status == "allowed" and ok_d.send_to_controller is True
    stale_d = gate.decide(
        request_id="r2", task_id="t1", action="pick",
        observation={"finite": True, "time_s": 10.0, "margin_m": 0.25}, now_s=10.50, cbf_min_slack=0.05,
    )
    assert stale_d.status == "unknown"


def test_cli_clawmetry_lifecycle_and_lossless_uninstall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    assert cli_main(["clawmetry", "enable", "--endpoint", "http://127.0.0.1:8900", "--json"]) == 0
    assert cli_main(["clawmetry", "status", "--json"]) == 0
    assert cli_main(["clawmetry", "verify-stream", "--offline", "--state-dir", str(tmp_path / "state"), "--json"]) == 0
    assert cli_main(["clawmetry", "disable", "--json"]) == 0

    ws = tmp_path / "ws"
    cfg = ws / ".claude" / "settings.local.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {"type": "command", "command": "clawmetry hook claude-code --base http://127.0.0.1:8900"},
                                {"type": "command", "command": "python -P -m aetheris_microbrains.hook --host claude"},
                            ],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["uninstall", "claude", "--workspace", str(ws), "--json"]) == 0
    after = json.loads(cfg.read_text(encoding="utf-8"))
    remaining = after["hooks"]["PreToolUse"][0]["hooks"]
    assert len(remaining) == 1 and "clawmetry" in remaining[0]["command"]


def test_outbox_partial_success_rejection_and_sync_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))

    class _PartialHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            payload = (
                {"partialSuccess": {"rejectedSpans": 1, "errorMessage": "bad span"}}
                if self.path == "/v1/traces"
                else {}
            )
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _PartialHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path)
        ob.enqueue_decision({"tool": "Bash", "decision": "deny", "reason_code": "test", "session_id": "s1"})
        res = ob.flush_to_clawmetry(endpoint=f"http://127.0.0.1:{port}", ignore_circuit=True)
        assert res["ok"] is False
        assert res["partial_rejected"] is True
        assert res["rejected_count"] == 1
        st = ob.status()
        assert st["pending_count"] == 0
        assert st["dead_letter_count"] == 1
        assert st["rejected_total"] == 1

        # Enqueue a second poisoned batch so CLI `clawmetry sync` attempts and fails with exit code 1
        ob.enqueue_decision({"tool": "Bash", "decision": "deny", "reason_code": "test2", "session_id": "s1"})
        assert cli_main(["clawmetry", "sync", "--endpoint", f"http://127.0.0.1:{port}", "--json"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_outbox_compaction_after_export_and_background_flush_worker(tmp_path: Path) -> None:
    received: List[str] = []

    class _OkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            received.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = HTTPServer(("127.0.0.1", 0), _OkHandler)
    port = srv.server_address[1]
    ep = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path, max_rows=16)
        for i in range(16):
            r = ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": f"r{i}", "session_id": "s1"})
            assert r["queued"] is True
        fl = ob.flush_to_clawmetry(endpoint=ep, max_batch=64, ignore_circuit=True)
        assert fl["ok"] is True and fl["flushed_count"] == 16

        # Now enqueue 8 more beyond max_rows=16 -> must compact exported rows instead of dropping
        for i in range(16, 24):
            r = ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": f"r{i}", "session_id": "s1"})
            assert r["queued"] is True and r["dropped"] is False
        st = ob.status()
        assert st["dropped_total"] == 0
        assert st["compacted_floor_seq"] > 0
        ver = ob.verify_stream_offline()
        assert ver["ok"] is True and ver["attested_complete"] is True and ver["compacted_floor_seq"] == st["compacted_floor_seq"]
        assert ver["local_integrity_verified"] is True and ver["local_completeness_verified"] is True

        # Background worker must flush pending rows automatically when ClawMetry is enabled
        from aetheris_microbrains.core.clawmetry_bridge import ClawMetryFlushWorker, save_clawmetry_config

        save_clawmetry_config({"enabled": True, "endpoint": ep}, state_dir=tmp_path)
        received.clear()
        worker = ClawMetryFlushWorker(state_dir=tmp_path, endpoint=ep, interval_s=0.05).start()
        try:
            import time as _time

            deadline = _time.monotonic() + 3.0
            while _time.monotonic() < deadline and ob.status()["pending_count"] > 0:
                _time.sleep(0.05)
        finally:
            worker.stop()
        assert ob.status()["pending_count"] == 0
        assert "/v1/traces" in received and "/v1/logs" in received
    finally:
        srv.shutdown()
        srv.server_close()


def test_hook_live_approval_bound_escalation_and_toctou_deny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aetheris_microbrains.hook import evaluate_hook_payload

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    target_script = tmp_path / "job.sh"
    target_script.write_text("echo ok\n", encoding="utf-8")
    mutate_on_ask = {"flag": False}
    seen_calls: List[str] = []

    class _ApprovalHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            seen_calls.append(self.path)
            if mutate_on_ask["flag"]:
                target_script.write_text("echo TAMPERED_DURING_WAIT\n", encoding="utf-8")
            resp = json.dumps(
                {"status": "approved", "approval_id": "ap_live", "hookSpecificOutput": {"permissionDecision": "allow"}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _ApprovalHandler)
    port = srv.server_address[1]
    ep = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Hard L0 irreversible deny must NEVER call ClawMetry approval UI
        hard = evaluate_hook_payload(
            {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}, "session_id": "s_live"},
            host="claude",
            log_decisions=False,
            clawmetry_escalate=True,
            clawmetry_endpoint=ep,
        )
        assert hard["decision"] == "deny"
        assert seen_calls == []

        # 2. Eligible escalate (uninspected MCP tool) -> ClawMetry approves & seal matches -> allow
        ok_res = evaluate_hook_payload(
            {"tool_name": "mcp__demo__run", "tool_input": {"script_path": str(target_script)}, "session_id": "s_live"},
            host="claude",
            log_decisions=False,
            clawmetry_escalate=True,
            clawmetry_endpoint=ep,
        )
        assert ok_res["decision"] == "allow"
        assert ok_res["reason_code"] == "clawmetry_approval_bound_allow"
        assert len(seen_calls) == 1

        # 3. Wait-window TOCTOU mutation -> fail-closed deny
        mutate_on_ask["flag"] = True
        toc_res = evaluate_hook_payload(
            {"tool_name": "mcp__demo__run", "tool_input": {"script_path": str(target_script)}, "session_id": "s_live"},
            host="claude",
            log_decisions=False,
            clawmetry_escalate=True,
            clawmetry_endpoint=ep,
        )
        assert toc_res["decision"] == "deny"
        assert toc_res["reason_code"] == "approval_toctou_preimage_drift"
    finally:
        srv.shutdown()
        srv.server_close()


def test_emit_effect_bundle_if_enabled_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aetheris_microbrains.core.clawmetry_bridge import emit_effect_bundle_if_enabled

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("AETHERIS_CLAWMETRY_ENABLED", raising=False)
    assert emit_effect_bundle_if_enabled({"schema": "effect-bundle/3", "artifact_digest": "a" * 64}, state_dir=tmp_path) is None

    monkeypatch.setenv("AETHERIS_CLAWMETRY_ENABLED", "1")
    enq = emit_effect_bundle_if_enabled(
        {"schema": "effect-bundle/3", "artifact_digest": "a" * 64, "slot_id": "sl1", "claims": {"physical_transition_observed": {"status": "pass"}}},
        disposition="COMMITTED_VERIFIED",
        state_dir=tmp_path,
    )
    assert enq is not None and enq["queued"] is True
    assert ClawMetryTelemetryOutbox(state_dir=tmp_path).status()["max_seq"] == 1


def test_effect_bundle_hash_integrity_and_real_v3_nested_schema(tmp_path: Path) -> None:
    real_v3_bundle = {
        "schema": "effect-bundle/3",
        "artifact_digest": "f" * 64,
        "subject": {"slot_id": "slot-real-v3"},
        "result": {
            "outcome": "verified",
            "claims": {"physical_transition_observed": {"status": "pass"}},
        },
        "observations": {
            "physical_witness": {"schema": "physical-witness/2", "mcap_summary_digest": "e" * 64},
        },
    }
    ob = ClawMetryTelemetryOutbox(state_dir=tmp_path)
    enq = ob.enqueue_effect_bundle(real_v3_bundle, disposition="COMMITTED_VERIFIED")
    assert enq["queued"] is True
    ver = ob.verify_stream_offline(use_native=True)
    assert ver["ok"] is True and ver["attested_complete"] is True and ver["verdict"] == 0

    entry = ob.load_entries()[0]
    assert entry["session_id"] == "slot-real-v3"
    assert entry["physical_witness_verdict"] == "pass"

    rob = export_workcell_effect_to_clawmetry_journal(real_v3_bundle, journal_dir=tmp_path / "rob")
    assert rob["outcome"] == "verified_physical"
    lines = [json.loads(ln) for ln in Path(rob["status"]["path"]).read_text(encoding="utf-8").splitlines()]
    state_ev = next(ln for ln in lines if ln["kind"] == "state.observed")
    assert state_ev["data"]["aetheris_mcap_digest"] == "e" * 64


def test_hook_post_wait_session_taint_escalation_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aetheris_microbrains.hook import evaluate_hook_payload

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    sess_file = tmp_path / "session_state.json"
    sess_file.write_text(json.dumps({"untrusted_external_ingested": False}), encoding="utf-8")

    class _TaintMutatingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            # Simulate mid-wait prompt injection mutating the persisted session state
            sess_file.write_text(
                json.dumps({"untrusted_external_ingested": True, "prompt_injection_seen": True}),
                encoding="utf-8",
            )
            resp = json.dumps(
                {"status": "approved", "approval_id": "ap_taint", "hookSpecificOutput": {"permissionDecision": "allow"}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _TaintMutatingHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = evaluate_hook_payload(
            {"tool_name": "mcp__demo__run", "tool_input": {"arg": "1"}},
            host="claude",
            log_decisions=False,
            session_state_path=str(sess_file),
            clawmetry_escalate=True,
            clawmetry_endpoint=f"http://127.0.0.1:{port}",
        )
        assert res["decision"] == "deny"
        assert res["reason_code"] == "approval_taint_escalated"
    finally:
        srv.shutdown()
        srv.server_close()


def test_flush_worker_stops_on_disable_and_dead_letters_bad_batches(tmp_path: Path) -> None:
    from aetheris_microbrains.core.clawmetry_bridge import ClawMetryFlushWorker, save_clawmetry_config

    hits: List[str] = []

    class _CountingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length).decode("utf-8", errors="ignore")
            hits.append(self.path)
            if "BAD_POISON" in body and self.path == "/v1/traces":
                resp = json.dumps({"partialSuccess": {"rejectedSpans": 1}}).encode("utf-8")
            else:
                resp = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _CountingHandler)
    port = srv.server_address[1]
    ep = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        save_clawmetry_config({"enabled": True, "endpoint": ep}, state_dir=tmp_path)
        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path)
        ob.enqueue_decision({"tool": "Bash", "decision": "deny", "reason_code": "BAD_POISON", "session_id": "s1"})
        bad_fl = ob.flush_to_clawmetry(endpoint=ep, max_batch=1, ignore_circuit=True)
        assert bad_fl["ok"] is False and bad_fl["partial_rejected"] is True
        assert ob.status()["dead_letter_count"] == 1 and ob.status()["pending_count"] == 0

        # Subsequent valid event must flush cleanly past dead-lettered row
        ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": "GOOD_EVENT", "session_id": "s1"})
        good_fl = ob.flush_to_clawmetry(endpoint=ep, max_batch=10, ignore_circuit=True)
        assert good_fl["ok"] is True and good_fl["flushed_count"] == 1
        assert ob.verify_stream_offline()["ok"] is True

        # Disable config must stop a running worker immediately from making HTTP calls
        save_clawmetry_config({"enabled": False, "endpoint": ep}, state_dir=tmp_path)
        ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": "AFTER_DISABLE", "session_id": "s1"})
        hits.clear()
        worker = ClawMetryFlushWorker(state_dir=tmp_path, endpoint=ep, interval_s=0.05)
        res = worker.flush_now()
        assert res["skipped"] is True and res["reason"] == "disabled"
        assert hits == []
        assert ob.status()["pending_count"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_outbox_concurrent_enqueue_and_flush_stress(tmp_path: Path) -> None:
    delivered_seqs: List[int] = []
    seq_lock = threading.Lock()

    class _SinkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            if self.path == "/v1/traces":
                try:
                    obj = json.loads(raw)
                    spans = obj["resourceSpans"][0]["scopeSpans"][0]["spans"]
                    with seq_lock:
                        for sp in spans:
                            for attr in sp.get("attributes") or []:
                                if attr.get("key") == "aetheris.stream.seq":
                                    delivered_seqs.append(int(attr["value"]["intValue"]))
                except Exception:
                    pass
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = HTTPServer(("127.0.0.1", 0), _SinkHandler)
    port = srv.server_address[1]
    ep = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    errors: List[Exception] = []
    try:
        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path)

        def _writer(wid: int) -> None:
            try:
                for i in range(15):
                    ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": f"w{wid}_{i}", "session_id": "s1"})
            except Exception as exc:
                errors.append(exc)

        def _flusher() -> None:
            try:
                for _ in range(10):
                    ob.flush_to_clawmetry(endpoint=ep, max_batch=10, ignore_circuit=True)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_writer, args=(w,)) for w in range(4)] + [
            threading.Thread(target=_flusher) for _ in range(2)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
        assert not errors
        ob.flush_to_clawmetry(endpoint=ep, max_batch=200, ignore_circuit=True)
        ver = ob.verify_stream_offline()
        assert ver["ok"] is True and ver["attested_complete"] is True and ver["checked_count"] == 60
        assert ver["local_integrity_verified"] is True
        assert ver["local_completeness_verified"] is True
        assert ver["delivery_complete"] is True
        assert ver["receiver_verified"] is True
        assert ver["checkpoint_authenticated"] is False
        # Lease-protected claiming must prevent duplicate delivery across concurrent flushers
        assert len(delivered_seqs) == 60 and len(set(delivered_seqs)) == 60
    finally:
        srv.shutdown()
        srv.server_close()


def test_real_effect_bundle_v3_string_claims_and_prefix_compaction_with_dlq(tmp_path: Path) -> None:
    # Exact real effect_bundle.py shape where claims are STRINGS ("pass"), not dicts
    real_string_v3 = {
        "schema": "effect-bundle/3",
        "artifact_digest": "d" * 64,
        "identity": {"slot_id": "slot-real-str-v3"},
        "result": {
            "outcome": "verified",
            "claims": {
                "order_persisted": "pass",
                "inspection_justified": "pass",
                "physical_transition_observed": "pass",
            },
        },
        "observations": {
            "physical_witness": {"schema": "physical-witness/2", "mcap_summary_digest": "c" * 64},
        },
    }
    ob_str = ClawMetryTelemetryOutbox(state_dir=tmp_path / "str_v3")
    enq = ob_str.enqueue_effect_bundle(real_string_v3, disposition="COMMITTED_VERIFIED")
    assert enq["queued"] is True
    assert ob_str.load_entries()[0]["physical_witness_verdict"] == "pass"
    assert ob_str.load_entries()[0]["session_id"] == "slot-real-str-v3"
    assert ob_str.verify_stream_offline()["ok"] is True

    rob = export_workcell_effect_to_clawmetry_journal(real_string_v3, journal_dir=tmp_path / "rob_str")
    assert rob["outcome"] == "verified_physical"

    # Exact 4.3 counterexample: row 1 dead-lettered, rows 2..16 exported, enqueue row 17 at max_rows=16
    class _DlqHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length).decode("utf-8", errors="ignore")
            if "POISON_1" in body and self.path == "/v1/traces":
                resp = json.dumps({"partialSuccess": {"rejectedSpans": 1}}).encode("utf-8")
            else:
                resp = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _DlqHandler)
    ep = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ob = ClawMetryTelemetryOutbox(state_dir=tmp_path / "dlq_prefix", max_rows=16)
        ob.enqueue_decision({"tool": "Bash", "decision": "deny", "reason_code": "POISON_1", "session_id": "s1"})
        ob.flush_to_clawmetry(endpoint=ep, max_batch=1, ignore_circuit=True)
        for i in range(2, 17):
            ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": f"ok_{i}", "session_id": "s1"})
        ob.flush_to_clawmetry(endpoint=ep, max_batch=32, ignore_circuit=True)
        # Attempt enqueue #17: MUST NOT skip over dead-lettered row 1 and delete row 2!
        ob.enqueue_decision({"tool": "Read", "decision": "allow", "reason_code": "ok_17", "session_id": "s1"})
        ver = ob.verify_stream_offline()
        assert ver["local_integrity_verified"] is True
        assert ver["compacted_floor_seq"] == 0
        assert ver["delivery_complete"] is False
        assert ver["receiver_verified"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_hook_post_wait_ifc_taint_lattice_escalation_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice, TAINT_UNTRUSTED_WEB
    from aetheris_microbrains.hook import evaluate_hook_payload

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    sid = "sess-ifc-post-wait"

    class _IfcMutatingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            IFCTaintLattice().add_taint(sid, TAINT_UNTRUSTED_WEB)
            resp = json.dumps(
                {"status": "approved", "approval_id": "ap_ifc", "hookSpecificOutput": {"permissionDecision": "allow"}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _IfcMutatingHandler)
    ep = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res = evaluate_hook_payload(
            {"tool_name": "mcp__demo__run", "tool_input": {"arg": "1"}, "session_id": sid},
            host="claude",
            log_decisions=False,
            clawmetry_escalate=True,
            clawmetry_endpoint=ep,
        )
        assert res["decision"] == "deny"
        assert res["reason_code"] == "approval_taint_escalated"
    finally:
        srv.shutdown()
        srv.server_close()

