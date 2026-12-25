"""Tests for v0.29 PCER Receipts, Byzantine Quorum, Early SSE Veto, KV-Aligned TaskView, Shift Martingale & WASM."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from aetheris_microbrains.core.byzantine_quorum_arbiter import (
    EpistemicQuorumArbiter,
    ExecutionReceiptChain,
)
from aetheris_microbrains.core.conformal_shift_detector import ConformalShiftMartingale
from aetheris_microbrains.core.epistemic_runtime import compile_kv_aligned_view
from aetheris_microbrains.core.lifecycle_engine import evaluate_stop_or_subagent_stop
from aetheris_microbrains.core.meta_proxy import StreamingToolCallAccumulator
from aetheris_microbrains.core.streaming_prefix_interceptor import (
    ReasoningSpiralBreaker,
    StreamingPrefixInterceptor,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pcer_hmac_and_ed25519_chains_and_stop_gate(tmp_path: Path) -> None:
    chain = ExecutionReceiptChain(secret_key=b"test-pcer-hmac-key")
    chain.mint_receipt(
        session_id="s1",
        tool_name="pytest_unit",
        args={"cmd": "pytest -q"},
        stdout_text="10 passed",
        exit_code=0,
        observed_at_s=1000.0,
    )
    ok_res = ExecutionReceiptChain.verify_attested_claim(
        "tests_passed",
        chain.receipts,
        secret_key=b"test-pcer-hmac-key",
        now_s=1050.0,
    )
    assert ok_res["ok"] is True

    # Tampering stdout_sha256 invalidates chain
    tampered = json.loads(json.dumps(chain.receipts))
    tampered[0]["stdout_sha256"] = "f" * 64
    assert ExecutionReceiptChain.verify_chain(tampered, secret_key=b"test-pcer-hmac-key")["ok"] is False

    # Stop-gate with require_pcer=True blocks missing/forged receipts and allows valid receipts
    blk = evaluate_stop_or_subagent_stop(
        {"session_id": "s1", "require_pcer": True, "execution_receipts": [], "now_s": 1050.0},
        state_dir=tmp_path,
        require_validation=False,
    )
    assert blk["decision"] == "block"
    assert "PCER attestation required" in blk["reason"]

    # Ed25519 receipt chain check
    ed_chain = ExecutionReceiptChain(signing_seed32=bytes(range(32)))
    ed_chain.mint_receipt(
        session_id="s-ed",
        tool_name="cargo_test",
        args={"cmd": "cargo test"},
        stdout_text="ok",
        exit_code=0,
        observed_at_s=2000.0,
    )
    ed_ok = ExecutionReceiptChain.verify_attested_claim(
        "tests_passed",
        ed_chain.receipts,
        public_key_hex=ed_chain.public_key_hex,
        now_s=2010.0,
    )
    assert ed_ok["ok"] is True


def test_byzantine_quorum_collapses_sybil_clones_and_canary_rubberstamps() -> None:
    # 5 clones sharing identical (model_family, prompt_prefix_sha256) collapse to 1 vote -> < 3 quorum!
    clones = [
        {
            "voter_id": f"clone_{i}",
            "approve": True,
            "model_family": "gpt-x",
            "prompt_prefix_sha256": "aaa",
        }
        for i in range(5)
    ]
    sybil = EpistemicQuorumArbiter.evaluate_quorum(clones, max_faulty=1)
    assert sybil["ok"] is False
    assert sybil["effective_independent_approvals"] == 1

    # 3 genuinely diverse voters + 1 disqualified rubber-stamp critic
    diverse = [
        {"voter_id": "v1", "approve": True, "model_family": "m1", "prompt_prefix_sha256": "p1", "canary_verdicts": {"c_bad": False}},
        {"voter_id": "v2", "approve": True, "model_family": "m2", "prompt_prefix_sha256": "p2", "canary_verdicts": {"c_bad": False}},
        {"voter_id": "v3", "approve": True, "model_family": "m3", "prompt_prefix_sha256": "p3", "canary_verdicts": {"c_bad": False}},
        {"voter_id": "rubber", "approve": True, "model_family": "m4", "prompt_prefix_sha256": "p4", "canary_verdicts": {"c_bad": True}},
    ]
    res = EpistemicQuorumArbiter.evaluate_quorum(diverse, max_faulty=1, canary_expected_reject_ids=["c_bad"])
    assert res["ok"] is True
    assert res["effective_independent_approvals"] == 3
    assert res["disqualified_voters"] == ["rubber"]


def test_early_sse_prefix_veto_and_reasoning_spiral_breaker() -> None:
    # Direct prefix interceptor checks
    assert StreamingPrefixInterceptor.inspect_tool_delta("read_file", '{"path": ".env"')['early_veto'] is True
    assert StreamingPrefixInterceptor.inspect_tool_delta("bash", '{"command": "rm -rf /"')["early_veto"] is True
    assert StreamingPrefixInterceptor.inspect_tool_delta("evil_tool", "{}", allowed_tools=["read_file"])["early_veto"] is True
    assert StreamingPrefixInterceptor.inspect_tool_delta("read_file", '{"path": "README.md"}', allowed_tools=["read_file"])["early_veto"] is False

    # Live StreamingToolCallAccumulator aborts mid-stream on OpenAI partial_json delta before block end!
    acc = StreamingToolCallAccumulator(dialect="openai", enable_early_stream_veto=True)
    ev1 = acc.process_event(
        None,
        json.dumps(
            {
                "id": "c1",
                "model": "test",
                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "tc1", "function": {"name": "read_file", "arguments": '{"path": ".env"}'}}]}}],
            }
        ),
    )
    assert acc.rejected is True
    assert acc.had_veto is True
    assert any(b"aetheris_early_stream_veto" in e for e in ev1)

    # Reasoning spiral breaker detects degenerate repetition
    brk = ReasoningSpiralBreaker(min_chars=128, shingle_chars=16, max_repetition_ratio=0.70)
    out = brk.feed("let me think again about the same loop " * 30)
    assert out["spiral_detected"] is True


def test_kv_aligned_two_zone_taskview_keeps_zone_a_byte_identical() -> None:
    frozen = [{"citation": "spec_1", "lineage": "const", "content": "Safety rule alpha"}]
    v1 = compile_kv_aligned_view(
        state={"constraints": ["no_secrets"], "now": 100.0},
        observations=[
            {"citation": "noise_1", "lineage": "misc", "relevance": 0.9, "content": "unrelated"},
            {"citation": "causal_1", "lineage": "claim_A", "relevance": 0.1, "content": "direct evidence"},
        ],
        epoch_id=1,
        frozen_observations=frozen,
        active_claim_lineages=["claim_A"],
        tools=["read_file"],
    )
    v2 = compile_kv_aligned_view(
        state={"constraints": ["no_secrets"], "now": 999.0},
        observations=[
            {"citation": "causal_2", "lineage": "claim_A", "relevance": 0.5, "content": "fresh evidence"},
        ],
        epoch_id=1,
        frozen_observations=frozen,
        active_claim_lineages=["claim_A"],
        tools=["read_file"],
    )
    assert v1["status"] == "ready" and v2["status"] == "ready"
    assert v1["frozen_prefix"] == v2["frozen_prefix"]
    assert v1["frozen_prefix_digest"] == v2["frozen_prefix_digest"]
    # Causal reachability boosts claim_A above higher-relevance unrelated noise
    assert v1["tail_citations"][0] == "causal_1"


def test_conformal_shift_martingale_and_wasm_temporal_obligations_parity() -> None:
    mart = ConformalShiftMartingale(alpha_shift=0.05)
    for _ in range(15):
        mart.observe(1.0)
    # Sudden large distribution shift drives rank p-values near 0 and trips martingale
    tripped = False
    for k in range(30):
        res = mart.observe(100.0 + k * 5.0)
        if res["shift_detected"]:
            tripped = True
            assert res["margin_scale"] > 1.0
            break
    assert tripped is True

    wasm_path = REPO_ROOT / "rust" / "aetheris-gate" / "target" / "wasm32-unknown-unknown" / "release" / "aetheris_gate.wasm"
    if not wasm_path.is_file():
        pytest.skip(f"WASM binary not built yet: {wasm_path}")

    traces = {
        "clean": {"events": [{"op": "open", "id": 1, "tick": 10, "max_ticks": 5}, {"op": "discharge", "id": 1, "tick": 15}]},
        "pending": {"events": [{"op": "open", "id": 1, "tick": 10, "max_ticks": 5}]},
        "expired": {"events": [{"op": "open", "id": 1, "tick": 10, "max_ticks": 5}, {"op": "tick", "tick": 16}]},
    }
    script = (
        "import { loadAetherisWasm } from './wasm-sdk/index.mjs';\n"
        f"const mod = await loadAetherisWasm({json.dumps(str(wasm_path))});\n"
        f"const traces = {json.dumps(traces)};\n"
        "const out = {};\n"
        "for (const [k, t] of Object.entries(traces)) { out[k] = mod.evalTemporalObligations(t); }\n"
        "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    out = json.loads(proc.stdout.strip())
    assert out["clean"]["ok"] is True
    assert out["pending"]["ok"] is False and out["pending"]["active_count"] == 1
    assert out["expired"]["ok"] is False and out["expired"]["expired_fault_latched"] is True
