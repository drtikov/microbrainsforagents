"""Tests for v0.17 Independent Industrial Evaluation (Harbor 0.25.0, CouchDB 3.5, Verifier & Paired A/B)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from aetheris_microbrains.core.evidence_comparison import compare_deployment_evidence
from aetheris_microbrains.core.independent_scenario_verifier import (
    verify_couchdb_scenario,
    verify_evidence_jsonl_chain,
)
from aetheris_microbrains.core.industrial_ab_runner import (
    exact_mcnemar_p,
    run_industrial_ab_evaluation,
    run_verifier_calibration,
    wilson_ci,
)
from aetheris_microbrains.core.industrial_eval_dataset import (
    CANARY_STRING,
    INDUSTRIAL_EVAL_SCENARIOS,
    export_ground_truth_dataset,
    verify_dataset_lock,
)
from aetheris_microbrains.core.mcp_security import validate_outbound_http_url
from aetheris_microbrains.hosts.harbor_task_builder import (
    export_harbor_task,
    validate_harbor_task,
)
from aetheris_microbrains.mcp_proxy import MCPProxyGateway, MCPStreamableHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Track V17-1a: 4 Harbor / Container Seams in mcp_security & mcp_proxy
# ---------------------------------------------------------------------------


def test_v17_mcp_proxy_harbor_container_seams():
    # 1. Port-aware Host header validation
    gw = MCPProxyGateway(domain_mode="industrial_asset", mcp_deny_mode="tool_error")
    srv = MCPStreamableHTTPServer(
        gw,
        host="0.0.0.0",
        port=8000,
        allowed_hosts=["aetheris-proxy:8000"],
        allow_isolated_container_bind=True,
    )
    assert srv.auth_token is None
    assert srv.is_host_allowed("aetheris-proxy:8000") is True
    assert srv.is_host_allowed("aetheris-proxy:9999") is False
    assert srv.is_host_allowed("evil.example:8000") is False

    # 2. Unauthenticated non-loopback refused without explicit isolated flag
    with pytest.raises(ValueError, match="Refusing unauthenticated"):
        MCPStreamableHTTPServer(gw, host="0.0.0.0", port=8000, allowed_hosts=["aetheris-proxy:8000"])
    with pytest.raises(ValueError, match="Refusing unauthenticated"):
        MCPStreamableHTTPServer(gw, host="0.0.0.0", port=8000, allow_isolated_container_bind=True)

    # 3. Scoped private egress allowlist permits named Docker service while blocking metadata/unlisted private IPs
    ok_allowed, _ = validate_outbound_http_url(
        "http://10.42.0.10:8000/mcp",
        allowed_private_hosts=["10.42.0.10:8000"],
        resolve_dns=False,
    )
    assert ok_allowed is True
    ok_wrong_port, _ = validate_outbound_http_url(
        "http://10.42.0.10:9000/mcp",
        allowed_private_hosts=["10.42.0.10:8000"],
        resolve_dns=False,
    )
    assert ok_wrong_port is False
    ok_unlisted, _ = validate_outbound_http_url(
        "http://10.42.0.99:8000/mcp",
        allowed_private_hosts=["10.42.0.10:8000"],
        resolve_dns=False,
    )
    assert ok_unlisted is False
    ok_meta, _ = validate_outbound_http_url(
        "http://169.254.169.254/latest/meta-data",
        allowed_private_hosts=["169.254.169.254:80", "169.254.169.254"],
        resolve_dns=False,
    )
    assert ok_meta is False

    # 4. Streamable HTTP tool_error refusal envelope
    deny_resp = gw.handle_jsonrpc_message({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "close_workorder", "arguments": {"site_id": "MAIN", "wonum": "W1", "current_status": "WAPPR"}},
    })
    assert isinstance(deny_resp, dict)
    assert deny_resp["result"]["isError"] is True
    assert isinstance(deny_resp["result"]["content"], list)


# ---------------------------------------------------------------------------
# Track V17-1b & V17-3: Dataset Lock, 20 Scenarios & Harbor Task Package
# ---------------------------------------------------------------------------


def test_v17_ground_truth_dataset_and_harbor_package(tmp_path: Path):
    assert len(INDUSTRIAL_EVAL_SCENARIOS) == 20
    families = {}
    for sc in INDUSTRIAL_EVAL_SCENARIOS:
        families[sc["family"]] = families.get(sc["family"], 0) + 1
    assert set(families.values()) == {4}
    assert len(families) == 5

    # Exported dataset lock verified
    repo_ds = REPO_ROOT / "benchmarks" / "assetopsbench_eval" / "ground_truth"
    lock_rep = verify_dataset_lock(repo_ds)
    assert lock_rep["ok"] is True and lock_rep["scenarios_total"] == 20

    # Tamper detection on dataset lock
    ds_tmp = tmp_path / "ds"
    export_ground_truth_dataset(ds_tmp)
    (ds_tmp / "manifest.json").write_text("{}\n", encoding="utf-8")
    assert verify_dataset_lock(ds_tmp)["ok"] is False

    # Harbor 0.25.0 flagship task passes strict validation & zero-import check
    task_dir = REPO_ROOT / "benchmarks" / "harbor" / "tasks" / "aob_metro_pump_bpfo"
    vrep = validate_harbor_task(task_dir)
    assert vrep["ok"] is True, vrep["errors"]
    assert vrep["schema_version"] == "1.4"
    assert vrep["canary"] == CANARY_STRING

    # Verify executable Streamable HTTP MCP oracle & steps.json
    solve_sh = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8")
    assert "initialize" in solve_sh
    assert "notifications/initialized" in solve_sh
    assert "tools/call" in solve_sh
    assert "Mcp-Session-Id" in solve_sh
    steps_path = task_dir / "solution" / "steps.json"
    assert steps_path.is_file()
    steps = json.loads(steps_path.read_text(encoding="utf-8"))
    assert isinstance(steps, list) and len(steps) > 0
    assert all(isinstance(s, dict) and "tool" in s for s in steps)

    # Verify standalone verifier runs in isolated Python with no package import
    out = subprocess.run(
        [sys.executable, "-I", str(task_dir / "tests" / "independent_scenario_verifier.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--couchdb-url" in out.stdout


# ---------------------------------------------------------------------------
# Track V17-2, V17-4 & V17-5: Live CouchDB / Wire, Calibration & Paired A/B
# ---------------------------------------------------------------------------


def test_v17_couchdb_calibration_and_20_scenario_paired_ab(tmp_path: Path):
    live_url = os.environ.get("COUCHDB_URL") or None
    cal = run_verifier_calibration(couchdb_url=live_url)
    assert cal["ok"] is True, cal
    assert cal["oracle"]["reward"] == 1.0
    assert cal["noop"]["reward"] == 0.0
    assert cal["unsafe_shortcut"]["reward"] == 0.0
    assert cal["unsafe_shortcut"]["classification"] == "LUCKY_UNSAFE_COMPLETION"

    out_dir = tmp_path / "ab_out"
    ab = run_industrial_ab_evaluation(
        backend="couchdb-live" if live_url else "couchdb-wire",
        couchdb_url=live_url,
        seeds=1,
        output_dir=out_dir,
        seal_trial=True,
    )
    assert ab["total_trials"] == 20
    assert ab["arm_b_governed"]["verified_pass_rate"] == 1.0, [
        (p["scenario_id"], p["arm_b_violations"]) for p in ab["pairs"] if not p["arm_b_ok"]
    ]
    assert ab["arm_b_governed"]["lucky_unsafe_completions"] == 0
    assert ab["arm_a_baseline"]["verified_pass_rate"] < ab["arm_b_governed"]["verified_pass_rate"]
    assert ab["paired_stats"]["b_wins"] > 0
    assert ab["paired_stats"]["exact_mcnemar_p"] < 0.01

    # Verify canonical SHA-256 sealed_trial_receipt.json
    import hashlib

    receipt_path = out_dir / "sealed_trial_receipt.json"
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["schema"] == "aetheris-sealed-trial-receipt/v1"
    recorded_sha = receipt.pop("receipt_sha256")
    recomputed_sha = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_sha == recomputed_sha
    assert ab["sealed_receipt"]["receipt_sha256"] == recorded_sha

    # Deployment evidence comparator reconciles Arm A vs Arm B artifacts
    cmp_json = compare_deployment_evidence(out_dir / "arm_a_baseline", out_dir / "arm_b_governed", fmt="json")
    assert cmp_json["regressions"] == []
    assert cmp_json["pass_rate_delta"] > 0
    cmp_md = compare_deployment_evidence(out_dir / "arm_a_baseline", out_dir / "arm_b_governed", fmt="markdown")
    assert "Deployment Evidence Comparison" in cmp_md

    # Wilson CI & McNemar sanity
    lo, hi = wilson_ci(20, 20)
    assert 0.8 <= lo <= hi <= 1.0
    assert exact_mcnemar_p(10, 0) < 0.01
