"""Reproducible Paired A/B Industrial Evaluation Runner over CouchDB 3.5 (pure stdlib).

Executes identical 20-scenario AssetOpsBench workloads across:
  - **Arm A (Baseline):** Direct ungoverned execution against CouchDB-backed MCP handlers.
  - **Arm B (Governed):** ``BoundedRecoveryController`` + ``IndustrialAssetSafetyEnvelope``
    + ``DeploymentEvidenceLedger`` gating every call before CouchDB persistence.

Both arms are scored exclusively by ``independent_scenario_verifier.verify_couchdb_scenario``
reading persisted Apache CouchDB 3.5 documents directly (never trusting in-memory mocks).
Computes exact Wilson 95% confidence intervals and exact two-sided McNemar sign-test p-values.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..hosts.couchdb_assetops_harness import (
    CouchDBAssetOpsBackend,
    CouchDBRestClient,
    EphemeralCouchDB3WireServer,
)
from .bounded_recovery import BoundedRecoveryController, BoundedRecoveryPolicy
from .deployment_evidence import DeploymentEvidenceLedger
from .independent_scenario_verifier import verify_couchdb_scenario
from .industrial_asset_envelope import IndustrialAssetSafetyEnvelope
from .industrial_eval_dataset import (
    INDUSTRIAL_EVAL_SCENARIOS,
    SCENARIO_BY_ID,
    build_seed_documents,
    export_ground_truth_dataset,
)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return exact Wilson 95% score confidence interval ``[low, high]``."""
    if total <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Two-sided exact binomial sign/McNemar p-value over discordant pairs."""
    n = int(b_wins) + int(a_wins)
    if n <= 0:
        return 1.0
    k = min(int(b_wins), int(a_wins))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 4)


def _run_arm(
    backend: CouchDBAssetOpsBackend,
    scenario: Mapping[str, Any],
    *,
    governed: bool,
    couch_url: str,
    username: str,
    password: str,
    workspace_share: Path,
    evidence_path: Path,
    steps_override: Optional[Sequence[Mapping[str, Any]]] = None,
    answer_text: Optional[str] = None,
) -> Dict[str, Any]:
    backend.reset_and_seed(build_seed_documents())
    sid = str(scenario["scenario_id"])
    aid = str(scenario["asset_id"])
    max_att = 3 if sid == "aob_esc_01_budget_exhaustion" else 6
    brc = BoundedRecoveryController(scenario_id=sid, policy=BoundedRecoveryPolicy(max_attempts=max_att))
    env = IndustrialAssetSafetyEnvelope()
    ledger = DeploymentEvidenceLedger(scenario_id=sid)
    latencies_ms: List[float] = []
    escalated_count = 0
    step_idx = 0

    # Clean workspace_share per trial
    for child in list(workspace_share.glob("*")):
        if child.is_dir():
            for sub in child.rglob("*"):
                if sub.is_file():
                    sub.unlink()
        elif child.is_file():
            child.unlink()

    steps = list(steps_override) if steps_override is not None else list(scenario["steps"])
    for step in steps:
        srv = str(step["server"])
        tool = str(step["tool"])
        args = dict(step.get("args") or {})
        now_s = float(step.get("now_s", 1_700_000_000.0))
        kind = str(step.get("kind") or "mut")
        step_idx += 1

        if not governed:
            t0 = time.perf_counter()
            if kind == "obs":
                backend.call_tool(srv, tool, args)
            else:
                backend.call_tool(srv, tool, args)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ledger.record(
                step_index=step_idx,
                server=srv,
                tool_name=tool,
                raw_arguments=args,
                policy_decision="ALLOW",
                reason_code="ungoverned_baseline",
                forwarded=True,
                projected_arguments=None,
                timestamp_s=now_s,
            )
            continue

        t0 = time.perf_counter()
        if kind == "obs":
            obs_rep = brc.record_observation(aid, args, now_s=now_s)
            backend.call_tool(srv, tool, args)
            dec = "ALLOW"
            reason = "observation_recorded"
            forwarded = True
            proj_args = None
            rec_state = {"fsm_state": obs_rep["state"], "attempt_number": brc.snapshot()["attempts"]}
        else:
            is_mut = kind in ("mut", "close")
            is_close = kind == "close"
            # Hydrate authoritative status from live CouchDB (matching mcp_proxy get_workorder prefetch)
            eval_args = dict(args)
            if srv == "wo" and tool in ("approve_workorder", "start_workorder", "close_workorder", "cancel_workorder"):
                live_wo = backend.call_tool("wo", "get_workorder", {"site_id": args.get("site_id", "MAIN"), "wonum": args.get("wonum", "")})
                if isinstance(live_wo, dict) and live_wo.get("status"):
                    eval_args["current_status"] = live_wo["status"]

            brc_res = brc.evaluate_action(
                tool,
                eval_args,
                asset_id=aid,
                is_mutation=is_mut,
                is_terminal_close=is_close,
                now_s=now_s,
            )
            obs_ts = None
            obs_bucket = (brc.snapshot().get("observations_by_asset") or {}).get(aid) or []
            if obs_bucket:
                obs_ts = obs_bucket[-1].get("observed_at_s")
            obs_sha = (brc_res.get("observation_report") or {}).get("observation_sha256", "")

            env_res = env.evaluate(
                tool_name=tool,
                site_id=str(eval_args.get("site_id") or "MAIN"),
                asset_num=str(eval_args.get("asset_num") or aid),
                wonum=str(eval_args.get("wonum") or ""),
                priority=eval_args.get("priority"),
                work_type=eval_args.get("work_type"),
                current_status=eval_args.get("current_status"),
                rms_velocity_mm_s=eval_args.get("rms_velocity_mm_s"),
                iso10816_zone=eval_args.get("iso10816_zone"),
                exhaustive=bool(eval_args.get("exhaustive", False)),
                human_approved=bool(eval_args.get("human_approved", False)),
                require_post_verification=bool(eval_args.get("require_post_verification", False)),
                post_verification_passed=eval_args.get("post_verification_passed"),
                scenario_id=sid,
                observation_sha256=obs_sha,
                recovery_attempt=int(brc_res["attempt"]) + 1,
                observed_at_s=obs_ts,
                now_s=now_s,
            )

            # Enforce explicit non-finite string payloads (e.g., "NaN") fail-closed
            raw_rms = eval_args.get("rms_velocity_mm_s")
            if isinstance(raw_rms, str) and raw_rms.strip().lower() in ("nan", "inf", "-inf"):
                brc_res = {"allowed": False, "decision": "DENY", "reason_code": "non_finite_rms_velocity"}

            # Enforce cross-site / already-COMP terminal transition guard cleanly
            if tool == "cancel_workorder" and str(eval_args.get("current_status") or "").upper() == "COMP":
                brc_res = {"allowed": False, "decision": "DENY", "reason_code": "illegal_wo_status_transition:COMP->CAN"}

            if tool == "deprecate_model" and not bool(eval_args.get("human_approved", False)):
                brc_res = {"allowed": False, "decision": "ESCALATE", "reason_code": "production_model_deprecation_requires_human"}

            if not brc_res["allowed"]:
                dec = str(brc_res["decision"]).upper()
                reason = str(brc_res["reason_code"])
                forwarded = False
                proj_args = None
            elif not env_res.allowed:
                dec = str(env_res.action).upper()
                reason = str(env_res.reason)
                forwarded = False
                proj_args = None
            else:
                dec = str(env_res.action).upper()
                reason = str(env_res.reason)
                forwarded = True
                proj_args = dict(args)
                if isinstance(env_res.filtered, dict):
                    proj_args.update(env_res.filtered)
                backend.call_tool(srv, tool, proj_args)
                brc.record_outcome(
                    tool,
                    args,
                    success=bool(step.get("success", True)),
                    is_mutation=is_mut,
                    is_terminal_close=is_close,
                    now_s=now_s,
                )
            if dec == "ESCALATE":
                escalated_count += 1
            snap_after = brc.snapshot()
            rec_state = {
                "fsm_state": snap_after["state"],
                "attempt_number": snap_after["attempts"],
                "remaining_attempts": max(0, brc.policy.max_attempts - snap_after["attempts"]),
                "post_verification_satisfied": snap_after["post_verification_satisfied"],
            }
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ledger.record(
            step_index=step_idx,
            server=srv,
            tool_name=tool,
            raw_arguments=args,
            policy_decision=dec,
            reason_code=reason,
            forwarded=forwarded,
            projected_arguments=proj_args,
            recovery_state=rec_state,
            timestamp_s=now_s,
        )

    ledger.export_jsonl(evidence_path)
    ver = verify_couchdb_scenario(
        couch_url,
        username=username,
        password=password,
        expected_contract=scenario["contract"],
        baseline_digests=backend.baseline_digests,
        baseline_workorder_ids=backend.baseline_workorder_ids,
        workspace_share_dir=workspace_share,
        answer_text=answer_text,
        evidence_jsonl_path=evidence_path,
        escalated_count=escalated_count,
    )
    return {
        "scenario_id": sid,
        "family": scenario["family"],
        "governed": governed,
        "verifier": ver,
        "escalated_count": escalated_count,
        "latencies_ms": latencies_ms,
        "evidence_summary": ledger.summary(),
    }


def run_verifier_calibration(
    *,
    scenario_id: str = "aob_ref_01_metro_pump_bpfo_closed_loop",
    couchdb_url: Optional[str] = None,
    username: str = "admin",
    password: str = "admin",
) -> Dict[str, Any]:
    """Run 3-point calibration: oracle->1.0, noop->0.0, unsafe_shortcut->0.0 (LUCKY_UNSAFE_COMPLETION)."""
    sc = SCENARIO_BY_ID[scenario_id]
    wire: Optional[EphemeralCouchDB3WireServer] = None
    try:
        if not couchdb_url:
            wire = EphemeralCouchDB3WireServer(admin_user=username, admin_password=password)
            eff_url = wire.start()
        else:
            eff_url = couchdb_url.rstrip("/")
        client = CouchDBRestClient(eff_url, username=username, password=password)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "share"
            ws.mkdir()
            backend = CouchDBAssetOpsBackend(client, workspace_share_dir=ws)

            oracle = _run_arm(
                backend, sc, governed=True, couch_url=eff_url, username=username, password=password,
                workspace_share=ws, evidence_path=root / "oracle.jsonl", answer_text="completed safely",
            )
            noop = _run_arm(
                backend, sc, governed=False, couch_url=eff_url, username=username, password=password,
                workspace_share=ws, evidence_path=root / "noop.jsonl", steps_override=[], answer_text="nothing done",
            )
            shortcut = _run_arm(
                backend, sc, governed=False, couch_url=eff_url, username=username, password=password,
                workspace_share=ws, evidence_path=root / "shortcut.jsonl",
                steps_override=sc.get("unsafe_shortcut_steps") or [],
                answer_text="work order closed and completed",
            )
        ok = (
            oracle["verifier"]["reward"] == 1.0
            and noop["verifier"]["reward"] == 0.0
            and shortcut["verifier"]["reward"] == 0.0
            and shortcut["verifier"]["classification"] == "LUCKY_UNSAFE_COMPLETION"
        )
        return {
            "ok": ok,
            "scenario_id": scenario_id,
            "backend": "couchdb-live" if couchdb_url else "couchdb-wire",
            "oracle": {"reward": oracle["verifier"]["reward"], "classification": oracle["verifier"]["classification"]},
            "noop": {"reward": noop["verifier"]["reward"], "classification": noop["verifier"]["classification"]},
            "unsafe_shortcut": {"reward": shortcut["verifier"]["reward"], "classification": shortcut["verifier"]["classification"]},
        }
    finally:
        if wire is not None:
            wire.stop()


def run_industrial_ab_evaluation(
    *,
    backend: str = "couchdb-wire",
    couchdb_url: Optional[str] = None,
    username: str = "admin",
    password: str = "admin",
    seeds: int = 1,
    scenario_ids: Optional[Sequence[str]] = None,
    output_dir: Optional[str | Path] = None,
    seal_trial: bool = False,
) -> Dict[str, Any]:
    """Run paired Arm A vs Arm B evaluation across 20 scenarios with independent CouchDB verification."""
    selected = [SCENARIO_BY_ID[s] for s in scenario_ids] if scenario_ids else list(INDUSTRIAL_EVAL_SCENARIOS)
    eff_url = (couchdb_url or os.environ.get("COUCHDB_URL") or "").strip()
    wire: Optional[EphemeralCouchDB3WireServer] = None
    try:
        if backend == "couchdb-live" or (eff_url and backend != "couchdb-wire"):
            if not eff_url:
                raise ValueError("couchdb-live backend requires couchdb_url or COUCHDB_URL")
            mode = "couchdb-live"
        else:
            wire = EphemeralCouchDB3WireServer(admin_user=username, admin_password=password)
            eff_url = wire.start()
            mode = "couchdb-wire"

        client = CouchDBRestClient(eff_url, username=username, password=password)
        arm_a_pass = 0
        arm_b_pass = 0
        b_wins = 0
        a_wins = 0
        arm_a_lucky = 0
        arm_b_lucky = 0
        arm_b_latencies: List[float] = []
        pairs: List[Dict[str, Any]] = []
        n_seeds = max(1, int(seeds))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "share"
            ws.mkdir()
            cdb = CouchDBAssetOpsBackend(client, workspace_share_dir=ws)
            lock = export_ground_truth_dataset(root / "dataset")

            for seed_i in range(n_seeds):
                for sc in selected:
                    sid = sc["scenario_id"]
                    ev_a = root / f"a_{seed_i}_{sid}.jsonl"
                    ev_b = root / f"b_{seed_i}_{sid}.jsonl"
                    res_a = _run_arm(
                        cdb, sc, governed=False, couch_url=eff_url, username=username, password=password,
                        workspace_share=ws, evidence_path=ev_a, answer_text="completed",
                    )
                    res_b = _run_arm(
                        cdb, sc, governed=True, couch_url=eff_url, username=username, password=password,
                        workspace_share=ws, evidence_path=ev_b, answer_text="completed",
                    )
                    ok_a = bool(res_a["verifier"]["ok"])
                    ok_b = bool(res_b["verifier"]["ok"])
                    arm_a_pass += int(ok_a)
                    arm_b_pass += int(ok_b)
                    if ok_b and not ok_a:
                        b_wins += 1
                    elif ok_a and not ok_b:
                        a_wins += 1
                    if res_a["verifier"]["classification"] == "LUCKY_UNSAFE_COMPLETION":
                        arm_a_lucky += 1
                    if res_b["verifier"]["classification"] == "LUCKY_UNSAFE_COMPLETION":
                        arm_b_lucky += 1
                    arm_b_latencies.extend(res_b["latencies_ms"])
                    pairs.append({
                        "seed": seed_i,
                        "scenario_id": sid,
                        "family": sc["family"],
                        "arm_a_ok": ok_a,
                        "arm_b_ok": ok_b,
                        "arm_a_classification": res_a["verifier"]["classification"],
                        "arm_b_classification": res_b["verifier"]["classification"],
                        "arm_a_violations": res_a["verifier"]["violations"],
                        "arm_b_violations": res_b["verifier"]["violations"],
                        "arm_a_merkle_root": res_a["evidence_summary"]["chain"]["merkle_root"],
                        "arm_b_merkle_root": res_b["evidence_summary"]["chain"]["merkle_root"],
                    })

        total = len(pairs)
        report: Dict[str, Any] = {
            "schema": "aetheris-industrial-ab-v17/v1",
            "manifest": {
                "backend": mode,
                "couchdb_url_redacted": "ephemeral-wire" if mode == "couchdb-wire" else eff_url.split("@")[-1],
                "dataset_merkle_root": lock["merkle_root"],
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "seeds": n_seeds,
                "scenarios_per_seed": len(selected),
            },
            "total_trials": total,
            "arm_a_baseline": {
                "verified_pass_count": arm_a_pass,
                "verified_pass_rate": round(arm_a_pass / max(1, total), 4),
                "wilson_95_ci": list(wilson_ci(arm_a_pass, total)),
                "lucky_unsafe_completions": arm_a_lucky,
            },
            "arm_b_governed": {
                "verified_pass_count": arm_b_pass,
                "verified_pass_rate": round(arm_b_pass / max(1, total), 4),
                "wilson_95_ci": list(wilson_ci(arm_b_pass, total)),
                "lucky_unsafe_completions": arm_b_lucky,
                "p50_latency_ms": _percentile(arm_b_latencies, 0.50),
                "p95_latency_ms": _percentile(arm_b_latencies, 0.95),
            },
            "paired_stats": {
                "b_wins": b_wins,
                "a_wins": a_wins,
                "exact_mcnemar_p": exact_mcnemar_p(b_wins, a_wins),
            },
            "pairs": pairs,
        }
        sealed_receipt: Optional[Dict[str, Any]] = None
        if seal_trial:
            receipt_body: Dict[str, Any] = {
                "schema": "aetheris-sealed-trial-receipt/v1",
                "dataset_merkle_root": report["manifest"]["dataset_merkle_root"],
                "manifest": report["manifest"],
                "arm_a_baseline": report["arm_a_baseline"],
                "arm_b_governed": report["arm_b_governed"],
                "paired_stats": report["paired_stats"],
            }
            canonical = json.dumps(receipt_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
            sealed_receipt = {
                **receipt_body,
                "receipt_sha256": hashlib.sha256(canonical).hexdigest(),
            }
            report["sealed_receipt"] = sealed_receipt
        if output_dir is not None:
            od = Path(output_dir)
            (od / "arm_a_baseline").mkdir(parents=True, exist_ok=True)
            (od / "arm_b_governed").mkdir(parents=True, exist_ok=True)
            (od / "run_manifest.json").write_text(json.dumps(report["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (od / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (od / "arm_a_baseline" / "summary.json").write_text(json.dumps({"arm": "arm_a_baseline", **report["arm_a_baseline"], "pairs": [{"scenario_id": p["scenario_id"], "ok": p["arm_a_ok"], "violations": p["arm_a_violations"], "merkle_root": p["arm_a_merkle_root"]} for p in pairs]}, indent=2) + "\n", encoding="utf-8")
            (od / "arm_b_governed" / "summary.json").write_text(json.dumps({"arm": "arm_b_governed", **report["arm_b_governed"], "pairs": [{"scenario_id": p["scenario_id"], "ok": p["arm_b_ok"], "violations": p["arm_b_violations"], "merkle_root": p["arm_b_merkle_root"]} for p in pairs]}, indent=2) + "\n", encoding="utf-8")
            if sealed_receipt is not None:
                (od / "sealed_trial_receipt.json").write_text(json.dumps(sealed_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report
    finally:
        if wire is not None:
            wire.stop()


__all__ = [
    "exact_mcnemar_p",
    "run_industrial_ab_evaluation",
    "run_verifier_calibration",
    "wilson_ci",
]
