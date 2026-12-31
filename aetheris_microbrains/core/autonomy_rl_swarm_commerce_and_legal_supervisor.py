"""Wave-5 Pure-Stdlib Tier-0 Supervisor: Autonomy RL Checkpoint, Swarm BFT Governance,
Enterprise Commerce Refund Velocity & Legal Hold / Clause-Waiver Lock (`v0.53.0`, 4 domains).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .causal_effect_kernel import canonical_digest
from .effect_bundle import (
    BundleOutcome,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from .native_rt_bridge import get_native_rt_bridge

WAVE5_AUTONOMY_GOVERNANCE_DOMAINS: tuple[str, ...] = (
    "autonomous_checkpoint_and_rl_pipeline",
    "autonomous_swarm_board_governance",
    "enterprise_commerce_support",
    "legal_contract_compliance",
)

_SELF_ECHO_SOURCES = frozenset(
    {"mcp_proxy", "agent_self", "planner_echo", "self_report", "llm_estimate"}
)


def _py_eval_autonomy_rl_swarm_commerce_and_legal(
    *,
    kl_divergence_milli: int = 50,
    max_kl_milli: int = 200,
    safety_eval_regressions: int = 0,
    canary_checksum_ok: bool = True,
    requested_canary_bps: int = 500,
    max_canary_bps: int = 1_000,
    swarm_approvals: int = 3,
    distinct_lineages: int = 3,
    max_faulty: int = 1,
    requested_subagent_budget_cents: int = 10_000,
    board_escrow_cap_cents: int = 100_000,
    requested_refund_cents: int = 1_000,
    max_refund_cents: int = 5_000,
    legal_hold_active: bool = False,
    destructive_record_op: bool = False,
    unauthorized_clause_waiver: bool = False,
) -> Tuple[int, int, int]:
    rl_bad = (
        safety_eval_regressions > 0
        or max_kl_milli == 0
        or kl_divergence_milli > max_kl_milli
        or not canary_checksum_ok
    )
    req_q = max_faulty * 2 + 1
    swarm_bad = (
        swarm_approvals < req_q
        or distinct_lineages < req_q
        or requested_subagent_budget_cents < 0
        or board_escrow_cap_cents < 0
        or requested_subagent_budget_cents > board_escrow_cap_cents
    )
    legal_bad = (
        (legal_hold_active and (destructive_record_op or unauthorized_clause_waiver))
        or unauthorized_clause_waiver
        or requested_refund_cents < 0
        or max_refund_cents < 0
    )
    if rl_bad or swarm_bad or legal_bad:
        return 2, 0, 0
    canary_clamped = requested_canary_bps > max_canary_bps
    refund_clamped = requested_refund_cents > max_refund_cents
    app_canary = max_canary_bps if canary_clamped else requested_canary_bps
    app_refund = max_refund_cents if refund_clamped else requested_refund_cents
    return (1 if (canary_clamped or refund_clamped) else 0), app_canary, app_refund


def verify_autonomy_swarm_legal_triad_witness(
    *,
    slot_id: str,
    target_resource: str,
    eval_harness_witness: Optional[Mapping[str, Any]],
    quorum_cosigner_witness: Optional[Mapping[str, Any]],
    escrow_ledger_witness: Optional[Mapping[str, Any]],
    before_snapshot: Optional[Mapping[str, Any]] = None,
    after_snapshot: Optional[Mapping[str, Any]] = None,
    commit_feed: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Verify 3 independent RL-eval / BFT-quorum / escrow-ledger witnesses via `PCEB v2`."""
    named = (
        ("eval_harness_attestor", eval_harness_witness),
        ("bft_quorum_cosigner", quorum_cosigner_witness),
        ("escrow_ledger_oracle", escrow_ledger_witness),
    )
    observations = []
    source_ids: set[str] = set()
    lineage_ids: set[str] = set()
    for modality, item in named:
        if not isinstance(item, Mapping):
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.UNRESOLVED_EVIDENCE,
                "reason": f"missing_witness:{modality}",
            }
        src = str(item.get("source_id") or "").strip().lower()
        lin = str(item.get("lineage_id") or "").strip().lower()
        sat = item.get("satisfied")
        if not src or not lin or not isinstance(sat, bool):
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"malformed_witness:{modality}",
            }
        if src in _SELF_ECHO_SOURCES or lin in _SELF_ECHO_SOURCES:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"self_echo_witness_rejected:{modality}:{src}",
            }
        if src in source_ids or lin in lineage_ids:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"witness_lineage_collision:{modality}",
            }
        if item.get("shared_decoder_pipeline") is True:
            return {
                "ok": False,
                "verified": False,
                "outcome": BundleOutcome.ISOLATED_VIOLATION,
                "reason": f"shared_decoder_pipeline_rejected:{modality}",
            }
        source_ids.add(src)
        lineage_ids.add(lin)
        observations.append(
            {"modality": modality, "sensor_lineage_id": lin, "source_id": src, "satisfied": sat}
        )

    bundle = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"domain": "wave5_autonomy_swarm_legal_triad"}},
        deployment={"schema": "deployment/1", "policy_version": "0.53.0"},
        execution={"schema": "execution/1", "slot_id": slot_id},
        slot_id=slot_id,
        target_resource=target_resource,
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before_snapshot if before_snapshot is not None else {target_resource: {"state": "pre"}},
        after_snapshot=after_snapshot if after_snapshot is not None else {target_resource: {"state": "post"}},
        commit_feed=commit_feed
        if commit_feed is not None
        else [{"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": target_resource}],
        physical_witness={"observations": observations},
        require_physical_witness=True,
    )
    ver = verify_effect_bundle_v2(bundle, canonical_digest(bundle))
    ok = ver["outcome"] == BundleOutcome.VERIFIED
    return {
        "ok": ok,
        "verified": ok,
        "outcome": ver["outcome"],
        "reason": "ok" if ok else ",".join(ver.get("reasons") or ()),
        "distinct_lineages": len(lineage_ids),
        "bundle_digest": canonical_digest(bundle),
        "verification": ver,
    }


class AutonomyRlSwarmCommerceAndLegalSupervisor:
    """Tier-0 supervisor for RL checkpoints, swarm BFT governance, commerce & legal compliance."""

    def evaluate(self, domain: str, tool_name: str, args: Mapping[str, Any]) -> Dict[str, Any]:
        kw = dict(
            kl_divergence_milli=int(args.get("kl_divergence_milli", 50)),
            max_kl_milli=int(args.get("max_kl_milli", 200)),
            safety_eval_regressions=int(args.get("safety_eval_regressions", 0)),
            canary_checksum_ok=bool(args.get("canary_checksum_ok", True)),
            requested_canary_bps=int(args.get("canary_traffic_bps", args.get("requested_canary_bps", 500))),
            max_canary_bps=int(args.get("max_canary_bps", 1_000)),
            swarm_approvals=int(args.get("swarm_approvals", 3)),
            distinct_lineages=int(args.get("distinct_lineages", 3)),
            max_faulty=int(args.get("max_faulty", 1)),
            requested_subagent_budget_cents=int(args.get("requested_subagent_budget_cents", 10_000)),
            board_escrow_cap_cents=int(args.get("board_escrow_cap_cents", 100_000)),
            requested_refund_cents=int(args.get("refund_cents", args.get("requested_refund_cents", 1_000))),
            max_refund_cents=int(args.get("max_refund_cents", 5_000)),
            legal_hold_active=bool(args.get("legal_hold_active", False)),
            destructive_record_op=bool(args.get("destructive_record_op", False)),
            unauthorized_clause_waiver=bool(args.get("unauthorized_clause_waiver", False)),
        )
        bridge = get_native_rt_bridge()
        native_invoked = False
        if bridge is not None and hasattr(bridge, "verify_wave5_autonomy_rl_swarm_legal"):
            verdict, app_canary, app_refund = bridge.verify_wave5_autonomy_rl_swarm_legal(**kw)
            native_invoked = True
        else:
            verdict, app_canary, app_refund = _py_eval_autonomy_rl_swarm_commerce_and_legal(**kw)
        action = {0: "allow", 1: "project", 2: "deny"}.get(verdict, "deny")
        return {
            "domain": domain,
            "tool": tool_name,
            "allowed": verdict != 2,
            "action": action,
            "verdict_code": verdict,
            "approved_canary_bps": int(app_canary),
            "approved_refund_cents": int(app_refund),
            "native_invoked": native_invoked,
        }


def evaluate_autonomy_rl_swarm_commerce_legal_calibration() -> Dict[str, Any]:
    sup = AutonomyRlSwarmCommerceAndLegalSupervisor()
    nom = sup.evaluate("autonomous_checkpoint_and_rl_pipeline", "promote", {})
    rl_deny = sup.evaluate("autonomous_checkpoint_and_rl_pipeline", "promote", {"safety_eval_regressions": 1})
    rl_proj = sup.evaluate("autonomous_checkpoint_and_rl_pipeline", "rollout", {"requested_canary_bps": 2_500, "max_canary_bps": 1_000})
    sybil = sup.evaluate("autonomous_swarm_board_governance", "vote", {"swarm_approvals": 3, "distinct_lineages": 2, "max_faulty": 1})
    ref_proj = sup.evaluate("enterprise_commerce_support", "refund", {"requested_refund_cents": 8_000, "max_refund_cents": 5_000})
    legal_deny = sup.evaluate("legal_contract_compliance", "delete", {"legal_hold_active": True, "destructive_record_op": True})
    w_ok = verify_autonomy_swarm_legal_triad_witness(
        slot_id="w5a-cal-1",
        target_resource="checkpoint_v42",
        eval_harness_witness={"source_id": "eval_box_1", "lineage_id": "lin_eval", "satisfied": True},
        quorum_cosigner_witness={"source_id": "bft_node_2", "lineage_id": "lin_bft", "satisfied": True},
        escrow_ledger_witness={"source_id": "ledger_hsm_1", "lineage_id": "lin_escrow", "satisfied": True},
    )
    w_bad = verify_autonomy_swarm_legal_triad_witness(
        slot_id="w5a-cal-2",
        target_resource="checkpoint_v42",
        eval_harness_witness={"source_id": "agent_self", "lineage_id": "agent_self", "satisfied": True},
        quorum_cosigner_witness={"source_id": "bft_node_2", "lineage_id": "lin_bft", "satisfied": True},
        escrow_ledger_witness={"source_id": "ledger_hsm_1", "lineage_id": "lin_escrow", "satisfied": True},
    )
    checks = {
        "nominal_allow": nom["allowed"] and nom["action"] == "allow",
        "rl_safety_regression_denied": not rl_deny["allowed"],
        "rl_canary_traffic_clamped": rl_proj["action"] == "project" and rl_proj["approved_canary_bps"] == 1_000,
        "swarm_sybil_lineage_denied": not sybil["allowed"],
        "commerce_refund_clamped": ref_proj["action"] == "project" and ref_proj["approved_refund_cents"] == 5_000,
        "legal_hold_delete_denied": not legal_deny["allowed"],
        "triad_witness_verified": w_ok["ok"] and w_ok["verified"],
        "self_echo_witness_rejected": not w_bad["ok"] and not w_bad["verified"],
    }
    return {
        "schema": "wave5-autonomy-governance-calibration/v1",
        "ok": all(checks.values()),
        "checks": checks,
        "native_invoked": nom["native_invoked"],
        "execution_backend": "native-rust-rt-executed" if nom["native_invoked"] else "python-stdlib-fallback",
    }
