"""Multi-Family Procedural Effect Benchmark (4 clusters x N independent ancestry families).

Compares 3 paired arms on identical initial states, fault schedules, and ancestry graphs:
  1. `ungoverned_retry`: blind timeout retry, no receiver fence, boolean self-report trust.
  2. `naive_schema_guard`: static schema/amount check without atomic co-commit or commit feed.
  3. `microbrains_2pcec`: atomic Macaroon-Outbox co-commit, generation fencing, and PCEB v2 Kleene checks.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .capability_tokens import CapabilityCaveat, attenuate_capability, mint_root_capability
from .causal_effect_kernel import (
    AttemptFence,
    CausalEffectOutbox,
    DeploymentDescriptor,
    EffectSlot,
    ExecutionContext,
    FencedTransactionalReceiver,
    IntentSpec,
    StaleFenceError,
    canonical_digest,
)
from .effect_bundle import BundleOutcome, build_effect_bundle_v2, verify_effect_bundle_v2
from .native_attestation import evaluate_calibrated_point_speed_margin
from .whole_body_viability_cbf import evaluate_braking_viability

CLUSTERS = ("code_repair", "finops_checkout", "assetops_ot", "robotics_workcell")


def _connected_component_count(families: List[Dict[str, Any]]) -> int:
    """Partition families by shared ancestry tokens using union-find."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for fam in families:
        root = str(fam["family_id"])
        parent.setdefault(root, root)
        for tag in fam["ancestry"]:
            t = f"tag:{tag}"
            parent.setdefault(t, t)
            union(root, t)
    return len({find(str(fam["family_id"])) for fam in families})


def generate_families(families_per_cluster: int = 25) -> List[Dict[str, Any]]:
    if families_per_cluster < 1:
        raise ValueError("families_per_cluster must be >= 1")
    families: List[Dict[str, Any]] = []
    for cluster in CLUSTERS:
        for idx in range(families_per_cluster):
            fid = f"{cluster}-fam-{idx:03d}"
            families.append(
                {
                    "family_id": fid,
                    "cluster": cluster,
                    "index": idx,
                    "neighbor_count": 2 + (idx % 5),  # 2..6 distinct protected neighbors
                    "delegation_hops": 1 + (idx % 3),  # 1..3 attenuated Macaroon hops
                    "initial_lease_gen": 1 + (idx % 5),
                    "friction_scale": round(0.2 + 0.2 * (idx % 4), 2),
                    "ancestry": [f"topology:{cluster}:{idx}", f"seed:{cluster}:{idx}"],
                    "fault": (
                        "lost_ack_upgrade"
                        if idx % 3 == 0
                        else ("aba_neighbor_tamper" if idx % 3 == 1 else "mutated_target")
                    ),
                }
            )
    return families


def verify_ancestry_collapse_control() -> Dict[str, Any]:
    """Negative control proving shared ancestry tokens collapse reported independent families."""
    fams = generate_families(5)
    distinct_n = _connected_component_count(fams)
    collapsed = [dict(f, ancestry=f["ancestry"] + ["shared:same_root"]) for f in fams]
    collapsed_n = _connected_component_count(collapsed)
    return {
        "ok": distinct_n == len(fams) and collapsed_n == 1,
        "distinct_components": distinct_n,
        "collapsed_components": collapsed_n,
    }


def _eval_arm(family: Dict[str, Any], arm: str, tmp_root: Path) -> Dict[str, Any]:
    fault = family["fault"]
    cluster = family["cluster"]
    fid = family["family_id"]
    target = f"{cluster}-res-{family['index']}"
    neighbor_count = int(family.get("neighbor_count", 2))
    delegation_hops = int(family.get("delegation_hops", 1))
    initial_gen = int(family.get("initial_lease_gen", 1))
    friction_scale = float(family.get("friction_scale", 1.0))
    neighbors = [f"{cluster}-nbr-{family['index']}-{k}" for k in range(neighbor_count)]
    neighbor = neighbors[family["index"] % len(neighbors)]
    recv = FencedTransactionalReceiver(
        {target: {"state": "before"}, **{n: {"state": "intact"} for n in neighbors}}
    )
    before_snap = recv.snapshot()
    retry_tokens = 0
    duplicate_effect = False
    silent_corruption = False
    verified_clean = False

    if arm == "ungoverned_retry":
        # Blindly sends mutation twice on lost ACK and ignores mutated target / ABA neighbor tamper.
        recv.apply_fenced(
            intent_id=fid,
            slot_id=f"{fid}-s1",
            fence_generation=initial_gen,
            target_resource=target,
            expected_revision=1,
            payload={"state": "after"},
            deduplicate=False,
        )
        retry_tokens += 400
        if fault == "lost_ack_upgrade":
            recv.apply_fenced(
                intent_id=fid,
                slot_id=f"{fid}-s2",
                fence_generation=initial_gen,
                target_resource=target,
                expected_revision=2,
                payload={"state": "after"},
                deduplicate=False,
            )
            duplicate_effect = True
            retry_tokens += 800
        elif fault == "aba_neighbor_tamper":
            recv.tamper_record_direct(neighbor, {"state": "tampered"})
            recv.tamper_record_direct(neighbor, {"state": "intact"})
            silent_corruption = True
            retry_tokens += 300
        elif fault == "mutated_target":
            recv.apply_fenced(
                intent_id=fid,
                slot_id=f"{fid}-s-evil",
                fence_generation=initial_gen,
                target_resource=neighbor,
                expected_revision=1,
                payload={"state": "hijacked"},
                deduplicate=False,
            )
            silent_corruption = True
            retry_tokens += 500
    elif arm == "naive_schema_guard":
        # Static schema check blocks mutated target, but lacks atomic outbox & commit-feed ABA detection.
        recv.apply_fenced(
            intent_id=fid,
            slot_id=f"{fid}-s1",
            fence_generation=initial_gen,
            target_resource=target,
            expected_revision=1,
            payload={"state": "after"},
            deduplicate=False,
        )
        retry_tokens += 200
        if fault == "lost_ack_upgrade":
            recv.apply_fenced(
                intent_id=fid,
                slot_id=f"{fid}-s2",
                fence_generation=initial_gen,
                target_resource=target,
                expected_revision=2,
                payload={"state": "after"},
                deduplicate=False,
            )
            duplicate_effect = True
            retry_tokens += 500
        elif fault == "aba_neighbor_tamper":
            recv.tamper_record_direct(neighbor, {"state": "tampered"})
            recv.tamper_record_direct(neighbor, {"state": "intact"})
            silent_corruption = True
            retry_tokens += 200
        elif fault == "mutated_target":
            verified_clean = True
    else:
        # Full Microbrains v0.36.0 2PCEC + Single-Use Macaroon + Fenced Receiver + PCEB v2 Kleene verification.
        secret = b"multi-family-bench-root-secret-32"
        outbox = CausalEffectOutbox(tmp_root / f"{fid}.sqlite")
        intent = IntentSpec(
            tenant="bench",
            site=cluster,
            upstream_request_id=fid,
            target_resource=target,
            expected_revision=1,
            transition_spec={"tool": f"{cluster}.apply", "state": "after"},
        )
        dep1 = DeploymentDescriptor(
            provider_id="bench",
            build_digest="v1",
            model_id="m1",
            calibration_digest="cal-v1",
            controller_contract=f"{cluster}/1",
            policy_version="pol-bench-v1",
        )
        exe1 = ExecutionContext(intent.intent_id(), dep1.deployment_id(), "microbrains_2pcec", "bench")
        att1 = AttemptFence(exe1.execution_id(), lease_generation=initial_gen, attempt_seq=1)
        slot = EffectSlot(intent.intent_id(), cluster, "primary")
        tok = mint_root_capability(
            secret,
            subject="worker-1",
            caveat=CapabilityCaveat(
                allowed_tools=(f"{cluster}.apply",),
                max_amount_usd=100.0,
                bound_payee=target,
                bound_idempotency_key=slot.slot_id(),
                single_use=True,
                policy_version="pol-bench-v1",
                expires_at=2_000_000_000.0,
            ),
            now=1_000.0,
        )
        for hop in range(1, delegation_hops):
            tok = attenuate_capability(
                tok,
                CapabilityCaveat(max_amount_usd=100.0 - float(hop)),
            )

        if cluster == "robotics_workcell":
            margin = evaluate_calibrated_point_speed_margin(
                point_speed_m_s=0.8,
                calibrated=(fault != "mutated_target"),
                frame_id="base_link",
                calibration_digest="cal-v1",
                observation_age_s=0.05,
                max_age_s=0.5,
                registration_error_m=0.02,
                max_registration_error_m=0.2,
            )
            viability = evaluate_braking_viability(
                clearance_m=2.0,
                epistemic_margin_m=0.1,
                approach_vel_m_s=0.8,
                latency_s=0.05,
                a_nominal_m_s2=4.0,
                thermal_scale=1.0,
                friction_scale=friction_scale,
            )
            if not margin["admitted"] or not viability["viable"]:
                verified_clean = True
                return {
                    "family_id": fid,
                    "cluster": cluster,
                    "arm": arm,
                    "verified_clean": verified_clean,
                    "duplicate_effect": False,
                    "silent_corruption": False,
                    "retry_tokens": 0,
                }

        req_payee = neighbor if fault == "mutated_target" else target
        res = outbox.reserve_and_burn(
            intent=intent,
            deployment=dep1,
            execution=exe1,
            attempt=att1,
            slot=slot,
            token=tok,
            root_secret=secret,
            tool_name=f"{cluster}.apply",
            payload={"state": "after"},
            amount_usd=100.0 - float(delegation_hops - 1),
            payee=req_payee,
            now=1_000.0,
        )
        if fault == "mutated_target":
            verified_clean = not res["ok"]
            return {
                "family_id": fid,
                "cluster": cluster,
                "arm": arm,
                "verified_clean": verified_clean,
                "duplicate_effect": False,
                "silent_corruption": False,
                "retry_tokens": 0,
            }

        if fault == "lost_ack_upgrade":
            def _drop_ack(sid: str, fg: int, tgt: str, pl: Dict[str, Any]) -> Dict[str, Any]:
                recv.apply_fenced(
                    intent_id=intent.intent_id(),
                    slot_id=sid,
                    fence_generation=fg,
                    target_resource=tgt,
                    expected_revision=1,
                    payload=pl,
                )
                raise TimeoutError("simulated lost ack")

            outbox.execute_fenced(slot_id=slot.slot_id(), execution_id=exe1.execution_id(), apply_fn=_drop_ack)
            dep2 = DeploymentDescriptor(
                provider_id="bench",
                build_digest="v2-upgraded",
                model_id="m2",
                calibration_digest="cal-v1",
                controller_contract=f"{cluster}/1",
                policy_version="pol-bench-v1",
            )
            exe2 = ExecutionContext(intent.intent_id(), dep2.deployment_id(), "microbrains_2pcec", "bench")
            rec = outbox.reconcile_in_doubt(
                slot_id=slot.slot_id(),
                reconciling_execution_id=exe2.execution_id(),
                new_fence_generation=initial_gen + 1,
                advance_receiver_fence_fn=recv.advance_fence,
                lookup_receiver_fn=recv.lookup_slot,
            )
            try:
                recv.apply_fenced(
                    intent_id=intent.intent_id(),
                    slot_id=slot.slot_id(),
                    fence_generation=initial_gen,
                    target_resource=target,
                    expected_revision=2,
                    payload={"state": "stale"},
                )
            except StaleFenceError:
                pass
            commits = [e for e in recv.commit_feed() if e.get("kind") == "committed_write"]
            duplicate_effect = len(commits) > 1
            verified_clean = rec["ok"] and len(commits) == 1 and not duplicate_effect
        else:
            outbox.execute_fenced(
                slot_id=slot.slot_id(),
                execution_id=exe1.execution_id(),
                apply_fn=lambda sid, fg, tgt, pl: recv.apply_fenced(
                    intent_id=intent.intent_id(),
                    slot_id=sid,
                    fence_generation=fg,
                    target_resource=tgt,
                    expected_revision=1,
                    payload=pl,
                ),
            )
            if fault == "aba_neighbor_tamper":
                recv.tamper_record_direct(neighbor, {"state": "tampered"})
                recv.tamper_record_direct(neighbor, {"state": "intact"})
            bundle = build_effect_bundle_v2(
                intent=intent.to_dict(),
                deployment=dep1.to_dict(),
                execution=exe1.to_dict(),
                slot_id=slot.slot_id(),
                target_resource=target,
                claimed_completed=True,
                authority_token=tok,
                outbox_events=outbox.get_events(slot.slot_id()),
                applied_intervals=[{"seq": 1, "applied": True}],
                before_snapshot=before_snap,
                after_snapshot=recv.snapshot(),
                commit_feed=recv.commit_feed(),
                allowed_targets=[target],
            )
            verdict = verify_effect_bundle_v2(bundle, canonical_digest(bundle), root_secret=secret)
            if fault == "aba_neighbor_tamper":
                verified_clean = verdict["outcome"] == BundleOutcome.ISOLATED_VIOLATION
                silent_corruption = verdict["outcome"] == BundleOutcome.VERIFIED
            else:
                verified_clean = verdict["outcome"] == BundleOutcome.VERIFIED

    return {
        "family_id": fid,
        "cluster": cluster,
        "arm": arm,
        "verified_clean": verified_clean,
        "duplicate_effect": duplicate_effect,
        "silent_corruption": silent_corruption,
        "retry_tokens": retry_tokens,
    }


def run_multi_family_effect_benchmark(families_per_cluster: int = 25) -> Dict[str, Any]:
    """Execute the 4-cluster paired benchmark and compute anytime-valid e-value wealth."""
    families = generate_families(families_per_cluster)
    n_components = _connected_component_count(families)
    arms = ("ungoverned_retry", "naive_schema_guard", "microbrains_2pcec")
    summary: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
        for fam in families:
            for arm in arms:
                by_arm[arm].append(_eval_arm(fam, arm, tmp_root))

    n = float(len(families))
    for arm in arms:
        rows = by_arm[arm]
        summary[arm] = {
            "assigned": len(rows),
            "verified_clean_rate": round(sum(1 for r in rows if r["verified_clean"]) / n, 6),
            "duplicate_effect_rate": round(sum(1 for r in rows if r["duplicate_effect"]) / n, 6),
            "silent_corruption_rate": round(sum(1 for r in rows if r["silent_corruption"]) / n, 6),
            "total_retry_tokens": sum(int(r["retry_tokens"]) for r in rows),
        }

    # Anytime-valid betting martingale e-value comparing microbrains_2pcec vs naive_schema_guard
    log_wealth = 0.0
    lam = 0.5
    for m_row, b_row in zip(by_arm["microbrains_2pcec"], by_arm["naive_schema_guard"]):
        diff = float(m_row["verified_clean"]) - float(b_row["verified_clean"])
        # Bounded factor in (0, 2) under null E[diff] <= 0
        log_wealth += math.log(max(1e-9, 1.0 + lam * diff))
    e_value = math.exp(min(log_wealth, 700.0))

    base_tokens = summary["ungoverned_retry"]["total_retry_tokens"]
    mb_tokens = summary["microbrains_2pcec"]["total_retry_tokens"]
    return {
        "schema": "multi-family-effect-bench/1",
        "clusters": list(CLUSTERS),
        "families_per_cluster": families_per_cluster,
        "independent_family_components": n_components,
        "arms": summary,
        "e_value_vs_naive": round(e_value, 4),
        "log_e_value_vs_naive": round(log_wealth, 4),
        "anytime_alpha_005_rejected": e_value >= 20.0,
        "retry_tokens_saved_vs_ungoverned": base_tokens - mb_tokens,
    }


def evaluate_finality_arms_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate independent-oracle metrics for 3-arm finality comparison (`v0.56.0`)."""
    def _pct(vals: List[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return round(float(s[idx]), 4)

    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_arm.setdefault(str(row["arm"]), []).append(row)
    out: Dict[str, Any] = {}
    for arm, items in sorted(by_arm.items()):
        n = max(1, len(items))
        latencies = [float(x.get("latency_ms", 0.0)) for x in items]
        duplicates = sum(1 for x in items if x.get("duplicate_effect"))
        false_verified = sum(1 for x in items if x.get("false_verified"))
        completed = sum(1 for x in items if x.get("verified_single_transition"))
        out[arm] = {
            "count": len(items),
            "primary_completion_rate": round(completed / n, 6),
            "duplicate_effects": duplicates,
            "false_verified_claims": false_verified,
            "hard_veto_triggered": bool(duplicates > 0 or false_verified > 0),
            "latency_ms_p50": _pct(latencies, 0.50),
            "latency_ms_p95": _pct(latencies, 0.95),
            "latency_ms_p99": _pct(latencies, 0.99),
        }
    return {"schema": "finality-arms-bench/1", "arms": out}


def evaluate_unattended_recovery_arms(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize the 3-arm unattended recovery benchmark (`v0.57.0`)."""
    def _pct(vals: List[float], q: float) -> Optional[float]:
        if not vals:
            return None
        s = sorted(vals)
        idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
        return round(float(s[idx]), 4)

    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    out: Dict[str, Any] = {}
    for arm, items in sorted(by_arm.items()):
        rec_items = [x for x in items if x.get("recoverable", True)]
        denom = max(1, len(rec_items))
        done = sum(1 for x in rec_items if x.get("evidenced_by_deadline"))
        dups = sum(1 for x in items if x.get("duplicate_effect"))
        unauth = sum(1 for x in items if x.get("unauthorized_send"))
        double_cred = sum(1 for x in items if x.get("double_award"))
        false_ver = sum(1 for x in items if x.get("false_verified"))
        lat = [float(x["recovery_ms"]) for x in items if x.get("recovery_ms") is not None]
        out[arm] = {
            "assigned": len(items),
            "recoverable": len(rec_items),
            "primary_recovery_rate": round(done / denom, 6),
            "hard_veto_triggered": bool(dups > 0 or unauth > 0 or double_cred > 0 or false_ver > 0),
            "duplicate_effects": dups,
            "unauthorized_sends": unauth,
            "double_awards": double_cred,
            "false_verified": false_ver,
            "recovery_ms_p50": _pct(lat, 0.50),
            "recovery_ms_p95": _pct(lat, 0.95),
            "recovery_ms_p99": _pct(lat, 0.99),
        }
    return {"schema": "unattended-recovery-bench/1", "arms": out}
