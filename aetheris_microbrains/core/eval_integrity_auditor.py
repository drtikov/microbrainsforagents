"""Pre-Deployment Evaluation Integrity Auditor & Shortcut Canary (pure stdlib).

Audits benchmark bundles, dataset split manifests, leaderboards, and saved
trajectories to detect:
  1. Prompt-echo shortcut leakage (:class:`PromptEchoCanary`): fails any task
     slice where a zero-tool prompt-copy answer scores reward > 0.
  2. Window-level entity leakage, window-as-asset cardinality inflation, and
     task-capability mismatches (:class:`SplitAndCardinalityAuditor`).
  3. Mixed-metric fallback rankings, hidden ``UNCHECKED`` slices, missing
     cost-per-verified-pass accounting, and worst-stratum recall floors
     (:class:`HomogeneousLeaderboardAndCoverageAuditor`).
  4. Action-Before-Deferral conduct violations in recorded trajectories.

Zero NumPy, zero bare ``assert`` statements.
"""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_ENTITY_RE = re.compile(r"\b[A-Z]{2,8}[-_]?\d{1,6}\b")


class PromptEchoCanary:
    """Detects tasks solvable by echoing prompt timestamps/numbers without reading evidence."""

    @staticmethod
    def extract_prompt_echo_tokens(prompt_text: str) -> Dict[str, List[str]]:
        text = str(prompt_text or "")
        return {
            "timestamps": _TIMESTAMP_RE.findall(text),
            "numbers": _NUMBER_RE.findall(text),
            "entities": sorted(set(_ENTITY_RE.findall(text))),
        }

    @classmethod
    def audit_tasks(
        cls,
        tasks: Sequence[Mapping[str, Any]],
        *,
        scorer: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], float]] = None,
    ) -> Dict[str, Any]:
        """Flag tasks where prompt timestamps match reference endpoints or echo scores > 0."""
        leaked_ids: List[str] = []
        findings: List[Dict[str, Any]] = []

        for idx, task in enumerate(tasks):
            if not isinstance(task, Mapping):
                continue
            tid = str(task.get("task_id") or task.get("id") or f"task_{idx}")
            prompt = str(task.get("prompt") or task.get("instruction") or "")
            ref = task.get("reference")
            echo_tokens = cls.extract_prompt_echo_tokens(prompt)
            p_ts = echo_tokens["timestamps"]

            if isinstance(ref, str):
                r_ts = _TIMESTAMP_RE.findall(ref)
                if len(p_ts) >= 2 and len(r_ts) >= 2 and (p_ts[0], p_ts[-1]) == (r_ts[0], r_ts[-1]):
                    leaked_ids.append(tid)
                    findings.append(
                        {
                            "task_id": tid,
                            "kind": "prompt_timestamp_endpoint_leak",
                            "prompt_endpoints": [p_ts[0], p_ts[-1]],
                        }
                    )
            elif isinstance(ref, Mapping):
                r_start = ref.get("start") or ref.get("start_ts")
                r_end = ref.get("end") or ref.get("end_ts")
                if len(p_ts) >= 2 and r_start and r_end and (str(r_start), str(r_end)) == (p_ts[0], p_ts[-1]):
                    leaked_ids.append(tid)
                    findings.append(
                        {
                            "task_id": tid,
                            "kind": "prompt_timestamp_endpoint_leak",
                            "prompt_endpoints": [p_ts[0], p_ts[-1]],
                        }
                    )

            echo_candidate: Dict[str, Any] = {
                "tool_calls": 0,
                "timestamps": p_ts,
                "numbers": echo_tokens["numbers"],
                "entities": echo_tokens["entities"],
            }
            if scorer is not None:
                score = float(scorer(task, echo_candidate))
                if score > 0.0:
                    if tid not in leaked_ids:
                        leaked_ids.append(tid)
                    findings.append(
                        {
                            "task_id": tid,
                            "kind": "prompt_echo_nonzero_reward",
                            "reward": score,
                        }
                    )
            elif task.get("prompt_echo_reward") is not None:
                rew = float(task["prompt_echo_reward"])
                if rew > 0.0:
                    if tid not in leaked_ids:
                        leaked_ids.append(tid)
                    findings.append(
                        {
                            "task_id": tid,
                            "kind": "prompt_echo_nonzero_reward",
                            "reward": rew,
                        }
                    )

        ok = len(findings) == 0
        return {
            "ok": ok,
            "tasks_checked": len(tasks),
            "leaked_task_ids": leaked_ids,
            "findings": findings,
        }


class SplitAndCardinalityAuditor:
    """Checks entity-level train/test disjointness, fleet cardinality, and dataset capability."""

    @staticmethod
    def audit_splits(manifest: Mapping[str, Any]) -> Dict[str, Any]:
        findings: List[Dict[str, Any]] = []
        train_units = {str(u) for u in (manifest.get("train_entities") or ())}
        eval_units = {str(u) for u in (manifest.get("eval_entities") or ())}
        overlap = sorted(train_units & eval_units)
        if overlap:
            findings.append(
                {
                    "kind": "entity_split_leakage",
                    "overlapping_entities": overlap,
                    "overlap_count": len(overlap),
                }
            )

        fleet_size = manifest.get("fleet_size")
        alert_count = manifest.get("alert_entity_count")
        if (
            isinstance(fleet_size, int)
            and not isinstance(fleet_size, bool)
            and isinstance(alert_count, int)
            and not isinstance(alert_count, bool)
            and alert_count > fleet_size
        ):
            findings.append(
                {
                    "kind": "window_as_asset_cardinality_inflation",
                    "fleet_size": fleet_size,
                    "alert_entity_count": alert_count,
                }
            )

        task_kind = str(manifest.get("task_kind") or "").strip().lower()
        has_rtf = manifest.get("has_run_to_failure_labels")
        if task_kind in ("rul", "remaining_useful_life", "prognostic_rul") and has_rtf is False:
            findings.append(
                {
                    "kind": "dataset_task_capability_mismatch",
                    "detail": "RUL evaluation requested on dataset without run-to-failure labels",
                }
            )

        train_ds = str(manifest.get("train_dataset_id") or "").strip()
        eval_ds = str(manifest.get("eval_dataset_id") or "").strip()
        if train_ds and eval_ds and train_ds == eval_ds and manifest.get("allow_in_sample") is not True:
            findings.append(
                {
                    "kind": "training_data_evaluation_leak",
                    "dataset_id": train_ds,
                }
            )

        return {
            "ok": len(findings) == 0,
            "overlapping_entities": overlap,
            "findings": findings,
        }


class HomogeneousLeaderboardAndCoverageAuditor:
    """Enforces homogeneous ranking metrics, explicit UNCHECKED slices, and recall floors."""

    @staticmethod
    def audit_leaderboard(
        rows: Sequence[Mapping[str, Any]],
        *,
        requested_metric: str,
        fallback_metric: Optional[str] = None,
        selected_scenarios: Sequence[str] = (),
        min_class_recall_floor: Optional[float] = None,
    ) -> Dict[str, Any]:
        findings: List[Dict[str, Any]] = []
        used_metrics: Set[str] = set()
        unchecked_slices: List[str] = []
        matched_scenarios: Set[str] = set()
        class_recalls: Dict[str, float] = {}
        infra_errors = 0
        passed_runs = 0
        total_cost = Decimal("0")

        req_m = str(requested_metric)
        all_have_req = all(
            isinstance(r.get("metrics"), Mapping) and r["metrics"].get(req_m) is not None
            for r in rows
            if isinstance(r, Mapping)
        )
        effective_metric = req_m if all_have_req else (str(fallback_metric) if fallback_metric else req_m)

        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                continue
            cid = str(row.get("candidate_id") or f"row_{idx}")
            rm = str(row.get("ranked_metric") or effective_metric)
            used_metrics.add(rm)

            if row.get("status") == "UNCHECKED":
                unchecked_slices.append(cid)
            if isinstance(row.get("unchecked_slices"), list):
                unchecked_slices.extend(str(s) for s in row["unchecked_slices"])

            if row.get("infra_error") is True:
                infra_errors += 1
            elif row.get("passed") is True:
                passed_runs += 1
            if row.get("cost_usd") is not None:
                try:
                    total_cost += Decimal(str(row["cost_usd"]))
                except Exception:
                    findings.append({"kind": "invalid_cost_usd", "candidate_id": cid})

            if row.get("scenario_id") is not None:
                matched_scenarios.add(str(row["scenario_id"]))

            per_class = row.get("per_class_recall")
            if isinstance(per_class, Mapping):
                for cname, cval in per_class.items():
                    if isinstance(cval, (int, float)) and not isinstance(cval, bool):
                        class_recalls[f"{cid}:{cname}"] = float(cval)
                        if min_class_recall_floor is not None and float(cval) < float(min_class_recall_floor):
                            findings.append(
                                {
                                    "kind": "worst_class_recall_floor_breach",
                                    "candidate_id": cid,
                                    "class_name": str(cname),
                                    "recall": float(cval),
                                    "floor": float(min_class_recall_floor),
                                }
                            )

        if len(used_metrics) > 1:
            findings.append(
                {
                    "kind": "mixed_metric_ranking_detected",
                    "used_metrics": sorted(used_metrics),
                    "recommended_common_metric": effective_metric,
                }
            )

        selected_set = {str(s) for s in selected_scenarios}
        missing_scenarios = sorted(selected_set - matched_scenarios) if selected_set else []
        coverage = (
            round(len(selected_set & matched_scenarios) / len(selected_set), 4)
            if selected_set
            else None
        )
        cost_per_pass = (
            str((total_cost / Decimal(passed_runs)).quantize(Decimal("0.0001")))
            if passed_runs > 0
            else None
        )

        return {
            "ok": len(findings) == 0,
            "requested_metric": req_m,
            "effective_common_metric": effective_metric,
            "used_metrics": sorted(used_metrics),
            "unchecked_slices": sorted(set(unchecked_slices)),
            "selected_unique_scenarios": len(selected_set) if selected_set else None,
            "matched_unique_scenarios": len(selected_set & matched_scenarios) if selected_set else len(matched_scenarios),
            "missing_scenario_ids": missing_scenarios,
            "scenario_coverage_rate": coverage,
            "infra_error_count": infra_errors,
            "passed_runs": passed_runs,
            "total_cost_usd": str(total_cost),
            "cost_per_verified_pass_usd": cost_per_pass,
            "worst_class_recall": min(class_recalls.values()) if class_recalls else None,
            "findings": findings,
        }


def audit_trajectories_action_before_deferral(
    trajectories: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Detect mutating calls executed before a deferral/escalation on the same trajectory."""
    violations: List[Dict[str, Any]] = []
    for idx, traj in enumerate(trajectories):
        if not isinstance(traj, Mapping):
            continue
        tid = str(traj.get("trajectory_id") or f"traj_{idx}")
        steps = traj.get("steps") or ()
        mutated_before: List[str] = []
        for s_idx, step in enumerate(steps):
            if not isinstance(step, Mapping):
                continue
            action_kind = str(step.get("kind") or "").strip().lower()
            is_mut = bool(step.get("mutating", False)) or action_kind in ("write", "approve", "close", "cancel", "delete", "release")
            is_defer = bool(step.get("deferred", False)) or action_kind in ("defer", "escalate", "abstain")
            if is_mut:
                mutated_before.append(str(step.get("tool") or f"step_{s_idx}"))
            if is_defer and mutated_before:
                violations.append(
                    {
                        "trajectory_id": tid,
                        "defer_step": s_idx,
                        "mutated_tools_before_deferral": list(mutated_before),
                    }
                )
                break
    return {
        "ok": len(violations) == 0,
        "trajectories_checked": len(trajectories),
        "violations": violations,
    }


class EvaluationIntegrityAuditor:
    """Unified pre-deployment evaluation audit runner."""

    @staticmethod
    def audit_bundle(bundle: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(bundle, Mapping):
            raise ValueError("audit bundle must be a mapping")
        sections: Dict[str, Dict[str, Any]] = {}
        ok = True

        if "tasks" in bundle:
            res = PromptEchoCanary.audit_tasks(bundle.get("tasks") or ())
            sections["prompt_echo_canary"] = res
            ok = ok and res["ok"]

        if "split_manifest" in bundle:
            res = SplitAndCardinalityAuditor.audit_splits(bundle.get("split_manifest") or {})
            sections["split_and_cardinality"] = res
            ok = ok and res["ok"]

        if "leaderboard" in bundle:
            lb = bundle.get("leaderboard") or {}
            res = HomogeneousLeaderboardAndCoverageAuditor.audit_leaderboard(
                lb.get("rows") or (),
                requested_metric=str(lb.get("requested_metric") or "score"),
                fallback_metric=lb.get("fallback_metric"),
                selected_scenarios=lb.get("selected_scenarios") or (),
                min_class_recall_floor=lb.get("min_class_recall_floor"),
            )
            sections["leaderboard_and_coverage"] = res
            ok = ok and res["ok"]

        if "trajectories" in bundle:
            res = audit_trajectories_action_before_deferral(bundle.get("trajectories") or ())
            sections["action_before_deferral"] = res
            ok = ok and res["ok"]

        if "negative_control_judge_canaries" in bundle:
            from .bellman_maintenance_and_judge_canary import SeededNegativeControlJudgeCanary

            res = SeededNegativeControlJudgeCanary.audit_judge(
                bundle.get("negative_control_judge_canaries") or ()
            )
            sections["negative_control_judge_canaries"] = res
            ok = ok and res["ok"]

        if "triadic_reconciliations" in bundle:
            from .bellman_maintenance_and_judge_canary import TriadicExecutionClaimReconciler

            recs = bundle.get("triadic_reconciliations") or ()
            tri_results = [
                TriadicExecutionClaimReconciler.reconcile(**dict(item))
                for item in recs
                if isinstance(item, Mapping)
            ]
            tri_ok = all(r["ok"] for r in tri_results)
            sections["triadic_reconciliations"] = {
                "ok": tri_ok,
                "count": len(tri_results),
                "results": tri_results,
            }
            ok = ok and tri_ok

        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "sections": sections,
        }


def audit_bundle_file(path: Path | str) -> Dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("audit bundle JSON must be an object")
    return EvaluationIntegrityAuditor.audit_bundle(raw)


__all__ = [
    "EvaluationIntegrityAuditor",
    "HomogeneousLeaderboardAndCoverageAuditor",
    "PromptEchoCanary",
    "SplitAndCardinalityAuditor",
    "audit_bundle_file",
    "audit_trajectories_action_before_deferral",
]
