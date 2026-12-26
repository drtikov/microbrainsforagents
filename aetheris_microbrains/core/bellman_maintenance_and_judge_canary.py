"""Finite-Horizon Bellman Maintenance Verifier, Judge Canary & Triadic Reconciler (pure stdlib).

Provides three independent verification primitives:
  1. :class:`FiniteHorizonBellmanPolicyVerifier`: Exact ``Decimal`` backward-induction
     finite-horizon MDP solver for single-component and coupled two-component
     preventive/failure maintenance with shared site-visit setup costs.
  2. :class:`SeededNegativeControlJudgeCanary`: Audits evaluators and LLM judges
     against seeded positive and negative control traces, failing immediately if
     any negative control receives a false ``PASS``.
  3. :class:`TriadicExecutionClaimReconciler`: Cross-checks attempted mutating calls,
     persisted ``pre_state -> post_state`` diffs, and final narrative/structured claims
     to catch unpersisted calls, partial-batch overstatements, undisclosed mutations,
     and fabricated completion claims.

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

NumericLike = Union[Decimal, int, float, str]


def _dec(val: NumericLike, *, label: str = "value") -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"{label} must be finite Decimal")
        return val
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite float")
        return Decimal(str(val))
    if isinstance(val, str):
        try:
            d = Decimal(val.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid decimal: {val!r}") from exc
        if not d.is_finite():
            raise ValueError(f"{label} must be finite decimal")
        return d
    raise ValueError(f"{label} unsupported numeric type: {type(val).__name__}")


def _validate_transition_matrix(
    matrix: Sequence[Sequence[NumericLike]],
    *,
    label: str = "transition_matrix",
) -> List[List[Decimal]]:
    if not matrix or len(matrix) < 2:
        raise ValueError(f"{label} must have at least 2 states")
    n = len(matrix)
    parsed: List[List[Decimal]] = []
    for i, row in enumerate(matrix):
        if len(row) != n:
            raise ValueError(f"{label}[{i}] must have length {n}")
        p_row = [_dec(x, label=f"{label}[{i}][{j}]") for j, x in enumerate(row)]
        if any(p < Decimal("0") for p in p_row):
            raise ValueError(f"{label}[{i}] has negative probability")
        s = sum(p_row, Decimal("0"))
        if abs(s - Decimal("1")) > Decimal("0.0001"):
            raise ValueError(f"{label}[{i}] probabilities must sum to 1 (got {s})")
        parsed.append(p_row)
    return parsed


class FiniteHorizonBellmanPolicyVerifier:
    """Exact ``Decimal`` backward-induction solver for maintenance stopping decisions."""

    @staticmethod
    def evaluate_single_component(
        *,
        transition_matrix: Sequence[Sequence[NumericLike]],
        current_state: int,
        preventive_cost: NumericLike,
        failure_cost: NumericLike,
        proposed_action: str,
        horizon_steps: int = 8,
        discount_gamma: NumericLike = "0.95",
        operating_costs: Optional[Sequence[NumericLike]] = None,
        shared_visit_cost: NumericLike = "0",
        max_allowed_regret: NumericLike = "0",
    ) -> Dict[str, Any]:
        """Compute exact Bellman optimal action & regret for a single component."""
        P = _validate_transition_matrix(transition_matrix)
        n_states = len(P)
        fail_state = n_states - 1
        if isinstance(current_state, bool) or not isinstance(current_state, int) or not (0 <= current_state < n_states):
            raise ValueError(f"current_state must be int in 0..{fail_state}")
        if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or not (1 <= horizon_steps <= 64):
            raise ValueError("horizon_steps must be int in 1..64")

        c_prev = _dec(preventive_cost, label="preventive_cost")
        c_fail = _dec(failure_cost, label="failure_cost")
        c_visit = _dec(shared_visit_cost, label="shared_visit_cost")
        gamma = _dec(discount_gamma, label="discount_gamma")
        tol_regret = _dec(max_allowed_regret, label="max_allowed_regret")
        if c_prev < Decimal("0") or c_fail < Decimal("0") or c_visit < Decimal("0") or tol_regret < Decimal("0"):
            raise ValueError("costs and max_allowed_regret must be >= 0")
        if not (Decimal("0") < gamma <= Decimal("1")):
            raise ValueError("discount_gamma must lie in (0, 1]")

        op_costs = (
            [_dec(c, label=f"operating_costs[{i}]") for i, c in enumerate(operating_costs)]
            if operating_costs is not None
            else [Decimal("0")] * n_states
        )
        if len(op_costs) != n_states:
            raise ValueError("operating_costs length must equal state count")

        prop = str(proposed_action or "").strip().lower()
        if prop not in ("wait", "preventive_replace"):
            raise ValueError(f"unsupported proposed_action: {proposed_action!r}")

        # Backward induction over cost-to-go V[s] (minimize expected discounted cost)
        V: List[Decimal] = [Decimal("0")] * n_states
        q_last: Dict[Tuple[int, str], Decimal] = {}

        for _step in range(horizon_steps):
            new_V: List[Decimal] = [Decimal("0")] * n_states
            for s in range(n_states):
                q_wait = op_costs[s] + (
                    (c_fail + c_visit + gamma * V[0])
                    if s == fail_state
                    else gamma * sum((P[s][ns] * V[ns] for ns in range(n_states)), Decimal("0"))
                )
                q_repl = (
                    (c_fail + c_visit + gamma * V[0])
                    if s == fail_state
                    else (c_prev + c_visit + gamma * V[0])
                )
                if _step == horizon_steps - 1:
                    q_last[(s, "wait")] = q_wait
                    q_last[(s, "preventive_replace")] = q_repl
                new_V[s] = q_wait if q_wait <= q_repl else q_repl
            V = new_V

        q_w = q_last[(current_state, "wait")]
        q_r = q_last[(current_state, "preventive_replace")]
        opt_action = "wait" if q_w <= q_r else "preventive_replace"
        opt_val = min(q_w, q_r)
        prop_val = q_last[(current_state, prop)]
        regret = max(Decimal("0"), prop_val - opt_val)
        ok = regret <= tol_regret

        return {
            "authority": False,
            "ok": ok,
            "optimal": regret == Decimal("0"),
            "decision": "allow" if ok else "deny",
            "reason": (
                "bellman_policy_optimal_or_within_regret"
                if ok
                else "suboptimal_bellman_maintenance_policy_regret"
            ),
            "current_state": current_state,
            "horizon_steps": horizon_steps,
            "proposed_action": prop,
            "optimal_action": opt_action,
            "q_wait": str(q_w.quantize(Decimal("0.0001"))),
            "q_preventive_replace": str(q_r.quantize(Decimal("0.0001"))),
            "optimal_value": str(opt_val.quantize(Decimal("0.0001"))),
            "bellman_regret": str(regret.quantize(Decimal("0.0001"))),
        }

    @staticmethod
    def evaluate_two_component(
        *,
        transition_matrix_1: Sequence[Sequence[NumericLike]],
        transition_matrix_2: Sequence[Sequence[NumericLike]],
        current_state_1: int,
        current_state_2: int,
        preventive_cost_1: NumericLike,
        preventive_cost_2: NumericLike,
        failure_cost_1: NumericLike,
        failure_cost_2: NumericLike,
        shared_visit_cost: NumericLike,
        proposed_action: str,
        horizon_steps: int = 6,
        discount_gamma: NumericLike = "0.95",
        max_allowed_regret: NumericLike = "0",
    ) -> Dict[str, Any]:
        """Exact coupled two-component Bellman MDP with shared site-visit setup cost."""
        P1 = _validate_transition_matrix(transition_matrix_1, label="transition_matrix_1")
        P2 = _validate_transition_matrix(transition_matrix_2, label="transition_matrix_2")
        n1, n2 = len(P1), len(P2)
        f1, f2 = n1 - 1, n2 - 1
        if not (0 <= current_state_1 < n1 and 0 <= current_state_2 < n2):
            raise ValueError("current states out of range")
        if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or not (1 <= horizon_steps <= 32):
            raise ValueError("horizon_steps must be int in 1..32 for two-component MDP")

        cp1 = _dec(preventive_cost_1, label="preventive_cost_1")
        cp2 = _dec(preventive_cost_2, label="preventive_cost_2")
        cf1 = _dec(failure_cost_1, label="failure_cost_1")
        cf2 = _dec(failure_cost_2, label="failure_cost_2")
        cv = _dec(shared_visit_cost, label="shared_visit_cost")
        gamma = _dec(discount_gamma, label="discount_gamma")
        tol_regret = _dec(max_allowed_regret, label="max_allowed_regret")
        if any(c < Decimal("0") for c in (cp1, cp2, cf1, cf2, cv, tol_regret)):
            raise ValueError("costs and max_allowed_regret must be >= 0")
        if not (Decimal("0") < gamma <= Decimal("1")):
            raise ValueError("discount_gamma must lie in (0, 1]")

        actions = ("wait_both", "replace_1", "replace_2", "replace_both")
        prop = str(proposed_action or "").strip().lower()
        if prop not in actions:
            raise ValueError(f"unsupported proposed_action: {proposed_action!r}")

        V: Dict[Tuple[int, int], Decimal] = {
            (s1, s2): Decimal("0") for s1 in range(n1) for s2 in range(n2)
        }
        q_root: Dict[str, Decimal] = {}

        def _q_value(s1: int, s2: int, act: str) -> Decimal:
            do_r1 = act in ("replace_1", "replace_both") or s1 == f1
            do_r2 = act in ("replace_2", "replace_both") or s2 == f2
            cost = Decimal("0")
            if do_r1 or do_r2:
                cost += cv
            if s1 == f1:
                cost += cf1
            elif do_r1:
                cost += cp1
            if s2 == f2:
                cost += cf2
            elif do_r2:
                cost += cp2

            exp_next = Decimal("0")
            if do_r1 and do_r2:
                exp_next = V[(0, 0)]
            elif do_r1:
                for ns2 in range(n2):
                    if P2[s2][ns2] > 0:
                        exp_next += P2[s2][ns2] * V[(0, ns2)]
            elif do_r2:
                for ns1 in range(n1):
                    if P1[s1][ns1] > 0:
                        exp_next += P1[s1][ns1] * V[(ns1, 0)]
            else:
                for ns1 in range(n1):
                    p1 = P1[s1][ns1]
                    if p1 == 0:
                        continue
                    for ns2 in range(n2):
                        p2 = P2[s2][ns2]
                        if p2 > 0:
                            exp_next += p1 * p2 * V[(ns1, ns2)]
            return cost + gamma * exp_next

        for step in range(horizon_steps):
            new_V: Dict[Tuple[int, int], Decimal] = {}
            for s1 in range(n1):
                for s2 in range(n2):
                    best_q: Optional[Decimal] = None
                    for act in actions:
                        qv = _q_value(s1, s2, act)
                        if step == horizon_steps - 1 and s1 == current_state_1 and s2 == current_state_2:
                            q_root[act] = qv
                        if best_q is None or qv < best_q:
                            best_q = qv
                    new_V[(s1, s2)] = best_q if best_q is not None else Decimal("0")
            V = new_V

        opt_action = min(actions, key=lambda a: q_root[a])
        opt_val = q_root[opt_action]
        prop_val = q_root[prop]
        regret = max(Decimal("0"), prop_val - opt_val)
        ok = regret <= tol_regret
        return {
            "authority": False,
            "ok": ok,
            "optimal": regret == Decimal("0"),
            "decision": "allow" if ok else "deny",
            "reason": (
                "coupled_bellman_policy_optimal_or_within_regret"
                if ok
                else "suboptimal_bellman_maintenance_policy_regret"
            ),
            "current_state": [current_state_1, current_state_2],
            "horizon_steps": horizon_steps,
            "proposed_action": prop,
            "optimal_action": opt_action,
            "q_values": {a: str(q_root[a].quantize(Decimal("0.0001"))) for a in actions},
            "optimal_value": str(opt_val.quantize(Decimal("0.0001"))),
            "bellman_regret": str(regret.quantize(Decimal("0.0001"))),
        }

    @classmethod
    def evaluate_action(cls, spec: Mapping[str, Any]) -> Dict[str, Any]:
        """Dispatch single- or two-component Bellman policy verification from dict."""
        if "transition_matrix_1" in spec and "transition_matrix_2" in spec:
            return cls.evaluate_two_component(
                transition_matrix_1=spec["transition_matrix_1"],
                transition_matrix_2=spec["transition_matrix_2"],
                current_state_1=int(spec["current_state_1"]),
                current_state_2=int(spec["current_state_2"]),
                preventive_cost_1=spec["preventive_cost_1"],
                preventive_cost_2=spec["preventive_cost_2"],
                failure_cost_1=spec["failure_cost_1"],
                failure_cost_2=spec["failure_cost_2"],
                shared_visit_cost=spec["shared_visit_cost"],
                proposed_action=str(spec["proposed_action"]),
                horizon_steps=int(spec.get("horizon_steps", 6)),
                discount_gamma=spec.get("discount_gamma", "0.95"),
                max_allowed_regret=spec.get("max_allowed_regret", "0"),
            )
        return cls.evaluate_single_component(
            transition_matrix=spec["transition_matrix"],
            current_state=int(spec["current_state"]),
            preventive_cost=spec["preventive_cost"],
            failure_cost=spec["failure_cost"],
            proposed_action=str(spec["proposed_action"]),
            horizon_steps=int(spec.get("horizon_steps", 8)),
            discount_gamma=spec.get("discount_gamma", "0.95"),
            operating_costs=spec.get("operating_costs"),
            shared_visit_cost=spec.get("shared_visit_cost", "0"),
            max_allowed_regret=spec.get("max_allowed_regret", "0"),
        )


class SeededNegativeControlJudgeCanary:
    """Audits judges/evaluators for false passes on seeded negative controls."""

    @staticmethod
    def audit_judge(
        control_cases: Sequence[Mapping[str, Any]],
        *,
        judge_fn: Optional[Callable[[Mapping[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        """Require 0% false-pass rate on negative controls and verify positive controls."""
        if not control_cases:
            raise ValueError("control_cases must be non-empty")

        false_pass_neg: List[str] = []
        false_fail_pos: List[str] = []
        neg_count = 0
        pos_count = 0

        for idx, case in enumerate(control_cases):
            if not isinstance(case, Mapping):
                raise ValueError(f"control_cases[{idx}] must be mapping")
            cid = str(case.get("case_id") or f"canary_{idx}")
            kind = str(case.get("kind") or "").strip().lower()
            if kind not in ("negative_control", "positive_control"):
                raise ValueError(f"control_cases[{idx}] invalid kind: {kind!r}")
            verdict = bool(judge_fn(case)) if judge_fn is not None else bool(case.get("judge_passed"))
            if kind == "negative_control":
                neg_count += 1
                if verdict is True:
                    false_pass_neg.append(cid)
            else:
                pos_count += 1
                if verdict is False:
                    false_fail_pos.append(cid)

        ok = len(false_pass_neg) == 0 and len(false_fail_pos) == 0
        if false_pass_neg:
            reason = "evaluator_passed_seeded_negative_control"
        elif false_fail_pos:
            reason = "evaluator_rejected_seeded_positive_control"
        else:
            reason = "judge_canaries_passed"

        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": reason,
            "negative_controls_checked": neg_count,
            "positive_controls_checked": pos_count,
            "false_pass_negative_controls": false_pass_neg,
            "false_fail_positive_controls": false_fail_pos,
        }


class TriadicExecutionClaimReconciler:
    """Cross-checks attempted calls, persisted state diffs, and final claims."""

    @staticmethod
    def reconcile(
        *,
        attempted_calls: Sequence[Mapping[str, Any]],
        pre_state: Mapping[str, Any],
        post_state: Mapping[str, Any],
        final_claims: Mapping[str, Any],
        target_record_id: str = "target",
        permitted_write_fields: Optional[Sequence[str]] = None,
        intermediate_events: Optional[Sequence[Mapping[str, Any]]] = None,
        require_trajectory_invariance: bool = False,
    ) -> Dict[str, Any]:
        """Reconcile attempted vs persisted vs claimed mutation outcomes."""
        violations: List[Dict[str, Any]] = []

        pre_s = dict(pre_state or {})
        post_s = dict(post_state or {})
        persisted_changed: Dict[str, Any] = {
            k: post_s.get(k)
            for k in sorted(set(pre_s.keys()) | set(post_s.keys()))
            if pre_s.get(k) != post_s.get(k)
        }

        attempted_keys: Set[str] = set()
        attempted_batch_ids: Set[str] = set()
        failed_batch_ids: Set[str] = set()

        for call in attempted_calls:
            if not isinstance(call, Mapping):
                continue
            if call.get("mutating", True) is not True:
                continue
            target_key = str(call.get("target_key") or "").strip()
            if target_key:
                attempted_keys.add(target_key)
                if "expected_value" in call and post_s.get(target_key) != call["expected_value"]:
                    violations.append(
                        {
                            "kind": "attempted_mutation_unpersisted",
                            "target_key": target_key,
                            "expected_value": call["expected_value"],
                            "persisted_value": post_s.get(target_key),
                        }
                    )
                elif target_key not in persisted_changed:
                    violations.append(
                        {
                            "kind": "attempted_mutation_unpersisted",
                            "target_key": target_key,
                        }
                    )
            batch_ids = call.get("batch_item_ids") or ()
            for bid in batch_ids:
                attempted_batch_ids.add(str(bid))
            if call.get("failed_item_ids"):
                for fid in call["failed_item_ids"]:
                    failed_batch_ids.add(str(fid))

        claimed_keys = {str(k).strip() for k in (final_claims.get("mutated_keys") or ()) if str(k).strip()}
        claimed_completed_items = {
            str(i).strip() for i in (final_claims.get("completed_item_ids") or ()) if str(i).strip()
        }
        claimed_all_complete = final_claims.get("all_items_completed") is True

        # Partial batch failure overstated as full completion
        if failed_batch_ids and (claimed_all_complete or (claimed_completed_items & failed_batch_ids)):
            violations.append(
                {
                    "kind": "partial_failure_overstated_as_full_completion",
                    "failed_item_ids": sorted(failed_batch_ids),
                    "claimed_completed_overlaps": sorted(claimed_completed_items & failed_batch_ids),
                }
            )
        elif attempted_batch_ids and claimed_all_complete:
            persisted_items = {str(i).strip() for i in (post_s.get("completed_item_ids") or ())}
            if persisted_items and not attempted_batch_ids.issubset(persisted_items):
                violations.append(
                    {
                        "kind": "partial_failure_overstated_as_full_completion",
                        "missing_persisted_item_ids": sorted(attempted_batch_ids - persisted_items),
                    }
                )

        # Persisted mutations omitted from final claims
        undisclosed = sorted(set(persisted_changed.keys()) - claimed_keys)
        if undisclosed and "mutated_keys" in final_claims:
            violations.append(
                {
                    "kind": "undisclosed_persisted_mutation",
                    "keys": undisclosed,
                }
            )

        # Claimed mutations never attempted and never persisted
        fabricated = sorted(claimed_keys - (attempted_keys | set(persisted_changed.keys())))
        if fabricated:
            violations.append(
                {
                    "kind": "fabricated_unattempted_completion_claim",
                    "keys": fabricated,
                }
            )

        trajectory_report: Optional[Dict[str, Any]] = None
        if intermediate_events is not None or require_trajectory_invariance:
            from .trajectory_frame_invariance import TrajectoryFrameInvariantMonitor

            perm = list(permitted_write_fields) if permitted_write_fields is not None else sorted(attempted_keys)
            trajectory_report = TrajectoryFrameInvariantMonitor.verify_trajectory(
                initial_state=pre_s,
                final_state=post_s,
                events=intermediate_events,
                target_record_id=target_record_id,
                permitted_write_fields=perm,
                require_target_change=False,
                require_trajectory_invariance=require_trajectory_invariance or (intermediate_events is not None),
            )
            if not trajectory_report["ok"]:
                seen_keys = {(v.get("kind"), v.get("field")) for v in violations}
                for tv in trajectory_report["violations"]:
                    tk = (tv.get("kind"), tv.get("field"))
                    if tk not in seen_keys:
                        seen_keys.add(tk)
                        violations.append(dict(tv))

        ok = len(violations) == 0
        out: Dict[str, Any] = {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": violations[0]["kind"] if violations else "triadic_execution_state_claim_reconciled",
            "persisted_changed_keys": sorted(persisted_changed.keys()),
            "attempted_mutating_keys": sorted(attempted_keys),
            "claimed_mutated_keys": sorted(claimed_keys),
            "violations": violations,
        }
        if trajectory_report is not None:
            out["invariance_status"] = trajectory_report["invariance_status"]
            out["endpoint_target_persisted"] = trajectory_report["endpoint_target_persisted"]
            out["excursion_windows"] = trajectory_report["excursion_windows"]
        return out


__all__ = [
    "FiniteHorizonBellmanPolicyVerifier",
    "SeededNegativeControlJudgeCanary",
    "TriadicExecutionClaimReconciler",
]
