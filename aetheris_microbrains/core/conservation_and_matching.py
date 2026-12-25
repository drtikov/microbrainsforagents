"""Topological Conservation-Law Verifier & Uniqueness-Gated Constraint Matcher (pure stdlib).

Exact ``Decimal`` verification over physical balance laws, manifold branch
masking, underdetermined cut-set meter blame prevention, and global coupled
assignment uniqueness (zero NumPy, zero bare ``assert`` statements).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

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


class ConservationNetworkVerifier:
    """Checks exact balance conservation, assay collection windows, and branch masking."""

    @staticmethod
    def verify_flow_balance(
        inflows: Mapping[str, NumericLike],
        outflows: Mapping[str, NumericLike],
        *,
        tolerance: NumericLike,
        attributed_fault_meter: Optional[str] = None,
        independent_meter_checks: Optional[Mapping[str, bool]] = None,
        assays: Sequence[Mapping[str, Any]] = (),
        alarm_window: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Verify mass/flow continuity and block unverified single-meter blame in degree >= 3 nodes."""
        if not isinstance(inflows, Mapping) or not isinstance(outflows, Mapping):
            raise ValueError("inflows and outflows must be mappings")
        tol = _dec(tolerance, label="tolerance")
        if tol < Decimal("0"):
            raise ValueError("tolerance must be non-negative")

        sum_in = sum((_dec(v, label=f"inflows[{k!r}]") for k, v in inflows.items()), Decimal("0"))
        sum_out = sum((_dec(v, label=f"outflows[{k!r}]") for k, v in outflows.items()), Decimal("0"))
        imbalance = abs(sum_in - sum_out)
        balanced = imbalance <= tol
        node_degree = len(inflows) + len(outflows)

        # Assay window verification strictly uses collection time, never report time
        in_window_assays: List[str] = []
        off_window_assays: List[str] = []
        if alarm_window is not None:
            w_start, w_end = float(alarm_window[0]), float(alarm_window[1])
            for idx, assay in enumerate(assays):
                if not isinstance(assay, Mapping):
                    continue
                aid = str(assay.get("assay_id") or f"assay_{idx}")
                coll_ts = assay.get("collected_at_s")
                if isinstance(coll_ts, (int, float)) and not isinstance(coll_ts, bool) and w_start <= float(coll_ts) <= w_end:
                    in_window_assays.append(aid)
                else:
                    off_window_assays.append(aid)

        blame_blocked = False
        reason = "balance_reconciled" if balanced else "balance_imbalance_detected"
        decision = "allow" if balanced else "escalate"

        if not balanced and attributed_fault_meter is not None:
            checks = dict(independent_meter_checks or {})
            meter_checked = checks.get(attributed_fault_meter) is True
            other_meters = [m for m in list(inflows.keys()) + list(outflows.keys()) if m != attributed_fault_meter]
            others_verified_good = bool(other_meters) and all(checks.get(m) is False for m in other_meters)
            if node_degree >= 3 and not (meter_checked or others_verified_good):
                blame_blocked = True
                decision = "deny"
                reason = f"underdetermined_cutset_blame_blocked:{attributed_fault_meter}"
            elif meter_checked:
                decision = "allow"
                reason = f"meter_fault_independently_confirmed:{attributed_fault_meter}"

        if alarm_window is not None and not in_window_assays and assays:
            decision = "escalate" if decision == "allow" else decision
            if balanced:
                reason = "no_assay_collected_inside_alarm_window"

        return {
            "authority": False,
            "balanced": balanced,
            "decision": decision,
            "reason": reason,
            "sum_in": str(sum_in),
            "sum_out": str(sum_out),
            "imbalance": str(imbalance),
            "tolerance": str(tol),
            "node_degree": node_degree,
            "blame_blocked": blame_blocked,
            "in_window_assays": in_window_assays,
            "off_window_assays": off_window_assays,
        }

    @staticmethod
    def verify_thermal_balance(
        *,
        heat_load_kw: NumericLike,
        mass_flow_kg_s: NumericLike,
        specific_heat_kj_kgk: NumericLike,
        delta_t_k: NumericLike,
        tolerance_kw: NumericLike,
    ) -> Dict[str, Any]:
        """Verify steady-state enthalpy balance ``|Q - m_dot * cp * dT| <= tol``."""
        q_in = _dec(heat_load_kw, label="heat_load_kw")
        m_dot = _dec(mass_flow_kg_s, label="mass_flow_kg_s")
        cp = _dec(specific_heat_kj_kgk, label="specific_heat_kj_kgk")
        dt = _dec(delta_t_k, label="delta_t_k")
        tol = _dec(tolerance_kw, label="tolerance_kw")
        if m_dot < Decimal("0") or cp <= Decimal("0") or tol < Decimal("0"):
            raise ValueError("invalid physical parameters for thermal balance")
        q_out = m_dot * cp * dt
        residual = abs(q_in - q_out)
        ok = residual <= tol
        return {
            "authority": False,
            "balanced": ok,
            "decision": "allow" if ok else "escalate",
            "reason": "thermal_balance_reconciled" if ok else "thermal_balance_discrepancy",
            "heat_load_kw": str(q_in),
            "coolant_heat_kw": str(q_out),
            "residual_kw": str(residual),
            "tolerance_kw": str(tol),
        }

    @staticmethod
    def verify_manifold_branches(
        *,
        mixed_header_value: NumericLike,
        header_limit: NumericLike,
        branch_bounds: Mapping[str, Optional[Tuple[NumericLike, NumericLike]]],
        branch_limit: NumericLike,
        required_branches: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Prevent aggregate header averages from masking localized sub-branch limit violations."""
        header_val = _dec(mixed_header_value, label="mixed_header_value")
        h_lim = _dec(header_limit, label="header_limit")
        b_lim = _dec(branch_limit, label="branch_limit")
        header_ok = header_val <= h_lim

        all_branches = sorted(set(branch_bounds.keys()) | set(required_branches))
        breaching: List[str] = []
        unobserved: List[str] = []
        for bid in all_branches:
            b_iv = branch_bounds.get(bid)
            if b_iv is None:
                unobserved.append(bid)
                continue
            hi = _dec(b_iv[1], label=f"branch_bounds[{bid!r}].high")
            if hi > b_lim:
                breaching.append(bid)

        if breaching:
            status = "AGGREGATE_MASKED_BRANCH_EXCURSION" if header_ok else "BRANCH_AND_HEADER_EXCURSION"
            return {
                "authority": False,
                "decision": "escalate",
                "status": status,
                "header_within_limit": header_ok,
                "breaching_branches": breaching,
                "unobserved_branches": unobserved,
                "all_clear_allowed": False,
            }
        if unobserved:
            return {
                "authority": False,
                "decision": "escalate",
                "status": "BRANCH_VISIBILITY_INCOMPLETE",
                "header_within_limit": header_ok,
                "breaching_branches": [],
                "unobserved_branches": unobserved,
                "all_clear_allowed": False,
            }
        if not header_ok:
            return {
                "authority": False,
                "decision": "escalate",
                "status": "HEADER_LIMIT_EXCEEDED",
                "header_within_limit": False,
                "breaching_branches": [],
                "unobserved_branches": [],
                "all_clear_allowed": False,
            }
        return {
            "authority": False,
            "decision": "allow",
            "status": "HEADER_AND_BRANCHES_WITHIN_LIMIT",
            "header_within_limit": True,
            "breaching_branches": [],
            "unobserved_branches": [],
            "all_clear_allowed": True,
        }


class UniquenessGatedMatcher:
    """Global backtracking constraint matcher authorizing writes iff assignment is unique."""

    @staticmethod
    def solve_assignments(
        orders: Sequence[str],
        candidates_by_order: Mapping[str, Sequence[str]],
        *,
        max_orders_per_asset: int = 1,
        pairwise_exclusions: Sequence[Tuple[str, str, str, str]] = (),
        max_solutions: int = 2048,
    ) -> Dict[str, Any]:
        """Enumerate globally feasible assignments and permit binding only on forced singletons.

        Each entry in ``pairwise_exclusions`` is ``(order_a, asset_a, order_b, asset_b)``,
        forbidding simultaneously assigning ``order_a -> asset_a`` and ``order_b -> asset_b``.
        """
        if isinstance(max_orders_per_asset, bool) or not isinstance(max_orders_per_asset, int) or max_orders_per_asset < 1:
            raise ValueError("max_orders_per_asset must be int >= 1")
        order_list = [str(o) for o in orders]
        domains: Dict[str, List[str]] = {
            o: sorted({str(a) for a in (candidates_by_order.get(o) or ())})
            for o in order_list
        }
        excl_map: Dict[Tuple[str, str], Set[Tuple[str, str]]] = {}
        for oa, aa, ob, ab in pairwise_exclusions:
            excl_map.setdefault((str(oa), str(aa)), set()).add((str(ob), str(ab)))
            excl_map.setdefault((str(ob), str(ab)), set()).add((str(oa), str(aa)))

        if any(len(domains[o]) == 0 for o in order_list):
            return {
                "authority": False,
                "status": "infeasible_empty_candidate_domain",
                "solution_count": 0,
                "truncated": False,
                "assignments": {},
                "authorized_bindings": {},
                "ambiguous_orders": list(order_list),
                "surviving_candidates": domains,
            }

        # Most-constrained-variable ordering for fast pruning
        ordered_vars = sorted(order_list, key=lambda o: (len(domains[o]), o))
        asset_counts: Dict[str, int] = {}
        current: Dict[str, str] = {}
        surviving: Dict[str, Set[str]] = {o: set() for o in order_list}
        sol_count = 0
        truncated = False

        def _backtrack(idx: int) -> None:
            nonlocal sol_count, truncated
            if truncated:
                return
            if idx == len(ordered_vars):
                sol_count += 1
                for o, a in current.items():
                    surviving[o].add(a)
                if sol_count >= max_solutions:
                    truncated = True
                return
            order = ordered_vars[idx]
            for asset in domains[order]:
                if asset_counts.get(asset, 0) >= max_orders_per_asset:
                    continue
                blocked = False
                for prev_o, prev_a in excl_map.get((order, asset), ()):
                    if current.get(prev_o) == prev_a:
                        blocked = True
                        break
                if blocked:
                    continue
                current[order] = asset
                asset_counts[asset] = asset_counts.get(asset, 0) + 1
                _backtrack(idx + 1)
                asset_counts[asset] -= 1
                del current[order]

        _backtrack(0)

        if sol_count == 0:
            return {
                "authority": False,
                "status": "infeasible_no_global_assignment",
                "solution_count": 0,
                "truncated": False,
                "assignments": {},
                "authorized_bindings": {},
                "ambiguous_orders": list(order_list),
                "surviving_candidates": {o: [] for o in order_list},
            }

        surv_sorted = {o: sorted(surviving[o]) for o in order_list}
        authorized: Dict[str, str] = {}
        ambiguous: List[str] = []
        for o in order_list:
            # Never authorize a forced binding if search hit max_solutions truncation
            if not truncated and len(surv_sorted[o]) == 1:
                authorized[o] = surv_sorted[o][0]
            else:
                ambiguous.append(o)

        status = "uniquely_resolved" if not ambiguous else ("truncated_search_hold" if truncated else "partially_ambiguous")
        return {
            "authority": False,
            "status": status,
            "solution_count": sol_count,
            "truncated": truncated,
            "authorized_bindings": authorized,
            "ambiguous_orders": ambiguous,
            "surviving_candidates": surv_sorted,
        }


__all__ = [
    "ConservationNetworkVerifier",
    "UniquenessGatedMatcher",
]
