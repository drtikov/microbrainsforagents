"""Tier-0 Mass-Action Kinetics Positivity & Haldane Balance, Schuirmann TOST & Weak-IV / Collider Firewall.

Pure Python standard library (zero NumPy, zero bare ``assert`` statements; safe
under ``python -O``). Fails closed on booleans, NaN, and Inf.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GAS_CONSTANT_J_PER_MOL_K = 8.314462618
_EXPLICIT_NONSTIFF_INTEGRATORS: frozenset[str] = frozenset({"euler", "explicit_euler", "rk4", "rk23", "dopri5"})


def _is_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _req_finite(val: Any, label: str) -> float:
    if not _is_finite(val):
        raise ValueError(f"{label} must be a finite number")
    return float(val)


def _req_pos(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f <= 0.0:
        raise ValueError(f"{label} must be > 0")
    return f


def _req_nonneg(val: Any, label: str) -> float:
    f = _req_finite(val, label)
    if f < 0.0:
        raise ValueError(f"{label} must be >= 0")
    return f


def _safe_eval_rate_expr(expr: str, env: Mapping[str, float]) -> float:
    tree = ast.parse(str(expr).strip(), mode="eval")

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
            fv = float(node.value)
            if not math.isfinite(fv):
                raise ValueError("non_finite_constant")
            return fv
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown_species_or_const:{node.id}")
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -_ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return _ev(node.operand)
            raise ValueError("unsupported_unary_op")
        if isinstance(node, ast.BinOp):
            lv = _ev(node.left)
            rv = _ev(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                if abs(rv) <= 1e-15:
                    raise ValueError("division_by_zero_in_rate_law")
                return lv / rv
            if isinstance(node.op, ast.Pow):
                if abs(rv) > 12.0:
                    raise ValueError("power_exponent_too_large")
                return lv ** rv
            raise ValueError("unsupported_bin_op")
        raise ValueError(f"disallowed_rate_ast_node:{type(node).__name__}")

    out = _ev(tree.body)
    if not math.isfinite(out):
        raise ValueError("non_finite_rate_value")
    return out


class MassActionKineticsAuditor:
    """Checks chemical ODE rate laws for quasi-positivity, Haldane balance, and stiffness mismatch."""

    @staticmethod
    def audit_rate_law(
        *,
        species: Sequence[str],
        rate_exprs: Sequence[str],
        stoichiometry_matrix: Sequence[Sequence[float]],
        reversible_steps: Sequence[Mapping[str, Any]] = (),
        temperature_k: float = 298.15,
        stiffness_ratio: Optional[float] = None,
        integrator: str = "rk4",
        haldane_tol_j_per_mol: float = 500.0,
    ) -> Dict[str, Any]:
        try:
            temp_k = _req_pos(temperature_k, "temperature_k")
            h_tol = _req_nonneg(haldane_tol_j_per_mol, "haldane_tol_j_per_mol")
            if stiffness_ratio is not None:
                stiff = _req_nonneg(stiffness_ratio, "stiffness_ratio")
            else:
                stiff = None
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_kinetics_param:{exc}"}

        n_s = len(species)
        n_r = len(rate_exprs)
        if n_s == 0 or n_r == 0 or len(stoichiometry_matrix) != n_s:
            return {"ok": False, "decision": "deny", "reason": "invalid_kinetics_dimensions"}

        # 1. Stiffness vs explicit non-stiff integrator check
        if stiff is not None and stiff > 1e4 and str(integrator or "").strip().lower() in _EXPLICIT_NONSTIFF_INTEGRATORS:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "stiff_kinetics_explicit_integrator_mismatch",
                "stiffness_ratio": stiff,
                "integrator": str(integrator),
            }

        # 2. Essential non-negativity (quasi-positivity) on each boundary face c_s = 0
        for s_idx, s_name in enumerate(species):
            row = stoichiometry_matrix[s_idx]
            if len(row) != n_r:
                return {"ok": False, "decision": "deny", "reason": "invalid_stoichiometry_row_length"}
            env = {sp: (0.0 if i == s_idx else 1.0) for i, sp in enumerate(species)}
            dc_dt = 0.0
            try:
                for r_idx, expr in enumerate(rate_exprs):
                    nu = _req_finite(row[r_idx], f"N[{s_idx}][{r_idx}]")
                    if nu != 0.0:
                        dc_dt += nu * _safe_eval_rate_expr(expr, env)
            except (SyntaxError, ValueError) as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_rate_expression:{exc}"}
            if dc_dt < -1e-12:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "kinetics_negative_concentration_violation",
                    "species": str(s_name),
                    "dc_dt_at_zero": round(dc_dt, 9),
                }

        # 3. Haldane kinetic-thermodynamic detailed balance: |R*T*ln(kf/kr) + dG0| <= tol
        for idx, step in enumerate(reversible_steps):
            try:
                kf = _req_pos(step["kf"], f"reversible_steps[{idx}].kf")
                kr = _req_pos(step["kr"], f"reversible_steps[{idx}].kr")
                dg0 = _req_finite(step["delta_g0_j_per_mol"], f"reversible_steps[{idx}].delta_g0_j_per_mol")
            except (KeyError, ValueError) as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_haldane_step:{exc}"}
            residual = abs(GAS_CONSTANT_J_PER_MOL_K * temp_k * math.log(kf / kr) + dg0)
            if residual > h_tol:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "kinetic_thermodynamic_haldane_inconsistency",
                    "step_index": idx,
                    "residual_j_per_mol": round(residual, 4),
                    "tolerance_j_per_mol": round(h_tol, 4),
                }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "kinetics_audit_verified",
            "species_count": n_s,
            "reactions_count": n_r,
        }


class EquivalenceAndCausalIdentificationAuditor:
    """Schuirmann TOST equivalence firewall plus weak-IV (F<10) and Berkson collider blockers."""

    @staticmethod
    def audit_tost_equivalence(
        *,
        observed_diff: float,
        standard_error: float,
        margin_low: Optional[float] = None,
        margin_high: Optional[float] = None,
        alpha: float = 0.05,
        claimed_null_or_equivalence: bool = True,
        p_value_two_sided: Optional[float] = None,
    ) -> Dict[str, Any]:
        _ = p_value_two_sided
        try:
            diff = _req_finite(observed_diff, "observed_diff")
            se = _req_pos(standard_error, "standard_error")
            alp = _req_pos(alpha, "alpha")
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_tost_param:{exc}"}

        if alp >= 0.5:
            return {"ok": False, "decision": "deny", "reason": "invalid_tost_param:alpha>=0.5"}

        if margin_low is None or margin_high is None:
            if claimed_null_or_equivalence:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "absence_of_evidence_not_equivalence",
                }
            return {"ok": True, "decision": "allow", "reason": "no_equivalence_claim_made"}

        try:
            m_lo = _req_finite(margin_low, "margin_low")
            m_hi = _req_finite(margin_high, "margin_high")
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_tost_param:{exc}"}

        if not (m_lo < 0.0 < m_hi):
            return {"ok": False, "decision": "deny", "reason": "invalid_tost_bounds_must_bracket_zero"}

        z_lo = (diff - m_lo) / se
        z_hi = (m_hi - diff) / se
        p_lo = 0.5 * math.erfc(z_lo / math.sqrt(2.0))
        p_hi = 0.5 * math.erfc(z_hi / math.sqrt(2.0))
        p_tost = max(p_lo, p_hi)

        if p_tost >= alp:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "tost_equivalence_not_established",
                "p_tost": round(p_tost, 8),
                "p_lower": round(p_lo, 8),
                "p_upper": round(p_hi, 8),
                "alpha": alp,
            }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "tost_equivalence_verified",
            "p_tost": round(p_tost, 8),
            "p_lower": round(p_lo, 8),
            "p_upper": round(p_hi, 8),
            "alpha": alp,
        }

    @staticmethod
    def audit_iv_and_collider(
        *,
        first_stage_f: Optional[float] = None,
        anderson_rubin_ci: Optional[Sequence[float]] = None,
        dag_edges: Optional[Sequence[Sequence[str]]] = None,
        treatment: Optional[str] = None,
        outcome: Optional[str] = None,
        conditioned_vars: Sequence[str] = (),
    ) -> Dict[str, Any]:
        # 1. Stock-Yogo weak-instrument first-stage F >= 10 firewall
        if first_stage_f is not None:
            try:
                f_stat = _req_nonneg(first_stage_f, "first_stage_f")
            except ValueError as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_iv_param:{exc}"}
            if f_stat < 10.0:
                ar_ok = False
                if (
                    anderson_rubin_ci is not None
                    and isinstance(anderson_rubin_ci, Sequence)
                    and not isinstance(anderson_rubin_ci, (str, bytes))
                    and len(anderson_rubin_ci) == 2
                ):
                    try:
                        lo = _req_finite(anderson_rubin_ci[0], "anderson_rubin_ci[0]")
                        hi = _req_finite(anderson_rubin_ci[1], "anderson_rubin_ci[1]")
                        ar_ok = lo <= hi and (lo > 0.0 or hi < 0.0)
                    except ValueError:
                        ar_ok = False
                if not ar_ok:
                    return {
                        "ok": False,
                        "decision": "deny",
                        "reason": "weak_instrument_f_below_stock_yogo_10",
                        "first_stage_f": round(f_stat, 4),
                    }

        # 2. Post-treatment & Berkson collider conditioning check on CausalDAG
        if dag_edges and treatment and outcome and conditioned_vars:
            from .causal_discovery_verifier import CausalDAG

            nodes: set[str] = {str(treatment), str(outcome)}
            edges: List[Tuple[str, str]] = []
            for e in dag_edges:
                if len(e) != 2:
                    return {"ok": False, "decision": "deny", "reason": "invalid_dag_edge"}
                u, v = str(e[0]), str(e[1])
                nodes.add(u)
                nodes.add(v)
                edges.append((u, v))
            try:
                dag = CausalDAG(nodes=tuple(sorted(nodes)), directed_edges=tuple(edges))
            except ValueError as exc:
                return {"ok": False, "decision": "deny", "reason": f"invalid_dag:{exc}"}
            treat_desc = dag.descendants([str(treatment)])
            parents_map: Dict[str, List[str]] = {n: [] for n in nodes}
            for u, v in edges:
                parents_map[v].append(u)

            for raw_c in conditioned_vars:
                c = str(raw_c)
                if c in treat_desc and c != str(treatment):
                    # Check if c is also a collider (in-degree >= 2)
                    if len(parents_map.get(c, ())) >= 2:
                        return {
                            "ok": False,
                            "decision": "deny",
                            "reason": "berkson_collider_bias_induced",
                            "variable": c,
                        }
                    return {
                        "ok": False,
                        "decision": "deny",
                        "reason": "post_treatment_conditioning_bias",
                        "variable": c,
                    }
                if len(parents_map.get(c, ())) >= 2:
                    # Collider with at least one ancestor in treatment side and one in outcome side
                    anc_c = dag.ancestors([c])
                    if (str(treatment) in anc_c or bool(anc_c & treat_desc)) and str(outcome) in anc_c:
                        return {
                            "ok": False,
                            "decision": "deny",
                            "reason": "berkson_collider_bias_induced",
                            "variable": c,
                        }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "iv_and_conditioning_verified",
        }
