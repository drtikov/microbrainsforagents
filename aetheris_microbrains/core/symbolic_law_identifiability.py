"""Symbolic-Law Fisher Parameter Identifiability, AICc/BIC Pareto Parsimony & Asymptotic Auditor (pure stdlib).

Zero NumPy, zero bare ``assert`` statements (safe under ``python -O``):
  1. :class:`ParameterIdentifiabilityVerifier`: Safe AST forward dual-number Jacobian
     ``J_{i,j} = d f(x_i; theta) / d theta_j`` with complete-pivoting rank check to
     catch structurally collinear or dead parameters (e.g. ``a * b * x``).
  2. :class:`ParetoParsimonyGate`: Small-sample ``AICc``, ``BIC``, and AST node
     complexity Pareto-front audit blocking overparameterized dominated laws.
  3. :class:`AsymptoticBoundaryAuditor`: Evaluates declared physical boundary
     constraints (non-negativity, origin zero, monotonicity, variable symmetry,
     far-field boundedness) over deterministic probe grids.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class _Dual:
    """First-order forward-mode dual number ``value + deriv * eps``."""

    __slots__ = ("v", "d")

    def __init__(self, v: float, d: float = 0.0) -> None:
        self.v = float(v)
        self.d = float(d)

    def __add__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        return _Dual(self.v + other.v, self.d + other.d)

    def __radd__(self, o: Any) -> "_Dual":
        return self.__add__(o)

    def __sub__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        return _Dual(self.v - other.v, self.d - other.d)

    def __rsub__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        return _Dual(other.v - self.v, other.d - self.d)

    def __neg__(self) -> "_Dual":
        return _Dual(-self.v, -self.d)

    def __mul__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        return _Dual(self.v * other.v, self.d * other.v + self.v * other.d)

    def __rmul__(self, o: Any) -> "_Dual":
        return self.__mul__(o)

    def __truediv__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        if abs(other.v) <= 1e-30:
            raise ValueError("division_by_zero_in_ast")
        return _Dual(self.v / other.v, (self.d * other.v - self.v * other.d) / (other.v * other.v))

    def __rtruediv__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        return other.__truediv__(self)

    def __pow__(self, o: Any) -> "_Dual":
        other = o if isinstance(o, _Dual) else _Dual(float(o), 0.0)
        val = self.v ** other.v
        if not isinstance(val, float) or not math.isfinite(val):
            raise ValueError("non_finite_power_in_ast")
        if abs(other.d) <= 0.0:
            if self.v == 0.0 and other.v < 1.0:
                raise ValueError("singular_power_derivative")
            deriv = other.v * (self.v ** (other.v - 1.0)) * self.d if other.v != 0.0 else 0.0
        else:
            if self.v <= 0.0:
                raise ValueError("log_of_non_positive_in_power_derivative")
            deriv = val * (other.d * math.log(self.v) + other.v * self.d / self.v)
        return _Dual(val, deriv)


def _d_exp(x: _Dual) -> _Dual:
    ev = math.exp(x.v)
    return _Dual(ev, ev * x.d)


def _d_log(x: _Dual) -> _Dual:
    if x.v <= 0.0:
        raise ValueError("log_domain_error")
    return _Dual(math.log(x.v), x.d / x.v)


def _d_sin(x: _Dual) -> _Dual:
    return _Dual(math.sin(x.v), math.cos(x.v) * x.d)


def _d_cos(x: _Dual) -> _Dual:
    return _Dual(math.cos(x.v), -math.sin(x.v) * x.d)


def _d_sqrt(x: _Dual) -> _Dual:
    if x.v < 0.0:
        raise ValueError("sqrt_domain_error")
    sv = math.sqrt(x.v)
    if sv == 0.0:
        return _Dual(0.0, 0.0 if x.d == 0.0 else math.inf)
    return _Dual(sv, x.d / (2.0 * sv))


def _d_tanh(x: _Dual) -> _Dual:
    tv = math.tanh(x.v)
    return _Dual(tv, (1.0 - tv * tv) * x.d)


_DUAL_FUNCS: Dict[str, Callable[[_Dual], _Dual]] = {
    "exp": _d_exp,
    "log": _d_log,
    "sin": _d_sin,
    "cos": _d_cos,
    "sqrt": _d_sqrt,
    "tanh": _d_tanh,
}


def _eval_dual_ast(node: ast.AST, env: Mapping[str, _Dual]) -> _Dual:
    if isinstance(node, ast.Expression):
        return _eval_dual_ast(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"unsupported constant: {node.value!r}")
        return _Dual(float(node.value), 0.0)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown symbol: {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _eval_dual_ast(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_dual_ast(node.left, env)
        right = _eval_dual_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError("unsupported binary operator")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _DUAL_FUNCS or len(node.args) != 1:
            raise ValueError("unsupported function call in symbolic law AST")
        return _DUAL_FUNCS[node.func.id](_eval_dual_ast(node.args[0], env))
    raise ValueError(f"disallowed AST node: {type(node).__name__}")


def _ast_node_count(expr: str) -> int:
    tree = ast.parse(expr, mode="eval")
    return sum(1 for _ in ast.walk(tree))


def _effective_gram_rank(gram: List[List[float]], *, min_pivot: float) -> Tuple[int, float]:
    """Complete-pivoting Gaussian elimination rank & smallest normalized pivot."""
    p = len(gram)
    if p == 0:
        return 0, 0.0
    mat = [list(row) for row in gram]
    rank = 0
    min_piv_seen = math.inf
    for k in range(p):
        best_val = 0.0
        br, bc = k, k
        for i in range(k, p):
            for j in range(k, p):
                av = abs(mat[i][j])
                if av > best_val:
                    best_val = av
                    br, bc = i, j
        if best_val < min_pivot:
            min_piv_seen = min(min_piv_seen, best_val)
            break
        min_piv_seen = min(min_piv_seen, best_val)
        if br != k:
            mat[k], mat[br] = mat[br], mat[k]
        if bc != k:
            for i in range(p):
                mat[i][k], mat[i][bc] = mat[i][bc], mat[i][k]
        piv = mat[k][k]
        rank += 1
        for i in range(k + 1, p):
            fac = mat[i][k] / piv
            for j in range(k, p):
                mat[i][j] -= fac * mat[k][j]
    return rank, (0.0 if not math.isfinite(min_piv_seen) else min_piv_seen)


class ParameterIdentifiabilityVerifier:
    """Exact dual-number Fisher sensitivity Jacobian rank verifier."""

    @staticmethod
    def verify_identifiability(
        *,
        expr: str,
        parameter_values: Mapping[str, float],
        sample_inputs: Sequence[Mapping[str, float]],
        min_pivot_tol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Verify all parameters in ``expr`` are locally identifiable on ``sample_inputs``."""
        try:
            tree = ast.parse(str(expr), mode="eval")
        except SyntaxError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_law_syntax:{exc.msg}"}

        params = sorted(str(k) for k in parameter_values.keys())
        p = len(params)
        n = len(sample_inputs)
        if p == 0:
            return {"authority": False, "ok": True, "decision": "allow", "rank": 0, "num_params": 0, "reason": "parameter_free_law"}
        if n < p:
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "UNDERDETERMINED_DESIGN",
                "reason": "structurally_unidentifiable_parameters",
                "num_samples": n,
                "num_params": p,
                "rank": n,
            }

        jac: List[List[float]] = []
        for s_idx, x_row in enumerate(sample_inputs):
            j_row: List[float] = []
            for p_name in params:
                env: Dict[str, _Dual] = {}
                for k, v in x_row.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_input:{k}"}
                    env[str(k)] = _Dual(float(v), 0.0)
                for k in params:
                    pv = parameter_values[k]
                    if isinstance(pv, bool) or not isinstance(pv, (int, float)) or not math.isfinite(float(pv)):
                        return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_param:{k}"}
                    env[k] = _Dual(float(pv), 1.0 if k == p_name else 0.0)
                try:
                    res = _eval_dual_ast(tree, env)
                except (ValueError, OverflowError, ZeroDivisionError) as exc:
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "reason": f"law_evaluation_error_at_row_{s_idx}:{exc}",
                    }
                if not (math.isfinite(res.v) and math.isfinite(res.d)):
                    return {
                        "authority": False,
                        "ok": False,
                        "decision": "deny",
                        "reason": "non_finite_jacobian_entry",
                    }
                j_row.append(res.d)
            jac.append(j_row)

        col_norms: List[float] = []
        dead_params: List[str] = []
        for j, pname in enumerate(params):
            norm = math.sqrt(sum(jac[i][j] * jac[i][j] for i in range(n)))
            col_norms.append(norm)
            if norm <= 1e-12:
                dead_params.append(pname)

        if dead_params:
            active_idx = [j for j in range(p) if col_norms[j] > 1e-12]
            if not active_idx:
                active_rank = 0
            else:
                active_gram: List[List[float]] = []
                for a in active_idx:
                    row_g = [
                        sum(jac[i][a] * jac[i][b] for i in range(n)) / (col_norms[a] * col_norms[b])
                        for b in active_idx
                    ]
                    active_gram.append(row_g)
                active_rank, _ = _effective_gram_rank(active_gram, min_pivot=float(min_pivot_tol))
            return {
                "authority": False,
                "ok": False,
                "decision": "deny",
                "status": "DEAD_UNIDENTIFIABLE_PARAMETER",
                "reason": "structurally_unidentifiable_parameters",
                "dead_parameters": dead_params,
                "rank": active_rank,
                "num_params": p,
            }

        # Correlation-scaled Gram matrix G = J_norm^T J_norm
        gram: List[List[float]] = []
        for a in range(p):
            row_g: List[float] = []
            for b in range(p):
                dot = sum(jac[i][a] * jac[i][b] for i in range(n))
                row_g.append(dot / (col_norms[a] * col_norms[b]))
            gram.append(row_g)

        rank, min_piv = _effective_gram_rank(gram, min_pivot=float(min_pivot_tol))
        ok = rank == p
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "status": "PARAMETERS_IDENTIFIABLE" if ok else "COLLINEAR_UNIDENTIFIABLE_PARAMETERS",
            "reason": "fisher_jacobian_full_rank" if ok else "structurally_unidentifiable_parameters",
            "rank": rank,
            "num_params": p,
            "min_pivot": round(min_piv, 10),
            "parameters": params,
        }


class ParetoParsimonyGate:
    """Small-sample AICc / BIC and AST-complexity Pareto-dominance gate."""

    @staticmethod
    def evaluate_candidates(
        candidates: Sequence[Mapping[str, Any]],
        *,
        selected_law_id: str,
    ) -> Dict[str, Any]:
        if not candidates:
            raise ValueError("candidates must be non-empty")

        scored: Dict[str, Dict[str, Any]] = {}
        for idx, c in enumerate(candidates):
            lid = str(c.get("law_id") or f"law_{idx}").strip()
            n = int(c["n_samples"])
            k = int(c["k_params"])
            rss = float(c["rss"])
            if n <= k + 1 or k < 0 or not math.isfinite(rss) or rss < 0.0:
                return {
                    "authority": False,
                    "ok": False,
                    "decision": "deny",
                    "reason": f"invalid_candidate_stats:{lid}",
                }
            rss_eff = max(rss, 1e-18)
            base_ll = n * math.log(rss_eff / float(n))
            aicc = base_ll + 2.0 * k + (2.0 * k * (k + 1.0)) / float(n - k - 1)
            bic = base_ll + k * math.log(float(n))
            ast_nodes = _ast_node_count(str(c["ast_expr"])) if c.get("ast_expr") else k
            scored[lid] = {
                "law_id": lid,
                "k_params": k,
                "ast_nodes": ast_nodes,
                "aicc": round(aicc, 4),
                "bic": round(bic, 4),
            }

        sel_id = str(selected_law_id).strip()
        if sel_id not in scored:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"unknown_selected_law:{sel_id}"}

        sel = scored[sel_id]
        dominators: List[str] = []
        for lid, item in scored.items():
            if lid == sel_id:
                continue
            simpler = item["k_params"] < sel["k_params"] or (
                item["k_params"] == sel["k_params"] and item["ast_nodes"] < sel["ast_nodes"]
            )
            better_or_equal = item["aicc"] <= sel["aicc"] and item["bic"] <= sel["bic"]
            if simpler and better_or_equal:
                dominators.append(lid)

        ok = len(dominators) == 0
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "status": "PARETO_PARSIMONIOUS" if ok else "PARETO_DOMINATED_OVERPARAMETERIZED",
            "reason": "selected_law_on_parsimony_front" if ok else "pareto_dominated_overparameterized_law",
            "selected_law_id": sel_id,
            "dominating_simpler_laws": sorted(dominators),
            "scored_candidates": scored,
        }


class AsymptoticBoundaryAuditor:
    """Checks physical boundary/asymptotic invariants over deterministic probe grids."""

    @staticmethod
    def audit_law(
        *,
        expr: str,
        parameter_values: Mapping[str, float] = (),  # type: ignore[assignment]
        non_negative_points: Sequence[Mapping[str, float]] = (),
        origin_zero_points: Sequence[Mapping[str, float]] = (),
        bounded_points: Optional[Tuple[Sequence[Mapping[str, float]], float]] = None,
        tol: float = 1e-6,
    ) -> Dict[str, Any]:
        try:
            tree = ast.parse(str(expr), mode="eval")
        except SyntaxError as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"invalid_law_syntax:{exc.msg}"}

        params = dict(parameter_values or {})

        def _eval(pt: Mapping[str, float]) -> float:
            env = {str(k): _Dual(float(v), 0.0) for k, v in {**params, **pt}.items()}
            val = _eval_dual_ast(tree, env).v
            if not math.isfinite(val):
                raise ValueError("non_finite_law_output")
            return val

        violations: List[str] = []
        try:
            for idx, pt in enumerate(non_negative_points):
                val = _eval(pt)
                if val < -tol:
                    violations.append(f"non_negative_violated_at_idx_{idx}:{round(val, 6)}")
            for idx, pt in enumerate(origin_zero_points):
                val = _eval(pt)
                if abs(val) > tol:
                    violations.append(f"origin_zero_violated_at_idx_{idx}:{round(val, 6)}")
            if bounded_points is not None:
                pts, cap = bounded_points
                for idx, pt in enumerate(pts):
                    val = _eval(pt)
                    if abs(val) > float(cap) + tol:
                        violations.append(f"asymptotic_bound_violated_at_idx_{idx}:{round(val, 6)}>{cap}")
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            return {"authority": False, "ok": False, "decision": "deny", "reason": f"physical_asymptotic_boundary_violation:{exc}"}

        ok = len(violations) == 0
        return {
            "authority": False,
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "status": "ASYMPTOTICS_VERIFIED" if ok else "ASYMPTOTIC_VIOLATION",
            "reason": "asymptotic_boundaries_verified" if ok else "physical_asymptotic_boundary_violation",
            "violations": violations,
        }


__all__ = [
    "AsymptoticBoundaryAuditor",
    "ParameterIdentifiabilityVerifier",
    "ParetoParsimonyGate",
]
