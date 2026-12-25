"""ISO GUM Symbolic Uncertainty Propagation & Random-Effects Meta-Analysis (pure stdlib).

Zero NumPy, zero SciPy, zero SymPy, zero bare ``assert`` statements (all
invariants remain enforced under ``python -O``). Provides:

  1. :class:`GUMUncertaintyPropagator`: Forward-mode dual-number AST automatic
     differentiation over verified Python expressions computing JCGM 100
     combined standard uncertainty ``u_c(y)`` (with Cauchy-Schwarz covariance
     validation), expanded uncertainty ``U = k * u_c(y)``, Welch-Satterthwaite
     effective degrees of freedom ``nu_eff``, and metrological signal-to-noise
     gating against ``baseline_value``.
  2. :class:`RandomEffectsMetaAnalyzer`: Multi-seed / multi-lab inverse-variance
     meta-analysis computing fixed-effect mean, Cochran's ``Q``, Higgins
     ``I^2``, DerSimonian-Laird ``tau^2``, random-effects pooled CI, and
     small-study / winner's-curse asymmetry detection.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

NumericLike = Union[Decimal, int, float, str]

_Z_95 = 1.959963984540054
_MAX_AST_NODES = 320


def _to_float(value: NumericLike, *, label: str = "value") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be boolean")
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, Decimal):
        out = float(value)
    elif isinstance(value, str):
        try:
            out = float(Decimal(value.strip()))
        except InvalidOperation as exc:
            raise ValueError(f"{label} invalid numeric string: {value!r}") from exc
    else:
        raise ValueError(f"{label} unsupported numeric type: {type(value).__name__}")
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out


def _z_for_alpha(alpha: float) -> float:
    """Two-sided normal quantile approximation (exact lookup for standard alphas)."""
    if abs(alpha - 0.05) < 1e-9:
        return _Z_95
    if abs(alpha - 0.01) < 1e-9:
        return 2.5758293035489004
    if abs(alpha - 0.10) < 1e-9:
        return 1.6448536269514722
    if abs(alpha - 0.001) < 1e-9:
        return 3.2905267314919255
    # Beasley-Springer / Acklam-style bisection on erf for arbitrary alpha in (0, 1)
    target = 1.0 - alpha / 2.0
    lo, hi = 0.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class _Dual:
    val: float
    dot: float = 0.0


def _d_add(a: _Dual, b: _Dual) -> _Dual:
    return _Dual(a.val + b.val, a.dot + b.dot)


def _d_sub(a: _Dual, b: _Dual) -> _Dual:
    return _Dual(a.val - b.val, a.dot - b.dot)


def _d_mul(a: _Dual, b: _Dual) -> _Dual:
    return _Dual(a.val * b.val, a.dot * b.val + a.val * b.dot)


def _d_div(a: _Dual, b: _Dual) -> _Dual:
    if b.val == 0.0:
        raise ZeroDivisionError("division_by_zero_in_gum_expr")
    return _Dual(a.val / b.val, (a.dot * b.val - a.val * b.dot) / (b.val * b.val))


def _d_pow(a: _Dual, b: _Dual) -> _Dual:
    if b.dot == 0.0:
        val = a.val ** b.val
        if isinstance(val, complex) or not math.isfinite(val):
            raise ValueError("non_finite_power_in_gum_expr")
        if b.val == 0.0:
            return _Dual(1.0, 0.0)
        if a.val == 0.0:
            if b.val < 1.0 and a.dot != 0.0:
                raise ValueError("singular_power_derivative_at_zero")
            deriv = a.dot if b.val == 1.0 else 0.0
            return _Dual(val, deriv)
        deriv = b.val * (a.val ** (b.val - 1.0)) * a.dot
        return _Dual(val, float(deriv))
    if a.val <= 0.0:
        raise ValueError("non_positive_base_for_variable_exponent")
    val = a.val ** b.val
    deriv = val * (b.dot * math.log(a.val) + b.val * a.dot / a.val)
    return _Dual(float(val), float(deriv))


def _d_call(name: str, args: Sequence[_Dual]) -> _Dual:
    if name == "sqrt" and len(args) == 1:
        x = args[0]
        if x.val < 0.0:
            raise ValueError("sqrt_of_negative")
        s = math.sqrt(x.val)
        if s == 0.0 and x.dot != 0.0:
            raise ValueError("singular_sqrt_derivative_at_zero")
        return _Dual(s, 0.0 if s == 0.0 else x.dot / (2.0 * s))
    if name == "cbrt" and len(args) == 1:
        x = args[0]
        s = math.copysign(abs(x.val) ** (1.0 / 3.0), x.val)
        if s == 0.0 and x.dot != 0.0:
            raise ValueError("singular_cbrt_derivative_at_zero")
        return _Dual(s, 0.0 if s == 0.0 else x.dot / (3.0 * s * s))
    if name == "abs" and len(args) == 1:
        x = args[0]
        return _Dual(abs(x.val), (1.0 if x.val > 0.0 else (-1.0 if x.val < 0.0 else 0.0)) * x.dot)
    if name == "exp" and len(args) == 1:
        x = args[0]
        e_v = math.exp(x.val)
        return _Dual(e_v, e_v * x.dot)
    if name == "expm1" and len(args) == 1:
        x = args[0]
        return _Dual(math.expm1(x.val), math.exp(x.val) * x.dot)
    if name in ("log", "ln") and len(args) == 1:
        x = args[0]
        if x.val <= 0.0:
            raise ValueError("log_of_non_positive")
        return _Dual(math.log(x.val), x.dot / x.val)
    if name == "log10" and len(args) == 1:
        x = args[0]
        if x.val <= 0.0:
            raise ValueError("log10_of_non_positive")
        return _Dual(math.log10(x.val), x.dot / (x.val * math.log(10.0)))
    if name == "log2" and len(args) == 1:
        x = args[0]
        if x.val <= 0.0:
            raise ValueError("log2_of_non_positive")
        return _Dual(math.log2(x.val), x.dot / (x.val * math.log(2.0)))
    if name == "sin" and len(args) == 1:
        x = args[0]
        return _Dual(math.sin(x.val), math.cos(x.val) * x.dot)
    if name == "cos" and len(args) == 1:
        x = args[0]
        return _Dual(math.cos(x.val), -math.sin(x.val) * x.dot)
    if name == "tan" and len(args) == 1:
        x = args[0]
        c = math.cos(x.val)
        if c == 0.0:
            raise ValueError("tan_singularity")
        return _Dual(math.tan(x.val), x.dot / (c * c))
    if name == "asin" and len(args) == 1:
        x = args[0]
        return _Dual(math.asin(x.val), x.dot / math.sqrt(1.0 - x.val * x.val))
    if name == "acos" and len(args) == 1:
        x = args[0]
        return _Dual(math.acos(x.val), -x.dot / math.sqrt(1.0 - x.val * x.val))
    if name == "atan" and len(args) == 1:
        x = args[0]
        return _Dual(math.atan(x.val), x.dot / (1.0 + x.val * x.val))
    if name == "sinh" and len(args) == 1:
        x = args[0]
        return _Dual(math.sinh(x.val), math.cosh(x.val) * x.dot)
    if name == "cosh" and len(args) == 1:
        x = args[0]
        return _Dual(math.cosh(x.val), math.sinh(x.val) * x.dot)
    if name == "tanh" and len(args) == 1:
        x = args[0]
        ch = math.cosh(x.val)
        return _Dual(math.tanh(x.val), x.dot / (ch * ch))
    if name == "erf" and len(args) == 1:
        x = args[0]
        return _Dual(math.erf(x.val), (2.0 / math.sqrt(math.pi)) * math.exp(-x.val * x.val) * x.dot)
    if name == "erfc" and len(args) == 1:
        x = args[0]
        return _Dual(math.erfc(x.val), -(2.0 / math.sqrt(math.pi)) * math.exp(-x.val * x.val) * x.dot)
    if name == "sigmoid" and len(args) == 1:
        x = args[0]
        s = 1.0 / (1.0 + math.exp(-x.val))
        return _Dual(s, s * (1.0 - s) * x.dot)
    if name == "hypot" and len(args) == 2:
        a, b = args
        h = math.hypot(a.val, b.val)
        if h == 0.0:
            return _Dual(0.0, 0.0)
        return _Dual(h, (a.val * a.dot + b.val * b.dot) / h)
    if name == "min" and len(args) >= 2:
        best = min(args, key=lambda d: d.val)
        tol = 1e-12 * max(1.0, abs(best.val))
        for d in args:
            if abs(d.val - best.val) <= tol and abs(d.dot - best.dot) > 1e-12 * max(1.0, abs(best.dot)):
                raise ValueError("non_differentiable_kink:min")
        return best
    if name == "max" and len(args) >= 2:
        best = max(args, key=lambda d: d.val)
        tol = 1e-12 * max(1.0, abs(best.val))
        for d in args:
            if abs(d.val - best.val) <= tol and abs(d.dot - best.dot) > 1e-12 * max(1.0, abs(best.dot)):
                raise ValueError("non_differentiable_kink:max")
        return best
    raise ValueError(f"unsupported_gum_function:{name}/{len(args)}")


def _eval_dual_ast(node: ast.AST, env: Mapping[str, _Dual]) -> _Dual:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
        v = float(node.value)
        if not math.isfinite(v):
            raise ValueError("non_finite_constant")
        return _Dual(v, 0.0)
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return _Dual(math.pi, 0.0)
        if node.id == "e":
            return _Dual(math.e, 0.0)
        if node.id == "tau":
            return _Dual(math.tau, 0.0)
        if node.id not in env:
            raise ValueError(f"undeclared_symbol:{node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        op = _eval_dual_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return op
        if isinstance(node.op, ast.USub):
            return _Dual(-op.val, -op.dot)
        raise ValueError(f"unsupported_unary:{type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        a = _eval_dual_ast(node.left, env)
        b = _eval_dual_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return _d_add(a, b)
        if isinstance(node.op, ast.Sub):
            return _d_sub(a, b)
        if isinstance(node.op, ast.Mult):
            return _d_mul(a, b)
        if isinstance(node.op, ast.Div):
            return _d_div(a, b)
        if isinstance(node.op, ast.Pow):
            return _d_pow(a, b)
        raise ValueError(f"unsupported_binop:{type(node.op).__name__}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        ev_args = [_eval_dual_ast(a, env) for a in node.args]
        return _d_call(node.func.id, ev_args)
    raise ValueError(f"forbidden_ast_construct:{type(node).__name__}")


def _parse_covariances(
    raw: Optional[Union[Sequence[Sequence[Any]], Mapping[str, NumericLike]]],
    uncertainties: Mapping[str, float],
) -> List[Tuple[str, str, float]]:
    if not raw:
        return []
    pairs: List[Tuple[str, str, float]] = []
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            parts = [p.strip() for p in str(k).replace(":", ",").split(",") if p.strip()]
            if len(parts) != 2:
                raise ValueError(f"invalid covariance pair key: {k!r}")
            pairs.append((parts[0], parts[1], _to_float(v, label=f"cov[{k}]")))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 3:
                raise ValueError("covariance entries must be 3-tuples (var_a, var_b, cov)")
            pairs.append((str(item[0]).strip(), str(item[1]).strip(), _to_float(item[2], label="cov")))
    else:
        raise ValueError("covariances must be sequence of triples or mapping")

    seen: set[Tuple[str, str]] = set()
    normalized: List[Tuple[str, str, float]] = []
    for a, b, cov in pairs:
        if a == b:
            raise ValueError(f"diagonal covariance entry redundant for {a!r}")
        if a not in uncertainties or b not in uncertainties:
            raise ValueError(f"covariance references unknown variable: ({a!r}, {b!r})")
        key = (a, b) if a < b else (b, a)
        if key in seen:
            raise ValueError(f"duplicate covariance entry for {key}")
        seen.add(key)
        bound = uncertainties[a] * uncertainties[b]
        if abs(cov) > bound + 1e-12 * max(1.0, bound):
            raise ValueError(f"cauchy_schwarz_covariance_violation:({a},{b}):|{cov}|>{bound}")
        normalized.append((a, b, cov))
    return normalized


class GUMUncertaintyPropagator:
    """Pure-stdlib JCGM 100 (ISO GUM) symbolic uncertainty & noise-floor gate."""

    @classmethod
    def propagate(
        cls,
        *,
        expr: str,
        values: Mapping[str, NumericLike],
        uncertainties: Mapping[str, NumericLike],
        covariances: Optional[Union[Sequence[Sequence[Any]], Mapping[str, NumericLike]]] = None,
        degrees_of_freedom: Optional[Mapping[str, NumericLike]] = None,
        coverage_k: NumericLike = "2.0",
        baseline_value: Optional[NumericLike] = None,
        baseline_uncertainty: NumericLike = "0.0",
    ) -> Dict[str, Any]:
        text = str(expr or "").strip()
        if not text or len(text) > 4096:
            return {"ok": False, "decision": "deny", "reason": "empty_or_oversized_gum_expression"}
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            return {"ok": False, "decision": "deny", "reason": f"gum_syntax_error:{exc.msg}"}
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            return {"ok": False, "decision": "deny", "reason": "gum_ast_too_large"}

        try:
            vals = {str(k): _to_float(v, label=f"val[{k}]") for k, v in values.items()}
            uncs = {str(k): _to_float(v, label=f"u[{k}]") for k, v in uncertainties.items()}
            for k, u_v in uncs.items():
                if u_v < 0.0:
                    raise ValueError(f"negative_standard_uncertainty:{k}")
                if k not in vals:
                    raise ValueError(f"uncertainty_missing_value:{k}")
            k_cov = _to_float(coverage_k, label="coverage_k")
            if k_cov <= 0.0:
                raise ValueError("coverage_k must be > 0")
            cov_list = _parse_covariances(covariances, uncs)
            dof_map = (
                {str(k): _to_float(v, label=f"dof[{k}]") for k, v in degrees_of_freedom.items()}
                if degrees_of_freedom
                else {}
            )
            for k, nu_i in dof_map.items():
                if nu_i <= 0.0:
                    raise ValueError(f"degrees_of_freedom_must_be_positive:{k}")
            base_val = _to_float(baseline_value, label="baseline_value") if baseline_value is not None else None
            base_unc = _to_float(baseline_uncertainty, label="baseline_uncertainty")
            if base_unc < 0.0:
                raise ValueError("negative_baseline_uncertainty")
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_gum_input:{exc}"}

        sensitivities: Dict[str, float] = {}
        y_hat = 0.0
        try:
            base_env = {k: _Dual(v, 0.0) for k, v in vals.items()}
            y_hat = _eval_dual_ast(tree.body, base_env).val
            for var_name in sorted(uncs.keys()):
                d_env = {k: _Dual(v, 1.0 if k == var_name else 0.0) for k, v in vals.items()}
                sensitivities[var_name] = _eval_dual_ast(tree.body, d_env).dot
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"gum_evaluation_error:{exc}"}

        if not math.isfinite(y_hat):
            return {"ok": False, "decision": "deny", "reason": "non_finite_gum_output"}

        # Check full covariance matrix Sigma for positive semidefiniteness (pivoted LDL^T)
        var_names = sorted(uncs.keys())
        n_cov = len(var_names)
        idx_map = {name: i for i, name in enumerate(var_names)}
        sigma = [[0.0] * n_cov for _ in range(n_cov)]
        for i, name in enumerate(var_names):
            sigma[i][i] = uncs[name] ** 2
        for a, b, cov in cov_list:
            if a in idx_map and b in idx_map:
                ia, ib = idx_map[a], idx_map[b]
                if ia == ib:
                    sigma[ia][ib] = cov
                else:
                    sigma[ia][ib] = cov
                    sigma[ib][ia] = cov
        trace_scale = max(1.0, sum(abs(sigma[i][i]) for i in range(n_cov)))
        psd_tol = -1e-12 * trace_scale
        rem = list(range(n_cov))
        while rem:
            piv = max(rem, key=lambda r: sigma[r][r])
            diag = sigma[piv][piv]
            if diag < psd_tol:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "non_psd_covariance_matrix_negative_variance",
                }
            zero_tol = 1e-12 * trace_scale
            if diag <= zero_tol:
                # PSD with (near-)zero max diagonal => entire remaining Schur complement must be ~0
                if any(abs(sigma[r][c]) > zero_tol for r in rem for c in rem):
                    return {
                        "ok": False,
                        "decision": "deny",
                        "reason": "non_psd_covariance_matrix_negative_variance",
                    }
                break
            rem.remove(piv)
            for r in rem:
                factor = sigma[r][piv] / diag
                for c in rem:
                    sigma[r][c] -= factor * sigma[piv][c]

        var_sum = sum((sensitivities[k] * uncs[k]) ** 2 for k in sensitivities)
        cov_sum = sum(2.0 * sensitivities[a] * sensitivities[b] * cov for a, b, cov in cov_list)
        combined_var = var_sum + cov_sum
        if combined_var < -1e-12 * max(1.0, var_sum):
            return {
                "ok": False,
                "decision": "deny",
                "reason": "non_psd_covariance_matrix_negative_variance",
            }
        u_c = math.sqrt(max(0.0, combined_var))
        u_exp = k_cov * u_c

        nu_eff: Optional[float] = None
        if dof_map and u_c > 0.0:
            denom = 0.0
            for k in sensitivities:
                contrib = (sensitivities[k] * uncs[k]) ** 4
                nu_i = dof_map.get(k)
                if contrib > 0.0 and nu_i is not None:
                    denom += contrib / nu_i
            if denom > 0.0:
                nu_eff = (u_c ** 4) / denom
            else:
                nu_eff = math.inf

        snr_vs_baseline: Optional[float] = None
        if base_val is not None:
            combined_exp = k_cov * math.hypot(u_c, base_unc)
            delta = abs(y_hat - base_val)
            snr_vs_baseline = math.inf if combined_exp == 0.0 and delta > 0.0 else (
                0.0 if combined_exp == 0.0 else delta / combined_exp
            )
            if delta <= combined_exp:
                return {
                    "ok": False,
                    "decision": "deny",
                    "reason": "claimed_effect_within_instrument_expanded_uncertainty",
                    "y_hat": y_hat,
                    "u_combined": u_c,
                    "u_expanded": u_exp,
                    "combined_expanded_with_baseline": combined_exp,
                    "coverage_k": k_cov,
                    "nu_eff": None if (nu_eff is None or math.isinf(nu_eff)) else nu_eff,
                    "sensitivities": sensitivities,
                    "snr_vs_baseline": snr_vs_baseline,
                }

        return {
            "ok": True,
            "decision": "allow",
            "reason": "gum_uncertainty_verified",
            "y_hat": y_hat,
            "u_combined": u_c,
            "u_expanded": u_exp,
            "coverage_k": k_cov,
            "nu_eff": None if (nu_eff is None or math.isinf(nu_eff)) else nu_eff,
            "sensitivities": sensitivities,
            "snr_vs_baseline": snr_vs_baseline,
        }


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0.0 or vy == 0.0:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


class RandomEffectsMetaAnalyzer:
    """DerSimonian-Laird random-effects meta-analysis with Q, I^2, and asymmetry checks."""

    @staticmethod
    def analyze_replications(
        studies: Sequence[Mapping[str, Any]],
        *,
        max_i_squared: NumericLike = "0.75",
        alpha: NumericLike = "0.05",
        min_studies: int = 2,
        allow_heterogeneity_moderator: bool = False,
        max_asymmetry_corr: NumericLike = "0.95",
    ) -> Dict[str, Any]:
        if not isinstance(studies, Sequence) or isinstance(studies, (str, bytes)):
            return {"ok": False, "decision": "deny", "reason": "studies_must_be_sequence"}
        k = len(studies)
        if k < min_studies:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"insufficient_meta_studies:{k}<{min_studies}",
            }
        try:
            max_i2 = _to_float(max_i_squared, label="max_i_squared")
            if not (0.0 <= max_i2 <= 1.0):
                raise ValueError("max_i_squared must be in [0, 1]")
            alp = _to_float(alpha, label="alpha")
            if not (0.0 < alp < 1.0):
                raise ValueError("alpha must be in (0, 1)")
            max_asym = _to_float(max_asymmetry_corr, label="max_asymmetry_corr")
            parsed: List[Tuple[str, float, float, float]] = []
            for idx, st in enumerate(studies):
                if not isinstance(st, Mapping):
                    raise ValueError(f"study[{idx}] must be mapping")
                sid = str(st.get("id") or f"study_{idx + 1}")
                eff = _to_float(st["effect"], label=f"study[{idx}].effect")
                if "se" in st:
                    se = _to_float(st["se"], label=f"study[{idx}].se")
                    if se <= 0.0:
                        raise ValueError(f"study[{idx}].se must be > 0")
                    var = se * se
                elif "variance" in st:
                    var = _to_float(st["variance"], label=f"study[{idx}].variance")
                    if var <= 0.0:
                        raise ValueError(f"study[{idx}].variance must be > 0")
                    se = math.sqrt(var)
                else:
                    raise ValueError(f"study[{idx}] requires 'se' or 'variance'")
                parsed.append((sid, eff, se, var))
        except (KeyError, ValueError) as exc:
            return {"ok": False, "decision": "deny", "reason": f"invalid_meta_study_input:{exc}"}

        ws = [1.0 / var for _sid, _eff, _se, var in parsed]
        sum_w = sum(ws)
        sum_w2 = sum(w * w for w in ws)
        theta_fe = sum(w * eff for w, (_sid, eff, _se, _var) in zip(ws, parsed)) / sum_w
        cochran_q = sum(w * ((eff - theta_fe) ** 2) for w, (_sid, eff, _se, _var) in zip(ws, parsed))
        df = k - 1
        i_squared = max(0.0, (cochran_q - df) / cochran_q) if cochran_q > 0.0 else 0.0
        c_denom = sum_w - (sum_w2 / sum_w)
        tau_sq = max(0.0, (cochran_q - df) / c_denom) if c_denom > 0.0 else 0.0

        w_re = [1.0 / (var + tau_sq) for _sid, _eff, _se, var in parsed]
        sum_w_re = sum(w_re)
        theta_re = sum(w * eff for w, (_sid, eff, _se, _var) in zip(w_re, parsed)) / sum_w_re
        se_re = math.sqrt(1.0 / sum_w_re)
        z = _z_for_alpha(alp)
        ci_low = theta_re - z * se_re
        ci_high = theta_re + z * se_re

        asymmetry_r = _pearson_corr(
            [abs(eff) for _sid, eff, _se, _var in parsed],
            [se for _sid, _eff, se, _var in parsed],
        )

        reasons: List[str] = []
        if ci_low <= 0.0 <= ci_high:
            reasons.append("random_effects_ci_crosses_zero")
        if i_squared > max_i2 and not allow_heterogeneity_moderator:
            reasons.append(f"excessive_replication_heterogeneity_unexplained:I2={i_squared:.4f}>{max_i2:.4f}")
        if asymmetry_r is not None and asymmetry_r >= max_asym and k >= 4:
            reasons.append(f"small_study_winners_curse_asymmetry:r={asymmetry_r:.4f}")

        ok = len(reasons) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "escalate" if (len(reasons) == 1 and "heterogeneity" in reasons[0]) else "deny",
            "reason": "meta_analysis_consistent" if ok else ";".join(reasons),
            "reasons": reasons,
            "k": k,
            "theta_fixed": theta_fe,
            "cochran_q": cochran_q,
            "df": df,
            "i_squared": i_squared,
            "tau_squared": tau_sq,
            "theta_random": theta_re,
            "se_random": se_re,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "asymmetry_corr": asymmetry_r,
        }


__all__ = [
    "GUMUncertaintyPropagator",
    "RandomEffectsMetaAnalyzer",
]
