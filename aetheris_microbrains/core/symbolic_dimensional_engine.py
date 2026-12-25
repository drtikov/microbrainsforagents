"""Symbolic Dimensional AST, Composite SI Parser & Buckingham Pi Engine (pure stdlib).

Zero NumPy, zero SymPy, zero bare ``assert`` statements (all invariants remain
enforced under ``python -O``). Provides exact ``Fraction`` / ``Decimal`` dimensional
and physical invariance verification for autonomous scientific discovery:

  1. :func:`parse_unit_expression`: Recursive-descent composite SI & scientific unit
     grammar supporting SI prefixes (``f``..``P``), rational exponents
     (``m^(1/2)*s^-1``), products/quotients (``J/(mol*K)``), and exact ``Decimal``
     scale conversion factors to coherent SI base units.
  2. :class:`SymbolicEquationVerifier`: Safe ``ast``-based equation type-checker
     propagating ``(DimensionVector, Decimal)`` bottom-up, enforcing additive
     homogeneity, optional scale parity, and a strict **Transcendental
     Dimensionless Firewall** (``exp``, ``log``, ``sin``, ``cos``, ``tanh``, ``erf``,
     and variable exponents require dimensionless arguments).
  3. :class:`BuckinghamPiAnalyzer`: Exact rational Gauss-Jordan RREF over
     ``Fraction`` computing matrix rank, dimensionless ``Pi``-group basis vectors,
     and structural target-dimension span solvability.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .scientific_discovery_engine import DimensionVector, SI_BASES

# Coherent SI base units: (DimensionVector, Decimal scale to coherent SI)
_COHERENT_UNITS: Dict[str, Tuple[DimensionVector, Decimal]] = {
    "1": (DimensionVector(), Decimal("1")),
    "dimensionless": (DimensionVector(), Decimal("1")),
    "rad": (DimensionVector(), Decimal("1")),
    "sr": (DimensionVector(), Decimal("1")),
    "g": (DimensionVector(M=1), Decimal("1e-3")),
    "kg": (DimensionVector(M=1), Decimal("1")),
    "Da": (DimensionVector(M=1), Decimal("1.66053906660e-27")),
    "m": (DimensionVector(L=1), Decimal("1")),
    "L": (DimensionVector(L=3), Decimal("1e-3")),
    "s": (DimensionVector(T=1), Decimal("1")),
    "min": (DimensionVector(T=1), Decimal("60")),
    "h": (DimensionVector(T=1), Decimal("3600")),
    "hr": (DimensionVector(T=1), Decimal("3600")),
    "A": (DimensionVector(I=1), Decimal("1")),
    "K": (DimensionVector(Theta=1), Decimal("1")),
    "mol": (DimensionVector(N=1), Decimal("1")),
    "cd": (DimensionVector(J=1), Decimal("1")),
    "Hz": (DimensionVector(T=-1), Decimal("1")),
    "N": (DimensionVector(M=1, L=1, T=-2), Decimal("1")),
    "Pa": (DimensionVector(M=1, L=-1, T=-2), Decimal("1")),
    "bar": (DimensionVector(M=1, L=-1, T=-2), Decimal("1e5")),
    "atm": (DimensionVector(M=1, L=-1, T=-2), Decimal("101325")),
    "J": (DimensionVector(M=1, L=2, T=-2), Decimal("1")),
    "eV": (DimensionVector(M=1, L=2, T=-2), Decimal("1.602176634e-19")),
    "W": (DimensionVector(M=1, L=2, T=-3), Decimal("1")),
    "C": (DimensionVector(T=1, I=1), Decimal("1")),
    "V": (DimensionVector(M=1, L=2, T=-3, I=-1), Decimal("1")),
    "F": (DimensionVector(M=-1, L=-2, T=4, I=2), Decimal("1")),
    "ohm": (DimensionVector(M=1, L=2, T=-3, I=-2), Decimal("1")),
    "S": (DimensionVector(M=-1, L=-2, T=3, I=2), Decimal("1")),
    "Wb": (DimensionVector(M=1, L=2, T=-2, I=-1), Decimal("1")),
    "T_tesla": (DimensionVector(M=1, T=-2, I=-1), Decimal("1")),
    "H": (DimensionVector(M=1, L=2, T=-2, I=-2), Decimal("1")),
    "M": (DimensionVector(L=-3, N=1), Decimal("1000")),  # mol/L = 1000 mol/m^3
    "M_molar": (DimensionVector(L=-3, N=1), Decimal("1000")),
    "Gy": (DimensionVector(L=2, T=-2), Decimal("1")),
    "Sv": (DimensionVector(L=2, T=-2), Decimal("1")),
    "Bq": (DimensionVector(T=-1), Decimal("1")),
    "kat": (DimensionVector(T=-1, N=1), Decimal("1")),
}

# SI prefixes permitted on prefixable base/derived units (ordered longest-first)
_SI_PREFIXES: Tuple[Tuple[str, Decimal], ...] = (
    ("da", Decimal("1e1")),
    ("f", Decimal("1e-15")),
    ("p", Decimal("1e-12")),
    ("n", Decimal("1e-9")),
    ("u", Decimal("1e-6")),
    ("μ", Decimal("1e-6")),
    ("m", Decimal("1e-3")),
    ("c", Decimal("1e-2")),
    ("d", Decimal("1e-1")),
    ("h", Decimal("1e2")),
    ("k", Decimal("1e3")),
    ("M", Decimal("1e6")),
    ("G", Decimal("1e9")),
    ("T", Decimal("1e12")),
    ("P", Decimal("1e15")),
)

_PREFIXABLE_ROOTS = frozenset(
    {
        "g", "m", "L", "s", "A", "K", "mol", "cd", "Hz", "N", "Pa", "bar",
        "J", "eV", "W", "C", "V", "F", "ohm", "S", "Wb", "H", "M", "Gy", "Sv", "Bq", "kat",
    }
)

_TRANSCENDENTAL_FUNCS = frozenset(
    {
        "exp", "expm1", "log", "ln", "log10", "log2",
        "sin", "cos", "tan", "asin", "acos", "atan",
        "sinh", "cosh", "tanh", "erf", "erfc", "sigmoid",
    }
)
_HOMOGENEOUS_BINARY_FUNCS = frozenset({"min", "max", "hypot"})


@dataclass(frozen=True)
class ScaledDimension:
    """Dimension vector paired with exact ``Decimal`` scale relative to coherent SI."""

    dim: DimensionVector
    scale: Decimal = Decimal("1")

    def multiply(self, other: "ScaledDimension") -> "ScaledDimension":
        return ScaledDimension(self.dim.multiply(other.dim), self.scale * other.scale)

    def divide(self, other: "ScaledDimension") -> "ScaledDimension":
        return ScaledDimension(self.dim.divide(other.dim), self.scale / other.scale)

    def power(self, exp: Fraction) -> "ScaledDimension":
        new_dim = self.dim.power(exp)
        if exp.denominator == 1:
            new_scale = self.scale ** int(exp.numerator)
        else:
            val = float(self.scale) ** (float(exp.numerator) / float(exp.denominator))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("non-finite fractional unit scale")
            new_scale = Decimal(str(val))
        return ScaledDimension(new_dim, new_scale)


_UNIT_TOKEN_RE = re.compile(
    r"\s*(?:(\*\*|\^|\*|/|·|\(|\))|([+-]?\d+)|([A-Za-zμ_][A-Za-z0-9_]*))"
)


def _resolve_atomic_unit(symbol: str) -> ScaledDimension:
    if symbol in _COHERENT_UNITS:
        d, sc = _COHERENT_UNITS[symbol]
        return ScaledDimension(d, sc)
    # Handle trailing integer shorthand like "s2", "m3" used in legacy strings ("m/s2")
    m_trail = re.fullmatch(r"([A-Za-zμ_]+)(-?\d+)", symbol)
    if m_trail:
        base_sym, p_str = m_trail.group(1), m_trail.group(2)
        base_sd = _resolve_atomic_unit(base_sym)
        return base_sd.power(Fraction(int(p_str), 1))
    for pfx, factor in _SI_PREFIXES:
        if symbol.startswith(pfx):
            root = symbol[len(pfx) :]
            if root in _PREFIXABLE_ROOTS and root in _COHERENT_UNITS:
                # Note: "kg" is already in _COHERENT_UNITS; "mg" = 1e-3 * 1e-3 kg = 1e-6 kg
                d, sc = _COHERENT_UNITS[root]
                return ScaledDimension(d, sc * factor)
    raise ValueError(f"unknown SI/scientific unit atom: {symbol!r}")


def _tokenize_unit(expr: str) -> List[Tuple[str, str]]:
    s = str(expr or "").strip()
    if not s:
        raise ValueError("unit expression must be non-empty")
    pos = 0
    tokens: List[Tuple[str, str]] = []
    while pos < len(s):
        m = _UNIT_TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"unexpected character in unit expression {expr!r} at index {pos}")
        op, num, ident = m.group(1), m.group(2), m.group(3)
        if op:
            tokens.append(("OP", "*" if op == "·" else ("^" if op == "**" else op)))
        elif num:
            tokens.append(("NUM", num))
        elif ident:
            tokens.append(("ID", ident))
        pos = m.end()
    return tokens


class _UnitParser:
    def __init__(self, tokens: Sequence[Tuple[str, str]], raw: str) -> None:
        self.tokens = list(tokens)
        self.pos = 0
        self.raw = raw

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected_val: Optional[str] = None) -> Tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"unexpected end of unit expression {self.raw!r}")
        if expected_val is not None and tok[1] != expected_val:
            raise ValueError(f"expected {expected_val!r}, got {tok[1]!r} in {self.raw!r}")
        self.pos += 1
        return tok

    def parse_expr(self) -> ScaledDimension:
        acc = self.parse_power()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
                op = self.consume()[1]
                rhs = self.parse_power()
                acc = acc.multiply(rhs) if op == "*" else acc.divide(rhs)
            else:
                break
        return acc

    def parse_power(self) -> ScaledDimension:
        base = self.parse_primary()
        tok = self.peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "^":
            self.consume("^")
            exp = self.parse_exponent()
            return base.power(exp)
        return base

    def parse_exponent(self) -> Fraction:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"missing exponent in {self.raw!r}")
        if tok == ("OP", "("):
            self.consume("(")
            num_tok = self.consume()
            if num_tok[0] != "NUM":
                raise ValueError(f"exponent numerator must be integer in {self.raw!r}")
            num = int(num_tok[1])
            den = 1
            if self.peek() == ("OP", "/"):
                self.consume("/")
                den_tok = self.consume()
                if den_tok[0] != "NUM" or int(den_tok[1]) == 0:
                    raise ValueError(f"invalid rational exponent denominator in {self.raw!r}")
                den = int(den_tok[1])
            self.consume(")")
            return Fraction(num, den)
        if tok[0] == "NUM":
            return Fraction(int(self.consume()[1]), 1)
        raise ValueError(f"invalid exponent token {tok[1]!r} in {self.raw!r}")

    def parse_primary(self) -> ScaledDimension:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"unexpected end of unit expression {self.raw!r}")
        if tok == ("OP", "("):
            self.consume("(")
            inner = self.parse_expr()
            self.consume(")")
            return inner
        if tok[0] == "NUM":
            val = self.consume()[1]
            if val != "1":
                raise ValueError(f"unexpected numeric literal {val!r} in unit primary of {self.raw!r}")
            return ScaledDimension(DimensionVector(), Decimal("1"))
        if tok[0] == "ID":
            return _resolve_atomic_unit(self.consume()[1])
        raise ValueError(f"unexpected token {tok[1]!r} in {self.raw!r}")


def parse_unit_expression(
    raw: Union[ScaledDimension, DimensionVector, str, Mapping[str, Union[Fraction, int, str]]],
) -> ScaledDimension:
    """Parse a composite SI unit string, exponent mapping, or ``DimensionVector``."""
    if isinstance(raw, ScaledDimension):
        return raw
    if isinstance(raw, DimensionVector):
        return ScaledDimension(raw, Decimal("1"))
    if isinstance(raw, Mapping):
        for k in raw:
            if k not in SI_BASES:
                raise ValueError(f"unknown SI base dimension: {k!r}")
        return ScaledDimension(
            DimensionVector(**{b: raw.get(b, 0) for b in SI_BASES}),
            Decimal("1"),
        )
    if not isinstance(raw, str):
        raise ValueError(f"unsupported unit spec type: {type(raw).__name__}")
    tokens = _tokenize_unit(raw)
    parser = _UnitParser(tokens, raw)
    result = parser.parse_expr()
    if parser.peek() is not None:
        raise ValueError(f"trailing token {parser.peek()!r} in unit expression {raw!r}")
    return result


def _extract_constant_fraction(node: ast.AST) -> Optional[Fraction]:
    """Extract an exact rational constant from an AST exponent if deterministic."""
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, int):
            return Fraction(node.value, 1)
        if isinstance(node.value, float) and math.isfinite(node.value):
            return Fraction(str(node.value)).limit_denominator(10_000)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sub = _extract_constant_fraction(node.operand)
        if sub is not None:
            return sub if isinstance(node.op, ast.UAdd) else -sub
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _extract_constant_fraction(node.left)
        right = _extract_constant_fraction(node.right)
        if left is not None and right is not None and right != 0:
            return left / right
    return None


class _DimensionalASTError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}:{detail}")
        self.code = code
        self.detail = detail


class SymbolicEquationVerifier:
    """Safe AST dimensional & scale verifier for candidate scientific equations."""

    MAX_AST_NODES = 256

    @classmethod
    def _infer_expr(
        cls,
        node: ast.AST,
        env: Mapping[str, ScaledDimension],
        *,
        strict_scale: bool,
    ) -> ScaledDimension:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise _DimensionalASTError("unsupported_constant", repr(node.value))
            if not math.isfinite(float(node.value)):
                raise _DimensionalASTError("non_finite_constant", repr(node.value))
            return ScaledDimension(DimensionVector(), Decimal("1"))

        if isinstance(node, ast.Name):
            if node.id in ("pi", "e", "tau"):
                return ScaledDimension(DimensionVector(), Decimal("1"))
            if node.id not in env:
                raise _DimensionalASTError("undeclared_symbol", node.id)
            return env[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return cls._infer_expr(node.operand, env, strict_scale=strict_scale)

        if isinstance(node, ast.BinOp):
            left = cls._infer_expr(node.left, env, strict_scale=strict_scale)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                right = cls._infer_expr(node.right, env, strict_scale=strict_scale)
                if left.dim != right.dim:
                    raise _DimensionalASTError(
                        "additive_dimension_mismatch",
                        f"{left.dim}!={right.dim}",
                    )
                if strict_scale and left.scale != right.scale:
                    raise _DimensionalASTError(
                        "additive_scale_mismatch",
                        f"{left.scale}!={right.scale}",
                    )
                return left
            if isinstance(node.op, ast.Mult):
                right = cls._infer_expr(node.right, env, strict_scale=strict_scale)
                return left.multiply(right)
            if isinstance(node.op, ast.Div):
                right = cls._infer_expr(node.right, env, strict_scale=strict_scale)
                return left.divide(right)
            if isinstance(node.op, ast.Pow):
                const_exp = _extract_constant_fraction(node.right)
                right = cls._infer_expr(node.right, env, strict_scale=strict_scale)
                if not right.dim.is_dimensionless():
                    raise _DimensionalASTError(
                        "exponent_not_dimensionless",
                        str(right.dim),
                    )
                if const_exp is not None:
                    return left.power(const_exp)
                if not left.dim.is_dimensionless():
                    raise _DimensionalASTError(
                        "variable_exponent_requires_dimensionless_base",
                        str(left.dim),
                    )
                return ScaledDimension(DimensionVector(), Decimal("1"))
            raise _DimensionalASTError("unsupported_binary_operator", type(node.op).__name__)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise _DimensionalASTError("forbidden_call_syntax", ast.dump(node.func))
            fname = node.func.id
            args = [cls._infer_expr(a, env, strict_scale=strict_scale) for a in node.args]
            if fname == "sqrt" and len(args) == 1:
                return args[0].power(Fraction(1, 2))
            if fname == "cbrt" and len(args) == 1:
                return args[0].power(Fraction(1, 3))
            if fname == "abs" and len(args) == 1:
                return args[0]
            if fname in _HOMOGENEOUS_BINARY_FUNCS and len(args) >= 2:
                ref = args[0]
                for other in args[1:]:
                    if other.dim != ref.dim:
                        raise _DimensionalASTError(
                            "function_argument_dimension_mismatch",
                            f"{fname}:{ref.dim}!={other.dim}",
                        )
                    if strict_scale and other.scale != ref.scale:
                        raise _DimensionalASTError(
                            "function_argument_scale_mismatch",
                            f"{fname}:{ref.scale}!={other.scale}",
                        )
                return ref
            if fname in _TRANSCENDENTAL_FUNCS and len(args) == 1:
                if not args[0].dim.is_dimensionless():
                    raise _DimensionalASTError(
                        "transcendental_argument_not_dimensionless",
                        f"{fname}({args[0].dim})",
                    )
                return ScaledDimension(DimensionVector(), Decimal("1"))
            raise _DimensionalASTError("unsupported_function", f"{fname}/{len(args)}")

        raise _DimensionalASTError("forbidden_ast_construct", type(node).__name__)

    @classmethod
    def verify_symbolic_equation(
        cls,
        *,
        lhs_unit: Union[ScaledDimension, DimensionVector, str, Mapping[str, Any]],
        rhs_expr: str,
        symbol_units: Mapping[str, Union[ScaledDimension, DimensionVector, str, Mapping[str, Any]]],
        strict_scale: bool = False,
    ) -> Dict[str, Any]:
        """Type-check a symbolic right-hand-side equation against ``lhs_unit``."""
        try:
            lhs_sd = parse_unit_expression(lhs_unit)
            env = {str(k): parse_unit_expression(v) for k, v in symbol_units.items()}
        except ValueError as exc:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"invalid_unit_declaration:{exc}",
            }

        expr_text = str(rhs_expr or "").strip()
        if not expr_text or len(expr_text) > 4096:
            return {
                "ok": False,
                "decision": "deny",
                "reason": "empty_or_oversized_symbolic_expression",
            }
        try:
            tree = ast.parse(expr_text, mode="eval")
        except SyntaxError as exc:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"symbolic_syntax_error:{exc.msg}",
            }
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > cls.MAX_AST_NODES:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"symbolic_ast_too_large:{node_count}>{cls.MAX_AST_NODES}",
            }

        try:
            rhs_sd = cls._infer_expr(tree.body, env, strict_scale=strict_scale)
        except _DimensionalASTError as exc:
            return {
                "ok": False,
                "decision": "deny",
                "code": exc.code,
                "reason": f"{exc.code}:{exc.detail}",
            }
        except ValueError as exc:
            return {
                "ok": False,
                "decision": "deny",
                "reason": f"symbolic_dimension_error:{exc}",
            }

        if lhs_sd.dim != rhs_sd.dim:
            return {
                "ok": False,
                "decision": "deny",
                "code": "lhs_rhs_dimension_mismatch",
                "reason": f"lhs_rhs_dimension_mismatch:{lhs_sd.dim}!={rhs_sd.dim}",
                "lhs_dim": str(lhs_sd.dim),
                "rhs_dim": str(rhs_sd.dim),
            }
        if strict_scale and lhs_sd.scale != rhs_sd.scale:
            return {
                "ok": False,
                "decision": "deny",
                "code": "lhs_rhs_scale_mismatch",
                "reason": f"lhs_rhs_scale_mismatch:{lhs_sd.scale}!={rhs_sd.scale}",
                "lhs_dim": str(lhs_sd.dim),
                "rhs_dim": str(rhs_sd.dim),
            }
        return {
            "ok": True,
            "decision": "allow",
            "reason": "symbolic_equation_dimensionally_homogeneous",
            "lhs_dim": str(lhs_sd.dim),
            "rhs_dim": str(rhs_sd.dim),
            "lhs_scale": str(lhs_sd.scale),
            "rhs_scale": str(rhs_sd.scale),
        }

    @classmethod
    def check_regime_limits(
        cls,
        rhs_expr: str,
        regimes: Sequence[Mapping[str, Any]],
        *,
        must_be_non_negative: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a verified symbolic expression at physical boundary regimes."""
        safe_funcs: Dict[str, Any] = {
            "exp": math.exp,
            "expm1": math.expm1,
            "log": math.log,
            "ln": math.log,
            "log10": math.log10,
            "log2": math.log2,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
            "erf": math.erf,
            "erfc": math.erfc,
            "sigmoid": lambda x: 1.0 / (1.0 + math.exp(-x)),
            "sqrt": math.sqrt,
            "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
            "abs": abs,
            "min": min,
            "max": max,
            "hypot": math.hypot,
            "pi": math.pi,
            "e": math.e,
            "tau": math.tau,
        }
        try:
            tree = ast.parse(str(rhs_expr or "").strip(), mode="eval")
        except SyntaxError as exc:
            return {"ok": False, "decision": "deny", "reason": f"symbolic_syntax_error:{exc.msg}"}

        def _eval_node(node: ast.AST, vals: Mapping[str, float]) -> float:
            if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.Name):
                if node.id in vals:
                    return float(vals[node.id])
                if node.id in safe_funcs and isinstance(safe_funcs[node.id], float):
                    return float(safe_funcs[node.id])
                raise ValueError(f"missing_regime_value:{node.id}")
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = _eval_node(node.operand, vals)
                return v if isinstance(node.op, ast.UAdd) else -v
            if isinstance(node, ast.BinOp):
                a = _eval_node(node.left, vals)
                b = _eval_node(node.right, vals)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    return a / b
                if isinstance(node.op, ast.Pow):
                    res = a ** b
                    if isinstance(res, complex):
                        raise ValueError("complex_domain_violation")
                    return float(res)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
                fn = safe_funcs.get(node.func.id)
                if callable(fn):
                    ev_args = [_eval_node(arg, vals) for arg in node.args]
                    return float(fn(*ev_args))
            raise ValueError(f"unsupported_node:{type(node).__name__}")

        violations: List[Dict[str, Any]] = []
        outputs: List[float] = []
        for idx, reg in enumerate(regimes):
            if not isinstance(reg, Mapping):
                violations.append({"regime_index": idx, "reason": "non_mapping_regime"})
                continue
            vals: Dict[str, float] = {}
            try:
                for k, v in reg.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        raise ValueError(f"invalid_regime_input:{k}")
                    vals[str(k)] = float(v)
                out = _eval_node(tree.body, vals)
            except (ZeroDivisionError, OverflowError, ValueError) as exc:
                violations.append({"regime_index": idx, "reason": f"regime_singularity_or_domain_error:{exc}"})
                continue
            if not math.isfinite(out):
                violations.append({"regime_index": idx, "reason": "non_finite_regime_output"})
                continue
            if must_be_non_negative and out < -1e-12:
                violations.append({"regime_index": idx, "reason": f"negative_physical_quantity:{out}"})
                continue
            outputs.append(out)

        ok = len(violations) == 0
        return {
            "ok": ok,
            "decision": "allow" if ok else "deny",
            "reason": "physical_regimes_valid" if ok else violations[0]["reason"],
            "violations": violations,
            "outputs": outputs,
        }


def _rref_fraction_matrix(
    mat: Sequence[Sequence[Fraction]],
) -> Tuple[List[List[Fraction]], Tuple[int, ...]]:
    """Exact Gauss-Jordan RREF over ``Fraction`` returning ``(rref_rows, pivot_cols)``."""
    rows = [[Fraction(x) for x in r] for r in mat]
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    pivot_cols: List[int] = []
    r_idx = 0
    for c_idx in range(n_cols):
        if r_idx >= n_rows:
            break
        piv = None
        for cand in range(r_idx, n_rows):
            if rows[cand][c_idx] != 0:
                piv = cand
                break
        if piv is None:
            continue
        rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
        piv_val = rows[r_idx][c_idx]
        rows[r_idx] = [v / piv_val for v in rows[r_idx]]
        for other in range(n_rows):
            if other != r_idx and rows[other][c_idx] != 0:
                factor = rows[other][c_idx]
                rows[other] = [
                    rows[other][j] - factor * rows[r_idx][j]
                    for j in range(n_cols)
                ]
        pivot_cols.append(c_idx)
        r_idx += 1
    return rows, tuple(pivot_cols)


class BuckinghamPiAnalyzer:
    """Exact rational Buckingham Pi dimensionless basis & span analyzer."""

    @staticmethod
    def analyze(
        *,
        target_unit: Union[ScaledDimension, DimensionVector, str, Mapping[str, Any]],
        variable_units: Mapping[str, Union[ScaledDimension, DimensionVector, str, Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        if not isinstance(variable_units, Mapping) or not variable_units:
            raise ValueError("variable_units must be a non-empty mapping")
        target_sd = parse_unit_expression(target_unit)
        var_names = list(variable_units.keys())
        var_sds = [parse_unit_expression(variable_units[k]) for k in var_names]

        k = len(var_names)
        # 7 x k dimensional matrix D over Q
        d_mat: List[List[Fraction]] = [
            [getattr(var_sds[col].dim, base) for col in range(k)]
            for base in SI_BASES
        ]
        rref_d, pivots = _rref_fraction_matrix(d_mat)
        rank = len(pivots)
        pivot_set = set(pivots)
        free_cols = [c for c in range(k) if c not in pivot_set]

        # Build canonical nullspace basis (one Pi group per free column)
        pi_groups: List[Dict[str, str]] = []
        for f_col in free_cols:
            vec = [Fraction(0) for _ in range(k)]
            vec[f_col] = Fraction(1)
            for r_pos, p_col in enumerate(pivots):
                vec[p_col] = -rref_d[r_pos][f_col]
            pi_groups.append(
                {var_names[i]: str(vec[i]) for i in range(k) if vec[i] != 0}
            )

        # Check whether target_sd.dim lies in colspan_Q(D): rank([D | b]) == rank(D)
        if target_sd.dim.is_dimensionless():
            target_in_span = True
        else:
            aug: List[List[Fraction]] = [
                [*d_mat[row_i], getattr(target_sd.dim, base)]
                for row_i, base in enumerate(SI_BASES)
            ]
            _, aug_pivots = _rref_fraction_matrix(aug)
            target_in_span = (len(aug_pivots) == rank) and (k not in aug_pivots)

        return {
            "ok": target_in_span,
            "decision": "allow" if target_in_span else "deny",
            "reason": (
                "buckingham_pi_target_spanned"
                if target_in_span
                else f"target_dimension_outside_explanatory_span:{target_sd.dim}"
            ),
            "num_variables": k,
            "dimensional_rank": rank,
            "num_pi_groups": len(pi_groups),
            "target_in_span": target_in_span,
            "pi_groups": pi_groups,
        }


__all__ = [
    "BuckinghamPiAnalyzer",
    "ScaledDimension",
    "SymbolicEquationVerifier",
    "parse_unit_expression",
]
