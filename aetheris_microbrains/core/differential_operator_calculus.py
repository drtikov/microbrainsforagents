"""Differential PDE/ODE Operator Calculus & Affine Offset-Unit Firewall (pure stdlib).

Zero NumPy, zero SymPy, zero bare ``assert`` statements (all invariants remain
active under ``python -O``). Extends :mod:`symbolic_dimensional_engine` with:

  1. :data:`AFFINE_UNITS` and :class:`TypedDimension`: separates affine point
     units (``degC``, ``celsius``, ``degF``, ``barg``, ``psig``) from linear
     difference/ratio units and tracks tensor rank (``0`` scalar, ``1`` vector,
     ``2`` rank-2 tensor).
  2. :class:`DifferentialEquationVerifier`: safe ``ast``-based verifier for
     ``diff``, ``pdiff``, ``grad``, ``div``, ``curl``, ``laplacian``,
     ``integral``, ``dot``, ``to_kelvin``, and ``to_abs_pa``, enforcing:
       - Affine offset-unit firewall (blocking raw ``degC``/``barg`` in
         multiplicative/power/transcendental laws unless explicitly converted;
         allowing ``degC - degC -> K`` and ``diff(degC, t) -> K/s``).
       - Tensor-rank homogeneity (blocking scalar + vector additions, scalar
         arguments to ``div``/``curl``/``dot``).
       - Conservation PDE coupling (:meth:`verify_conservation_pde`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .scientific_discovery_engine import DimensionVector
from .symbolic_dimensional_engine import (
    ScaledDimension,
    _TRANSCENDENTAL_FUNCS,
    _extract_constant_fraction,
    parse_unit_expression,
)

# Affine unit name -> (canonical_linear_base_unit, base_dim, diff_scale_to_si, offset_desc)
AFFINE_UNITS: Dict[str, Tuple[str, DimensionVector, Decimal, str]] = {
    "degC": ("K", DimensionVector(Theta=1), Decimal("1"), "+273.15 K"),
    "celsius": ("K", DimensionVector(Theta=1), Decimal("1"), "+273.15 K"),
    "degF": ("K", DimensionVector(Theta=1), Decimal("5") / Decimal("9"), "(x+459.67)*5/9 K"),
    "barg": ("Pa", DimensionVector(M=1, L=-1, T=-2), Decimal("100000"), "x*100000+101325 Pa"),
    "psig": ("Pa", DimensionVector(M=1, L=-1, T=-2), Decimal("6894.757293168"), "x*6894.757293168+101325 Pa"),
}

_TEMP_AFFINE_UNITS = frozenset({"degC", "celsius", "degF"})
_PRESS_AFFINE_UNITS = frozenset({"barg", "psig"})
_HOMOGENEOUS_FUNCS = frozenset({"min", "max", "hypot"})


class _DifferentialASTError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}:{detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class TypedDimension:
    """Dimension vector with scale, tensor rank (0..2), and optional affine origin."""

    dim: DimensionVector
    scale: Decimal = Decimal("1")
    rank: int = 0
    affine_origin: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank not in (0, 1, 2):
            raise ValueError(f"tensor rank must be 0, 1, or 2; got {self.rank!r}")
        if self.affine_origin is not None and self.affine_origin not in AFFINE_UNITS:
            raise ValueError(f"unknown affine unit origin: {self.affine_origin!r}")

    @property
    def is_affine(self) -> bool:
        return self.affine_origin is not None

    def as_linear(self) -> "TypedDimension":
        return TypedDimension(dim=self.dim, scale=self.scale, rank=self.rank, affine_origin=None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dim": str(self.dim),
            "scale": str(self.scale),
            "rank": self.rank,
            "affine_origin": self.affine_origin,
        }


def parse_typed_unit(
    raw: Union[TypedDimension, ScaledDimension, DimensionVector, str, Mapping[str, Any]],
) -> TypedDimension:
    """Parse a unit spec into :class:`TypedDimension` with optional ``rank`` and affine tag."""
    if isinstance(raw, TypedDimension):
        return raw
    if isinstance(raw, ScaledDimension):
        return TypedDimension(dim=raw.dim, scale=raw.scale, rank=0, affine_origin=None)
    if isinstance(raw, DimensionVector):
        return TypedDimension(dim=raw, scale=Decimal("1"), rank=0, affine_origin=None)
    if isinstance(raw, Mapping):
        if "unit" in raw or "dim" in raw:
            rank = raw.get("rank", 0)
            if isinstance(rank, bool) or not isinstance(rank, int) or rank not in (0, 1, 2):
                raise ValueError(f"invalid tensor rank: {rank!r}")
            unit_val = raw.get("unit", raw.get("dim"))
            td = parse_typed_unit(unit_val)
            return TypedDimension(
                dim=td.dim,
                scale=td.scale,
                rank=rank,
                affine_origin=td.affine_origin,
            )
        sd = parse_unit_expression(raw)
        return TypedDimension(dim=sd.dim, scale=sd.scale, rank=0, affine_origin=None)
    if isinstance(raw, str):
        tok = raw.strip()
        if tok in AFFINE_UNITS:
            _base, dim, diff_scale, _desc = AFFINE_UNITS[tok]
            return TypedDimension(dim=dim, scale=diff_scale, rank=0, affine_origin=tok)
        sd = parse_unit_expression(tok)
        return TypedDimension(dim=sd.dim, scale=sd.scale, rank=0, affine_origin=None)
    raise ValueError(f"unsupported typed unit spec: {type(raw).__name__}")


def _extract_order_int(node: ast.AST) -> int:
    frac = _extract_constant_fraction(node)
    if frac is None or frac.denominator != 1 or frac.numerator < 1 or frac.numerator > 8:
        raise _DifferentialASTError("invalid_derivative_order", "order must be integer in 1..8")
    return int(frac.numerator)


def _check_not_affine_for_mult(td: TypedDimension, op_label: str) -> None:
    if td.is_affine:
        raise _DifferentialASTError(
            "affine_offset_unit_in_multiplicative_law",
            f"{op_label}({td.affine_origin})",
        )


def _scale_power(scale: Decimal, exp: Fraction) -> Decimal:
    if exp.denominator == 1:
        return scale ** int(exp.numerator)
    val = float(scale) ** (float(exp.numerator) / float(exp.denominator))
    if not math.isfinite(val) or val <= 0.0:
        raise _DifferentialASTError("non_finite_unit_scale", f"{scale}^{exp}")
    return Decimal(str(val))


def _multiply_typed(left: TypedDimension, right: TypedDimension, op_label: str = "mul") -> TypedDimension:
    _check_not_affine_for_mult(left, op_label)
    _check_not_affine_for_mult(right, op_label)
    new_rank = left.rank + right.rank
    if new_rank > 2:
        raise _DifferentialASTError("tensor_rank_exceeds_supported_order", f"{left.rank}+{right.rank}>2")
    return TypedDimension(
        dim=left.dim.multiply(right.dim),
        scale=left.scale * right.scale,
        rank=new_rank,
        affine_origin=None,
    )


def _divide_typed(left: TypedDimension, right: TypedDimension, op_label: str = "div") -> TypedDimension:
    _check_not_affine_for_mult(left, op_label)
    _check_not_affine_for_mult(right, op_label)
    if right.rank != 0:
        raise _DifferentialASTError("division_by_non_scalar_tensor", f"rank={right.rank}")
    return TypedDimension(
        dim=left.dim.divide(right.dim),
        scale=left.scale / right.scale,
        rank=left.rank,
        affine_origin=None,
    )


class DifferentialEquationVerifier:
    """AST type-checker for ODEs, PDEs, vector calculus, integrals, and affine units."""

    MAX_AST_NODES = 384

    @classmethod
    def _infer(
        cls,
        node: ast.AST,
        env: Mapping[str, TypedDimension],
        *,
        strict_scale: bool,
    ) -> TypedDimension:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise _DifferentialASTError("unsupported_constant", repr(node.value))
            if not math.isfinite(float(node.value)):
                raise _DifferentialASTError("non_finite_constant", repr(node.value))
            return TypedDimension(DimensionVector(), Decimal("1"), rank=0)

        if isinstance(node, ast.Name):
            if node.id in ("pi", "e", "tau"):
                return TypedDimension(DimensionVector(), Decimal("1"), rank=0)
            if node.id not in env:
                raise _DifferentialASTError("undeclared_symbol", node.id)
            return env[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = cls._infer(node.operand, env, strict_scale=strict_scale)
            if isinstance(node.op, ast.USub) and operand.is_affine:
                raise _DifferentialASTError(
                    "affine_offset_unit_in_multiplicative_law",
                    f"neg({operand.affine_origin})",
                )
            return operand

        if isinstance(node, ast.BinOp):
            left = cls._infer(node.left, env, strict_scale=strict_scale)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                right = cls._infer(node.right, env, strict_scale=strict_scale)
                if left.rank != right.rank:
                    raise _DifferentialASTError(
                        "tensor_rank_mismatch",
                        f"{left.rank}!={right.rank}",
                    )
                if left.dim != right.dim:
                    raise _DifferentialASTError(
                        "additive_dimension_mismatch",
                        f"{left.dim}!={right.dim}",
                    )
                if strict_scale and left.scale != right.scale:
                    raise _DifferentialASTError(
                        "additive_scale_mismatch",
                        f"{left.scale}!={right.scale}",
                    )
                # Affine offset algebra
                if isinstance(node.op, ast.Sub):
                    if left.is_affine and right.is_affine:
                        if left.affine_origin != right.affine_origin and strict_scale:
                            raise _DifferentialASTError(
                                "affine_origin_mismatch",
                                f"{left.affine_origin}!={right.affine_origin}",
                            )
                        if AFFINE_UNITS[left.affine_origin][0] != AFFINE_UNITS[right.affine_origin][0]:
                            raise _DifferentialASTError(
                                "affine_origin_mismatch",
                                f"{left.affine_origin}!={right.affine_origin}",
                            )
                        # T_a - T_b is a linear temperature/pressure difference!
                        return TypedDimension(dim=left.dim, scale=left.scale, rank=left.rank, affine_origin=None)
                    if left.is_affine and not right.is_affine:
                        return left
                    if not left.is_affine and right.is_affine:
                        raise _DifferentialASTError(
                            "affine_offset_unit_in_additive_law",
                            f"linear-{right.affine_origin}",
                        )
                    return left
                # Addition
                if left.is_affine and right.is_affine:
                    raise _DifferentialASTError(
                        "affine_offset_unit_addition_forbidden",
                        f"{left.affine_origin}+{right.affine_origin}",
                    )
                if left.is_affine:
                    return left
                if right.is_affine:
                    return right
                return left

            if isinstance(node.op, ast.Mult):
                right = cls._infer(node.right, env, strict_scale=strict_scale)
                return _multiply_typed(left, right, "mul")

            if isinstance(node.op, ast.Div):
                right = cls._infer(node.right, env, strict_scale=strict_scale)
                return _divide_typed(left, right, "div")

            if isinstance(node.op, ast.Pow):
                _check_not_affine_for_mult(left, "pow")
                if left.rank != 0:
                    raise _DifferentialASTError("power_requires_scalar", f"rank={left.rank}")
                const_exp = _extract_constant_fraction(node.right)
                right = cls._infer(node.right, env, strict_scale=strict_scale)
                _check_not_affine_for_mult(right, "pow_exp")
                if right.rank != 0 or not right.dim.is_dimensionless():
                    raise _DifferentialASTError("exponent_not_dimensionless", str(right.dim))
                if const_exp is not None:
                    return TypedDimension(
                        dim=left.dim.power(const_exp),
                        scale=_scale_power(left.scale, const_exp),
                        rank=0,
                    )
                if not left.dim.is_dimensionless():
                    raise _DifferentialASTError(
                        "variable_exponent_requires_dimensionless_base",
                        str(left.dim),
                    )
                return TypedDimension(DimensionVector(), Decimal("1"), rank=0)

            raise _DifferentialASTError("unsupported_binary_operator", type(node.op).__name__)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise _DifferentialASTError("forbidden_call_syntax", ast.dump(node.func))
            fname = node.func.id

            # Explicit affine conversions
            if fname == "to_kelvin" and len(node.args) == 1:
                arg = cls._infer(node.args[0], env, strict_scale=strict_scale)
                if arg.dim != DimensionVector(Theta=1):
                    raise _DifferentialASTError("to_kelvin_requires_temperature", str(arg.dim))
                return TypedDimension(dim=DimensionVector(Theta=1), scale=Decimal("1"), rank=arg.rank, affine_origin=None)

            if fname == "to_abs_pa" and len(node.args) == 1:
                arg = cls._infer(node.args[0], env, strict_scale=strict_scale)
                if arg.dim != DimensionVector(M=1, L=-1, T=-2):
                    raise _DifferentialASTError("to_abs_pa_requires_pressure", str(arg.dim))
                return TypedDimension(
                    dim=DimensionVector(M=1, L=-1, T=-2),
                    scale=Decimal("1"),
                    rank=arg.rank,
                    affine_origin=None,
                )

            # Differential operators: diff(u, x[, n]) / pdiff(u, x[, n])
            if fname in ("diff", "pdiff") and len(node.args) in (2, 3):
                u_td = cls._infer(node.args[0], env, strict_scale=strict_scale)
                x_td = cls._infer(node.args[1], env, strict_scale=strict_scale)
                if x_td.rank != 0:
                    raise _DifferentialASTError("differential_coord_must_be_scalar", f"rank={x_td.rank}")
                order = _extract_order_int(node.args[2]) if len(node.args) == 3 else 1
                # Derivative strips affine offset cleanly: d(degC)/dt -> K/s
                u_lin = u_td.as_linear()
                x_lin = x_td.as_linear()
                denom_dim = x_lin.dim.power(Fraction(order, 1))
                denom_scale = x_lin.scale ** order
                return TypedDimension(
                    dim=u_lin.dim.divide(denom_dim),
                    scale=u_lin.scale / denom_scale,
                    rank=u_lin.rank,
                    affine_origin=None,
                )

            # Vector calculus: grad(phi, coord)
            if fname == "grad" and len(node.args) == 2:
                phi = cls._infer(node.args[0], env, strict_scale=strict_scale)
                coord = cls._infer(node.args[1], env, strict_scale=strict_scale)
                if coord.rank != 0:
                    raise _DifferentialASTError("grad_coord_must_be_scalar", f"rank={coord.rank}")
                if phi.rank >= 2:
                    raise _DifferentialASTError("grad_tensor_rank_exceeds_supported_order", f"rank={phi.rank}")
                phi_lin = phi.as_linear()
                coord_lin = coord.as_linear()
                return TypedDimension(
                    dim=phi_lin.dim.divide(coord_lin.dim),
                    scale=phi_lin.scale / coord_lin.scale,
                    rank=phi_lin.rank + 1,
                    affine_origin=None,
                )

            # div(flux, coord): rank 1 -> 0 (or rank 2 -> 1)
            if fname == "div" and len(node.args) == 2:
                flux = cls._infer(node.args[0], env, strict_scale=strict_scale)
                coord = cls._infer(node.args[1], env, strict_scale=strict_scale)
                if flux.rank == 0:
                    raise _DifferentialASTError("divergence_requires_vector_field", "rank=0")
                if coord.rank != 0:
                    raise _DifferentialASTError("div_coord_must_be_scalar", f"rank={coord.rank}")
                flux_lin = flux.as_linear()
                coord_lin = coord.as_linear()
                return TypedDimension(
                    dim=flux_lin.dim.divide(coord_lin.dim),
                    scale=flux_lin.scale / coord_lin.scale,
                    rank=flux_lin.rank - 1,
                    affine_origin=None,
                )

            # curl(vec, coord): rank 1 -> 1
            if fname == "curl" and len(node.args) == 2:
                vec = cls._infer(node.args[0], env, strict_scale=strict_scale)
                coord = cls._infer(node.args[1], env, strict_scale=strict_scale)
                if vec.rank != 1:
                    raise _DifferentialASTError("curl_requires_vector_field", f"rank={vec.rank}")
                if coord.rank != 0:
                    raise _DifferentialASTError("curl_coord_must_be_scalar", f"rank={coord.rank}")
                vec_lin = vec.as_linear()
                coord_lin = coord.as_linear()
                return TypedDimension(
                    dim=vec_lin.dim.divide(coord_lin.dim),
                    scale=vec_lin.scale / coord_lin.scale,
                    rank=1,
                    affine_origin=None,
                )

            # laplacian(u, coord): preserves rank (0 or 1), divides by coord^2
            if fname == "laplacian" and len(node.args) == 2:
                u_td = cls._infer(node.args[0], env, strict_scale=strict_scale)
                coord = cls._infer(node.args[1], env, strict_scale=strict_scale)
                if coord.rank != 0:
                    raise _DifferentialASTError("laplacian_coord_must_be_scalar", f"rank={coord.rank}")
                u_lin = u_td.as_linear()
                coord_lin = coord.as_linear()
                return TypedDimension(
                    dim=u_lin.dim.divide(coord_lin.dim.power(2)),
                    scale=u_lin.scale / (coord_lin.scale ** 2),
                    rank=u_lin.rank,
                    affine_origin=None,
                )

            # integral(integrand, measure)
            if fname == "integral" and len(node.args) == 2:
                integrand = cls._infer(node.args[0], env, strict_scale=strict_scale)
                measure = cls._infer(node.args[1], env, strict_scale=strict_scale)
                _check_not_affine_for_mult(integrand, "integral")
                _check_not_affine_for_mult(measure, "integral_measure")
                if measure.rank != 0:
                    raise _DifferentialASTError("integral_measure_must_be_scalar", f"rank={measure.rank}")
                return TypedDimension(
                    dim=integrand.dim.multiply(measure.dim),
                    scale=integrand.scale * measure.scale,
                    rank=integrand.rank,
                    affine_origin=None,
                )

            # dot(a, b): rank 1 * rank 1 -> rank 0
            if fname == "dot" and len(node.args) == 2:
                a = cls._infer(node.args[0], env, strict_scale=strict_scale)
                b = cls._infer(node.args[1], env, strict_scale=strict_scale)
                _check_not_affine_for_mult(a, "dot")
                _check_not_affine_for_mult(b, "dot")
                if a.rank != 1 or b.rank != 1:
                    raise _DifferentialASTError("dot_requires_vector_fields", f"ranks=({a.rank},{b.rank})")
                return TypedDimension(
                    dim=a.dim.multiply(b.dim),
                    scale=a.scale * b.scale,
                    rank=0,
                    affine_origin=None,
                )

            # Standard scalar/homogeneous functions
            args = [cls._infer(a, env, strict_scale=strict_scale) for a in node.args]
            if fname == "sqrt" and len(args) == 1:
                _check_not_affine_for_mult(args[0], "sqrt")
                if args[0].rank != 0:
                    raise _DifferentialASTError("sqrt_requires_scalar", f"rank={args[0].rank}")
                return TypedDimension(
                    dim=args[0].dim.power(Fraction(1, 2)),
                    scale=_scale_power(args[0].scale, Fraction(1, 2)),
                    rank=0,
                )
            if fname == "cbrt" and len(args) == 1:
                _check_not_affine_for_mult(args[0], "cbrt")
                if args[0].rank != 0:
                    raise _DifferentialASTError("cbrt_requires_scalar", f"rank={args[0].rank}")
                return TypedDimension(
                    dim=args[0].dim.power(Fraction(1, 3)),
                    scale=_scale_power(args[0].scale, Fraction(1, 3)),
                    rank=0,
                )
            if fname == "abs" and len(args) == 1:
                _check_not_affine_for_mult(args[0], "abs")
                return args[0]
            if fname in _HOMOGENEOUS_FUNCS and len(args) >= 2:
                ref = args[0]
                for other in args[1:]:
                    if other.rank != ref.rank:
                        raise _DifferentialASTError("tensor_rank_mismatch", f"{fname}:{ref.rank}!={other.rank}")
                    if other.dim != ref.dim:
                        raise _DifferentialASTError(
                            "function_argument_dimension_mismatch",
                            f"{fname}:{ref.dim}!={other.dim}",
                        )
                    if strict_scale and other.scale != ref.scale:
                        raise _DifferentialASTError(
                            "function_argument_scale_mismatch",
                            f"{fname}:{ref.scale}!={other.scale}",
                        )
                return ref
            if fname in _TRANSCENDENTAL_FUNCS and len(args) == 1:
                _check_not_affine_for_mult(args[0], fname)
                if args[0].rank != 0:
                    raise _DifferentialASTError("transcendental_requires_scalar", f"{fname}(rank={args[0].rank})")
                if not args[0].dim.is_dimensionless():
                    raise _DifferentialASTError(
                        "transcendental_argument_not_dimensionless",
                        f"{fname}({args[0].dim})",
                    )
                return TypedDimension(DimensionVector(), Decimal("1"), rank=0)

            raise _DifferentialASTError("unsupported_function", f"{fname}/{len(args)}")

        raise _DifferentialASTError("forbidden_ast_construct", type(node).__name__)

    @classmethod
    def _parse_and_infer(
        cls,
        expr: str,
        env: Mapping[str, TypedDimension],
        *,
        strict_scale: bool,
    ) -> TypedDimension:
        text = str(expr or "").strip()
        if not text or len(text) > 4096:
            raise _DifferentialASTError("empty_or_oversized_expression", "invalid length")
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise _DifferentialASTError("syntax_error", str(exc.msg)) from exc
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > cls.MAX_AST_NODES:
            raise _DifferentialASTError("ast_too_large", f"{node_count}>{cls.MAX_AST_NODES}")
        return cls._infer(tree.body, env, strict_scale=strict_scale)

    @classmethod
    def verify_differential_equation(
        cls,
        *,
        lhs_expr: str,
        rhs_expr: str,
        symbol_units: Mapping[str, Any],
        strict_scale: bool = False,
        expected_rank: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Verify dimensional, scale, tensor-rank, and affine-unit homogeneity of an ODE/PDE."""
        try:
            env = {str(k): parse_typed_unit(v) for k, v in symbol_units.items()}
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "code": "invalid_unit_declaration", "reason": f"invalid_unit_declaration:{exc}"}

        try:
            lhs_td = cls._parse_and_infer(lhs_expr, env, strict_scale=strict_scale)
            rhs_td = cls._parse_and_infer(rhs_expr, env, strict_scale=strict_scale)
        except _DifferentialASTError as exc:
            return {"ok": False, "decision": "deny", "code": exc.code, "reason": f"{exc.code}:{exc.detail}"}

        if lhs_td.rank != rhs_td.rank:
            return {
                "ok": False,
                "decision": "deny",
                "code": "tensor_rank_mismatch",
                "reason": f"tensor_rank_mismatch:{lhs_td.rank}!={rhs_td.rank}",
                "lhs": lhs_td.to_dict(),
                "rhs": rhs_td.to_dict(),
            }
        if expected_rank is not None and lhs_td.rank != expected_rank:
            return {
                "ok": False,
                "decision": "deny",
                "code": "expected_rank_mismatch",
                "reason": f"expected_rank_mismatch:{lhs_td.rank}!={expected_rank}",
                "lhs": lhs_td.to_dict(),
                "rhs": rhs_td.to_dict(),
            }
        if lhs_td.dim != rhs_td.dim:
            return {
                "ok": False,
                "decision": "deny",
                "code": "lhs_rhs_dimension_mismatch",
                "reason": f"lhs_rhs_dimension_mismatch:{lhs_td.dim}!={rhs_td.dim}",
                "lhs": lhs_td.to_dict(),
                "rhs": rhs_td.to_dict(),
            }
        if strict_scale and lhs_td.scale != rhs_td.scale:
            return {
                "ok": False,
                "decision": "deny",
                "code": "lhs_rhs_scale_mismatch",
                "reason": f"lhs_rhs_scale_mismatch:{lhs_td.scale}!={rhs_td.scale}",
                "lhs": lhs_td.to_dict(),
                "rhs": rhs_td.to_dict(),
            }
        if lhs_td.affine_origin != rhs_td.affine_origin:
            return {
                "ok": False,
                "decision": "deny",
                "code": "affine_origin_mismatch",
                "reason": f"affine_origin_mismatch:{lhs_td.affine_origin}!={rhs_td.affine_origin}",
                "lhs": lhs_td.to_dict(),
                "rhs": rhs_td.to_dict(),
            }
        return {
            "ok": True,
            "decision": "allow",
            "reason": "differential_equation_homogeneous",
            "lhs": lhs_td.to_dict(),
            "rhs": rhs_td.to_dict(),
        }

    @classmethod
    def verify_conservation_pde(
        cls,
        *,
        density_unit: Any,
        flux_unit: Any,
        source_unit: Optional[Any] = None,
        length_unit: Any = "m",
        time_unit: Any = "s",
        flux_rank: int = 1,
        require_zero_source: bool = False,
    ) -> Dict[str, Any]:
        """Verify continuity law ``d(psi)/dt + div(J) = S`` dimensional & rank coupling."""
        try:
            psi = parse_typed_unit(density_unit)
            flux = parse_typed_unit(flux_unit)
            l_td = parse_typed_unit(length_unit)
            t_td = parse_typed_unit(time_unit)
            src = parse_typed_unit(source_unit) if source_unit is not None else None
        except ValueError as exc:
            return {"ok": False, "decision": "deny", "code": "invalid_unit_declaration", "reason": f"invalid_unit_declaration:{exc}"}

        if flux.rank == 0:
            flux = TypedDimension(dim=flux.dim, scale=flux.scale, rank=flux_rank, affine_origin=flux.affine_origin)
        if flux.rank != psi.rank + 1:
            return {
                "ok": False,
                "decision": "deny",
                "code": "conservation_flux_rank_mismatch",
                "reason": f"conservation_flux_rank_mismatch:flux_rank={flux.rank},density_rank={psi.rank}",
            }
        expected_rate_dim = psi.as_linear().dim.divide(t_td.as_linear().dim)
        div_flux_dim = flux.as_linear().dim.divide(l_td.as_linear().dim)
        if div_flux_dim != expected_rate_dim:
            return {
                "ok": False,
                "decision": "deny",
                "code": "conservation_flux_dimension_mismatch",
                "reason": f"conservation_flux_dimension_mismatch:{div_flux_dim}!={expected_rate_dim}",
                "rate_dim": str(expected_rate_dim),
                "div_flux_dim": str(div_flux_dim),
            }
        if require_zero_source and src is not None:
            return {
                "ok": False,
                "decision": "deny",
                "code": "non_zero_source_in_strict_conservation_law",
                "reason": "non_zero_source_in_strict_conservation_law",
            }
        if src is not None:
            if src.rank != psi.rank:
                return {
                    "ok": False,
                    "decision": "deny",
                    "code": "conservation_source_rank_mismatch",
                    "reason": f"conservation_source_rank_mismatch:{src.rank}!={psi.rank}",
                }
            if src.as_linear().dim != expected_rate_dim:
                return {
                    "ok": False,
                    "decision": "deny",
                    "code": "conservation_source_dimension_mismatch",
                    "reason": f"conservation_source_dimension_mismatch:{src.dim}!={expected_rate_dim}",
                }
        return {
            "ok": True,
            "decision": "allow",
            "reason": "conservation_pde_verified",
            "rate_dim": str(expected_rate_dim),
            "div_flux_dim": str(div_flux_dim),
            "density_rank": psi.rank,
            "flux_rank": flux.rank,
        }


__all__ = [
    "AFFINE_UNITS",
    "DifferentialEquationVerifier",
    "TypedDimension",
    "parse_typed_unit",
]
