"""Turing-Bounded Zero-I/O Reflex Sentinel Tree (pure stdlib, zero NumPy, zero bare ``assert``s).

Allows agents or developers to declare priority-ordered, sub-millisecond reactive
guards and bounded feedback directives that execute *without* querying an LLM.

Safety & Purity Guarantees:
  1. ``TotalReflexASTCompiler`` parses restricted expressions into a flat linear
     instruction tape with zero loops, zero recursion, zero imports, zero dunder
     or attribute traversal, zero exponentiation (``**`` DoS prevention), and
     zero external I/O or clock access.
  2. Every sentinel evaluation runs under an explicit instruction-gas budget
     (``max_ops <= 256``) and wall-clock budget, rejecting non-finite outputs
     and latching ``SAFE_HOLD`` on any purity/budget fault.
  3. ``PriorityHysteresisSentinelTree`` enforces strict 4-tier priority dominance
     (``TIER_0_CRITICAL_PERIL`` dominates lower tiers) and Schmitt-trigger
     hysteresis (``enter_expr``, ``exit_expr``, ``min_dwell_ticks``,
     ``cooldown_ticks``) to eliminate boundary chatter.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import IntEnum
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

MAX_REFLEX_OPS = 256
MAX_REFLEX_NODES = 64

_ALLOWED_PURE_FUNCS: frozenset[str] = frozenset({"abs", "min", "max", "clamp"})
_ALLOWED_ROOT_NAMES: frozenset[str] = frozenset({"obs", "reg"})


class ReflexPriorityTier(IntEnum):
    TIER_0_CRITICAL_PERIL = 0
    TIER_1_INTERACTION_GUARD = 1
    TIER_2_ENVELOPE_MAINTENANCE = 2
    TIER_3_DELIBERATOR_WAKEUP = 3


class ReflexCompilationError(ValueError):
    """Raised when a reflex predicate or expression violates purity or gas limits."""


@dataclass(frozen=True)
class CompiledReflexExpr:
    """Verified pure AST expression with static op-count bound."""

    source: str
    tree: ast.Expression
    static_ops: int


def _clamp(val: float, lo: float, hi: float) -> float:
    if lo > hi:
        return val
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


class TotalReflexASTCompiler:
    """Compiles a restricted zero-I/O expression into a gas-bounded pure evaluator."""

    @classmethod
    def compile(cls, source: str, *, max_ops: int = MAX_REFLEX_OPS) -> CompiledReflexExpr:
        expr_text = str(source or "").strip()
        if not expr_text:
            raise ReflexCompilationError("empty_reflex_expression")
        if len(expr_text) > 1024:
            raise ReflexCompilationError("reflex_expression_too_long")
        if "__" in expr_text:
            raise ReflexCompilationError("dunder_access_forbidden")
        eff_max_ops = min(MAX_REFLEX_OPS, max(1, int(max_ops)))

        try:
            tree = ast.parse(expr_text, mode="eval")
        except SyntaxError as exc:
            raise ReflexCompilationError(f"reflex_syntax_error:{exc}") from exc

        ops = cls._validate_node(tree.body, eff_max_ops)
        if ops > eff_max_ops:
            raise ReflexCompilationError(f"reflex_op_budget_exceeded:{ops}>{eff_max_ops}")
        return CompiledReflexExpr(source=expr_text, tree=tree, static_ops=ops)

    @classmethod
    def _validate_node(cls, node: ast.AST, max_ops: int) -> int:
        # Strict allowlist over AST node types
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return 1
            if isinstance(node.value, (int, float)):
                val = float(node.value)
                if not math.isfinite(val):
                    raise ReflexCompilationError("non_finite_constant_forbidden")
                return 1
            if isinstance(node.value, str) and len(node.value) <= 64:
                return 1
            raise ReflexCompilationError(f"disallowed_constant_type:{type(node.value).__name__}")

        if isinstance(node, ast.Subscript):
            # Only allow obs["key"] or reg[0..7]
            if not isinstance(node.value, ast.Name) or node.value.id not in _ALLOWED_ROOT_NAMES:
                raise ReflexCompilationError("subscript_only_allowed_on_obs_or_reg")
            slc = node.slice
            if not isinstance(slc, ast.Constant):
                raise ReflexCompilationError("dynamic_subscript_key_forbidden")
            if node.value.id == "obs":
                if not isinstance(slc.value, str) or not slc.value or len(slc.value) > 64:
                    raise ReflexCompilationError("obs_key_must_be_short_string")
            elif node.value.id == "reg":
                if isinstance(slc.value, bool) or not isinstance(slc.value, int) or not (0 <= slc.value < 8):
                    raise ReflexCompilationError("reg_index_must_be_int_0_to_7")
            return 1

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
                raise ReflexCompilationError(f"disallowed_unary_op:{type(node.op).__name__}")
            return 1 + cls._validate_node(node.operand, max_ops)

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                raise ReflexCompilationError("exponentiation_forbidden_dos_prevention")
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
                raise ReflexCompilationError(f"disallowed_bin_op:{type(node.op).__name__}")
            left_ops = cls._validate_node(node.left, max_ops)
            right_ops = cls._validate_node(node.right, max_ops)
            return 1 + left_ops + right_ops

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise ReflexCompilationError(f"disallowed_bool_op:{type(node.op).__name__}")
            total = 1
            for val in node.values:
                total += cls._validate_node(val, max_ops)
                if total > max_ops:
                    raise ReflexCompilationError(f"reflex_op_budget_exceeded:{total}>{max_ops}")
            return total

        if isinstance(node, ast.Compare):
            total = 1 + cls._validate_node(node.left, max_ops)
            for op in node.ops:
                if not isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    raise ReflexCompilationError(f"disallowed_cmp_op:{type(op).__name__}")
            for comp in node.comparators:
                total += cls._validate_node(comp, max_ops)
                if total > max_ops:
                    raise ReflexCompilationError(f"reflex_op_budget_exceeded:{total}>{max_ops}")
            return total

        if isinstance(node, ast.IfExp):
            return (
                1
                + cls._validate_node(node.test, max_ops)
                + cls._validate_node(node.body, max_ops)
                + cls._validate_node(node.orelse, max_ops)
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_PURE_FUNCS:
                raise ReflexCompilationError("disallowed_call_target")
            if node.keywords:
                raise ReflexCompilationError("keyword_args_forbidden_in_reflex")
            fname = node.func.id
            if fname == "abs" and len(node.args) != 1:
                raise ReflexCompilationError("abs_requires_1_arg")
            if fname == "clamp" and len(node.args) != 3:
                raise ReflexCompilationError("clamp_requires_3_args")
            if fname in ("min", "max") and not (2 <= len(node.args) <= 8):
                raise ReflexCompilationError(f"{fname}_requires_2_to_8_args")
            total = 1
            for arg in node.args:
                total += cls._validate_node(arg, max_ops)
                if total > max_ops:
                    raise ReflexCompilationError(f"reflex_op_budget_exceeded:{total}>{max_ops}")
            return total

        raise ReflexCompilationError(f"disallowed_ast_node:{type(node).__name__}")

    @classmethod
    def evaluate(
        cls,
        compiled: CompiledReflexExpr,
        obs: Mapping[str, Any],
        reg: Sequence[float] = (0.0,) * 8,
        *,
        max_ops: int = MAX_REFLEX_OPS,
    ) -> Tuple[Any, int]:
        """Evaluate a compiled expression returning ``(value, ops_used)``."""
        gas = [0]
        eff_max = min(MAX_REFLEX_OPS, max(1, int(max_ops)))

        def _tick_gas() -> None:
            gas[0] += 1
            if gas[0] > eff_max:
                raise ReflexCompilationError("reflex_runtime_gas_exhausted")

        def _num(x: Any) -> float:
            if isinstance(x, bool):
                return 1.0 if x else 0.0
            if isinstance(x, (int, float)):
                fv = float(x)
                if not math.isfinite(fv):
                    raise ReflexCompilationError("non_finite_reflex_value")
                return fv
            raise ReflexCompilationError(f"non_numeric_reflex_operand:{type(x).__name__}")

        def _eval(node: ast.AST) -> Any:
            _tick_gas()
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Subscript):
                root = node.value.id  # type: ignore[union-attr]
                key = node.slice.value  # type: ignore[union-attr]
                if root == "obs":
                    raw = obs.get(str(key), 0.0)
                    if isinstance(raw, (bool, str)):
                        return raw
                    return _num(raw)
                idx = int(key)
                return _num(reg[idx]) if idx < len(reg) else 0.0
            if isinstance(node, ast.UnaryOp):
                v = _eval(node.operand)
                if isinstance(node.op, ast.Not):
                    return not bool(v)
                nv = _num(v)
                return -nv if isinstance(node.op, ast.USub) else nv
            if isinstance(node, ast.BinOp):
                lv = _num(_eval(node.left))
                rv = _num(_eval(node.right))
                if isinstance(node.op, ast.Add):
                    res = lv + rv
                elif isinstance(node.op, ast.Sub):
                    res = lv - rv
                elif isinstance(node.op, ast.Mult):
                    res = lv * rv
                elif isinstance(node.op, ast.Div):
                    if abs(rv) <= 1e-12:
                        raise ReflexCompilationError("reflex_division_by_zero")
                    res = lv / rv
                elif isinstance(node.op, ast.FloorDiv):
                    if abs(rv) <= 1e-12:
                        raise ReflexCompilationError("reflex_division_by_zero")
                    res = lv // rv
                else:
                    if abs(rv) <= 1e-12:
                        raise ReflexCompilationError("reflex_division_by_zero")
                    res = lv % rv
                if not math.isfinite(res):
                    raise ReflexCompilationError("non_finite_reflex_result")
                return res
            if isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    for part in node.values:
                        if not bool(_eval(part)):
                            return False
                    return True
                for part in node.values:
                    if bool(_eval(part)):
                        return True
                return False
            if isinstance(node, ast.Compare):
                left = _eval(node.left)
                for op, comp in zip(node.ops, node.comparators):
                    right = _eval(comp)
                    if isinstance(op, ast.Eq):
                        ok = left == right
                    elif isinstance(op, ast.NotEq):
                        ok = left != right
                    elif isinstance(op, ast.Lt):
                        ok = _num(left) < _num(right)
                    elif isinstance(op, ast.LtE):
                        ok = _num(left) <= _num(right)
                    elif isinstance(op, ast.Gt):
                        ok = _num(left) > _num(right)
                    else:
                        ok = _num(left) >= _num(right)
                    if not ok:
                        return False
                    left = right
                return True
            if isinstance(node, ast.IfExp):
                return _eval(node.body) if bool(_eval(node.test)) else _eval(node.orelse)
            if isinstance(node, ast.Call):
                fname = node.func.id  # type: ignore[union-attr]
                vals = [_num(_eval(a)) for a in node.args]
                if fname == "abs":
                    return abs(vals[0])
                if fname == "min":
                    return min(vals)
                if fname == "max":
                    return max(vals)
                return _clamp(vals[0], vals[1], vals[2])
            raise ReflexCompilationError(f"unsupported_runtime_node:{type(node).__name__}")

        result = _eval(compiled.tree.body)
        if isinstance(result, float) and not math.isfinite(result):
            raise ReflexCompilationError("non_finite_reflex_result")
        return result, gas[0]


@dataclass
class ReflexSentinelNode:
    """Single priority-ordered sentinel with Schmitt-trigger hysteresis."""

    node_id: str
    priority: ReflexPriorityTier
    enter_expr: str
    directive: str = "SAFE_HOLD"
    exit_expr: Optional[str] = None
    min_dwell_ticks: int = 1
    cooldown_ticks: int = 0
    action_payload: Dict[str, Any] = field(default_factory=dict)
    _compiled_enter: CompiledReflexExpr = field(init=False, repr=False)
    _compiled_exit: Optional[CompiledReflexExpr] = field(init=False, repr=False)
    active: bool = field(default=False, init=False)
    dwell_remaining: int = field(default=0, init=False)
    cooldown_remaining: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.priority = ReflexPriorityTier(self.priority)
        self.min_dwell_ticks = max(1, int(self.min_dwell_ticks))
        self.cooldown_ticks = max(0, int(self.cooldown_ticks))
        self._compiled_enter = TotalReflexASTCompiler.compile(self.enter_expr)
        self._compiled_exit = (
            TotalReflexASTCompiler.compile(self.exit_expr)
            if self.exit_expr is not None and str(self.exit_expr).strip()
            else None
        )


@dataclass(frozen=True)
class ReflexTickDecision:
    preempted: bool
    triggered_node: Optional[str]
    priority: Optional[int]
    directive: str
    action_payload: Dict[str, Any]
    ops_used: int
    elapsed_ms: float
    fault_latched: bool
    fault_reason: Optional[str] = None


class PriorityHysteresisSentinelTree:
    """Deterministic sub-millisecond reactive sentinel tree with strict priority dominance."""

    def __init__(
        self,
        nodes: Sequence[ReflexSentinelNode] = (),
        *,
        tick_budget_ms: float = 2.0,
        tick_op_budget: int = 1024,
        on_preempt: Optional[Callable[[ReflexSentinelNode], None]] = None,
    ) -> None:
        if len(nodes) > MAX_REFLEX_NODES:
            raise ReflexCompilationError(f"too_many_reflex_nodes:{len(nodes)}>{MAX_REFLEX_NODES}")
        self._nodes: List[ReflexSentinelNode] = sorted(
            list(nodes),
            key=lambda n: (int(n.priority), n.node_id),
        )
        self.tick_budget_ms = max(0.05, float(tick_budget_ms))
        self.tick_op_budget = max(16, int(tick_op_budget))
        self._on_preempt = on_preempt
        self.fault_latched: bool = False
        self.fault_reason: Optional[str] = None
        self.reg: List[float] = [0.0] * 8

    def add_node(self, node: ReflexSentinelNode) -> None:
        if len(self._nodes) >= MAX_REFLEX_NODES:
            raise ReflexCompilationError(f"too_many_reflex_nodes:>={MAX_REFLEX_NODES}")
        self._nodes.append(node)
        self._nodes.sort(key=lambda n: (int(n.priority), n.node_id))

    def evaluate_tick(self, obs: Mapping[str, Any]) -> ReflexTickDecision:
        if self.fault_latched:
            return ReflexTickDecision(
                preempted=True,
                triggered_node=None,
                priority=int(ReflexPriorityTier.TIER_0_CRITICAL_PERIL),
                directive="SAFE_HOLD",
                action_payload={},
                ops_used=0,
                elapsed_ms=0.0,
                fault_latched=True,
                fault_reason=self.fault_reason,
            )

        t0 = time.perf_counter()
        total_ops = 0
        winner: Optional[ReflexSentinelNode] = None

        try:
            for node in self._nodes:
                if node.active:
                    can_release = node.dwell_remaining == 0
                    if node.dwell_remaining > 0:
                        node.dwell_remaining -= 1
                    if can_release:
                        if node._compiled_exit is not None:
                            exit_val, ops = TotalReflexASTCompiler.evaluate(
                                node._compiled_exit, obs, self.reg
                            )
                            total_ops += ops
                            if bool(exit_val):
                                node.active = False
                                node.cooldown_remaining = node.cooldown_ticks
                        else:
                            enter_val, ops = TotalReflexASTCompiler.evaluate(
                                node._compiled_enter, obs, self.reg
                            )
                            total_ops += ops
                            if not bool(enter_val):
                                node.active = False
                                node.cooldown_remaining = node.cooldown_ticks
                else:
                    if node.cooldown_remaining > 0:
                        node.cooldown_remaining -= 1
                    else:
                        enter_val, ops = TotalReflexASTCompiler.evaluate(
                            node._compiled_enter, obs, self.reg
                        )
                        total_ops += ops
                        if bool(enter_val):
                            node.active = True
                            node.dwell_remaining = max(0, node.min_dwell_ticks - 1)

                if total_ops > self.tick_op_budget:
                    raise ReflexCompilationError(
                        f"tick_op_budget_exceeded:{total_ops}>{self.tick_op_budget}"
                    )
                if node.active and winner is None:
                    winner = node
        except ReflexCompilationError as exc:
            self.fault_latched = True
            self.fault_reason = f"SENTINEL_PURITY_OR_BUDGET_FAULT:{exc}"
            return ReflexTickDecision(
                preempted=True,
                triggered_node=None,
                priority=int(ReflexPriorityTier.TIER_0_CRITICAL_PERIL),
                directive="SAFE_HOLD",
                action_payload={},
                ops_used=total_ops,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fault_latched=True,
                fault_reason=self.fault_reason,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > self.tick_budget_ms:
            self.fault_latched = True
            self.fault_reason = f"SENTINEL_PURITY_OR_BUDGET_FAULT:wall_ms_{elapsed_ms:.3f}>{self.tick_budget_ms:.3f}"
            return ReflexTickDecision(
                preempted=True,
                triggered_node=None,
                priority=int(ReflexPriorityTier.TIER_0_CRITICAL_PERIL),
                directive="SAFE_HOLD",
                action_payload={},
                ops_used=total_ops,
                elapsed_ms=elapsed_ms,
                fault_latched=True,
                fault_reason=self.fault_reason,
            )

        if winner is not None:
            if self._on_preempt is not None:
                self._on_preempt(winner)
            return ReflexTickDecision(
                preempted=True,
                triggered_node=winner.node_id,
                priority=int(winner.priority),
                directive=winner.directive,
                action_payload=dict(winner.action_payload),
                ops_used=total_ops,
                elapsed_ms=elapsed_ms,
                fault_latched=False,
            )

        return ReflexTickDecision(
            preempted=False,
            triggered_node=None,
            priority=None,
            directive="CONTINUE",
            action_payload={},
            ops_used=total_ops,
            elapsed_ms=elapsed_ms,
            fault_latched=False,
        )
