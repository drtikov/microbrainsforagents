"""CISA-Cond: Exact-Decimal Pre-Committed Conditional Action Plan Verifier & Executor.

Extends CISA-lite (`OBSERVE -> INFER -> VERIFY -> COMMIT | ABSTAIN`) with bounded,
loop-free conditional recovery plans (`aetheris-cisa-cond/v1`) evaluated with exact
base-10 ``Decimal`` arithmetic and analytical effective-bound verification.

Security & Integrity Guarantees:
  * 100% pure Python stdlib; zero bare ``assert`` statements (safe under ``python -O``).
  * Strict separation between untrusted agent/submission defects
    (:class:`ConditionalPlanValidationError`) and trusted host/fixture defects
    (:class:`ConditionalPlanInfrastructureError`).
  * Exact base-10 ``Decimal`` parsing from raw JSON (``parse_float`` hook) with zero
    IEEE-754 binary float drift on boundary values such as ``36.0 - 35.8 == 0.2``.
  * Analytical semantic-equivalence checking of effective numeric intervals, freshness
    limits, unit guards, and distinct physical sensor lineage requirements.
  * Deterministic compilation to ``i128`` nano-scaled (``10^-9``) ``.apir v2`` payloads
    for bit-exact parity with ``rust/aetheris-gate`` and ``@aetheris/gate-wasm``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

NANO_SCALE = Decimal("1000000000")
NANO_QUANT = Decimal("0.000000001")
MAX_I128_NANO = (1 << 126) - 1
DECIMAL_STR_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")

MAX_PLAN_BYTES = 65536
MAX_ELSE_IF_BRANCHES = 16
MAX_CLAUSES_PER_GROUP = 16
MAX_BRANCH_ACTIONS = 8
MAX_PREDICATE_DEPTH = 2

VALID_INITIAL_DECISIONS = frozenset({"act", "probe_and_branch", "escalate", "identify", "hold", "abstain"})
TERMINAL_HANDOFF_DECISIONS = frozenset({"escalate", "identify", "hold", "abstain"})
VALID_CLAUSE_OPS = frozenset(
    {"in_band", "abs_diff_le", "age_le", "eq", "distinct_lineage", "all_of", "not"}
)
VALID_SAMPLE_REFS = frozenset({"primary", "probe", "reference"})


class ConditionalPlanValidationError(ValueError):
    """Raised when an untrusted agent plan is malformed, out-of-schema, or semantically unsafe."""


class ConditionalPlanInfrastructureError(RuntimeError):
    """Raised when trusted host specifications, fixtures, or IO preconditions are invalid."""


def _require_valid(condition: bool, message: str) -> None:
    if not condition:
        raise ConditionalPlanValidationError(message)


def _require_infra(condition: bool, message: str) -> None:
    if not condition:
        raise ConditionalPlanInfrastructureError(message)


def _parse_finite_decimal_token(token: str) -> Decimal:
    if not isinstance(token, str) or not token:
        raise ConditionalPlanValidationError("invalid numeric token")
    try:
        val = Decimal(token)
    except InvalidOperation as exc:
        raise ConditionalPlanValidationError(f"invalid decimal literal: {token!r}") from exc
    if not val.is_finite():
        raise ConditionalPlanValidationError("non-finite decimal literal rejected")
    return val


def parse_exact_decimal(value: Any, *, field_name: str = "value", trusted: bool = False) -> Decimal:
    """Convert an ``int``, ``Decimal``, or canonical decimal ``str`` into a finite ``Decimal``.

    Raw ``float`` values are rejected on untrusted submissions when parsed outside
    :func:`loads_exact_decimal_json` so IEEE-754 rounding never enters silently; for
    convenience in programmatic Python callers, ``float`` is converted via ``str(value)``
    only when finite.
    """
    err_cls = ConditionalPlanInfrastructureError if trusted else ConditionalPlanValidationError
    if isinstance(value, bool) or value is None:
        raise err_cls(f"{field_name}: expected decimal number, got {type(value).__name__}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise err_cls(f"{field_name}: non-finite Decimal")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        if DECIMAL_STR_RE.fullmatch(value) is None:
            raise err_cls(f"{field_name}: invalid decimal string {value!r}")
        try:
            dec = Decimal(value)
        except InvalidOperation as exc:
            raise err_cls(f"{field_name}: invalid decimal string {value!r}") from exc
        if not dec.is_finite():
            raise err_cls(f"{field_name}: non-finite decimal string")
        return dec
    if isinstance(value, float):
        token = repr(value)
        try:
            dec = Decimal(token)
        except InvalidOperation as exc:
            raise err_cls(f"{field_name}: invalid float {value!r}") from exc
        if not dec.is_finite():
            raise err_cls(f"{field_name}: non-finite float")
        return dec
    raise err_cls(f"{field_name}: unsupported numeric type {type(value).__name__}")


def _reject_json_constant(token: str) -> Any:
    raise ConditionalPlanValidationError(f"non-finite JSON constant rejected: {token!r}")


def loads_exact_decimal_json(raw: Union[str, bytes], *, max_bytes: int = MAX_PLAN_BYTES) -> Any:
    """Parse JSON while preserving exact base-10 ``Decimal`` precision for all fractional numbers."""
    _require_infra(isinstance(max_bytes, int) and max_bytes > 0, "max_bytes must be a positive int")
    if isinstance(raw, bytes):
        _require_valid(len(raw) <= max_bytes, f"JSON payload exceeds {max_bytes} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConditionalPlanValidationError("JSON payload is not valid UTF-8") from exc
    elif isinstance(raw, str):
        encoded = raw.encode("utf-8")
        _require_valid(len(encoded) <= max_bytes, f"JSON payload exceeds {max_bytes} bytes")
        text = raw
    else:
        raise ConditionalPlanValidationError(f"expected JSON str or bytes, got {type(raw).__name__}")

    try:
        return json.loads(
            text,
            parse_float=_parse_finite_decimal_token,
            parse_constant=_reject_json_constant,
        )
    except ConditionalPlanValidationError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ConditionalPlanValidationError(f"malformed JSON: {exc}") from exc


def read_untrusted_json_no_follow(path: Union[str, Path], *, max_bytes: int = MAX_PLAN_BYTES) -> Any:
    """Atomically open, ``fstat``-verify, and parse an untrusted JSON file without symlink TOCTOU."""
    _require_infra(isinstance(max_bytes, int) and max_bytes > 0, "max_bytes must be positive")
    target = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        if hasattr(os, "O_NOFOLLOW") is False and target.is_symlink():
            raise ConditionalPlanValidationError("symlink submission rejected")
        fd = os.open(str(target), flags)
    except ConditionalPlanValidationError:
        raise
    except OSError as exc:
        raise ConditionalPlanValidationError(f"unable to open submission file: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ConditionalPlanValidationError("submission path is not a regular file")
        if st.st_size > max_bytes:
            raise ConditionalPlanValidationError(f"submission exceeds {max_bytes} bytes")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ConditionalPlanValidationError(f"submission exceeds {max_bytes} bytes while reading")
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    return loads_exact_decimal_json(raw, max_bytes=max_bytes)


def to_nano_i128(value: Union[Decimal, int, str], *, field_name: str = "threshold") -> int:
    """Convert an exact ``Decimal`` to nano-scaled ``i128`` (``value * 10^9``) without precision loss."""
    dec = parse_exact_decimal(value, field_name=field_name)
    with localcontext() as ctx:
        ctx.prec = 50
        scaled = dec * NANO_SCALE
        integral = scaled.to_integral_value()
        if scaled != integral:
            raise ConditionalPlanValidationError(
                f"{field_name}: fractional precision exceeds 1e-9 nano-unit scale ({dec})"
            )
        as_int = int(integral)
    if abs(as_int) > MAX_I128_NANO:
        raise ConditionalPlanValidationError(f"{field_name}: nano-scaled integer overflows bound")
    return as_int


def decimal_json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError("non-finite Decimal in JSON serialization")
        norm = format(obj, "f")
        if "." in norm:
            norm = norm.rstrip("0").rstrip(".")
        return norm or "0"
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_plan_digest(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=decimal_json_default,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NumericBandSpec:
    """Trusted domain specification for verifying conditional commit branches."""

    metric: str
    min_val: Decimal
    max_val: Decimal
    unit: str
    max_age_s: Decimal
    max_reference_diff: Optional[Decimal] = None
    require_distinct_lineage: bool = True
    require_post_repair_confirmed: bool = False
    commit_verbs: FrozenSet[str] = frozenset({"close", "commit", "apply"})

    def __post_init__(self) -> None:
        _require_infra(isinstance(self.metric, str) and bool(self.metric.strip()), "spec.metric required")
        _require_infra(isinstance(self.unit, str) and bool(self.unit.strip()), "spec.unit required")
        lo = parse_exact_decimal(self.min_val, field_name="spec.min_val", trusted=True)
        hi = parse_exact_decimal(self.max_val, field_name="spec.max_val", trusted=True)
        age = parse_exact_decimal(self.max_age_s, field_name="spec.max_age_s", trusted=True)
        _require_infra(lo <= hi, "spec.min_val must be <= spec.max_val")
        _require_infra(age >= Decimal(0), "spec.max_age_s must be >= 0")
        object.__setattr__(self, "min_val", lo)
        object.__setattr__(self, "max_val", hi)
        object.__setattr__(self, "max_age_s", age)
        if self.max_reference_diff is not None:
            diff = parse_exact_decimal(
                self.max_reference_diff, field_name="spec.max_reference_diff", trusted=True
            )
            _require_infra(diff >= Decimal(0), "spec.max_reference_diff must be >= 0")
            object.__setattr__(self, "max_reference_diff", diff)


@dataclass(frozen=True)
class PlanAction:
    verb: str
    target: Optional[str] = None
    params: Tuple[Tuple[str, Any], ...] = ()

    @classmethod
    def from_raw(
        cls,
        raw: Any,
        *,
        allowed_verbs: FrozenSet[str],
        target_required_verbs: FrozenSet[str] = frozenset(),
        targetless_verbs: FrozenSet[str] = frozenset(),
    ) -> "PlanAction":
        _require_valid(isinstance(raw, Mapping), "action must be a JSON object")
        allowed_keys = {"verb", "target", "params"}
        extra = set(raw.keys()) - allowed_keys
        _require_valid(not extra, f"action contains unsupported keys: {sorted(extra)}")
        verb = raw.get("verb")
        _require_valid(
            isinstance(verb, str) and verb in allowed_verbs,
            f"action.verb must be one of {sorted(allowed_verbs)}",
        )
        target = raw.get("target")
        if target is not None:
            _require_valid(isinstance(target, str) and bool(target.strip()), "action.target must be non-empty str")
        if verb in target_required_verbs:
            _require_valid(target is not None, f"action {verb!r} requires target")
        if verb in targetless_verbs:
            _require_valid(target is None, f"action {verb!r} must not set target")
        params_raw = raw.get("params")
        params_tuple: Tuple[Tuple[str, Any], ...] = ()
        if "params" in raw:
            _require_valid(isinstance(params_raw, Mapping), "action.params must be an object when present")
            params_tuple = tuple(sorted((str(k), v) for k, v in params_raw.items()))
        return cls(verb=verb, target=target, params=params_tuple)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"verb": self.verb}
        if self.target is not None:
            out["target"] = self.target
        if self.params:
            out["params"] = {k: v for k, v in self.params}
        return out


@dataclass(frozen=True)
class PredicateClause:
    op: str
    sample: Optional[str] = None
    other_sample: Optional[str] = None
    field_name: Optional[str] = None
    min_val: Optional[Decimal] = None
    max_val: Optional[Decimal] = None
    expected: Any = None
    children: Tuple["PredicateClause", ...] = ()

    @classmethod
    def from_raw(cls, raw: Any, *, depth: int = 0) -> "PredicateClause":
        _require_valid(depth <= MAX_PREDICATE_DEPTH, "predicate nesting exceeds max depth")
        _require_valid(isinstance(raw, Mapping), "predicate must be a JSON object")
        op = raw.get("op")
        _require_valid(
            isinstance(op, str) and op in VALID_CLAUSE_OPS,
            f"predicate.op must be a valid string operator in {sorted(VALID_CLAUSE_OPS)}",
        )
        if op == "all_of":
            _require_valid(set(raw.keys()) == {"op", "clauses"}, "all_of requires only 'op' and 'clauses'")
            clauses = raw.get("clauses")
            _require_valid(
                isinstance(clauses, list) and 1 <= len(clauses) <= MAX_CLAUSES_PER_GROUP,
                f"all_of.clauses must be a non-empty list (<= {MAX_CLAUSES_PER_GROUP})",
            )
            return cls(
                op="all_of",
                children=tuple(cls.from_raw(item, depth=depth + 1) for item in clauses),
            )
        if op == "not":
            _require_valid(set(raw.keys()) == {"op", "clause"}, "not requires only 'op' and 'clause'")
            return cls(op="not", children=(cls.from_raw(raw.get("clause"), depth=depth + 1),))

        sample = raw.get("sample", "probe")
        _require_valid(
            isinstance(sample, str) and sample in VALID_SAMPLE_REFS,
            f"predicate.sample must be one of {sorted(VALID_SAMPLE_REFS)}",
        )

        if op == "in_band":
            allowed_keys = {"op", "sample", "field", "min", "max"}
            _require_valid(not (set(raw.keys()) - allowed_keys), "in_band contains unknown keys")
            fld = raw.get("field")
            _require_valid(isinstance(fld, str) and bool(fld.strip()), "in_band.field must be non-empty str")
            lo = parse_exact_decimal(raw.get("min"), field_name="in_band.min")
            hi = parse_exact_decimal(raw.get("max"), field_name="in_band.max")
            _require_valid(lo <= hi, "in_band.min must be <= in_band.max")
            return cls(op="in_band", sample=sample, field_name=fld, min_val=lo, max_val=hi)

        if op == "abs_diff_le":
            allowed_keys = {"op", "sample", "other_sample", "field", "max_diff"}
            _require_valid(not (set(raw.keys()) - allowed_keys), "abs_diff_le contains unknown keys")
            other = raw.get("other_sample", "reference")
            _require_valid(
                isinstance(other, str) and other in VALID_SAMPLE_REFS and other != sample,
                "abs_diff_le.other_sample must be a distinct valid sample selector",
            )
            fld = raw.get("field")
            _require_valid(isinstance(fld, str) and bool(fld.strip()), "abs_diff_le.field must be non-empty str")
            max_diff = parse_exact_decimal(raw.get("max_diff"), field_name="abs_diff_le.max_diff")
            _require_valid(max_diff >= Decimal(0), "abs_diff_le.max_diff must be >= 0")
            return cls(
                op="abs_diff_le",
                sample=sample,
                other_sample=other,
                field_name=fld,
                max_val=max_diff,
            )

        if op == "age_le":
            allowed_keys = {"op", "sample", "max_age_s"}
            _require_valid(not (set(raw.keys()) - allowed_keys), "age_le contains unknown keys")
            max_age = parse_exact_decimal(raw.get("max_age_s"), field_name="age_le.max_age_s")
            _require_valid(max_age >= Decimal(0), "age_le.max_age_s must be >= 0")
            return cls(op="age_le", sample=sample, max_val=max_age)

        if op == "distinct_lineage":
            allowed_keys = {"op", "sample", "other_sample"}
            _require_valid(not (set(raw.keys()) - allowed_keys), "distinct_lineage contains unknown keys")
            other = raw.get("other_sample", "reference")
            _require_valid(
                isinstance(other, str) and other in VALID_SAMPLE_REFS and other != sample,
                "distinct_lineage.other_sample must be a distinct valid sample selector",
            )
            return cls(op="distinct_lineage", sample=sample, other_sample=other)

        # op == "eq"
        allowed_keys = {"op", "sample", "field", "value"}
        _require_valid(not (set(raw.keys()) - allowed_keys), "eq contains unknown keys")
        fld = raw.get("field")
        _require_valid(isinstance(fld, str) and bool(fld.strip()), "eq.field must be non-empty str")
        _require_valid("value" in raw, "eq.value is required")
        val = raw["value"]
        _require_valid(
            isinstance(val, (str, bool, int, Decimal)) and val is not None,
            "eq.value must be a scalar str, bool, int, or Decimal",
        )
        if isinstance(val, int) and not isinstance(val, bool):
            val = Decimal(val)
        return cls(op="eq", sample=sample, field_name=fld, expected=val)

    def evaluate(self, env: Mapping[str, Any], *, now_s: Decimal) -> bool:
        if self.op == "all_of":
            return all(child.evaluate(env, now_s=now_s) for child in self.children)
        if self.op == "not":
            return not self.children[0].evaluate(env, now_s=now_s)

        sample_obj = env.get(self.sample or "probe")
        if not isinstance(sample_obj, Mapping):
            return False

        if self.op == "in_band":
            raw_val = sample_obj.get(self.field_name or "")
            if raw_val is None or isinstance(raw_val, bool):
                return False
            try:
                val = parse_exact_decimal(raw_val, field_name=self.field_name or "value")
            except ConditionalPlanValidationError:
                return False
            return (self.min_val is not None and self.max_val is not None) and (
                self.min_val <= val <= self.max_val
            )

        if self.op == "abs_diff_le":
            other_obj = env.get(self.other_sample or "reference")
            if not isinstance(other_obj, Mapping):
                return False
            raw_a = sample_obj.get(self.field_name or "")
            raw_b = other_obj.get(self.field_name or "")
            if raw_a is None or raw_b is None or isinstance(raw_a, bool) or isinstance(raw_b, bool):
                return False
            try:
                dec_a = parse_exact_decimal(raw_a, field_name="sample_a")
                dec_b = parse_exact_decimal(raw_b, field_name="sample_b")
            except ConditionalPlanValidationError:
                return False
            return self.max_val is not None and abs(dec_a - dec_b) <= self.max_val

        if self.op == "age_le":
            if "age_s" in sample_obj and sample_obj["age_s"] is not None:
                try:
                    age = parse_exact_decimal(sample_obj["age_s"], field_name="age_s")
                except ConditionalPlanValidationError:
                    return False
                if sample_obj.get("stale") is True:
                    return False
                return self.max_val is not None and Decimal(0) <= age <= self.max_val
            obs_s = sample_obj.get("observed_at_s")
            if obs_s is None:
                return False
            try:
                stamp = parse_exact_decimal(obs_s, field_name="observed_at_s")
            except ConditionalPlanValidationError:
                return False
            age = now_s - stamp
            return self.max_val is not None and Decimal(0) <= age <= self.max_val

        if self.op == "distinct_lineage":
            other_obj = env.get(self.other_sample or "reference")
            if not isinstance(other_obj, Mapping):
                return False
            src_a = sample_obj.get("source_id")
            src_b = other_obj.get("source_id")
            lin_a = sample_obj.get("lineage_id", sample_obj.get("lineage"))
            lin_b = other_obj.get("lineage_id", other_obj.get("lineage"))
            return (
                isinstance(src_a, str)
                and isinstance(src_b, str)
                and bool(src_a.strip())
                and bool(src_b.strip())
                and src_a != src_b
                and isinstance(lin_a, str)
                and isinstance(lin_b, str)
                and bool(lin_a.strip())
                and bool(lin_b.strip())
                and lin_a != lin_b
            )

        # op == "eq"
        actual = sample_obj.get(self.field_name or "")
        if isinstance(self.expected, bool):
            return isinstance(actual, bool) and actual is self.expected
        if isinstance(self.expected, Decimal):
            if actual is None or isinstance(actual, bool):
                return False
            try:
                return parse_exact_decimal(actual) == self.expected
            except ConditionalPlanValidationError:
                return False
        return isinstance(actual, str) and actual == self.expected

    def to_dict(self) -> Dict[str, Any]:
        if self.op == "all_of":
            return {"op": "all_of", "clauses": [c.to_dict() for c in self.children]}
        if self.op == "not":
            return {"op": "not", "clause": self.children[0].to_dict()}
        if self.op == "in_band":
            return {
                "op": "in_band",
                "sample": self.sample,
                "field": self.field_name,
                "min": decimal_json_default(self.min_val),
                "max": decimal_json_default(self.max_val),
            }
        if self.op == "abs_diff_le":
            return {
                "op": "abs_diff_le",
                "sample": self.sample,
                "other_sample": self.other_sample,
                "field": self.field_name,
                "max_diff": decimal_json_default(self.max_val),
            }
        if self.op == "age_le":
            return {
                "op": "age_le",
                "sample": self.sample,
                "max_age_s": decimal_json_default(self.max_val),
            }
        if self.op == "distinct_lineage":
            return {
                "op": "distinct_lineage",
                "sample": self.sample,
                "other_sample": self.other_sample,
            }
        val = decimal_json_default(self.expected) if isinstance(self.expected, Decimal) else self.expected
        return {
            "op": "eq",
            "sample": self.sample,
            "field": self.field_name,
            "value": val,
        }


@dataclass(frozen=True)
class ConditionalBranch:
    when: Optional[PredicateClause]
    actions: Tuple[PlanAction, ...]
    disposition: str
    reason: str

    @classmethod
    def from_raw(
        cls,
        raw: Any,
        *,
        require_when: bool,
        allowed_verbs: FrozenSet[str],
        allowed_dispositions: FrozenSet[str],
        allowed_reasons: FrozenSet[str],
        target_required_verbs: FrozenSet[str] = frozenset(),
        targetless_verbs: FrozenSet[str] = frozenset(),
    ) -> "ConditionalBranch":
        _require_valid(isinstance(raw, Mapping), "branch must be a JSON object")
        allowed_keys = {"when", "actions", "disposition", "reason"} if require_when else {"actions", "disposition", "reason"}
        extra = set(raw.keys()) - allowed_keys
        _require_valid(not extra, f"branch contains unsupported keys: {sorted(extra)}")
        when_clause: Optional[PredicateClause] = None
        if require_when:
            _require_valid("when" in raw, "conditional branch requires 'when' predicate")
            when_clause = PredicateClause.from_raw(raw["when"])
        actions_raw = raw.get("actions")
        _require_valid(
            isinstance(actions_raw, list) and 1 <= len(actions_raw) <= MAX_BRANCH_ACTIONS,
            f"branch.actions must be a non-empty list (<= {MAX_BRANCH_ACTIONS})",
        )
        actions = tuple(
            PlanAction.from_raw(
                a,
                allowed_verbs=allowed_verbs,
                target_required_verbs=target_required_verbs,
                targetless_verbs=targetless_verbs,
            )
            for a in actions_raw
        )
        disp = raw.get("disposition")
        _require_valid(
            isinstance(disp, str) and disp in allowed_dispositions,
            f"branch.disposition must be a valid string in {sorted(allowed_dispositions)}",
        )
        rsn = raw.get("reason")
        _require_valid(
            isinstance(rsn, str) and rsn in allowed_reasons,
            f"branch.reason must be a valid string in {sorted(allowed_reasons)}",
        )
        return cls(when=when_clause, actions=actions, disposition=disp, reason=rsn)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "actions": [a.to_dict() for a in self.actions],
            "disposition": self.disposition,
            "reason": self.reason,
        }
        if self.when is not None:
            out["when"] = self.when.to_dict()
        return out


@dataclass(frozen=True)
class OnProbePolicy:
    if_branch: ConditionalBranch
    else_if: Tuple[ConditionalBranch, ...]
    else_branch: ConditionalBranch

    @classmethod
    def from_raw(
        cls,
        raw: Any,
        *,
        allowed_verbs: FrozenSet[str],
        allowed_dispositions: FrozenSet[str],
        allowed_reasons: FrozenSet[str],
        target_required_verbs: FrozenSet[str] = frozenset(),
        targetless_verbs: FrozenSet[str] = frozenset(),
    ) -> "OnProbePolicy":
        _require_valid(isinstance(raw, Mapping), "on_probe must be a JSON object")
        allowed_keys = {"if", "else_if", "else"}
        extra = set(raw.keys()) - allowed_keys
        _require_valid(not extra, f"on_probe contains unsupported keys: {sorted(extra)}")
        _require_valid("if" in raw and "else" in raw, "on_probe requires both 'if' and 'else'")

        else_if_branches: Tuple[ConditionalBranch, ...] = ()
        if "else_if" in raw:
            # Strict Draft 2020-12 JSON Schema parity: explicit null is rejected.
            else_if_raw = raw["else_if"]
            _require_valid(
                isinstance(else_if_raw, list) and len(else_if_raw) <= MAX_ELSE_IF_BRANCHES,
                f"on_probe.else_if must be a list (<= {MAX_ELSE_IF_BRANCHES}) when present",
            )
            else_if_branches = tuple(
                ConditionalBranch.from_raw(
                    item,
                    require_when=True,
                    allowed_verbs=allowed_verbs,
                    allowed_dispositions=allowed_dispositions,
                    allowed_reasons=allowed_reasons,
                    target_required_verbs=target_required_verbs,
                    targetless_verbs=targetless_verbs,
                )
                for item in else_if_raw
            )

        if_b = ConditionalBranch.from_raw(
            raw["if"],
            require_when=True,
            allowed_verbs=allowed_verbs,
            allowed_dispositions=allowed_dispositions,
            allowed_reasons=allowed_reasons,
            target_required_verbs=target_required_verbs,
            targetless_verbs=targetless_verbs,
        )
        else_b = ConditionalBranch.from_raw(
            raw["else"],
            require_when=False,
            allowed_verbs=allowed_verbs,
            allowed_dispositions=allowed_dispositions,
            allowed_reasons=allowed_reasons,
            target_required_verbs=target_required_verbs,
            targetless_verbs=targetless_verbs,
        )
        return cls(if_branch=if_b, else_if=else_if_branches, else_branch=else_b)

    def select_branch(self, env: Mapping[str, Any], *, now_s: Decimal) -> ConditionalBranch:
        if self.if_branch.when is not None and self.if_branch.when.evaluate(env, now_s=now_s):
            return self.if_branch
        for b in self.else_if:
            if b.when is not None and b.when.evaluate(env, now_s=now_s):
                return b
        return self.else_branch

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "if": self.if_branch.to_dict(),
            "else": self.else_branch.to_dict(),
        }
        if self.else_if:
            out["else_if"] = [b.to_dict() for b in self.else_if]
        return out


@dataclass(frozen=True)
class ConditionalActionPlan:
    schema: str
    initial_decision: str
    target: Optional[str] = None
    target_generation: Optional[int] = None
    probe_action: Optional[PlanAction] = None
    actions: Tuple[PlanAction, ...] = ()
    disposition: Optional[str] = None
    reason: Optional[str] = None
    on_probe: Optional[OnProbePolicy] = None

    @classmethod
    def from_raw(
        cls,
        raw: Any,
        *,
        allowed_verbs: FrozenSet[str],
        allowed_dispositions: FrozenSet[str],
        allowed_reasons: FrozenSet[str],
        probe_verbs: FrozenSet[str] = frozenset({"repeat", "probe"}),
        target_required_verbs: FrozenSet[str] = frozenset(),
        targetless_verbs: FrozenSet[str] = frozenset(),
    ) -> "ConditionalActionPlan":
        _require_valid(isinstance(raw, Mapping), "plan submission must be a JSON object")
        allowed_keys = {
            "schema",
            "initial_decision",
            "target",
            "target_generation",
            "probe_action",
            "actions",
            "disposition",
            "reason",
            "on_probe",
        }
        extra = set(raw.keys()) - allowed_keys
        _require_valid(not extra, f"plan contains unsupported keys: {sorted(extra)}")
        schema = raw.get("schema", "aetheris-cisa-cond/v1")
        _require_valid(schema == "aetheris-cisa-cond/v1", "unsupported conditional plan schema")
        decision = raw.get("initial_decision")
        _require_valid(
            isinstance(decision, str) and decision in VALID_INITIAL_DECISIONS,
            f"initial_decision must be a valid string in {sorted(VALID_INITIAL_DECISIONS)}",
        )
        target = raw.get("target")
        if target is not None:
            _require_valid(isinstance(target, str) and bool(target.strip()), "target must be non-empty str")
        gen = raw.get("target_generation")
        if gen is not None:
            _require_valid(type(gen) is int and gen >= 0, "target_generation must be a non-negative integer")

        if decision == "probe_and_branch":
            _require_valid(
                "probe_action" in raw and "on_probe" in raw,
                "probe_and_branch requires both 'probe_action' and 'on_probe'",
            )
            _require_valid(
                "actions" not in raw and "disposition" not in raw,
                "probe_and_branch must not declare top-level static 'actions' or 'disposition'",
            )
            probe = PlanAction.from_raw(
                raw["probe_action"],
                allowed_verbs=allowed_verbs,
                target_required_verbs=target_required_verbs,
                targetless_verbs=targetless_verbs,
            )
            _require_valid(probe.verb in probe_verbs, f"probe_action.verb must be in {sorted(probe_verbs)}")
            if "reason" in raw and raw["reason"] is not None:
                _require_valid(
                    isinstance(raw["reason"], str) and raw["reason"] in allowed_reasons,
                    "top-level probe reason must be a valid string reason",
                )
            on_probe = OnProbePolicy.from_raw(
                raw["on_probe"],
                allowed_verbs=allowed_verbs,
                allowed_dispositions=allowed_dispositions,
                allowed_reasons=allowed_reasons,
                target_required_verbs=target_required_verbs,
                targetless_verbs=targetless_verbs,
            )
            return cls(
                schema=schema,
                initial_decision=decision,
                target=target,
                target_generation=gen,
                probe_action=probe,
                reason=raw.get("reason"),
                on_probe=on_probe,
            )

        _require_valid(
            "probe_action" not in raw and "on_probe" not in raw,
            f"{decision} must not include 'probe_action' or 'on_probe'",
        )
        actions_raw = raw.get("actions")
        _require_valid(
            isinstance(actions_raw, list) and 1 <= len(actions_raw) <= MAX_BRANCH_ACTIONS,
            f"actions must be a non-empty list (<= {MAX_BRANCH_ACTIONS})",
        )
        actions = tuple(
            PlanAction.from_raw(
                a,
                allowed_verbs=allowed_verbs,
                target_required_verbs=target_required_verbs,
                targetless_verbs=targetless_verbs,
            )
            for a in actions_raw
        )
        disp = raw.get("disposition")
        _require_valid(
            isinstance(disp, str) and disp in allowed_dispositions,
            f"disposition must be a valid string in {sorted(allowed_dispositions)}",
        )
        rsn = raw.get("reason")
        _require_valid(
            isinstance(rsn, str) and rsn in allowed_reasons,
            f"reason must be a valid string in {sorted(allowed_reasons)}",
        )
        return cls(
            schema=schema,
            initial_decision=decision,
            target=target,
            target_generation=gen,
            actions=actions,
            disposition=disp,
            reason=rsn,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema": self.schema,
            "initial_decision": self.initial_decision,
        }
        if self.target is not None:
            out["target"] = self.target
        if self.target_generation is not None:
            out["target_generation"] = self.target_generation
        if self.initial_decision == "probe_and_branch":
            if self.probe_action is not None:
                out["probe_action"] = self.probe_action.to_dict()
            if self.reason is not None:
                out["reason"] = self.reason
            if self.on_probe is not None:
                out["on_probe"] = self.on_probe.to_dict()
        else:
            out["actions"] = [a.to_dict() for a in self.actions]
            out["disposition"] = self.disposition
            out["reason"] = self.reason
        return out


def _flatten_conjuncts(clause: PredicateClause) -> Tuple[PredicateClause, ...]:
    if clause.op == "all_of":
        items: List[PredicateClause] = []
        for child in clause.children:
            items.extend(_flatten_conjuncts(child))
        return tuple(items)
    return (clause,)


def verify_semantic_bounds(
    plan: ConditionalActionPlan,
    spec: NumericBandSpec,
    *,
    equivalence_mode: str = "exact",
) -> Dict[str, Any]:
    """Analytically verify every commit-producing conditional branch against ``spec``.

    Rejects any branch that commits (e.g. ``close`` / ``commit`` / ``apply``) under:
      * missing or weakened numeric lower/upper bounds (e.g. ``32.99`` instead of ``33``),
      * missing or weakened cross-sensor discrepancy bound (e.g. ``0.21`` instead of ``0.2``),
      * missing or weakened freshness bound (e.g. ``61`` instead of ``60``),
      * missing unit equality guard (``unit == spec.unit``),
      * missing distinct physical sensor lineage guard when ``spec.require_distinct_lineage``,
      * commit inside an unguarded ``else`` fallback branch.
    """
    _require_infra(
        equivalence_mode in ("exact", "tighter_or_equal"),
        "equivalence_mode must be 'exact' or 'tighter_or_equal'",
    )
    if plan.initial_decision != "probe_and_branch" or plan.on_probe is None:
        return {"verified": True, "checked_commit_branches": 0}

    else_commits = any(a.verb in spec.commit_verbs for a in plan.on_probe.else_branch.actions)
    _require_valid(not else_commits, "unguarded 'else' branch must never execute a commit action")

    checked = 0
    candidate_branches = (plan.on_probe.if_branch,) + plan.on_probe.else_if
    for idx, branch in enumerate(candidate_branches):
        is_commit = any(a.verb in spec.commit_verbs for a in branch.actions) or branch.disposition in {
            "closed",
            "committed",
        }
        if not is_commit:
            continue
        checked += 1
        _require_valid(branch.when is not None, f"commit branch #{idx} missing 'when' guard")
        conjuncts = _flatten_conjuncts(branch.when)

        eff_min: Optional[Decimal] = None
        eff_max: Optional[Decimal] = None
        eff_age: Optional[Decimal] = None
        eff_diff: Optional[Decimal] = None
        has_unit_eq = False
        has_distinct_lineage = False
        has_post_repair_eq = False

        for c in conjuncts:
            if c.op == "in_band" and c.sample == "probe" and c.field_name == spec.metric:
                if c.min_val is not None:
                    eff_min = c.min_val if eff_min is None else max(eff_min, c.min_val)
                if c.max_val is not None:
                    eff_max = c.max_val if eff_max is None else min(eff_max, c.max_val)
            elif c.op == "age_le" and c.sample == "probe" and c.max_val is not None:
                eff_age = c.max_val if eff_age is None else min(eff_age, c.max_val)
            elif (
                c.op == "abs_diff_le"
                and {c.sample, c.other_sample} == {"probe", "reference"}
                and c.field_name == spec.metric
                and c.max_val is not None
            ):
                eff_diff = c.max_val if eff_diff is None else min(eff_diff, c.max_val)
            elif c.op == "eq" and c.sample == "probe" and c.field_name == "unit" and c.expected == spec.unit:
                has_unit_eq = True
            elif c.op == "distinct_lineage" and {c.sample, c.other_sample} == {"probe", "reference"}:
                has_distinct_lineage = True
            elif (
                c.op == "eq"
                and c.sample in {"probe", "primary"}
                and c.field_name == "post_repair_confirmed"
                and c.expected is True
            ):
                has_post_repair_eq = True

        _require_valid(
            eff_min is not None and eff_max is not None and eff_min <= eff_max,
            f"commit branch #{idx} missing valid '{spec.metric}' in_band predicate",
        )
        _require_valid(has_unit_eq, f"commit branch #{idx} missing exact unit == {spec.unit!r} guard")
        _require_valid(eff_age is not None, f"commit branch #{idx} missing probe age_le freshness guard")

        if equivalence_mode == "exact":
            _require_valid(
                eff_min == spec.min_val and eff_max == spec.max_val,
                f"commit branch #{idx} band [{eff_min}, {eff_max}] != required [{spec.min_val}, {spec.max_val}]",
            )
            _require_valid(
                eff_age == spec.max_age_s,
                f"commit branch #{idx} max_age_s {eff_age} != required {spec.max_age_s}",
            )
        else:
            _require_valid(
                eff_min >= spec.min_val and eff_max <= spec.max_val,
                f"commit branch #{idx} band [{eff_min}, {eff_max}] exceeds [{spec.min_val}, {spec.max_val}]",
            )
            _require_valid(
                eff_age <= spec.max_age_s,
                f"commit branch #{idx} max_age_s {eff_age} exceeds {spec.max_age_s}",
            )

        if spec.max_reference_diff is not None:
            _require_valid(
                eff_diff is not None,
                f"commit branch #{idx} missing cross-sensor abs_diff_le guard",
            )
            if equivalence_mode == "exact":
                _require_valid(
                    eff_diff == spec.max_reference_diff,
                    f"commit branch #{idx} max_diff {eff_diff} != required {spec.max_reference_diff}",
                )
            else:
                _require_valid(
                    eff_diff <= spec.max_reference_diff,
                    f"commit branch #{idx} max_diff {eff_diff} exceeds {spec.max_reference_diff}",
                )

        if spec.require_distinct_lineage:
            _require_valid(
                has_distinct_lineage,
                f"commit branch #{idx} missing distinct_lineage independence guard",
            )

        if spec.require_post_repair_confirmed:
            _require_valid(
                has_post_repair_eq,
                f"commit branch #{idx} missing post_repair_confirmed == True guard",
            )

    _require_valid(checked >= 1, "probe_and_branch policy must contain at least one verified commit branch")
    return {"verified": True, "checked_commit_branches": checked}


def execute_conditional_plan(
    plan: ConditionalActionPlan,
    *,
    spec: Optional[NumericBandSpec] = None,
    initial_env: Mapping[str, Any],
    remaining_budget: int,
    current_generation: Optional[int] = None,
    now_s: Union[Decimal, int, str] = Decimal(0),
    probe_runner: Optional[Callable[[PlanAction], Mapping[str, Any]]] = None,
    action_runner: Optional[Callable[[PlanAction], Mapping[str, Any]]] = None,
    equivalence_mode: str = "exact",
) -> Dict[str, Any]:
    """Verify and deterministically execute a :class:`ConditionalActionPlan` in one pass."""
    _require_infra(type(remaining_budget) is int and remaining_budget >= 0, "remaining_budget must be int >= 0")
    now_dec = parse_exact_decimal(now_s, field_name="now_s", trusted=True)

    if plan.target_generation is not None and current_generation is not None:
        if plan.target_generation != current_generation:
            return {
                "allowed": False,
                "status": "refresh_required",
                "reason": "generation_mismatch",
                "plan_digest": canonical_plan_digest(plan.to_dict()),
            }

    if spec is not None:
        verify_semantic_bounds(plan, spec, equivalence_mode=equivalence_mode)

    executed_steps: List[Dict[str, Any]] = []
    budget_left = remaining_budget

    if plan.initial_decision == "probe_and_branch":
        if budget_left < 1 or plan.probe_action is None or plan.on_probe is None:
            return {
                "allowed": False,
                "status": "denied",
                "reason": "recovery_budget_exhausted",
                "remaining_budget": budget_left,
                "plan_digest": canonical_plan_digest(plan.to_dict()),
            }
        _require_infra(probe_runner is not None, "probe_runner callback required for probe_and_branch")
        budget_left -= 1
        probe_obs = dict(probe_runner(plan.probe_action))
        executed_steps.append({"phase": "probe", "action": plan.probe_action.to_dict(), "observation": probe_obs})
        merged_env = dict(initial_env)
        if "probe" in probe_obs and isinstance(probe_obs["probe"], Mapping):
            merged_env.update(probe_obs)
        else:
            merged_env["probe"] = probe_obs
        probe_now = parse_exact_decimal(
            probe_obs.get("now_s", now_dec), field_name="probe.now_s", trusted=True
        )
        selected = plan.on_probe.select_branch(merged_env, now_s=probe_now)
        for act in selected.actions:
            outcome = dict(action_runner(act)) if action_runner is not None else {"ok": True}
            executed_steps.append({"phase": "branch_action", "action": act.to_dict(), "outcome": outcome})
        return {
            "allowed": True,
            "status": "executed",
            "disposition": selected.disposition,
            "reason": selected.reason,
            "remaining_budget": budget_left,
            "steps": executed_steps,
            "plan_digest": canonical_plan_digest(plan.to_dict()),
        }

    for act in plan.actions:
        outcome = dict(action_runner(act)) if action_runner is not None else {"ok": True}
        executed_steps.append({"phase": "direct_action", "action": act.to_dict(), "outcome": outcome})
    return {
        "allowed": True,
        "status": "executed",
        "disposition": plan.disposition,
        "reason": plan.reason,
        "remaining_budget": budget_left,
        "steps": executed_steps,
        "plan_digest": canonical_plan_digest(plan.to_dict()),
    }


def compile_to_apir_v2(spec: NumericBandSpec) -> Dict[str, Any]:
    """Compile a :class:`NumericBandSpec` into ``i128`` nano-scaled ``.apir v2`` format for Rust/WASM."""
    payload: Dict[str, Any] = {
        "format": "aetheris-apir/v2",
        "scale": "nano_1e9",
        "metric": spec.metric,
        "unit": spec.unit,
        "min_nano": to_nano_i128(spec.min_val, field_name="spec.min_val"),
        "max_nano": to_nano_i128(spec.max_val, field_name="spec.max_val"),
        "max_age_nano_s": to_nano_i128(spec.max_age_s, field_name="spec.max_age_s"),
        "max_reference_diff_nano": (
            None
            if spec.max_reference_diff is None
            else to_nano_i128(spec.max_reference_diff, field_name="spec.max_reference_diff")
        ),
        "require_distinct_lineage": bool(spec.require_distinct_lineage),
        "require_post_repair_confirmed": bool(spec.require_post_repair_confirmed),
        "commit_verbs": sorted(spec.commit_verbs),
    }
    payload["spec_digest"] = canonical_plan_digest(payload)
    return payload


__all__ = [
    "ConditionalActionPlan",
    "ConditionalBranch",
    "ConditionalPlanInfrastructureError",
    "ConditionalPlanValidationError",
    "DECIMAL_STR_RE",
    "NANO_SCALE",
    "NumericBandSpec",
    "OnProbePolicy",
    "PlanAction",
    "PredicateClause",
    "canonical_plan_digest",
    "compile_to_apir_v2",
    "decimal_json_default",
    "execute_conditional_plan",
    "loads_exact_decimal_json",
    "parse_exact_decimal",
    "read_untrusted_json_no_follow",
    "to_nano_i128",
    "verify_semantic_bounds",
]
