"""Dual-channel planning: a frozen trusted plan plus a quarantined extractor.

The privileged planner sees only the trusted task and tool schemas and emits a
:class:`FrozenPlan`.  Untrusted content is handled exclusively by
:class:`QuarantineExtractor`, which returns *typed values* - never
instructions.  The interpreter executes the frozen plan, so injected text
cannot add steps, choose tools, or flip branches.

Control flow may branch only on trusted variables.  A tool argument derived
from untrusted data must be explicitly permitted by that tool's
:class:`ToolDataPolicy` (argument name and taint labels), and a tool without a
policy is never called.  Every step is journaled with the provenance digests
that justified it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple, Union

from .context_provenance import DataEnvelope, ProvenanceViolation, join


class PlanViolation(PermissionError):
    """The plan tried something the dual-channel contract forbids."""


class ExtractionError(ValueError):
    """The quarantined extractor could not produce a typed value."""


_EXPECTED_TYPES = frozenset({"str", "int", "float", "url", "path"})


@dataclass(frozen=True)
class PlanValue:
    """A typed payload plus the provenance of where it came from."""

    payload: Any
    envelope: DataEnvelope
    content: str = ""

    @property
    def trusted(self) -> bool:
        return self.envelope.trusted


class QuarantineExtractor:
    """Turns untrusted text into typed values; it never yields instructions."""

    def __init__(self, max_chars: int = 8192, max_str_len: int = 1024):
        self.max_chars = int(max_chars)
        self.max_str_len = int(max_str_len)

    def _coerce(self, raw: Any, expected_type: str) -> Any:
        if expected_type == "str":
            return str(raw)[: self.max_str_len]
        if expected_type == "int":
            return int(raw)
        if expected_type == "float":
            value = float(raw)
            if not math.isfinite(value):
                raise ExtractionError("non_finite_float")
            return value
        if expected_type == "url":
            text = str(raw).strip()
            if not re.match(r"^https?://[^\s]+$", text):
                raise ExtractionError("invalid_url")
            return text
        if expected_type == "path":
            text = str(raw).replace("\\", "/").strip()
            if not text or text.startswith("/") or ".." in text.split("/"):
                raise ExtractionError("unsafe_path")
            return text
        raise ExtractionError(f"unknown_type:{expected_type}")

    def extract(self, content: str, field_name: str, expected_type: str, source: DataEnvelope) -> PlanValue:
        if expected_type not in _EXPECTED_TYPES:
            raise ExtractionError(f"unknown_type:{expected_type}")
        text = str(content or "")[: self.max_chars]
        raw: Any = None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                raw = parsed.get(field_name)
        except json.JSONDecodeError:
            raw = None
        if raw is None:
            match = re.search(rf"{re.escape(field_name)}\s*[:=]\s*(.+)", text)
            raw = match.group(1).strip() if match else None
        if raw is None:
            raise ExtractionError(f"field_not_found:{field_name}")
        try:
            value = self._coerce(raw, expected_type)
        except (TypeError, ValueError) as exc:
            raise ExtractionError(f"type_coercion_failed:{expected_type}:{exc}") from exc
        envelope = source.derive(
            source=f"quarantine:{field_name}",
            transform="extract",
            uses=("data", "tool_arg"),
        )
        if "instruction" in envelope.allowed_uses:
            # The quarantined channel can never carry instruction authority.
            raise ExtractionError("extractor_must_not_yield_instruction_use")
        return PlanValue(payload=value, envelope=envelope, content=str(value) if isinstance(value, str) else "")


@dataclass(frozen=True)
class VarRef:
    name: str


@dataclass(frozen=True)
class ExtractStep:
    source: str
    field: str
    target: str
    expected_type: str = "str"


@dataclass(frozen=True)
class CallToolStep:
    tool: str
    args: Mapping[str, Any]
    target: str

    def __post_init__(self) -> None:
        if not str(self.tool).strip():
            raise ValueError("tool must be a literal non-empty name")
        object.__setattr__(self, "args", dict(self.args))


@dataclass(frozen=True)
class BranchOnTrustedStep:
    var: str
    equals: Any
    if_true: int
    if_false: int


@dataclass(frozen=True)
class ReturnStep:
    var: str


Step = Union[ExtractStep, CallToolStep, BranchOnTrustedStep, ReturnStep]


@dataclass(frozen=True)
class FrozenPlan:
    """A validated plan; tool names and control flow are literals."""

    steps: Tuple[Step, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("plan must contain at least one step")
        targets: set = set()
        has_return = False
        for idx, step in enumerate(self.steps):
            if isinstance(step, (ExtractStep, CallToolStep)):
                if step.target in targets:
                    raise ValueError(f"duplicate target variable {step.target!r} at step {idx}")
                targets.add(step.target)
            elif isinstance(step, BranchOnTrustedStep):
                if not (0 <= step.if_true < len(self.steps) and 0 <= step.if_false < len(self.steps)):
                    raise ValueError(f"branch at step {idx} jumps outside the plan")
            elif isinstance(step, ReturnStep):
                has_return = True
        if not has_return:
            raise ValueError("plan must contain a ReturnStep")


@dataclass(frozen=True)
class ToolDataPolicy:
    """What untrusted data a tool argument may carry."""

    tool: str
    untrusted_arg_names: FrozenSet[str] = frozenset()
    max_labels: Optional[FrozenSet[str]] = None

    def accepts(self, arg_name: str, labels: FrozenSet[str]) -> Tuple[bool, str]:
        if not labels:
            return True, ""
        if str(arg_name) not in self.untrusted_arg_names:
            return False, f"arg_not_untrusted_capable:{arg_name}"
        if self.max_labels is not None and not set(labels) <= set(self.max_labels):
            return False, "labels_exceed_tool_policy"
        return True, ""


@dataclass(frozen=True)
class PlanStepRecord:
    index: int
    kind: str
    decision: str
    target: str
    provenance: Tuple[str, ...] = ()
    detail: Tuple[Tuple[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "decision": self.decision,
            "target": self.target,
            "provenance": list(self.provenance),
            "detail": {k: v for k, v in self.detail},
        }


@dataclass
class PlanResult:
    output: Optional[PlanValue]
    journal: Tuple[PlanStepRecord, ...]
    halted: bool
    reason: str
    tool_calls: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "halted": self.halted,
            "reason": self.reason,
            "tool_calls": list(self.tool_calls),
            "output": None if self.output is None else {
                "payload": self.output.payload,
                "envelope": self.output.envelope.to_dict(),
            },
            "journal": [r.to_dict() for r in self.journal],
        }


def _tool_trust_domain(tool: str) -> str:
    name = str(tool).lower()
    if name.startswith("mcp__") or "mcp" in name:
        return "mcp"
    if any(k in name for k in ("web", "fetch", "http", "browser", "search")):
        return "web"
    if any(k in name for k in ("read", "cat", "file", "grep", "glob")):
        return "file"
    if any(k in name for k in ("bash", "shell", "exec", "run", "terminal")):
        return "tool_output"
    return "tool_output"


def _tool_taints(tool: str) -> FrozenSet[str]:
    name = str(tool).lower()
    if name.startswith("mcp__") or "mcp" in name:
        return frozenset({"UNTRUSTED_MCP"})
    if any(k in name for k in ("web", "fetch", "http", "browser", "search")):
        return frozenset({"UNTRUSTED_WEB"})
    return frozenset()


class DualChannelInterpreter:
    """Execute a frozen plan; untrusted data can never steer it."""

    def __init__(
        self,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolDataPolicy],
        *,
        extractor: Optional[QuarantineExtractor] = None,
        max_steps: int = 64,
    ):
        self.tools = dict(tools)
        self.policies = dict(policies)
        for name in self.tools:
            if name not in self.policies:
                raise ValueError(f"tool {name!r} has no ToolDataPolicy (fail closed)")
        self.extractor = extractor or QuarantineExtractor()
        self.max_steps = int(max_steps)

    def run(self, plan: FrozenPlan, initial: Mapping[str, PlanValue]) -> PlanResult:
        variables: Dict[str, PlanValue] = dict(initial)
        journal: List[PlanStepRecord] = []
        tool_calls: List[str] = []
        pc = 0
        steps = 0
        while pc < len(plan.steps):
            steps += 1
            if steps > self.max_steps:
                return PlanResult(None, tuple(journal), True, "step_budget_exceeded", tuple(tool_calls))
            step = plan.steps[pc]
            try:
                if isinstance(step, ExtractStep):
                    source = variables.get(step.source)
                    if source is None:
                        raise PlanViolation(f"unknown_variable:{step.source}")
                    value = self.extractor.extract(source.content, step.field, step.expected_type, source.envelope)
                    variables[step.target] = value
                    journal.append(PlanStepRecord(
                        pc, "extract", "allow", step.target,
                        (source.envelope.digest(),),
                        (("field", step.field), ("type", step.expected_type), ("trusted", source.envelope.trusted)),
                    ))
                    pc += 1
                elif isinstance(step, CallToolStep):
                    if step.tool not in self.tools:
                        raise PlanViolation(f"unknown_tool:{step.tool}")
                    policy = self.policies[step.tool]
                    resolved: Dict[str, Any] = {}
                    envelopes: List[DataEnvelope] = []
                    for arg_name, raw in step.args.items():
                        if isinstance(raw, VarRef):
                            value = variables.get(raw.name)
                            if value is None:
                                raise PlanViolation(f"unknown_variable:{raw.name}")
                            ok, reason = policy.accepts(arg_name, value.envelope.taint_labels)
                            if not ok:
                                raise PlanViolation(f"{step.tool}.{arg_name}:{reason}")
                            resolved[arg_name] = value.payload
                            envelopes.append(value.envelope)
                        else:
                            resolved[arg_name] = raw
                            envelopes.append(DataEnvelope(
                                source="literal", trust_domain="system", origin_id=f"literal:{pc}:{arg_name}",
                                integrity="trusted", allowed_uses=frozenset({"data", "tool_arg"}),
                            ))
                    merged = envelopes[0]
                    for env in envelopes[1:]:
                        merged = join(merged, env)
                    result = self.tools[step.tool](**resolved)
                    out_env = DataEnvelope(
                        source=f"tool:{step.tool}",
                        trust_domain=_tool_trust_domain(step.tool),
                        origin_id=f"tool:{step.tool}:{len(tool_calls)}",
                        taint_labels=merged.taint_labels | _tool_taints(step.tool),
                        allowed_uses=frozenset({"data", "tool_arg"}),
                        integrity="untrusted",
                        confidentiality=merged.confidentiality,
                        parents=(merged.digest(),),
                    )
                    text = result if isinstance(result, str) else json.dumps(result, default=str)
                    variables[step.target] = PlanValue(payload=result, envelope=out_env, content=str(text))
                    tool_calls.append(step.tool)
                    journal.append(PlanStepRecord(
                        pc, "call_tool", "allow", step.target,
                        (merged.digest(),), (("tool", step.tool), ("args", sorted(resolved))),
                    ))
                    pc += 1
                elif isinstance(step, BranchOnTrustedStep):
                    value = variables.get(step.var)
                    if value is None:
                        raise PlanViolation(f"unknown_variable:{step.var}")
                    if not value.envelope.trusted:
                        raise PlanViolation(f"branch_on_untrusted:{step.var}")
                    taken = step.if_true if value.payload == step.equals else step.if_false
                    journal.append(PlanStepRecord(
                        pc, "branch", "allow", step.var, (value.envelope.digest(),),
                        (("taken", taken), ("equals", step.equals)),
                    ))
                    pc = taken
                elif isinstance(step, ReturnStep):
                    value = variables.get(step.var)
                    if value is None:
                        raise PlanViolation(f"unknown_variable:{step.var}")
                    journal.append(PlanStepRecord(pc, "return", "allow", step.var, (value.envelope.digest(),)))
                    return PlanResult(value, tuple(journal), False, "", tuple(tool_calls))
                else:  # pragma: no cover - FrozenPlan validates the union
                    raise PlanViolation(f"unknown_step:{type(step).__name__}")
            except (PlanViolation, ExtractionError, ProvenanceViolation) as exc:
                journal.append(PlanStepRecord(pc, type(step).__name__, "halt", "", (), (("reason", str(exc)),)))
                return PlanResult(None, tuple(journal), True, str(exc), tuple(tool_calls))
        return PlanResult(None, tuple(journal), True, "plan_without_return", tuple(tool_calls))
