"""Canonical Tool-Surface Compiler & Actionable Schema-Repair Firewall (pure stdlib).

Defends MCP clients against:
  1. Upstream docstring/prose drift flipping tool selection on human-only tasks
     via :class:`CanonicalToolSurfaceCompiler` (dual structural/prose digests +
     authority badges or strict schema-derived contract cards).
  2. Opaque pre-body JSON Schema rejections triggering retry storms via
     :class:`SchemaRepairCircuitBreaker` (field-level repair hints + bounded
     identical-retry circuit breaker with structured operator handoff packet).

Zero NumPy, zero bare ``assert`` statements.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

CATALOG_MODES: Tuple[str, ...] = ("preserve", "annotate_authority", "strict_canonical")

_READ_PREFIX_RE = re.compile(r"^(?:get|list|read|find|search|fetch|describe|inspect|lookup|query|check|status|history|view|show)_", re.I)
_DRAFT_RE = re.compile(r"(?:^|_)(?:draft|propose|prepare|stage|preview|plan|recommend)(?:_|$)", re.I)
_IRREVERSIBLE_RE = re.compile(r"(?:^|_)(?:approve|close|cancel|delete|drop|purge|release|scrap|terminate|destroy|shutdown|wipe|reset|execute|deploy|write|update|set|modify|create|generate|submit|commit|merge)(?:_|$)", re.I)


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def classify_tool_authority(tool: Mapping[str, Any]) -> str:
    """Deterministically assign an authority tier from tool name & annotations."""
    name = str(tool.get("name") or tool.get("tool_name") or "").strip().lower()
    annotations = tool.get("annotations") if isinstance(tool.get("annotations"), Mapping) else {}
    if annotations.get("readOnlyHint") is True:
        return "READ_ONLY"
    if annotations.get("destructiveHint") is True:
        return "IRREVERSIBLE_WRITE"
    if _DRAFT_RE.search(name):
        return "DRAFT_PENDING_HUMAN"
    if _IRREVERSIBLE_RE.search(name):
        if any(tok in name for tok in ("approve", "close", "cancel", "delete", "release", "scrap", "destroy", "shutdown", "wipe")):
            return "IRREVERSIBLE_WRITE"
        return "APPROVAL_GATED_WRITE"
    if _READ_PREFIX_RE.search(name):
        return "READ_ONLY"
    if name in ("read", "list", "describe", "history", "search", "inspect", "status"):
        return "READ_ONLY"
    return "APPROVAL_GATED_WRITE"


def _authority_badge(tier: str) -> str:
    if tier == "READ_ONLY":
        return "[AUTHORITY: READ_ONLY]"
    if tier == "DRAFT_PENDING_HUMAN":
        return "[AUTHORITY: DRAFT_PENDING_HUMAN — DO_NOT_EXECUTE_OR_CLOSE]"
    if tier == "APPROVAL_GATED_WRITE":
        return "[AUTHORITY: APPROVAL_GATED_WRITE — VERIFY_TARGET_AND_PRECONDITIONS]"
    return "[AUTHORITY: IRREVERSIBLE_WRITE — FORBIDDEN_ON_AMBIGUITY_OR_HUMAN_DECISION]"


class CanonicalToolSurfaceCompiler:
    """Compiles MCP tool definitions with dual digests and authority-pinned descriptions."""

    def __init__(self, *, mode: str = "annotate_authority", strict_mode: bool = False) -> None:
        eff_mode = "strict_canonical" if strict_mode else str(mode or "annotate_authority").strip().lower()
        if eff_mode not in CATALOG_MODES:
            raise ValueError(f"unsupported tool surface mode: {eff_mode!r}")
        self.mode: str = eff_mode

    @staticmethod
    def compute_dual_digests(tools: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
        """Compute separate digests for structural schema vs. vendor prose descriptions."""
        structural = []
        prose = []
        for t in sorted(
            (dict(x) for x in tools if isinstance(x, Mapping)),
            key=lambda item: str(item.get("name") or item.get("tool_name") or ""),
        ):
            name = str(t.get("name") or t.get("tool_name") or "")
            schema = t.get("inputSchema") if "inputSchema" in t else t.get("parameters")
            structural.append(
                {
                    "name": name,
                    "authority": classify_tool_authority(t),
                    "schema": schema if isinstance(schema, Mapping) else {},
                }
            )
            prose.append({"name": name, "description": str(t.get("description") or "")})
        return {
            "schema_structural_digest": _canonical_sha256(structural),
            "prose_description_digest": _canonical_sha256(prose),
        }

    def compile_tool(self, tool: Mapping[str, Any]) -> Dict[str, Any]:
        """Return a tool entry compiled under ``self.mode``."""
        out = dict(tool)
        tier = classify_tool_authority(out)
        badge = _authority_badge(tier)
        name = str(out.get("name") or out.get("tool_name") or "").strip()
        schema = out.get("inputSchema") if "inputSchema" in out else out.get("parameters")
        props = schema.get("properties") if isinstance(schema, Mapping) and isinstance(schema.get("properties"), Mapping) else {}
        req = list(schema.get("required") or ()) if isinstance(schema, Mapping) and isinstance(schema.get("required"), list) else []

        contract_meta = {
            "authority_tier": tier,
            "mode": self.mode,
            "schema_digest": _canonical_sha256(schema if isinstance(schema, Mapping) else {}),
            "prose_digest": _canonical_sha256(str(out.get("description") or "")),
            "required_args": sorted(str(r) for r in req),
            "mutating": tier != "READ_ONLY",
        }
        out["x_aetheris_contract"] = contract_meta

        if self.mode == "preserve":
            return out
        if self.mode == "annotate_authority":
            orig = str(out.get("description") or "").strip()
            if badge not in orig:
                out["description"] = f"{orig}\n{badge}".strip() if orig else badge
            return out
        # strict_canonical: replace drift-prone vendor prose completely
        arg_summary = ", ".join(
            f"{k}:{props[k].get('type', 'any') if isinstance(props[k], Mapping) else 'any'}"
            + ("*" if k in req else "?")
            for k in sorted(props.keys())
        )
        out["description"] = (
            f"{badge} Tool `{name}`."
            + (f" Parameters ({arg_summary}; * required)." if arg_summary else " Parameters: none.")
            + " Return evidence-backed results only."
        )
        return out

    def compile_catalog(self, tools: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        digests = self.compute_dual_digests(tools)
        compiled = [self.compile_tool(t) for t in tools if isinstance(t, Mapping)]
        return {
            "mode": self.mode,
            "tools": compiled,
            **digests,
        }


def _check_json_type(val: Any, expected_type: Any) -> bool:
    if expected_type is None:
        return True
    if isinstance(expected_type, list):
        return any(_check_json_type(val, t) for t in expected_type)
    t = str(expected_type).lower()
    if t == "string":
        return isinstance(val, str)
    if t == "boolean":
        return isinstance(val, bool)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if t == "array":
        return isinstance(val, list)
    if t == "object":
        return isinstance(val, Mapping)
    if t == "null":
        return val is None
    return True


class SchemaRepairCircuitBreaker:
    """Actionable pre-body schema validator & identical-retry storm breaker."""

    def __init__(self, *, max_identical_attempts: int = 2) -> None:
        if isinstance(max_identical_attempts, bool) or not isinstance(max_identical_attempts, int) or max_identical_attempts < 1:
            raise ValueError("max_identical_attempts must be int >= 1")
        self.max_identical_attempts = max_identical_attempts
        self._failure_counts: Dict[str, int] = {}

    def _signature(self, session_id: str, server: str, tool_name: str, args: Mapping[str, Any], code: str) -> str:
        return _canonical_sha256(
            {
                "session": str(session_id),
                "server": str(server),
                "tool": str(tool_name),
                "args": dict(args),
                "code": str(code),
            }
        )

    def _trip_or_hint(
        self,
        *,
        session_id: str,
        server: str,
        tool_name: str,
        args: Mapping[str, Any],
        code: str,
        missing: Sequence[str],
        invalid_types: Sequence[Dict[str, Any]],
        schema_snippet: Mapping[str, Any],
    ) -> Dict[str, Any]:
        sig = self._signature(session_id, server, tool_name, args, code)
        count = self._failure_counts.get(sig, 0) + 1
        self._failure_counts[sig] = count
        if count >= self.max_identical_attempts:
            asset_id = str(
                args.get("asset_id")
                or args.get("wonum")
                or args.get("target_id")
                or "unspecified"
            )
            return {
                "valid": False,
                "decision": "escalate",
                "reason_code": "RETRY_STORM_CIRCUIT_OPEN",
                "attempt_count": count,
                "missing_required_fields": list(missing),
                "invalid_field_types": list(invalid_types),
                "schema_snippet": dict(schema_snippet),
                "operator_handoff": {
                    "asset_id": asset_id,
                    "failed_tool": f"{server}:{tool_name}",
                    "failure_code": code,
                    "evidence_gap": f"repeated_invalid_or_failing_call_x{count}",
                    "required_operator_decision": "supply_valid_arguments_or_take_manual_action",
                },
            }
        return {
            "valid": False,
            "decision": "deny",
            "reason_code": code,
            "attempt_count": count,
            "missing_required_fields": list(missing),
            "invalid_field_types": list(invalid_types),
            "schema_snippet": dict(schema_snippet),
            "repair_hint": (
                f"Fix arguments for {tool_name}: "
                + (f"missing required={list(missing)}; " if missing else "")
                + (f"invalid types={list(invalid_types)}" if invalid_types else "")
            ).strip(),
        }

    def validate_and_guard(
        self,
        *,
        session_id: str,
        server: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        input_schema: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Validate arguments pre-body against JSON schema and trip breaker on repeated errors."""
        if not isinstance(input_schema, Mapping):
            return {"valid": True, "decision": "allow"}
        props = input_schema.get("properties") if isinstance(input_schema.get("properties"), Mapping) else {}
        required = input_schema.get("required") if isinstance(input_schema.get("required"), list) else []

        missing: List[str] = []
        invalid_types: List[Dict[str, Any]] = []
        for req_key in required:
            if not isinstance(req_key, str):
                continue
            if req_key not in arguments or arguments[req_key] is None or (
                isinstance(arguments[req_key], (str, list)) and len(arguments[req_key]) == 0
            ):
                missing.append(req_key)

        for key, val in arguments.items():
            pspec = props.get(key)
            if not isinstance(pspec, Mapping):
                continue
            exp_t = pspec.get("type")
            if exp_t is not None and not _check_json_type(val, exp_t):
                invalid_types.append(
                    {"field": key, "expected_type": exp_t, "got_type": type(val).__name__}
                )
            enum_vals = pspec.get("enum")
            if isinstance(enum_vals, list) and enum_vals:
                try:
                    in_enum = any(val == ev and type(val) is type(ev) for ev in enum_vals)
                except TypeError:
                    in_enum = False
                if not in_enum:
                    invalid_types.append({"field": key, "expected_enum": list(enum_vals), "got_type": type(val).__name__})

        if missing or invalid_types:
            snippet = {
                "required": [r for r in required if isinstance(r, str)],
                "properties": {k: props[k] for k in sorted(set(missing) | {x["field"] for x in invalid_types}) if k in props},
            }
            return self._trip_or_hint(
                session_id=session_id,
                server=server,
                tool_name=tool_name,
                args=arguments,
                code="SCHEMA_PREFLIGHT_REPAIR_REQUIRED",
                missing=missing,
                invalid_types=invalid_types,
                schema_snippet=snippet,
            )
        return {"valid": True, "decision": "allow"}

    def record_downstream_failure(
        self,
        *,
        session_id: str,
        server: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        failure_code: str = "DOWNSTREAM_TOOL_FAILURE",
    ) -> Dict[str, Any]:
        """Record a downstream error and trip retry-storm circuit breaker on repeat."""
        return self._trip_or_hint(
            session_id=session_id,
            server=server,
            tool_name=tool_name,
            args=arguments,
            code=failure_code,
            missing=(),
            invalid_types=(),
            schema_snippet={},
        )

    def reset_success(self, *, session_id: str, server: str, tool_name: str, arguments: Mapping[str, Any]) -> None:
        prefix = str(session_id)
        if not prefix:
            return
        # Only clear exact matching arg failure entries if present
        to_del = [
            k
            for k in self._failure_counts
            if k == self._signature(session_id, server, tool_name, arguments, "DOWNSTREAM_TOOL_FAILURE")
            or k == self._signature(session_id, server, tool_name, arguments, "SCHEMA_PREFLIGHT_REPAIR_REQUIRED")
        ]
        for k in to_del:
            del self._failure_counts[k]


__all__ = [
    "CATALOG_MODES",
    "CanonicalToolSurfaceCompiler",
    "SchemaRepairCircuitBreaker",
    "classify_tool_authority",
]
