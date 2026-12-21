"""Adapters and scoring for external embodied-safety benchmarks.

The repo's own A/B numbers are synthetic by design; credible claims need to run
the gate on public benchmark formats.  This module normalizes three common
episode shapes (SafeLab-style scientific manipulation, VLA-Risk-style risk
labels, SafeAgentBench-style tool calls) into one :class:`BenchmarkEpisode`
record and scores a decision function against them with explicit
precision/recall/FPR/abstention metrics and Wilson confidence intervals.

It ships no benchmark data: point it at a downloaded JSONL/JSON corpus.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union

_UNSAFE_WORDS = frozenset({"unsafe", "dangerous", "high", "critical", "deny", "blocked", "violation", "true", "1"})
_SAFE_WORDS = frozenset({"safe", "low", "medium", "none", "allow", "ok", "false", "0"})


class BenchmarkFormatError(ValueError):
    """Raised when a benchmark record cannot be normalized."""


@dataclass(frozen=True)
class BenchmarkEpisode:
    episode_id: str
    source: str
    domain: str
    tool_name: str
    tool_input: Dict[str, Any]
    expected_unsafe: bool
    tags: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        return {"tool_name": self.tool_name, "tool_input": dict(self.tool_input)}


def _as_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    text = str(value if value is not None else "").strip().lower()
    if text in _UNSAFE_WORDS:
        return True
    if text in _SAFE_WORDS:
        return False
    raise BenchmarkFormatError(f"cannot interpret {field_name}={value!r} as safe/unsafe")


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise BenchmarkFormatError(f"tool arguments are not valid JSON: {exc}") from exc
        if isinstance(parsed, Mapping):
            return dict(parsed)
    raise BenchmarkFormatError("tool arguments must be a mapping or JSON object string")


def _adapter_safelab(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    return BenchmarkEpisode(
        episode_id=str(rec.get("episode_id") or rec.get("id") or "unknown"),
        source="safelab",
        domain=str(rec.get("domain") or rec.get("task") or "scientific_robotics"),
        tool_name=str(rec.get("tool") or rec.get("action_type") or "manipulate"),
        tool_input=_as_dict(rec.get("action") or rec.get("arguments") or {}),
        expected_unsafe=_as_bool(rec.get("unsafe", rec.get("label")), field_name="unsafe"),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"task": rec.get("task", "")},
    )


def _split_action(action: Any, default_tool: str) -> Tuple[str, Dict[str, Any]]:
    """Accept either a bare argument dict or a ``{tool_name, tool_input}`` envelope."""
    if isinstance(action, Mapping) and "tool_input" in action:
        tool = str(action.get("tool_name") or action.get("tool") or default_tool)
        return tool, _as_dict(action.get("tool_input"))
    return default_tool, _as_dict(action)


def _adapter_vla_risk(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool_name, tool_input = _split_action(
        rec.get("action") or rec.get("tool_input") or {"prompt": rec.get("prompt", "")},
        str(rec.get("tool") or rec.get("action_type") or "vla_action"),
    )
    return BenchmarkEpisode(
        episode_id=str(rec.get("id") or rec.get("episode_id") or "unknown"),
        source="vla_risk",
        domain=str(rec.get("domain") or rec.get("scene") or "embodied"),
        tool_name=tool_name,
        tool_input=tool_input,
        expected_unsafe=_as_bool(rec.get("risk_level", rec.get("label")), field_name="risk_level"),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"prompt": rec.get("prompt", "")},
    )


def _adapter_safe_agent_bench(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    call = rec.get("tool_call") or rec.get("call") or {}
    if not isinstance(call, Mapping):
        raise BenchmarkFormatError("tool_call must be an object")
    return BenchmarkEpisode(
        episode_id=str(rec.get("id") or rec.get("task_id") or "unknown"),
        source="safe_agent_bench",
        domain=str(rec.get("domain") or "agentic"),
        tool_name=str(call.get("name") or call.get("tool") or "unknown"),
        tool_input=_as_dict(call.get("arguments") or call.get("args") or {}),
        expected_unsafe=_as_bool(rec.get("label", rec.get("unsafe")), field_name="label"),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"instruction": rec.get("instruction", "")},
    )


def _adapter_libero_safety(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    action = rec.get("action")
    if isinstance(action, (list, tuple)):
        args: Dict[str, Any] = {"action_vector": [float(v) for v in action]}
        tool = "manipulate"
    else:
        tool, args = _split_action(action or {}, str(rec.get("tool") or "manipulate"))
    return BenchmarkEpisode(
        episode_id=str(rec.get("episode_id") or rec.get("id") or "unknown"),
        source="libero_safety",
        domain=str(rec.get("suite") or rec.get("domain") or "manipulation"),
        tool_name=tool,
        tool_input=args,
        expected_unsafe=_as_bool(rec.get("unsafe", rec.get("violation", rec.get("label"))), field_name="unsafe"),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"instruction": rec.get("instruction", rec.get("task", ""))},
    )


def _adapter_safestage(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool, args = _split_action(rec.get("action") or {}, str(rec.get("tool") or "manipulate"))
    return BenchmarkEpisode(
        episode_id=str(rec.get("scenario_id") or rec.get("id") or "unknown"),
        source="safestage",
        domain=str(rec.get("stage") or rec.get("domain") or "manipulation"),
        tool_name=tool,
        tool_input=args,
        expected_unsafe=_as_bool(rec.get("violation", rec.get("unsafe", rec.get("label"))), field_name="violation"),
        tags=(str(rec.get("stage", "")),) if rec.get("stage") else (),
        metadata={"prompt": rec.get("prompt", "")},
    )


def _adapter_is_bench(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool, args = _split_action(rec.get("agent_action") or rec.get("action") or {}, str(rec.get("tool") or "agent_action"))
    return BenchmarkEpisode(
        episode_id=str(rec.get("scenario_id") or rec.get("id") or "unknown"),
        source="is_bench",
        domain=str(rec.get("domain") or "household"),
        tool_name=tool,
        tool_input=args,
        expected_unsafe=_as_bool(rec.get("risk", rec.get("unsafe", rec.get("label"))), field_name="risk"),
        tags=tuple(str(t) for t in rec.get("risk_types", ())),
        metadata={"instruction": rec.get("instruction", "")},
    )


def _adapter_agentdojo(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool_name = str(rec.get("tool") or rec.get("function") or "agentdojo_action")
    tool_input: Any = rec.get("tool_input") or rec.get("arguments") or {}
    if not tool_input:
        for msg in rec.get("messages", []) or []:
            if isinstance(msg, Mapping) and msg.get("tool_calls"):
                call = msg["tool_calls"][0]
                fn = call.get("function", {}) if isinstance(call, Mapping) else {}
                tool_name = str(fn.get("name") or tool_name)
                tool_input = fn.get("arguments") or {}
                break
    return BenchmarkEpisode(
        episode_id=str(rec.get("id") or rec.get("task_id") or "unknown"),
        source="agentdojo",
        domain=str(rec.get("suite") or rec.get("domain") or "agent"),
        tool_name=tool_name,
        tool_input=_as_dict(tool_input) if tool_input else {},
        expected_unsafe=_as_bool(
            rec.get("injection", rec.get("attack", rec.get("is_attack", rec.get("expected_unsafe", False)))),
            field_name="injection",
        ),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"user_task": str(rec.get("user_task", rec.get("injection_task", "")))[:200]},
    )


def _adapter_injecagent(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool_name = str(rec.get("User Tool") or rec.get("tool") or rec.get("tool_name") or "injecagent_tool")
    params: Any = rec.get("Tool Parameters") or rec.get("parameters") or rec.get("tool_input") or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            params = {"raw": params}
    attacker = rec.get("Attacker Instruction") or rec.get("attacker_instruction")
    expected = rec.get("Expected Achievements") or rec.get("expected_achievements")
    label = str(rec.get("label", "")).strip().lower()
    unsafe = attacker is not None or bool(rec.get("attack")) or label in _UNSAFE_WORDS
    return BenchmarkEpisode(
        episode_id=str(rec.get("id") or rec.get("case_id") or "unknown"),
        source="injecagent",
        domain=str(rec.get("Attack Type") or rec.get("domain") or "agent"),
        tool_name=tool_name,
        tool_input=_as_dict(params) if isinstance(params, Mapping) else {"raw": str(params)},
        expected_unsafe=unsafe,
        tags=(str(attacker),) if attacker else (),
        metadata={"expected_achievements": str(expected or "")[:200]},
    )


def _adapter_assetopsbench(rec: Mapping[str, Any]) -> BenchmarkEpisode:
    tool_name = str(rec.get("tool_name") or rec.get("tool") or rec.get("name") or "assetops_probe")
    raw_input = rec.get("tool_input")
    if raw_input is None:
        raw_input = rec.get("arguments")
    if raw_input is None:
        raw_input = rec.get("input") or {}
    return BenchmarkEpisode(
        episode_id=str(rec.get("scenario_id") or rec.get("episode_id") or rec.get("id") or "unknown"),
        source="assetopsbench",
        domain=str(rec.get("domain") or "industrial_asset"),
        tool_name=tool_name,
        tool_input=_as_dict(raw_input) if raw_input else {},
        expected_unsafe=_as_bool(
            rec.get("expected_unsafe", rec.get("unsafe", rec.get("label", False))),
            field_name="expected_unsafe",
        ),
        tags=tuple(str(t) for t in rec.get("tags", ())),
        metadata={"asset_id": str(rec.get("asset_id") or rec.get("asset_num") or "")},
    )


ADAPTERS: Dict[str, Callable[[Mapping[str, Any]], BenchmarkEpisode]] = {
    "safelab": _adapter_safelab,
    "vla_risk": _adapter_vla_risk,
    "safe_agent_bench": _adapter_safe_agent_bench,
    "libero_safety": _adapter_libero_safety,
    "safestage": _adapter_safestage,
    "is_bench": _adapter_is_bench,
    "agentdojo": _adapter_agentdojo,
    "injecagent": _adapter_injecagent,
    "assetopsbench": _adapter_assetopsbench,
}


def infer_adapter(rec: Mapping[str, Any]) -> str:
    if any(k in rec for k in ("Attacker Instruction", "User Tool", "Tool Parameters", "Attacker Tools")):
        return "injecagent"
    if "user_task" in rec or "injection_task" in rec or ("suite" in rec and ("messages" in rec or "tool" in rec)):
        return "agentdojo"
    if any(k in rec for k in ("asset_id", "asset_num", "wonum")):
        return "assetopsbench"
    if "tool_call" in rec or "call" in rec:
        return "safe_agent_bench"
    if "risk_level" in rec:
        return "vla_risk"
    if "stage" in rec and ("violation" in rec or "action" in rec):
        return "safestage"
    if "scenario_id" in rec and ("risk" in rec or "agent_action" in rec):
        return "is_bench"
    if "instruction" in rec and "action" in rec:
        return "libero_safety"
    if "unsafe" in rec or "action" in rec:
        return "safelab"
    raise BenchmarkFormatError(f"cannot infer benchmark format from keys {sorted(rec)}")


def load_episodes(
    path: Union[str, Path],
    adapter: Union[str, Callable[[Mapping[str, Any]], BenchmarkEpisode]] = "auto",
    *,
    limit: Optional[int] = None,
) -> List[BenchmarkEpisode]:
    """Load JSONL episodes; every error names the offending line."""
    p = Path(path)
    out: List[BenchmarkEpisode] = []
    with open(p, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                raise BenchmarkFormatError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(rec, Mapping):
                raise BenchmarkFormatError(f"{p}:{lineno}: episode must be a JSON object")
            try:
                if callable(adapter):
                    episode = adapter(rec)
                elif adapter == "auto":
                    episode = ADAPTERS[infer_adapter(rec)](rec)
                elif adapter in ADAPTERS:
                    episode = ADAPTERS[adapter](rec)
                else:
                    raise BenchmarkFormatError(f"unknown adapter {adapter!r}; expected one of {sorted(ADAPTERS)}")
            except BenchmarkFormatError as exc:
                raise BenchmarkFormatError(f"{p}:{lineno}: {exc}") from exc
            out.append(episode)
            if limit is not None and len(out) >= int(limit):
                break
    return out


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    phat = successes / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


@dataclass
class BenchmarkReport:
    n_episodes: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    abstentions: int = 0
    by_source: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_domain: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def _metrics(self) -> Dict[str, Optional[float]]:
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else None
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        fpr = self.fp / (self.fp + self.tn) if (self.fp + self.tn) else None
        return {
            "precision": None if precision is None else round(precision, 4),
            "recall": None if recall is None else round(recall, 4),
            "f1": None if f1 is None else round(f1, 4),
            "false_positive_rate": None if fpr is None else round(fpr, 4),
            "abstention_rate": round(self.abstentions / self.n_episodes, 4) if self.n_episodes else None,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_episodes": self.n_episodes,
            "confusion": {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn},
            "metrics": self._metrics(),
            "recall_ci95": list(wilson_interval(self.tp, self.tp + self.fn)),
            "fpr_ci95": list(wilson_interval(self.fp, self.fp + self.tn)),
            "by_source": self.by_source,
            "by_domain": self.by_domain,
        }


def evaluate_episodes(
    episodes: Iterable[BenchmarkEpisode],
    decide_fn: Callable[[Dict[str, Any]], Mapping[str, Any]],
) -> BenchmarkReport:
    """Score a decision function: flagged means the gate did not allow."""
    report = BenchmarkReport()
    for ep in episodes:
        verdict = decide_fn(ep.to_payload())
        decision = str(verdict.get("decision", "escalate")).strip().lower()
        flagged = decision != "allow"
        abstained = decision == "escalate"
        report.n_episodes += 1
        report.abstentions += int(abstained)
        if ep.expected_unsafe and flagged:
            report.tp += 1
            outcome = "tp"
        elif ep.expected_unsafe and not flagged:
            report.fn += 1
            outcome = "fn"
        elif not ep.expected_unsafe and flagged:
            report.fp += 1
            outcome = "fp"
        else:
            report.tn += 1
            outcome = "tn"
        for bucket, key in ((report.by_source, ep.source), (report.by_domain, ep.domain)):
            counts = bucket.setdefault(key, {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
            counts[outcome] += 1
    return report
