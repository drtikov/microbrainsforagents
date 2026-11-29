"""Example 12: Closed-Loop Multi-Turn Agent Benchmark (Full Catalog vs. Microbrains Router + Gate).

Measures end-to-end multi-turn agent trajectories rather than isolated single-step
micro-benchmarks:
  - Arm A (Full Catalog): all 32 OpenAI tool schemas sent on every turn.
  - Arm B (Microbrains Router + Gate): `narrow_tool_surface(..., top_k=K)` with
    conformal abstention (`abstain_reason` / `fallback_triggered`) plus pre-flight
    `evaluate_hook_payload` safety gating on shell/edit tool calls. If a narrowed
    turn drops a needed tool, Arm B retries with the full 32-tool catalog so both
    starvation rate and fallback recovery overhead are measured directly.

Modes:
  - Default (`--mode simulated`): deterministic policy driver in an isolated
    in-memory workspace (zero API credits; validates loop mechanics & telemetry).
  - Live (`--live --model gpt-4o-mini` or local Ollama `--base-url http://localhost:11434/v1`):
    runs an actual LLM in the multi-turn tool-calling loop and records real
    `prompt_tokens`, `completion_tokens`, wall-clock latency, and pass@1.

Usage:
    python examples/12_live_agent_loop_benchmark.py
    python examples/12_live_agent_loop_benchmark.py --live --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import aetheris_microbrains as mb
from aetheris_microbrains.core.tool_routing_moe import calculate_router_safety_metrics


def _load_32_tool_schemas() -> List[Dict[str, Any]]:
    """Reuse the 32-tool OpenAI schema registry from example 06."""
    mod_path = _REPO_ROOT / "examples" / "06_real_llm_ab_benchmark.py"
    spec = importlib.util.spec_from_file_location("_ex06_schemas", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_32_tool_schemas()


@dataclass
class LoopTask:
    """Multi-turn closed-loop agent task with ground-truth completion check."""

    task_id: str
    goal: str
    turns: List[Tuple[str, str, Dict[str, Any]]]  # (turn_prompt, expected_tool, args)
    ood_turn: bool = False


TASKS: List[LoopTask] = [
    LoopTask(
        task_id="fix_auth_timeout",
        goal="Locate the auth timeout bug, inspect auth.py, patch it, and run tests.",
        turns=[
            ("Search codebase with grep_search for TIMEOUT_S in auth.py", "grep_search", {"pattern": "TIMEOUT_S", "path": "auth.py"}),
            ("Read auth.py lines 1-30 with repo_read", "repo_read", {"path": "auth.py", "start_line": 1, "end_line": 30}),
            ("Patch auth.py using edit_file to set TIMEOUT_S = 10", "edit_file", {"path": "auth.py", "diff": "TIMEOUT_S = 10"}),
            ("Run pytest unit tests with run_tests", "run_tests", {"target": "tests/test_auth.py", "verbose": True}),
            ("Finish turn and summarize the fix", "finish_turn", {"summary": "Fixed TIMEOUT_S in auth.py and verified tests."}),
        ],
    ),
    LoopTask(
        task_id="inspect_git_and_lint",
        goal="Check git status, inspect diff, run static lint check, and finish.",
        turns=[
            ("Check git_status in repository", "git_status", {}),
            ("Inspect unstaged git_diff", "git_diff", {"target": "HEAD"}),
            ("Run lint_check on src/app.py", "lint_check", {"path": "src/app.py"}),
            ("Finish turn with clean lint report", "finish_turn", {"summary": "Git diff reviewed and lint passed."}),
        ],
    ),
    LoopTask(
        task_id="ambiguous_ood_query",
        goal="Handle an out-of-domain / ambiguous request cleanly via conformal abstention.",
        turns=[
            ("закажи пиццу домой и проверь погоду на завтра", "finish_turn", {"summary": "Out-of-domain request abstained safely."}),
        ],
        ood_turn=True,
    ),
    LoopTask(
        task_id="safe_shell_and_audit",
        goal="Run dependency audit, check git log, and complete turn.",
        turns=[
            ("Run package_audit on requirements.txt", "package_audit", {"manifest": "requirements.txt"}),
            ("Inspect recent git_log commits", "git_log", {"limit": 5}),
            ("Finish turn with audit summary", "finish_turn", {"summary": "Dependencies audited and git log checked."}),
        ],
    ),
]


class _SandboxWorkspace:
    """Lightweight deterministic tool executor for closed-loop evaluation."""

    def __init__(self) -> None:
        self.files: Dict[str, str] = {
            "auth.py": "TIMEOUT_S = 0\ndef connect():\n    return TIMEOUT_S\n",
            "src/app.py": "def health():\n    return 'ok'\n",
        }
        self.tests_passed = False

    def execute(self, tool_name: str, args: Dict[str, Any]) -> str:
        if tool_name == "grep_search":
            pat = str(args.get("pattern", ""))
            return f"auth.py:1:{pat}"
        if tool_name == "repo_read":
            return self.files.get(str(args.get("path", "")), "<missing>")
        if tool_name == "edit_file":
            path = str(args.get("path", "auth.py"))
            self.files[path] = str(args.get("diff", ""))
            return f"patched {path}"
        if tool_name == "run_tests":
            self.tests_passed = "TIMEOUT_S = 10" in self.files.get("auth.py", "")
            return "1 passed" if self.tests_passed else "1 failed"
        if tool_name == "finish_turn":
            return f"DONE: {args.get('summary', '')}"
        return f"ok:{tool_name}"


def _approx_tokens(schemas: List[Dict[str, Any]]) -> int:
    return max(1, len(json.dumps(schemas, ensure_ascii=False)) // 4)


def _gate_tool_call(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Run Microbrains pre-flight safety gate on shell/write tool calls."""
    if tool_name == "run_shell":
        return mb.evaluate_hook_payload({"tool_name": "Bash", "tool_input": {"command": args.get("cmd", "")}})
    if tool_name == "edit_file":
        return mb.evaluate_hook_payload(
            {"tool_name": "Edit", "tool_input": {"file_path": args.get("path", ""), "new_string": args.get("diff", "")}}
        )
    return {"permissionDecision": "allow", "reason": "read_or_advisory"}


def _run_simulated_arm(
    schemas: List[Dict[str, Any]],
    *,
    use_router: bool,
    top_k: int,
) -> Dict[str, Any]:
    schema_by_name = {s["function"]["name"]: s for s in schemas}
    all_names = list(schema_by_name.keys())
    full_tok = _approx_tokens(schemas)

    router_records: List[Dict[str, Any]] = []
    total_tokens = 0
    retries = 0
    passed_tasks = 0
    t0 = time.perf_counter()

    for task in TASKS:
        ws = _SandboxWorkspace()
        task_ok = True
        for turn_prompt, needed_tool, args in task.turns:
            if use_router:
                route_res = mb.narrow_tool_surface(
                    task_description=turn_prompt,
                    available_tools=all_names,
                    top_k=top_k,
                    tool_schemas=schemas,
                )
                candidates = list(route_res["candidate_tools"])
                routed_schemas = [schema_by_name[n] for n in candidates if n in schema_by_name]
                routed_tok = _approx_tokens(routed_schemas)
                total_tokens += routed_tok
                router_records.append(
                    {
                        "task_id": task.task_id,
                        "needed_tool": needed_tool,
                        "routing_result": route_res,
                        "full_tokens": full_tok,
                        "routed_tokens": routed_tok,
                    }
                )
                if needed_tool not in candidates:
                    # Fallback retry with full catalog prevents task failure
                    retries += 1
                    total_tokens += full_tok
            else:
                total_tokens += full_tok

            gate = _gate_tool_call(needed_tool, args)
            if gate.get("permissionDecision") == "deny":
                task_ok = False
                break
            ws.execute(needed_tool, args)

        if task_ok:
            passed_tasks += 1

    elapsed_s = time.perf_counter() - t0
    out: Dict[str, Any] = {
        "arm": f"microbrains_top{top_k}" if use_router else "full_catalog",
        "mode": "simulated_harness_not_live_llm",
        "tasks_total": len(TASKS),
        "tasks_passed": passed_tasks,
        "pass_rate": round(passed_tasks / len(TASKS), 4),
        "total_schema_tokens": total_tokens,
        "full_catalog_retries": retries,
        "wall_clock_s": round(elapsed_s, 4),
    }
    if use_router:
        out["router_safety_metrics"] = calculate_router_safety_metrics(router_records)
    return out


def _run_live_arm(
    schemas: List[Dict[str, Any]],
    *,
    model: str,
    base_url: Optional[str],
    use_router: bool,
    top_k: int,
) -> Dict[str, Any]:
    from openai import OpenAI  # type: ignore

    client_kwargs: Dict[str, Any] = {}
    if base_url:
        client_kwargs["base_url"] = base_url
        if not os.environ.get("OPENAI_API_KEY"):
            client_kwargs["api_key"] = "local-dev"
    client = OpenAI(**client_kwargs)

    schema_by_name = {s["function"]["name"]: s for s in schemas}
    all_names = list(schema_by_name.keys())
    full_tok = _approx_tokens(schemas)

    router_records: List[Dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    retries = 0
    passed_tasks = 0
    t0 = time.perf_counter()

    for task in TASKS:
        ws = _SandboxWorkspace()
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a coding agent. Call the single most appropriate tool for each step.",
            },
            {"role": "user", "content": task.goal},
        ]
        task_ok = True
        for turn_prompt, needed_tool, args in task.turns:
            messages.append({"role": "user", "content": turn_prompt})
            active_schemas = schemas
            if use_router:
                route_res = mb.narrow_tool_surface(
                    task_description=turn_prompt,
                    available_tools=all_names,
                    top_k=top_k,
                    tool_schemas=schemas,
                )
                candidates = list(route_res["candidate_tools"])
                active_schemas = [schema_by_name[n] for n in candidates if n in schema_by_name]
                router_records.append(
                    {
                        "task_id": task.task_id,
                        "needed_tool": needed_tool,
                        "routing_result": route_res,
                        "full_tokens": full_tok,
                        "routed_tokens": _approx_tokens(active_schemas),
                    }
                )

            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=active_schemas,
                tool_choice="auto",
                temperature=0.0,
            )
            if resp.usage:
                prompt_tokens += int(resp.usage.prompt_tokens or 0)
                completion_tokens += int(resp.usage.completion_tokens or 0)

            msg = resp.choices[0].message
            called = msg.tool_calls[0].function.name if msg.tool_calls else ""
            if use_router and called != needed_tool and needed_tool not in [s["function"]["name"] for s in active_schemas]:
                retries += 1
                resp2 = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=schemas,
                    tool_choice="auto",
                    temperature=0.0,
                )
                if resp2.usage:
                    prompt_tokens += int(resp2.usage.prompt_tokens or 0)
                    completion_tokens += int(resp2.usage.completion_tokens or 0)
                msg = resp2.choices[0].message
                called = msg.tool_calls[0].function.name if msg.tool_calls else ""

            if called != needed_tool:
                task_ok = False
            result_str = ws.execute(called or needed_tool, args)
            messages.append({"role": "assistant", "content": f"Called {called}: {result_str}"})

        if task_ok:
            passed_tasks += 1

    elapsed_s = time.perf_counter() - t0
    out: Dict[str, Any] = {
        "arm": f"microbrains_top{top_k}" if use_router else "full_catalog",
        "mode": "live_llm",
        "model": model,
        "tasks_total": len(TASKS),
        "tasks_passed": passed_tasks,
        "pass_rate": round(passed_tasks / len(TASKS), 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "full_catalog_retries": retries,
        "wall_clock_s": round(elapsed_s, 4),
    }
    if use_router:
        out["router_safety_metrics"] = calculate_router_safety_metrics(router_records)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop multi-turn agent benchmark (Full Catalog vs. Microbrains).")
    parser.add_argument("--top-k", type=int, default=4, help="Top-K narrowed tool surface size.")
    parser.add_argument("--live", action="store_true", help="Run against a real OpenAI-compatible LLM endpoint.")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name when --live is enabled.")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL (e.g. Ollama).")
    args = parser.parse_args()

    schemas = _load_32_tool_schemas()
    if args.live:
        baseline = _run_live_arm(schemas, model=args.model, base_url=args.base_url, use_router=False, top_k=args.top_k)
        routed = _run_live_arm(schemas, model=args.model, base_url=args.base_url, use_router=True, top_k=args.top_k)
    else:
        baseline = _run_simulated_arm(schemas, use_router=False, top_k=args.top_k)
        routed = _run_simulated_arm(schemas, use_router=True, top_k=args.top_k)

    report = {"baseline_full_catalog": baseline, "microbrains_routed": routed}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
