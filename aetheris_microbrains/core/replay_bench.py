"""Offline Trace Replay & Benchmark Harness (pure stdlib, zero NumPy).

Replays recorded JSONL tool-call payloads through ``evaluate_hook_payload`` to
measure policy decisions (``allow`` / ``deny`` / ``escalate``), latency percentiles
(``p50_ms`` / ``p95_ms`` / ``p99_ms``), ``tokens_preserved``, ``domain_projections``,
and ``hypervisor_blocks`` as a structured scorecard.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 4)
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(float(sorted_vals[lo]), 4)
    frac = rank - lo
    val = float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac
    return round(val, 4)


def _normalize_trace_entry(entry: Mapping[str, Any], *, domain: str) -> Dict[str, Any]:
    payload = dict(entry)
    if "tool_name" not in payload and "tool" in payload:
        payload["tool_name"] = payload["tool"]
    if "tool_input" not in payload and isinstance(payload.get("input"), Mapping):
        payload["tool_input"] = dict(payload["input"])
    if domain and domain != "none" and "domain_mode" not in payload:
        payload["domain_mode"] = domain
    return payload


def replay_trace_entries(
    entries: Iterable[Mapping[str, Any]],
    *,
    host: str = "claude",
    domain: str = "auto",
    profile: Optional[str] = None,
    hypervisor: bool = True,
    session_state_path: Optional[Union[str, Path]] = None,
    economics_ledger_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Replay tool-call records through ``evaluate_hook_payload`` and return a scorecard."""
    from ..hook import evaluate_hook_payload

    allow_count = 0
    deny_count = 0
    escalate_count = 0
    other_count = 0
    tokens_preserved = 0
    domain_projections = 0
    hypervisor_blocks = 0
    latencies_ms: List[float] = []

    sess_arg = str(session_state_path) if session_state_path is not None else None
    econ_arg = str(economics_ledger_path) if economics_ledger_path is not None else None

    total = 0
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        total += 1
        payload = _normalize_trace_entry(raw, domain=domain)
        t0 = time.perf_counter()
        res = evaluate_hook_payload(
            payload,
            host=host,
            profile=profile,
            hypervisor=hypervisor,
            session_state_path=sess_arg,
            economics_ledger_path=econ_arg,
        )
        elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        lat_val = res.get("latency_ms")
        latencies_ms.append(float(lat_val) if isinstance(lat_val, (int, float)) else elapsed_ms)

        dec = str(res.get("decision") or "other").strip().lower()
        if dec == "allow":
            allow_count += 1
        elif dec == "deny":
            deny_count += 1
        elif dec == "escalate":
            escalate_count += 1
        else:
            other_count += 1

        rc = str(res.get("reason_code") or "").lower()
        hv_dv = (res.get("hypervisor") or {}).get("domain_verdict") if isinstance(res.get("hypervisor"), Mapping) else None
        top_dv = res.get("domain_verdict") if isinstance(res.get("domain_verdict"), Mapping) else None
        if (
            rc.startswith("domain_")
            or (isinstance(hv_dv, Mapping) and hv_dv.get("action") == "project")
            or (isinstance(top_dv, Mapping) and top_dv.get("action") == "project")
        ):
            domain_projections += 1

        if dec in {"deny", "escalate"} and any(
            k in rc for k in ("hypervisor", "loop", "rollback", "capability")
        ):
            hypervisor_blocks += 1

        raw_tok = raw.get("avoided_tokens") or res.get("avoided_tokens") or 0
        if isinstance(raw_tok, (int, float)) and not isinstance(raw_tok, bool):
            tokens_preserved += max(0, int(raw_tok))
        elif dec == "deny" and rc.startswith("hygiene_"):
            tokens_preserved += max(0, len(json.dumps(payload, ensure_ascii=False)) // 4)

    sorted_lats = sorted(latencies_ms)
    avg_ms = round(sum(sorted_lats) / len(sorted_lats), 4) if sorted_lats else 0.0

    return {
        "total": total,
        "host": host,
        "domain": domain,
        "profile": profile,
        "decisions": {
            "allow": allow_count,
            "deny": deny_count,
            "escalate": escalate_count,
            "other": other_count,
        },
        "allow": allow_count,
        "deny": deny_count,
        "escalate": escalate_count,
        "p50_ms": _percentile(sorted_lats, 50.0),
        "p95_ms": _percentile(sorted_lats, 95.0),
        "p99_ms": _percentile(sorted_lats, 99.0),
        "avg_ms": avg_ms,
        "tokens_preserved": tokens_preserved,
        "domain_projections": domain_projections,
        "hypervisor_blocks": hypervisor_blocks,
    }


def replay_trace_file(
    path: Union[str, Path],
    *,
    host: str = "claude",
    domain: str = "auto",
    profile: Optional[str] = None,
    hypervisor: bool = True,
    session_state_path: Optional[Union[str, Path]] = None,
    economics_ledger_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load a JSONL trace file and replay all valid records through ``replay_trace_entries``."""
    p = Path(path)
    records: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    scorecard = replay_trace_entries(
        records,
        host=host,
        domain=domain,
        profile=profile,
        hypervisor=hypervisor,
        session_state_path=session_state_path,
        economics_ledger_path=economics_ledger_path,
    )
    scorecard["source_path"] = str(p)
    return scorecard


def format_replay_report(scorecard: Mapping[str, Any], *, as_json: bool = False) -> str:
    """Format a replay scorecard as structured JSON or a concise human-readable report."""
    if as_json:
        return json.dumps(dict(scorecard), indent=2, ensure_ascii=False)
    lines = [
        f"Aetheris Replay Benchmark ({scorecard.get('host', 'claude')} / domain={scorecard.get('domain', 'auto')})",
        f"  total={scorecard.get('total', 0)} allow={scorecard.get('allow', 0)} deny={scorecard.get('deny', 0)} escalate={scorecard.get('escalate', 0)}",
        f"  latency_ms: p50={scorecard.get('p50_ms', 0.0)} p95={scorecard.get('p95_ms', 0.0)} p99={scorecard.get('p99_ms', 0.0)}",
        f"  tokens_preserved={scorecard.get('tokens_preserved', 0)} domain_projections={scorecard.get('domain_projections', 0)} hypervisor_blocks={scorecard.get('hypervisor_blocks', 0)}",
    ]
    return "\n".join(lines)
