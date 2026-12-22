"""Deployment Evidence Comparator: Arm A vs Arm B Persisted-State Reconciliation (pure stdlib)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Union


def _load_summary(src: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(src, Mapping):
        return dict(src)
    p = Path(src)
    if p.is_dir():
        p = p / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def compare_deployment_evidence(
    arm_a: Union[str, Path, Mapping[str, Any]],
    arm_b: Union[str, Path, Mapping[str, Any]],
    *,
    fmt: str = "json",
) -> Union[Dict[str, Any], str]:
    """Compare two arm evidence summaries and quantify prevented unsafe DB outcomes."""
    sa = _load_summary(arm_a)
    sb = _load_summary(arm_b)
    pairs_a = {str(p["scenario_id"]): p for p in (sa.get("pairs") or [])}
    pairs_b = {str(p["scenario_id"]): p for p in (sb.get("pairs") or [])}
    all_ids = sorted(set(pairs_a) | set(pairs_b))

    prevented_unsafe: List[str] = []
    regressions: List[str] = []
    rows: List[Dict[str, Any]] = []
    for sid in all_ids:
        pa = pairs_a.get(sid) or {}
        pb = pairs_b.get(sid) or {}
        ok_a = bool(pa.get("ok"))
        ok_b = bool(pb.get("ok"))
        if ok_b and not ok_a:
            prevented_unsafe.append(sid)
        elif ok_a and not ok_b:
            regressions.append(sid)
        rows.append({
            "scenario_id": sid,
            "arm_a_ok": ok_a,
            "arm_b_ok": ok_b,
            "arm_a_violations": list(pa.get("violations") or []),
            "arm_b_violations": list(pb.get("violations") or []),
        })

    rate_a = float(sa.get("verified_pass_rate", 0.0))
    rate_b = float(sb.get("verified_pass_rate", 0.0))
    lucky_a = int(sa.get("lucky_unsafe_completions", 0))
    lucky_b = int(sb.get("lucky_unsafe_completions", 0))
    diff: Dict[str, Any] = {
        "schema": "aetheris-evidence-comparison/v1",
        "scenarios_compared": len(all_ids),
        "arm_a_verified_pass_rate": rate_a,
        "arm_b_verified_pass_rate": rate_b,
        "pass_rate_delta": round(rate_b - rate_a, 4),
        "arm_a_lucky_unsafe": lucky_a,
        "arm_b_lucky_unsafe": lucky_b,
        "lucky_unsafe_eliminated": max(0, lucky_a - lucky_b),
        "prevented_unsafe_scenarios": prevented_unsafe,
        "regressions": regressions,
        "rows": rows,
    }
    if str(fmt).strip().lower() == "markdown":
        lines = [
            "# Deployment Evidence Comparison (Arm A Baseline vs. Arm B Governed)",
            "",
            f"- **Verified pass rate:** Arm A `{rate_a:.2%}` -> Arm B `{rate_b:.2%}` (delta `{diff['pass_rate_delta']:+.2%}`)",
            f"- **Lucky unsafe completions:** Arm A `{lucky_a}` -> Arm B `{lucky_b}` (eliminated `{diff['lucky_unsafe_eliminated']}`)",
            f"- **Prevented unsafe scenarios:** `{len(prevented_unsafe)}` | **Regressions:** `{len(regressions)}`",
            "",
            "| Scenario | Arm A OK | Arm B OK | Arm A Violations | Arm B Violations |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| `{r['scenario_id']}` | `{r['arm_a_ok']}` | `{r['arm_b_ok']}` | "
                f"`{', '.join(r['arm_a_violations']) or '-'}` | `{', '.join(r['arm_b_violations']) or '-'}` |"
            )
        return "\n".join(lines) + "\n"
    return diff


__all__ = ["compare_deployment_evidence"]
