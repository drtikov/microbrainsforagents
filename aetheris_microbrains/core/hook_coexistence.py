"""Lossless Hook-Command-Granularity Coexistence Engine (`v0.59.0`, pure stdlib, zero bare `assert`).

Implements ownership-aware editing of shared host hook arrays (Claude Code
`settings.json` / `settings.local.json`, Codex `hooks.json`, Cursor/Grok
`hooks.json`, Devin, MCode, Qoder, Qwen, ZCode) matching and extending
ClawMetry's `clawmetry/hook_ownership.py` invariants:

1. **Never delete a hook you did not write** — prunes strictly at individual
   hook-command granularity, preserving every foreign hook (ClawMetry,
   GitKraken `gk`, numbat, user-authored) in both `separate` and `merged`
   `{matcher, hooks}` entry shapes.
2. **Deterministic safety ordering** — places Aetheris's `<2ms` deterministic
   TCB gate **first** in `PreToolUse` (so obvious `rm -rf /` / `.env` exfil
   vetoes fire locally without buzzing the user's phone via ClawMetry) and
   **last** in `PostToolUse` (observing final post-hook state).
3. **Bounded hook timeout clamping** — clamps approval-waiting timeouts to
   `CLAWMETRY_HOOK_TIMEOUT_MAX_S` (default `28800s`; `0` = unbounded).
4. **Safe module launch flags** — provides `["-P"]` on Python >= 3.11 so an
   untrusted agent workspace cannot shadow `aetheris_microbrains` via
   `sys.path[0]`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .native_rt_bridge import eval_hook_coexistence_invariants_py

_QUOTE_CHARS = ("'", '"')
_EXE_TOKEN_RE = re.compile(r"\.exe(?=\s|$)", re.IGNORECASE)

AETHERIS_HOOK_MARKERS: Tuple[str, ...] = (
    "aetheris_microbrains.hook",
    "aetheris-gate",
    "zcode_gate.py",
    "openhands_gate.py",
    "openclaw_gate.py",
)

CLAWMETRY_HOOK_MARKERS: Tuple[str, ...] = (
    "clawmetry hook claude-code-permission",
    "clawmetry hook claude-code",
    "clawmetry hook copilot",
    "clawmetry hook ",
    "clawmetry hooks run",
)

DEFAULT_HOOK_TIMEOUT_CEILING_S = 28_800
TIMEOUT_CEILING_ENV = "CLAWMETRY_HOOK_TIMEOUT_MAX_S"


def module_launch_flags(version_info: Optional[Sequence[int]] = None) -> List[str]:
    """Return safe Python launch flags that drop untrusted CWD from `sys.path[0]`."""
    vi = tuple((version_info if version_info is not None else sys.version_info)[:2])
    if vi >= (3, 11):
        return ["-P"]
    return ["-I"]


def normalize_hook_command(cmd: Any) -> str:
    """Strip shell quotes and trailing `.exe` suffix for path-independent marker matching."""
    if not isinstance(cmd, str):
        return ""
    out = cmd
    for q in _QUOTE_CHARS:
        out = out.replace(q, "")
    return _EXE_TOKEN_RE.sub("", out)


def _extract_hook_blob(hook: Any) -> str:
    if not isinstance(hook, dict):
        return ""
    parts: List[str] = []
    cmd = hook.get("command")
    if isinstance(cmd, str):
        parts.append(normalize_hook_command(cmd))
    args = hook.get("args")
    if isinstance(args, list):
        parts.append(" ".join(normalize_hook_command(str(a)) for a in args))
    win_cmd = hook.get("commandWindows")
    if isinstance(win_cmd, str):
        parts.append(normalize_hook_command(win_cmd))
    if not parts:
        try:
            parts.append(normalize_hook_command(json.dumps(hook, ensure_ascii=False)))
        except Exception:
            parts.append(str(hook))
    return " ".join(parts)


def is_hook_matching_markers(hook: Any, markers: Sequence[str]) -> bool:
    """True when `hook` carries any normalized command marker in `markers`."""
    if not isinstance(hook, dict):
        return False
    blob = _extract_hook_blob(hook).lower()
    return any(str(m).lower() in blob for m in markers)


def is_aetheris_hook(hook: Any) -> bool:
    """True iff `hook` is owned by Aetheris Microbrains."""
    return is_hook_matching_markers(hook, AETHERIS_HOOK_MARKERS)


def is_clawmetry_hook(hook: Any) -> bool:
    """True iff `hook` is owned by ClawMetry (gate, mirror, or manual cloud hook)."""
    return is_hook_matching_markers(hook, CLAWMETRY_HOOK_MARKERS)


def detect_co_resident_clawmetry_hooks(hooks_config: Any) -> Dict[str, Any]:
    """Inspect a host `hooks` dict and report any co-resident ClawMetry hook commands."""
    found: List[Dict[str, str]] = []
    if isinstance(hooks_config, dict):
        for event_name, entries in hooks_config.items():
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                for h in entry.get("hooks") or []:
                    if is_clawmetry_hook(h):
                        cmd = _extract_hook_blob(h)
                        kind = (
                            "mirror"
                            if "claude-code-permission" in cmd.lower()
                            else ("cloud" if "clawmetry hooks run" in cmd.lower() else "local_gate")
                        )
                        found.append({"event": str(event_name), "kind": kind, "command": cmd[:240]})
    return {"present": bool(found), "count": len(found), "hooks": found}


def split_hook_entry(
    entry: Dict[str, Any],
    ours_pred: Optional[Callable[[Any], bool]] = None,
) -> Tuple[List[Any], List[Any]]:
    """Split `entry['hooks']` into `(ours, foreign)` at individual hook-command granularity."""
    pred = ours_pred or is_aetheris_hook
    ours: List[Any] = []
    foreign: List[Any] = []
    raw_hooks = entry.get("hooks") if isinstance(entry, dict) else None
    if not isinstance(raw_hooks, list):
        return ours, foreign
    for h in raw_hooks:
        if pred(h):
            ours.append(h)
        else:
            foreign.append(h)
    return ours, foreign


def prune_aetheris_hooks(
    entries: Optional[Iterable[Any]],
    ours_pred: Optional[Callable[[Any], bool]] = None,
) -> Tuple[List[Any], int]:
    """Remove only Aetheris hook commands while preserving every foreign sibling hook."""
    kept: List[Any] = []
    removed = 0
    for entry in list(entries or []):
        if not isinstance(entry, dict):
            kept.append(entry)
            continue
        raw_hooks = entry.get("hooks")
        if not isinstance(raw_hooks, list):
            # Support flat hook dicts (e.g., Cursor/Grok `{"command": ..., "timeout": ...}`).
            pred = ours_pred or is_aetheris_hook
            if pred(entry):
                removed += 1
                continue
            kept.append(copy.deepcopy(entry))
            continue
        ours, foreign = split_hook_entry(entry, ours_pred=ours_pred)
        if not ours:
            kept.append(copy.deepcopy(entry))
            continue
        removed += len(ours)
        if foreign:
            updated = copy.deepcopy(entry)
            updated["hooks"] = copy.deepcopy(foreign)
            kept.append(updated)
    return kept, removed


def foreign_hook_count(
    entries: Optional[Iterable[Any]],
    ours_pred: Optional[Callable[[Any], bool]] = None,
) -> int:
    """Count non-Aetheris hook commands inside `entries`."""
    pred = ours_pred or is_aetheris_hook
    count = 0
    for entry in list(entries or []):
        if not isinstance(entry, dict):
            continue
        raw_hooks = entry.get("hooks")
        if not isinstance(raw_hooks, list):
            continue
        for h in raw_hooks:
            if isinstance(h, dict) and not pred(h):
                count += 1
    return count


def ours_hook_count(
    entries: Optional[Iterable[Any]],
    ours_pred: Optional[Callable[[Any], bool]] = None,
) -> int:
    """Count Aetheris hook commands inside `entries`."""
    pred = ours_pred or is_aetheris_hook
    count = 0
    for entry in list(entries or []):
        if not isinstance(entry, dict):
            continue
        raw_hooks = entry.get("hooks")
        if not isinstance(raw_hooks, list):
            continue
        for h in raw_hooks:
            if isinstance(h, dict) and pred(h):
                count += 1
    return count


def hook_timeout_ceiling_s(environ: Optional[Dict[str, str]] = None) -> int:
    """Read `CLAWMETRY_HOOK_TIMEOUT_MAX_S` (`0` = unbounded, default `28800`)."""
    env = os.environ if environ is None else environ
    raw_val = env.get(TIMEOUT_CEILING_ENV)
    if raw_val is None or isinstance(raw_val, bool):
        return DEFAULT_HOOK_TIMEOUT_CEILING_S
    try:
        val = int(str(raw_val).strip())
    except (TypeError, ValueError):
        return DEFAULT_HOOK_TIMEOUT_CEILING_S
    if val < 0:
        return DEFAULT_HOOK_TIMEOUT_CEILING_S
    return val


def clamp_hook_timeout(seconds: Any, environ: Optional[Dict[str, str]] = None) -> int:
    """Clamp an installed hook timeout to `CLAWMETRY_HOOK_TIMEOUT_MAX_S`."""
    ceiling = hook_timeout_ceiling_s(environ)
    if isinstance(seconds, bool):
        return 1
    if isinstance(seconds, float):
        if math.isnan(seconds) or seconds <= 0.0:
            return 1
        if math.isinf(seconds):
            return ceiling if ceiling > 0 else DEFAULT_HOOK_TIMEOUT_CEILING_S
    try:
        secs = int(seconds)
    except (TypeError, ValueError, OverflowError):
        return 1
    if secs <= 0:
        return 1
    if ceiling <= 0:
        return secs
    return min(secs, ceiling)


def _clamp_entry_timeouts(entry: Any, environ: Optional[Dict[str, str]] = None) -> Any:
    if not isinstance(entry, dict):
        return copy.deepcopy(entry)
    out = copy.deepcopy(entry)
    raw_hooks = out.get("hooks")
    if isinstance(raw_hooks, list):
        for h in raw_hooks:
            if isinstance(h, dict) and "timeout" in h:
                h["timeout"] = clamp_hook_timeout(h["timeout"], environ=environ)
    return out


def merge_hooks_coexistent(
    existing_hooks: Any,
    new_hooks: Dict[str, Any],
    *,
    ours_pred: Optional[Callable[[Any], bool]] = None,
    environ: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Losslessly merge Aetheris hook entries at hook-command granularity.

    - `PreToolUse` / `before_tool_call` / `preToolUse`: Aetheris placed **first**
      so `<2ms` deterministic blocks veto before external/ClawMetry approval waits.
    - `PostToolUse` / `after_tool_call` / `postToolUse`: Aetheris placed **last**.
    - All foreign hooks in both `separate` and `merged` entries survive untouched.
    """
    merged: Dict[str, Any] = copy.deepcopy(existing_hooks) if isinstance(existing_hooks, dict) else {}
    for event_name, new_entries in new_hooks.items():
        if not isinstance(new_entries, list):
            merged[event_name] = copy.deepcopy(new_entries)
            continue
        cur_list = merged.get(event_name)
        preserved, _removed = prune_aetheris_hooks(
            cur_list if isinstance(cur_list, list) else [],
            ours_pred=ours_pred,
        )
        sanitized_new = [_clamp_entry_timeouts(e, environ=environ) for e in new_entries]
        ev_low = str(event_name).lower()
        is_pre = ev_low in ("pretooluse", "before_tool_call", "beforeshellexecution", "beforereadfile")
        if is_pre:
            merged[event_name] = [*sanitized_new, *preserved]
        else:
            merged[event_name] = [*preserved, *sanitized_new]
    return merged


def uninstall_aetheris_hooks(
    existing_hooks: Any,
    *,
    ours_pred: Optional[Callable[[Any], bool]] = None,
) -> Tuple[Dict[str, Any], int]:
    """Remove only Aetheris hook commands from every event, keeping all foreign hooks."""
    if not isinstance(existing_hooks, dict):
        return {}, 0
    out: Dict[str, Any] = {}
    total_removed = 0
    for event_name, entries in existing_hooks.items():
        if not isinstance(entries, list):
            out[event_name] = copy.deepcopy(entries)
            continue
        kept, removed = prune_aetheris_hooks(entries, ours_pred=ours_pred)
        total_removed += removed
        if kept:
            out[event_name] = kept
    return out, total_removed


def _first_ours_index(entries: Sequence[Any]) -> int:
    idx = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for h in entry.get("hooks") or []:
            if isinstance(h, dict):
                if is_aetheris_hook(h):
                    return idx
                idx += 1
    return 999999


def verify_hook_collision_matrix(*, use_native: bool = True) -> Dict[str, Any]:
    """Run the 2x2x2 collision matrix across `separate` and `merged` shapes and both orders."""
    clawmetry_hook = {
        "type": "command",
        "command": "'/opt/ClawMetry/bin/clawmetry.exe' hook claude-code --base http://127.0.0.1:8900",
        "timeout": 604860,
    }
    foreign_gk_hook = {
        "type": "command",
        "command": "gk ai hook run pretooluse",
        "timeout": 10,
    }
    aetheris_entry = {
        "matcher": "Bash|Edit|Write|Read",
        "hooks": [
            {
                "type": "command",
                "command": "python -P -m aetheris_microbrains.hook --host claude",
                "timeout": 10,
            }
        ],
    }
    aetheris_post_entry = {
        "matcher": "Bash|Edit|Write|Read",
        "hooks": [
            {
                "type": "command",
                "command": "python -P -m aetheris_microbrains.hook --host claude --event post-tool-use",
                "timeout": 10,
            }
        ],
    }

    cases: List[Dict[str, Any]] = []
    all_ok = True
    for shape in ("separate", "merged"):
        for order in ("clawmetry_first", "aetheris_first"):
            if order == "clawmetry_first":
                base = {
                    "PreToolUse": [
                        {"matcher": "Bash", "hooks": [copy.deepcopy(clawmetry_hook), copy.deepcopy(foreign_gk_hook)]}
                    ]
                }
                if shape == "merged":
                    # Simulate a --force writer merging Aetheris into the existing entry
                    base["PreToolUse"][0]["hooks"].append(copy.deepcopy(aetheris_entry["hooks"][0]))
            else:
                base = merge_hooks_coexistent({}, {"PreToolUse": [aetheris_entry], "PostToolUse": [aetheris_post_entry]})
                if shape == "separate":
                    base["PreToolUse"].append({"matcher": "Bash", "hooks": [copy.deepcopy(clawmetry_hook)]})
                    base["PreToolUse"].append({"matcher": "Bash", "hooks": [copy.deepcopy(foreign_gk_hook)]})
                else:
                    base["PreToolUse"][0]["hooks"].append(copy.deepcopy(clawmetry_hook))
                    base["PreToolUse"][0]["hooks"].append(copy.deepcopy(foreign_gk_hook))

            fb = foreign_hook_count(base.get("PreToolUse"))
            merged = merge_hooks_coexistent(base, {"PreToolUse": [aetheris_entry], "PostToolUse": [aetheris_post_entry]})
            # Re-install must be strictly idempotent
            merged = merge_hooks_coexistent(merged, {"PreToolUse": [aetheris_entry], "PostToolUse": [aetheris_post_entry]})
            fa = foreign_hook_count(merged.get("PreToolUse"))
            oa = ours_hook_count(merged.get("PreToolUse"))
            oi = _first_ours_index(merged.get("PreToolUse") or [])
            verdict, allowed, clamped, _flags = eval_hook_coexistence_invariants_py(
                foreign_before=fb,
                foreign_after=fa,
                ours_after=oa,
                ours_pre_index=oi,
                hook_timeout_s=604860,
                timeout_ceiling_s=DEFAULT_HOOK_TIMEOUT_CEILING_S,
                is_pre_tool_use=True,
                use_native=use_native,
            )
            uninstalled, removed = uninstall_aetheris_hooks(merged)
            fa_after_uninstall = foreign_hook_count(uninstalled.get("PreToolUse"))
            oa_after_uninstall = ours_hook_count(uninstalled.get("PreToolUse"))
            ok = bool(
                allowed
                and verdict == 0
                and clamped == DEFAULT_HOOK_TIMEOUT_CEILING_S
                and fa_after_uninstall == fb
                and oa_after_uninstall == 0
                and removed >= 2
            )
            if not ok:
                all_ok = False
            cases.append(
                {
                    "shape": shape,
                    "order": order,
                    "ok": ok,
                    "foreign_before": fb,
                    "foreign_after_merge": fa,
                    "foreign_after_uninstall": fa_after_uninstall,
                    "ours_after_merge": oa,
                    "ours_pre_index": oi,
                    "removed_on_uninstall": removed,
                }
            )

    return {"ok": all_ok, "case_count": len(cases), "cases": cases}
