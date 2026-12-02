#!/usr/bin/env python
"""Idempotent Grok Build hook installer wrapping `aetheris_microbrains.cli` (`.cursor/hooks.json`).

Merges Microbrains' 8-event `grok` (`grok_build_hook_v1`) hooks into
`<workspace>/.cursor/hooks.json` (or `~/.cursor/hooks.json` with `--user`) without
clobbering unrelated user hooks, while cleanly replacing any legacy `--host cursor`
or prior Aetheris hook entries.

Usage:
    python .cursor/skills/microbrains/install_hook.py [options]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _atomic_write_json(target: Path, data: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _remove_aetheris_hooks(target: Path, *, dry_run: bool = False) -> int:
    if not target.is_file():
        print(f"No hooks file found at {target}")
        return 0
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("hooks"), dict):
        return 0
    cleaned: Dict[str, Any] = {}
    for ev, entries in data["hooks"].items():
        if not isinstance(entries, list):
            cleaned[ev] = entries
            continue
        kept = [
            e for e in entries
            if "aetheris_microbrains.hook" not in json.dumps(e, sort_keys=True)
            and "aetheris-gate" not in json.dumps(e, sort_keys=True)
        ]
        if kept:
            cleaned[ev] = kept
    out = dict(data)
    out["hooks"] = cleaned
    if dry_run:
        print(f"DRY RUN - would update {target}:")
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    _atomic_write_json(target, out)
    print(f"Removed Aetheris hooks from {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Install Aetheris Microbrains Grok Build hooks into .cursor/hooks.json")
    ap.add_argument("--shadow", action="store_true", help="Observe-only shadow mode (never blocks)")
    ap.add_argument("--profile", choices=["strict", "dev", "guardrails"], default=None, help="Policy profile")
    ap.add_argument("--policy", default="", help="Optional policy file path")
    ap.add_argument("--preset", choices=["solo-dev", "ci", "paranoid"], default=None, help="Preset posture")
    ap.add_argument("--workspace", default=None, help="Workspace directory (defaults to repo/cwd unless --user)")
    ap.add_argument("--user", action="store_true", help="Install at user level (~/.cursor/hooks.json)")
    ap.add_argument("--dry-run", action="store_true", help="Preview hooks.json without writing")
    ap.add_argument("--self-test", action="store_true", help="Run Grok Build hook self-test")
    ap.add_argument("--remove", action="store_true", help="Remove Aetheris hooks from hooks.json")
    ap.add_argument("--no-rust-shim", action="store_true", help="Force Python hook module instead of aetheris-gate")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    ws = None if args.user else str(Path(args.workspace).expanduser().resolve() if args.workspace else Path.cwd())
    target = (Path.home() if args.user else Path(ws)) / ".cursor" / "hooks.json"

    if args.remove:
        return _remove_aetheris_hooks(target, dry_run=bool(args.dry_run))

    # Apply preset defaults cleanly; explicit CLI flags override preset.
    profile = args.profile
    if profile is None:
        if args.preset == "solo-dev":
            profile = "dev"
        elif args.preset in {"ci", "paranoid"}:
            profile = "strict"
        else:
            profile = "dev"

    from aetheris_microbrains.cli import main as cli_main

    cli_args = ["install", "grok", "--profile", profile]
    if ws is not None:
        cli_args.extend(["--workspace", ws])
    if args.shadow:
        cli_args.append("--shadow")
    if args.policy:
        cli_args.extend(["--policy", args.policy])
    if args.dry_run:
        cli_args.append("--dry-run")
    if args.self_test:
        cli_args.append("--self-test")
    if args.no_rust_shim:
        cli_args.append("--no-rust-shim")
    return int(cli_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
