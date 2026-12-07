#!/usr/bin/env python3
"""Kimi Code plugin hook runner for Aetheris Microbrains.

Kimi Code runs this adapter as a PreToolUse / PostToolUse command hook from
``kimi.plugin.json``. It resolves ``KIMI_PLUGIN_ROOT``, bootstraps the vendored
``aetheris_microbrains`` stdlib-only core (or a pre-installed package), and
delegates to ``aetheris_microbrains.hook.main()`` with ``--host kimi``.

Failure posture: if the engine cannot be imported, exits 2 with a stderr note
(fail-closed by default). Set ``AETHERIS_KIMI_FAIL_OPEN=1`` to exit 0 instead.
Rust shim auto-selection is disabled by default unless
``AETHERIS_USE_RUST_SHIM=1`` is explicitly set.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _resolve_plugin_root() -> Path:
    root = os.environ.get("KIMI_PLUGIN_ROOT") or os.environ.get("CLAUDE_PLUGIN_ROOT") or ""
    if not root:
        root = str(Path(__file__).resolve().parents[2])
    return Path(root).resolve()


def _find_rust_gate(plugin_root: Path) -> str | None:
    # Disabled by default for Kimi rollout; opt in via AETHERIS_USE_RUST_SHIM=1.
    if os.environ.get("AETHERIS_USE_RUST_SHIM", "0") != "1":
        return None
    env_bin = os.environ.get("AETHERIS_GATE_BIN", "").strip()
    if env_bin and Path(env_bin).expanduser().is_file():
        return str(Path(env_bin).expanduser())
    on_path = shutil.which("aetheris-gate")
    if on_path:
        return on_path
    exe = "aetheris-gate.exe" if os.name == "nt" else "aetheris-gate"
    for prof in ("release", "debug"):
        cand = plugin_root / "rust" / "aetheris-gate" / "target" / prof / exe
        if cand.is_file():
            return str(cand)
    return None


def _bootstrap_engine(plugin_root: Path) -> None:
    if (plugin_root / "aetheris_microbrains" / "__init__.py").is_file():
        root_str = str(plugin_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return
    import aetheris_microbrains  # noqa: F401


def _inject_default_host(argv: list[str]) -> list[str]:
    if any(a == "--host" or a.startswith("--host=") for a in argv):
        return argv
    return [*argv, "--host", os.environ.get("AETHERIS_KIMI_HOST", "kimi")]


def main() -> int:
    argv = sys.argv[1:]
    final_argv = _inject_default_host(argv)
    plugin_root = _resolve_plugin_root()

    gate_bin = _find_rust_gate(plugin_root)
    if gate_bin:
        try:
            env = dict(os.environ)
            env.setdefault("AETHERIS_PYTHON", sys.executable)
            if (plugin_root / "aetheris_microbrains" / "__init__.py").is_file():
                prev_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{plugin_root}{os.pathsep}{prev_pp}" if prev_pp else str(plugin_root)
            proc = subprocess.run([gate_bin, "--auto-daemon", *final_argv], env=env, check=False)
            return int(proc.returncode)
        except OSError as exc:
            if os.environ.get("AETHERIS_DEBUG") == "1":
                print(f"[aetheris-microbrains] kimi rust gate fallback: {exc!r}", file=sys.stderr)

    try:
        _bootstrap_engine(plugin_root)
        from aetheris_microbrains.hook import main as hook_main
    except Exception as exc:
        print(f"[aetheris-microbrains] kimi gate unavailable: {exc!r}", file=sys.stderr)
        if (
            os.environ.get("AETHERIS_KIMI_FAIL_OPEN", "") == "1"
            and os.environ.get("AETHERIS_KIMI_FAIL_CLOSED", "") != "1"
        ):
            return 0
        return 2
    return int(hook_main(final_argv))


if __name__ == "__main__":
    sys.exit(main())
