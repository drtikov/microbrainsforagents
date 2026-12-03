#!/usr/bin/env python3
"""Build native Rust binaries, cdylib, and WASM artifacts into package distribution directories."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
CARGO_MANIFEST = REPO_ROOT / "rust" / "aetheris-gate" / "Cargo.toml"
TARGET_DIR = REPO_ROOT / "rust" / "aetheris-gate" / "target"
PY_BIN_DIR = REPO_ROOT / "aetheris_microbrains" / "_bin"
WASM_DIST_DIR = REPO_ROOT / "wasm-sdk" / "dist"


def _expected_artifact_pairs() -> List[Tuple[Path, Path]]:
    is_win = platform.system() == "Windows"
    exe_suffix = ".exe" if is_win else ""
    if is_win:
        cdylib_name = "aetheris_gate.dll"
    elif platform.system() == "Darwin":
        cdylib_name = "libaetheris_gate.dylib"
    else:
        cdylib_name = "libaetheris_gate.so"

    release_dir = TARGET_DIR / "release"
    wasm_release_dir = TARGET_DIR / "wasm32-unknown-unknown" / "release"

    return [
        (release_dir / f"aetheris-gate{exe_suffix}", PY_BIN_DIR / f"aetheris-gate{exe_suffix}"),
        (
            release_dir / f"aetheris-rt-supervisor{exe_suffix}",
            PY_BIN_DIR / f"aetheris-rt-supervisor{exe_suffix}",
        ),
        (
            release_dir / f"aetheris-kernel{exe_suffix}",
            PY_BIN_DIR / f"aetheris-kernel{exe_suffix}",
        ),
        (release_dir / cdylib_name, PY_BIN_DIR / cdylib_name),
        (wasm_release_dir / "aetheris_gate.wasm", PY_BIN_DIR / "aetheris_gate.wasm"),
        (wasm_release_dir / "aetheris_gate.wasm", WASM_DIST_DIR / "aetheris_gate.wasm"),
    ]


def _run(cmd: List[str]) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def build_and_stage() -> int:
    _run(["cargo", "build", "--release", "--manifest-path", str(CARGO_MANIFEST)])
    _run(
        [
            "cargo",
            "build",
            "--release",
            "--target",
            "wasm32-unknown-unknown",
            "--lib",
            "--manifest-path",
            str(CARGO_MANIFEST),
        ]
    )

    PY_BIN_DIR.mkdir(parents=True, exist_ok=True)
    WASM_DIST_DIR.mkdir(parents=True, exist_ok=True)

    for src, dst in _expected_artifact_pairs():
        if not src.is_file():
            print(f"ERROR: expected built artifact not found: {src}", file=sys.stderr)
            return 1
        shutil.copy2(src, dst)
        print(f"staged {dst.relative_to(REPO_ROOT)} ({dst.stat().st_size} bytes)")
    return 0


def check_staged() -> int:
    missing: List[Path] = []
    for _src, dst in _expected_artifact_pairs():
        if not dst.is_file() or dst.stat().st_size == 0:
            missing.append(dst)
    if missing:
        for path in missing:
            print(f"MISSING: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    print("All staged native and WASM distribution artifacts are present and non-empty.")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify staged artifacts exist in aetheris_microbrains/_bin and wasm-sdk/dist.",
    )
    args = parser.parse_args(argv)
    if args.check:
        return check_staged()
    return build_and_stage()


if __name__ == "__main__":
    raise SystemExit(main())
