#!/usr/bin/env python3
"""Mini-OS 4: Formal TCB Verification & Audit Script for `rust/aetheris-rt-core` (pure stdlib).

Inspects ``rust/aetheris-rt-core/src/*.rs`` to:
  1. Assert ``#![no_std]`` is present in the crate root.
  2. Assert zero ``std::`` references exist outside ``#[cfg(test)]`` blocks.
  3. Count production TCB SLOC (non-blank, non-comment lines).
  4. Run ``cargo test --manifest-path rust/aetheris-rt-core/Cargo.toml``.
  5. Check if ``cargo kani`` is installed; run it if available, or skip cleanly
     while verifying all ``#[cfg(kani)]`` proof harnesses exist.
  6. Emit a structured JSON or text audit summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TCB_DIR = REPO_ROOT / "rust" / "aetheris-rt-core"
DEFAULT_SRC_DIR = DEFAULT_TCB_DIR / "src"
DEFAULT_MANIFEST_PATH = DEFAULT_TCB_DIR / "Cargo.toml"

_STD_REF_RE = re.compile(r"(?<![A-Za-z0-9_:])std::")
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_CFG_KANI_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*kani\s*\)\s*\]")
_KANI_PROOF_RE = re.compile(r"#\s*\[\s*kani\s*::\s*proof\s*\]")
_FN_NAME_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")
_NO_STD_RE = re.compile(r"#!\s*\[\s*no_std\s*\]")


def _strip_comments_and_strings(text: str) -> List[str]:
    """Strip Rust comments (`//`, `/* ... */`) line-by-line while preserving line count."""
    out_chars: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out_chars.extend((" ", " "))
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                out_chars.extend((" ", " "))
                i += 2
                continue
            out_chars.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out_chars.append(" ")
                out_chars.append("\n" if nxt == "\n" else " ")
                i += 2
                continue
            if ch == '"':
                in_string = False
            out_chars.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out_chars.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            out_chars.extend((" ", " "))
            i += 2
            continue

        if ch == '"':
            in_string = True
            out_chars.append(" ")
            i += 1
            continue

        out_chars.append(ch)
        i += 1

    return "".join(out_chars).splitlines()


def _strip_comments_only(text: str) -> List[str]:
    """Strip Rust comments (`//`, `/* ... */`) while keeping code/strings intact."""
    out_chars: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out_chars.append("\n")
            i += 1
            continue

        if in_string:
            out_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                out_chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue

        if ch == '"':
            in_string = True
            out_chars.append(ch)
            i += 1
            continue

        out_chars.append(ch)
        i += 1

    return "".join(out_chars).splitlines()


def audit_tcb_sources(src_dir: Path) -> Dict[str, Any]:
    """Audit all ``.rs`` files under ``src_dir`` for ``#![no_std]``, ``std::``, SLOC, and Kani harnesses."""
    if not src_dir.is_dir():
        return {
            "exists": False,
            "src_dir": str(src_dir),
            "files": [],
            "has_no_std": False,
            "std_violations": [],
            "total_sloc": 0,
            "tcb_sloc": 0,
            "test_sloc": 0,
            "kani_sloc": 0,
            "kani_harnesses": [],
            "passed": False,
        }

    rs_files = sorted(src_dir.rglob("*.rs"))
    has_no_std = False
    std_violations: List[Dict[str, Any]] = []
    kani_harnesses: List[str] = []
    total_sloc = 0
    tcb_sloc = 0
    test_sloc = 0
    kani_sloc = 0
    per_file: List[Dict[str, Any]] = []

    for rs_path in rs_files:
        raw_text = rs_path.read_text(encoding="utf-8", errors="replace")
        code_lines = _strip_comments_only(raw_text)
        brace_lines = _strip_comments_and_strings(raw_text)

        file_total = 0
        file_tcb = 0
        file_has_no_std = False

        brace_depth = 0
        pending_cfg_test = False
        cfg_test_entry_depth: Optional[int] = None
        pending_cfg_kani = False
        cfg_kani_entry_depth: Optional[int] = None
        pending_kani_proof = False

        for line_no, (code_line, brace_line) in enumerate(zip(code_lines, brace_lines), start=1):
            stripped = code_line.strip()
            if not stripped:
                continue

            file_total += 1
            total_sloc += 1

            if _NO_STD_RE.search(code_line):
                file_has_no_std = True
                if rs_path.name == "lib.rs" or len(rs_files) == 1:
                    has_no_std = True

            if _CFG_TEST_RE.search(code_line):
                pending_cfg_test = True

            if _CFG_KANI_RE.search(code_line):
                pending_cfg_kani = True

            if _KANI_PROOF_RE.search(code_line):
                pending_kani_proof = True

            if pending_kani_proof:
                fn_m = _FN_NAME_RE.search(code_line)
                if fn_m:
                    rel = str(rs_path.relative_to(src_dir)).replace("\\", "/")
                    kani_harnesses.append(f"{rel}::{fn_m.group(1)}")
                    pending_kani_proof = False

            in_test_now = cfg_test_entry_depth is not None or pending_cfg_test
            in_kani_now = cfg_kani_entry_depth is not None or pending_cfg_kani

            if in_test_now:
                test_sloc += 1
            elif in_kani_now:
                kani_sloc += 1
            else:
                tcb_sloc += 1
                file_tcb += 1

            if not in_test_now and _STD_REF_RE.search(brace_line):
                std_violations.append({
                    "file": str(rs_path.relative_to(src_dir)).replace("\\", "/"),
                    "line": line_no,
                    "text": stripped[:160],
                })

            opens = brace_line.count("{")
            closes = brace_line.count("}")
            prev_depth = brace_depth
            brace_depth = max(0, brace_depth + opens - closes)

            if pending_cfg_test:
                if opens > 0:
                    if brace_depth > prev_depth:
                        cfg_test_entry_depth = prev_depth
                    pending_cfg_test = False
                elif ";" in brace_line:
                    pending_cfg_test = False

            if cfg_test_entry_depth is not None and brace_depth <= cfg_test_entry_depth:
                cfg_test_entry_depth = None

            if pending_cfg_kani:
                if opens > 0:
                    if brace_depth > prev_depth:
                        cfg_kani_entry_depth = prev_depth
                    pending_cfg_kani = False
                elif ";" in brace_line:
                    pending_cfg_kani = False

            if cfg_kani_entry_depth is not None and brace_depth <= cfg_kani_entry_depth:
                cfg_kani_entry_depth = None

        per_file.append({
            "file": str(rs_path.relative_to(src_dir)).replace("\\", "/"),
            "total_sloc": file_total,
            "tcb_sloc": file_tcb,
            "has_no_std": file_has_no_std,
        })

    if not has_no_std and any(f["has_no_std"] for f in per_file):
        has_no_std = True

    passed = bool(rs_files) and has_no_std and len(std_violations) == 0
    return {
        "exists": True,
        "src_dir": str(src_dir),
        "file_count": len(rs_files),
        "files": per_file,
        "has_no_std": has_no_std,
        "std_violations": std_violations,
        "total_sloc": total_sloc,
        "tcb_sloc": tcb_sloc,
        "test_sloc": test_sloc,
        "kani_sloc": kani_sloc,
        "kani_harnesses": kani_harnesses,
        "passed": passed,
    }


def run_cargo_test(manifest_path: Path) -> Dict[str, Any]:
    """Run ``cargo test --manifest-path <manifest_path>`` and return structured output."""
    if not manifest_path.is_file():
        return {
            "executed": False,
            "passed": False,
            "returncode": -1,
            "reason": f"manifest_not_found:{manifest_path}",
            "stdout": "",
            "stderr": "",
        }
def run_cargo_test(manifest_path: Path, *, require_cargo: bool = False) -> Dict[str, Any]:
    """Run ``cargo test`` in the TCB crate if ``cargo`` is available (skips cleanly unless required)."""
    if not manifest_path.is_file():
        return {
            "executed": False,
            "status": "failed",
            "passed": False,
            "returncode": -1,
            "reason": f"manifest_not_found:{manifest_path}",
            "stdout": "",
            "stderr": "",
        }
    if shutil.which("cargo") is None:
        return {
            "executed": False,
            "status": "failed" if require_cargo else "skipped",
            "passed": not require_cargo,
            "returncode": -1 if require_cargo else 0,
            "reason": "cargo_not_installed",
            "stdout": "",
            "stderr": "",
        }
    proc = subprocess.run(
        ["cargo", "test", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    return {
        "executed": True,
        "status": "passed" if proc.returncode == 0 else "failed",
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _is_kani_installed() -> Tuple[bool, str]:
    if shutil.which("cargo") is None:
        return False, "cargo_not_installed"
    try:
        proc = subprocess.run(
            ["cargo", "kani", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "cargo-kani"
        return False, (proc.stderr or proc.stdout).strip() or "cargo-kani_unavailable"
    except Exception as exc:
        return False, str(exc)


def check_and_run_kani(manifest_path: Path, kani_harnesses: Sequence[str]) -> Dict[str, Any]:
    """Run ``cargo kani`` if installed; otherwise skip cleanly while verifying harness presence."""
    harnesses = list(kani_harnesses)
    installed, version_or_reason = _is_kani_installed()
    if not installed:
        return {
            "installed": False,
            "status": "skipped",
            "reason": version_or_reason,
            "harnesses_count": len(harnesses),
            "harnesses": harnesses,
            "harnesses_verified_present": len(harnesses) > 0,
            "passed": len(harnesses) > 0,
        }

    if not manifest_path.is_file():
        return {
            "installed": True,
            "status": "failed",
            "reason": f"manifest_not_found:{manifest_path}",
            "harnesses_count": len(harnesses),
            "harnesses": harnesses,
            "harnesses_verified_present": len(harnesses) > 0,
            "passed": False,
        }

    proc = subprocess.run(
        ["cargo", "kani", "--manifest-path", str(manifest_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    return {
        "installed": True,
        "version": version_or_reason,
        "status": "passed" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "harnesses_count": len(harnesses),
        "harnesses": harnesses,
        "harnesses_verified_present": len(harnesses) > 0,
        "passed": proc.returncode == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def verify_tcb(
    repo_root: Optional[Path] = None,
    *,
    src_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    require_cargo: bool = False,
) -> Dict[str, Any]:
    """Run full Mini-OS 4 TCB formal verification & audit pipeline."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    resolved_src = Path(src_dir) if src_dir is not None else (root / "rust" / "aetheris-rt-core" / "src")
    resolved_manifest = (
        Path(manifest_path) if manifest_path is not None else (root / "rust" / "aetheris-rt-core" / "Cargo.toml")
    )

    if not resolved_src.is_dir() or not resolved_manifest.is_file():
        return {
            "ok": False,
            "status": "missing_tcb_crate",
            "error": f"aetheris-rt-core crate not found at {resolved_manifest}",
            "src_audit": audit_tcb_sources(resolved_src),
            "cargo_test": {"executed": False, "status": "failed", "passed": False},
            "kani": {"installed": False, "status": "skipped", "harnesses_verified_present": False},
        }

    src_audit = audit_tcb_sources(resolved_src)
    cargo_res = run_cargo_test(resolved_manifest, require_cargo=require_cargo)
    kani_res = check_and_run_kani(resolved_manifest, src_audit["kani_harnesses"])

    ok = bool(src_audit["passed"]) and bool(cargo_res["passed"]) and bool(kani_res["passed"])
    has_skips = (cargo_res.get("status") == "skipped") or (kani_res.get("status") == "skipped")
    status = "failed" if not ok else ("verified_with_skips" if has_skips else "verified")
    return {
        "ok": ok,
        "status": status,
        "manifest_path": str(resolved_manifest),
        "src_audit": src_audit,
        "cargo_test": cargo_res,
        "kani": kani_res,
    }


def format_audit_report(summary: Mapping[str, Any]) -> str:
    """Format TCB verification summary as human-readable text."""
    src = summary.get("src_audit") or {}
    cargo = summary.get("cargo_test") or {}
    kani = summary.get("kani") or {}
    lines = [
        f"Mini-OS 4 Formal TCB Audit | status={summary.get('status')} | ok={summary.get('ok')}",
        f"  crate_manifest : {summary.get('manifest_path', 'N/A')}",
        f"  #![no_std]     : {src.get('has_no_std')}",
        f"  std:: leaks    : {len(src.get('std_violations') or [])}",
        f"  TCB SLOC       : {src.get('tcb_sloc', 0)} (total={src.get('total_sloc', 0)}, test={src.get('test_sloc', 0)}, kani={src.get('kani_sloc', 0)})",
        f"  cargo test     : executed={cargo.get('executed')} passed={cargo.get('passed')}",
        f"  cargo kani     : status={kani.get('status')} installed={kani.get('installed')} harnesses={kani.get('harnesses_count', 0)}",
    ]
    if summary.get("error"):
        lines.append(f"  error          : {summary['error']}")
    for viol in src.get("std_violations") or []:
        lines.append(f"  std:: violation: {viol['file']}:{viol['line']}: {viol['text']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=None, help="Path to aetheris-rt-core/src")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Path to aetheris-rt-core/Cargo.toml")
    parser.add_argument("--json", action="store_true", help="Emit JSON audit summary.")
    parser.add_argument("--require-cargo", action="store_true", help="Fail if cargo toolchain is not installed.")
    args = parser.parse_args(argv)

    summary = verify_tcb(src_dir=args.src_dir, manifest_path=args.manifest_path, require_cargo=bool(args.require_cargo))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_audit_report(summary))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
