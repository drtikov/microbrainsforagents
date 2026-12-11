"""Detect package modules with no importers (dead-code lint).

Static import graphs miss two things that keep this repo's modules alive:

* lazy re-exports declared in ``__init__.py`` (``"Name": (".core.mod", "Name")``),
* console entry points declared in ``pyproject.toml``.

The linter resolves absolute and relative imports, counts those two extra
wiring sources, and classifies each module as:

* ``live``       - imported by non-test code, a lazy export, or an entry point,
* ``test_only``  - imported only by tests,
* ``dead``       - no importer at all.

``experimental/`` modules are excluded by default (the package documents them
as unwired research code); pass ``--include-experimental`` to audit them too.

Exit code: 0 when no ``dead`` module is found, 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

PACKAGE = "aetheris_microbrains"


def _iter_python(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


def _module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([PACKAGE] + parts) if parts else PACKAGE


def _package_parts(path: Path, root: Path) -> List[str]:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    # For an __init__.py the package is the containing directory (a root
    # __init__.py maps to the package itself, not to a submodule named
    # "__init__"); for a normal module it is the parent directory.
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    else:
        parts = parts[:-1]
    return [PACKAGE] + parts


def _resolve_imports(tree: ast.AST, path: Path, root: Path) -> Set[str]:
    out: Set[str] = set()
    inside = path.is_relative_to(root)
    pkg_parts = _package_parts(path, root) if inside else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if not inside:
                    continue
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)] if node.level > 1 else list(pkg_parts)
                mod = node.module.split(".") if node.module else []
                target = ".".join(base + mod) if base or mod else ""
            else:
                target = node.module or ""
            if target:
                out.add(target)
            # `from pkg import submodule` may import a module, not just a name.
            for alias in node.names:
                if alias.name and alias.name != "*":
                    out.add(f"{target}.{alias.name}" if target else alias.name)
    return out


_MAIN_GUARD_RE = re.compile(r"if\s+__name__\s*==\s*[\"']__main__[\"']")


def _lazy_export_targets(root: Path) -> Set[str]:
    """Modules referenced by string constants in ``__init__.py`` lazy maps."""
    out: Set[str] = set()
    for init in _iter_python(root):
        if init.name != "__init__.py":
            continue
        try:
            tree = ast.parse(init.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        pkg_parts = _package_parts(init, root)
        base = ".".join(pkg_parts)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                continue
            text = node.value.strip()
            if not text.startswith("."):
                continue
            mod = text.lstrip(".")
            resolved = base if not mod else f"{base}.{mod}"
            out.add(resolved)
    return out


def _entry_point_modules(pyproject: Path) -> Set[str]:
    if not pyproject.is_file():
        return set()
    text = pyproject.read_text(encoding="utf-8", errors="replace")
    out: Set[str] = set()
    for match in re.finditer(r'"([A-Za-z0-9_.]+):[A-Za-z0-9_]+"', text):
        out.add(match.group(1))
    return out


def scan(root: Path, *, include_experimental: bool = False) -> Dict[str, object]:
    modules: Dict[str, Path] = {}
    for path in _iter_python(root):
        if path.name == "__init__.py" or "tests" in path.parts:
            # Package markers are implied by submodule imports; tests are not
            # part of the shipped graph (their import of a module is reported
            # separately as "test-only").
            continue
        name = _module_name(path, root)
        if not name:
            continue
        modules[name] = path

    importers: Dict[str, Set[str]] = {}
    # Importers include examples/scripts outside the package: they are real
    # executable wiring, not test doubles.
    repo_files = _iter_python(root.parent) if root.parent.is_dir() else _iter_python(root)
    for path in repo_files:
        if path.is_relative_to(root.parent):
            rel = path.relative_to(root.parent).with_suffix("")
            parts = list(rel.parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            importer = ".".join(parts) or path.stem
        else:
            importer = path.stem
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for target in _resolve_imports(tree, path, root):
            if target in modules and target != importer:
                importers.setdefault(target, set()).add(importer)

    lazy = _lazy_export_targets(root)
    entry = _entry_point_modules(root.parent / "pyproject.toml")

    def is_test(mod: str) -> bool:
        return "tests" in mod.split(".")

    def is_experimental(mod: str) -> bool:
        return "experimental" in mod.split(".")

    report: Dict[str, Dict[str, List[str]]] = {"live": {}, "test_only": {}, "dead": {}}
    for name in sorted(modules):
        if is_experimental(name) and not include_experimental:
            continue
        users = importers.get(name, set())
        non_test = {u for u in users if not is_test(u)}
        reasons: List[str] = []
        if non_test:
            reasons.append("imported_by:" + ",".join(sorted(non_test)[:3]))
        if name in lazy:
            reasons.append("lazy_export")
        if name in entry or any(e.startswith(name + ".") for e in entry):
            reasons.append("entry_point")
        try:
            if _MAIN_GUARD_RE.search(modules[name].read_text(encoding="utf-8", errors="replace")):
                reasons.append("main_guard")
        except OSError:
            pass
        if reasons:
            report["live"][name] = reasons
        elif users:
            report["test_only"][name] = sorted(users)[:3]
        else:
            report["dead"][name] = []
    return {
        "package_root": str(root),
        "counts": {k: len(v) for k, v in report.items()},
        "live": report["live"],
        "test_only": report["test_only"],
        "dead": report["dead"],
    }


def _read_baseline(path: Path) -> Set[str]:
    if not path.is_file():
        return set()
    out: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            out.add(text)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package-root", default=None, help="Package root (default: aetheris_microbrains)")
    ap.add_argument("--include-experimental", action="store_true", help="Also audit experimental modules")
    ap.add_argument("--json", action="store_true", help="Emit the full report as JSON")
    ap.add_argument("--baseline", default=None,
                    help="Known-dead baseline file (default: scripts/dead_modules_baseline.txt when present)")
    ap.add_argument("--write-baseline", action="store_true", help="Rewrite the baseline from the current dead set")
    args = ap.parse_args(argv)
    root = Path(args.package_root) if args.package_root else Path(__file__).resolve().parents[1] / PACKAGE
    if not root.is_dir():
        print(f"ERROR: package root not found: {root}", file=sys.stderr)
        return 2
    report = scan(root, include_experimental=args.include_experimental)
    default_baseline = Path(__file__).resolve().parent / "dead_modules_baseline.txt"
    baseline_path = Path(args.baseline) if args.baseline else default_baseline
    if args.write_baseline:
        lines = [
            "# Known unimported modules at the time of writing.",
            "# This is a ratchet: scripts/dead_modules_lint.py fails on NEW entries.",
            "# Remove a line when the module is wired (stale entries are reported).",
            *sorted(report["dead"]),
        ]
        baseline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote baseline: {baseline_path} ({len(report['dead'])} entries)")
        return 0
    baseline = _read_baseline(baseline_path) if baseline_path.is_file() else set()
    dead = set(report["dead"])
    new_dead = sorted(dead - baseline)
    known_dead = sorted(dead & baseline)
    stale = sorted(baseline - dead)
    report["baseline"] = {
        "path": str(baseline_path),
        "known_dead": known_dead,
        "new_dead": new_dead,
        "stale_entries": stale,
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        counts = report["counts"]
        print(f"dead_modules_lint: {counts['dead']} dead ({len(known_dead)} known, {len(new_dead)} new), "
              f"{counts['test_only']} test-only, {counts['live']} live")
        for name in new_dead:
            print(f"  NEW-DEAD  {name}")
        for name in stale:
            print(f"  STALE-BASELINE {name} (now live; drop it from the baseline)")
        for name, users in report["test_only"].items():
            print(f"  TEST-ONLY {name} <- {', '.join(users)}")
    return 0 if not new_dead else 1


if __name__ == "__main__":
    raise SystemExit(main())
