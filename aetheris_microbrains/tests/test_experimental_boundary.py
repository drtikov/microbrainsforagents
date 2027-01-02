"""CI guard: production code must never import the experimental prototypes.

`experimental/__init__.py` documents the directory as unwired research code.
This AST check enforces that boundary so an accidental import cannot silently
bloat the runtime surface or pull untested code onto a decision path.
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
_ALLOWED_PREFIXES = (
    "aetheris_microbrains/experimental/",
    "aetheris_microbrains/tests/",
    "examples/",
    # Governed opt-in LAB_RESEARCH_MODULES bridge (authority=False, wheel-safe ImportError guard,
    # gated by Tier-0 CounterfactualMemoryFirewall, never imported by Tier-0).
    "aetheris_microbrains/psyche_consolidation.py",
)


def _experimental_imports(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if "experimental" in module.split("."):
                yield node.lineno, module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if "experimental" in alias.name.split("."):
                    yield node.lineno, alias.name


def test_no_production_module_imports_experimental():
    offenders = []
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(REPO).as_posix()
        if any(rel.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, module in _experimental_imports(tree):
            offenders.append(f"{rel}:{lineno}:{module}")
    assert offenders == [], offenders
