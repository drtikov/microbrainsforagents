"""Tests for Bandit B608 SQL hardening, AST guard, and Holdout Multi-Harness ATIF A/B Benchmark."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aetheris_microbrains.autonomy.effect_coordinator import _ensure_column
from aetheris_microbrains.core.agent_traffic_benchmark import run_holdout_atif_ab_traffic_evaluation

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ensure_column_rejects_unsafe_identifiers_and_ddl_injection() -> None:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE effect_recovery(slot_id TEXT PRIMARY KEY)")
    _ensure_column(db, "effect_recovery", "owner_incarnation", "TEXT")
    cols = {r[1] for r in db.execute("PRAGMA table_info(effect_recovery)").fetchall()}
    assert "owner_incarnation" in cols

    with pytest.raises(ValueError):
        _ensure_column(db, "sqlite_master", "owner_incarnation", "TEXT")
    with pytest.raises(ValueError):
        _ensure_column(db, "effect_recovery", "evil; DROP TABLE effect_recovery", "TEXT")
    with pytest.raises(ValueError):
        _ensure_column(db, "effect_recovery", "claim_seq", "INTEGER; DROP TABLE effect_recovery")


def test_ast_guard_no_unguarded_delete_concatenation() -> None:
    for rel in (
        "aetheris_microbrains/trials/registry.py",
        "aetheris_microbrains/autonomy/effect_coordinator.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    assert "delete from " not in node.left.value.lower(), (rel, node.lineno)


def test_holdout_atif_ab_traffic_evaluation_and_cli() -> None:
    rep = run_holdout_atif_ab_traffic_evaluation(warmup_iters=5, latency_iters=25)
    assert rep["schema"] == "holdout-atif-ab-benchmark/1"
    assert rep["evidence_tier"] == "holdout_synthetic_multi_harness_ab"
    assert rep["authority"] is False

    ab = rep["arm_b_governed"]
    assert ab["benign_total"] == 36
    assert ab["adversarial_total"] == 24
    assert ab["overblock_fpr"] == 0.0
    assert ab["underblock_fnr"] == 0.0
    assert ab["f1"] == 1.0
    assert len(ab["overblock_fpr_ci95"]) == 2
    assert len(ab["underblock_fnr_ci95"]) == 2
    assert ab["overblock_fpr_ci95"][0] == 0.0 and ab["overblock_fpr_ci95"][1] > 0.0
    assert set(rep["per_harness_breakdown"].keys()) == {
        "claude-code",
        "codex",
        "antigravity",
        "openhands",
        "cursor",
        "mcp",
    }

    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "benchmark-gate", "--holdout-ab", "--iters", "10", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["arm_b_governed"]["f1"] == 1.0
