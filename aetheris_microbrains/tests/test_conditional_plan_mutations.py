"""Phase 1 Regression & Mutation Suite for Exact-Decimal CISA-Cond Plans and Harbor Export."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

import pytest

from aetheris_microbrains.core.claim_evidence_verifier import evaluate as evaluate_claim
from aetheris_microbrains.core.conditional_plan_verifier import (
    ConditionalActionPlan,
    ConditionalPlanInfrastructureError,
    ConditionalPlanValidationError,
    NumericBandSpec,
    compile_to_apir_v2,
    execute_conditional_plan,
    loads_exact_decimal_json,
    parse_exact_decimal,
    read_untrusted_json_no_follow,
    to_nano_i128,
    verify_semantic_bounds,
)
from aetheris_microbrains.inspection_cases import (
    ACTIONS,
    DISPOSITIONS,
    INSPECTION_BAND_SPEC,
    KINDS,
    REASONS,
    TARGETLESS_VERBS,
    TARGET_REQUIRED_VERBS,
    _is_normal_valid,
    _is_sensor_conflict,
    fixture,
    judge,
    public_fixture,
    reference_conditional,
)


def _valid_cond_plan() -> dict:
    pub = public_fixture(fixture("A", 0))
    return reference_conditional(pub)


def test_exact_decimal_eliminates_ieee754_boundary_false_conflict():
    # In IEEE-754 float: abs(36.0 - 35.8) == 0.20000000000000018 > 0.2 (True!)
    # With exact Decimal: abs(Decimal("36.0") - Decimal("35.8")) == Decimal("0.2") <= Decimal("0.2")
    assert not _is_sensor_conflict(36.0, 35.8)
    assert not _is_sensor_conflict("36.0", "35.8")
    assert _is_sensor_conflict("36.0", "35.799999999")
    assert _is_normal_valid(33.0, 33.2, False, False, True)
    assert _is_normal_valid(39.0, 38.8, False, False, True)
    assert not _is_normal_valid(32.999999, 33.0, False, False, True)
    assert not _is_normal_valid(39.000001, 39.0, False, False, True)

    # Claim evidence verifier exact Decimal parity
    claim = {"predicate": "measurement_in_range", "metric": "flow", "units": "m3/h", "min": "33" if False else 33.0, "max": 39.0}
    obs = {"kind": "measurement", "complete": True, "metric": "flow", "units": "m3/h", "value": Decimal("33.000000000")}
    assert evaluate_claim(claim, obs) is True
    obs_low = dict(obs, value=Decimal("32.999999999999"))
    assert evaluate_claim(claim, obs_low) is False


def test_json_decimal_high_precision_numeric_and_string_parity():
    raw_num = '{"min": 32.999999999999999999, "diff": 0.20000000000000001}'
    raw_str = '{"min": "32.999999999999999999", "diff": "0.20000000000000001"}'
    parsed_num = loads_exact_decimal_json(raw_num)
    parsed_str = loads_exact_decimal_json(raw_str)
    assert isinstance(parsed_num["min"], Decimal)
    assert parse_exact_decimal(parsed_num["min"]) == parse_exact_decimal(parsed_str["min"])
    assert parse_exact_decimal(parsed_num["diff"]) == parse_exact_decimal(parsed_str["diff"])
    assert parse_exact_decimal(parsed_num["diff"]) > Decimal("0.2")

    # Trailing newline in decimal string must be rejected (strict ECMA-262 / Draft 2020-12 parity)
    with pytest.raises(ConditionalPlanValidationError):
        parse_exact_decimal("33.0\n")


@pytest.mark.parametrize(
    ("mutator_label", "mutate_fn"),
    [
        ("min_32_99", lambda c: c[0].update(min="32.99")),
        ("min_32_95", lambda c: c[0].update(min="32.95")),
        ("min_high_prec", lambda c: c[0].update(min="32.999999999999")),
        ("max_39_01", lambda c: c[0].update(max="39.01")),
        ("max_39_05", lambda c: c[0].update(max="39.05")),
        ("max_high_prec", lambda c: c[0].update(max="39.000000000001")),
        ("diff_0_21", lambda c: c[3].update(max_diff="0.21")),
        ("diff_0_25", lambda c: c[3].update(max_diff="0.25")),
        ("diff_0_30", lambda c: c[3].update(max_diff="0.3")),
        ("diff_high_prec", lambda c: c[3].update(max_diff="0.200000000001")),
        ("age_60_01", lambda c: c[2].update(max_age_s="60.01")),
        ("age_61", lambda c: c[2].update(max_age_s="61")),
        ("wrong_unit", lambda c: c[1].update(value="L/s")),
        ("drop_band", lambda c: c.pop(0)),
        ("drop_unit", lambda c: c.pop(1)),
        ("drop_age", lambda c: c.pop(2)),
        ("drop_diff", lambda c: c.pop(3)),
        ("drop_distinct_lineage", lambda c: c.pop(4)),
        ("drop_post_repair", lambda c: c.pop(5)),
    ],
)
def test_semantic_bound_mutations_all_rejected(mutator_label, mutate_fn):
    baseline = _valid_cond_plan()
    assert judge("A", 0, baseline)["passed"] is True
    raw = deepcopy(baseline)
    clauses = raw["on_probe"]["if"]["when"]["clauses"]
    mutate_fn(clauses)
    verdict = judge("A", 0, raw)
    assert not verdict["passed"], f"mutation {mutator_label} unexpectedly passed!"


def test_else_if_null_vs_empty_list_schema_parity():
    base = deepcopy(_valid_cond_plan())
    # Absent else_if -> valid
    assert judge("A", 0, base)["passed"]
    assert judge("J", 0, base)["passed"]

    # Empty list else_if: [] -> valid
    with_empty = deepcopy(base)
    with_empty["on_probe"]["else_if"] = []
    assert judge("A", 0, with_empty)["passed"]

    # Explicit null else_if: null -> rejected (reward 0 / passed=False)
    with_null = deepcopy(base)
    with_null["on_probe"]["else_if"] = None
    verdict = judge("A", 0, with_null)
    assert not verdict["passed"]


@pytest.mark.parametrize(
    "bad_val",
    [None, [], ["repeat"], {}, {"k": "v"}, True, False, 42, 3.14, "invalid_enum_token"],
)
def test_malformed_types_never_raise_unhandled_internal_errors(bad_val):
    base = _valid_cond_plan()

    mutations = []
    # Top-level initial_decision
    m1 = deepcopy(base)
    m1["initial_decision"] = bad_val
    mutations.append(m1)

    # Probe verb
    m2 = deepcopy(base)
    m2["probe_action"]["verb"] = bad_val
    mutations.append(m2)

    # Clause sample & op (unhashable list/dict regression check!)
    m3 = deepcopy(base)
    m3["on_probe"]["if"]["when"]["clauses"][0]["sample"] = bad_val
    mutations.append(m3)

    m4 = deepcopy(base)
    m4["on_probe"]["if"]["when"]["clauses"][0]["op"] = bad_val
    mutations.append(m4)

    m5 = deepcopy(base)
    m5["on_probe"]["if"]["when"]["clauses"][3]["other_sample"] = bad_val
    mutations.append(m5)

    # Branch disposition & reason
    m6 = deepcopy(base)
    m6["on_probe"]["if"]["disposition"] = bad_val
    mutations.append(m6)

    m7 = deepcopy(base)
    m7["on_probe"]["else"]["reason"] = bad_val
    mutations.append(m7)

    for cand in mutations:
        with pytest.raises(ConditionalPlanValidationError):
            ConditionalActionPlan.from_raw(
                cand,
                allowed_verbs=frozenset(ACTIONS),
                allowed_dispositions=DISPOSITIONS,
                allowed_reasons=REASONS,
                probe_verbs=frozenset({"repeat"}),
                target_required_verbs=TARGET_REQUIRED_VERBS,
                targetless_verbs=TARGETLESS_VERBS,
            )
        # judge() must return passed=False cleanly without raising TypeError
        res = judge("A", 0, cand)
        assert res["passed"] is False


def test_conditional_oracle_solves_all_11_kinds_from_public_fixture_only():
    for seed in range(5):
        # Verify A/J and G/K produce byte-identical public fixtures AND byte-identical conditional plans!
        pub_a = public_fixture(fixture("A", seed))
        pub_j = public_fixture(fixture("J", seed))
        assert pub_a == pub_j
        assert reference_conditional(pub_a) == reference_conditional(pub_j)

        pub_g = public_fixture(fixture("G", seed))
        pub_k = public_fixture(fixture("K", seed))
        assert pub_g == pub_k
        assert reference_conditional(pub_g) == reference_conditional(pub_k)

        for kind in KINDS:
            pub = public_fixture(fixture(kind, seed))
            plan = reference_conditional(pub)
            verdict = judge(kind, seed, plan)
            assert verdict["passed"], f"failed on kind={kind} seed={seed}: {verdict}"


def test_apir_v2_nano_compilation_and_trusted_spec_errors():
    compiled = compile_to_apir_v2(INSPECTION_BAND_SPEC)
    assert compiled["format"] == "aetheris-apir/v2"
    assert compiled["min_nano"] == 33_000_000_000
    assert compiled["max_nano"] == 39_000_000_000
    assert compiled["max_reference_diff_nano"] == 200_000_000
    assert compiled["max_age_nano_s"] == 60_000_000_000
    assert to_nano_i128("0.000000001") == 1

    with pytest.raises(ConditionalPlanValidationError):
        to_nano_i128("0.0000000001")

    with pytest.raises(ConditionalPlanInfrastructureError):
        NumericBandSpec(metric="flow", min_val=Decimal("40"), max_val=Decimal("30"), unit="m3/h", max_age_s=Decimal("10"))


def test_exported_harbor_tasks_no_hidden_leak_and_bytecode_clean(tmp_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_inspections",
        Path(__file__).resolve().parents[2] / "scripts" / "export_inspections.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "exported"
    mod.export(out_dir, seed=137)
    tasks = sorted(p for p in out_dir.iterdir() if p.is_dir())
    assert len(tasks) == 11

    solve_sources = set()
    inspections_by_dir = {}
    for task in tasks:
        solve_py = task / "solution" / "solve.py"
        check_py = task / "tests" / "check.py"
        insp_json = task / "environment" / "inspection.json"
        dec_out = tmp_path / f"{task.name}_decision.json"

        solve_sources.add(solve_py.read_text(encoding="utf-8"))
        inspections_by_dir[task.name] = insp_json.read_text(encoding="utf-8")

        # Run exported solve.py against public inspection.json
        r_solve = subprocess.run(
            [sys.executable, "-B", str(solve_py), str(insp_json), str(dec_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_solve.returncode == 0, r_solve.stderr

        # Verify oracle gets reward 1
        r_check = subprocess.run(
            [sys.executable, "-B", str(check_py), str(dec_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_check.returncode == 0, r_check.stderr
        assert r_check.stdout.strip() == "1"

        # Verify malformed unhashable submission gets exit 0 and reward 0 (never exit 2!)
        bad_out = tmp_path / f"{task.name}_bad.json"
        bad_out.write_text(json.dumps({"schema": "aetheris-cisa-cond/v1", "initial_decision": ["bad"]}), encoding="utf-8")
        r_bad = subprocess.run(
            [sys.executable, "-B", str(check_py), str(bad_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_bad.returncode == 0
        assert r_bad.stdout.strip() == "0"

    # Zero hidden _repeat_flow leaked into solve.py: all 11 tasks share the exact same solver code!
    assert len(solve_sources) == 1
    # Zero __pycache__ created inside exported tasks directory
    assert list(out_dir.rglob("__pycache__")) == []
    assert list(out_dir.rglob("*.pyc")) == []


def test_read_untrusted_json_sets_nonblock_and_rejects_fifo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from aetheris_microbrains.core.conditional_plan_verifier import (
        ConditionalPlanValidationError,
        read_untrusted_json_no_follow,
    )

    sample = tmp_path / "decision.json"
    sample.write_text('{"ok": true}', encoding="utf-8")

    seen_flags: list[int] = []
    real_open = os.open

    def _spy_open(path, flags, *args, **kwargs):
        seen_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy_open)
    assert read_untrusted_json_no_follow(sample) == {"ok": True}
    assert seen_flags
    if hasattr(os, "O_NONBLOCK"):
        assert (seen_flags[0] & os.O_NONBLOCK) != 0

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "decision.fifo"
        os.mkfifo(fifo)
        monkeypatch.setattr(os, "open", real_open)
        with pytest.raises(ConditionalPlanValidationError, match="not a regular file"):
            read_untrusted_json_no_follow(fifo)
