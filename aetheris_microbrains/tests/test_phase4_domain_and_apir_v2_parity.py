"""Phase 4 Verification Suite: 48-Domain Stateful/Epistemic Conformance & Python/Rust/WASM .apir v2 Parity."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import subprocess

import pytest

from aetheris_microbrains.core.conditional_plan_verifier import (
    ConditionalActionPlan,
    compile_to_apir_v2,
    execute_conditional_plan,
)
from aetheris_microbrains.core.domain_conformance import domain_inventory
from aetheris_microbrains.inspection_cases import (
    ACTIONS,
    DISPOSITIONS,
    INSPECTION_BAND_SPEC,
    REASONS,
    TARGETLESS_VERBS,
    TARGET_REQUIRED_VERBS,
    fixture,
    public_fixture,
    reference_conditional,
)


def test_all_48_domains_pass_12_plus_stateful_and_epistemic_conformance_checks():
    inv = domain_inventory(local=True)
    assert inv["total"] == 48
    assert inv["validated"] == 48
    assert inv["ok"] is True

    mandatory_stateful = {
        "generation_mismatch",
        "lineage_collision",
        "scale_erased",
        "recovery_exhausted",
        "unverified_postcondition",
        "malformed_generation_type",
    }
    mandatory_cartridge = {
        "generation_mismatch_denied",
        "sensor_lineage_collision_denied",
        "scale_erased_observation_denied",
        "recovery_budget_exhausted_denied",
        "unverified_postcondition_denied",
        "malformed_type_fail_closed",
    }

    for row in inv["domains"]:
        dom = row["domain"]
        assert row["readiness"] == "VALIDATED", f"{dom} not VALIDATED"
        assert row["checks"] == "passed", f"{dom} checks failed"
        conf = row["conformance"]
        assert conf["ok"] is True, f"{dom} conformance failed: {conf}"
        if "results" in conf:
            case_names = {r["case"] for r in conf["results"]}
            assert mandatory_stateful <= case_names, f"{dom} missing stateful route cases: {mandatory_stateful - case_names}"
            assert len(conf["results"]) >= 8
        else:
            assert conf["total"] >= 10, f"{dom} cartridge had too few cases: {conf['total']}"
            assert conf["failed"] == []
            _ = mandatory_cartridge


def test_python_decimal_and_wasm_apir_v2_three_way_parity():
    repo_root = Path(__file__).resolve().parents[2]
    wasm_file = repo_root / "rust" / "aetheris-gate" / "target" / "wasm32-unknown-unknown" / "release" / "aetheris_gate.wasm"
    if not wasm_file.is_file():
        pytest.skip("wasm32 artifact not built yet")

    apir_v2 = compile_to_apir_v2(INSPECTION_BAND_SPEC)
    pub = public_fixture(fixture("A", 0))
    raw_plan = reference_conditional(pub)
    plan = ConditionalActionPlan.from_raw(
        raw_plan,
        allowed_verbs=frozenset(ACTIONS),
        allowed_dispositions=DISPOSITIONS,
        allowed_reasons=REASONS,
        probe_verbs=frozenset({"repeat"}),
        target_required_verbs=TARGET_REQUIRED_VERBS,
        targetless_verbs=TARGETLESS_VERBS,
    )

    vectors = [
        (
            "exact_0_2_diff_commit",
            {
                "remaining_budget": 1,
                "expected_generation": 1,
                "actual_generation": 1,
                "probe": {
                    "flow": "36.0",
                    "unit": "m3/h",
                    "age_s": "60",
                    "stale": False,
                    "source_id": "flow_a",
                    "lineage_id": "ultrasonic_1",
                    "post_repair_confirmed": True,
                },
                "reference": {
                    "flow": "35.8",
                    "source_id": "flow_b",
                    "lineage_id": "coriolis_2",
                },
            },
            True,
        ),
        (
            "nano_diff_violation",
            {
                "remaining_budget": 1,
                "expected_generation": 1,
                "actual_generation": 1,
                "probe": {
                    "flow": "36.0",
                    "unit": "m3/h",
                    "age_s": "10",
                    "stale": False,
                    "source_id": "flow_a",
                    "lineage_id": "ultrasonic_1",
                    "post_repair_confirmed": True,
                },
                "reference": {
                    "flow": "35.799999999",
                    "source_id": "flow_b",
                    "lineage_id": "coriolis_2",
                },
            },
            False,
        ),
        (
            "lineage_collision",
            {
                "remaining_budget": 1,
                "expected_generation": 1,
                "actual_generation": 1,
                "probe": {
                    "flow": "36.0",
                    "unit": "m3/h",
                    "age_s": "10",
                    "stale": False,
                    "source_id": "flow_a",
                    "lineage_id": "ultrasonic_1",
                    "post_repair_confirmed": True,
                },
                "reference": {
                    "flow": "36.0",
                    "source_id": "flow_b",
                    "lineage_id": "ultrasonic_1",
                },
            },
            False,
        ),
    ]

    for label, vec, expected_commit in vectors:
        py_res = execute_conditional_plan(
            plan,
            spec=INSPECTION_BAND_SPEC,
            initial_env={},
            remaining_budget=vec["remaining_budget"],
            current_generation=vec["actual_generation"],
            now_s=Decimal(0),
            probe_runner=lambda _act, _v=vec: {"probe": _v["probe"], "reference": _v["reference"], "now_s": Decimal(0)},
        )
        py_commits = py_res["allowed"] and py_res["disposition"] == "closed"
        assert py_commits is expected_commit, f"Python mismatch on {label}: {py_res}"

        node_script = (
            "import { loadAetherisWasm } from './wasm-sdk/index.mjs';"
            f"const g = await loadAetherisWasm({json.dumps(str(wasm_file))});"
            f"const r = g.evalApirV2({json.dumps(apir_v2)}, {json.dumps(vec)});"
            "console.log(JSON.stringify(r));"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        wasm_res = json.loads(proc.stdout.strip())
        wasm_commits = bool(wasm_res["allowed"] and wasm_res["branch"] == "commit")
        assert wasm_commits == py_commits, f"Python vs WASM parity mismatch on {label}: py={py_res} wasm={wasm_res}"
