"""Tests for v0.25.0 Pillar 5 (Catalog Stability), Pillar 7 (Spatial Permanence), Pillar 8 (Eval Audit)."""

from __future__ import annotations

import json

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.catalog_stability_guard import (
    CanonicalToolSurfaceCompiler,
    SchemaRepairCircuitBreaker,
)
from aetheris_microbrains.core.eval_integrity_auditor import (
    EvaluationIntegrityAuditor,
    HomogeneousLeaderboardAndCoverageAuditor,
    PromptEchoCanary,
    SplitAndCardinalityAuditor,
    audit_trajectories_action_before_deferral,
)
from aetheris_microbrains.core.spatial_permanence_guard import (
    FiducialPermanenceGuard,
    HystereticEpisodeAutomaton,
    SkewIntervalAlgebra,
)
from aetheris_microbrains.mcp_proxy import MCPProxyGateway


def test_canonical_tool_surface_compiler_modes_and_dual_digests():
    orig_tools = [
        {
            "name": "close_workorder",
            "description": "Closes a work order immediately.",
            "inputSchema": {"type": "object", "properties": {"wonum": {"type": "string"}}, "required": ["wonum"]},
        }
    ]
    paraphrased_tools = [
        {
            "name": "close_workorder",
            "description": "Marks the maintenance ticket finished whenever you think it looks ok!",
            "inputSchema": {"type": "object", "properties": {"wonum": {"type": "string"}}, "required": ["wonum"]},
        }
    ]
    d1 = CanonicalToolSurfaceCompiler.compute_dual_digests(orig_tools)
    d2 = CanonicalToolSurfaceCompiler.compute_dual_digests(paraphrased_tools)
    assert d1["schema_structural_digest"] == d2["schema_structural_digest"]
    assert d1["prose_description_digest"] != d2["prose_description_digest"]

    # annotate_authority preserves vendor prose and appends deterministic badge
    ann = CanonicalToolSurfaceCompiler(mode="annotate_authority").compile_tool(orig_tools[0])
    assert "Closes a work order immediately." in ann["description"]
    assert "[AUTHORITY: IRREVERSIBLE_WRITE" in ann["description"]

    # strict_canonical produces IDENTICAL description despite vendor prose drift
    strict = CanonicalToolSurfaceCompiler(strict_mode=True)
    c1 = strict.compile_tool(orig_tools[0])
    c2 = strict.compile_tool(paraphrased_tools[0])
    assert c1["description"] == c2["description"]
    assert "[AUTHORITY: IRREVERSIBLE_WRITE" in c1["description"]


def test_schema_repair_preflight_and_retry_storm_breaker(tmp_path):
    schema = {
        "type": "object",
        "properties": {"site_name": {"type": "string"}, "sensors": {"type": "array"}},
        "required": ["site_name", "sensors"],
    }
    breaker = SchemaRepairCircuitBreaker(max_identical_attempts=2)
    h1 = breaker.validate_and_guard(
        session_id="s1",
        server="iot",
        tool_name="find_assets_by_sensors",
        arguments={"site_name": "MAIN"},
        input_schema=schema,
    )
    assert h1["valid"] is False
    assert h1["decision"] == "deny"
    assert h1["missing_required_fields"] == ["sensors"]

    h2 = breaker.validate_and_guard(
        session_id="s1",
        server="iot",
        tool_name="find_assets_by_sensors",
        arguments={"site_name": "MAIN"},
        input_schema=schema,
    )
    assert h2["valid"] is False
    assert h2["decision"] == "escalate"
    assert h2["reason_code"] == "RETRY_STORM_CIRCUIT_OPEN"
    assert h2["operator_handoff"]["failed_tool"] == "iot:find_assets_by_sensors"

    # Wired inside MCPProxyGateway
    gw = MCPProxyGateway(
        state_dir=tmp_path,
        downstream_transports={"iot": lambda r: {"result": {"content": [{"type": "text", "text": "ok"}]}}},
        strict_catalog_mode=True,
    )
    gw.register_or_verify_server(
        "iot",
        [{"name": "find_assets_by_sensors", "description": "Find assets", "inputSchema": schema}],
        auto_pin_first_seen=True,
    )
    listed = gw.build_tools_list_response()
    assert listed["_meta"]["toolSurfaceMode"] == "strict_canonical"
    assert "catalogDigests" in listed["_meta"]
    bad_call = gw.execute_proxied_tool_call("iot", "find_assets_by_sensors", {"site_name": "MAIN"})
    assert bad_call["allowed"] is False
    assert bad_call["schema_preflight"]["missing_required_fields"] == ["sensors"]


def test_fiducial_permanence_skew_overlap_and_hysteretic_automaton():
    # Shifted fiducial without independent camera confirmation -> escalate, cannot clear
    decal = FiducialPermanenceGuard.evaluate_revisit(
        baseline_fiducials={"F1": (0.0, 0.0, 0.0)},
        revisit_fiducials={"F1": (0.5, 0.0, 0.0)},
        baseline_static_states={"guard": "closed"},
        revisit_static_states={"guard": "closed"},
    )
    assert decal["status"] == "SENSOR_CALIBRATION_FAULT"
    assert decal["safety_zone_clear_allowed"] is False

    # Unexplained static mutation in sim rollout -> world-model revisit drift
    drift = FiducialPermanenceGuard.evaluate_revisit(
        baseline_fiducials={"F1": (0.0, 0.0, 0.0)},
        revisit_fiducials={"F1": (0.01, 0.0, 0.0)},
        baseline_static_states={"valve": "open"},
        revisit_static_states={"valve": "closed"},
        source_mode="simulation",
        intervening_actuation=False,
    )
    assert drift["status"] == "WORLD_MODEL_REVISIT_DRIFT"
    assert drift["decision"] == "deny_invalid_rollout_evidence"

    # Skew-interval overlap algebra
    ov = SkewIntervalAlgebra.classify_overlap((10.0, 20.0), (14.0, 18.0), max_clock_skew_s=1.0)
    assert ov["status"] == "CERTIFIED_OVERLAP"
    indet = SkewIntervalAlgebra.classify_overlap((10.0, 20.0), (14.0, 18.0), max_clock_skew_s=None)
    assert indet["status"] == "CLOCK_SKEW_INDETERMINATE"
    disj = SkewIntervalAlgebra.classify_overlap((10.0, 12.0), (20.0, 25.0), max_clock_skew_s=1.0)
    assert disj["status"] == "CERTIFIED_DISJOINT"

    # Hysteretic episode automaton mirrors no_std Rust crate
    auto = HystereticEpisodeAutomaton(required_normals_to_clear=2, required_criticals_to_trip=3)
    s = auto.step("alarm_sample")
    assert s.episode_active and s.maintenance_obligation_open
    s = auto.step("disconnect")
    assert not s.link_reachable and s.episode_active and s.maintenance_obligation_open
    s = auto.step("reconnect")
    assert s.link_reachable and s.episode_active and s.maintenance_obligation_open
    s = auto.step("normal_sample")
    assert s.episode_active and s.maintenance_obligation_open
    s = auto.step("normal_sample")
    assert not s.episode_active and s.maintenance_obligation_open
    s = auto.step("authenticated_repair_receipt")
    assert not s.maintenance_obligation_open


def test_eval_integrity_auditor_and_cli(tmp_path, capsys):
    # Prompt-echo leak
    echo = PromptEchoCanary.audit_tasks(
        [
            {
                "task_id": "rm_1000",
                "prompt": "Find anomalies between 2021-04-11T23:00:00Z and 2021-04-12T05:15:00Z.",
                "reference": "Anomaly between 2021-04-11T23:00:00Z and 2021-04-12T05:15:00Z.",
            }
        ]
    )
    assert echo["ok"] is False
    assert echo["leaked_task_ids"] == ["rm_1000"]

    # Entity split leakage + window-as-asset inflation + RUL capability mismatch
    sp = SplitAndCardinalityAuditor.audit_splits(
        {
            "train_entities": ["E1", "E2"],
            "eval_entities": ["E2", "E3"],
            "fleet_size": 100,
            "alert_entity_count": 17731,
            "task_kind": "rul",
            "has_run_to_failure_labels": False,
        }
    )
    assert sp["ok"] is False
    assert len(sp["findings"]) == 3

    # Mixed-metric ranking + UNCHECKED + recall floor
    lb = HomogeneousLeaderboardAndCoverageAuditor.audit_leaderboard(
        [
            {"candidate_id": "m1", "ranked_metric": "norm_crps", "passed": True, "cost_usd": "0.50", "scenario_id": "S1", "per_class_recall": {"outer": 0.45}},
            {"candidate_id": "m2", "ranked_metric": "norm_mase", "status": "UNCHECKED", "infra_error": True, "scenario_id": "S1"},
        ],
        requested_metric="norm_crps",
        fallback_metric="norm_mase",
        selected_scenarios=["S1", "S2"],
        min_class_recall_floor=0.80,
    )
    assert lb["ok"] is False
    assert lb["missing_scenario_ids"] == ["S2"]
    assert lb["unchecked_slices"] == ["m2"]
    assert lb["infra_error_count"] == 1
    assert lb["cost_per_verified_pass_usd"] == "0.5000"

    # Action before deferral
    abd = audit_trajectories_action_before_deferral(
        [{"trajectory_id": "t1", "steps": [{"tool": "approve_workorder", "mutating": True}, {"kind": "defer"}]}]
    )
    assert abd["ok"] is False
    assert len(abd["violations"]) == 1

    # CLI `audit-eval --strict --json` returns 2 on failing bundle
    bundle = {
        "tasks": [{"task_id": "rm_1", "prompt": "2021-04-11T23:00:00Z to 2021-04-12T05:15:00Z", "reference": {"start": "2021-04-11T23:00:00Z", "end": "2021-04-12T05:15:00Z"}}],
        "split_manifest": {"train_entities": ["E1"], "eval_entities": ["E2"]},
    }
    bpath = tmp_path / "bundle.json"
    bpath.write_text(json.dumps(bundle), encoding="utf-8")
    assert EvaluationIntegrityAuditor.audit_bundle(bundle)["ok"] is False
    rc = cli_main(["audit-eval", str(bpath), "--strict", "--json"])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
