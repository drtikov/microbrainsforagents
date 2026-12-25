"""Comprehensive tests for v0.32 Multi-Stratum Skill Capsules, Reflex Sentinels & Frozen Vault."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.morphology_and_vault import (
    FrozenExperienceDistillationVault,
    UnifiedMorphologyManifest,
    VaultCandidateArtifact,
)
from aetheris_microbrains.core.skill_capsule_orchestrator import (
    ActuationSemanticsMode,
    CapsuleStratum,
    CapsuleTerminalStatus,
    ModalityPreconditionRouter,
    SkillCapsuleOrchestrator,
    SkillCapsuleSpec,
)
from aetheris_microbrains.core.verified_reflex_sentinel import (
    PriorityHysteresisSentinelTree,
    ReflexCompilationError,
    ReflexPriorityTier,
    ReflexSentinelNode,
    TotalReflexASTCompiler,
)


def test_crisp_veto_vs_continuous_projection_actuation_semantics() -> None:
    def _clipping_shield(cmd, _state, _mode):
        return {
            "allowed": True,
            "projected_cmd": {"vel": min(0.5, float(cmd["vel"]))},
        }

    # 1. Learned specialist defaults to CRISP_VETO_RECEIPT -> refuses silent clipping
    spec_learned = SkillCapsuleSpec(
        capsule_id="vla_pour",
        stratum=CapsuleStratum.LEARNED_SPECIALIST,
    )
    assert spec_learned.effective_actuation_mode() == ActuationSemanticsMode.CRISP_VETO_RECEIPT
    orch = SkillCapsuleOrchestrator(shield_fn=_clipping_shield)
    rec_learned = orch.execute_capsule(
        spec_learned,
        {"progress_vec": [0.0]},
        step_policy_fn=lambda _t, _s: {"vel": 1.2},
    )
    assert rec_learned.status == CapsuleTerminalStatus.SHIELD_REJECTED
    assert rec_learned.reason_code == "crisp_veto_refused_silent_projection"
    assert rec_learned.unmodified_rejected_command == {"vel": 1.2}
    assert rec_learned.escalate_to_deliberator is True
    assert orch.deliberator_calls_used == 1

    # 2. Analytic skill defaults to CONTINUOUS_PROJECTION -> accepts projected command safely
    spec_analytic = SkillCapsuleSpec(
        capsule_id="servo_approach",
        stratum=CapsuleStratum.ANALYTIC,
        max_ticks=3,
    )
    assert spec_analytic.effective_actuation_mode() == ActuationSemanticsMode.CONTINUOUS_PROJECTION
    applied_vels = []
    rec_analytic = orch.execute_capsule(
        spec_analytic,
        {"progress_vec": [0.0]},
        step_policy_fn=lambda t, _s: {"vel": 1.2} if t < 2 else None,
        apply_cmd_fn=lambda c, s: (applied_vels.append(c["vel"]), {"progress_vec": [s["progress_vec"][0] + c["vel"]]})[1],
    )
    assert rec_analytic.status == CapsuleTerminalStatus.CAPSULE_COMPLETED
    assert applied_vels == [0.5, 0.5]
    assert rec_analytic.zero_llm_calls is True


def test_modality_router_symbolic_routing_precondition_and_exclusivity() -> None:
    router = ModalityPreconditionRouter()
    spec = SkillCapsuleSpec(
        capsule_id="cap_vla",
        stratum=CapsuleStratum.LEARNED_SPECIALIST,
        entry_precondition=lambda s: bool(s.get("home_settled", False)),
        exclusive_handover=True,
    )

    # Symbolic obligation reroutes to ANALYTIC instead of VLA
    sym = router.route(spec, {"home_settled": True}, task_obligations=("exact_count",))
    assert sym["allowed"] is True
    assert sym["selected_stratum"] == CapsuleStratum.ANALYTIC.value
    assert sym["rerouted"] is True

    # Direct addressable file/API reroutes to ANALYTIC
    direct = router.route(spec, {"home_settled": True}, direct_path_addressable=True)
    assert direct["allowed"] is True
    assert direct["selected_stratum"] == CapsuleStratum.ANALYTIC.value

    # Failed start-basin entry precondition blocks specialist launch
    pre_fail = router.route(spec, {"home_settled": False})
    assert pre_fail["allowed"] is False
    assert pre_fail["reason"] == "entry_precondition_failed"

    # Start-basin deviation bound blocks launch outside basin
    dev_fail = router.route(spec, {"home_settled": True, "start_basin_deviation": 0.45}, max_start_basin_deviation=0.10)
    assert dev_fail["allowed"] is False
    assert "outside_specialist_start_basin" in dev_fail["reason"]

    # Exclusive handover lock blocks trailing speculative capsules until released
    ok_lock = router.route(spec, {"home_settled": True, "start_basin_deviation": 0.01}, max_start_basin_deviation=0.10)
    assert ok_lock["allowed"] is True
    trailing = router.route(
        SkillCapsuleSpec(capsule_id="other_cap", stratum=CapsuleStratum.ANALYTIC),
        {},
    )
    assert trailing["allowed"] is False
    assert "exclusive_handover_lock_active" in trailing["reason"]
    router.release_exclusive_lock("cap_vla")
    assert router.active_exclusive_capsule is None


def test_capsule_stall_watchdog_and_local_fault_handler() -> None:
    handled_events = []
    orch = SkillCapsuleOrchestrator()
    orch.register_handler(
        CapsuleTerminalStatus.CAPSULE_STALLED,
        lambda receipt, _state: (handled_events.append(receipt.capsule_id), True)[1],
    )
    spec = SkillCapsuleSpec(
        capsule_id="stuck_policy",
        stratum=CapsuleStratum.LEARNED_SPECIALIST,
        stall_window_ticks=4,
        stall_min_delta=0.01,
        max_ticks=30,
    )
    rec = orch.execute_capsule(
        spec,
        {"progress_vec": [1.0, 2.0]},
        step_policy_fn=lambda _t, _s: {"cmd": "push"},
        apply_cmd_fn=lambda _c, s: dict(s),
    )
    assert rec.status == CapsuleTerminalStatus.CAPSULE_STALLED
    assert rec.handled_locally is True
    assert rec.escalate_to_deliberator is False
    assert rec.zero_llm_calls is True
    assert handled_events == ["stuck_policy"]
    assert orch.deliberator_calls_used == 0


def test_reflex_ast_compiler_rejects_impure_and_dos_expressions() -> None:
    for bad_expr in (
        "__import__('os').system('id')",
        "9 ** 9 ** 9",
        "obs['a'].__class__",
        "lambda x: x",
        "open('/etc/passwd')",
        "f'{obs[\"x\"]}'",
        "obs[dyn_key]",
        "reg[9] > 0",
    ):
        with pytest.raises(ReflexCompilationError):
            TotalReflexASTCompiler.compile(bad_expr)

    # Pure valid expression evaluates cleanly within gas budget
    compiled = TotalReflexASTCompiler.compile("clamp(abs(obs['force_n']), 0, 20) > 15")
    val, ops = TotalReflexASTCompiler.evaluate(compiled, {"force_n": -18.5})
    assert val is True
    assert 1 <= ops <= 16


def test_reflex_sentinel_priority_dominance_and_schmitt_hysteresis() -> None:
    n_low = ReflexSentinelNode(
        node_id="band_watch",
        priority=ReflexPriorityTier.TIER_2_ENVELOPE_MAINTENANCE,
        enter_expr="obs['force_n'] > 5",
        directive="SLOW_DOWN",
    )
    n_high = ReflexSentinelNode(
        node_id="peril_stop",
        priority=ReflexPriorityTier.TIER_0_CRITICAL_PERIL,
        enter_expr="obs['force_n'] > 15",
        exit_expr="obs['force_n'] < 10",
        min_dwell_ticks=3,
        cooldown_ticks=2,
        directive="ESTOP",
    )
    tree = PriorityHysteresisSentinelTree([n_low, n_high])

    # Trigger TIER_0 -> strictly dominates TIER_2
    d1 = tree.evaluate_tick({"force_n": 18.0})
    assert d1.preempted is True
    assert d1.triggered_node == "peril_stop"
    assert d1.directive == "ESTOP"

    # Signal drops to 2.0 (below exit 10.0), but min_dwell_ticks=3 holds it active
    d2 = tree.evaluate_tick({"force_n": 2.0})
    assert d2.triggered_node == "peril_stop"
    d3 = tree.evaluate_tick({"force_n": 2.0})
    assert d3.triggered_node == "peril_stop"
    # After dwell completes, exit condition releases it
    d4 = tree.evaluate_tick({"force_n": 2.0})
    assert d4.preempted is False

    # Cooldown ticks prevent immediate chatter re-trigger
    d5 = tree.evaluate_tick({"force_n": 18.0})
    assert d5.triggered_node != "peril_stop"


def test_morphology_calibration_gate_and_frozen_vault_integrity() -> None:
    uncal_robot = UnifiedMorphologyManifest(
        morphology_id="arm_uncal",
        morphology_kind="robotics",
        calibrated=False,
    )
    assert uncal_robot.validate_for_deployment()["ok"] is False
    assert uncal_robot.validate_for_deployment()["reason"] == "uncalibrated_morphology_export_refused"

    cal_robot = UnifiedMorphologyManifest(
        morphology_id="arm_cal",
        morphology_kind="robotics",
        calibrated=True,
        calibration_sha256="a1b2c3d4e5f60718293a",
    )
    assert cal_robot.validate_for_deployment()["ok"] is True

    vault = FrozenExperienceDistillationVault(cal_robot)

    # Safety regression rejected
    bad_reg = vault.propose_and_promote(
        VaultCandidateArtifact(
            artifact_id="reg_1",
            kind="routing_rule",
            payload={"rule": "prefer analytic for counting"},
            source_session_id="s1",
            paired_parent_scores=(0.5, 0.5),
            paired_candidate_scores=(0.9, 0.9),
            safety_regressions=1,
        )
    )
    assert bad_reg["ok"] is False
    assert bad_reg["reason"] == "candidate_safety_regression_blocked"

    # Benchmark task-ID overfitting rejected
    bad_overfit = vault.propose_and_promote(
        VaultCandidateArtifact(
            artifact_id="ov_1",
            kind="routing_rule",
            payload={"rule": "if task_name == 'make_toast': call_vla()"},
            source_session_id="s1",
            paired_parent_scores=(0.2, 0.2, 0.2),
            paired_candidate_scores=(0.9, 0.9, 0.9),
        )
    )
    assert bad_overfit["ok"] is False
    assert bad_overfit["reason"] == "benchmark_task_id_overfit_forbidden"

    # Valid compiled skill promoted
    ok_promo = vault.propose_and_promote(
        VaultCandidateArtifact(
            artifact_id="skill_grasp_topdown",
            kind="compiled_skill",
            payload={"entry_fn": "topdown_grasp_v1", "steps": ["open", "descend", "close"]},
            source_session_id="s_clean",
            paired_parent_scores=(0.4, 0.5, 0.3, 0.4),
            paired_candidate_scores=(0.9, 0.8, 0.8, 0.9),
        )
    )
    assert ok_promo["ok"] is True

    # Freeze vault & verify zero-LLM compiled skill retrieval
    root = vault.freeze()
    assert len(root) == 64
    assert vault.verify_freeze_integrity()["ok"] is True
    skill = vault.get_compiled_skill("skill_grasp_topdown")
    assert skill is not None and skill["llm_calls"] == 0

    # Post-freeze mutation triggers VAULT_FREEZE_INTEGRITY_VIOLATION
    vault._entries["skill_grasp_topdown"]["payload"]["entry_fn"] = "tampered"
    tamper_check = vault.verify_freeze_integrity()
    assert tamper_check["ok"] is False
    assert tamper_check["reason"] == "VAULT_FREEZE_INTEGRITY_VIOLATION"
    assert vault.get_compiled_skill("skill_grasp_topdown") is None
