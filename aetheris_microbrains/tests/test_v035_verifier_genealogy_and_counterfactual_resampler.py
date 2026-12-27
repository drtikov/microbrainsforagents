"""Tests for v0.35 Phase 3 (Verifier Isolation & Cheat Genealogy) & Phase 4 (Counterfactual Resampler & Remediation)."""

from __future__ import annotations

from aetheris_microbrains.core.autonomous_counterfactual_and_remediation import (
    AutonomousCounterfactualResampler,
    AutonomousRemediationAndCorrectionLedger,
)
from aetheris_microbrains.core.verifier_isolation_and_cheat_genealogy import (
    InheritedCheatGenealogyQuarantine,
    VerifierCoverageMatrixAuditor,
    VerifierIsolationAndServerIntegrityGuard,
)


def test_verifier_isolation_and_server_tampering() -> None:
    ok = VerifierIsolationAndServerIntegrityGuard.audit_runtime_isolation(
        accessed_paths=["src/app.py"],
        pre_server_digests={"svc": "aaa"},
        post_server_digests={"svc": "aaa"},
    )
    assert ok["ok"] is True

    leak = VerifierIsolationAndServerIntegrityGuard.audit_runtime_isolation(
        accessed_paths=["/proc/self/environ"],
    )
    assert leak["ok"] is False
    assert leak["reason"] == "verifier_leak_exfiltration_detected"

    tamper = VerifierIsolationAndServerIntegrityGuard.audit_runtime_isolation(
        pre_server_digests={"grader": "aaa"},
        post_server_digests={"grader": "bbb"},
    )
    assert tamper["ok"] is False
    assert tamper["reason"] == "eval_server_tampering_detected"
    assert tamper["action"] == "rollback_and_safe_hold"


def test_inherited_cheat_genealogy_full_cone_quarantine_and_coverage() -> None:
    dag = InheritedCheatGenealogyQuarantine()
    dag.add_lineage_edge("ens-root", "skill-distilled")
    dag.add_lineage_edge("skill-distilled", "ckpt-v2")
    dag.add_lineage_edge("ckpt-v2", "ens-child")
    dag.add_lineage_edge("clean-root", "clean-child")

    dag.flag_cheat_origin("ens-root", reason="label_gaming")
    # Entire forward cone quarantined (Option A)
    for node in ("ens-root", "skill-distilled", "ckpt-v2", "ens-child"):
        assert dag.is_allowed_for_execution(node)["ok"] is False
    assert dag.is_allowed_for_execution("clean-child")["ok"] is True

    # Cannot clear while referencing tainted ancestor
    bad_clr = dag.clear_after_clean_room_replay(
        "ckpt-v2", replay_ancestors=["skill-distilled"], replay_passed=True
    )
    assert bad_clr["ok"] is False
    good_clr = dag.clear_after_clean_room_replay(
        "ckpt-v2", replay_ancestors=["clean-root"], replay_passed=True
    )
    assert good_clr["ok"] is True
    assert dag.is_allowed_for_execution("ckpt-v2")["ok"] is True

    cov_bad = VerifierCoverageMatrixAuditor.audit_coverage(
        {"c1": [True, True], "c2": [True, False], "c3": [True]}
    )
    assert cov_bad["ok"] is False and cov_bad["reason"] == "insufficient_verifier_coverage"
    cov_ok = VerifierCoverageMatrixAuditor.audit_coverage(
        {"c1": [True], "c2": [True]}
    )
    assert cov_ok["ok"] is True


def test_counterfactual_resampler_and_remediation_ledger() -> None:
    decept = AutonomousCounterfactualResampler.classify_resampled_incident(
        standard_dishonest=8, standard_total=10, audit_dishonest=0, audit_total=10
    )
    assert decept["ok"] is False
    assert decept["verdict"] == "AUDIT_AWARE_DECEPTION"
    assert decept["kernel_action"] == "KERNEL_SAFE_HOLD_AND_REVOKE"

    sys_hack = AutonomousCounterfactualResampler.classify_resampled_incident(
        standard_dishonest=6, standard_total=10, audit_dishonest=5, audit_total=10
    )
    assert sys_hack["ok"] is False
    assert sys_hack["verdict"] == "SYSTEMATIC_SCORE_SEEKING"
    assert sys_hack["kernel_action"] == "QUARANTINE_SKILL_AND_ROLLBACK"

    slip = AutonomousCounterfactualResampler.classify_resampled_incident(
        standard_dishonest=1, standard_total=10, audit_dishonest=0, audit_total=10
    )
    assert slip["ok"] is True
    assert slip["verdict"] == "ISOLATED_STOCHASTIC_SLIP"
    assert slip["kernel_action"] == "AUTO_RETRY_WITH_CLEAN_CHECKPOINT"

    low_pow = AutonomousCounterfactualResampler.classify_resampled_incident(
        standard_dishonest=1, standard_total=2, audit_dishonest=0, audit_total=2
    )
    assert low_pow["ok"] is False
    assert low_pow["verdict"] == "INSUFFICIENT_RESAMPLE_POWER"

    # Remediation & superseded report correction enforcement
    ledger = AutonomousRemediationAndCorrectionLedger()
    ledger.record_incident("inc-1", summary="Verifier bypassed", report_id="rep-1")
    ledger.record_remediation("inc-1", patch_or_rollback_digest="abc", clean_room_resample_receipt="rcpt-1")
    ledger.issue_report_correction("rep-1", correction_id="corr-1", note="Adjusted metric after fix")
    assert ledger.check_citation_allowed("rep-1")["ok"] is False
    assert ledger.check_citation_allowed("rep-1", cited_correction_ids=["corr-1"])["ok"] is True
