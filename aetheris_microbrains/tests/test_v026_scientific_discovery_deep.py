"""v0.26 Deep Epistemic Science Engine tests (runs under `python -O`)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.scientific_discovery_engine import (
    AdaptiveHoldoutGuard,
    AlphaSpendingLedger,
    DimensionVector,
    DimensionalHomogeneityChecker,
    PreregistrationManifest,
    PreregistrationVault,
    ReplicationAndControlVerifier,
    ScientificDiscoveryGovernanceEngine,
    resolve_dimension,
)


def test_si_dimensional_homogeneity_and_additive_terms():
    force = resolve_dimension("N")
    mass = resolve_dimension("kg")
    accel = force.divide(mass)
    assert accel == resolve_dimension("m/s2")
    assert DimensionVector(L=1).power(Fraction(1, 2)).L == Fraction(1, 2)

    ok_eq = DimensionalHomogeneityChecker.verify_equation_homogeneity("N", force)
    assert ok_eq["ok"] is True

    bad_eq = DimensionalHomogeneityChecker.verify_equation_homogeneity("m/s", "m/s2")
    assert bad_eq["ok"] is False
    assert bad_eq["decision"] == "deny"

    assert DimensionalHomogeneityChecker.verify_additive_terms(["J", {"M": 1, "L": 2, "T": -2}])["ok"] is True
    bad_add = DimensionalHomogeneityChecker.verify_additive_terms(["J", "W"])
    assert bad_add["ok"] is False
    assert bad_add["reason"] == "dimensional_additive_mismatch"


def test_alpha_spending_geometric_bonferroni_and_holm():
    ledger = AlphaSpendingLedger(alpha_total="0.05", schedule="geometric_anytime")
    r1 = ledger.spend_and_test("h1", "0.02")
    assert r1["significant"] is True
    assert Decimal(r1["allocated_alpha"]) == Decimal("0.025")

    r2 = ledger.spend_and_test("h2", "0.02")
    assert r2["significant"] is False
    assert Decimal(r2["allocated_alpha"]) == Decimal("0.0125")
    assert Decimal(ledger.alpha_spent) < Decimal("0.05")

    bonf = AlphaSpendingLedger(alpha_total="0.05", schedule="bonferroni", max_tests=2)
    assert bonf.spend_and_test("a", "0.02")["significant"] is True
    assert bonf.spend_and_test("b", "0.02")["significant"] is True
    assert bonf.spend_and_test("c", "0.0001")["reason"] == "alpha_budget_exhausted_or_insignificant"

    holm = AlphaSpendingLedger.evaluate_holm_batch(
        {"h1": "0.005", "h2": "0.02", "h3": "0.06"},
        alpha_total="0.05",
    )
    assert holm["rejected_hypotheses"] == ["h1", "h2"]
    assert holm["retained_hypotheses"] == ["h3"]


def test_preregistration_vault_anti_harking():
    vault = PreregistrationVault()
    manifest = PreregistrationManifest(
        hypothesis_id="h_energy_gain",
        primary_metric="rmse",
        direction="lower",
        null_baseline_id="persistence_v1",
        dataset_split_sha256="a" * 64,
        min_effect_size=Decimal("0.05"),
        covariates=("temp_c", "flow_m3h"),
    )
    hh = vault.register(manifest)

    # Exploratory peek into holdout blocked
    peek = vault.verify_protocol(hypothesis_hash=hh, phase="exploratory", dataset_split="holdout")
    assert peek["ok"] is False
    assert peek["reason"] == "exploratory_access_to_confirmatory_split_forbidden"

    # Matching protocol allowed
    ok = vault.verify_protocol(
        hypothesis_hash=hh,
        phase="confirmatory",
        dataset_split="confirmatory",
        primary_metric="rmse",
        covariates=("flow_m3h", "temp_c"),
        dataset_split_sha256="a" * 64,
    )
    assert ok["ok"] is True

    # Post-hoc metric switch blocked
    sw = vault.verify_protocol(
        hypothesis_hash=hh,
        phase="confirmatory",
        dataset_split="confirmatory",
        primary_metric="mae",
    )
    assert sw["ok"] is False
    assert sw["reason"] == "harking_metric_or_covariate_switch"


def test_adaptive_holdout_guard_and_replication_verifier():
    guard = AdaptiveHoldoutGuard(max_queries=2)
    assert guard.check_and_record(split_id="s1", model_config_digest="cfg1")["ok"] is True
    assert guard.check_and_record(split_id="s1", model_config_digest="cfg1")["ok"] is True
    assert guard.check_and_record(split_id="s1", model_config_digest="cfg1")["ok"] is False

    guard2 = AdaptiveHoldoutGuard(max_queries=5)
    assert guard2.check_and_record(split_id="s1", model_config_digest="cfg1")["ok"] is True
    mut = guard2.check_and_record(split_id="s1", model_config_digest="cfg2")
    assert mut["ok"] is False
    assert guard2.contaminated is True

    good = ReplicationAndControlVerifier.verify_claim_promotion(
        effect_size="0.12",
        min_effect_size="0.05",
        ci95_low="0.04",
        ci95_high="0.20",
        negative_control_triggered=False,
        replications=3,
        seed_effects=("0.10", "0.12", "0.14"),
    )
    assert good["ok"] is True

    bad = ReplicationAndControlVerifier.verify_claim_promotion(
        effect_size="0.12",
        min_effect_size="0.05",
        ci95_low="-0.01",
        ci95_high="0.20",
        negative_control_triggered=True,
        replications=1,
        seed_effects=("0.10", "-0.02"),
    )
    assert bad["ok"] is False
    assert "negative_control_triggered" in bad["reasons"]
    assert "ci95_crosses_zero" in bad["reasons"]
    assert "replication_sign_flip_inconsistency" in bad["reasons"]


def test_sci_discovery_gateway_state_persistence_and_fsm():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0
    manifest = {
        "hypothesis_id": "h_pump",
        "primary_metric": "mae",
        "direction": "lower",
        "null_baseline_id": "mean_baseline",
        "dataset_split_sha256": "c" * 64,
        "min_effect_size": "0.02",
        "covariates": ["flow"],
    }
    hh = PreregistrationManifest(**manifest).digest()

    # Register manifest and check dimensional mismatch is blocked
    bad_dim = gw.evaluate_tool_call(
        "experiment_run",
        {
            "saga_id": "sci-saga-1",
            "saga_registered": True,
            "observed_at_s": now_s,
            "preregister_manifest": manifest,
            "equation_lhs_dim": "J",
            "equation_rhs_dim": "W",
        },
        now_s=now_s,
    )
    assert bad_dim["allowed"] is False
    assert "dimensional_mismatch" in bad_dim["reason"]

    # Direct engine persistence roundtrip
    eng = ScientificDiscoveryGovernanceEngine(alpha_total="0.05")
    eng.prereg_vault.register(manifest)
    assert eng.evaluate_payload({"p_value": "0.02", "hypothesis_id": "h1"}) is None
    exported = eng.export_state()
    eng2 = ScientificDiscoveryGovernanceEngine(alpha_total="0.05")
    eng2.load_state(exported)
    assert eng2.alpha_ledger.tests_run == 1
    assert eng2.prereg_vault.verify_protocol(
        hypothesis_hash=hh,
        phase="confirmatory",
        dataset_split="confirmatory",
        primary_metric="mae",
    )["ok"] is True

    # Exploratory holdout peek denied through gateway (even with isolated_evaluator role)
    peek = gw.evaluate_tool_call(
        "experiment_run",
        {"saga_id": "sci-saga-1", "saga_registered": True, "observed_at_s": now_s, "phase": "exploratory", "dataset_split": "holdout"},
        now_s=now_s,
        trusted_context={"agent_role": "isolated_evaluator"},
    )
    assert peek["allowed"] is False
    assert "exploratory_access_to_confirmatory_split_forbidden" in peek["reason"]


def test_sci_discovery_invalid_inputs_fail_closed():
    gw = DomainEnvelopeGateway()
    res = gw.evaluate_tool_call(
        "experiment_run",
        {"saga_id": "sci-saga-1", "saga_registered": True, "observed_at_s": 1000.0, "equation_lhs_dim": "bogus_unit", "equation_rhs_dim": "m"},
        now_s=1000.0,
    )
    assert res["allowed"] is False
    assert "invalid_equation_dimension" in res["reason"]

    with pytest.raises(ValueError):
        AlphaSpendingLedger(alpha_total="1.5")
