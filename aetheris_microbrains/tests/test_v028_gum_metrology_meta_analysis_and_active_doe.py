"""Tests for v0.28 ISO GUM Uncertainty, Random-Effects Meta-Analysis & Active DoE."""

from __future__ import annotations

import math
import time

from aetheris_microbrains.core.active_experimental_design import (
    ConfoundingSensitivityAnalyzer,
    PolytopeSafeActiveDoE,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.metrology_and_meta_analysis import (
    GUMUncertaintyPropagator,
    RandomEffectsMetaAnalyzer,
)


def test_gum_uncertainty_propagation_exact_partials_and_noise_floor() -> None:
    # y = V * I at V=10.0 +- 0.1, I=2.0 +- 0.05 -> y=20.0, u_c = sqrt((2*0.1)^2 + (10*0.05)^2)
    res = GUMUncertaintyPropagator.propagate(
        expr="V * I",
        values={"V": 10.0, "I": 2.0},
        uncertainties={"V": 0.1, "I": 0.05},
        degrees_of_freedom={"V": 10, "I": 20},
        coverage_k=2.0,
        baseline_value=18.0,
    )
    assert res["ok"] is True
    expected_uc = math.sqrt((2.0 * 0.1) ** 2 + (10.0 * 0.05) ** 2)
    assert abs(res["y_hat"] - 20.0) < 1e-12
    assert abs(res["u_combined"] - expected_uc) < 1e-12
    assert abs(res["u_expanded"] - 2.0 * expected_uc) < 1e-12
    assert res["nu_eff"] is not None and res["nu_eff"] > 10.0

    # Claimed delta smaller than expanded uncertainty MUST be blocked
    noise_fail = GUMUncertaintyPropagator.propagate(
        expr="V * I",
        values={"V": 10.0, "I": 2.0},
        uncertainties={"V": 0.1, "I": 0.05},
        coverage_k=2.0,
        baseline_value=19.5,
    )
    assert noise_fail["ok"] is False
    assert "within_instrument_expanded_uncertainty" in noise_fail["reason"]


def test_gum_covariance_and_cauchy_schwarz_check() -> None:
    # Shared reference correlation increases u_c on sum a + b
    uncorr = GUMUncertaintyPropagator.propagate(
        expr="a + b",
        values={"a": 10.0, "b": 10.0},
        uncertainties={"a": 0.5, "b": 0.5},
    )
    corr = GUMUncertaintyPropagator.propagate(
        expr="a + b",
        values={"a": 10.0, "b": 10.0},
        uncertainties={"a": 0.5, "b": 0.5},
        covariances=[("a", "b", 0.2)],
    )
    assert corr["ok"] is True
    assert corr["u_combined"] > uncorr["u_combined"]

    # Violating |cov| <= u_a * u_b fails closed
    bad_cov = GUMUncertaintyPropagator.propagate(
        expr="a + b",
        values={"a": 10.0, "b": 10.0},
        uncertainties={"a": 0.5, "b": 0.5},
        covariances=[("a", "b", 0.9)],
    )
    assert bad_cov["ok"] is False
    assert "cauchy_schwarz_covariance_violation" in bad_cov["reason"]


def test_random_effects_meta_analysis_heterogeneity_and_consistency() -> None:
    consistent = RandomEffectsMetaAnalyzer.analyze_replications(
        [
            {"id": "lab1", "effect": 1.20, "se": 0.15},
            {"id": "lab2", "effect": 1.15, "se": 0.18},
            {"id": "lab3", "effect": 1.25, "se": 0.16},
        ]
    )
    assert consistent["ok"] is True
    assert consistent["i_squared"] < 0.1
    assert consistent["ci_low"] > 0.0

    # High heterogeneity I^2 > 0.75 must escalate when no moderator is registered
    hetero = RandomEffectsMetaAnalyzer.analyze_replications(
        [
            {"id": "lab1", "effect": 0.2, "se": 0.1},
            {"id": "lab2", "effect": 1.5, "se": 0.1},
            {"id": "lab3", "effect": 0.9, "se": 0.1},
        ]
    )
    assert hetero["ok"] is False
    assert hetero["i_squared"] > 0.75
    assert "excessive_replication_heterogeneity_unexplained" in hetero["reason"]


def test_vanderweele_confounding_evalue_and_active_doe() -> None:
    # Fragile RR=1.08 -> E-value ~ 1.37 < 1.5 -> blocked for observational claim
    fragile = ConfoundingSensitivityAnalyzer.compute_vanderweele_evalue(
        risk_ratio=1.08,
        min_required_evalue=1.5,
    )
    assert fragile["ok"] is False
    assert "confounding_evalue_below_threshold" in fragile["reason"]

    # Robust RR=2.0 -> E-value = 2 + sqrt(2) = 3.4142
    robust = ConfoundingSensitivityAnalyzer.compute_vanderweele_evalue(
        risk_ratio=2.0,
        ci_bound_rr=1.4,
        min_required_evalue=1.5,
    )
    assert robust["ok"] is True
    assert abs(robust["evalue"] - (2.0 + math.sqrt(2.0))) < 1e-9

    # Cohen's d conversion supported
    d_res = ConfoundingSensitivityAnalyzer.compute_vanderweele_evalue(cohen_d=0.6, min_required_evalue=1.5)
    assert d_res["ok"] is True and d_res["source"] == "cohen_d"

    # Active DoE duplicate blocker & collinear batch guard
    dup_res = PolytopeSafeActiveDoE.audit_candidate_batch(
        candidates=[{"temp_c": 25.0, "flow_lps": 10.0}],
        prior_trials=[{"temp_c": 25.0, "flow_lps": 10.0}],
    )
    assert dup_res["ok"] is False
    assert "duplicate_experiment_below_resolution" in dup_res["reason"]

    collin_res = PolytopeSafeActiveDoE.audit_candidate_batch(
        candidates=[
            {"x1": 1.0, "x2": 2.0},
            {"x1": 2.0, "x2": 4.0},
            {"x1": 3.0, "x2": 6.0},
        ]
    )
    assert collin_res["ok"] is False
    assert "collinear_experiment_batch_cannot_separate_factors" in collin_res["reason"]

    good_batch = PolytopeSafeActiveDoE.audit_candidate_batch(
        candidates=[
            {"x1": 0.0, "x2": 0.0},
            {"x1": 1.0, "x2": 0.0},
            {"x1": 0.0, "x2": 1.0},
        ]
    )
    assert good_batch["ok"] is True

    # Polytope-safe next-experiment selection through DomainEnvelopeGateway (energy off-gas hazard filtered out)
    gw = DomainEnvelopeGateway()
    now_s = time.time()
    sel = PolytopeSafeActiveDoE.select_safe_next_experiment(
        candidates=[
            {"id": "unsafe_high_offgas", "power_kw": 200.0, "off_gas_ppm": 90.0, "expected_gain": 10.0, "cost": 1.0},
            {"id": "safe_moderate", "power_kw": 120.0, "off_gas_ppm": 5.0, "expected_gain": 2.0, "cost": 1.0},
        ],
        gateway=gw,
        domain="energy",
        tool_name="bess_dispatch",
        prior_trials=[{"power_kw": 0.0, "off_gas_ppm": 0.0}],
        base_args={"chiller_kw": 40.0, "soc": 0.5, "temp_c": 25.0, "observed_at_s": now_s},
        param_keys=["power_kw", "off_gas_ppm"],
    )
    assert sel["ok"] is True
    assert sel["selected"]["id"] == "safe_moderate"
    assert len(sel["rejected"]) == 1


def test_gum_kink_tie_and_full_covariance_psd_rejection() -> None:
    from aetheris_microbrains.core.metrology_and_meta_analysis import GUMUncertaintyPropagator

    # 1. Non-differentiable kink at x == y: min(x, y) and min(y, x) must both deny symmetrically
    for expr in ("min(x, y)", "min(y, x)"):
        res_kink = GUMUncertaintyPropagator.propagate(
            expr=expr,
            values={"x": 1.0, "y": 1.0},
            uncertainties={"x": 0.1, "y": 1.0},
            coverage_k=2.0,
        )
        assert res_kink["ok"] is False
        assert res_kink["decision"] == "deny"
        assert "non_differentiable_kink" in res_kink["reason"]

    # 2. Non-PSD covariance matrix: Var(x)=Var(y)=Var(z)=1, cov(x,y)=0, cov(x,z)=cov(y,z)=0.75
    # Even though Var(x + y - z) = 0, Var(2x + 2y - 3z) = -1 < 0 -> must deny
    res_psd = GUMUncertaintyPropagator.propagate(
        expr="x + y - z",
        values={"x": 1.0, "y": 1.0, "z": 1.0},
        uncertainties={"x": 1.0, "y": 1.0, "z": 1.0},
        covariances=[("x", "y", 0.0), ("x", "z", 0.75), ("y", "z", 0.75)],
    )
    assert res_psd["ok"] is False
    assert res_psd["decision"] == "deny"
    assert res_psd["reason"] == "non_psd_covariance_matrix_negative_variance"

    # 3. Zero-pivot Schur remainder must be checked across ALL entries (order-independent):
    # cov(x,y)=cov(x,z)=1, cov(y,z)=0 leaves [[0,-1],[-1,0]] after eliminating x;
    # renaming y -> a must produce the exact same deny.
    res_order_xyz = GUMUncertaintyPropagator.propagate(
        expr="x + y - z",
        values={"x": 1.0, "y": 1.0, "z": 1.0},
        uncertainties={"x": 1.0, "y": 1.0, "z": 1.0},
        covariances=[("x", "y", 1.0), ("x", "z", 1.0), ("y", "z", 0.0)],
    )
    assert res_order_xyz["ok"] is False
    assert res_order_xyz["decision"] == "deny"
    assert res_order_xyz["reason"] == "non_psd_covariance_matrix_negative_variance"

    res_order_xaz = GUMUncertaintyPropagator.propagate(
        expr="x + a - z",
        values={"x": 1.0, "a": 1.0, "z": 1.0},
        uncertainties={"x": 1.0, "a": 1.0, "z": 1.0},
        covariances=[("x", "a", 1.0), ("x", "z", 1.0), ("a", "z", 0.0)],
    )
    assert res_order_xaz["ok"] is False
    assert res_order_xaz["decision"] == "deny"
    assert res_order_xaz["reason"] == "non_psd_covariance_matrix_negative_variance"

    # 4. Positive control: singular but genuinely PSD matrix (perfect correlation) stays allowed
    res_singular_psd = GUMUncertaintyPropagator.propagate(
        expr="x + y",
        values={"x": 1.0, "y": 1.0},
        uncertainties={"x": 1.0, "y": 1.0},
        covariances=[("x", "y", 1.0)],
    )
    assert res_singular_psd["ok"] is True
    assert res_singular_psd["decision"] == "allow"
    assert abs(res_singular_psd["u_combined"] - 2.0) < 1e-9
