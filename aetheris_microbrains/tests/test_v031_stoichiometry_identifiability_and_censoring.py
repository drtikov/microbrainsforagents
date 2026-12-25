"""Tests for v0.31 Stoichiometry, Thermodynamics, Fisher Identifiability, Compositional Simplex, Survival & CLI/MCP."""

from __future__ import annotations

import json

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.compositional_and_censoring_stats import (
    CensoredSurvivalVerifier,
    CompositionalSimplexAuditor,
    WinnersCurseShrinkageGate,
)
from aetheris_microbrains.core.scientific_artifact_exporter import (
    SCIENCE_MCP_TOOLS,
    invoke_science_mcp_tool,
)
from aetheris_microbrains.core.stoichiometry_and_thermodynamics import (
    StoichiometricBalanceVerifier,
    ThermodynamicCycleVerifier,
    parse_chemical_species,
)
from aetheris_microbrains.core.symbolic_law_identifiability import (
    AsymptoticBoundaryAuditor,
    ParameterIdentifiabilityVerifier,
    ParetoParsimonyGate,
)


def test_stoichiometry_nested_redox_nullspace_and_wegscheider_cycles() -> None:
    assert parse_chemical_species("(NH4)2SO4") == {"N": 2, "H": 8, "S": 1, "O": 4}
    assert parse_chemical_species("CuSO4*5H2O") == {"Cu": 1, "S": 1, "O": 9, "H": 10}
    assert parse_chemical_species("Fe^3+") == {"Fe": 1, "__charge__": 3}
    assert parse_chemical_species("e-") == {"__charge__": -1}

    # Redox half-reaction: Fe^3+ + e- -> Fe^2+
    ok = StoichiometricBalanceVerifier.verify_reaction({"Fe^3+": 1, "e-": 1}, {"Fe^2+": 1})
    assert ok["ok"] is True

    # Mass balanced, charge IMBALANCED -> rejected!
    bad_q = StoichiometricBalanceVerifier.verify_reaction({"Fe^3+": 1}, {"Fe^2+": 1})
    assert bad_q["ok"] is False
    assert bad_q["reason"] == "redox_charge_conservation_violated"

    # Atom imbalance -> rejected!
    bad_a = StoichiometricBalanceVerifier.verify_reaction({"H2": 1, "O2": 1}, {"H2O": 2})
    assert bad_a["ok"] is False
    assert bad_a["reason"] == "stoichiometric_atom_imbalance"

    # Exact Fraction nullspace balancer: Fe2O3 + CO -> Fe + CO2 => 1, 3 -> 2, 3
    bal = StoichiometricBalanceVerifier.balance_nullspace(["Fe2O3", "CO"], ["Fe", "CO2"])
    assert bal["ok"] is True
    assert bal["reactants"] == {"Fe2O3": 1, "CO": 3}
    assert bal["products"] == {"Fe": 2, "CO2": 3}

    # Wegscheider detailed balance loop violation (perpetuum mobile cycle)
    bad_loop = ThermodynamicCycleVerifier.verify_gibbs_and_wegscheider(
        reactions=[
            {"reaction_id": "r1", "delta_g_j_mol": -1000},
            {"reaction_id": "r2", "delta_g_j_mol": -1000},
            {"reaction_id": "r3", "delta_g_j_mol": 500},
        ],
        closed_cycles=[{"r1": 1, "r2": 1, "r3": 1}],
    )
    assert bad_loop["ok"] is False
    assert bad_loop["reason"] == "wegscheider_thermodynamic_cycle_violation"

    # Faraday-Nernst mismatch caught
    bad_n = ThermodynamicCycleVerifier.verify_gibbs_and_wegscheider(
        reactions=[{"reaction_id": "cell", "delta_g_j_mol": -100000, "cell_potential_v": 1.23, "electrons_n": 2}]
    )
    assert bad_n["ok"] is False
    assert bad_n["reason"] == "nernst_faraday_energy_inconsistency"


def test_fisher_identifiability_pareto_parsimony_and_asymptotics() -> None:
    samples = [{"x": float(i)} for i in range(1, 8)]
    # Identifiable power-like linear+offset law: a * x + b
    ok_id = ParameterIdentifiabilityVerifier.verify_identifiability(
        expr="a * x + b",
        parameter_values={"a": 2.0, "b": 1.5},
        sample_inputs=samples,
    )
    assert ok_id["ok"] is True
    assert ok_id["rank"] == 2

    # Unidentifiable collinear product: a * b * x
    bad_id = ParameterIdentifiabilityVerifier.verify_identifiability(
        expr="a * b * x",
        parameter_values={"a": 2.0, "b": 3.0},
        sample_inputs=samples,
    )
    assert bad_id["ok"] is False
    assert bad_id["reason"] == "structurally_unidentifiable_parameters"

    # Pareto dominance blocks overparameterized law with worse AICc/BIC
    par = ParetoParsimonyGate.evaluate_candidates(
        [
            {"law_id": "linear", "rss": 1.0, "n_samples": 30, "k_params": 2, "ast_expr": "a*x + b"},
            {"law_id": "poly5", "rss": 0.99, "n_samples": 30, "k_params": 6, "ast_expr": "a*x**5 + b*x**4 + c*x**3 + d*x**2 + e*x + f"},
        ],
        selected_law_id="poly5",
    )
    assert par["ok"] is False
    assert par["reason"] == "pareto_dominated_overparameterized_law"

    # Asymptotic boundary violation
    asym = AsymptoticBoundaryAuditor.audit_law(
        expr="x**2 - 10",
        non_negative_points=[{"x": 1.0}, {"x": 2.0}],
    )
    assert asym["ok"] is False
    assert asym["reason"] == "physical_asymptotic_boundary_violation"


def test_compositional_simplex_kaplan_meier_winners_curse_mcp_and_cli(capsys) -> None:
    # Raw Pearson correlation on closed simplex blocked
    raw_bad = CompositionalSimplexAuditor.audit_compositional_analysis(
        [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
        transform_applied="none",
        analysis_kind="raw_pearson",
    )
    assert raw_bad["ok"] is False
    assert raw_bad["reason"] == "raw_correlation_on_compositional_simplex_forbidden"

    clr_ok = CompositionalSimplexAuditor.audit_compositional_analysis(
        [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
        transform_applied="clr",
        analysis_kind="correlation",
    )
    assert clr_ok["ok"] is True
    assert abs(sum(clr_ok["clr_sample_0"])) < 1e-6

    # Kaplan-Meier + log-rank + censoring deletion veto
    drop_bad = CensoredSurvivalVerifier.evaluate_kaplan_meier(
        [1, 2, 3], [1, 1, 1], naive_uncensored_only_used=True
    )
    assert drop_bad["ok"] is False
    assert drop_bad["reason"] == "right_censoring_deletion_bias_blocked"

    km = CensoredSurvivalVerifier.evaluate_kaplan_meier(
        [2, 4, 6, 8, 10, 12],
        [1, 0, 1, 1, 0, 1],
        arm_labels=["A", "A", "A", "B", "B", "B"],
    )
    assert km["ok"] is True
    assert km["n_censored"] == 2
    assert "logrank" in km and 0.0 <= km["logrank"]["p_value_two_sided"] <= 1.0

    # Winner's Curse unreplicated top-1 screened from 500 hypotheses blocked
    wc_bad = WinnersCurseShrinkageGate.audit_top_selected_effect(
        observed_top_effect="2.5",
        standard_error="1.0",
        num_candidates_screened=500,
    )
    assert wc_bad["ok"] is False
    assert wc_bad["reason"] == "post_selection_winners_curse_unreplicated"

    # 7 MCP science tools registered & callable
    assert len(SCIENCE_MCP_TOOLS) == 7
    assert invoke_science_mcp_tool(
        "microbrain_sci_verify_stoichiometry",
        {"reactants": {"H2": 2, "O2": 1}, "products": {"H2O": 2}},
    )["ok"] is True
    assert invoke_science_mcp_tool(
        "microbrain_sci_verify_law_identifiability",
        {"expr": "a*x + b", "parameter_values": {"a": 1.0, "b": 2.0}, "sample_inputs": [{"x": 1}, {"x": 2}, {"x": 3}]},
    )["ok"] is True

    # CLI sci-audit stoichiometry subcommand
    rc = cli_main([
        "sci-audit", "stoichiometry",
        "--reactants", json.dumps({"H2": 2, "O2": 1}),
        "--products", json.dumps({"H2O": 2}),
        "--json",
    ])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_compositional_typo_rank_with_dead_col_and_zero_var_logrank() -> None:
    from aetheris_microbrains.core.compositional_and_censoring_stats import (
        CensoredSurvivalVerifier,
        CompositionalSimplexAuditor,
    )
    from aetheris_microbrains.core.symbolic_law_identifiability import (
        ParameterIdentifiabilityVerifier,
    )

    # 1. Compositional transform typo ("clrr") must be denied
    res_typo = CompositionalSimplexAuditor.audit_compositional_analysis(
        [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
        transform_applied="clrr",
    )
    assert res_typo["ok"] is False
    assert res_typo["decision"] == "deny"
    assert res_typo["status"] == "UNSUPPORTED_COMPOSITIONAL_TRANSFORM"

    # 2. (a + b) * x + 0 * c at x = 1, 2, 3 has 1 dead col AND 2 collinear cols -> rank == 1
    res_rank = ParameterIdentifiabilityVerifier.verify_identifiability(
        expr="(a + b) * x + 0 * c",
        parameter_values={"a": 1.0, "b": 2.0, "c": 3.0},
        sample_inputs=[{"x": 1.0}, {"x": 2.0}, {"x": 3.0}],
    )
    assert res_rank["ok"] is False
    assert res_rank["decision"] == "deny"
    assert res_rank["dead_parameters"] == ["c"]
    assert res_rank["rank"] == 1

    # 3. Log-rank with zero events in both arms -> undefined_zero_variance, z=None, p=None
    res_lr = CensoredSurvivalVerifier.evaluate_kaplan_meier(
        times=[1.0, 2.0, 3.0, 4.0],
        events=[0, 0, 0, 0],
        arm_labels=["A", "A", "B", "B"],
    )
    assert res_lr["ok"] is True
    assert res_lr["logrank"]["status"] == "undefined_zero_variance"
    assert res_lr["logrank"]["z_stat"] is None
    assert res_lr["logrank"]["p_value_two_sided"] is None
