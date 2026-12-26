"""Tests for v0.33 Numerical PDE Stability/GCI/Drift, Mass-Action Kinetics, TOST & Weak-IV/Collider."""

from __future__ import annotations

import math

from aetheris_microbrains.core.chemical_kinetics_and_equivalence_stats import (
    EquivalenceAndCausalIdentificationAuditor,
    GAS_CONSTANT_J_PER_MOL_K,
    MassActionKineticsAuditor,
)
from aetheris_microbrains.core.numerical_pde_and_conservation_auditor import (
    DiscretizationStabilityAuditor,
    GridConvergenceGCIAndInvariantAuditor,
)


def test_pde_cfl_von_neumann_and_peclet_firewalls() -> None:
    ok = DiscretizationStabilityAuditor.audit_pde_discretization(
        scheme="explicit_euler",
        dt=0.01,
        grid_spacings=[0.1],
        advection_velocities=[1.0],
        diffusivity=0.01,
        advection_discretization="upwind",
    )
    assert ok["ok"] is True

    cfl_bad = DiscretizationStabilityAuditor.audit_pde_discretization(
        scheme="explicit_euler",
        dt=0.5,
        grid_spacings=[0.1],
        advection_velocities=[1.0],
    )
    assert cfl_bad["ok"] is False and cfl_bad["reason"] == "cfl_advection_instability_artifact"

    vn_bad = DiscretizationStabilityAuditor.audit_pde_discretization(
        scheme="ftcs",
        dt=0.1,
        grid_spacings=[0.1],
        diffusivity=0.1,  # Fo = 0.1 * 0.1 / 0.01 = 1.0 > 0.5
    )
    assert vn_bad["ok"] is False and vn_bad["reason"] == "von_neumann_diffusion_instability_artifact"

    pec_bad = DiscretizationStabilityAuditor.audit_pde_discretization(
        scheme="implicit_bdf",
        dt=0.1,
        grid_spacings=[1.0],
        advection_velocities=[1.0],
        diffusivity=0.1,  # Pe = 10.0 > 2.0
        advection_discretization="central",
    )
    assert pec_bad["ok"] is False and pec_bad["reason"] == "cell_peclet_spurious_oscillation_risk"


def test_roache_gci_convergence_and_symplectic_drift() -> None:
    ok = GridConvergenceGCIAndInvariantAuditor.audit_grid_convergence(
        f_coarse=1.40,
        f_medium=1.10,
        f_fine=1.025,
        refinement_ratio=2.0,
        claimed_effect_delta=0.25,
    )
    assert ok["ok"] is True and abs(ok["observed_order"] - 2.0) < 1e-3

    div = GridConvergenceGCIAndInvariantAuditor.audit_grid_convergence(
        f_coarse=1.0,
        f_medium=1.2,
        f_fine=1.6,
        refinement_ratio=2.0,
    )
    assert div["ok"] is False and div["reason"] == "mesh_refinement_divergent"

    buried = GridConvergenceGCIAndInvariantAuditor.audit_grid_convergence(
        f_coarse=1.40,
        f_medium=1.10,
        f_fine=1.025,
        refinement_ratio=2.0,
        claimed_effect_delta=0.01,
    )
    assert buried["ok"] is False and buried["reason"] == "effect_buried_in_discretization_gci"

    assert GridConvergenceGCIAndInvariantAuditor.audit_invariant_drift(series=[10.0, 10.001, 9.999])["ok"] is True
    drift = GridConvergenceGCIAndInvariantAuditor.audit_invariant_drift(series=[10.0, 10.2, 10.5])
    assert drift["ok"] is False and drift["reason"] == "secular_conservation_drift_violation"


def test_mass_action_kinetics_positivity_haldane_and_stiffness() -> None:
    # Zero-order sink "-1.0 * A" is safe; constant "-1.0" violates positivity at A = 0
    ok = MassActionKineticsAuditor.audit_rate_law(
        species=["A", "B"],
        rate_exprs=["2.0 * A"],
        stoichiometry_matrix=[[-1.0], [1.0]],
        reversible_steps=[
            {
                "kf": math.e,
                "kr": 1.0,
                "delta_g0_j_per_mol": -GAS_CONSTANT_J_PER_MOL_K * 298.15,
            }
        ],
        temperature_k=298.15,
    )
    assert ok["ok"] is True

    neg = MassActionKineticsAuditor.audit_rate_law(
        species=["A"],
        rate_exprs=["1.0"],
        stoichiometry_matrix=[[-1.0]],
    )
    assert neg["ok"] is False and neg["reason"] == "kinetics_negative_concentration_violation"

    hald = MassActionKineticsAuditor.audit_rate_law(
        species=["A", "B"],
        rate_exprs=["A"],
        stoichiometry_matrix=[[-1.0], [1.0]],
        reversible_steps=[{"kf": 100.0, "kr": 1.0, "delta_g0_j_per_mol": 5000.0}],
    )
    assert hald["ok"] is False and hald["reason"] == "kinetic_thermodynamic_haldane_inconsistency"

    stiff = MassActionKineticsAuditor.audit_rate_law(
        species=["A"],
        rate_exprs=["A"],
        stoichiometry_matrix=[[-1.0]],
        stiffness_ratio=1e6,
        integrator="rk4",
    )
    assert stiff["ok"] is False and stiff["reason"] == "stiff_kinetics_explicit_integrator_mismatch"


def test_tost_equivalence_and_weak_iv_collider_guards() -> None:
    # Bare p > alpha without equivalence bounds -> denied
    bare_null = EquivalenceAndCausalIdentificationAuditor.audit_tost_equivalence(
        observed_diff=0.01,
        standard_error=0.2,
        p_value_two_sided=0.96,
        claimed_null_or_equivalence=True,
    )
    assert bare_null["ok"] is False and bare_null["reason"] == "absence_of_evidence_not_equivalence"

    # Underpowered TOST -> denied
    under = EquivalenceAndCausalIdentificationAuditor.audit_tost_equivalence(
        observed_diff=0.02,
        standard_error=0.08,
        margin_low=-0.1,
        margin_high=0.1,
        alpha=0.05,
    )
    assert under["ok"] is False and under["reason"] == "tost_equivalence_not_established"

    # Well-powered TOST -> allowed
    eq_ok = EquivalenceAndCausalIdentificationAuditor.audit_tost_equivalence(
        observed_diff=0.01,
        standard_error=0.02,
        margin_low=-0.1,
        margin_high=0.1,
        alpha=0.05,
    )
    assert eq_ok["ok"] is True

    # Weak IV (F < 10) without AR CI -> denied
    weak_iv = EquivalenceAndCausalIdentificationAuditor.audit_iv_and_collider(first_stage_f=6.2)
    assert weak_iv["ok"] is False and weak_iv["reason"] == "weak_instrument_f_below_stock_yogo_10"

    # Weak IV with AR CI excluding 0 -> allowed
    ar_ok = EquivalenceAndCausalIdentificationAuditor.audit_iv_and_collider(
        first_stage_f=6.2,
        anderson_rubin_ci=(0.2, 0.9),
    )
    assert ar_ok["ok"] is True

    # Berkson collider bias X -> C <- Y
    col = EquivalenceAndCausalIdentificationAuditor.audit_iv_and_collider(
        dag_edges=[("X", "C"), ("Y", "C")],
        treatment="X",
        outcome="Y",
        conditioned_vars=["C"],
    )
    assert col["ok"] is False and col["reason"] == "berkson_collider_bias_induced"

    # Post-treatment conditioning X -> M -> Y
    pt = EquivalenceAndCausalIdentificationAuditor.audit_iv_and_collider(
        dag_edges=[("X", "M"), ("M", "Y")],
        treatment="X",
        outcome="Y",
        conditioned_vars=["M"],
    )
    assert pt["ok"] is False and pt["reason"] == "post_treatment_conditioning_bias"
