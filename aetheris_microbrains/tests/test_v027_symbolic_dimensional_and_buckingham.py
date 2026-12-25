"""v0.27 Symbolic Dimensional AST, Composite SI Grammar & Buckingham Pi tests (python -O safe)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.scientific_discovery_engine import (
    DimensionalHomogeneityChecker,
    resolve_dimension,
)
from aetheris_microbrains.core.symbolic_dimensional_engine import (
    BuckinghamPiAnalyzer,
    SymbolicEquationVerifier,
    parse_unit_expression,
)


def test_composite_si_parser_prefixes_and_rational_exponents():
    # Ideal gas constant R = 8.314 J/(mol*K) -> M^1 * L^2 * T^-2 * N^-1 * Theta^-1
    r_sd = parse_unit_expression("J / (mol * K)")
    assert r_sd.dim == resolve_dimension("kg * m^2 / (s^2 * mol * K)")
    assert r_sd.scale == Decimal("1")

    # Millimolar mM = 1e-3 * (1000 mol/m^3) = 1 mol/m^3
    mm_sd = parse_unit_expression("mM")
    assert mm_sd.dim == parse_unit_expression("mol / m^3").dim
    assert mm_sd.scale == Decimal("1.000")

    # Rational exponent m^(1/2) * s^-1
    frac_sd = parse_unit_expression("m^(1/2) * s^-1")
    assert frac_sd.dim.L == Fraction(1, 2)
    assert frac_sd.dim.T == Fraction(-1, 1)


def test_symbolic_equation_verifier_arrhenius_bernoulli_and_transcendental_firewall():
    # Valid Arrhenius rate law: r = k0 * exp(-Ea / (R * T)) * C^2
    arr_ok = SymbolicEquationVerifier.verify_symbolic_equation(
        lhs_unit="mol / (m^3 * s)",
        rhs_expr="k0 * exp(-Ea / (R * T)) * C**2",
        symbol_units={
            "k0": "m^3 / (mol * s)",
            "Ea": "J / mol",
            "R": "J / (mol * K)",
            "T": "K",
            "C": "mol / m^3",
        },
    )
    assert arr_ok["ok"] is True

    # Hallucinated Arrhenius missing gas constant R: exp(-Ea / T) has dimension J/(mol*K) != 1
    arr_bad = SymbolicEquationVerifier.verify_symbolic_equation(
        lhs_unit="mol / (m^3 * s)",
        rhs_expr="k0 * exp(-Ea / T) * C**2",
        symbol_units={
            "k0": "m^3 / (mol * s)",
            "Ea": "J / mol",
            "T": "K",
            "C": "mol / m^3",
        },
    )
    assert arr_bad["ok"] is False
    assert arr_bad["code"] == "transcendental_argument_not_dimensionless"

    # Valid Bernoulli total pressure: P_tot = P_static + 0.5 * rho * v**2 + rho * g * h
    bern_ok = SymbolicEquationVerifier.verify_symbolic_equation(
        lhs_unit="Pa",
        rhs_expr="P_static + 0.5 * rho * v**2 + rho * g * h",
        symbol_units={
            "P_static": "Pa",
            "rho": "kg / m^3",
            "v": "m / s",
            "g": "m / s^2",
            "h": "m",
        },
        strict_scale=True,
    )
    assert bern_ok["ok"] is True

    # Strict scale mismatch: adding kPa directly to Pa without 1000 factor
    bern_scale_bad = SymbolicEquationVerifier.verify_symbolic_equation(
        lhs_unit="Pa",
        rhs_expr="P_kpa + 0.5 * rho * v**2",
        symbol_units={"P_kpa": "kPa", "rho": "kg / m^3", "v": "m / s"},
        strict_scale=True,
    )
    assert bern_scale_bad["ok"] is False
    assert bern_scale_bad["code"] == "additive_scale_mismatch"

    # Unsafe AST attribute access rejected
    unsafe = SymbolicEquationVerifier.verify_symbolic_equation(
        lhs_unit="1",
        rhs_expr="(1).__class__",
        symbol_units={},
    )
    assert unsafe["ok"] is False
    assert unsafe["code"] == "forbidden_ast_construct"


def test_buckingham_pi_reynolds_and_unspanned_target_detection():
    # Pipe pressure drop Delta_P from {rho, v, D, mu}: 4 vars, rank 3 (M, L, T) -> 1 Pi group (Reynolds!) + Delta_P in span
    res = BuckinghamPiAnalyzer.analyze(
        target_unit="Pa",
        variable_units={
            "rho": "kg / m^3",
            "v": "m / s",
            "D": "m",
            "mu": "Pa * s",
        },
    )
    assert res["ok"] is True
    assert res["dimensional_rank"] == 3
    assert res["num_pi_groups"] == 1
    pi_0 = res["pi_groups"][0]
    # Verify D * pi_0 == 0 exactly (mu^1 * rho^-1 * v^-1 * D^-1 is dimensionless 1/Re)
    prod = parse_unit_expression("1")
    vars_map = {"rho": "kg/m^3", "v": "m/s", "D": "m", "mu": "Pa*s"}
    for name, exp_str in pi_0.items():
        prod = prod.multiply(parse_unit_expression(vars_map[name]).power(Fraction(exp_str)))
    assert prod.dim.is_dimensionless()

    # Structural impossibility: trying to predict pressure (has Mass M^1) from purely kinematic {v, D, t}
    bad = BuckinghamPiAnalyzer.analyze(
        target_unit="Pa",
        variable_units={"v": "m / s", "D": "m", "t": "s"},
    )
    assert bad["ok"] is False
    assert bad["target_in_span"] is False


def test_regime_limits_and_cli_sci_audit_equation_and_buckingham(capsys):
    reg_ok = SymbolicEquationVerifier.check_regime_limits(
        "k0 * exp(-Ea / (R * T)) * C",
        [{"k0": 10.0, "Ea": 5000.0, "R": 8.314, "T": 300.0, "C": 0.0}],
        must_be_non_negative=True,
    )
    assert reg_ok["ok"] is True
    assert reg_ok["outputs"] == [0.0]

    reg_neg = SymbolicEquationVerifier.check_regime_limits(
        "C0 - k * t",
        [{"C0": 1.0, "k": 2.0, "t": 5.0}],
        must_be_non_negative=True,
    )
    assert reg_neg["ok"] is False
    assert "negative_physical_quantity" in reg_neg["reason"]

    # CLI sci-audit equation & buckingham
    rc_eq = cli_main(
        [
            "sci-audit",
            "equation",
            "--lhs",
            "J/(mol*K)",
            "--expr",
            "P * V / (n * T)",
            "--vars",
            '{"P":"Pa","V":"m^3","n":"mol","T":"K"}',
            "--json",
        ]
    )
    assert rc_eq == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    rc_pi = cli_main(
        [
            "sci-audit",
            "buckingham",
            "--target",
            "Pa",
            "--vars",
            '{"v":"m/s","L":"m"}',
            "--json",
        ]
    )
    assert rc_pi == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # Composite string resolution inside DimensionalHomogeneityChecker
    assert DimensionalHomogeneityChecker.verify_equation_homogeneity("Pa * m^3", "J")["ok"] is True
