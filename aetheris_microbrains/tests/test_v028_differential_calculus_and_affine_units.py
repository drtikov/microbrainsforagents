"""Tests for v0.28 Differential PDE/ODE Operator Calculus & Affine Offset-Unit Firewall."""

from __future__ import annotations

from aetheris_microbrains.core.differential_operator_calculus import (
    AFFINE_UNITS,
    DifferentialEquationVerifier,
    parse_typed_unit,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway


def test_affine_units_registered_and_parsed() -> None:
    for unit in ("degC", "celsius", "degF", "barg", "psig"):
        assert unit in AFFINE_UNITS
        td = parse_typed_unit(unit)
        assert td.is_affine is True
        assert td.rank == 0


def test_fick_diffusion_and_fourier_heat_pdes_pass() -> None:
    # dC/dt = D * laplacian(C, x) - k * C
    res = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="pdiff(C, t, 1)",
        rhs_expr="D * laplacian(C, x) - k * C",
        symbol_units={"C": "mol/m^3", "t": "s", "D": "m^2/s", "x": "m", "k": "1/s"},
    )
    assert res["ok"] is True
    assert res["decision"] == "allow"

    # Fourier heat equation: rho * cp * pdiff(T_c, t, 1) = k_th * laplacian(T_c, x)
    # Derivative strips affine degC -> K cleanly!
    heat = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="rho * cp * pdiff(T_c, t, 1)",
        rhs_expr="k_th * laplacian(T_c, x)",
        symbol_units={
            "rho": "kg/m^3",
            "cp": "J/(kg*K)",
            "T_c": "degC",
            "t": "s",
            "k_th": "W/(m*K)",
            "x": "m",
        },
    )
    assert heat["ok"] is True


def test_vector_calculus_rank_and_divergence_firewalls() -> None:
    # Continuity PDE in vector calculus form: pdiff(rho, t, 1) = -div(J, x)
    cont = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="pdiff(rho, t, 1)",
        rhs_expr="-div(J, x)",
        symbol_units={
            "rho": "kg/m^3",
            "t": "s",
            "J": {"unit": "kg/(m^2*s)", "rank": 1},
            "x": "m",
        },
    )
    assert cont["ok"] is True

    # Scalar passed to div() must fail closed
    bad_div = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="pdiff(rho, t, 1)",
        rhs_expr="-div(rho, x)",
        symbol_units={"rho": "kg/m^3", "t": "s", "x": "m"},
    )
    assert bad_div["ok"] is False
    assert bad_div["code"] == "divergence_requires_vector_field"

    # Scalar + vector addition must fail closed with tensor_rank_mismatch
    bad_rank = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="p + grad(p, x)",
        rhs_expr="p",
        symbol_units={"p": "Pa", "x": "m"},
    )
    assert bad_rank["ok"] is False
    assert bad_rank["code"] == "tensor_rank_mismatch"

    # curl(vec) -> rank 1 == rank 1, dot(a, b) -> rank 0
    curl_ok = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="curl(E, x)",
        rhs_expr="-pdiff(B, t, 1)",
        symbol_units={
            "E": {"unit": "V/m", "rank": 1},
            "x": "m",
            "B": {"unit": "T_tesla", "rank": 1},
            "t": "s",
        },
    )
    assert curl_ok["ok"] is True

    dot_ok = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="dot(F, v)",
        rhs_expr="P",
        symbol_units={
            "F": {"unit": "N", "rank": 1},
            "v": {"unit": "m/s", "rank": 1},
            "P": "W",
        },
    )
    assert dot_ok["ok"] is True

    # Integral: integral(I, t) == Q
    integ_ok = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="integral(I_cur, t)",
        rhs_expr="Q",
        symbol_units={"I_cur": "A", "t": "s", "Q": "C"},
    )
    assert integ_ok["ok"] is True


def test_affine_offset_unit_firewall_blocks_raw_celsius_and_gauge_pressure() -> None:
    # Arrhenius with raw degC MUST fail closed
    bad_arr = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="exp(-Ea / (R * T_c))",
        rhs_expr="1",
        symbol_units={"Ea": "J/mol", "R": "J/(mol*K)", "T_c": "degC"},
    )
    assert bad_arr["ok"] is False
    assert bad_arr["code"] == "affine_offset_unit_in_multiplicative_law"

    # Explicit to_kelvin(T_c) passes
    good_arr = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="exp(-Ea / (R * to_kelvin(T_c)))",
        rhs_expr="1",
        symbol_units={"Ea": "J/mol", "R": "J/(mol*K)", "T_c": "degC"},
    )
    assert good_arr["ok"] is True

    # T_out - T_in (degC - degC -> linear K) is allowed in heat equation m * cp * (T_out - T_in)
    dt_ok = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="m_dot * cp * (T_out - T_in)",
        rhs_expr="Q_dot",
        symbol_units={"m_dot": "kg/s", "cp": "J/(kg*K)", "T_out": "degC", "T_in": "degC", "Q_dot": "W"},
    )
    assert dt_ok["ok"] is True

    # T_out + T_in (adding two affine temperatures) MUST be blocked
    bad_add = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="T_out + T_in",
        rhs_expr="T_out",
        symbol_units={"T_out": "degC", "T_in": "degC"},
    )
    assert bad_add["ok"] is False
    assert bad_add["code"] == "affine_offset_unit_addition_forbidden"

    # Gauge pressure barg requires to_abs_pa() in ideal gas law
    bad_p = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="P_g * V",
        rhs_expr="n * R * T",
        symbol_units={"P_g": "barg", "V": "m^3", "n": "mol", "R": "J/(mol*K)", "T": "K"},
    )
    assert bad_p["ok"] is False
    assert bad_p["code"] == "affine_offset_unit_in_multiplicative_law"

    good_p = DifferentialEquationVerifier.verify_differential_equation(
        lhs_expr="to_abs_pa(P_g) * V",
        rhs_expr="n * R * T",
        symbol_units={"P_g": "barg", "V": "m^3", "n": "mol", "R": "J/(mol*K)", "T": "K"},
    )
    assert good_p["ok"] is True


def test_conservation_pde_and_gateway_integration() -> None:
    ok_res = DifferentialEquationVerifier.verify_conservation_pde(
        density_unit="kg/m^3",
        flux_unit={"unit": "kg/(m^2*s)", "rank": 1},
        source_unit="kg/(m^3*s)",
    )
    assert ok_res["ok"] is True

    bad_res = DifferentialEquationVerifier.verify_conservation_pde(
        density_unit="kg/m^3",
        flux_unit={"unit": "kg/(m*s)", "rank": 1},
    )
    assert bad_res["ok"] is False
    assert bad_res["code"] == "conservation_flux_dimension_mismatch"

    gw = DomainEnvelopeGateway()
    out_ok = gw.evaluate_tool_call(
        "hypothesis_check_pde",
        {
            "saga_id": "s-pde-1",
            "saga_registered": True,
            "observed_at_s": 100.0,
            "differential_lhs_expr": "pdiff(C, t, 1)",
            "differential_rhs_expr": "D * laplacian(C, x) - k * C",
            "symbol_units": {"C": "mol/m^3", "t": "s", "D": "m^2/s", "x": "m", "k": "1/s"},
        },
        now_s=100.0,
        domain_override="sci_discovery",
    )
    assert out_ok["allowed"] is True

    out_bad = gw.evaluate_tool_call(
        "hypothesis_check_pde",
        {
            "saga_id": "s-pde-2",
            "saga_registered": True,
            "observed_at_s": 100.0,
            "differential_lhs_expr": "exp(-Ea / (R * T_c))",
            "differential_rhs_expr": "1",
            "symbol_units": {"Ea": "J/mol", "R": "J/(mol*K)", "T_c": "degC"},
        },
        now_s=100.0,
        domain_override="sci_discovery",
    )
    assert out_bad["allowed"] is False
    assert "affine_offset_unit_in_multiplicative_law" in out_bad["reason"]
