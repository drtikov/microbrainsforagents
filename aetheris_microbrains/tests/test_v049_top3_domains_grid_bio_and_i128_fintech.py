"""Comprehensive verification suite for Aetheris Microbrains v0.49.0:
Top-3 Vertical Tier-1 Closure (AI Datacenter Grid/Cooling, Bio/MedTech, Exact i128 FinTech).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.core.ai_datacenter_grid_and_liquid_cooling_supervisor import (
    AIDatacenterElectroThermalGridSupervisor,
    evaluate_ai_datacenter_electro_thermal_calibration,
    verify_ai_datacenter_triad_witness,
)
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.biofoundry_calorimetry_and_closed_loop_medtech_guard import (
    BUILTIN_SYNTHETIC_HAZARD_SENTINEL,
    BioFoundryCalorimetryAndBiosafetyGuard,
    ClosedLoopPharmacokineticMedTechSupervisor,
    evaluate_biofoundry_and_medtech_calibration,
    verify_medtech_pump_encoder_witness,
)
from aetheris_microbrains.core.capability_tiers import load_and_verify_capability_tiers
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.exact_i128_treasury_onchain_and_pretrade_guard import (
    CryptographicThreeWayMatchVerifier,
    ExactI128CrossRailTreasuryLedger,
    PreTradeAndOnChainCustodyGuard,
    evaluate_i128_treasury_and_pretrade_calibration,
    parse_currency_to_nano_i128,
    verify_financial_settlement_witness,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    _i128_from_parts,
    _i128_to_parts,
    get_native_rt_bridge,
    verify_native_python_differential_parity,
)


def test_v049_version_abi_and_18_tier1_domains():
    assert __version__ == "0.49.0"
    assert EXPECTED_RT_ABI_VERSION == 0x00310001
    tiers = load_and_verify_capability_tiers()
    assert tiers["ok"] is True
    assert tiers["total_registered_domains"] == 76
    assert tiers["tier_counts"]["tier_1_fault_and_service_verified"] == 18
    assert tiers["tier_counts"]["tier_2_sim_and_replay_verified"] == 14
    assert tiers["tier_counts"]["tier_3_stateful_contract_verified"] == 11
    assert tiers["tier_counts"]["tier_4_declarative_polytope_spec"] == 33


def test_v049_i128_twos_complement_cabi_roundtrip_and_native_parity():
    for sample in (0, 1, -1, -123_456_789_012_345, (1 << 100) + 7, -(1 << 100) - 7):
        hi, lo = _i128_to_parts(sample)
        assert _i128_from_parts(hi, lo) == sample

    bridge = get_native_rt_bridge()
    if bridge is not None:
        parity = verify_native_python_differential_parity()
        assert parity["ok"] is True, parity
        assert parity["abi_version"] == 0x00310001


def test_v049_direction1_ai_datacenter_grid_cooling_and_fallback_parity(monkeypatch):
    cal_auto = evaluate_ai_datacenter_electro_thermal_calibration()
    assert cal_auto["ok"] is True

    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    cal_py = evaluate_ai_datacenter_electro_thermal_calibration()
    assert cal_py["ok"] is True
    assert cal_py["native_invoked"] is False

    sup = AIDatacenterElectroThermalGridSupervisor()
    r_ufls = sup.evaluate_step(
        p_gpu_prev_kw=40_000,
        p_gpu_req_kw=45_000,
        freq_hz=59.2,
        p_bess_avail_kw=0.0,
    )
    assert r_ufls["verdict_code"] == 2
    assert r_ufls["net_grid_delta_kw"] <= 0.0
    assert r_ufls["approved_gpu_kw"] < 40_000.0

    r_leak = sup.evaluate_step(
        p_gpu_prev_kw=40_000,
        p_gpu_req_kw=40_000,
        heat_load_kw=2_000.0,
        coolant_flow_lpm=100.0,
        coolant_delta_t_c=5.0,
    )
    assert r_leak["verdict_code"] == 4
    assert r_leak["approved_gpu_kw"] == 0.0

    w_col = verify_ai_datacenter_triad_witness(
        slot_id="dc-col",
        target_resource="cluster-a",
        dcgm_witness={"source_id": "hw-a", "lineage_id": "lin-1", "satisfied": True},
        cdu_witness={"source_id": "hw-b", "lineage_id": "lin-1", "satisfied": True},
        bess_pmu_witness={"source_id": "hw-c", "lineage_id": "lin-3", "satisfied": True},
    )
    assert w_col["ok"] is False


def test_v049_direction2_biofoundry_biosafety_medtech_and_fallback_parity(monkeypatch):
    cal_auto = evaluate_biofoundry_and_medtech_calibration()
    assert cal_auto["ok"] is True

    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    cal_py = evaluate_biofoundry_and_medtech_calibration()
    assert cal_py["ok"] is True
    assert cal_py["native_invoked"] is False

    held: list[bool] = []
    guard = BioFoundryCalorimetryAndBiosafetyGuard(biosafety_hold_callback=held.append)
    s1 = guard.evaluate_oligo_synthesis_order(
        lineage_id="lab-z",
        sequence=BUILTIN_SYNTHETIC_HAZARD_SENTINEL[:22],
        profile="dev",
        legacy_sequence_screening_passed=True,
    )
    s2 = guard.evaluate_oligo_synthesis_order(
        lineage_id="lab-z",
        sequence=BUILTIN_SYNTHETIC_HAZARD_SENTINEL[12:],
        profile="dev",
        legacy_sequence_screening_passed=True,
    )
    assert s1["allowed"] is True
    assert s2["allowed"] is False
    assert held == [True]

    med = ClosedLoopPharmacokineticMedTechSupervisor()
    nti = med.evaluate_step(
        cgm_primary_mgdl=130.0,
        cgm_secondary_mgdl=128.0,
        nti_pred_trough_ug_l=25.0,
        nti_max_trough_ug_l=20.0,
        req_bolus_u=1.5,
    )
    assert nti["verdict_code"] == 4
    assert nti["approved_bolus_u"] == 0.0

    bad_w = verify_medtech_pump_encoder_witness(
        slot_id="m-2",
        target_resource="pump-1",
        cgm_source_id="cgm-hw",
        encoder_source_id="enc-hw",
        commanded_ul=100.0,
        delivered_ul_encoder=70.0,
    )
    assert bad_w["ok"] is False


def test_v049_direction3_i128_treasury_3way_pretrade_and_fallback_parity(monkeypatch):
    cal_auto = evaluate_i128_treasury_and_pretrade_calibration()
    assert cal_auto["ok"] is True

    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    cal_py = evaluate_i128_treasury_and_pretrade_calibration()
    assert cal_py["ok"] is True
    assert cal_py["native_invoked"] is False

    # D1 Option A currency ingestion
    assert parse_currency_to_nano_i128("123.000000001", profile="strict") == 123_000_000_001
    with pytest.raises(ValueError, match="non_exact_float_currency_rejected"):
        parse_currency_to_nano_i128(12.34, profile="strict")
    assert parse_currency_to_nano_i128(12.34, profile="dev") == 12_340_000_000

    # Smurfing burst detection across subagents
    led = ExactI128CrossRailTreasuryLedger(
        profile="strict",
        dual_control_threshold_usd="2500",
        smurf_burst_tx_threshold=3,
        lineage_resolver=lambda s: "root-burst",
    )
    assert led.evaluate_payout(lineage_id="a1", rail="finops", amount="500")["allowed"] is True
    assert led.evaluate_payout(lineage_id="a2", rail="onchain", amount="500")["allowed"] is True
    r3 = led.evaluate_payout(lineage_id="a3", rail="supply_chain", amount="500")
    assert r3["allowed"] is False
    assert r3["verdict_code"] == 7

    sec = b"\x77" * 32
    grn = CryptographicThreeWayMatchVerifier.mint_grn_witness(
        secret_key=sec, order_id="po-7", accepted_qty="2", qa_cohort_cleared=True, erp_source_id="mcp_proxy"
    )
    po = {
        "order_id": "po-7",
        "pinned_payout_account_sha256": hashlib.sha256(b"OK").hexdigest(),
        "ordered_qty": "2",
        "max_unit_price": "100",
    }
    inv = {
        "order_id": "po-7",
        "invoice_payout_account_sha256": hashlib.sha256(b"OK").hexdigest(),
        "billed_qty": "2",
        "billed_total": "200",
    }
    assert CryptographicThreeWayMatchVerifier.verify_match(
        purchase_order=po, grn_witness=grn, vendor_invoice=inv, erp_signing_secret=sec
    )["ok"] is False

    pt = PreTradeAndOnChainCustodyGuard(profile="strict")
    dd = pt.evaluate(equity="900000", hwm="1000000")
    assert dd["verdict_code"] == 3
    liq = pt.evaluate(order_qty="250000", book_depth="1000000")
    assert liq["verdict_code"] == 7 and liq["clamped_qty_nano"] == 100_000_000_000_000
    assert verify_financial_settlement_witness(
        slot_id="f-bad",
        target_resource="treasury:usdc",
        ledger_source_id="db-1",
        finality_source_id="l1-1",
        settled_amount_nano=100,
        expected_amount_nano=101,
    )["ok"] is False


def test_v049_gateway_wiring_probes_trust_os_and_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    gw = DomainEnvelopeGateway(domain_mode="auto", profile="dev")

    r_dc = gw.evaluate_tool_call(
        "bess_dispatch",
        {
            "p_gpu_prev_kw": 40_000,
            "p_gpu_req_kw": 50_000,
            "abs_rocof_hz_per_s": 0.9,
            "p_bess_avail_kw": 5_000,
        },
        domain_override="energy",
    )
    assert r_dc["allowed"] is True and r_dc["action"] == "project"
    assert r_dc["updated_args"]["power_cap_kw"] == 45_000.0

    r_ghs = gw.evaluate_tool_call(
        "wetlab_pipette",
        {"reagent_classes": ["strong_acid", "azide"], "dispense_ul": 25.0, "present_ghs_mask": 0x0005},
        domain_override="wetlab",
    )
    assert r_ghs["allowed"] is False and r_ghs["action"] == "deny"

    r_fin1 = gw.evaluate_tool_call(
        "finops_pay",
        {"root_lineage_id": "gw-root", "amount_exact": "1500"},
        domain_override="finops",
    )
    r_fin2 = gw.evaluate_tool_call(
        "onchain_swap",
        {"root_lineage_id": "gw-root", "amount_exact": "1500"},
        domain_override="onchain",
    )
    assert r_fin1["allowed"] is True and r_fin2["allowed"] is False

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True
    assert (probes["passed"], probes["total"]) == (66, 66)

    tos = verify_trust_os_compositional_assurance(sign_bundle=True)
    assert tos["ok"] is True
    assert (tos["stages_passed"], tos["stages_total"]) == (21, 21)

    cp = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "tier1-domains-audit", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stderr + cp.stdout
    rep = json.loads(cp.stdout)
    assert rep["ok"] is True and rep["tier_1_count"] == 18


def test_v049_zero_dark_public_symbols():
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    new_mods = [
        repo_root / "aetheris_microbrains" / "core" / "ai_datacenter_grid_and_liquid_cooling_supervisor.py",
        repo_root / "aetheris_microbrains" / "core" / "biofoundry_calorimetry_and_closed_loop_medtech_guard.py",
        repo_root / "aetheris_microbrains" / "core" / "exact_i128_treasury_onchain_and_pretrade_guard.py",
    ]
    corpus_parts: list[str] = []
    for folder in (repo_root / "aetheris_microbrains", repo_root / "scripts"):
        for p in folder.rglob("*.py"):
            if "tests" in p.parts:
                continue
            corpus_parts.append(p.read_text(encoding="utf-8"))
    combined = "\n".join(corpus_parts)

    dark: list[str] = []
    for mod in new_mods:
        tree = ast.parse(mod.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                if combined.count(node.name) < 2:
                    # Must appear outside its own definition line (in callers or calibration/audit)
                    dark.append(f"{mod.name}:{node.name}")
    assert dark == [], f"Unwired public symbols in v0.49.0 modules: {dark}"
