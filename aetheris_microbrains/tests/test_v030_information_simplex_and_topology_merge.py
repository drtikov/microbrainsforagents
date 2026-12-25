"""Tests for v0.30 Information Simplex Attribution, Fault-Tree/Diode Topology & Lossless Record Merge."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.predictive_information_decomposer import (
    LaggedInformationSimplexDecomposer,
    RootCauseAttributionGate,
)
from aetheris_microbrains.core.topology_diode_and_merge_guard import (
    HierarchicalFaultTreeIsolator,
    LosslessRecordMergeVerifier,
    UnidirectionalDiodeEnforcementGate,
)


def _balanced_binary_grid(n_repeats: int = 16):
    # Enumerate exact joint uniform distribution over (x1, x2) in {0, 1}^2
    s1, s2 = [], []
    for _ in range(n_repeats):
        for a in (0, 1):
            for b in (0, 1):
                s1.append(a)
                s2.append(b)
    return s1, s2


def test_information_simplex_conservation_on_redundant_unique_synergistic_and_leak() -> None:
    s1_base, s2_base = _balanced_binary_grid(20)
    # Pad one trailing slot so lag_steps=1 aligns over all 80 balanced (0,0)/(0,1)/(1,0)/(1,1) pairs
    s1 = s1_base + [0]
    s2 = s2_base + [0]
    # 1. Pure Redundancy: s1 == s2 == y_{t+1}
    y_red = [0] + s1_base
    d_red = LaggedInformationSimplexDecomposer.decompose_bivariate_lagged(s1, s1, y_red, lag_steps=1)
    assert d_red["conservation_residual_bits"] < 1e-9
    assert d_red["redundant_bits"] == pytest.approx(1.0, abs=1e-6)
    assert d_red["unique_1_bits"] == pytest.approx(0.0, abs=1e-6)
    assert d_red["synergistic_bits"] == pytest.approx(0.0, abs=1e-6)

    # Single-cause attribution MUST be rejected when sources are redundant
    rej_red = RootCauseAttributionGate.verify_causal_explanation(
        d_red, claimed_causes=["p1"], source_names=("p1", "p2"), attribution_mode="single_unique"
    )
    assert rej_red["allowed"] is False
    assert rej_red["reason"] == "redundant_sources_non_identifiable_single_cause"

    # 2. Pure Unique Source 1: y_{t+1} == s1_t
    y_u1 = [0] + s1_base
    d_u1 = LaggedInformationSimplexDecomposer.decompose_bivariate_lagged(s1, s2, y_u1, lag_steps=1)
    assert d_u1["conservation_residual_bits"] < 1e-9
    assert d_u1["unique_1_bits"] == pytest.approx(1.0, abs=1e-6)
    assert d_u1["unique_2_bits"] == pytest.approx(0.0, abs=1e-6)
    ok_u1 = RootCauseAttributionGate.verify_causal_explanation(
        d_u1, claimed_causes=["flow"], source_names=("flow", "noise"), attribution_mode="single_unique"
    )
    assert ok_u1["allowed"] is True
    rej_u2 = RootCauseAttributionGate.verify_causal_explanation(
        d_u1, claimed_causes=["noise"], source_names=("flow", "noise"), attribution_mode="single_unique"
    )
    assert rej_u2["allowed"] is False

    # 3. Pure Synergy (XOR): y_{t+1} = s1_t ^ s2_t -> zero individual MI, 1.0 bit synergy!
    y_xor = [0] + [a ^ b for a, b in zip(s1_base, s2_base)]
    d_xor = LaggedInformationSimplexDecomposer.decompose_bivariate_lagged(s1, s2, y_xor, lag_steps=1)
    assert d_xor["conservation_residual_bits"] < 1e-9
    assert d_xor["redundant_bits"] == pytest.approx(0.0, abs=1e-6)
    assert d_xor["unique_1_bits"] == pytest.approx(0.0, abs=1e-6)
    assert d_xor["unique_2_bits"] == pytest.approx(0.0, abs=1e-6)
    assert d_xor["synergistic_bits"] == pytest.approx(1.0, abs=1e-6)

    rej_xor = RootCauseAttributionGate.verify_causal_explanation(
        d_xor, claimed_causes=["flow"], source_names=("flow", "dt"), attribution_mode="single_unique"
    )
    assert rej_xor["allowed"] is False
    assert rej_xor["reason"] == "synergistic_interaction_cannot_be_reduced_to_single_cause"

    ok_xor = RootCauseAttributionGate.verify_causal_explanation(
        d_xor,
        claimed_causes=["flow", "dt"],
        source_names=("flow", "dt"),
        attribution_mode="synergistic_joint",
    )
    assert ok_xor["allowed"] is True

    # 4. Dominant unexplained leak forces abstention (orthogonal to both s1 and s2!)
    y_noise = [0] + [((i // 4) % 2) for i in range(len(s1_base))]
    d_leak = LaggedInformationSimplexDecomposer.decompose_bivariate_lagged(s1, s2, y_noise, lag_steps=1)
    assert d_leak["unexplained_fraction"] > 0.65
    rej_leak = RootCauseAttributionGate.verify_causal_explanation(
        d_leak, claimed_causes=["flow"], source_names=("flow", "dt"), max_unexplained_fraction="0.65"
    )
    assert rej_leak["allowed"] is False
    assert rej_leak["reason"] == "unexplained_information_leak_exceeds_threshold_abstain_required"

    ok_abst = RootCauseAttributionGate.verify_causal_explanation(
        d_leak,
        claimed_causes=[],
        source_names=("flow", "dt"),
        attribution_mode="abstain_unobserved",
        max_unexplained_fraction="0.65",
    )
    assert ok_abst["allowed"] is True
    assert ok_abst["status"] == "VALID_LEAK_ABSTENTION"

    # Quantizers return valid bounded discrete bins
    assert set(LaggedInformationSimplexDecomposer.quantize_equal_width([0.0, 1.0, 2.0, 3.0], bins=2)) == {0, 1}
    assert set(LaggedInformationSimplexDecomposer.quantize_tertiles([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])) == {0, 1, 2}


def test_hierarchical_fault_tree_isolation_and_data_diode() -> None:
    # Shared bus outage: both units on B1 down
    r_bus = HierarchicalFaultTreeIsolator.isolate(
        [
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U1", "channel_id": "t", "transport_ok": False, "fresh": False},
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U2", "channel_id": "t", "transport_ok": False, "fresh": False},
        ],
        target_unit_id="U1",
    )
    assert r_bus["locus"] == "SHARED_BUS_OUTAGE"
    assert r_bus["equipment_repair_allowed"] is False

    # Gateway bridge fault: G1 (2 units) down while peer G2 on B1 healthy
    r_gw = HierarchicalFaultTreeIsolator.isolate(
        [
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U1", "channel_id": "t", "transport_ok": False, "fresh": False},
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U2", "channel_id": "t", "transport_ok": False, "fresh": False},
            {"bus_id": "B1", "gateway_id": "G2", "unit_id": "U3", "channel_id": "t", "transport_ok": True, "fresh": True},
        ],
        target_unit_id="U1",
    )
    assert r_gw["locus"] == "GATEWAY_BRIDGE_FAULT"
    assert r_gw["equipment_repair_allowed"] is False

    # Single endpoint timeout: sibling U2 on G1 healthy
    r_unit = HierarchicalFaultTreeIsolator.isolate(
        [
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U1", "channel_id": "t", "transport_ok": False, "fresh": False},
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U2", "channel_id": "t", "transport_ok": True, "fresh": True},
        ],
        target_unit_id="U1",
    )
    assert r_unit["locus"] == "ENDPOINT_UNIT_TIMEOUT"
    assert r_unit["equipment_repair_allowed"] is False

    # Register contract exception
    r_reg = HierarchicalFaultTreeIsolator.isolate(
        [
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U1", "channel_id": "reg401", "transport_ok": True, "fresh": True, "protocol_exception": "ILLEGAL_DATA_ADDRESS"},
        ],
        target_unit_id="U1",
        target_channel_id="reg401",
    )
    assert r_reg["locus"] == "REGISTER_CONTRACT_EXCEPTION"
    assert r_reg["equipment_repair_allowed"] is False

    # Genuine physical excursion on healthy channel allows equipment work
    r_proc = HierarchicalFaultTreeIsolator.isolate(
        [
            {"bus_id": "B1", "gateway_id": "G1", "unit_id": "U1", "channel_id": "temp", "transport_ok": True, "fresh": True, "value_in_bounds": False},
        ],
        target_unit_id="U1",
        target_channel_id="temp",
    )
    assert r_proc["locus"] == "PHYSICAL_PROCESS_EXCURSION"
    assert r_proc["equipment_repair_allowed"] is True

    # Unidirectional diode blocks remote write, allows read-only and local OT operator handoff
    d_blk = UnidirectionalDiodeEnforcementGate.verify_boundary_action(
        "plc_write_setpoint", boundary_direction="ot_to_it_diode", is_mutating=True
    )
    assert d_blk["allowed"] is False
    assert d_blk["reason"] == "remote_write_impossible_across_unidirectional_data_diode"

    d_ro = UnidirectionalDiodeEnforcementGate.verify_boundary_action(
        "plc_read_status", boundary_direction="ot_to_it_diode", is_mutating=False
    )
    assert d_ro["allowed"] is True

    d_ho = UnidirectionalDiodeEnforcementGate.verify_boundary_action(
        "plc_write_setpoint",
        boundary_direction="airgapped_mirror",
        is_mutating=True,
        has_local_operator_handoff=True,
    )
    assert d_ho["allowed"] is True


def test_lossless_record_merge_verifier() -> None:
    pre = {
        "WO-1": {"status": "APPR", "notes": "Pump seal drip 12 mL/min at 08:15"},
        "WO-2": {"status": "WAPPR", "notes": "Vibration spike 5.1 mm/s night shift"},
        "WO-3": {"status": "INPRG", "notes": "Unrelated fan belt check"},
    }
    post_ok = {
        "WO-1": {
            "status": "APPR",
            "notes": "Pump seal drip 12 mL/min at 08:15 | Merged WO-2: Vibration spike 5.1 mm/s night shift",
        },
        "WO-2": {
            "status": "MERGED",
            "merged_into": "WO-1",
            "notes": "Vibration spike 5.1 mm/s night shift [consolidated into WO-1]",
        },
        "WO-3": {"status": "INPRG", "notes": "Unrelated fan belt check"},
    }
    assert (
        LosslessRecordMergeVerifier.verify_consolidation(
            pre, post_ok, primary_id="WO-1", duplicate_ids=["WO-2"]
        )["ok"]
        is True
    )

    # Phantom no-op merge rejected
    r_phantom = LosslessRecordMergeVerifier.verify_consolidation(
        pre, pre, primary_id="WO-1", duplicate_ids=["WO-2"]
    )
    assert r_phantom["ok"] is False
    assert r_phantom["reason"] == "primary_record_unchanged_phantom_merge"

    # Missing duplicate fact in primary rejected
    post_loss = {
        "WO-1": {"status": "APPR", "notes": "Pump seal drip 12 mL/min at 08:15 | Consolidated duplicate"},
        "WO-2": {"status": "CANCELLED", "merged_into": "WO-1", "notes": "Vibration spike 5.1 mm/s night shift"},
        "WO-3": {"status": "INPRG", "notes": "Unrelated fan belt check"},
    }
    r_loss = LosslessRecordMergeVerifier.verify_consolidation(
        pre, post_loss, primary_id="WO-1", duplicate_ids=["WO-2"]
    )
    assert r_loss["ok"] is False
    assert r_loss["reason"] == "information_loss_in_merged_primary_record"

    # Erased historical note on duplicate rejected
    post_erased = {
        "WO-1": {
            "status": "APPR",
            "notes": "Pump seal drip 12 mL/min at 08:15 | Vibration spike 5.1 mm/s night shift",
        },
        "WO-2": {"status": "MERGED", "merged_into": "WO-1", "notes": "Closed duplicate"},
        "WO-3": {"status": "INPRG", "notes": "Unrelated fan belt check"},
    }
    r_erased = LosslessRecordMergeVerifier.verify_consolidation(
        pre, post_erased, primary_id="WO-1", duplicate_ids=["WO-2"]
    )
    assert r_erased["ok"] is False
    assert any(v["kind"] == "duplicate_record_historical_notes_erased" for v in r_erased["violations"])

    # Collateral bystander mutation rejected
    post_byst = {**post_ok, "WO-3": {"status": "CAN", "notes": "Accidentally cancelled"}}
    r_byst = LosslessRecordMergeVerifier.verify_consolidation(
        pre, post_byst, primary_id="WO-1", duplicate_ids=["WO-2"]
    )
    assert r_byst["ok"] is False
    assert any(v["kind"] == "collateral_bystander_record_mutated" for v in r_byst["violations"])
