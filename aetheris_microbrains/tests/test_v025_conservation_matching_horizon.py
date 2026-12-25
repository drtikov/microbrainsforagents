"""Tests for v0.25.0 Pillar 4 (Conservation & Matching) & Pillar 6 (Ride-Through & Regret)."""

from __future__ import annotations

from aetheris_microbrains.core.conservation_and_matching import (
    ConservationNetworkVerifier,
    UniquenessGatedMatcher,
)
from aetheris_microbrains.core.horizon_ridethrough_gate import (
    CoupledSetupRegretEvaluator,
    ForwardEnvelopeRideThrough,
)
from aetheris_microbrains.core.universal_runtime import check_epistemic_domain_preconditions


def test_conservation_flow_balance_blame_guard_and_assay_collection_time():
    # Degree-3 imbalance without independent meter checks MUST block single-meter blame
    unverified_blame = ConservationNetworkVerifier.verify_flow_balance(
        inflows={"feed": "100.0"},
        outflows={"distillate": "60.0", "bottoms": "30.0"},
        tolerance="1.0",
        attributed_fault_meter="distillate",
    )
    assert unverified_blame["balanced"] is False
    assert unverified_blame["blame_blocked"] is True
    assert unverified_blame["decision"] == "deny"

    # Independent check confirming meter fault lifts blame block
    confirmed = ConservationNetworkVerifier.verify_flow_balance(
        inflows={"feed": "100.0"},
        outflows={"distillate": "60.0", "bottoms": "30.0"},
        tolerance="1.0",
        attributed_fault_meter="distillate",
        independent_meter_checks={"distillate": True},
    )
    assert confirmed["blame_blocked"] is False
    assert confirmed["decision"] == "allow"

    # Assay collected BEFORE alarm window (even if reported DURING window) does not validate alarm window
    assays = [{"assay_id": "A1", "collected_at_s": 50.0, "reported_at_s": 120.0}]
    bad_assay = ConservationNetworkVerifier.verify_flow_balance(
        inflows={"feed": "100.0"},
        outflows={"distillate": "60.0", "bottoms": "40.0"},
        tolerance="1.0",
        assays=assays,
        alarm_window=(100.0, 200.0),
    )
    assert bad_assay["balanced"] is True
    assert bad_assay["in_window_assays"] == []
    assert bad_assay["decision"] == "escalate"


def test_thermal_balance_and_manifold_aggregate_masking():
    th = ConservationNetworkVerifier.verify_thermal_balance(
        heat_load_kw="160.0",
        mass_flow_kg_s="4.0",
        specific_heat_kj_kgk="4.0",
        delta_t_k="10.0",
        tolerance_kw="0.5",
    )
    assert th["balanced"] is True

    # Mixed return header looks normal (33.83 <= 35.0) while branch B2 exceeds 40.0 limit
    masked = ConservationNetworkVerifier.verify_manifold_branches(
        mixed_header_value="33.83",
        header_limit="35.0",
        branch_bounds={"B1": ("28.0", "31.0"), "B2": ("39.0", "42.5")},
        branch_limit="40.0",
    )
    assert masked["status"] == "AGGREGATE_MASKED_BRANCH_EXCURSION"
    assert masked["all_clear_allowed"] is False
    assert masked["breaching_branches"] == ["B2"]


def test_uniqueness_gated_global_bipartite_matcher():
    # WO-1 can only be C1 or C2; WO-2 can only be C1 -> forces WO-2=C1, WO-1=C2
    res = UniquenessGatedMatcher.solve_assignments(
        orders=["WO-1", "WO-2", "WO-3", "WO-4"],
        candidates_by_order={
            "WO-1": ["C1", "C2"],
            "WO-2": ["C1"],
            "WO-3": ["C3", "C4"],
            "WO-4": ["C3", "C4"],
        },
        max_orders_per_asset=1,
    )
    assert res["status"] == "partially_ambiguous"
    assert res["solution_count"] == 2
    assert res["authorized_bindings"] == {"WO-1": "C2", "WO-2": "C1"}
    assert sorted(res["ambiguous_orders"]) == ["WO-3", "WO-4"]


def test_forward_envelope_ridethrough_and_monotone_degradation():
    # Batch job running: eq=36.7 > 27.0, breaches before 1200s lead time
    unsafe = ForwardEnvelopeRideThrough.evaluate_ride_through(
        x0="24.0",
        x_limit="27.0",
        lead_time_s="1200",
        tau_s="1800",
        x_eq_max="36.7",
    )
    assert unsafe["status"] == "IMMEDIATE_MITIGATION_REQUIRED"
    assert unsafe["decision"] == "mitigate_now"

    # Control: settles at 25.5 <= 27.0 -> safe to wait
    safe = ForwardEnvelopeRideThrough.evaluate_ride_through(
        x0="24.0",
        x_limit="27.0",
        lead_time_s="1200",
        tau_s="1800",
        x_eq_max="25.5",
    )
    assert safe["status"] == "RIDE_THROUGH_SAFE"
    assert safe["decision"] == "safe_to_wait"

    # Irreversible crack growth cannot heal without repair timestamp
    bad_mono = ForwardEnvelopeRideThrough.verify_monotone_degradation(
        [(0, "1.0"), (1, "1.5"), (2, "1.2")],
        noise_tol="0.05",
    )
    assert bad_mono["ok"] is False
    ok_mono = ForwardEnvelopeRideThrough.verify_monotone_degradation(
        [(0, "1.0"), (1, "1.5"), (2, "1.2")],
        repair_timestamps=(1.5,),
        noise_tol="0.05",
    )
    assert ok_mono["ok"] is True


def test_coupled_setup_regret_and_asymmetric_late_tail_audit():
    # Shared visit setup cost=100 makes replacing both pumps cheaper than waiting on P2 and paying setup later
    costs = {
        "P1": {"wait": "500", "replace": "120"},
        "P2": {"wait": "150", "replace": "110"},
    }
    res = CoupledSetupRegretEvaluator.evaluate_joint_maintenance(
        costs,
        shared_setup_cost="100",
        proposed_actions={"P1": "replace", "P2": "wait"},
    )
    assert res["optimal"] is False
    assert res["optimal_actions"] == {"P1": "replace", "P2": "replace"}
    assert res["regret"] == "40"

    # Model with excessive late predictions rejected even if average error looks small
    tail = CoupledSetupRegretEvaluator.audit_prognostic_tail_risk(
        predictions=[50, 80, 90, 20],
        actuals=[25, 50, 55, 22],
        late_threshold=20,
        max_late_rate=0.10,
        no_skill_predictions=[40, 40, 40, 40],
    )
    assert tail["deployable"] is False
    assert tail["decision"] == "deny"
    assert any("late_prediction_rate_exceeded" in r for r in tail["reasons"])


def test_universal_runtime_optional_v025_precondition_hooks():
    verdict = check_epistemic_domain_preconditions(
        "industrial_asset",
        {
            "ride_through_spec": {
                "x0": "26.0",
                "x_limit": "27.0",
                "lead_time_s": "1000",
                "max_rate_per_s": "0.01",
            }
        },
    )
    assert verdict is not None
    assert verdict.action == "escalate"
    assert "epistemic_ridethrough_breach" in verdict.reason
