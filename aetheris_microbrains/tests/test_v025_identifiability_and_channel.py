"""Tests for v0.25.0 Pillar 1 (Identifiability Cones) & Pillar 3 (Four-Clock Channel Calculus)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from aetheris_microbrains.core.identifiability_gate import (
    ExactInterval,
    ModeSignature,
    ObservabilityConeVerifier,
    ProbeOption,
    standard_confound_modes,
)
from aetheris_microbrains.core.telemetry_channel_calculus import (
    ChannelProvenanceCalculus,
    ChannelSample,
    CycleCoherenceBarrier,
)


def test_identifiability_collision_selects_minimal_discriminating_probe():
    plant_mode = ModeSignature(
        mode_id="bearing_degradation",
        category="plant_fault",
        action="dispatch_repair_crew",
        feature_intervals={"vibration_rms": ("3.0", "5.0"), "flow_drop_pct": ("25", "35")},
        probe_signatures={"ambient_ref": ("20", "22"), "independent_tach": ("1780", "1820")},
    )
    confounds = standard_confound_modes(
        feature_intervals={"vibration_rms": ("2.8", "5.2"), "flow_drop_pct": ("24", "36")},
        action="verify_sensor_or_context",
        probe_overrides={
            "transducer_bias": {"independent_tach": ("1400", "1500")},
            "regime_or_curtailment_shift": {"independent_tach": ("1400", "1500")},
            "unobserved_boundary_flux": {"independent_tach": ("1400", "1500")},
            "acquisition_clock_artifact": {"independent_tach": ("1400", "1500")},
        },
    )
    probes = (
        ProbeOption("expensive_ambient_probe", Decimal("10"), ("ambient_ref",)),
        ProbeOption("cheap_tach_probe", Decimal("2"), ("independent_tach",)),
    )

    res = ObservabilityConeVerifier.evaluate_identifiability(
        {"vibration_rms": "3.8", "flow_drop_pct": "30.0"},
        {"vibration_rms": "0.1", "flow_drop_pct": "1.0"},
        [plant_mode, *confounds],
        probes=probes,
    )
    assert res["identifiable"] is False
    assert res["status"] == "non_identifiable_mode_collision"
    assert res["decision"] == "escalate"
    assert res["minimal_discriminating_probe"] is not None
    assert res["minimal_discriminating_probe"]["probe_id"] == "cheap_tach_probe"
    assert res["minimal_discriminating_probe"]["separated_conflict_pairs"] == 4

    # Adding the discriminating probe resolves identifiability uniquely
    resolved = ObservabilityConeVerifier.evaluate_identifiability(
        {"vibration_rms": "3.8", "flow_drop_pct": "30.0", "independent_tach": "1800"},
        {"vibration_rms": "0.1", "flow_drop_pct": "1.0", "independent_tach": "5"},
        [plant_mode, *confounds],
        probes=probes,
    )
    assert resolved["identifiable"] is True
    assert resolved["decision"] == "allow"
    assert resolved["recommended_action"] == "dispatch_repair_crew"


def test_identifiability_unexplained_observation_escalates():
    mode = ModeSignature(
        mode_id="normal",
        category="plant_fault",
        action="continue",
        feature_intervals={"pressure": ("100", "120")},
    )
    res = ObservabilityConeVerifier.evaluate_identifiability({"pressure": "200"}, {"pressure": "1"}, [mode])
    assert res["identifiable"] is False
    assert res["status"] == "unexplained_observation"
    assert res["decision"] == "escalate"


def test_exact_interval_straddle_prevents_point_estimate_collapse():
    comp = ExactInterval.from_any(("2.28", "3.78"))
    turb = ExactInterval.from_any(("0.79", "2.05"))
    total = comp + turb  # [3.07, 5.83]
    assert total.classify_against_threshold("2.5") == "ABOVE"

    res = ObservabilityConeVerifier.evaluate_interval_thresholds(
        {"compressor_loss": comp, "turbine_loss": turb, "total_loss": ("4.20", "4.67")},
        {"compressor_loss": "2.5", "turbine_loss": "2.5", "total_loss": "4.0"},
    )
    assert res["statuses"]["compressor_loss"] == "STRADDLING"
    assert res["statuses"]["turbine_loss"] == "BELOW"
    assert res["statuses"]["total_loss"] == "ABOVE"
    assert res["decision"] == "defer_collect_evidence"

    # Exact Decimal boundary precision
    edge = ExactInterval.from_any(("33.00", "39.00"))
    assert edge.classify_against_threshold("39.00", inclusive_upper=True) == "BELOW"
    assert edge.classify_against_threshold("39.00", inclusive_upper=False) == "STRADDLING"
    assert ExactInterval.from_any(("39.00000001", "40.0")).classify_against_threshold("39.00") == "ABOVE"


def test_channel_calculus_distinguishes_deadband_dropout_frozen_bus_replay_reconnect():
    now = 1000.0

    # 1. Deadband silence with fresh heartbeat & valid diagnostic -> QUIET_VALID_SUPPRESSION
    quiet = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="brg-1",
                acquisition_ts=850.0,
                gateway_emit_ts=850.1,
                ledger_ingest_ts=850.2,
                heartbeat_ts=995.0,
                diagnostic_status_ts=990.0,
                value=Decimal("2.1"),
                quality="GOOD",
                emission_policy="deadband_change_only",
            )
        ],
        now_ts=now,
        max_age_s=60.0,
        max_heartbeat_age_s=30.0,
    )
    assert quiet["state"] == "QUIET_VALID_SUPPRESSION"
    assert quiet["condition_verified"] is True
    assert quiet["unconditional_clearance_allowed"] is False

    # 2. Fresh heartbeat + stale diagnostic status -> HEARTBEAT_ONLY_STALE_DIAGNOSTIC
    hb_only = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="brg-1",
                acquisition_ts=900.0,
                gateway_emit_ts=900.1,
                ledger_ingest_ts=900.2,
                heartbeat_ts=995.0,
                diagnostic_status_ts=800.0,
                value=Decimal("2.1"),
                quality="GOOD",
                emission_policy="deadband_change_only",
            )
        ],
        now_ts=now,
        max_age_s=60.0,
    )
    assert hb_only["state"] == "HEARTBEAT_ONLY_STALE_DIAGNOSTIC"
    assert hb_only["reachability_confirmed"] is True
    assert hb_only["condition_verified"] is False

    # 3. Shared-parent gateway partition suppresses equipment-fault work orders
    bus = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="slave-7",
                acquisition_ts=995.0,
                gateway_emit_ts=995.1,
                ledger_ingest_ts=995.2,
                gateway_parent_id="gw-mb-01",
                value=Decimal("36.0"),
            )
        ],
        now_ts=now,
        max_age_s=60.0,
        sibling_failures=("slave-8",),
    )
    assert bus["state"] == "SHARED_BUS_PARTITION"
    assert bus["equipment_fault_allowed"] is False

    # 4. Reconnect without refreshed sample
    reconn = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="temp-1",
                acquisition_ts=950.0,
                gateway_emit_ts=950.1,
                ledger_ingest_ts=950.2,
                reconnect_ts=980.0,
                value=Decimal("49.0"),
            )
        ],
        now_ts=now,
        max_age_s=60.0,
    )
    assert reconn["state"] == "RECONNECT_WITHOUT_REFRESH"
    assert reconn["reachability_confirmed"] is True
    assert reconn["condition_verified"] is False

    # 5. Frozen register (unrefreshed writer AND identical advancing polls)
    frozen_writer = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="d80",
                acquisition_ts=998.0,
                gateway_emit_ts=998.1,
                ledger_ingest_ts=998.2,
                value=Decimal("5"),
                writer_refreshed=False,
            )
        ],
        now_ts=now,
        max_age_s=60.0,
    )
    assert frozen_writer["state"] == "STALE_FROZEN_REGISTER"

    frozen_polls = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="lvl",
                acquisition_ts=990.0 + i,
                gateway_emit_ts=990.1 + i,
                ledger_ingest_ts=990.2 + i,
                value=Decimal("42.0"),
            )
            for i in range(4)
        ],
        now_ts=now,
        max_age_s=60.0,
        frozen_scan_window=4,
    )
    assert frozen_polls["state"] == "STALE_FROZEN_REGISTER"

    # 6. Replay provenance / excessive outbox lag
    replay = ChannelProvenanceCalculus.classify_channel(
        [
            ChannelSample(
                channel_id="vib",
                acquisition_ts=800.0,
                gateway_emit_ts=800.1,
                ledger_ingest_ts=995.0,
                value=Decimal("0.27"),
                source_mode="replay",
            )
        ],
        now_ts=now,
        max_age_s=60.0,
    )
    assert replay["state"] == "REPLAY_PROVENANCE_MISMATCH"


def test_cycle_coherence_barrier_rejects_torn_and_null_vectors():
    ok_samples = {
        "T": ChannelSample("T", 100.0, 100.1, 100.2, value=Decimal("60"), cycle_seq_id=42),
        "V": ChannelSample("V", 100.2, 100.3, 100.4, value=Decimal("2.5"), cycle_seq_id=42),
        "I": ChannelSample("I", 100.4, 100.5, 100.6, value=Decimal("12.1"), cycle_seq_id=42),
    }
    assert CycleCoherenceBarrier.verify_tuple(ok_samples, required_channels=("T", "V", "I"), max_skew_s=1.0)["coherent"] is True

    torn = dict(ok_samples)
    torn["I"] = ChannelSample("I", 100.4, 100.5, 100.6, value=Decimal("12.1"), cycle_seq_id=43)
    res_torn = CycleCoherenceBarrier.verify_tuple(torn, required_channels=("T", "V", "I"))
    assert res_torn["coherent"] is False
    assert res_torn["status"] == "TORN_CYCLE_TUPLE"

    null_gap = dict(ok_samples)
    null_gap["V"] = ChannelSample("V", 100.2, 100.3, 100.4, value=None, cycle_seq_id=42)
    res_null = CycleCoherenceBarrier.verify_tuple(null_gap, required_channels=("T", "V", "I"))
    assert res_null["coherent"] is False
    assert "V" in res_null["null_or_bad_channels"]

    with pytest.raises(ValueError):
        ChannelSample("bad", 1.0, 1.0, 1.0, value=True)  # type: ignore[arg-type]
