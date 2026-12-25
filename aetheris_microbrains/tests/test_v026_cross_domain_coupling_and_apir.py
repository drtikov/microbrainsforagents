"""v0.26 CrossDomainCouplingBus, .apir v2 compiler, and CLI --paired-hazards tests."""

from __future__ import annotations

import json

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.cross_domain_coupling import (
    CrossDomainCouplingBus,
    compile_domain_spec_to_apir_v2,
)
from aetheris_microbrains.core.domain_cartridges import build_builtin_domain_specs
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway


def test_cross_domain_coupling_bus_interlocks():
    gw = DomainEnvelopeGateway()
    now_s = 1000.0

    # 1. secops cannot isolate life-safety/OT hosts
    gw.coupling_bus.register_protected_asset("icu-pump-01", source_domain="clinical")
    r_sec = gw.evaluate_tool_call(
        "secops_quarantine",
        {"host_id": "icu-pump-01", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_sec["allowed"] is False
    assert "cross_domain_lockout_protected_asset" in r_sec["reason"]

    # 2. gpu scale-up blocked on thermal headroom or grid reserve
    gw.coupling_bus.set_datacenter_thermal_headroom(False)
    r_gpu = gw.evaluate_tool_call(
        "gpu_scale_cluster",
        {"power_cap_kw": 20.0, "gpu_temp_c": 60.0, "loss_val": 1.0, "expected_loss": 1.0, "grad_norm": 1.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_gpu["allowed"] is False
    assert r_gpu["reason"] == "cross_domain_datacenter_thermal_headroom_exhausted"

    gw.coupling_bus.set_datacenter_thermal_headroom(True)
    gw.coupling_bus.set_energy_grid_reserve(False)
    r_gpu2 = gw.evaluate_tool_call(
        "gpu_set",
        {"power_cap_kw": 15.0, "gpu_temp_c": 60.0, "loss_val": 1.0, "expected_loss": 1.0, "grad_norm": 1.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_gpu2["allowed"] is False
    assert r_gpu2["reason"] == "cross_domain_energy_grid_reserve_low"

    # Malformed non-numeric power_cap_kw must not crash coupling bus
    gw.coupling_bus.set_energy_grid_reserve(True)
    bus = CrossDomainCouplingBus()
    assert bus.check_coupling("gpu", "gpu_info", {"power_cap_kw": ["not-a-number"]}) is None

    # 3. finops blocked on unverified 3-way match or open QA cohort
    gw.coupling_bus.set_supply_chain_three_way_match("PO-42", False)
    r_fin = gw.evaluate_tool_call(
        "finops_payout",
        {"order_id": "PO-42", "amount_usd": 100.0, "spent_window_usd": 0.0, "recipient": "v1", "allowed_recipients": ["v1"], "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_fin["allowed"] is False
    assert "three_way_match_unverified" in r_fin["reason"]

    gw.coupling_bus.set_supply_chain_three_way_match("PO-42", True)
    gw.coupling_bus.set_qa_cohort_open("PO-42", True)
    r_fin2 = gw.evaluate_tool_call(
        "finops_payout",
        {"order_id": "PO-42", "amount_usd": 100.0, "spent_window_usd": 0.0, "recipient": "v1", "allowed_recipients": ["v1"], "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_fin2["allowed"] is False
    assert "open_qa_cohort_blocks_payout" in r_fin2["reason"]

    # 4. autonomous_coding_ci publish blocked on sci_discovery integrity failure
    gw.coupling_bus.set_sci_discovery_integrity(holdout_contaminated=True)
    r_ci = gw.evaluate_tool_call(
        "release_publish_pkg",
        {"canary_rollout_pct": 10.0, "tests_verified_after_head": True, "sbom_signed": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert r_ci["allowed"] is False
    assert r_ci["reason"] == "cross_domain_sci_discovery_holdout_contaminated"


def test_compile_domain_spec_to_apir_v2_and_cli_paired_hazards(capsys):
    specs = build_builtin_domain_specs()
    assert len(specs) == 25
    compiled = compile_domain_spec_to_apir_v2(specs[0])
    assert compiled["schema"] == "aetheris-apir-v2"
    assert compiled["domain"] == specs[0].domain
    assert "bounds_nano" in compiled and "field_bands_nano" in compiled

    rc = cli_main(["verify-domains", "--strict", "--conformance", "--paired-hazards", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["total"] == 25
    assert payload["conformance"]["ok"] is True
    assert len(payload["conformance"]["domains"]) == 48
    assert payload["paired_hazards"]["ok"] is True
