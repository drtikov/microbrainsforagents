"""Tests for v0.33 Domains 57-64, 4 New CrossDomainCouplingBus Interlocks & 72/72 Paired Hazards."""

from __future__ import annotations

import time

from aetheris_microbrains.core.domain_conformance import run_paired_hazard_conformance
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway


def test_v033_eight_new_domains_and_72_paired_hazards() -> None:
    res = run_paired_hazard_conformance()
    assert res["ok"] is True, [p for p in res["pairs"] if not p["ok"]]
    assert res["total"] == 82
    assert res["passed"] == 82


def test_v033_four_new_cross_domain_coupling_interlocks() -> None:
    now_s = time.time()
    gw = DomainEnvelopeGateway()

    # 1. geothermal_ccs_subsurface red-zone seismicity -> blocks mining blasting & dam spillway
    r_seis = gw.evaluate_tool_call(
        "geotherm_inject",
        {"saga_id": "g1", "saga_registered": True, "local_magnitude_ml": 2.5, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="geothermal_ccs_subsurface",
    )
    assert r_seis["allowed"] is False
    r_blast = gw.evaluate_tool_call(
        "blast_initiate",
        {"saga_id": "m1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="mining_geotech",
    )
    assert r_blast["allowed"] is False
    assert r_blast["reason"] == "subsurface_seismic_red_alert_active"

    # 2. paper_textile_web_converting LEL > 25% -> blocks robot floor dispatch
    gw2 = DomainEnvelopeGateway()
    r_lel = gw2.evaluate_tool_call(
        "solvent_dryer_set",
        {"saga_id": "w1", "saga_registered": True, "oven_lel_pct": 30.0, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="paper_textile_web_converting",
    )
    assert r_lel["allowed"] is False
    r_mob = gw2.evaluate_tool_call(
        "mobility_drive",
        {"saga_id": "r1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="mobility",
    )
    assert r_mob["allowed"] is False
    assert r_mob["reason"] == "industrial_thermal_or_lel_evacuation_latch"

    # 3. offshore_wind_hvdc converter trip -> blocks hydrogen electrolyzer load ramp-up
    gw3 = DomainEnvelopeGateway()
    r_trip = gw3.evaluate_tool_call(
        "hvdc_set",
        {"saga_id": "h1", "saga_registered": True, "hvdc_converter_trip": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="offshore_wind_hvdc",
    )
    assert r_trip["allowed"] is False
    r_h2 = gw3.evaluate_tool_call(
        "electrolyzer_ramp",
        {"saga_id": "e1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="hydrogen_process_refining",
    )
    assert r_h2["allowed"] is False
    assert r_h2["reason"] == "offshore_hvdc_curtailment_active"

    # 4. sci_discovery PDE instability -> blocks autonomous_coding_ci digital-twin release
    gw4 = DomainEnvelopeGateway()
    r_pde = gw4.evaluate_tool_call(
        "hypothesis_pde",
        {
            "saga_id": "s1",
            "saga_registered": True,
            "observed_at_s": now_s,
            "pde_stability_audit": {
                "scheme": "explicit_euler",
                "dt": 0.5,
                "grid_spacings": [0.1],
                "advection_velocities": [1.0],
            },
        },
        now_s=now_s,
        domain_override="sci_discovery",
    )
    assert r_pde["allowed"] is False
    r_ci = gw4.evaluate_tool_call(
        "release_publish_twin",
        {"saga_id": "c1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_coding_ci",
    )
    assert r_ci["allowed"] is False
    assert r_ci["reason"] == "unconverged_pde_twin_promotion_blocked"
