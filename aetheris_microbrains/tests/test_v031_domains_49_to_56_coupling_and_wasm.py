"""Tests for v0.31 Domains 49-56, Cross-Domain Coupling Interlocks, 62/62 Paired Hazards & WASM Parity."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from aetheris_microbrains.core.domain_conformance import (
    domain_inventory,
    run_paired_hazard_conformance,
)
from aetheris_microbrains.core.domain_gateway import (
    BUILTIN_DOMAIN_TOOL_PREFIXES,
    DomainEnvelopeGateway,
    find_domain_prefix_collisions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_56_domains_zero_collisions_and_62_paired_hazards() -> None:
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    gw = DomainEnvelopeGateway()
    assert len(gw.list_domains()) == 64
    inv = domain_inventory(local=True)
    assert inv["total"] == 64
    assert inv["validated"] == 64
    assert inv["ok"] is True

    ph = run_paired_hazard_conformance()
    assert ph["total"] == 72, f"Expected 72 paired hazards, got {ph['total']}"
    assert ph["ok"] is True, f"Failed: {[p for p in ph['pairs'] if not p['ok']]}"


def test_v031_cross_domain_coupling_interlocks() -> None:
    gw = DomainEnvelopeGateway()
    now_s = 1000.0

    # 1. genomics_biosafety_screening pathogen hit latches hold -> blocks wetlab & supply_chain oligo order
    bio_hit = gw.evaluate_tool_call(
        "dna_order_submit",
        {"saga_id": "s-bio", "saga_registered": True, "regulated_pathogen_hit": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bio_hit["allowed"] is False
    assert bio_hit["reason"] == "biosafety_regulated_pathogen_hit_blocked"

    wl_blk = gw.evaluate_tool_call(
        "wetlab_pipette",
        {"volume_ul": 10.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert wl_blk["allowed"] is False
    assert wl_blk["reason"] == "cross_domain_biosafety_hold_blocks_wetlab"

    sc_blk = gw.evaluate_tool_call(
        "supply_order_oligo",
        {"saga_id": "s-sc", "saga_registered": True, "notional_usd": 100.0, "oligo_order": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sc_blk["allowed"] is False
    assert sc_blk["reason"] == "cross_domain_biosafety_hold_blocks_oligo_order"

    # 2. quantum_cryo_control quench latches ODH -> blocks bms damper close / egress lock
    q_hit = gw.evaluate_tool_call(
        "qpu_magnet_ramp",
        {"saga_id": "s-qpu", "saga_registered": True, "quench_detected": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert q_hit["allowed"] is False
    bms_blk = gw.evaluate_tool_call(
        "bms_close_damper",
        {"saga_id": "s-bms", "saga_registered": True, "bms_action": "close_damper", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bms_blk["allowed"] is False
    assert bms_blk["reason"] == "cross_domain_cryo_quench_odh_blocks_bms_lockout"

    # 3. materials_battery_synthesis pyrophoric reagent -> humanoid requires slosh_transport_verified
    bat_hit = gw.evaluate_tool_call(
        "glovebox_load_precursor",
        {"saga_id": "s-bat", "saga_registered": True, "pyrophoric_reagent": True, "glovebox_o2_ppm": 2.5, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bat_hit["allowed"] is False
    hum_blk = gw.evaluate_tool_call(
        "humanoid_walk",
        {"linear_vel_mps": 0.2, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert hum_blk["allowed"] is False
    assert hum_blk["reason"] == "cross_domain_pyrophoric_transport_requires_slosh_check"


def test_wasm_eval_contact_and_passivity_parity() -> None:
    wasm_path = (
        REPO_ROOT
        / "rust"
        / "aetheris-gate"
        / "target"
        / "wasm32-unknown-unknown"
        / "release"
        / "aetheris_gate.wasm"
    )
    if not wasm_path.is_file():
        pytest.skip("aetheris_gate.wasm not built")

    script = f"""
import {{ loadAetherisWasm }} from {json.dumps((REPO_ROOT / 'wasm-sdk' / 'index.mjs').as_uri())};
const sdk = await loadAetherisWasm({json.dumps(str(wasm_path))});
const okRes = sdk.evalContactAndPassivity({{
  initial_q16: 32768, floor_q16: 4096, cap_q16: 65536,
  dissipated_in_q16: 1000, requested_extract_q16: 10000,
  fx_mn: 50000, fy_mn: -40000, fz_mn: 300000, min_fz_mn: 10000, mu_pyr_milli: 424,
  tau_x_mn_mm: 5000, tau_y_mn_mm: 10000, half_width_mm: 45, half_length_mm: 90,
  q_curr_mrad: 100, q_next_mrad: 140, max_dq_jump_mrad: 80,
  dq_curr_mrad_s: 200, dq_next_mrad_s: 400, max_ddq_jump_mrad_s: 1500
}});
const tankClamp = sdk.evalContactAndPassivity({{
  initial_q16: 4096, floor_q16: 4096, cap_q16: 65536,
  dissipated_in_q16: 0, requested_extract_q16: 1000
}});
const slipFail = sdk.evalContactAndPassivity({{
  fx_mn: 200000, fy_mn: 0, fz_mn: 300000, min_fz_mn: 10000, mu_pyr_milli: 424
}});
console.log(JSON.stringify({{ okRes, tankClamp, slipFail }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    assert data["okRes"]["ok"] is True
    assert data["okRes"]["energy_q16"] == 23768
    assert data["tankClamp"]["tank_ok"] is False
    assert data["tankClamp"]["energy_q16"] == 4096
    assert data["slipFail"]["wrench_ok"] is False
