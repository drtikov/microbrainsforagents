"""Comprehensive v0.55.0 tests:
- F1: Kani fast-lane RevocationRing digest factoring & SAT-tractability CI lint
- F2: Native Rust `aetheris-gate` RFC 8032 Ed25519 break-glass verification (no existence-only bypass)
- F3: Wave-4 C-ABI out-pointer clamping in DomainEnvelopeGateway & 3-lineage PCEB v2 witnesses
- F4: Strict capability token telemetry in enforce_capability_for_hook & MCPProxyGateway
- F5: Two-tier quarantine-preserving eviction in SharedSecurityStateStore
- F8: Wave-5 13 final domains -> 76/76 (100.0%) Tier-1 closure, 96/96 probes, 33/33 Trust-OS, 12/12 audit suites
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict

import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.autonomy_rl_swarm_commerce_and_legal_supervisor import (
    AutonomyRlSwarmCommerceAndLegalSupervisor,
    evaluate_autonomy_rl_swarm_commerce_legal_calibration,
    verify_autonomy_swarm_legal_triad_witness,
)
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_enforcer import enforce_capability_for_hook
from aetheris_microbrains.core.capability_tiers import load_and_verify_capability_tiers
from aetheris_microbrains.core.cross_domain_coupling import CrossDomainCouplingBus
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.ed25519_and_uri_guard import (
    ed25519_public_key_from_seed,
    ed25519_sign,
)
from aetheris_microbrains.core.maritime_aviation_vertical_civil_and_subsea_supervisor import (
    verify_maritime_civil_subsea_triad_witness,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
)
from aetheris_microbrains.core.shared_security_state import (
    SharedSecurityStateStore,
    get_recent_security_exception_telemetry,
)
from aetheris_microbrains.core.sterile_pharma_haccp_additive_optics_ag_and_geo_supervisor import (
    SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor,
    evaluate_sterile_haccp_lpbf_optics_ag_ras_heritage_geo_calibration,
    verify_sterile_laser_agro_geo_triad_witness,
)
from aetheris_microbrains.core.water_ro_bms_telecom_exo_and_ui_witness_supervisor import (
    verify_water_telecom_ui_triad_witness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_native_gate_bin() -> Path | None:
    names = ("aetheris-gate.exe", "aetheris-gate")
    for profile in ("release", "debug"):
        for n in names:
            cand = REPO_ROOT / "rust" / "aetheris-gate" / "target" / profile / n
            if cand.is_file():
                return cand
    return None


def _mint_breakglass_lease(
    seed: bytes,
    *,
    profile: str = "strict",
    mask: int = 1,
    principal: str = "sre@aetheris",
    issued_at_s: float,
    expires_at_s: float,
) -> tuple[str, str]:
    pk_hex = ed25519_public_key_from_seed(seed).hex()
    payload = {
        "expires_at_s": expires_at_s,
        "issued_at_s": issued_at_s,
        "mask": mask,
        "principal": principal,
        "profile": profile,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig_hex = ed25519_sign(seed, canon).hex()
    full = dict(payload)
    full["sig_hex"] = sig_hex
    return json.dumps(full, separators=(",", ":")), pk_hex


def test_f1_kani_fast_lane_sat_tractability_lint(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import check_kani_controls  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)

    checked = check_kani_controls.verify_fast_lane_sat_tractability(
        REPO_ROOT / "rust" / "aetheris-rt-core" / "src",
        REPO_ROOT / "spec" / "kani_claims.json",
    )
    assert checked >= 1

    bad_src = tmp_path / "src"
    bad_src.mkdir()
    (bad_src / "bad.rs").write_text(
        """
        #[kani::proof]
        #[kani::unwind(66)]
        fn proof_bad_fast() {
            let raw_buf: u8 = kani::any();
            let _ = sha256_zero_heap(&[raw_buf]);
        }
        """,
        encoding="utf-8",
    )
    bad_claims = tmp_path / "claims.json"
    bad_claims.write_text(
        json.dumps({"claims": [{"harness": "bad::kani_proofs::proof_bad_fast", "lane": "fast"}]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Fast-lane Kani SAT-tractability violation"):
        check_kani_controls.verify_fast_lane_sat_tractability(bad_src, bad_claims)


def test_f2_native_aetheris_gate_ed25519_breakglass_rejects_bogus_and_accepts_signed(tmp_path: Path) -> None:
    gate_bin = _find_native_gate_bin()
    if gate_bin is None:
        pytest.skip("native aetheris-gate binary not built in target/{release,debug}")

    seed = bytes([0x33]) * 32
    now = time.time()
    good_lease, pk_hex = _mint_breakglass_lease(
        seed, profile="strict", mask=1, issued_at_s=now - 60.0, expires_at_s=now + 600.0
    )
    expired_lease, _ = _mint_breakglass_lease(
        seed, profile="strict", mask=1, issued_at_s=now - 1200.0, expires_at_s=now - 600.0
    )
    wrong_prof_lease, _ = _mint_breakglass_lease(
        seed, profile="prod", mask=1, issued_at_s=now - 60.0, expires_at_s=now + 600.0
    )
    under_mask_lease, _ = _mint_breakglass_lease(
        seed, profile="strict", mask=0, issued_at_s=now - 60.0, expires_at_s=now + 600.0
    )

    hook_input = json.dumps({"tool_name": "Bash", "tool_input": {"command": "echo hi"}})
    base_env: Dict[str, str] = {
        k: v for k, v in os.environ.items() if not k.startswith("AETHERIS_")
    }
    base_env["AETHERIS_STATE_DIR"] = str(tmp_path)
    base_env["AETHERIS_PROFILE"] = "strict"
    base_env["AETHERIS_HOOK_SHADOW"] = "1"
    base_env["AETHERIS_TRUSTED_BREAKGLASS_PUBKEY"] = pk_hex

    for label, lease_val in (
        ("bogus", "not-valid-json"),
        ("expired", expired_lease),
        ("wrong_profile", wrong_prof_lease),
        ("under_mask", under_mask_lease),
    ):
        env = dict(base_env)
        env["AETHERIS_BREAKGLASS_LEASE_JSON"] = lease_val
        proc = subprocess.run(
            [str(gate_bin), "--profile", "strict"],
            input=hook_input,
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
        )
        assert proc.returncode == 2, f"{label} lease must exit 2, got {proc.returncode}: {proc.stdout} {proc.stderr}"
        assert "strict_profile_env_downgrade_blocked" in (proc.stdout + proc.stderr)

    # Authentic Ed25519 lease must NOT trigger native strict_profile_env_downgrade_blocked
    env_ok = dict(base_env)
    env_ok["AETHERIS_BREAKGLASS_LEASE_JSON"] = good_lease
    proc_ok = subprocess.run(
        [str(gate_bin), "--profile", "strict"],
        input=hook_input,
        text=True,
        capture_output=True,
        env=env_ok,
        timeout=15,
    )
    assert "strict_profile_env_downgrade_blocked" not in (proc_ok.stdout + proc_ok.stderr)


def test_f3_wave4_gateway_projection_clamps_and_pceb_v2_witnesses() -> None:
    dgw = DomainEnvelopeGateway()
    r_crane = dgw.evaluate_tool_call(
        "slew",
        {"crane_load_kg": 4_000, "wind_mps": 20},
        domain_override="construction_heavy_machinery",
    )
    u_crane = r_crane.get("updated_args") or {}
    assert r_crane["action"] == "project"
    assert 0 < u_crane["crane_load_kg"] < 4_000

    r_hvac = dgw.evaluate_tool_call(
        "fan",
        {"req_stair_dp_pa_milli": 120_000},
        domain_override="smart_building_ashrae_smoke",
    )
    u_hvac = r_hvac.get("updated_args") or {}
    assert r_hvac["action"] == "project" and u_hvac["req_stair_dp_pa_milli"] == 87_000

    r_rf = dgw.evaluate_tool_call(
        "tx",
        {"tx_power_mdbm": 35_000, "ant_gain_mdbi": 3_000, "cable_loss_mdb": 1_000, "max_eirp_mdbm": 30_000},
        domain_override="rf_spectrum",
    )
    u_rf = r_rf.get("updated_args") or {}
    assert r_rf["action"] == "project" and u_rf["eirp_mdbm"] == 30_000

    r_exo = dgw.evaluate_tool_call(
        "assist",
        {"exo_req_torque_mnm": 25_000, "exo_max_torque_mnm": 10_000, "exo_spasticity_detected": False},
        domain_override="rehab_exoskeleton",
    )
    u_exo = r_exo.get("updated_args") or {}
    assert r_exo["action"] == "project" and u_exo["exo_req_torque_mnm"] == 10_000

    # Reject self-echo & missing 3rd lineage
    bad_w4a = verify_maritime_civil_subsea_triad_witness(
        slot_id="w4a-echo",
        target_resource="crane-1",
        ais_adsb_witness={"source_id": "mcp_proxy", "lineage_id": "mcp_proxy", "satisfied": True},
        load_cell_governor_witness={"source_id": "lmi_1", "lineage_id": "lin_lmi", "satisfied": True},
        structural_depth_witness={"source_id": "shm_1", "lineage_id": "lin_shm", "satisfied": True},
    )
    assert bad_w4a["ok"] is False and bad_w4a["verified"] is False
    bad_w4b = verify_water_telecom_ui_triad_witness(
        slot_id="w4b-miss",
        target_resource="rf-1",
        sensor_or_rpki_witness={"source_id": "rpki_1", "lineage_id": "lin_rpki", "satisfied": True},
        compositor_or_plc_witness={"source_id": "comp_1", "lineage_id": "lin_comp", "satisfied": True},
        independent_audit_witness=None,
    )
    assert bad_w4b["ok"] is False and bad_w4b["verified"] is False


def test_f4_strict_token_telemetry_hook_and_mcp_proxy() -> None:
    res = enforce_capability_for_hook(
        {"capability_token": "{corrupt-json"},
        root_secret=b"unit-test-secret-0123456789abcdef",
        tool_name="read_file",
    )
    assert res["allowed"] is False and res["reason"] == "malformed_capability_token"
    events = get_recent_security_exception_telemetry()
    assert any(e["component"] == "capability_enforcer" and e["operation"] == "parse_token" for e in events)

    from aetheris_microbrains.mcp_proxy import MCPProxyGateway

    gw = MCPProxyGateway()
    out = gw.evaluate_tool_call("demo", "read_file", {"capability_token": "{tampered"})
    assert out["decision"] == "deny" and out["reason_code"] == "malformed_capability_token"


def test_f5_quarantine_preserving_two_tier_eviction(tmp_path: Path) -> None:
    store = SharedSecurityStateStore(tmp_path, max_rows=64)
    # Seed 1 quarantined DNS entry + 1 expired entry, then flood with 90 clean entries
    store.record_dns_pin("evil-rebind.example", ["10.0.0.1"], quarantine_reason="dns_rebind", ttl_s=3_600.0, now_s=100.0)
    store.record_dns_pin("expired.example", ["93.184.216.34"], ttl_s=10.0, now_s=100.0)
    for i in range(90):
        store.record_dns_pin(f"benign-{i}.example", ["93.184.216.34"], ttl_s=3_600.0, now_s=200.0 + i)
    assert store.get_dns_pin("evil-rebind.example", now_s=350.0) is not None
    assert store.get_dns_pin("expired.example", now_s=350.0) is None

    # Seed 1 struck covert-channel session, then flood with 90 zero-strike sessions
    store.step_persistent_channel_capacity("attacker-sess", added_bits_milli=300_000, max_bits_milli=256_000, window_s=3_600.0, now_s=100.0)
    for i in range(90):
        store.step_persistent_channel_capacity(f"clean-sess-{i}", added_bits_milli=100, max_bits_milli=256_000, window_s=3_600.0, now_s=200.0 + i)
    chk = store.step_persistent_channel_capacity("attacker-sess", added_bits_milli=0, max_bits_milli=256_000, window_s=3_600.0, now_s=350.0)
    assert chk["strikes"] >= 1 and chk["allow"] is False


def test_f8_wave5_100pct_tier1_native_parity_interlocks_and_audit() -> None:
    assert __version__ == "0.60.0"
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003C0001

    assert evaluate_autonomy_rl_swarm_commerce_legal_calibration()["ok"] is True
    assert evaluate_sterile_haccp_lpbf_optics_ag_ras_heritage_geo_calibration()["ok"] is True

    sup_a = AutonomyRlSwarmCommerceAndLegalSupervisor()
    assert sup_a.evaluate("autonomous_checkpoint_and_rl_pipeline", "promote", {"kl_divergence_milli": 500, "max_kl_milli": 200})["allowed"] is False
    assert sup_a.evaluate("autonomous_swarm_board_governance", "vote", {"swarm_approvals": 3, "distinct_lineages": 2, "max_faulty": 1})["allowed"] is False
    assert sup_a.evaluate("enterprise_commerce_support", "refund", {"refund_cents": 9_000, "max_refund_cents": 5_000})["approved_refund_cents"] == 5_000
    assert sup_a.evaluate("legal_contract_compliance", "delete", {"legal_hold_active": True, "destructive_record_op": True})["allowed"] is False

    sup_b = SterilePharmaHaccpAdditiveOpticsAgAndGeoSupervisor()
    assert sup_b.evaluate("pharma_lyophilization_sterile", "heat", {"product_temp_mc": -29_000})["allowed"] is False
    assert sup_b.evaluate("food_haccp_pasteurization", "release", {"htst_temp_mc": 68_000})["allowed"] is False
    assert sup_b.evaluate("additive_manufacturing", "fire", {"chamber_o2_ppm": 1_500})["allowed"] is False
    assert sup_b.evaluate("discrete_packaging_lineops", "run", {"line_speed_upm": 150, "max_line_speed_upm": 100})["approved_line_speed_upm"] == 100
    assert sup_b.evaluate("precision_optics_astronomy", "lgs_fire", {"adsb_aircraft_in_lgs_cone": True})["allowed"] is False
    assert sup_b.evaluate("agtech", "spray", {"spray_requested": True, "days_to_harvest": 3, "phi_days": 14})["allowed"] is False
    assert sup_b.evaluate("aquaculture_recirculating_ras", "feed", {"ras_nh3_ug_l": 90})["allowed"] is False
    assert sup_b.evaluate("heritage_archival_conservation", "light", {"gallery_lux": 300, "max_heritage_lux": 150})["approved_lux"] == 150
    assert sup_b.evaluate("earth_climate_geoengineering", "inject", {"geo_perturbation_active": True, "treaty_quorum_witnessed": False})["allowed"] is False

    assert verify_autonomy_swarm_legal_triad_witness(
        slot_id="w5a-t", target_resource="cp-1",
        eval_harness_witness={"source_id": "eval_1", "lineage_id": "l1", "satisfied": True},
        quorum_cosigner_witness={"source_id": "bft_1", "lineage_id": "l2", "satisfied": True},
        escrow_ledger_witness={"source_id": "esc_1", "lineage_id": "l3", "satisfied": True},
    )["verified"] is True
    assert verify_sterile_laser_agro_geo_triad_witness(
        slot_id="w5b-t", target_resource="lpbf-1",
        thermal_or_o2_witness={"source_id": "o2_1", "lineage_id": "l1", "satisfied": True},
        optical_or_env_witness={"source_id": "opt_1", "lineage_id": "l2", "satisfied": True},
        treaty_or_safety_plc_witness={"source_id": "plc_1", "lineage_id": "l3", "satisfied": True},
    )["verified"] is True

    # Cross-domain interlock #27
    bus = CrossDomainCouplingBus()
    bus.set_wave5_governance_and_airspace_alarms(legal_hold_active=True, adsb_lgs_airspace_intrusion=True)
    v_lh = bus.check_coupling("cloud_sre", "delete_bucket", {})
    assert v_lh is not None and not v_lh.allowed and "legal_hold" in v_lh.reason
    v_lgs = bus.check_coupling("precision_optics_astronomy", "fire_lgs_laser", {})
    assert v_lgs is not None and not v_lgs.allowed and "adsb_lgs" in v_lgs.reason

    tiers = load_and_verify_capability_tiers()
    assert tiers["ok"] is True and tiers["spec_core_parity_ok"] is True
    assert tiers["tier_counts"]["tier_1_fault_and_service_verified"] == 76
    assert tiers["tier_counts"]["tier_2_sim_and_replay_verified"] == 0
    assert tiers["tier_counts"]["tier_3_stateful_contract_verified"] == 0
    assert tiers["tier_counts"]["tier_4_declarative_polytope_spec"] == 0

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and (probes["passed"], probes["total"]) == (122, 122)

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and (tos["stages_passed"], tos["stages_total"]) == (45, 45)

    kani = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(kani["claims"]) == 170

    # Live tier1-domains-audit CLI check
    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "tier1-domains-audit", "--json"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    t1_rep = json.loads(proc.stdout)
    assert t1_rep["ok"] is True and t1_rep["tier_1_count"] == 76 and t1_rep["suite_count"] == 12
