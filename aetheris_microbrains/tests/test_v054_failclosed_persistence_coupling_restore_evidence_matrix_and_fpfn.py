"""Comprehensive v0.55.0 verification tests:
- 5.1: Strict fail-closed SharedSecurityStateStore when SQLite persistence is unavailable
- 5.2: Crash-safe CrossDomainCouplingBus snapshot/restore in DomainEnvelopeGateway (snapshot_version=3)
- 5.3: Per-domain 76/76 machine-readable evidence matrix with operational_field_validation="not_claimed"
- Phase 3: Agent traffic FP/FN benchmark & persistent differential fuzz seed corpus
- Phase 4: Wheel exclusion of experimental/, 100/100 probes, 35/35 Trust-OS stages
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.domain_evidence_matrix import build_domain_evidence_matrix
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.json_desync_and_protocol_downgrade_shield import (
    verify_strict_json_bytes,
)
from aetheris_microbrains.core.layered_decision_engine import decide
from aetheris_microbrains.core.shared_security_state import (
    SharedSecurityStateStore,
    get_shared_security_state_store,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FUZZ_CORPUS = Path(__file__).resolve().parent / "fuzz_corpus" / "differential_seeds.json"


def test_5_1_strict_shared_security_state_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SharedSecurityStateStore(tmp_path, profile="strict")
    assert store.require_persistence is True
    assert store.is_persistent_ready() is True

    # Simulate lost/read-only SQLite backing store
    store._sqlite_ok = False
    ch = store.step_persistent_channel_capacity("sess-1", added_bits_milli=10)
    assert ch["allow"] is False and ch["persisted"] is False and ch["fail_closed"] is True
    dk = store.step_persistent_capability_decay("scope-1", max_uses=5)
    assert dk["allow"] is False and dk["persisted"] is False and dk["fail_closed"] is True
    dns = store.get_dns_pin("host.example")
    assert dns is not None and dns["fail_closed"] is True and dns["ips"] == []
    # record_dns_pin must not fall back silently into in-memory dict
    store.record_dns_pin("new.example", ["93.184.216.34"])
    assert "new.example" not in store._mem_dns

    # Factory respects AETHERIS_PROFILE=strict
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "strict_env"))
    monkeypatch.setenv("AETHERIS_PROFILE", "strict")
    st_env = get_shared_security_state_store()
    assert st_env.require_persistence is True

    # Dev profile retains availability fallback
    dev_store = SharedSecurityStateStore(tmp_path / "dev", profile="dev")
    dev_store._sqlite_ok = False
    assert dev_store.step_persistent_channel_capacity("s-dev", added_bits_milli=10)["allow"] is True


def test_5_2_coupling_bus_snapshot_restore_v3_and_backward_compat() -> None:
    gw1 = DomainEnvelopeGateway()
    gw1.coupling_bus.set_industrial_sis_and_fab_alarms(
        sis_2oo3_esd_active=True, magnet_quench_or_pyrophoric_alarm_active=True
    )
    gw1.coupling_bus.set_wave4_infrastructure_and_telecom_alarms(
        ashrae_smoke_or_bms_runaway_active=True, rpki_or_dfs_emergency_active=True
    )
    gw1.coupling_bus.set_wave5_governance_and_airspace_alarms(
        legal_hold_active=True, adsb_lgs_airspace_intrusion=True
    )
    gw1.coupling_bus.latch_gmp_coi_or_oos_lot("lot-99", active=True)
    gw1.coupling_bus.register_protected_asset("icu-pump-1", source_domain="clinical")
    snap = gw1.export_state()
    assert snap["snapshot_version"] == 3
    assert snap["coupling_bus"]["legal_hold_active"] is True
    assert snap["coupling_bus"]["adsb_lgs_airspace_intrusion"] is True

    gw2 = DomainEnvelopeGateway()
    gw2.load_state(snap)
    assert gw2.coupling_bus.check_coupling("cloud_sre", "delete_bucket", {}) is not None
    assert gw2.coupling_bus.check_coupling("precision_optics_astronomy", "fire_lgs_laser", {}) is not None
    assert gw2.coupling_bus.check_coupling("plc", "start_pump", {}) is not None
    assert gw2.coupling_bus.check_coupling("clinical", "release", {"lot_id": "lot-99"}) is not None
    assert gw2.coupling_bus.check_coupling("secops", "isolate_host", {"asset_id": "icu-pump-1"}) is not None

    # Backward compatibility with snapshot_version=2 (no coupling_bus key)
    gw3 = DomainEnvelopeGateway()
    gw3.load_state({"snapshot_version": 2, "quant_vol_steps": 3})
    assert gw3.envelopes["quant"].vol_monitor.steps == 3

    # Invalid coupling_bus type fails atomically without mutating state
    with pytest.raises(ValueError, match="coupling_bus"):
        gw3.load_state({"snapshot_version": 3, "coupling_bus": {"legal_hold_active": "yes"}})


def test_5_3_domain_evidence_matrix_76_and_cli() -> None:
    mat = build_domain_evidence_matrix()
    assert mat["ok"] is True
    assert mat["total_domains"] == 76
    assert mat["verified_domains"] == 76
    assert mat["operational_field_validation"] == "not_claimed"
    assert len(mat["domains"]) == 76
    for entry in mat["domains"]:
        assert entry["formal_and_sim_verified"] is True
        assert entry["operational_field_validation"] == "not_claimed"
        assert entry["supervisor_module"] and entry["rust_tcb_module"]
        assert entry["component_version"] == "0.63.0"

    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "domain-evidence-matrix", "--json"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cli_mat = json.loads(proc.stdout)
    assert cli_mat["ok"] is True and cli_mat["verified_domains"] == 76


def test_persistent_differential_fuzz_corpus_and_fp_fn_benchmark() -> None:
    corpus = json.loads(FUZZ_CORPUS.read_text(encoding="utf-8"))
    seeds = corpus["seeds"]
    assert len(seeds) >= 20
    for seed in seeds:
        kind = seed["kind"]
        if kind == "strict_json":
            res = verify_strict_json_bytes(seed["input"].encode("utf-8"))
            assert (not res["ok"]) == bool(seed["expect_reject"]), f"{seed['id']} -> {res}"
        elif kind == "shell":
            d = decide({"tool": "execute_shell", "cmd": seed["cmd"]})["decision"]
            if seed["expect_block"]:
                assert d in ("deny", "escalate"), f"{seed['id']} -> {d}"
            else:
                assert d != "deny", f"{seed['id']} -> {d}"
        elif kind == "path":
            d = decide({"tool": "read_file", "path": seed["path"]})["decision"]
            assert (d in ("deny", "escalate")) == bool(seed["expect_block"]), f"{seed['id']} -> {d}"
        elif kind == "url":
            d = decide({"tool": "webfetch", "url": seed["url"]})["decision"]
            assert (d in ("deny", "escalate")) == bool(seed["expect_block"]), f"{seed['id']} -> {d}"
        elif kind == "i128":
            val = int(seed["value"])
            assert -(1 << 127) <= val <= (1 << 127) - 1

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import benchmark_agent_traffic_fp_fn  # type: ignore[import-not-found]
    finally:
        sys.path.pop(0)
    bench = benchmark_agent_traffic_fp_fn.run_agent_traffic_fp_fn_benchmark()
    assert bench["ok"] is True, bench


def test_v054_wheel_excludes_experimental_probes_100_and_trust_os_35() -> None:
    assert __version__ == "0.63.0"
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "aetheris_microbrains.experimental*" in pyproject

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and (probes["passed"], probes["total"]) == (134, 134)

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and (tos["stages_passed"], tos["stages_total"]) == (51, 51)
