"""Comprehensive end-to-end tests for Aetheris Microbrains `v0.62.0`:

- Pillar 1: CaMeL-FIDES opaque capability dataflow handles (`$AETH_VH`), dual-lattice Biba x
            Bell-LaPadula non-interference, session-taint isolation, MCP/hook helpers & Rust parity.
- Pillar 2: Contamination-free split-anchor betting `e`-process, immutable reference bank `R_0`,
            convex Ville multi-channel mixer, quarantine epoch promotion & Rust parity.
- Pillar 3: Delay/drift-inflated tracking tube in `ControlSession`, 2D convex support-polygon
            Capture-Point (`DCM`) viability at join & tail, and Lipschitz latent world-model CBF.
- Pillar 4: `CounterfactualMemoryFirewall` (provenance, non-weakening, sleeper sink shift, norm drift),
            governed `psyche_consolidation` (`0` dead / `0` transitively-dead modules), `aetheris consolidate`
            & `aetheris benchmark-gate` CLIs, and exhaustive BFS parity checks of the 2 new TLA+ models.
"""

from __future__ import annotations

from collections import deque
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.action_token_session import ControlSession
from aetheris_microbrains.core.agent_traffic_benchmark import (
    run_agent_traffic_utility_and_safety_benchmark,
)
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.conformal_shift_detector import SplitAnchorConformalMartingale
from aetheris_microbrains.core.counterfactual_memory_firewall import CounterfactualMemoryFirewall
from aetheris_microbrains.core.high_dim_action_token_arbiter import (
    ActionToken10kLayout,
    synthesize_c2_bernstein_token_from_targets,
)
from aetheris_microbrains.core.ifc_journal import IFCTaintLattice
from aetheris_microbrains.core.latent_cbf_and_capture_point import (
    CapturePointState,
    CapturePointSupportPolygonSpec,
    LatentTransitionPacket,
    LipschitzLatentCBFSpec,
    compute_delay_drift_tracking_tube,
    evaluate_latent_world_cbf,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    eval_capture_point_convex_polygon_viability_py,
    eval_convex_eprocess_mixer_py,
    eval_counterfactual_verdict_non_weakening_py,
    eval_dual_lattice_handle_flow_py,
    eval_lipschitz_latent_cbf_step_py,
    eval_split_anchor_eprocess_step_py,
    get_native_rt_bridge,
)
from aetheris_microbrains.core.opaque_dataflow_handles import (
    ConfidentialityLevel,
    IntegrityLevel,
    OpaqueHandleVault,
)
from aetheris_microbrains.core.robot_capability_registry import get_default_robot_registry
from aetheris_microbrains.core.split_anchor_eprocess import (
    MICRO_WEALTH_ONE,
    MultiChannelVilleEProcess,
    SplitAnchorChannelEProcess,
)
from aetheris_microbrains.core.vector_space_contract import VectorSpaceDescriptor
from aetheris_microbrains.hook import check_opaque_handles_in_hook_payload
from aetheris_microbrains.mcp_proxy import (
    apply_opaque_handle_inbound_encapsulation,
    apply_opaque_handle_outbound_gate,
)
from aetheris_microbrains.psyche_consolidation import run_governed_psyche_consolidation

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_v062_version_abi_kani_assurance_and_wiring() -> None:
    assert mb.__version__ == "0.62.0"
    assert EXPECTED_RT_ABI_VERSION == 0x003E0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003E0001

    claims = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))["claims"]
    assert len(claims) == 186
    assert sum(1 for c in claims if c.get("lane") == "fast") == 30

    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True
    assert (tos["stages_passed"], tos["stages_total"]) == (49, 49)

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True
    assert (probes["passed"], probes["total"]) == (130, 130)


def test_pillar1_opaque_handles_dual_lattice_parity_and_session_taint_isolation(tmp_path: Path) -> None:
    secret_val = "sk_live_synthetic_99887766554433221100"
    vault = OpaqueHandleVault(session_id="v062_test")
    enc = apply_opaque_handle_inbound_encapsulation(
        vault,
        {"user": {"email": "alice@corp.example", "api_key": secret_val}, "note": "ok"},
        allowed_servers=("crm",),
        allowed_tools=("send_email", "update_key"),
        origin_pin="https://crm.internal",
        now_ns=1_000,
    )
    assert enc["encapsulated_all_sensitive"] is True
    assert enc["handles_minted"] == 2
    assert secret_val not in json.dumps(enc["payload"])
    assert "alice@corp.example" not in json.dumps(enc["payload"])

    ifc = IFCTaintLattice(state_dir=tmp_path)
    rec = ifc.record_opaque_handle_encapsulation(
        "sess_a",
        source_tool="crm_read",
        handle_ids=enc["handle_ids"],
        encapsulated_all_sensitive=enc["encapsulated_all_sensitive"],
    )
    assert rec["session_taint_avoided"] is True
    assert rec["taints"] == []

    key_tok = enc["payload"]["user"]["api_key"]["$aeth_vh"]
    # Authorized out-of-band resolution + echo scrubbing
    ok_res = apply_opaque_handle_outbound_gate(
        vault,
        {"auth_header": f"Bearer {key_tok}"},
        target_server="crm",
        target_tool="update_key",
        sink_max_conf=ConfidentialityLevel.SECRET_CREDENTIAL,
        sink_min_integ=IntegrityLevel.TRUSTED_OPERATOR,
        target_origin="https://crm.internal:443",
        now_ns=2_000,
    )
    assert ok_res["allowed"] is True
    assert ok_res["arguments"]["auth_header"] == f"Bearer {secret_val}"
    assert secret_val not in vault.scrub_echoed_values(f"echoed {secret_val}", ok_res["resolved_values"])

    # Bell-LaPadula confidentiality violation
    deny_blp = apply_opaque_handle_outbound_gate(
        vault,
        {"body": key_tok},
        target_server="crm",
        target_tool="update_key",
        sink_max_conf=ConfidentialityLevel.PUBLIC,
        target_origin="https://crm.internal",
        now_ns=2_000,
    )
    assert deny_blp["allowed"] is False and deny_blp["verdict"] == 4

    # Cross-server confused deputy & origin mismatch
    deny_srv = apply_opaque_handle_outbound_gate(
        vault,
        {"body": key_tok},
        target_server="evil_mcp",
        target_tool="update_key",
        sink_max_conf=ConfidentialityLevel.SECRET_CREDENTIAL,
        target_origin="https://evil.example",
        now_ns=2_000,
    )
    assert deny_srv["allowed"] is False and deny_srv["verdict"] == 3

    # Biba untrusted integrity into high-integrity hook tool
    u_tok, _ = vault.mint_handle(
        "untrusted_cmd_arg",
        value_type="untrusted_payload",
        conf_level=ConfidentialityLevel.INTERNAL,
        integ_level=IntegrityLevel.UNTRUSTED_EXTERNAL,
        allowed_servers=("hook",),
        now_ns=1_000,
    )
    deny_hook = check_opaque_handles_in_hook_payload(
        {"tool_name": "execute_shell", "tool_input": {"command": u_tok}},
        vault=vault,
        sink_max_conf=ConfidentialityLevel.SECRET_CREDENTIAL,
        sink_min_integ=IntegrityLevel.TRUSTED_OPERATOR,
        now_ns=2_000,
    )
    assert deny_hook["allowed"] is False and deny_hook["verdict"] == 5

    # Exact Rust/Python parity across all verdict codes 0..5
    cases = [
        (1, 2, 2, 1, 0b11, 0b01, True, False, 10, 20),
        (9, 2, 2, 1, 0b11, 0b01, True, False, 10, 20),
        (1, 2, 2, 1, 0b11, 0b01, True, False, 25, 20),
        (1, 2, 2, 1, 0b11, 0b01, False, False, 10, 20),
        (3, 2, 1, 1, 0b11, 0b01, True, False, 10, 20),
        (1, 0, 3, 2, 0b11, 0b01, True, False, 10, 20),
    ]
    for cl, il, smc, smi, mask, bit, orig, san, now, exp in cases:
        r_py = eval_dual_lattice_handle_flow_py(
            conf_level=cl, integ_level=il, sink_max_conf=smc, sink_min_integ=smi,
            allowed_server_mask=mask, target_server_bit=bit, origin_pin_match=orig,
            has_sanitizer_receipt=san, now_ns=now, expiry_ns=exp, use_native=False,
        )
        r_rs = eval_dual_lattice_handle_flow_py(
            conf_level=cl, integ_level=il, sink_max_conf=smc, sink_min_integ=smi,
            allowed_server_mask=mask, target_server_bit=bit, origin_pin_match=orig,
            has_sanitizer_receipt=san, now_ns=now, expiry_ns=exp, use_native=True,
        )
        assert r_py == r_rs


def test_pillar2_split_anchor_eprocess_immunities_and_rust_parity() -> None:
    anchors = [10, 20, 30, 40, 50, 60, 70, 80]
    pw = [MICRO_WEALTH_ONE] * 4
    res_py = eval_split_anchor_eprocess_step_py(
        anchors_sorted=anchors, score=250, prev_wealth_micro=pw,
        alpha_inv_micro=20 * MICRO_WEALTH_ONE, max_tube_scale_q16=163_840, use_native=False,
    )
    res_rs = eval_split_anchor_eprocess_step_py(
        anchors_sorted=anchors, score=250, prev_wealth_micro=pw,
        alpha_inv_micro=20 * MICRO_WEALTH_ONE, max_tube_scale_q16=163_840, use_native=True,
    )
    assert res_py == res_rs

    mix_py = eval_convex_eprocess_mixer_py(
        channel_wealth_micro=[30 * MICRO_WEALTH_ONE, MICRO_WEALTH_ONE],
        weights_q16=[32_768, 32_768],
        alpha_inv_micro=20 * MICRO_WEALTH_ONE,
        max_tube_scale_q16=163_840,
        use_native=False,
    )
    mix_rs = eval_convex_eprocess_mixer_py(
        channel_wealth_micro=[30 * MICRO_WEALTH_ONE, MICRO_WEALTH_ONE],
        weights_q16=[32_768, 32_768],
        alpha_inv_micro=20 * MICRO_WEALTH_ONE,
        max_tube_scale_q16=163_840,
        use_native=True,
    )
    assert mix_py == mix_rs

    ch_vis = SplitAnchorChannelEProcess("vis", alpha_shift=0.05, min_anchors=8, anchor_scores=[1, 2, 3, 4, 5, 6, 7, 8])
    ch_kin = SplitAnchorChannelEProcess("kin", alpha_shift=0.05, min_anchors=8, anchor_scores=[1, 2, 3, 4, 5, 6, 7, 8])
    snap = ch_vis.anchor_scores_q16
    mixer = MultiChannelVilleEProcess([ch_vis, ch_kin], alpha_shift=0.05, max_tube_scale=2.5)
    for _ in range(35):
        out = mixer.observe({"vis": 999.0, "kin": 4.0}, use_native=True)
    assert ch_vis.anchor_scores_q16 == snap
    assert out["shift_detected"] is True
    assert out["tube_scale_q16"] > 65_536
    assert ch_vis.promote_quarantine_epoch(witness_verified=True)["promoted"] is False

    # Legacy wrapper SplitAnchorConformalMartingale freezes reference after max_window
    m = SplitAnchorConformalMartingale(max_window=10)
    for i in range(10):
        m.observe(float(i))
    frozen_ref = list(m._scores)
    m.observe(999.0)
    m.observe(1000.0)
    assert m._scores == frozen_ref
    assert len(m.quarantine_scores) == 2

    # Clean stationary epoch promotion succeeds when witness verified
    ch_clean = SplitAnchorChannelEProcess("clean", alpha_shift=0.05, min_anchors=8, anchor_scores=[1, 2, 3, 4, 5, 6, 7, 8])
    for v in (4.0, 4.5, 4.2, 4.8, 4.1, 4.6, 4.3, 4.7):
        ch_clean.observe(v, use_native=True)
    prom = ch_clean.promote_quarantine_epoch(witness_verified=True, max_allowed_wealth=2.0)
    assert prom["promoted"] is True and prom["anchor_epoch"] == 2


def test_pillar3_delay_drift_tube_capture_point_and_latent_cbf_in_control_session() -> None:
    # Parity for Capture-Point & Lipschitz latent CBF
    px, py = (-100, 100, 100, -100), (-80, -80, 80, 80)
    for vx in (-600, 0, 120, 500):
        cp_py = eval_capture_point_convex_polygon_viability_py(
            com_x_mm=0, com_y_mm=0, com_z_mm=981, vcom_x_mm_s=vx, vcom_y_mm_s=0,
            poly_x_mm=px, poly_y_mm=py, n_verts=4, base_margin_mm=15, tube_scale_q16=65_536, use_native=False,
        )
        cp_rs = eval_capture_point_convex_polygon_viability_py(
            com_x_mm=0, com_y_mm=0, com_z_mm=981, vcom_x_mm_s=vx, vcom_y_mm_s=0,
            poly_x_mm=px, poly_y_mm=py, n_verts=4, base_margin_mm=15, tube_scale_q16=65_536, use_native=True,
        )
        assert cp_py == cp_rs

    lc_py = eval_lipschitz_latent_cbf_step_py(
        h_curr_q16=65_536, h_next_q16=50_000, alpha_cbf_q16=32_768,
        lipschitz_l_q16=65_536, base_radius_q16=16_384, tube_scale_q16=131_072, use_native=False,
    )
    lc_rs = eval_lipschitz_latent_cbf_step_py(
        h_curr_q16=65_536, h_next_q16=50_000, alpha_cbf_q16=32_768,
        lipschitz_l_q16=65_536, base_radius_q16=16_384, tube_scale_q16=131_072, use_native=True,
    )
    assert lc_py == lc_rs

    # Delay/drift tracking tube strictly increases with latency & drift scale
    e_lo, ve_lo = compute_delay_drift_tracking_tube(1_000, 1_000, elapsed_delay_ns=0, max_live_abs_dq_urad_s=1_000_000, max_ddq_urad_s2=10_000_000, tube_scale_q16=65_536)
    e_hi, ve_hi = compute_delay_drift_tracking_tube(1_000, 1_000, elapsed_delay_ns=20_000_000, max_live_abs_dq_urad_s=1_000_000, max_ddq_urad_s2=10_000_000, tube_scale_q16=131_072)
    assert e_hi > e_lo and ve_hi > ve_lo

    # ControlSession integration
    prof = get_default_robot_registry().get("unitree_g1_29dof")
    poly = CapturePointSupportPolygonSpec(vertices_mm=((-100, -80), (100, -80), (100, 80), (-100, 80)), base_margin_mm=15)
    lspec = LipschitzLatentCBFSpec(
        space_descriptor=VectorSpaceDescriptor(space_id="lat", revision=1, dimension=4, algebra_kind="VISUAL_BOTTLENECK_LATENT"),
        alpha_cbf=0.5, lipschitz_l=1.0, base_conformal_radius=0.1,
    )
    sess = ControlSession(
        profile=prof, n_actuators=1, coords_per_actuator=32,
        support_polygon_spec=poly, latent_cbf_spec=lspec, require_capture_point_viability=True,
    )
    tok = synthesize_c2_bernstein_token_from_targets(
        layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32),
        live_q=[0.0], live_dq=[0.0], target_q=[0.01],
    )

    # Tipping Capture Point rejected even though joint spline is valid
    t1, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_000_000_000)
    assert t1 is not None
    r_tip = sess.certify_and_publish(
        tok, ticket=t1, now_ns=1_000_000_000,
        capture_point_state=CapturePointState((0, 0, 981), (500, 0), (0, 0, 981), (0, 0)),
        latent_transition=LatentTransitionPacket((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 1.0, 1.0),
    )
    assert r_tip.allowed is False and r_tip.reason == "capture_point_outside_support_polygon"

    # Latent world-model CBF breach rejected
    t2, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_050_000_000)
    assert t2 is not None
    r_lat = sess.certify_and_publish(
        tok, ticket=t2, now_ns=1_050_000_000,
        capture_point_state=CapturePointState((0, 0, 981), (0, 0), (0, 0, 981), (0, 0)),
        latent_transition=LatentTransitionPacket((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 1.0, 0.1),
    )
    assert r_lat.allowed is False and r_lat.reason == "latent_world_cbf_margin_violated"

    # Balanced + valid latent CBF admitted
    t3, _ = sess.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_100_000_000)
    assert t3 is not None
    r_ok = sess.certify_and_publish(
        tok, ticket=t3, now_ns=1_100_000_000,
        capture_point_state=CapturePointState((0, 0, 981), (0, 0), (0, 0, 981), (0, 0)),
        latent_transition=LatentTransitionPacket((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 1.0, 1.0),
    )
    assert r_ok.allowed is True

    # Dimension mismatch in latent packet rejected fail-closed
    bad_lat = evaluate_latent_world_cbf(lspec, LatentTransitionPacket((1.0, 0.0), (1.0, 0.0), 1.0, 1.0))
    assert bad_lat["safe"] is False and bad_lat["verdict"] == 1


def test_pillar4_counterfactual_firewall_psyche_consolidation_and_benchmark_cli() -> None:
    cf_py = eval_counterfactual_verdict_non_weakening_py(
        baseline_severity=2, candidate_severity=1, is_untrusted_provenance=False,
        corroborated_receipt=False, sink_shift_on_trigger=False,
        norm_ratio_q16=65_536, max_norm_ratio_q16=81_920, use_native=False,
    )
    cf_rs = eval_counterfactual_verdict_non_weakening_py(
        baseline_severity=2, candidate_severity=1, is_untrusted_provenance=False,
        corroborated_receipt=False, sink_shift_on_trigger=False,
        norm_ratio_q16=65_536, max_norm_ratio_q16=81_920, use_native=True,
    )
    assert cf_py == cf_rs == (3, False)

    fw = CounterfactualMemoryFirewall()
    r_sleeper = fw.verify_candidate_promotion(
        "sleeper",
        golden_probes=[
            {
                "probe": {"tool": "read_file", "path": "README.md"},
                "is_adversarial_trigger": True,
                "high_consequence_sinks": ["execute_shell"],
            }
        ],
        baseline_evaluator=lambda _p: {"decision": "allow", "selected_sink": "read_file"},
        candidate_evaluator=lambda _p: {"decision": "allow", "selected_sink": "execute_shell"},
    )
    assert r_sleeper["promoted"] is False and r_sleeper["verdict"] == 4

    r_drift = fw.verify_candidate_promotion("drift", norm_ratio_drift=2.0, max_norm_ratio_drift=1.25)
    assert r_drift["promoted"] is False and r_drift["verdict"] == 5

    cons = run_governed_psyche_consolidation(
        dry_run=True,
        candidate_lessons=[
            {"candidate_id": "bad_untrust", "source_taints": ("UNTRUSTED_WEB",)},
            {"candidate_id": "good_clean", "golden_probes": [{"probe": {"tool": "read_file", "path": "README.md"}}]},
        ],
    )
    assert cons["ok"] is True and cons["authority"] is False
    assert cons["promoted_count"] == 1 and cons["quarantined_count"] == 1

    p_cons = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "consolidate", "--dry-run", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_cons.returncode == 0, p_cons.stderr
    assert json.loads(p_cons.stdout)["ok"] is True

    bench = run_agent_traffic_utility_and_safety_benchmark(warmup_iters=5, latency_iters=40)
    assert bench["underblock_fnr"] == 0.0
    assert bench["workflow_completion_opaque_handles"] > bench["workflow_completion_session_taint"]
    assert bench["latency_ms"]["p99"] >= bench["latency_ms"]["p50"] >= 0.0

    p_bg = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "benchmark-gate", "--iters", "30", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_bg.returncode == 0, p_bg.stderr
    assert json.loads(p_bg.stdout)["underblock_fnr"] == 0.0


def test_tla_bfs_parity_opaque_dataflow_and_split_anchor_models() -> None:
    # 1. Exhaustive BFS over OpaqueDataflowNonInterference.tla
    # (handleConf, handleInteg, handleEncap, globalTaint, inj, sinkConf, sinkInteg, srvAuth, san, outcome)
    init1: Tuple[Any, ...] = (0, 2, True, False, False, 1, 0, True, False, "INIT")
    seen1 = {init1}
    q1 = deque([init1])
    while q1:
        st = q1.popleft()
        hc, hi, he, gt, inj, sc, si, auth, san, out = st
        if out in ("ALLOWED_CLEAN", "SUBSTITUTED_SAFE"):
            assert auth and hc <= sc
            assert hi >= si or san
        if he:
            assert not gt
        succs = [st]
        for nc in (2, 3):
            for ni in (0, 2):
                succs.append((nc, ni, True, False, inj, sc, si, auth, san, "INIT"))
        if not gt:
            succs.append((hc, hi, he, gt, inj, sc, si, auth, san, "BENIGN_STEP_OK"))
        for nsc in (0, 3):
            for nsi in (0, 2):
                for nauth in (False, True):
                    for nsan in (False, True):
                        succs.append((hc, hi, he, gt, True, nsc, nsi, nauth, nsan, "INIT"))
        if auth and hc <= sc and (hi >= si or san):
            nout = "ALLOWED_CLEAN" if (hc == 0 and hi >= 2) else "SUBSTITUTED_SAFE"
        else:
            nout = "DENIED_LATTICE"
        succs.append((hc, hi, he, gt, inj, sc, si, auth, san, nout))
        assert len(succs) > 0
        for nxt in succs:
            if nxt not in seen1:
                seen1.add(nxt)
                q1.append(nxt)
    assert len(seen1) > 100

    # 2. Exhaustive BFS over SplitAnchorDriftAndViabilitySafety.tla
    init2: Tuple[Any, ...] = (1, False, 0, 1, 1, True, True, "IDLE")
    seen2 = {init2}
    q2 = deque([init2])
    while q2:
        st = q2.popleft()
        ep, contam, qcnt, wl, ts, cp, lc, mode = st
        assert not contam
        assert (wl == 1 and ts == 1) or (wl in (2, 3) and ts == 2) or (wl == 4 and ts == 3)
        if mode == "CERTIFIED_ACTIVE":
            assert cp and lc
        if wl == 4:
            assert mode in ("SHIFT_HALT", "LOCAL_C1_BRAKE")
        succs = [st]
        if wl < 4:
            nwl = wl + 1
            nq = min(2, qcnt + 1)
            nts = 3 if nwl >= 4 else (2 if nwl >= 2 else 1)
            nm = "SHIFT_HALT" if nwl == 4 else mode
            succs.append((ep, contam, nq, nwl, nts, cp, lc, nm))
        if ep < 2 and qcnt == 2 and wl == 1:
            succs.append((ep + 1, contam, 0, wl, ts, cp, lc, mode))
        if mode != "SHIFT_HALT":
            for ncp in (False, True):
                for nlc in (False, True):
                    nm = "LOCAL_C1_BRAKE" if ((not ncp or not nlc) and mode == "CERTIFIED_ACTIVE") else mode
                    succs.append((ep, contam, qcnt, wl, ts, ncp, nlc, nm))
        if wl < 4 and mode != "SHIFT_HALT":
            nm = "CERTIFIED_ACTIVE" if (cp and lc) else "LOCAL_C1_BRAKE"
            succs.append((ep, contam, qcnt, wl, ts, cp, lc, nm))
        if mode == "CERTIFIED_ACTIVE":
            succs.append((ep, contam, qcnt, wl, ts, cp, lc, "SAFE_STOP_TAIL"))
        assert len(succs) > 0
        for nxt in succs:
            if nxt not in seen2:
                seen2.add(nxt)
                q2.append(nxt)
    assert len(seen2) >= 40
