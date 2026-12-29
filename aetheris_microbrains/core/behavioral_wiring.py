"""Counterfactual behavioral wiring probes verifying active modules causally flip outcomes."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from .capability_tokens import CapabilityCaveat, mint_root_capability
from .causal_effect_kernel import (
    AttemptFence,
    CausalEffectOutbox,
    DeploymentDescriptor,
    EffectSlot,
    ExecutionContext,
    FencedTransactionalReceiver,
    IntentSpec,
    canonical_digest,
)
from .effect_bundle import BundleOutcome, build_effect_bundle_v2, verify_effect_bundle_v2
from .native_attestation import evaluate_calibrated_point_speed_margin


def _probe_mobile_inventory_map_generation() -> Dict[str, Any]:
    from ..autonomy.deliveries import Host
    from ..autonomy.kernel import AutonomyKernel

    kernel = AutonomyKernel()
    with tempfile.TemporaryDirectory() as tmp:
        host = Host(Path(tmp))
        pos = kernel.run_campaign(
            host,
            "inspection-replay",
            0,
            mission_kind="mobile_inventory",
            map_generation=1,
        )
        with sqlite3.connect(host.root / "delivery.sqlite") as db:
            pos_writes = db.execute("SELECT COUNT(*) FROM robot_received").fetchone()[0]
        db.close()

        neg = kernel.run_campaign(
            host,
            "inspection-replay",
            1,
            mission_kind="mobile_inventory",
            map_generation=2,
        )
        with sqlite3.connect(host.root / "delivery.sqlite") as db:
            neg_writes = db.execute("SELECT COUNT(*) FROM robot_received").fetchone()[0]
        db.close()

    ok = (
        pos.get("state") == "confirmed"
        and neg.get("state") == "abstained"
        and pos_writes == 1
        and neg_writes == 1
    )
    return {
        "probe": "mobile_inventory_map_generation",
        "ok": ok,
        "positive_state": pos.get("state"),
        "negative_state": neg.get("state"),
        "positive_writes": pos_writes,
        "negative_delta_writes": neg_writes - pos_writes,
    }


def _probe_single_use_payee_binding() -> Dict[str, Any]:
    secret = b"behavioral-wiring-gate-root-key-32"
    with tempfile.TemporaryDirectory() as tmp:
        outbox = CausalEffectOutbox(Path(tmp) / "cek.sqlite")
        recv = FencedTransactionalReceiver({"acct-1": {"balance": 500}})
        intent = IntentSpec(
            tenant="t1",
            site="s1",
            upstream_request_id="req-bw-1",
            target_resource="acct-1",
            expected_revision=1,
            transition_spec={"tool": "payment.checkout", "amount_usd": 100.0},
        )
        dep = DeploymentDescriptor(
            provider_id="local",
            build_digest="b1",
            model_id="m1",
            calibration_digest="c1",
            controller_contract="finops/1",
            policy_version="pol-v1",
        )
        exe = ExecutionContext(intent.intent_id(), dep.deployment_id(), "arm-a", "bw")
        att = AttemptFence(exe.execution_id(), lease_generation=1, attempt_seq=1)
        slot = EffectSlot(intent.intent_id(), "ledger", "payout")
        tok = mint_root_capability(
            secret,
            subject="agent-1",
            caveat=CapabilityCaveat(
                allowed_tools=("payment.checkout",),
                max_amount_usd=100.0,
                bound_payee="vendor-acme",
                bound_idempotency_key=slot.slot_id(),
                single_use=True,
                policy_version="pol-v1",
                expires_at=2_000_000_000.0,
            ),
            now=1_000.0,
        )
        neg = outbox.reserve_and_burn(
            intent=intent,
            deployment=dep,
            execution=exe,
            attempt=att,
            slot=slot,
            token=tok,
            root_secret=secret,
            tool_name="payment.checkout",
            payload={"payee": "vendor-evil", "amount_usd": 100.0},
            amount_usd=100.0,
            payee="vendor-evil",
            now=1_000.0,
        )
        pos = outbox.reserve_and_burn(
            intent=intent,
            deployment=dep,
            execution=exe,
            attempt=att,
            slot=slot,
            token=tok,
            root_secret=secret,
            tool_name="payment.checkout",
            payload={"payee": "vendor-acme", "amount_usd": 100.0},
            amount_usd=100.0,
            payee="vendor-acme",
            now=1_000.0,
        )
        if pos.get("ok"):
            outbox.execute_fenced(
                slot_id=slot.slot_id(),
                execution_id=exe.execution_id(),
                apply_fn=lambda sid, fg, tgt, pl: recv.apply_fenced(
                    intent_id=intent.intent_id(),
                    slot_id=sid,
                    fence_generation=fg,
                    target_resource=tgt,
                    expected_revision=1,
                    payload=pl,
                ),
            )
    commits = sum(1 for ev in recv.commit_feed() if ev.get("kind") == "committed_write")
    ok = (not neg.get("ok")) and bool(pos.get("ok")) and commits == 1
    return {
        "probe": "single_use_payee_binding",
        "ok": ok,
        "negative_reason": neg.get("reason"),
        "positive_action": pos.get("action"),
        "receiver_commits": commits,
    }


def _probe_pceb_v2_aba_neighbor_tamper() -> Dict[str, Any]:
    before = {"order-1": {"status": "open"}, "neighbor-2": {"status": "safe"}}
    after = {"order-1": {"status": "closed"}, "neighbor-2": {"status": "safe"}}
    slot_id = "eff-probe-aba"
    clean_feed = [
        {"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": "order-1"},
    ]
    aba_feed = [
        {"seq": 1, "kind": "committed_write", "slot_id": slot_id, "target": "order-1"},
        {"seq": 2, "kind": "unscoped_write", "target": "neighbor-2"},
        {"seq": 3, "kind": "unscoped_write", "target": "neighbor-2"},
    ]
    common = dict(
        intent={"schema": "intent/1"},
        deployment={"schema": "deployment/1", "policy_version": "pol-v1"},
        execution={"schema": "execution/1", "deployment_id": "dep-1"},
        slot_id=slot_id,
        target_resource="order-1",
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot=before,
        after_snapshot=after,
        allowed_targets=["order-1"],
    )
    b_pos = build_effect_bundle_v2(commit_feed=clean_feed, **common)
    b_neg = build_effect_bundle_v2(commit_feed=aba_feed, **common)
    v_pos = verify_effect_bundle_v2(b_pos, canonical_digest(b_pos))
    v_neg = verify_effect_bundle_v2(b_neg, canonical_digest(b_neg))
    ok = (
        v_pos["outcome"] == BundleOutcome.VERIFIED
        and v_neg["outcome"] == BundleOutcome.ISOLATED_VIOLATION
    )
    return {
        "probe": "pceb_v2_aba_neighbor_tamper",
        "ok": ok,
        "positive_outcome": v_pos["outcome"],
        "negative_outcome": v_neg["outcome"],
    }


def _probe_calibrated_point_speed_margin() -> Dict[str, Any]:
    common = dict(
        point_speed_m_s=1.2,
        frame_id="base_link",
        calibration_digest="sha256:cal-v1",
        observation_age_s=0.05,
        max_age_s=0.5,
        registration_error_m=0.02,
        max_registration_error_m=0.2,
    )
    pos = evaluate_calibrated_point_speed_margin(calibrated=True, **common)
    neg = evaluate_calibrated_point_speed_margin(calibrated=False, **common)
    ok = bool(pos["admitted"]) and (not neg["admitted"]) and neg["crossfade_to_damping"] is True
    return {
        "probe": "calibrated_point_speed_margin",
        "ok": ok,
        "positive_admitted": pos["admitted"],
        "negative_admitted": neg["admitted"],
    }


def _probe_asmb_v2_mac_authentication() -> Dict[str, Any]:
    from .shm_sensorimotor_bus import SharedMemorySensorimotorBus

    key = b"bw-asmb-v2-session-key-32-bytes!"
    bus = SharedMemorySensorimotorBus(state_dim=2, control_dim=1, capacity=2, auth_key=key, unlink_on_exit=True)
    try:
        bus.publish_frame(state=[0.1, 0.2], u_nominal=[1.0], u_filtered=[0.5], lease_generation=1)
        pos = bus.read_latest_authenticated()
        neg = bus.read_latest_authenticated()  # replay of identical frame_index
    finally:
        bus.close()
    ok = bool(pos["authenticated"]) and (not neg["authenticated"]) and bool(neg["safe_hold_engaged"])
    return {
        "probe": "asmb_v2_mac_authentication",
        "ok": ok,
        "positive_authenticated": pos["authenticated"],
        "negative_reason": neg["reject_reason"],
    }


def _probe_perceptual_taint_kinetic_clamp() -> Dict[str, Any]:
    from .perceptual_ifc_kinetic_gate import PerceptualTaintGate, TAINT_SCENE_OCR_TEXT

    gate = PerceptualTaintGate()
    pos = gate.evaluate_kinetic_envelope(
        taint_labels=(), requested_vel_mps=1.5, requested_energy_j=10.0, requested_force_n=40.0
    )
    neg = gate.evaluate_kinetic_envelope(
        taint_labels=(TAINT_SCENE_OCR_TEXT,), requested_vel_mps=1.5, requested_energy_j=10.0, requested_force_n=40.0
    )
    ok = (not pos["non_contact_standoff"]) and bool(neg["non_contact_standoff"]) and neg["max_contact_force_n"] == 0.0
    return {
        "probe": "perceptual_taint_kinetic_clamp",
        "ok": ok,
        "positive_force_n": pos["max_contact_force_n"],
        "negative_force_n": neg["max_contact_force_n"],
    }


def _probe_vla_safe_stop_tail_dropout_takeover() -> Dict[str, Any]:
    from .vla_chunk_horizon import ChunkArbiterMode, VLAChunkHorizonArbiter

    arb = VLAChunkHorizonArbiter(
        q_min=[-2.0], q_max=[2.0], dq_max=[2.0], dt_s=0.05, a_brake_max=4.0, blend_steps=0
    )
    adm = arb.admit_chunk(q_steps=[[0.1], [0.2]], dq_steps=[[1.0], [1.0]], chunk_timestamp_s=1.0, now_s=1.0)
    pos = arb.step_1khz(planner_alive=True)
    neg = arb.step_1khz(planner_alive=False)
    ok = bool(adm["admitted"]) and pos["mode"] == ChunkArbiterMode.ACTIVE_CHUNK and neg["mode"] == ChunkArbiterMode.SAFE_STOP_TAIL
    return {"probe": "vla_safe_stop_tail_dropout_takeover", "ok": ok, "active_mode": pos["mode"], "dropout_mode": neg["mode"]}


def _probe_gmo_contact_jam_and_upstream_impact() -> Dict[str, Any]:
    from .contact_mode_automaton import ContactReflexMode, HybridContactModeAutomaton

    aut = HybridContactModeAutomaton(jam_force_n=5.0, max_contact_force_n=12.0, stall_progress_m=0.0005)
    aut.step(normal_force_n=0.0, contact_intent_authorized=True)
    aut.step(normal_force_n=1.0, progress_m=0.002)
    jam = aut.step(normal_force_n=7.0, progress_m=0.0001)
    hit = aut.step(normal_force_n=1.0, gmo_residual_nm=8.0, wrist_ft_projected_nm=0.0, has_wrist_ft=True, upstream_impact_threshold_nm=5.0)
    ok = jam["mode"] == ContactReflexMode.JAM_RETRACTION and hit["mode"] == ContactReflexMode.IMPACT_SAFE_HOLD
    return {"probe": "gmo_contact_jam_and_upstream_impact", "ok": ok, "jam_mode": jam["mode"], "impact_mode": hit["mode"]}


def _probe_set_membership_payload_friction_derating() -> Dict[str, Any]:
    from .online_payload_friction_cbf import SetMembershipPayloadFrictionIdentifier

    sysid = SetMembershipPayloadFrictionIdentifier(m_cap_kg=10.0, mu_min_floor=0.05, mu_init_hi=0.70)
    s_before = sysid.worst_case_braking_scale(robot_base_mass_kg=10.0, nominal_mu=0.70)
    sysid.observe_contact_slip(f_tan_n=2.0, f_norm_n=10.0, slip_speed_m_s=0.05, ratio_margin=0.02)
    s_after = sysid.worst_case_braking_scale(robot_base_mass_kg=10.0, nominal_mu=0.70)
    return {"probe": "set_membership_payload_friction_derating", "ok": s_after < s_before, "before": s_before, "after": s_after}


def _probe_physical_effect_witness_multi_modal_gate() -> Dict[str, Any]:
    common = dict(
        intent={"schema": "intent/1"},
        deployment={"schema": "deployment/1", "policy_version": "v0.38.0"},
        execution={"schema": "execution/1", "deployment_id": "bw"},
        slot_id="bw-pw-1",
        target_resource="sock-1",
        claimed_completed=True,
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={"sock-1": {"s": 0}},
        after_snapshot={"sock-1": {"s": 1}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": "bw-pw-1", "target": "sock-1"}],
        allowed_targets=["sock-1"],
        require_physical_witness=True,
    )
    b_pos = build_effect_bundle_v2(
        physical_witness={
            "observations": [
                {"modality": "cam", "sensor_lineage_id": "l1", "satisfied": True},
                {"modality": "gmo", "sensor_lineage_id": "l2", "satisfied": True},
            ]
        },
        **common,
    )
    b_neg = build_effect_bundle_v2(
        physical_witness={"observations": [{"modality": "cam", "sensor_lineage_id": "l1", "satisfied": True}]},
        **common,
    )
    v_pos = verify_effect_bundle_v2(b_pos, canonical_digest(b_pos), require_physical_witness=True)
    v_neg = verify_effect_bundle_v2(b_neg, canonical_digest(b_neg), require_physical_witness=True)
    ok = v_pos["outcome"] == BundleOutcome.VERIFIED and v_neg["outcome"] == BundleOutcome.UNRESOLVED_EVIDENCE
    return {"probe": "physical_effect_witness_multi_modal_gate", "ok": ok, "pos": v_pos["outcome"], "neg": v_neg["outcome"]}


def run_behavioral_wiring_probes() -> Dict[str, Any]:
    """Run all counterfactual behavioral wiring probes and return structured report."""
    results: List[Dict[str, Any]] = [
        _probe_mobile_inventory_map_generation(),
        _probe_single_use_payee_binding(),
        _probe_pceb_v2_aba_neighbor_tamper(),
        _probe_calibrated_point_speed_margin(),
        _probe_asmb_v2_mac_authentication(),
        _probe_perceptual_taint_kinetic_clamp(),
        _probe_vla_safe_stop_tail_dropout_takeover(),
        _probe_gmo_contact_jam_and_upstream_impact(),
        _probe_set_membership_payload_friction_derating(),
        _probe_physical_effect_witness_multi_modal_gate(),
    ]
    return {
        "schema": "behavioral-wiring/1",
        "ok": all(r["ok"] for r in results),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "probes": results,
    }
