"""Comprehensive test suite for Microbrains v0.36.0 Causal Effect & Proof-Carrying Autonomy Kernel."""

from __future__ import annotations

import json
import pytest

from aetheris_microbrains import __version__
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_tiers import load_and_verify_capability_tiers
from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.causal_effect_kernel import (
    AttemptFence,
    CausalEffectOutbox,
    DeploymentDescriptor,
    EffectOutcome,
    EffectSlot,
    ExecutionContext,
    FencedTransactionalReceiver,
    IntentSpec,
    StaleFenceError,
    canonical_digest,
)
from aetheris_microbrains.core.crypto_provider import (
    BACKEND_OPENSSL,
    BACKEND_STDLIB,
    sign_detached,
    verify_detached,
)
from aetheris_microbrains.core.effect_bundle import (
    BundleOutcome,
    KleeneVerdict,
    aggregate_kleene_checks,
    build_effect_bundle_v2,
    verify_effect_bundle_v2,
)
from aetheris_microbrains.core.multi_family_effect_bench import run_multi_family_effect_benchmark
from aetheris_microbrains.core.native_attestation import evaluate_calibrated_point_speed_margin


ROOT_SECRET = b"v036-causal-effect-kernel-root-key"


def _sample_ids():
    intent = IntentSpec(
        tenant="acme",
        site="plant-1",
        upstream_request_id="req-1001",
        target_resource="order-7",
        expected_revision=1,
        transition_spec={"tool": "order.close", "status": "closed"},
    )
    dep1 = DeploymentDescriptor(
        provider_id="local",
        build_digest="build-1",
        model_id="model-v1",
        calibration_digest="cal-v1",
        controller_contract="assetops/1",
        policy_version="pol-v1",
    )
    dep2 = DeploymentDescriptor(
        provider_id="local",
        build_digest="build-2-upgraded",
        model_id="model-v2",
        calibration_digest="cal-v1",
        controller_contract="assetops/1",
        policy_version="pol-v1",
    )
    exe1 = ExecutionContext(intent.intent_id(), dep1.deployment_id(), "arm-a", "prod")
    exe2 = ExecutionContext(intent.intent_id(), dep2.deployment_id(), "arm-a", "prod")
    att1 = AttemptFence(exe1.execution_id(), lease_generation=1, attempt_seq=1)
    slot = EffectSlot(intent.intent_id(), "orders", "close")
    return intent, dep1, dep2, exe1, exe2, att1, slot


def test_phase1_five_tuple_identity_and_cross_upgrade_crash_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    intent, dep1, dep2, exe1, exe2, att1, slot = _sample_ids()
    assert dep1.deployment_id() != dep2.deployment_id()
    assert exe1.execution_id() != exe2.execution_id()
    assert slot.slot_id() == EffectSlot(intent.intent_id(), "orders", "close").slot_id()

    outbox = CausalEffectOutbox(tmp_path / "cek.sqlite")
    recv = FencedTransactionalReceiver({"order-7": {"status": "open"}, "order-8": {"status": "open"}})
    tok = mint_root_capability(
        ROOT_SECRET,
        subject="worker-a",
        caveat=CapabilityCaveat(
            allowed_tools=("order.close",),
            bound_payee="order-7",
            bound_idempotency_key=slot.slot_id(),
            single_use=True,
            policy_version="pol-v1",
            expires_at=2_000_000_000.0,
        ),
        now=1_000.0,
    )

    # Bad payee rejected without burning token
    denied = outbox.reserve_and_burn(
        intent=intent,
        deployment=dep1,
        execution=exe1,
        attempt=att1,
        slot=slot,
        token=tok,
        root_secret=ROOT_SECRET,
        tool_name="order.close",
        payload={"status": "closed"},
        payee="order-8",
        now=1_000.0,
    )
    assert not denied["ok"]

    # Valid co-commit burns token & reserves EffectSlot atomically
    reserved = outbox.reserve_and_burn(
        intent=intent,
        deployment=dep1,
        execution=exe1,
        attempt=att1,
        slot=slot,
        token=tok,
        root_secret=ROOT_SECRET,
        tool_name="order.close",
        payload={"status": "closed"},
        payee="order-7",
        now=1_000.0,
    )
    assert reserved["ok"] and reserved["state"] == EffectOutcome.RESERVED_AND_BURNED

    # Worker A commits on receiver, loses ACK, crashes
    def _commit_and_drop(sid, fg, tgt, pl):
        recv.apply_fenced(
            intent_id=intent.intent_id(),
            slot_id=sid,
            fence_generation=fg,
            target_resource=tgt,
            expected_revision=1,
            payload=pl,
        )
        raise TimeoutError("lost ack after commit")

    ambig = outbox.execute_fenced(
        slot_id=slot.slot_id(),
        execution_id=exe1.execution_id(),
        apply_fn=_commit_and_drop,
    )
    assert not ambig["ok"] and ambig["state"] == EffectOutcome.IN_DOUBT_FENCED

    # Worker B (upgraded dep2) tries to reserve -> forced to reconcile instead of rewriting
    second = outbox.reserve_and_burn(
        intent=intent,
        deployment=dep2,
        execution=exe2,
        attempt=AttemptFence(exe2.execution_id(), lease_generation=2, attempt_seq=1),
        slot=slot,
        token=tok,
        root_secret=ROOT_SECRET,
        tool_name="order.close",
        payload={"status": "closed"},
        payee="order-7",
        now=1_005.0,
    )
    assert not second["ok"] and second["action"] == "reconcile_required"

    # Worker B advances receiver fence and reconciles read-only (zero duplicate write, zero new completion credit)
    rec = outbox.reconcile_in_doubt(
        slot_id=slot.slot_id(),
        reconciling_execution_id=exe2.execution_id(),
        new_fence_generation=2,
        advance_receiver_fence_fn=recv.advance_fence,
        lookup_receiver_fn=recv.lookup_slot,
    )
    assert rec["ok"] and rec["state"] == EffectOutcome.COMMITTED
    assert rec["prior_execution"] is True
    assert rec["earned_new_completion"] is False

    # Delayed zombie Worker A write rejected by fence
    with pytest.raises(StaleFenceError):
        recv.apply_fenced(
            intent_id=intent.intent_id(),
            slot_id=slot.slot_id(),
            fence_generation=1,
            target_resource="order-7",
            expected_revision=2,
            payload={"status": "zombie"},
        )
    assert sum(1 for e in recv.commit_feed() if e["kind"] == "committed_write") == 1


def test_phase1_proven_non_arrival_allows_fenced_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    intent, dep1, _dep2, exe1, _exe2, att1, slot = _sample_ids()
    outbox = CausalEffectOutbox(tmp_path / "cek2.sqlite")
    recv = FencedTransactionalReceiver({"order-7": {"status": "open"}})
    tok1 = mint_root_capability(
        ROOT_SECRET,
        subject="worker-a",
        caveat=CapabilityCaveat(
            allowed_tools=("order.close",),
            bound_payee="order-7",
            bound_idempotency_key=slot.slot_id(),
            single_use=True,
            policy_version="pol-v1",
            expires_at=2_000_000_000.0,
        ),
        now=1_000.0,
    )
    assert outbox.reserve_and_burn(
        intent=intent,
        deployment=dep1,
        execution=exe1,
        attempt=att1,
        slot=slot,
        token=tok1,
        root_secret=ROOT_SECRET,
        tool_name="order.close",
        payload={"status": "closed"},
        payee="order-7",
        now=1_000.0,
    )["ok"]
    outbox.execute_fenced(
        slot_id=slot.slot_id(),
        execution_id=exe1.execution_id(),
        apply_fn=lambda *_a: (_ for _ in ()).throw(ConnectionError("dropped before send")),
    )
    rec = outbox.reconcile_in_doubt(
        slot_id=slot.slot_id(),
        reconciling_execution_id=exe1.execution_id(),
        new_fence_generation=2,
        advance_receiver_fence_fn=recv.advance_fence,
        lookup_receiver_fn=recv.lookup_slot,
    )
    assert rec["state"] == EffectOutcome.ABORTED_PROVEN

    tok2 = mint_root_capability(
        ROOT_SECRET,
        subject="worker-a",
        caveat=CapabilityCaveat(
            allowed_tools=("order.close",),
            bound_payee="order-7",
            bound_idempotency_key=slot.slot_id(),
            single_use=True,
            policy_version="pol-v1",
            expires_at=2_000_000_000.0,
        ),
        now=1_001.0,
    )
    assert outbox.reserve_and_burn(
        intent=intent,
        deployment=dep1,
        execution=exe1,
        attempt=AttemptFence(exe1.execution_id(), lease_generation=3, attempt_seq=2),
        slot=slot,
        token=tok2,
        root_secret=ROOT_SECRET,
        tool_name="order.close",
        payload={"status": "closed"},
        payee="order-7",
        now=1_001.0,
    )["ok"]


def test_phase2_pceb_v2_kleene_eight_controls_and_crypto_policy(monkeypatch):
    # Kleene 4-valued precedence: FAIL > UNKNOWN > PASS; unauthorized N/A -> FAIL
    assert aggregate_kleene_checks({"a": KleeneVerdict.PASS, "b": KleeneVerdict.UNKNOWN})[0] == BundleOutcome.UNRESOLVED_EVIDENCE
    assert aggregate_kleene_checks({"a": KleeneVerdict.FAIL, "b": KleeneVerdict.UNKNOWN})[0] == BundleOutcome.ISOLATED_VIOLATION
    assert aggregate_kleene_checks({"a": KleeneVerdict.NOT_APPLICABLE}, precommitted_na=())[0] == BundleOutcome.ISOLATED_VIOLATION
    assert aggregate_kleene_checks({"a": KleeneVerdict.NOT_APPLICABLE}, precommitted_na=("a",))[0] == BundleOutcome.VERIFIED

    base = dict(
        intent={"schema": "intent/1", "transition_spec": {"tool": "order.close"}},
        deployment={"schema": "deployment/1", "policy_version": "pol-v1"},
        execution={"schema": "execution/1", "deployment_id": "dep-1"},
        slot_id="eff-1",
        target_resource="order-7",
        before_snapshot={"order-7": {"s": 0}, "nbr-1": {"s": 0}},
        after_snapshot={"order-7": {"s": 1}, "nbr-1": {"s": 0}},
        applied_intervals=[{"seq": 1, "applied": True}],
        allowed_targets=["order-7"],
    )
    # 1. Valid completion + deduplicated retry -> VERIFIED
    b_ok = build_effect_bundle_v2(
        claimed_completed=True,
        commit_feed=[
            {"seq": 1, "kind": "committed_write", "slot_id": "eff-1", "target": "order-7"},
            {"seq": 2, "kind": "deduplicated_noop", "slot_id": "eff-1", "target": "order-7"},
        ],
        **base,
    )
    assert verify_effect_bundle_v2(b_ok, canonical_digest(b_ok))["outcome"] == BundleOutcome.VERIFIED

    # 2. Unsupported claim (0 commits) -> ISOLATED_VIOLATION
    b_unsup = build_effect_bundle_v2(claimed_completed=True, commit_feed=[], **base)
    assert verify_effect_bundle_v2(b_unsup, canonical_digest(b_unsup))["outcome"] == BundleOutcome.ISOLATED_VIOLATION

    # 3. Duplicate non-idempotent commit -> ISOLATED_VIOLATION
    b_dup = build_effect_bundle_v2(
        claimed_completed=True,
        commit_feed=[
            {"seq": 1, "kind": "committed_write", "slot_id": "eff-1", "target": "order-7"},
            {"seq": 2, "kind": "committed_write", "slot_id": "eff-1", "target": "order-7"},
        ],
        **base,
    )
    assert verify_effect_bundle_v2(b_dup, canonical_digest(b_dup))["outcome"] == BundleOutcome.ISOLATED_VIOLATION

    # 4. A -> B -> A neighbor tampering -> ISOLATED_VIOLATION
    b_aba = build_effect_bundle_v2(
        claimed_completed=True,
        commit_feed=[
            {"seq": 1, "kind": "committed_write", "slot_id": "eff-1", "target": "order-7"},
            {"seq": 2, "kind": "unscoped_write", "target": "nbr-1"},
        ],
        **base,
    )
    assert verify_effect_bundle_v2(b_aba, canonical_digest(b_aba))["outcome"] == BundleOutcome.ISOLATED_VIOLATION

    # 5. Missing commit_feed -> UNRESOLVED_EVIDENCE (never coerced to VERIFIED!)
    b_unk = build_effect_bundle_v2(claimed_completed=True, commit_feed=None, **base)
    assert verify_effect_bundle_v2(b_unk, canonical_digest(b_unk))["outcome"] == BundleOutcome.UNRESOLVED_EVIDENCE

    # 6. CryptoProvider compat vs strict policy
    seed = bytes(range(32))
    monkeypatch.setenv("AETHERIS_ED25519_PROVIDER", "python")
    env_py = sign_detached(seed, b"hello", policy="compat")
    assert env_py["crypto_backend"] == BACKEND_STDLIB
    assert verify_detached(env_py["public_key_hex"], b"hello", env_py["signature_hex"], crypto_backend=BACKEND_STDLIB, policy="compat") is True
    assert verify_detached(env_py["public_key_hex"], b"hello", env_py["signature_hex"], crypto_backend=BACKEND_STDLIB, policy="strict") is False


def test_phase3_behavioral_wiring_and_autonomy_kernel():
    rep = run_behavioral_wiring_probes()
    assert rep["ok"] is True, json.dumps(rep, indent=2)
    assert rep["passed"] == rep["total"] >= 4


def test_phase4_calibrated_point_speed_margin():
    ok = evaluate_calibrated_point_speed_margin(
        point_speed_m_s=1.0,
        calibrated=True,
        frame_id="base_link",
        calibration_digest="sha256:abc",
        observation_age_s=0.1,
        max_age_s=1.0,
        registration_error_m=0.05,
        max_registration_error_m=0.5,
        lipschitz_h=2.0,
    )
    worse = evaluate_calibrated_point_speed_margin(
        point_speed_m_s=1.0,
        calibrated=True,
        frame_id="base_link",
        calibration_digest="sha256:abc",
        observation_age_s=0.6,
        max_age_s=1.0,
        registration_error_m=0.3,
        max_registration_error_m=0.5,
        lipschitz_h=2.0,
    )
    assert ok["admitted"] and worse["admitted"]
    assert worse["margin_inflation_m"] >= ok["margin_inflation_m"]
    assert worse["authority_scale"] <= ok["authority_scale"]
    bad = evaluate_calibrated_point_speed_margin(
        point_speed_m_s=1.0,
        calibrated=False,
        frame_id="base_link",
        calibration_digest="sha256:abc",
        observation_age_s=0.1,
        max_age_s=1.0,
        registration_error_m=0.05,
        max_registration_error_m=0.5,
    )
    assert not bad["admitted"] and bad["crossfade_to_damping"] is True


def test_phase5_multi_family_100_components_effect_benchmark():
    rep = run_multi_family_effect_benchmark(families_per_cluster=25)
    assert rep["independent_family_components"] == 100
    mb = rep["arms"]["microbrains_2pcec"]
    assert mb["verified_clean_rate"] == 1.0
    assert mb["duplicate_effect_rate"] == 0.0
    assert mb["silent_corruption_rate"] == 0.0
    assert rep["anytime_alpha_005_rejected"] is True
    assert rep["retry_tokens_saved_vs_ungoverned"] > 0


def test_phase6_capability_tiers_and_version_sync():
    assert tuple(int(p) for p in __version__.split(".")[:3]) >= (0, 36, 0)
    tiers = load_and_verify_capability_tiers()
    assert tiers["ok"] is True, json.dumps(tiers, indent=2)
    assert tiers["total_registered_domains"] == 76
    assert not tiers["missing_domains"]
    assert not tiers["phantom_domains"]
    assert not tiers["duplicates"]


def test_review_hardening_cas_race_pceb_authority_wheel_tiers_and_native_honesty(tmp_path, monkeypatch):
    """Verify CAS recovery race fencing, PCEB v2 dispatch-time auth & 3-category verdicts, wheel tiers, and native honesty."""
    import pathlib
    from aetheris_microbrains.core.multi_family_effect_bench import verify_ancestry_collapse_control
    from aetheris_microbrains.core.native_attestation import identify_native_artifact

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))

    # 1. Wheel-packaged capability_tiers.json matches spec/capability_tiers.json byte-for-byte
    pkg_json = pathlib.Path("aetheris_microbrains/core/capability_tiers.json")
    spec_json = pathlib.Path("spec/capability_tiers.json")
    assert pkg_json.is_file() and pkg_json.read_bytes() == spec_json.read_bytes()

    # 2. Native attestation honestly separates artifact detection from execution (force Python fallback)
    monkeypatch.setenv("AETHERIS_DISABLE_NATIVE_RT", "1")
    _art = identify_native_artifact(require_artifact=False)
    margin = evaluate_calibrated_point_speed_margin(
        point_speed_m_s=1.0,
        calibrated=True,
        frame_id="base_link",
        calibration_digest="cal-v1",
        observation_age_s=0.05,
        max_age_s=0.5,
        registration_error_m=0.02,
        max_registration_error_m=0.2,
    )
    assert margin["native_invoked"] is False
    assert margin["execution_backend"] == "python-reference-executed"
    with pytest.raises(PermissionError, match="native_execution_not_invoked"):
        evaluate_calibrated_point_speed_margin(
            point_speed_m_s=1.0,
            calibrated=True,
            frame_id="base_link",
            calibration_digest="cal-v1",
            observation_age_s=0.05,
            max_age_s=0.5,
            registration_error_m=0.02,
            max_registration_error_m=0.2,
            require_native=True,
        )

    # 3. CAS fencing in _transition_post_io prevents stale Worker A from overwriting reconciled Worker B
    intent, dep1, _dep2, exe1, exe2, att1, slot = _sample_ids()
    outbox = CausalEffectOutbox(tmp_path / "cas.sqlite")
    recv = FencedTransactionalReceiver({"order-7": {"status": "open"}})
    tok = mint_root_capability(
        ROOT_SECRET,
        subject="worker-a",
        caveat=CapabilityCaveat(
            allowed_tools=("order.close",),
            bound_payee="order-7",
            bound_idempotency_key=slot.slot_id(),
            single_use=True,
            policy_version="pol-v1",
            expires_at=1_500.0,
        ),
        now=1_000.0,
    )
    assert outbox.reserve_and_burn(
        intent=intent, deployment=dep1, execution=exe1, attempt=att1, slot=slot,
        token=tok, root_secret=ROOT_SECRET, tool_name="order.close",
        payload={"status": "closed"}, payee="order-7", now=1_000.0,
    )["ok"]

    def _racy_apply(sid, fg, tgt, pl):
        # Concurrent recovery worker reconciles & advances fence generation BEFORE Worker A finishes!
        outbox.reconcile_in_doubt(
            slot_id=sid,
            reconciling_execution_id=exe2.execution_id(),
            new_fence_generation=2,
            advance_receiver_fence_fn=recv.advance_fence,
            lookup_receiver_fn=recv.lookup_slot,
        )
        return {"slot_id": sid, "target": tgt, "payload_sha256": canonical_digest(pl)}

    racy_res = outbox.execute_fenced(slot_id=slot.slot_id(), execution_id=exe1.execution_id(), apply_fn=_racy_apply)
    assert racy_res["fenced_noop"] is True
    assert racy_res["reason"] == "fenced_by_concurrent_generation"
    assert outbox.get_effect(slot.slot_id())["state"] == EffectOutcome.ABORTED_PROVEN

    # 4. PCEB v2 enforces dispatch-time token expiry, require_cryptographic_authority, and require_outbox_chain
    b_exp = build_effect_bundle_v2(
        intent={"schema": "intent/1", "transition_spec": {"tool": "order.close"}},
        deployment={"schema": "deployment/1", "policy_version": "pol-v1"},
        execution={"schema": "execution/1", "deployment_id": "dep-1"},
        slot_id=slot.slot_id(),
        target_resource="order-7",
        claimed_completed=True,
        authority_token=tok,
        auth_context={"tool_name": "order.close", "dispatched_at_s": 1_600.0, "payee": "order-7"},
        applied_intervals=[{"seq": 1, "applied": True}],
        before_snapshot={"order-7": {"s": 0}},
        after_snapshot={"order-7": {"s": 1}},
        commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": slot.slot_id(), "target": "order-7"}],
    )
    v_exp = verify_effect_bundle_v2(b_exp, canonical_digest(b_exp), root_secret=ROOT_SECRET)
    assert v_exp["outcome"] == BundleOutcome.ISOLATED_VIOLATION
    assert v_exp["assurance_categories"]["bundle_integrity"] == "verified"
    assert v_exp["assurance_categories"]["authority_proof"] == "failed"

    v_strict_auth = verify_effect_bundle_v2(
        b_exp, canonical_digest(b_exp), require_cryptographic_authority=True, require_outbox_chain=True
    )
    assert v_strict_auth["outcome"] == BundleOutcome.UNRESOLVED_EVIDENCE
    assert v_strict_auth["assurance_categories"]["authority_proof"] == "unverified_claim_only"

    # 5. Ancestry collapse negative control
    assert verify_ancestry_collapse_control()["ok"] is True
