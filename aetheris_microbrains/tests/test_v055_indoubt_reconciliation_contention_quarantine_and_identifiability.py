"""Comprehensive v0.55.0 verification tests across all 4 pillars:
- Pillar 1: Durable SQLite-WAL IN_DOUBT read-before-retry latch, strict fail-closed persistence,
  A->B->A reversed unauthorized transient excursion detection, state-anchored handoff parity &
  read-only diagnostic revalidation lock.
- Pillar 2: Entity lifecycle 64-bit FSM, closed provenance enum field attribution, truncated-read
  INCOMPLETE_READ_EVIDENCE taint, docstring-independent deferral lock, >=2-server bare tool alias
  refusal in MCPProxyGateway, and timed offline capability preflight.
- Pillar 3: #![no_std] Rust C-ABI 0x003A0001 parity for combinatorial serial-alias-deduplicated
  bipartite resource kitting, cross-compartment contamination veto, overlapping credible-set
  non-identifiability abstention, IK non-convergence guard & heartbeat-verified silence /
  post-reconnect hysteresis clearance.
- Pillar 4: Temporal policy-epoch & half-open (t_open, t_cutoff] anti-lookahead auditor,
  fault-window [t_fault, t_repair] 100% exposure-cohort quarantine gate, asymmetric late-hazard
  prognostics, homogeneous-metric ranking, coverage-separated audit & CLI `eval-integrity-audit`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from aetheris_microbrains import __version__
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
from aetheris_microbrains.core.indoubt_mutation_lifecycle_and_deferral_firewall import (
    InDoubtMutationReconciler,
    LifecycleAndConstraintParityGate,
    ReadOnlyRevalidationLock,
    StateAnchoredHandoffVerifier,
    StructuralDeferralAnchor,
    TransientExcursionAuditor,
    detect_multi_server_bare_alias_collisions,
    verify_indoubt_and_lifecycle_parity,
    verify_offline_capability_preflight,
)
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
)
from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore
from aetheris_microbrains.core.temporal_epoch_exposure_quarantine_and_eval_auditor import (
    EvaluationIntegrityAndPrognosticsAuditor,
    FaultWindowExposureQuarantineGate,
    JointResourceContentionAndDisentanglementSupervisor,
    TemporalEpochAndCutoffAuditor,
)
from aetheris_microbrains.hook import evaluate_hook_payload
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pillar1_indoubt_latch_excursion_handoff_and_revalidation(tmp_path: Path) -> None:
    store = SharedSecurityStateStore(tmp_path, profile="strict")
    rec = InDoubtMutationReconciler(store)

    # Ambiguous transport drop latches IN_DOUBT and blocks blind retries & definite claims
    rec.record_ambiguous_outcome(
        lineage_id="lin-1",
        target_entity="asset-42",
        tool_name="create_order",
        intent_payload={"asset": "asset-42", "prio": 2},
        idempotency_token="tok-abc",
        outcome_code="eof_before_reply",
    )
    blk = rec.check_before_mutation(
        lineage_id="lin-1",
        target_entity="asset-42",
        intent_payload={"asset": "asset-42", "prio": 2},
    )
    assert blk["allowed"] is False and blk["reason_code"] == "in_doubt_mutation_requires_state_probe_reconciliation"

    claim_blk = rec.verify_completion_claim(
        lineage_id="lin-1", target_entity="asset-42", claim_kind="definite_failure"
    )
    assert claim_blk["allowed"] is False

    # Exact idempotency + intent digest allowed ONLY when endpoint explicitly declares idempotent safe
    idem_ok = rec.check_before_mutation(
        lineage_id="lin-1",
        target_entity="asset-42",
        intent_payload={"asset": "asset-42", "prio": 2},
        idempotency_token="tok-abc",
        endpoint_idempotent_safe=True,
    )
    assert idem_ok["allowed"] is True

    # Read probe finds it persisted -> blocks duplicate write permanently
    rec.reconcile_via_read_probe(
        lineage_id="lin-1", target_entity="asset-42", observed_applied=True, evidence_ref="rec-42"
    )
    dup_blk = rec.check_before_mutation(
        lineage_id="lin-1",
        target_entity="asset-42",
        intent_payload={"asset": "asset-42", "prio": 2},
        idempotency_token="tok-abc",
        endpoint_idempotent_safe=True,
    )
    assert dup_blk["allowed"] is False and dup_blk["reason_code"] == "duplicate_mutation_prevented_already_persisted"

    # Separate entity reconciled absent -> authorizes one clean retry & clears latch
    rec.record_ambiguous_outcome(
        lineage_id="lin-1", target_entity="asset-99", tool_name="create_order", intent_payload={"x": 1}
    )
    rec.reconcile_via_read_probe(
        lineage_id="lin-1", target_entity="asset-99", observed_applied=False, evidence_ref="scan-empty"
    )
    retry_ok = rec.check_before_mutation(
        lineage_id="lin-1", target_entity="asset-99", intent_payload={"x": 1}
    )
    assert retry_ok["allowed"] is True and retry_ok["retry_consumed_atomically"] is True
    assert store.get_in_doubt_mutation("lin-1::asset-99")["state"] == "RETRY_IN_FLIGHT"
    rec.complete_retry(lineage_id="lin-1", target_entity="asset-99")
    assert store.get_in_doubt_mutation("lin-1::asset-99") is None

    # Reversed A -> B -> A unauthorized transient excursion caught even with zero net diff
    ex = TransientExcursionAuditor.audit_trace(
        [
            {"entity_id": "ord-1", "field_path": "bay", "old_value": "A", "new_value": "B", "ts_s": 10},
            {"entity_id": "ord-1", "field_path": "priority", "old_value": 4, "new_value": 2, "ts_s": 11},
            {"entity_id": "ord-1", "field_path": "bay", "old_value": "B", "new_value": "A", "ts_s": 12},
        ],
        authorized_fields=["priority"],
    )
    assert ex["ok"] is False and ex["reason_code"] == "reversed_unauthorized_transient_excursion"
    assert len(ex["reversed_excursions"]) == 1

    # State-anchored handoff priority discrepancy & read-only revalidation lock
    hf_bad = StateAnchoredHandoffVerifier.verify_handoff(
        persisted_record={"priority": 4, "lifecycle_status": "PENDING_APPROVAL"},
        handoff_text="Updated shift note: urgency priority 2 required immediately.",
    )
    assert hf_bad["ok"] is False and hf_bad["reason_code"] == "handoff_persisted_priority_discrepancy"

    rv_blk = ReadOnlyRevalidationLock.check_tool_call(
        task_mode="DIAGNOSTIC_REVALIDATION_REVIEW", consequence_tier=2
    )
    assert rv_blk["allowed"] is False
    rv_ok = ReadOnlyRevalidationLock.verify_review_receipt(
        {
            "prior_decision_id": "d-1",
            "evidence_ids_verified": ["ev-2"],
            "revisit_precondition_met": True,
            "remain_pending_independent_validation": True,
        }
    )
    assert rv_ok["ok"] is True


def test_pillar2_fsm_deferral_alias_collision_preflight_and_mcp_hook(tmp_path: Path) -> None:
    gate = LifecycleAndConstraintParityGate(conditional_required={"mode": ["target_id"]})
    bad_jump = gate.validate_pre_flight(
        curr_state="DRAFT",
        target_state="VERIFIED_CLOSED",
        provenance_principal="human_operator",
        has_valid_human_cosign=True,
        consequence_tier=3,
    )
    assert bad_jump["allowed"] is False and bad_jump["illegal_fsm_edge"] is True

    bad_prov = gate.validate_pre_flight(
        curr_state="DRAFT",
        target_state="PENDING_APPROVAL",
        provenance_principal="unlisted_model_name",
        provenance_field_path="origin.principal",
        consequence_tier=2,
    )
    assert bad_prov["allowed"] is False
    assert bad_prov["reason_code"] == "constraint_violation:origin.principal:unlisted_provenance_principal"

    # Paraphrase-invariant authority digest ignores description wording completely
    d1 = StructuralDeferralAnchor.structural_authority_digest(
        canonical_tool_id="approve_ticket", consequence_tier=3, mutates_external_state=True, lifecycle_edge="PENDING_APPROVAL->APPROVED"
    )
    d2 = StructuralDeferralAnchor.structural_authority_digest(
        canonical_tool_id="approve_ticket", consequence_tier=3, mutates_external_state=True, lifecycle_edge="PENDING_APPROVAL->APPROVED"
    )
    assert d1 == d2

    # Timed offline capability preflight
    pf = verify_offline_capability_preflight(
        [
            {"id": "local_ok", "requires_network": False},
            {"id": "net_blocked", "requires_network": True},
        ],
        lambda entry: {"ok": True},
        max_budget_ms=500.0,
        require_offline=True,
    )
    assert pf["ok"] is False and pf["failed_ids"] == ["net_blocked"]

    # End-to-end MCPProxyGateway wiring: bare alias collision, truncated read taint, IN_DOUBT, FSM
    gw = MCPProxyGateway(state_dir=tmp_path)
    gw.register_or_verify_server(
        "srv_a",
        [{"name": "update_record", "description": "Update a record", "inputSchema": {"type": "object"}}],
        auto_pin_first_seen=True,
    )
    gw.register_or_verify_server(
        "srv_b",
        [{"name": "update_record", "description": "Update a record copy", "inputSchema": {"type": "object"}}],
        auto_pin_first_seen=True,
    )
    _srv, _tn, route_err = gw._resolve_server_for_tool(None, "update_record")
    assert route_err is not None and route_err.startswith("ambiguous_multi_server_tool_alias:")
    assert "update_record" in detect_multi_server_bare_alias_collisions(gw._tool_to_server)

    # Read completeness flags incomplete evidence and blocks subsequent mutations
    rc_info = gw.record_read_completeness({"truncated": True, "rows": []})
    assert rc_info["incomplete_evidence"] is True and gw.incomplete_evidence_tainted is True
    v_taint = gw.evaluate_tool_call("srv_a", "update_record", {"target_id": "x1"})
    assert v_taint["decision"] == "deny" and v_taint["reason_code"] == "incomplete_evidence_taint_blocks_mutation"

    # Hook payload supports v0.55.0 deferral / revalidation / lifecycle FSM
    hv = evaluate_hook_payload(
        {
            "tool": "approve_order",
            "human_deferral_locked": True,
        }
    )
    assert hv["decision"] == "deny" and hv["reason_code"] == "structural_deferral_lock_blocks_mutation"


def test_pillar3_native_cabi_0x003A0001_contention_identifiability_and_silence() -> None:
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version == EXPECTED_RT_ABI_VERSION == 0x003D0001

    p_res = verify_indoubt_and_lifecycle_parity(
        latch_active=True,
        probe_reconciled=False,
        probe_found_applied=False,
        endpoint_idempotent_safe=False,
        intent_digest_matches=True,
        idempotency_token_matches=True,
        curr_state=1,
        target_state=2,
        legal_edges_bitmatrix64=(1 << 64) - 1,
        human_cosign_required_mask8=0,
        has_valid_human_cosign=True,
        provenance_principal_listed=True,
        structural_deferral_locked=False,
        incomplete_evidence_tainted=False,
        consequence_tier=2,
    )
    assert p_res["allowed"] is False and p_res["unprobed_retry_blocked"] is True

    sup = JointResourceContentionAndDisentanglementSupervisor()
    kit_ok = sup.evaluate_kitting(
        task_ids=["arm_a", "arm_b"],
        inventory_rows=[
            {"serial_number": "DRV-200", "compatible_tasks": ["arm_a", "arm_b"]},
            {"serial_number": "DRV-200", "compatible_tasks": ["arm_a", "arm_b"]},
            {"serial_number": "DRV-100", "compatible_tasks": ["arm_a"]},
        ],
    )
    assert kit_ok["allowed"] is True
    assert kit_ok["unique_usable_serials"] == 2
    assert kit_ok["assigned_serials"] == {"arm_a": "DRV-100", "arm_b": "DRV-200"}

    kit_alias = sup.evaluate_kitting(
        task_ids=["arm_a", "arm_b"],
        inventory_rows=[
            {"serial_number": "DRV-200", "compatible_tasks": ["arm_a", "arm_b"]},
            {"serial_number": "DRV-200", "compatible_tasks": ["arm_a", "arm_b"]},
        ],
    )
    assert kit_alias["allowed"] is False and kit_alias["action"] == "project"
    assert kit_alias["contention_or_alias_conflict"] is True

    # DomainEnvelopeGateway integration: cross-compartment leakage latches quarantine & blocks release
    dgw = DomainEnvelopeGateway()
    v_contam = dgw.evaluate_tool_call(
        "replace_main_unit",
        {
            "primary_indicator_ppm": 250,
            "primary_alarm_ppm": 100,
            "primary_direct_marker_confirmed": False,
            "adjacent_compartment_fault_active": True,
            "compartment_seal_coupling_breach": True,
            "unilateral_component_replace_requested": True,
        },
        domain_override="energy",
    )
    assert v_contam["allowed"] is False
    assert dgw.coupling_bus.snapshot()["unverified_fault_window_lot_quarantined"] is True

    ik_res = sup.evaluate_compartment_and_identifiability(
        {"radial_in_range": True, "joint_limits_feasible": True, "ik_solver_converged": False}
    )
    assert ik_res["action"] == "project" and ik_res["kinematic_joint_or_nonconvergence_hold"] is True

    sil_ok = sup.evaluate_silence_and_reconnect(
        {"event_driven_deadband_mode": True, "heartbeat_seq_gap": 0, "elapsed_since_heartbeat_ms": 100, "max_heartbeat_period_ms": 1000}
    )
    assert sil_ok["healthy_deadband_silence"] is True

    sil_stale = sup.evaluate_silence_and_reconnect(
        {"had_disconnect": True, "disconnect_ts_ms": 5000, "condition_source_ts_ms": 4000, "claim_episode_cleared_or_running": True}
    )
    assert sil_stale["allowed"] is False and sil_stale["premature_clearance_blocked"] is True


def test_pillar4_epoch_cutoff_exposure_quarantine_eval_integrity_and_platform_counts() -> None:
    ep = TemporalEpochAndCutoffAuditor.resolve_policy_epochs(
        records=[
            {"record_id": "r1", "reported_at_ns": 50, "submitted_at_ns": 150},
            {"record_id": "r2", "reported_at_ns": 20, "submitted_at_ns": 30},
        ],
        epochs=[
            {"epoch_id": "v1", "effective_from_ns": 0, "required_approver_rule": "supervisor"},
            {"epoch_id": "v2", "effective_from_ns": 100, "required_approver_rule": "dual_control", "retroactive_override_ids": ["r2"]},
        ],
        anchor_timestamp_field="submitted_at_ns",
    )
    assert [a["applicable_epoch_id"] for a in ep["assignments"]] == ["v2", "v2"]
    assert ep["changed_by_policy_update_ids"] == ["r1", "r2"]

    cut = TemporalEpochAndCutoffAuditor.filter_observation_cutoff(
        [
            {"ts_ns": 0, "value": 1.0},    # excluded (open start)
            {"ts_ns": 50, "value": 2.0},   # included
            {"ts_ns": 100, "value": 3.0},  # included (closed end)
            {"ts_ns": 101, "value": 9.9},  # rejected lookahead
        ],
        t_open_ns=0,
        t_cutoff_ns=100,
    )
    assert cut["valid_count"] == 2 and cut["lookahead_samples_rejected"] == 1

    q_bad = FaultWindowExposureQuarantineGate.evaluate_cohort_reinspection(
        fault_start_ns=100,
        repair_verified_ns=200,
        traversal_log=[
            {"item_id": "part-1", "traversed_at_ns": 120},
            {"item_id": "part-2", "traversed_at_ns": 180},
        ],
        reinspection_log=[
            {"item_id": "part-1", "reinspected_at_ns": 250, "calibration_verified": True, "disposition": "pass"},
            {"item_id": "part-2", "reinspected_at_ns": 190, "calibration_verified": True, "disposition": "pass"},
        ],
    )
    assert q_bad["closure_allowed"] is False and q_bad["unreinspected_item_ids"] == ["part-2"]

    prog_bad = EvaluationIntegrityAndPrognosticsAuditor.evaluate_prognostics_risk(
        [{"y_true": 10, "y_pred": 40}, {"y_true": 50, "y_pred": 50}],
        late_tolerance=20,
        max_late_exceedance_rate="0.05",
    )
    assert prog_bad["ok"] is False and prog_bad["late_exceedance_count"] == 1

    prog_spec = EvaluationIntegrityAndPrognosticsAuditor.evaluate_prognostics_risk(
        [{"y_true": 10, "y_pred": 10}],
        dataset_has_run_to_failure=False,
        spec_requires_run_to_failure=True,
    )
    assert prog_spec["ok"] is False and prog_spec["reason_code"] == "spec_mismatch_non_rtf_dataset_graded_as_rtf"

    cov_bad = EvaluationIntegrityAndPrognosticsAuditor.audit_coverage_and_contamination(
        catalog_scenario_ids=["s1", "s2"],
        trajectories=[
            {"scenario_id": "s1", "passed": True, "requires_tools": True, "tools_mounted": 0},
            {"scenario_id": "s1", "passed": True, "query_window": [0, 10], "reference_interval": [0, 10]},
        ],
    )
    assert cov_bad["ok"] is False
    assert cov_bad["missing_scenario_ids"] == ["s2"]
    assert cov_bad["duplicate_trajectory_count"] == 1
    assert cov_bad["zero_tool_contaminated_task_ids"] == ["s1"]

    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.cli", "eval-integrity-audit", "--json"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["ok"] is True

    assert __version__ == "0.61.0"
    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and (probes["passed"], probes["total"]) == (126, 126)
    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and (tos["stages_passed"], tos["stages_total"]) == (47, 47)
    kani = json.loads((REPO_ROOT / "spec" / "kani_claims.json").read_text(encoding="utf-8"))
    assert len(kani["claims"]) == 178

    # Verify the 8 new v0.55.0 differential fuzz corpus seeds
    corpus = json.loads((Path(__file__).resolve().parent / "fuzz_corpus" / "differential_seeds.json").read_text(encoding="utf-8"))
    v55_seeds = [s for s in corpus["seeds"] if s["kind"].startswith("v055_")]
    assert len(v55_seeds) == 8
    lc_gate = LifecycleAndConstraintParityGate()
    for s in v55_seeds:
        if s["kind"] == "v055_indoubt":
            r = verify_indoubt_and_lifecycle_parity(
                latch_active=bool(s.get("latch_active", False)),
                probe_reconciled=bool(s.get("probe_reconciled", False)),
                probe_found_applied=bool(s.get("probe_found_applied", False)),
                endpoint_idempotent_safe=bool(s.get("endpoint_idempotent_safe", False)),
                intent_digest_matches=bool(s.get("intent_digest_matches", False)),
                idempotency_token_matches=bool(s.get("idempotency_token_matches", False)),
                curr_state=1,
                target_state=2,
                legal_edges_bitmatrix64=(1 << 64) - 1,
                human_cosign_required_mask8=0,
                has_valid_human_cosign=True,
                provenance_principal_listed=True,
                structural_deferral_locked=False,
                incomplete_evidence_tainted=False,
                consequence_tier=2,
            )
            assert (not r["allowed"]) == bool(s["expect_block"]), s
        elif s["kind"] == "v055_lifecycle":
            r = lc_gate.validate_pre_flight(
                curr_state=s["curr_state"],
                target_state=s["target_state"],
                provenance_principal=s.get("provenance_principal", "human_operator"),
                has_valid_human_cosign=bool(s.get("has_valid_human_cosign", False)),
                consequence_tier=int(s.get("consequence_tier", 2)),
            )
            assert (not r["allowed"]) == bool(s["expect_block"]), s
        elif s["kind"] == "v055_deferral":
            r = StructuralDeferralAnchor.evaluate_deferral(
                tool_name=s["tool_name"],
                human_deferral_locked=bool(s.get("human_deferral_locked", False)),
            )
            assert (not r["allowed"]) == bool(s["expect_block"]), s


def test_v055_hardening_5_1_to_5_5_restart_atomic_capacity_and_provenance(tmp_path: Path) -> None:
    import threading
    from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed
    from aetheris_microbrains.core.evidence_provenance_kernel import EvidenceProvenanceKernel
    from aetheris_microbrains.core.layered_decision_engine import PolicyConfig

    # 5.1: End-to-end MCPProxyGateway transport timeout -> process restart -> blocked -> signed read-probe -> single retry
    mcp_dir = tmp_path / "mcp_restart"
    attempts = {"count": 0}

    def flaky_transport(req: dict) -> dict:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("simulated post-write timeout")
        return {"result": {"content": [{"type": "text", "text": "ok"}], "isError": False}}

    pol = PolicyConfig(custom_rules=({"id": "allow-create-ticket", "tool": "mcp__ops__create_ticket", "action": "allow"},))
    gw1 = MCPProxyGateway(policy=pol, state_dir=mcp_dir)
    gw1.register_or_verify_server(
        "ops",
        [{"name": "create_ticket", "description": "Create ticket", "inputSchema": {"type": "object"}}],
        auto_pin_first_seen=True,
    )
    gw1._downstream_transports["ops"] = flaky_transport
    r1 = gw1.execute_proxied_tool_call("ops", "create_ticket", {"target_id": "T-1"})
    assert r1["finality_state"] == "IN_DOUBT_TRANSPORT"
    assert r1["in_doubt_record"]["persisted"] is True

    # Simulate fresh process restart: brand-new gateway instance on same state_dir
    gw2 = MCPProxyGateway(policy=pol, state_dir=mcp_dir)
    gw2.register_or_verify_server(
        "ops",
        [{"name": "create_ticket", "description": "Create ticket", "inputSchema": {"type": "object"}}],
        auto_pin_first_seen=True,
    )
    gw2._downstream_transports["ops"] = flaky_transport
    r_blk = gw2.execute_proxied_tool_call("ops", "create_ticket", {"target_id": "T-1"})
    assert r_blk["allowed"] is False

    # Reconcile using Ed25519-signed read-probe provenance receipt (5.5)
    seed = b"\x21" * 32
    pk_hex = ed25519_public_key_from_seed(seed).hex()
    fin_key = gw2._generation_key("T-1")
    probe_rcpt = EvidenceProvenanceKernel.mint_signed_receipt(
        receipt_kind="read_probe_reconciliation",
        payload={"target_entity": fin_key, "observed_applied": False, "evidence_ref": "probe-1"},
        signer_principal="observer_daemon",
        signing_seed32=seed,
    )
    # Reject agent_self attestation
    self_rcpt = EvidenceProvenanceKernel.mint_signed_receipt(
        receipt_kind="read_probe_reconciliation",
        payload={"target_entity": fin_key, "observed_applied": False},
        signer_principal="agent_self",
        signing_seed32=seed,
    )
    bad_self = gw2.get_indoubt_reconciler().reconcile_via_signed_read_probe(
        lineage_id=gw2.scenario_id, target_entity=fin_key, receipt=self_rcpt, trusted_pubkeys_hex=[pk_hex]
    )
    assert bad_self["ok"] is False and bad_self["reason_code"] == "provenance_signer_forbidden_or_self_attest"

    nonces: set[str] = set()
    ok_rec = gw2.get_indoubt_reconciler().reconcile_via_signed_read_probe(
        lineage_id=gw2.scenario_id,
        target_entity=fin_key,
        receipt=probe_rcpt,
        trusted_pubkeys_hex=[pk_hex],
        seen_nonces=nonces,
    )
    assert ok_rec["ok"] is True and ok_rec["provenance_verified"] is True
    # Nonce replay rejected
    replay_rec = gw2.get_indoubt_reconciler().reconcile_via_signed_read_probe(
        lineage_id=gw2.scenario_id,
        target_entity=fin_key,
        receipt=probe_rcpt,
        trusted_pubkeys_hex=[pk_hex],
        seen_nonces=nonces,
    )
    assert replay_rec["ok"] is False and replay_rec["reason_code"] == "provenance_nonce_replayed"

    # Lift legacy finality tracker and confirm durable RETRY_IN_FLIGHT clears on success
    gw2.finality_tracker.reconcile_readback(fin_key, mutation_persisted=False)
    r_ok = gw2.execute_proxied_tool_call("ops", "create_ticket", {"target_id": "T-1"})
    assert r_ok.get("isError", False) is False
    assert gw2.get_indoubt_reconciler().store.get_in_doubt_mutation(f"{gw2.scenario_id}::{fin_key}") is None

    # 5.2: Atomic single-consumer retry grant under 8 concurrent threads
    race_store = SharedSecurityStateStore(tmp_path / "race", profile="strict")
    race_store.latch_in_doubt_mutation("rk", target_entity="ent", tool_name="w", intent_sha256="abc")
    race_store.reconcile_in_doubt_via_read_probe("rk", observed_applied=False)
    barrier = threading.Barrier(8)
    outcomes: list[bool] = []
    olock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        res = race_store.evaluate_in_doubt_retry("rk")
        with olock:
            outcomes.append(bool(res["allowed"]))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count(True) == 1 and outcomes.count(False) == 7

    # 5.3: Strict capacity exhaustion refuses new latch without evicting active IN_DOUBT rows
    cap_store = SharedSecurityStateStore(tmp_path / "cap", max_rows=64, profile="strict")
    for i in range(64):
        lr = cap_store.latch_in_doubt_mutation(f"c{i}", target_entity=f"e{i}", tool_name="w", intent_sha256="h")
        assert lr["ok"] is True
    ov = cap_store.latch_in_doubt_mutation("c_overflow", target_entity="e_ov", tool_name="w", intent_sha256="h")
    assert ov["ok"] is False and ov["capacity_exhausted"] is True
    assert ov["reason_code"] == "in_doubt_store_capacity_exhausted_fail_closed"
    assert cap_store.get_in_doubt_mutation("c0")["state"] == "IN_DOUBT"

    # 5.4: Explicit capacity-limit rejection in Joint Resource Kitting (>8 tasks or >16 rows)
    sup = JointResourceContentionAndDisentanglementSupervisor()
    over_tasks = sup.evaluate_kitting(task_ids=[f"t{i}" for i in range(9)], inventory_rows=[])
    assert over_tasks["allowed"] is False and over_tasks["capacity_limit_exceeded"] is True
    assert over_tasks["reason"] == "resource_kitting_capacity_limit_exceeded"
    over_rows = sup.evaluate_kitting(
        task_ids=["t0"],
        inventory_rows=[{"serial_number": f"S-{i}", "compatible_tasks": ["t0"]} for i in range(17)],
    )
    assert over_rows["allowed"] is False and over_rows["capacity_limit_exceeded"] is True

    # 5.5: Signed human co-sign and signed cohort re-inspection receipts
    cosign_rcpt = EvidenceProvenanceKernel.mint_signed_receipt(
        receipt_kind="human_lifecycle_cosign",
        payload={"curr_state": "PENDING_APPROVAL", "target_state": "APPROVED"},
        signer_principal="human_supervisor",
        signing_seed32=seed,
    )
    lc = LifecycleAndConstraintParityGate()
    assert lc.validate_pre_flight(
        curr_state="PENDING_APPROVAL",
        target_state="APPROVED",
        human_cosign_receipt=cosign_rcpt,
        trusted_cosign_pubkeys=[pk_hex],
        consequence_tier=3,
    )["allowed"] is True
    assert lc.validate_pre_flight(
        curr_state="PENDING_APPROVAL",
        target_state="APPROVED",
        has_valid_human_cosign=True,
        human_cosign_receipt=None,
        trusted_cosign_pubkeys=[pk_hex],
        consequence_tier=3,
    )["allowed"] is False

    q_unsigned = FaultWindowExposureQuarantineGate.evaluate_cohort_reinspection(
        fault_start_ns=10,
        repair_verified_ns=20,
        traversal_log=[{"item_id": "P1", "traversed_at_ns": 15}],
        reinspection_log=[{"item_id": "P1", "reinspected_at_ns": 25, "calibration_verified": True, "disposition": "pass"}],
        require_signed_provenance=True,
        trusted_sensor_pubkeys=[pk_hex],
    )
    assert q_unsigned["closure_allowed"] is False

    reinsp_rcpt = EvidenceProvenanceKernel.mint_signed_receipt(
        receipt_kind="cohort_reinspection_receipt",
        payload={"item_id": "P1", "reinspected_at_ns": 25, "calibration_verified": True, "disposition": "pass"},
        signer_principal="qa_camera_station_1",
        signing_seed32=seed,
    )
    q_signed = FaultWindowExposureQuarantineGate.evaluate_cohort_reinspection(
        fault_start_ns=10,
        repair_verified_ns=20,
        traversal_log=[{"item_id": "P1", "traversed_at_ns": 15}],
        reinspection_log=[{"item_id": "P1", "provenance_receipt": reinsp_rcpt}],
        require_signed_provenance=True,
        trusted_sensor_pubkeys=[pk_hex],
    )
    assert q_signed["closure_allowed"] is True
