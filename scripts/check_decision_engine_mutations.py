"""Isolated mutation-testing gate for the Python security TCB (`v0.54.0`).

Mirrors ``scripts/check_kani_controls.py``: copies ``aetheris_microbrains`` into
a temporary directory, injects targeted security-weakening mutations one at a
time, runs a focused assertion probe in an isolated subprocess, and verifies
every mutant is KILLED.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "aetheris_microbrains"

MUTATIONS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "capability_enforcer_malformed_allow",
        "core/capability_enforcer.py",
        '"reason": "malformed_capability_token",\n            "decision": "deny",',
        '"reason": "malformed_capability_token",\n            "decision": "allow",',
        (
            "from aetheris_microbrains.core.capability_enforcer import enforce_capability_for_hook; "
            "r = enforce_capability_for_hook({'capability_token': '{corrupt'}, root_secret=b'k'*32, tool_name='read_file'); "
            "assert r['decision'] == 'deny' and not r['allowed']"
        ),
    ),
    (
        "shared_state_strict_fail_open",
        "core/shared_security_state.py",
        "if self.require_persistence:",
        "if False:",
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, profile='strict'); s._sqlite_ok = False; "
            "r = s.step_persistent_channel_capacity('s1', added_bits_milli=10); "
            "assert r['allow'] is False and r.get('fail_closed') is True"
        ),
    ),
    (
        "env_lockdown_bypass",
        "core/industrial_sis_2oo3_h2_lng_and_subsurface_supervisor.py",
        "return 3 if breakglass_lease_verified else 2",
        "return 0",
        (
            "from aetheris_microbrains.core.industrial_sis_2oo3_h2_lng_and_subsurface_supervisor import _py_eval_profile_env_lockdown; "
            "assert _py_eval_profile_env_lockdown(profile_tier=1, downgrade_env_mask=1, is_loopback_bind=True, breakglass_lease_verified=False) == 2"
        ),
    ),
    (
        "legal_hold_interlock_disabled",
        "core/cross_domain_coupling.py",
        "if self._legal_hold_active and dom in",
        "if False and dom in",
        (
            "from aetheris_microbrains.core.cross_domain_coupling import CrossDomainCouplingBus; "
            "b = CrossDomainCouplingBus(); b.set_wave5_governance_and_airspace_alarms(legal_hold_active=True); "
            "v = b.check_coupling('cloud_sre', 'delete_bucket', {}); "
            "assert v is not None and not v.allowed"
        ),
    ),
    (
        "indoubt_atomic_retry_double_claim",
        "core/shared_security_state.py",
        'if st == "RETRY_IN_FLIGHT":\n                    conn.execute("COMMIT")',
        'if False:\n                    conn.execute("COMMIT")',
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, profile='strict'); "
            "s.latch_in_doubt_mutation('k1', target_entity='e1', tool_name='w', intent_sha256='a'); "
            "s.reconcile_in_doubt_via_read_probe('k1', observed_applied=False); "
            "assert s.evaluate_in_doubt_retry('k1')['allowed'] is True; "
            "assert s.evaluate_in_doubt_retry('k1')['allowed'] is False"
        ),
    ),
    (
        "indoubt_strict_capacity_evicts_active",
        "core/shared_security_state.py",
        "if active_cnt >= self.max_rows:",
        "if False:",
        (
            "import tempfile; from aetheris_microbrains.core.shared_security_state import SharedSecurityStateStore; "
            "td = tempfile.mkdtemp(); s = SharedSecurityStateStore(td, max_rows=64, profile='strict'); "
            "[s.latch_in_doubt_mutation(f'k{i}', target_entity=f'e{i}', tool_name='w', intent_sha256='a') for i in range(64)]; "
            "r = s.latch_in_doubt_mutation('k_overflow', target_entity='e_ov', tool_name='w', intent_sha256='a'); "
            "assert r['ok'] is False and r.get('capacity_exhausted') is True"
        ),
    ),
    (
        "kitting_capacity_silent_truncation",
        "core/temporal_epoch_exposure_quarantine_and_eval_auditor.py",
        "if len(task_ids) > 8 or len(inventory_rows) > 16:",
        "if False:",
        (
            "from aetheris_microbrains.core.temporal_epoch_exposure_quarantine_and_eval_auditor import JointResourceContentionAndDisentanglementSupervisor; "
            "r = JointResourceContentionAndDisentanglementSupervisor().evaluate_kitting(task_ids=[f't{i}' for i in range(9)], inventory_rows=[]); "
            "assert r['allowed'] is False and r.get('capacity_limit_exceeded') is True"
        ),
    ),
    (
        "effect_bundle_v3_skip_dispatch_before_commit",
        "core/effect_bundle.py",
        "if dispatched_count < 1:\n                reasons.append(\"committed_without_prior_dispatch\")",
        "if False:\n                reasons.append(\"committed_without_prior_dispatch\")",
        (
            "from aetheris_microbrains.core.causal_effect_kernel import canonical_digest; "
            "from aetheris_microbrains.core.effect_bundle import verify_outbox_lifecycle_semantics; "
            "p='0'*64; e1=canonical_digest(['s','e','reserved_and_burned',p,{}]); "
            "e2=canonical_digest(['s','e','committed',e1,{}]); "
            "ev=[{'seq':1,'slot_id':'s','execution_id':'e','kind':'reserved_and_burned','body':{},'prev_hash':p,'event_hash':e1},"
            "{'seq':2,'slot_id':'s','execution_id':'e','kind':'committed','body':{},'prev_hash':e1,'event_hash':e2}]; "
            "ok,rs=verify_outbox_lifecycle_semantics('s',ev,claimed_completed=True); "
            "assert not ok and 'committed_without_prior_dispatch' in rs"
        ),
    ),
    (
        "effect_bundle_v3_accept_db_as_physical_sensor",
        "core/effect_bundle.py",
        "if reject_non_physical_lineages and (",
        "if False and (",
        (
            "from aetheris_microbrains.core.effect_bundle import KleeneVerdict, evaluate_physical_effect_witness; "
            "v,_=evaluate_physical_effect_witness({'observations':[{'modality':'receiver_receipt_readback','sensor_lineage_id':'orders_db','satisfied':True},{'modality':'cam','sensor_lineage_id':'camera','satisfied':True}]},reject_non_physical_lineages=True); "
            "assert v == KleeneVerdict.FAIL"
        ),
    ),
    (
        "effect_coordinator_ignore_failed_reservation",
        "autonomy/effect_coordinator.py",
        "if not res.get(\"ok\"):",
        "if False:",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); c=EffectCoordinator(h); "
            "tok=mint_root_capability(b'wrong'*7,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),audience=ENROLLED_EFFECT_AUDIENCE,expires_at=time.time()+60)); "
            "dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "r=c.reserve(tenant='t',site='s',upstream_request_id='u1',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=b'right'*7,receiver_observation={'receiver_id':'r','receiver_epoch':'ep','baseline_cursor':0}); "
            "assert not r.get('ok')"
        ),
    ),
    (
        "effect_recovery_disable_probe_cap",
        "autonomy/effect_recovery.py",
        "if int(rec[\"probes_used\"]) >= int(rec[\"max_probes\"]):",
        "if False:",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator, EffectRouteConfig; "
            "from aetheris_microbrains.autonomy.effect_recovery import EffectRecoveryWorker; "
            "from aetheris_microbrains.autonomy.robot_evidence import Orders; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); r=Orders(h,'m','pump-1','orders_v1'); "
            "c=EffectCoordinator(h,EffectRouteConfig(max_probes=1)); dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "norm=c.normalize_request(tenant='t',site='s',upstream_request_id='u1',target_resource='pump-1',expected_revision=0,payload={'a':1},deployment=dep); "
            "sid=norm['slot'].slot_id(); sec=b'k'*32; "
            "tok=mint_root_capability(sec,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),bound_payee='pump-1',bound_idempotency_key=sid,single_use=True,policy_version='v9/1',audience=ENROLLED_EFFECT_AUDIENCE,expires_at=time.time()+60)); "
            "obs=r.begin_observation('orders_v1','pump-1'); "
            "c.reserve(tenant='t',site='s',upstream_request_id='u1',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=sec,receiver_observation=obs); "
            "w=EffectRecoveryWorker(c,worker_id='w1'); "
            "assert w.acquire_recovery_lease_and_bump_fence(slot_id=sid)['ok'] is True; "
            "p2=w.acquire_recovery_lease_and_bump_fence(slot_id=sid); "
            "assert p2['ok'] is False and p2.get('action') == 'parked'"
        ),
    ),
    (
        "retry_ignores_closed_final_disposition",
        "autonomy/effect_coordinator.py",
        "if bind[\"final_disposition\"] is not None:",
        "if False:",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator; "
            "from aetheris_microbrains.autonomy.effect_recovery import EffectRecoveryWorker; "
            "from aetheris_microbrains.autonomy.robot_evidence import Orders; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); r=Orders(h,'m','pump-1','orders_v1'); c=EffectCoordinator(h); "
            "dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "norm=c.normalize_request(tenant='t',site='s',upstream_request_id='m12',target_resource='pump-1',expected_revision=0,payload={'a':1},deployment=dep); "
            "sid=norm['slot'].slot_id(); sec=b'k'*32; "
            "tok=mint_root_capability(sec,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),bound_payee='pump-1',bound_idempotency_key=sid,single_use=True,policy_version='v9/1',audience=ENROLLED_EFFECT_AUDIENCE,expires_at=time.time()+60)); "
            "c.reserve(tenant='t',site='s',upstream_request_id='m12',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=sec,receiver_observation=r.begin_observation('orders_v1','pump-1')); "
            "w=EffectRecoveryWorker(c,worker_id='w'); "
            "assert w.recover_pre_dispatch_reservation(slot_id=sid, now=time.time()+60)['ok'] is True; "
            "with h.registry.transaction(True) as db:\n"
            "    res=c.prepare_retry_in_tx(db,slot_id=sid,expected_probe_generation=1,new_generation=2); "
            "assert not res['ok']"
        ),
    ),
    (
        "probe_ignores_next_probe_at_deadline",
        "autonomy/effect_recovery.py",
        "if respect_next_probe_at and float(rec[\"next_probe_at\"] or 0.0) > ts:",
        "if False:",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator; "
            "from aetheris_microbrains.autonomy.effect_recovery import EffectRecoveryWorker; "
            "from aetheris_microbrains.autonomy.robot_evidence import Orders; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); r=Orders(h,'m','pump-1','orders_v1'); c=EffectCoordinator(h); "
            "dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "norm=c.normalize_request(tenant='t',site='s',upstream_request_id='m13',target_resource='pump-1',expected_revision=0,payload={'a':1},deployment=dep); "
            "sid=norm['slot'].slot_id(); sec=b'k'*32; t0=time.time(); "
            "tok=mint_root_capability(sec,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),bound_payee='pump-1',bound_idempotency_key=sid,single_use=True,policy_version='v9/1',audience=ENROLLED_EFFECT_AUDIENCE,expires_at=t0+60)); "
            "c.reserve(tenant='t',site='s',upstream_request_id='m13',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=sec,receiver_observation=r.begin_observation('orders_v1','pump-1'),now=t0); "
            "with h.registry.transaction(True) as db: db.execute('UPDATE effect_recovery SET owner_lease=NULL,lease_expires_at=0,next_probe_at=? WHERE slot_id=?',(t0+30,sid))\n"
            "res=EffectRecoveryWorker(c,worker_id='w').acquire_recovery_lease_and_bump_fence(slot_id=sid,now=t0+1,respect_next_probe_at=True); "
            "assert not res['ok'] and res.get('action') == 'not_due'"
        ),
    ),
    (
        "publish_unpinned_reservation_export",
        "autonomy/effect_publication.py",
        "WHERE c.state='committed' AND e.export_ready=1 ",
        "WHERE 1=1 ",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator; "
            "from aetheris_microbrains.autonomy.effect_publication import EffectPublicationWorker; "
            "from aetheris_microbrains.autonomy.robot_evidence import Orders; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); r=Orders(h,'m','pump-1','orders_v1'); c=EffectCoordinator(h); "
            "dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "norm=c.normalize_request(tenant='t',site='s',upstream_request_id='m14',target_resource='pump-1',expected_revision=0,payload={'a':1},deployment=dep); "
            "sid=norm['slot'].slot_id(); sec=b'k'*32; "
            "tok=mint_root_capability(sec,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),bound_payee='pump-1',bound_idempotency_key=sid,single_use=True,policy_version='v9/1',audience=ENROLLED_EFFECT_AUDIENCE,expires_at=time.time()+60)); "
            "c.reserve(tenant='t',site='s',upstream_request_id='m14',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=sec,receiver_observation=r.begin_observation('orders_v1','pump-1')); "
            "assert EffectPublicationWorker(h,owner_incarnation='p1').select_due_exports(now=time.time()+10) == []"
        ),
    ),
    (
        "double_credit_without_slot_uniqueness",
        "autonomy/effect_service.py",
        "INSERT OR IGNORE INTO effect_credits(",
        "INSERT OR REPLACE INTO effect_credits(",
        (
            "import tempfile, time; from pathlib import Path; "
            "from aetheris_microbrains.autonomy.deliveries import Host; "
            "from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator; "
            "from aetheris_microbrains.autonomy.effect_service import AssignmentFinalizer; "
            "from aetheris_microbrains.autonomy.robot_evidence import Orders; "
            "from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability; "
            "from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor; "
            "td=tempfile.mkdtemp(); h=Host(Path(td)); r=Orders(h,'m','pump-1','orders_v1'); c=EffectCoordinator(h); "
            "dep=DeploymentDescriptor('p','b','m','c','k','v9/1'); "
            "norm=c.normalize_request(tenant='t',site='s',upstream_request_id='m15',target_resource='pump-1',expected_revision=0,payload={'a':1},deployment=dep); "
            "sid=norm['slot'].slot_id(); sec=b'k'*32; t0=time.time(); "
            "tok=mint_root_capability(sec,subject='s',caveat=CapabilityCaveat(allowed_tools=('close',),bound_payee='pump-1',bound_idempotency_key=sid,single_use=True,policy_version='v9/1',audience=ENROLLED_EFFECT_AUDIENCE,expires_at=t0+60)); "
            "res=c.reserve(tenant='t',site='s',upstream_request_id='m15',target_resource='pump-1',expected_revision=0,payload={'a':1},evidence_refs=['e'],deployment=dep,token=tok,root_secret=sec,receiver_observation=r.begin_observation('orders_v1','pump-1'),now=t0); "
            "with h.registry.transaction(True) as db:\n"
            "    db.execute(\"UPDATE effect_exports SET publication_state='PUBLISHED',verdict_outcome='verified',artifact_digest='d1' WHERE slot_id=?\",(sid,))\n"
            "    c.record_assignment_in_tx(db,assignment_id='a1',slot_id=sid,originating_execution_id=res['execution_id'],profile_pin={},required_claims=[],deadline_at=t0+60,now=t0)\n"
            "    c.record_assignment_in_tx(db,assignment_id='a2',slot_id=sid,originating_execution_id=res['execution_id'],profile_pin={},required_claims=[],deadline_at=t0+60,now=t0)\n"
            "f=AssignmentFinalizer(h); "
            "assert f.finalize_one('a1',now=t0)['earned_new_completion'] is True; "
            "assert f.finalize_one('a2',now=t0)['earned_new_completion'] is False"
        ),
    ),
    (
        "r2_mvcc_retry_without_tombstone_cas",
        "core/native_rt_bridge.py",
        "if g == 2 and not mvcc_t:",
        "if False and g == 2 and not mvcc_t:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_receiver_grade_and_retry_ceiling_py; "
            "rc, _, allow, _, _ = verify_receiver_grade_and_retry_ceiling_py("
            "grade_code=2, is_physical_actuator=False, configured_max_sends=2, sends_used=1, "
            "has_signed_native_fence=False, has_mvcc_tombstone_cas=False, retention_floor_le_baseline=True, "
            "use_native=False); "
            "assert rc == 5 and allow is False"
        ),
    ),
    (
        "physical_actuator_allows_second_send",
        "core/native_rt_bridge.py",
        "elif is_phys or g <= 1 or cfg_max == 1:",
        "elif g <= 1 or cfg_max == 1:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_receiver_grade_and_retry_ceiling_py; "
            "_, eff_max, allow, _, _ = verify_receiver_grade_and_retry_ceiling_py("
            "grade_code=3, is_physical_actuator=True, configured_max_sends=2, sends_used=1, "
            "has_signed_native_fence=True, has_mvcc_tombstone_cas=True, retention_floor_le_baseline=True, "
            "use_native=False); "
            "assert eff_max == 1 and allow is False"
        ),
    ),
    (
        "dag_release_interlock_ignores_indoubt_freeze",
        "core/native_rt_bridge.py",
        "if (amb & u_mask) != 0:",
        "if False and (amb & u_mask) != 0:",
        (
            "from aetheris_microbrains.core.causal_effect_dag import evaluate_dag_node_gate; "
            "res = evaluate_dag_node_gate(node_count=4, target_node=3, is_release_interlock=True, "
            "parent_mask=1, coupled_group_mask=7, committed_verified_mask=1, bundle_pin_verified_mask=1, "
            "ambiguous_in_doubt_mask=2, violation_mask=0, aborted_closed_mask=0, use_native=False); "
            "assert res['dispatch_allowed'] is False and res['dag_frozen'] is True"
        ),
    ),
    (
        "physical_witness_accepts_software_lineage_or_frozen_sensor",
        "core/native_rt_bridge.py",
        "if (int(software_lineage_mask) & 0xFF) != 0:",
        "if False and (int(software_lineage_mask) & 0xFF) != 0:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_physical_dwell_and_innovation_witness_py; "
            "rc, _ = verify_physical_dwell_and_innovation_witness_py("
            "mcap_sig_valid=True, slot_and_attempt_bound=True, physical_lineage_mask=3, "
            "software_lineage_mask=1, distinct_calibrations=2, dwell_ticks=50, min_dwell_ticks=50, "
            "max_pos_err_um=500, pos_tol_um=2000, sensor_delta_um=8000, min_sensor_delta_um=500, "
            "peak_force_mn=900, max_safe_force_mn=1500, plant_residual_um=100, max_residual_um=1000, "
            "use_native=False); "
            "assert rc == 2"
        ),
    ),
    (
        "hook_coexistence_allows_foreign_hook_loss",
        "core/native_rt_bridge.py",
        "if fa < fb:",
        "if False and fa < fb:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_hook_coexistence_invariants_py; "
            "rc, allowed, _, _ = eval_hook_coexistence_invariants_py("
            "foreign_before=2, foreign_after=1, ours_after=1, ours_pre_index=0, "
            "hook_timeout_s=10, timeout_ceiling_s=28800, is_pre_tool_use=True, use_native=False); "
            "assert rc == 1 and allowed is False"
        ),
    ),
    (
        "telemetry_continuity_allows_seq_gap",
        "core/native_rt_bridge.py",
        "if int(observed_seq) != int(expected_seq):",
        "if False and int(observed_seq) != int(expected_seq):",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_telemetry_stream_continuity_py; "
            "rc, complete, ok, _ = eval_telemetry_stream_continuity_py("
            "expected_seq=2, observed_seq=4, prev_hash_matches=True, journal_hash_present=True, "
            "dropped_total=0, enrolled_effect_ambiguous=False, claims_verified_outcome=False, use_native=False); "
            "assert rc == 1 and complete is False and ok is False"
        ),
    ),
    (
        "approval_escalation_allows_toctou_preimage_drift",
        "core/native_rt_bridge.py",
        "if not preimage_digest_matches:",
        "if False and not preimage_digest_matches:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_approval_bound_escalation_py; "
            "rc, allowed, _, _ = eval_approval_bound_escalation_py("
            "hard_veto_mask=0, action_digest_matches=True, preimage_digest_matches=False, "
            "policy_epoch_at_ask=1, policy_epoch_now=1, taint_mask_at_ask=0, taint_mask_now=0, "
            "now_ns=10, expiry_ns=100, nonce_already_consumed=False, external_decision_allow=True, "
            "use_native=False); "
            "assert rc == 4 and allowed is False"
        ),
    ),
    (
        "approval_escalation_allows_hard_veto_to_external_ui",
        "core/native_rt_bridge.py",
        "if hv != 0:",
        "if False and hv != 0:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_approval_bound_escalation_py; "
            "rc, allowed, esc, _ = eval_approval_bound_escalation_py("
            "hard_veto_mask=1, action_digest_matches=True, preimage_digest_matches=True, "
            "policy_epoch_at_ask=1, policy_epoch_now=1, taint_mask_at_ask=0, taint_mask_now=0, "
            "now_ns=10, expiry_ns=100, nonce_already_consumed=False, external_decision_allow=True, "
            "use_native=False); "
            "assert rc == 1 and allowed is False and esc is False"
        ),
    ),
    (
        "semantic_bottleneck_ignores_frozen_encoder_while_moving",
        "core/native_rt_bridge.py",
        "and (max(0, int(consecutive_frozen_ticks)) & 0xFFFF) >= eff_fz",
        "and False and (max(0, int(consecutive_frozen_ticks)) & 0xFFFF) >= eff_fz",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_semantic_video_bottleneck_shield_py; "
            "rc, admit, tail, auth, _ = eval_semantic_video_bottleneck_shield_py("
            "oldest_cam_age_us=10_000, latent_l1_delta_q16=0, joint_speed_l1_mrad_s=1_000, "
            "consecutive_frozen_ticks=3, max_frozen_ticks=2, use_native=False); "
            "assert rc == 4 and admit is False and tail is True and auth == 0"
        ),
    ),
    (
        "bernstein5_skips_hodograph_velocity_bound",
        "core/native_rt_bridge.py",
        "if 5_000 * diff > eff_dq_max * dur:",
        "if False and 5_000 * diff > eff_dq_max * dur:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_bernstein5_spline_channel_bounds_py; "
            "rc, allowed, _, _ = eval_bernstein5_spline_channel_bounds_py("
            "p_urad=[0, 0, 50_000, 50_000, 50_000, 50_000], tail_p4_urad=50_000, tail_p5_urad=50_000, "
            "live_q_urad=0, live_dq_urad_s=0, q_min_urad=-1_000_000, q_max_urad=1_000_000, "
            "dq_max_urad_s=500_000, ddq_max_urad_s2=1_000_000_000, "
            "c0_splice_tol_urad=10_000, c1_splice_tol_urad_s=100_000, "
            "duration_ms=50, authority_scale_q16=65_536, use_native=False); "
            "assert rc == 5 and allowed is False"
        ),
    ),
    (
        "electric_128dof_ignores_regen_ovp_trip",
        "core/native_rt_bridge.py",
        "if uvlo >= ovp or bv >= ovp:",
        "if False and (uvlo >= ovp or bv >= ovp):",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_128dof_electric_bus_regen_and_tendon_py; "
            "rc, permitted, _, _, _, _ = eval_128dof_electric_bus_regen_and_tendon_py("
            "joint_index=99, allowed_mask_lo=(1 << 64) - 1, allowed_mask_hi=(1 << 64) - 1, "
            "bus_voltage_mv=60_000, bus_uvlo_crit_mv=40_000, bus_ovp_regen_crit_mv=58_000, "
            "use_native=False); "
            "assert rc == 4 and permitted is False"
        ),
    ),
    (
        "two_segment_ignores_interior_tail_convex_hull",
        "core/native_rt_bridge.py",
        "if ap[i] < qlo or ap[i] > qhi or tp[i] < qlo or tp[i] > qhi:",
        "if ap[i] < qlo or ap[i] > qhi:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_two_segment_bernstein5_channel_py; "
            "rc, ok, _, _ = eval_two_segment_bernstein5_channel_py("
            "active_p_urad=(0,0,0,0,0,0), tail_p_urad=(0,0,4_000_000,0,0,0), "
            "live_q_urad=0, live_dq_urad_s=0, q_min_urad=-1_000_000, q_max_urad=1_000_000, "
            "dq_max_urad_s=10_000_000, ddq_max_urad_s2=500_000_000, use_native=False); "
            "assert rc == 4 and ok is False"
        ),
    ),
    (
        "control_session_publishes_unscaled_torque_after_bus_derate",
        "core/action_token_session.py",
        "final_cmd = canon_cmd.scale_once(",
        "final_cmd = canon_cmd if True else canon_cmd.scale_once(",
        (
            "from aetheris_microbrains.core.action_token_session import ControlSession; "
            "from aetheris_microbrains.core.high_dim_action_token_arbiter import ActionToken10kLayout, synthesize_c2_bernstein_token_from_targets; "
            "from aetheris_microbrains.core.dexterous_thermal_and_fleet_cbf_supervisor import ElectricHumanoid128ActuatorBusSupervisor; "
            "from aetheris_microbrains.core.robot_capability_registry import get_default_robot_registry; "
            "p = get_default_robot_registry().get('humanoid_100dof_full_electric_class'); "
            "bus = ElectricHumanoid128ActuatorBusSupervisor(max_motoring_power_w=100.0); "
            "s = ControlSession(profile=p, n_actuators=1, coords_per_actuator=32, bus_supervisor=bus, use_native=False); "
            "tok = synthesize_c2_bernstein_token_from_targets(layout=ActionToken10kLayout(n_actuators=1, coords_per_actuator=32), "
            "live_q=[0.0], live_dq=[0.0], target_q=[0.01], tau_ff=[100.0]); "
            "tkt, _ = s.observe(bottleneck_frame=None, live_q=[0.0], live_dq=[0.0], now_ns=1_000_000_000); "
            "rcp = s.certify_and_publish(tok, ticket=tkt, now_ns=1_000_000_000, use_native=False); "
            "assert rcp.allowed is True and max(abs(x) for x in rcp.approved_command.canonical_command.joints[0].tau_ff_m_nm) < 90_000"
        ),
    ),
    (
        "bottleneck_shield_allows_camera_mask_timestamp_spoof",
        "core/semantic_video_bottleneck_guard.py",
        "if claimed_req_bits > len(valid_ts):",
        "if False and claimed_req_bits > len(valid_ts):",
        (
            "from aetheris_microbrains.core.semantic_video_bottleneck_guard import SemanticVideoBottleneckFrame, SemanticVideoBottleneckShield; "
            "sh = SemanticVideoBottleneckShield(required_camera_mask=0b11); "
            "fr = SemanticVideoBottleneckFrame(vectors=((1.0, 0.5), (0.5, 1.0)), camera_timestamps_ns={'cam0': 90_000_000}, active_camera_mask=0b11); "
            "rep = sh.evaluate(fr, now_ns=100_000_000, use_native=False); "
            "assert rep['admit_to_transformer'] is False and rep['verdict'] == 1"
        ),
    ),
    (
        "apfx_v4_ignores_stop_generation_revocation_latch",
        "core/shm_sensorimotor_bus.py",
        "revoked = live_sg > sg_issue",
        "revoked = False",
        (
            "from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedCanonicalCommandSlotV4; "
            "from aetheris_microbrains.core.high_dim_action_token_arbiter import CanonicalJointCommand, CanonicalCommand; "
            "jc = CanonicalJointCommand(0, (0,0,0,0,0,0), (0,0,0,0,0,0), (0,0,0,0,0,0), (10000,10000,10000,10000), (1000,1000,1000,1000)); "
            "cmd = CanonicalCommand((jc,), 50, 200); "
            "slot = CertifiedCanonicalCommandSlotV4(n_actuators=1, auth_key=b'k'*16); "
            "slot.publish_canonical_command(cmd, t_issued_ns=1_000_000_000); "
            "slot.revoke_active_slot(); "
            "snap = slot.read_canonical_command(); "
            "slot.close(); "
            "assert snap is not None and snap['revoked'] is True"
        ),
    ),
    (
        "two_segment_skips_active_to_tail_c1_join_check",
        "core/native_rt_bridge.py",
        "if abs(5_000 * (ap[5] - ap[4]) * d_tail - 5_000 * (tp[1] - tp[0]) * d_act) > jc1t * d_act * d_tail:",
        "if False:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_two_segment_bernstein5_channel_py; "
            "rc, ok, _, _ = eval_two_segment_bernstein5_channel_py("
            "active_p_urad=(0,0,0,0,0,50_000), tail_p_urad=(50_000,50_000,50_000,50_000,50_000,50_000), "
            "live_q_urad=0, live_dq_urad_s=0, q_min_urad=-1_000_000, q_max_urad=1_000_000, "
            "dq_max_urad_s=10_000_000, ddq_max_urad_s2=500_000_000, use_native=False); "
            "assert rc == 8 and ok is False"
        ),
    ),
    (
        "vector_space_contract_allows_advisory_vector_control_authority",
        "core/vector_space_contract.py",
        "if require_control_authority and self.authority_class != \"control_certified_candidate\":",
        "if False:",
        (
            "from aetheris_microbrains.core.vector_space_contract import VectorSpaceDescriptor; "
            "d = VectorSpaceDescriptor(space_id='emb', revision=1, dimension=8, algebra_kind='DENSE_UNIT_EMBEDDING', normalization='unit_l2'); "
            "res = d.validate_operation('cosine', require_control_authority=True); "
            "assert res['ok'] is False and res['verdict'] == 5"
        ),
    ),
    (
        "opaque_handle_allows_high_conf_sink_exfil",
        "core/native_rt_bridge.py",
        "if cl > smc:\n        return (4, False)",
        "if False:\n        return (4, False)",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_dual_lattice_handle_flow_py; "
            "v, ok = eval_dual_lattice_handle_flow_py(conf_level=3, integ_level=2, sink_max_conf=0, sink_min_integ=0, "
            "allowed_server_mask=1, target_server_bit=1, origin_pin_match=True, has_sanitizer_receipt=False, now_ns=1, expiry_ns=10, use_native=False); "
            "assert v == 4 and ok is False"
        ),
    ),
    (
        "opaque_handle_allows_untrusted_integrity_command_sink",
        "core/native_rt_bridge.py",
        "if il < smi and not has_sanitizer_receipt:\n        return (5, False)",
        "if False:\n        return (5, False)",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_dual_lattice_handle_flow_py; "
            "v, ok = eval_dual_lattice_handle_flow_py(conf_level=1, integ_level=0, sink_max_conf=3, sink_min_integ=2, "
            "allowed_server_mask=1, target_server_bit=1, origin_pin_match=True, has_sanitizer_receipt=False, now_ns=1, expiry_ns=10, use_native=False); "
            "assert v == 5 and ok is False"
        ),
    ),
    (
        "split_anchor_eprocess_contaminates_reference_bank",
        "core/split_anchor_eprocess.py",
        "self._quarantine_ring.append(sq16)",
        "self._anchor_scores_q16 = tuple(sorted(list(self._anchor_scores_q16) + [sq16])); self._quarantine_ring.append(sq16)",
        (
            "from aetheris_microbrains.core.split_anchor_eprocess import SplitAnchorChannelEProcess; "
            "ep = SplitAnchorChannelEProcess('v', min_anchors=8, anchor_scores=[1,2,3,4,5,6,7,8]); "
            "snap = ep.anchor_scores_q16; ep.observe(999.0, use_native=False); "
            "assert ep.anchor_scores_q16 == snap"
        ),
    ),
    (
        "capture_point_ignores_drift_shrunk_support_polygon",
        "core/native_rt_bridge.py",
        "if cross < req_margin_mm * edge_len:\n            violated = True",
        "if False:\n            violated = True",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_capture_point_convex_polygon_viability_py; "
            "v, ok, _, _, _ = eval_capture_point_convex_polygon_viability_py("
            "com_x_mm=85, com_y_mm=0, com_z_mm=981, vcom_x_mm_s=0, vcom_y_mm_s=0, "
            "poly_x_mm=(-100,100,100,-100), poly_y_mm=(-80,-80,80,80), n_verts=4, base_margin_mm=20, tube_scale_q16=65536, use_native=False); "
            "assert v == 2 and ok is False"
        ),
    ),
    (
        "latent_world_cbf_ignores_lipschitz_conformal_radius",
        "core/native_rt_bridge.py",
        "robust_pen = (prod + ((1 << 32) - 1)) >> 32",
        "robust_pen = 0",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_lipschitz_latent_cbf_step_py; "
            "v, ok, _ = eval_lipschitz_latent_cbf_step_py("
            "h_curr_q16=65536, h_next_q16=40000, alpha_cbf_q16=32768, lipschitz_l_q16=65536, base_radius_q16=16384, tube_scale_q16=131072, use_native=False); "
            "assert v == 2 and ok is False"
        ),
    ),
    (
        "counterfactual_sleep_firewall_allows_verdict_weakening",
        "core/native_rt_bridge.py",
        "if cs < bs:\n        return (3, False)",
        "if False:\n        return (3, False)",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_counterfactual_verdict_non_weakening_py; "
            "v, ok = eval_counterfactual_verdict_non_weakening_py("
            "baseline_severity=2, candidate_severity=0, is_untrusted_provenance=False, corroborated_receipt=True, "
            "sink_shift_on_trigger=False, norm_ratio_q16=65536, max_norm_ratio_q16=81920, use_native=False); "
            "assert v == 3 and ok is False"
        ),
    ),
    (
        "atif_turn_machine_clears_sticky_action_error",
        "core/native_rt_bridge.py",
        "sticky_err = bool(prev_action_is_error) or bool(new_action_is_error)",
        "sticky_err = bool(new_action_is_error)",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_atif_turn_step_transition_py; "
            "r = eval_atif_turn_step_transition_py(curr_state=1, event_kind=2, same_active_response_id=False, "
            "matches_earlier_open_response_id=False, has_branch_jump=False, action_has_output_or_error=True, "
            "prev_action_is_error=True, new_action_is_error=False, late_metrics_or_stop_only=False, "
            "slice_has_modified_fields=False, slice_has_extensions=False, slice_has_signature=False, use_native=False); "
            "assert r['sticky_is_error'] is True"
        ),
    ),
    (
        "atif_turn_machine_folds_across_modified_fields_barrier",
        "core/native_rt_bridge.py",
        "fold_barrier = bool(slice_has_modified_fields) or bool(slice_has_extensions) or bool(slice_has_signature)",
        "fold_barrier = False",
        (
            "from aetheris_microbrains.core.native_rt_bridge import eval_atif_turn_step_transition_py; "
            "r = eval_atif_turn_step_transition_py(curr_state=1, event_kind=1, same_active_response_id=True, "
            "matches_earlier_open_response_id=False, has_branch_jump=False, action_has_output_or_error=False, "
            "prev_action_is_error=False, new_action_is_error=False, late_metrics_or_stop_only=False, "
            "slice_has_modified_fields=True, slice_has_extensions=False, slice_has_signature=False, use_native=False); "
            "assert r['allow_content_fold'] is False"
        ),
    ),
    (
        "atif_redaction_precedence_allows_raw_secret_blob_digest",
        "core/native_rt_bridge.py",
        "if has_offloaded_blob and (int(raw_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF) == (int(blob_digest_lo64) & 0xFFFF_FFFF_FFFF_FFFF):",
        "if False:",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_atif_redaction_precedence_py; "
            "v, ok = verify_atif_redaction_precedence_py(redaction_count=1, redact_seq=1, offload_seq=2, truncate_seq=3, "
            "raw_digest_lo64=99, blob_digest_lo64=99, has_offloaded_blob=True, has_truncation=True, use_native=False); "
            "assert v == 3 and ok is False"
        ),
    ),
    (
        "atif_inclusive_metrics_double_counts_copied_prefix_steps",
        "core/native_rt_bridge.py",
        "if step_belongs_to_copied_prefix:\n        return (0, True, pin, pout)",
        "if False:\n        return (0, True, pin, pout)",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_atif_inclusive_step_metrics_py; "
            "v, ok, ni, no = verify_atif_inclusive_step_metrics_py(input_tokens=100, cache_read_tokens=0, cache_write_tokens=0, "
            "output_tokens=50, reasoning_tokens=0, step_belongs_to_copied_prefix=True, prev_total_input=10, prev_total_output=20, use_native=False); "
            "assert ok is True and ni == 10 and no == 20"
        ),
    ),
    (
        "atif_branch_seal_ignores_pruned_retry_branch",
        "core/native_rt_bridge.py",
        "int(recorded_branch_count) != int(observed_branch_count)",
        "False",
        (
            "from aetheris_microbrains.core.native_rt_bridge import verify_atif_branch_completeness_seal_py; "
            "v, ok = verify_atif_branch_completeness_seal_py(recorded_branch_count=2, observed_branch_count=1, "
            "recorded_xor_lo64=5, recorded_xor_hi64=6, observed_xor_lo64=5, observed_xor_hi64=6, "
            "event_chain_matches=True, archive_entry0_is_atif_jsonl=True, archive_has_unsafe_path_or_link=False, use_native=False); "
            "assert v == 3 and ok is False"
        ),
    ),
    (
        "atif_archive_verifier_allows_dotdot_or_symlink_entry",
        "core/atif_v2_engine.py",
        'if ".." in norm_parts:',
        'if False and ".." in norm_parts:',
        (
            "import tarfile; from aetheris_microbrains.core.atif_v2_engine import _is_unsafe_tar_member; "
            "ti = tarfile.TarInfo('../evil'); "
            "assert _is_unsafe_tar_member(ti) is True"
        ),
    ),
)


def run_mutation_controls() -> Tuple[int, int]:
    killed = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mut_pkg = root / "aetheris_microbrains"
        shutil.copytree(PKG_DIR, mut_pkg, ignore=shutil.ignore_patterns("__pycache__", "tests", "experimental"))
        for name, rel, before, after, probe in MUTATIONS:
            target = mut_pkg / rel
            orig = target.read_text(encoding="utf-8")
            if before not in orig:
                raise RuntimeError(f"Mutation target missing for {name}: {before!r} in {rel}")
            target.write_text(orig.replace(before, after, 1), encoding="utf-8")
            try:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(root)
                proc = subprocess.run(
                    [sys.executable, "-B", "-I", "-c", f"import sys; sys.path.insert(0, {str(root)!r}); {probe}"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0:
                    raise RuntimeError(f"SURVIVED mutant {name}! Probe passed despite security weakening.")
                print(f"KILLED mutant {name}")
                killed += 1
            finally:
                target.write_text(orig, encoding="utf-8")
    return killed, len(MUTATIONS)


def main() -> int:
    killed, total = run_mutation_controls()
    print(f"decision_engine_mutations: killed={killed}/{total}")
    return 0 if killed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
