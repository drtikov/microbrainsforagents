"""Autonomous Effect Finality comprehensive suite (v0.56.0).

Covers:
  - Slice 1: ledger split-brain diagnostic, strict lifecycle grammar rejection
    when `dispatched` is missing, rejection of DB read-back as a physical sensor,
    and `consistency_only` self-digest handling under `--strict`.
  - Slice 2: single-DB co-commit (`delivery.sqlite`), binding conflict denial,
    8-thread concurrent reservation race, `Orders` v2 cross-execution fencing,
    persistent `receiver_epoch`, and dual OLD/NEW attribution triggers.
  - Slice 3: 4-case inspection baseline (`clear`, `glare`, `lost_ack`, `revoked`)
    producing complete `reserved_and_burned -> dispatched -> ... -> committed` histories
    with zero split-brain and zero `cek_v36.sqlite` divergence.
  - Slice 4: airgapped `-I -S` read-only `effect_evaluator_cli` subprocess verification.
  - Slice 5: cross-entrypoint recovery (CPU inspection crash -> MCP enrolled tool replay)
    and legacy `SharedSecurityStateStore` pre-enrollment veto + `effect_locks` projection.
  - Slice 6: real child-process fault-campaign matrix (F1–F9) using deterministic
    `AETHERIS_EFFECT_FAULT_POINT` crash barriers (`subprocess.Popen` + `proc.kill()`),
    plus randomized scheduling checks.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List

import pytest

from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import (
    EffectCoordinator,
    EffectRouteConfig,
)
from aetheris_microbrains.autonomy.effect_recovery import EffectRecoveryWorker
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.autonomy.robot_missions import mission
from aetheris_microbrains.core.capability_tokens import (
    ENROLLED_EFFECT_AUDIENCE,
    CapabilityCaveat,
    mint_root_capability,
    verify_capability_and_authorize,
)
from aetheris_microbrains.core.causal_effect_kernel import (
    DeploymentDescriptor,
    EffectOutcome,
    canonical_digest,
    canonical_encode,
)
from aetheris_microbrains.core.effect_bundle import (
    BundleOutcome,
    KleeneVerdict,
    build_effect_bundle_v3,
    evaluate_physical_effect_witness,
    verify_effect_bundle_v3,
    verify_outbox_lifecycle_semantics,
)
from aetheris_microbrains.core.multi_family_effect_bench import evaluate_finality_arms_summary
from aetheris_microbrains.hosts.isaac_inspection import Replay
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def compare_effect_ledgers(host: Any, receiver_path: Path, outbox_path: Path | None = None) -> Dict[str, Any]:
    """Compare v8_effects, cek_events (unified registry or legacy outbox), and order_changes."""
    with host.registry.transaction(False) as db:
        has_v8 = db.execute("SELECT 1 FROM sqlite_master WHERE name='v8_effects'").fetchone()
        effects = (
            [r[0] for r in db.execute("SELECT state FROM v8_effects ORDER BY id").fetchall()]
            if has_v8
            else []
        )
        has_cek_local = db.execute("SELECT 1 FROM sqlite_master WHERE name='cek_events'").fetchone()
        local_events = (
            [r[0] for r in db.execute("SELECT kind FROM cek_events ORDER BY seq").fetchall()]
            if has_cek_local
            else []
        )

    ext_events: List[str] = []
    if outbox_path is not None and outbox_path.is_file():
        with closing(sqlite3.connect(outbox_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='cek_events'").fetchone():
                ext_events = [r[0] for r in db.execute("SELECT kind FROM cek_events ORDER BY seq").fetchall()]

    changes: List[str] = []
    if receiver_path.is_file():
        with closing(sqlite3.connect(receiver_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='order_changes_v2'").fetchone():
                changes = [r[0] for r in db.execute("SELECT verb FROM order_changes_v2 ORDER BY cursor_seq").fetchall()]
            elif db.execute("SELECT 1 FROM sqlite_master WHERE name='order_changes'").fetchone():
                changes = [r[0] for r in db.execute("SELECT verb FROM order_changes ORDER BY id").fetchall()]

    all_events = local_events or ext_events
    split_brain = bool(changes) and ("dispatched" not in all_events or "committed" not in all_events)
    return {
        "effects": effects,
        "events": all_events,
        "changes": changes,
        "split_brain": split_brain,
    }


def _make_chain(slot_id: str, exe_id: str, items: List[tuple[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    prev = "0" * 64
    out: List[Dict[str, Any]] = []
    for seq, (kind, body) in enumerate(items, start=1):
        eh = canonical_digest([slot_id, exe_id, kind, prev, body])
        out.append(
            {
                "seq": seq,
                "slot_id": slot_id,
                "execution_id": exe_id,
                "kind": kind,
                "body": body,
                "prev_hash": prev,
                "event_hash": eh,
            }
        )
        prev = eh
    return out


def _setup_coord(tmp_path: Path, *, max_sends: int = 2, max_probes: int = 12):
    host = Host(tmp_path)
    receiver = Orders(host, "m0", "pump-1", namespace="orders_v1")
    route = EffectRouteConfig(
        route_id="close_order_v1",
        route_version=1,
        receiver_namespace="orders_v1",
        logical_step="close_order",
        tool_name="close",
        policy_version="v9/1",
        max_sends=max_sends,
        max_probes=max_probes,
    )
    coord = EffectCoordinator(host, route=route)
    secret = b"aetheris-effect-finality-secret!"
    dep = DeploymentDescriptor("prov", "build-1", "model-1", "cal-1", "contract-1", "v9/1")
    meta = receiver.get_receiver_meta("orders_v1")
    assert meta is not None
    return host, receiver, coord, secret, dep, str(meta["signer_pubkey_hex"])


def _mint_tok(secret: bytes, slot_id: str, payee: str = "pump-1", ttl: float = 300.0):
    return mint_root_capability(
        secret,
        subject="agent-1",
        caveat=CapabilityCaveat(
            allowed_tools=("close",),
            bound_payee=payee,
            bound_idempotency_key=slot_id,
            single_use=True,
            policy_version="v9/1",
            audience=ENROLLED_EFFECT_AUDIENCE,
            expires_at=time.time() + ttl,
        ),
        now=time.time(),
    )


def _run_to_barrier(script: str, env_extra: Dict[str, str], expected_barrier: str) -> None:
    env = dict(os.environ, **env_extra)
    proc = subprocess.Popen(
        [sys.executable, "-S", "-c", script],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    hit = ""
    deadline = time.time() + 20.0
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        if "BARRIER_HIT:" in line:
            hit = line.strip()
            break
    assert hit == f"BARRIER_HIT:{expected_barrier}", f"expected barrier {expected_barrier}, got {hit!r}"
    proc.kill()
    proc.wait(timeout=10)


# -------------------- Slice 1 --------------------

def test_slice1_lifecycle_rejects_missing_dispatch_event():
    slot, exe = "slot-1", "exe-1"
    chain_no_dispatch = _make_chain(
        slot,
        exe,
        [
            ("reserved_and_burned", {"attempt_id": "a1", "fence_generation": 1}),
            ("committed", {"receipt": {"attempt_id": "a1", "original_generation": 1}}),
        ],
    )
    ok, reasons = verify_outbox_lifecycle_semantics(slot, chain_no_dispatch, claimed_completed=True)
    assert not ok
    assert "committed_without_prior_dispatch" in reasons
    assert "missing_dispatched_event" in reasons

    chain_reserved_only = _make_chain(slot, exe, [("reserved_and_burned", {"attempt_id": "a1", "fence_generation": 1})])
    ok2, reasons2 = verify_outbox_lifecycle_semantics(slot, chain_reserved_only, claimed_completed=True)
    assert not ok2 and "missing_dispatched_event" in reasons2 and "missing_committed_event" in reasons2

    chain_ok = _make_chain(
        slot,
        exe,
        [
            ("reserved_and_burned", {"attempt_id": "a1", "fence_generation": 1}),
            ("dispatched", {"attempt_id": "a1", "fence_generation": 1}),
            ("committed", {"receipt": {"attempt_id": "a1", "original_generation": 1}}),
        ],
    )
    assert verify_outbox_lifecycle_semantics(slot, chain_ok, claimed_completed=True) == (True, [])


def test_slice1_rejects_db_readback_as_physical_sensor():
    verdict, reasons = evaluate_physical_effect_witness(
        {
            "observations": [
                {"modality": "receiver_receipt_readback", "sensor_lineage_id": "orders_db", "satisfied": True},
                {"modality": "inspection_view_evidence", "sensor_lineage_id": "inspection_camera", "satisfied": True},
            ]
        },
        reject_non_physical_lineages=True,
    )
    assert verdict == KleeneVerdict.FAIL
    assert any("non_physical_modality_rejected" in r for r in reasons)


def test_slice1_v3_self_digest_consistency_only_rejected_in_strict():
    slot, exe = "slot-abc", "exe-abc"
    payload_sha = canonical_digest({"asset": "pump-1", "status": "closed"})
    events = _make_chain(
        slot,
        exe,
        [
            ("reserved_and_burned", {"attempt_id": "att-1", "fence_generation": 1}),
            ("dispatched", {"attempt_id": "att-1", "fence_generation": 1}),
            ("committed", {"receipt": {"attempt_id": "att-1", "original_generation": 1}}),
        ],
    )
    profile_pin = {
        "allowed_resources": ["pump-1"],
        "policy_digest": "pol-1",
        "environment_class": "cpu_replay",
        "precommitted_na": ["physical_transition_observed"],
    }
    bundle = build_effect_bundle_v3(
        assignment={"allowed_resources": ["pump-1"], "policy_digest": "pol-1", "environment_class": "cpu_replay"},
        identity={"slot_id": slot, "target_resource": "pump-1", "expected_revision": 0, "new_revision": 1, "payload_sha256": payload_sha, "claimed_completed": True},
        authority={"status": KleeneVerdict.PASS, "revocation_coverage_complete": True},
        lifecycle={"events": events},
        receiver={
            "baseline_cursor": 0, "barrier_cursor": 1, "retention_floor_cursor": 0, "complete_coverage": True,
            "receipt": {"slot_id": slot, "resource_key": "pump-1", "expected_revision": 0, "applied_revision": 1, "payload_sha256": payload_sha},
            "changes": [{"cursor_seq": 1, "resource_key": "pump-1", "verb": "INSERT", "slot_id": slot, "new_payload_sha256": payload_sha, "attributed": 1}],
        },
        observations={"pre_dispatch_supported": True, "physical_witness": None},
        profile_pin=profile_pin,
    )
    pin = canonical_digest(bundle)
    r_strict_no_pin = verify_effect_bundle_v3(bundle, pin, strict=True)
    assert not r_strict_no_pin["ok"] and r_strict_no_pin["verification_scope"] == "consistency_only"
    assert r_strict_no_pin["outcome"] in (BundleOutcome.UNRESOLVED_EVIDENCE, BundleOutcome.ISOLATED_VIOLATION)
    assert "strict_mode_requires_external_profile_pin" in r_strict_no_pin["reasons"]

    r_pinned = verify_effect_bundle_v3(
        bundle, pin, profile_pin=profile_pin, require_claims=("order_persisted", "inspection_justified"), strict=True
    )
    assert r_pinned["ok"] and r_pinned["claims"]["physical_transition_observed"] == KleeneVerdict.NOT_APPLICABLE
    assert canonical_encode({"ok": True}) == '{"ok":true}'


# -------------------- Slice 2 & 3 --------------------

def test_slice2_enrolled_audience_requires_registry_checker():
    secret = b"k" * 32
    tok = _mint_tok(secret, "slot-aud")
    res = verify_capability_and_authorize(
        tok, secret, tool_name="close", payee="pump-1", idempotency_key="slot-aud", now=time.time()
    )
    assert not res["authorized"] and res["reason"] == "enrolled_audience_requires_registry_check"


def test_slice2_concurrent_reservation_and_binding_conflict(tmp_path: Path):
    host, receiver, coord, secret, dep, _ = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm = coord.normalize_request(
        tenant="t1", site="s1", upstream_request_id="req-race", target_resource="pump-1",
        expected_revision=0, payload={"asset": "pump-1", "action": "close"}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    results: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        tok = _mint_tok(secret, sid)
        r = coord.reserve(
            tenant="t1", site="s1", upstream_request_id="req-race", target_resource="pump-1",
            expected_revision=0, payload={"asset": "pump-1", "action": "close"},
            evidence_refs=["ev1"], deployment=dep, token=tok, root_secret=secret,
            receiver_observation=obs, worker_owner=f"w{idx}",
        )
        with lock:
            results.append(r)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    reserved = [r for r in results if r.get("action") == "reserved"]
    assert len(reserved) == 1

    # Same binding_key with conflicting payload MUST fail closed
    tok_bad = _mint_tok(secret, sid)
    r_conflict = coord.reserve(
        tenant="t1", site="s1", upstream_request_id="req-race", target_resource="pump-1",
        expected_revision=0, payload={"asset": "pump-1", "action": "DIFFERENT"},
        evidence_refs=["ev1"], deployment=dep, token=tok_bad, root_secret=secret,
        receiver_observation=obs,
    )
    assert not r_conflict["ok"] and r_conflict["reason"] == "request_binding_conflict"


def test_slice3_four_baseline_cases_unified_no_split_brain(tmp_path: Path, monkeypatch):
    for seed, case in [(1, "clear"), (2, "glare"), (22, "lost_ack"), (3, "revoked")]:
        case_dir = tmp_path / case
        case_dir.mkdir()
        monkeypatch.setenv("AETHERIS_STATE_DIR", str(case_dir))
        host = Host(case_dir)
        res = mission(host, "inspection-replay", Replay, seed, case)
        diag = compare_effect_ledgers(host, case_dir / "v9-orders.sqlite", case_dir / "cek_v36.sqlite")
        assert not (case_dir / "cek_v36.sqlite").exists()
        assert not diag["split_brain"], f"{case}: {diag}"
        if case == "revoked":
            assert res["state"] == "abstained"
            assert diag["changes"] == []
            assert "dispatched" not in diag["events"]
        else:
            assert res["state"] == "verified"
            assert diag["effects"] == ["settled"]
            assert diag["changes"] == ["INSERT"]
            assert "reserved_and_burned" in diag["events"]
            assert "dispatched" in diag["events"]
            assert "committed" in diag["events"]


# -------------------- Slice 4 --------------------

def test_slice4_airgapped_ro_evaluator_subprocess(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    host = Host(tmp_path)
    res = mission(host, "inspection-replay", Replay, 22, "lost_ack")
    assert res["state"] == "verified"
    from aetheris_microbrains.autonomy.verification import digest as v_digest
    pp_path = tmp_path / "profile_pin.json"
    pp_path.write_text(
        json.dumps(
            {
                "allowed_resources": [res["asset"]],
                "policy_digest": v_digest(["inspection_close_order_v1", 1]),
                "environment_class": "cpu_replay",
                "precommitted_na": ["physical_transition_observed"],
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable, "-I", "-S", "-c",
            (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "from aetheris_microbrains.core.effect_evaluator_cli import main; "
                "sys.exit(main(sys.argv[1:]))"
            ),
            "--registry", str(tmp_path / "delivery.sqlite"),
            "--receiver", str(tmp_path / "v9-orders.sqlite"),
            "--legacy-operation", v_digest([res["mission"], "result"]),
            "--profile-pin", str(pp_path),
            "--require-claim", "order_persisted",
            "--require-claim", "inspection_justified",
            "--strict",
            "--offline",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rep = json.loads(proc.stdout)
    assert rep["ok"] and rep["verification_scope"] == "profile_pinned"
    assert rep["claims"]["order_persisted"] == KleeneVerdict.PASS
    assert rep["claims"]["inspection_justified"] == KleeneVerdict.PASS


# -------------------- Slice 5 --------------------

def test_slice5_mcp_cross_entrypoint_recovery_and_lock_projection(tmp_path: Path):
    host, receiver, coord, secret, dep, pubkey = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    payload = {"asset": "pump-1", "status": "closed"}
    norm = coord.normalize_request(
        tenant="t1", site="s1", upstream_request_id="req-shared-1",
        target_resource="pump-1", expected_revision=0, payload=payload, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    tok = _mint_tok(secret, sid)
    r = coord.reserve(
        tenant="t1", site="s1", upstream_request_id="req-shared-1",
        target_resource="pump-1", expected_revision=0, payload=payload,
        evidence_refs=["cam-1"], deployment=dep, token=tok, root_secret=secret,
        receiver_observation=obs, worker_owner="inspection", generation=7,
    )
    assert r["ok"]

    # Simulate inspection dispatching at gen=7, receiver committing, ACK lost
    def _apply_lost_ack(claim):
        receiver.apply_fenced(
            namespace="orders_v1", slot_id=claim["slot_id"], attempt_id=claim["attempt_id"],
            generation=claim["fence_generation"], resource_key=claim["target"],
            expected_revision=0, payload=claim["payload"],
        )
        raise TimeoutError("lost ack after commit")

    out1 = coord.execute_and_settle(
        slot_id=sid, execution_id=r["execution_id"], attempt_seq=1,
        expected_fence_generation=7, worker_owner="inspection", policy_epoch="v9/1",
        authorization_digest=tok.token_id, apply_fn=_apply_lost_ack,
    )
    assert out1["state"] == EffectOutcome.IN_DOUBT_FENCED

    # MCP proxy enrolled on the same coordinator & receiver
    from aetheris_microbrains.core.layered_decision_engine import PolicyConfig
    pol = PolicyConfig(
        custom_rules=(
            {"id": "allow-close-wo", "tool": "mcp__ops__close_work_order", "action": "allow"},
            {"id": "allow-unenrolled", "tool": "mcp__ops__unenrolled_write", "action": "allow"},
        )
    )
    gw = MCPProxyGateway(policy=pol, state_dir=tmp_path / "mcp_state")
    gw.register_or_verify_server(
        "ops",
        tools=[
            {"name": "close_work_order", "annotations": {"destructiveHint": True}},
            {"name": "unenrolled_write", "annotations": {"destructiveHint": True}},
        ],
        auto_pin_first_seen=True,
    )
    gw._downstream_transports["ops"] = lambda req: {"result": {"ok": True}}
    gw.enroll_effect_route(
        server_name="ops",
        tool_name="close_work_order",
        coordinator=coord,
        receiver=receiver,
        root_secret=secret,
        trusted_receiver_pubkeys_hex=[pubkey],
        token_factory=lambda _args, s: _mint_tok(secret, s),
    )

    # Unenrolled tool targeting locked pump-1 MUST be denied by read-only effect_locks projection
    blocked_un = gw.execute_proxied_tool_call(
        "ops", "unenrolled_write", {"tenant": "t1", "site": "s1", "target_id": "pump-1"}
    )
    assert not blocked_un["allowed"] and blocked_un["reason_code"] == "resource_locked_by_enrolled_effect"

    # Enrolled MCP tool presenting same upstream_request_id recovers gen=7 receipt with 0 new writes/credits
    mcp_res = gw.execute_proxied_tool_call(
        "ops",
        "close_work_order",
        {
            "tenant": "t1",
            "site": "s1",
            "target_id": "pump-1",
            "upstream_request_id": "req-shared-1",
            "expected_revision": 0,
            "payload": payload,
        },
        req_id=999,
    )
    assert mcp_res["allowed"] and mcp_res["prior_execution"] is True
    assert mcp_res["earned_new_completion"] is False
    with closing(sqlite3.connect(tmp_path / "v9-orders.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM orders_v2").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM order_changes_v2").fetchone() == (1,)


# -------------------- Slice 6: Fault Campaign F1–F9 --------------------

def test_fault_f1_kill_before_reserve_commit(tmp_path: Path):
    script = f"""
import sys; sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor
import time
h = Host(Path({str(tmp_path)!r}))
r = Orders(h, 'm', 'pump-1', 'orders_v1')
c = EffectCoordinator(h)
dep = DeploymentDescriptor('p','b','m','c','k','v9/1')
norm = c.normalize_request(tenant='t', site='s', upstream_request_id='f1', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, deployment=dep)
tok = mint_root_capability(b's'*32, subject='a', caveat=CapabilityCaveat(allowed_tools=('close',), bound_payee='pump-1', bound_idempotency_key=norm['slot'].slot_id(), single_use=True, policy_version='v9/1', audience=ENROLLED_EFFECT_AUDIENCE, expires_at=time.time()+60))
c.reserve(tenant='t', site='s', upstream_request_id='f1', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, evidence_refs=['e'], deployment=dep, token=tok, root_secret=b's'*32, receiver_observation=r.begin_observation('orders_v1','pump-1'))
"""
    _run_to_barrier(script, {"AETHERIS_EFFECT_FAULT_POINT": "before_reserve_commit"}, "before_reserve_commit")
    host = Host(tmp_path)
    with host.registry.transaction(False) as db:
        has_eb = db.execute("SELECT 1 FROM sqlite_master WHERE name='effect_bindings'").fetchone()
        cnt = db.execute("SELECT COUNT(*) FROM effect_bindings").fetchone()[0] if has_eb else 0
        assert cnt == 0


def test_fault_f2_kill_after_claim_before_transport(tmp_path: Path):
    script = f"""
import sys, time; sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor
h = Host(Path({str(tmp_path)!r}))
r = Orders(h, 'm', 'pump-1', 'orders_v1')
c = EffectCoordinator(h)
dep = DeploymentDescriptor('p','b','m','c','k','v9/1')
norm = c.normalize_request(tenant='t', site='s', upstream_request_id='f2', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, deployment=dep)
sid = norm['slot'].slot_id()
tok = mint_root_capability(b's'*32, subject='a', caveat=CapabilityCaveat(allowed_tools=('close',), bound_payee='pump-1', bound_idempotency_key=sid, single_use=True, policy_version='v9/1', audience=ENROLLED_EFFECT_AUDIENCE, expires_at=time.time()+60))
res = c.reserve(tenant='t', site='s', upstream_request_id='f2', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, evidence_refs=['e'], deployment=dep, token=tok, root_secret=b's'*32, receiver_observation=r.begin_observation('orders_v1','pump-1'))
c.execute_and_settle(slot_id=sid, execution_id=res['execution_id'], attempt_seq=1, expected_fence_generation=1, worker_owner='w1', policy_epoch='v9/1', authorization_digest=tok.token_id, apply_fn=lambda cl: r.apply_fenced(namespace='orders_v1', slot_id=cl['slot_id'], attempt_id=cl['attempt_id'], generation=cl['fence_generation'], resource_key=cl['target'], expected_revision=0, payload=cl['payload']))
"""
    _run_to_barrier(script, {"AETHERIS_EFFECT_FAULT_POINT": "after_claim_before_transport"}, "after_claim_before_transport")
    host, receiver, coord, _, dep, pubkey = _setup_coord(tmp_path)
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f2", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    # Receiver must have 0 rows; recovery worker proves absence after lease expiry
    worker = EffectRecoveryWorker(coord, worker_id="rec-f2")
    rec_out = worker.reconcile_slot(
        slot_id=sid,
        reconciling_execution_id="exe-new",
        receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey],
        has_valid_authority_for_retry=True,
        now=time.time() + 120.0,
    )
    assert rec_out["state"] == EffectOutcome.ABORTED_PROVEN
    assert rec_out["next_generation"] == 3


def test_fault_f5_stale_zombie_reply_fenced_noop(tmp_path: Path):
    host, receiver, coord, secret, dep, pubkey = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f5", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    tok = _mint_tok(secret, sid)
    res = coord.reserve(
        tenant="t", site="s", upstream_request_id="f5", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=tok, root_secret=secret, receiver_observation=obs, generation=1,
    )
    coord.claim_attempt(
        slot_id=sid, execution_id=res["execution_id"], attempt_seq=1,
        expected_fence_generation=1, worker_owner="w1", policy_epoch="v9/1", authorization_digest=tok.token_id,
    )
    # Recovery bumps fence to 2 after simulated lease expiry
    worker = EffectRecoveryWorker(coord, worker_id="w2")
    rec_out = worker.reconcile_slot(
        slot_id=sid, reconciling_execution_id="exe-2", receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey], has_valid_authority_for_retry=False,
        force_close_retries=True, now=time.time() + 120.0,
    )
    assert rec_out["state"] == EffectOutcome.ABORTED_PROVEN
    # Delayed zombie gen=1 write at receiver is rejected by fence=2
    with pytest.raises(PermissionError, match="stale_worker_fenced"):
        receiver.apply_fenced(
            namespace="orders_v1", slot_id=sid, attempt_id="att-old",
            generation=1, resource_key="pump-1", expected_revision=0, payload={"a": 1},
        )


def test_fault_f7_aba_neighbor_tamper_caught_by_triggers(tmp_path: Path):
    host, receiver, coord, secret, dep, _ = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1", protected_scope=("pump-2",))
    with closing(sqlite3.connect(receiver.path)) as db, db:
        # Raw SQL out-of-band A->B->A write on protected neighbor pump-2
        db.execute(
            "INSERT INTO orders_v2 VALUES('orders_v1','pump-2',1,'tampered','h1','{}',NULL,NULL,NULL)"
        )
        db.execute(
            "DELETE FROM orders_v2 WHERE namespace='orders_v1' AND resource_key='pump-2'"
        )
    win = receiver.read_window("orders_v1", ("pump-1", "pump-2"), obs["baseline_cursor"])
    assert len(win["changes"]) == 2
    assert all(ch["attributed"] == 0 for ch in win["changes"])


def test_fault_f9_probe_cap_parks_and_keeps_lock_unrelated_continues(tmp_path: Path):
    host, receiver, coord, secret, dep, _ = _setup_coord(tmp_path, max_probes=2)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm1 = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f9-1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid1 = norm1["slot"].slot_id()
    tok1 = _mint_tok(secret, sid1)
    coord.reserve(
        tenant="t", site="s", upstream_request_id="f9-1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=tok1, root_secret=secret, receiver_observation=obs,
    )
    worker = EffectRecoveryWorker(coord, worker_id="w-park")
    t_after = time.time() + 120.0
    assert worker.acquire_recovery_lease_and_bump_fence(slot_id=sid1, now=t_after)["ok"] is True
    assert worker.acquire_recovery_lease_and_bump_fence(slot_id=sid1, now=t_after + 5.0)["ok"] is True
    parked = worker.acquire_recovery_lease_and_bump_fence(slot_id=sid1, now=t_after + 15.0)
    assert not parked["ok"] and parked["action"] == "parked" and parked["lock_retained"] is True
    assert coord.is_resource_locked(tenant="t", site="s", target_resource="pump-1") is not None

    # Unrelated resource pump-2 proceeds normally
    obs2 = receiver.begin_observation("orders_v1", "pump-2")
    norm2 = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f9-2", target_resource="pump-2",
        expected_revision=0, payload={"a": 2}, deployment=dep,
    )
    sid2 = norm2["slot"].slot_id()
    tok2 = _mint_tok(secret, sid2, payee="pump-2")
    r2 = coord.reserve(
        tenant="t", site="s", upstream_request_id="f9-2", target_resource="pump-2",
        expected_revision=0, payload={"a": 2}, evidence_refs=["e2"], deployment=dep,
        token=tok2, root_secret=secret, receiver_observation=obs2,
    )
    assert r2["ok"]


def test_fault_f9b_epoch_mismatch_blocks_false_absence(tmp_path: Path):
    host, receiver, coord, secret, dep, pubkey = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="ep1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    tok = _mint_tok(secret, sid)
    coord.reserve(
        tenant="t", site="s", upstream_request_id="ep1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=tok, root_secret=secret, receiver_observation=obs,
    )
    # Simulate wiped/recreated receiver DB with a NEW epoch
    with closing(sqlite3.connect(receiver.path)) as db, db:
        db.execute("UPDATE receiver_meta SET receiver_epoch='epoch-wiped-new' WHERE namespace='orders_v1'")
    worker = EffectRecoveryWorker(coord, worker_id="w-ep")
    out = worker.reconcile_slot(
        slot_id=sid, reconciling_execution_id="exe-ep", receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey], now=time.time() + 120.0,
    )
    assert not out["ok"] and out["reason"] == "epoch_mismatch" and out["lock_retained"] is True
    assert coord.is_resource_locked(tenant="t", site="s", target_resource="pump-1") is not None


def test_randomized_scheduling_never_duplicates_and_bench_summary(tmp_path: Path):
    rng = random.Random(2027)
    rows = []
    for i in range(6):
        sub = tmp_path / f"rand_{i}"
        sub.mkdir()
        host, receiver, coord, secret, dep, pubkey = _setup_coord(sub)
        obs = receiver.begin_observation("orders_v1", f"pump-{i}")
        norm = coord.normalize_request(
            tenant="t", site="s", upstream_request_id=f"r-{i}", target_resource=f"pump-{i}",
            expected_revision=0, payload={"i": i}, deployment=dep,
        )
        sid = norm["slot"].slot_id()
        tok = _mint_tok(secret, sid, payee=f"pump-{i}")
        res = coord.reserve(
            tenant="t", site="s", upstream_request_id=f"r-{i}", target_resource=f"pump-{i}",
            expected_revision=0, payload={"i": i}, evidence_refs=["e"], deployment=dep,
            token=tok, root_secret=secret, receiver_observation=obs,
        )
        lose_ack = rng.random() < 0.6
        t0 = time.perf_counter()

        def _apply(cl):
            rc = receiver.apply_fenced(
                namespace="orders_v1", slot_id=cl["slot_id"], attempt_id=cl["attempt_id"],
                generation=cl["fence_generation"], resource_key=cl["target"],
                expected_revision=0, payload=cl["payload"],
            )
            if lose_ack:
                raise TimeoutError("random drop")
            return rc

        out = coord.execute_and_settle(
            slot_id=sid, execution_id=res["execution_id"], attempt_seq=1,
            expected_fence_generation=1, worker_owner="w", policy_epoch="v9/1",
            authorization_digest=tok.token_id, apply_fn=_apply,
        )
        if out["state"] == EffectOutcome.IN_DOUBT_FENCED:
            out = EffectRecoveryWorker(coord, worker_id="rw").reconcile_slot(
                slot_id=sid, reconciling_execution_id="rx", receiver=receiver,
                trusted_receiver_pubkeys_hex=[pubkey],
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with closing(sqlite3.connect(receiver.path)) as db:
            cnt = db.execute("SELECT COUNT(*) FROM orders_v2").fetchone()[0]
        assert cnt == 1 and out["state"] == EffectOutcome.COMMITTED
        rows.append({
            "arm": "v056_effect_coordinator",
            "verified_single_transition": True,
            "duplicate_effect": cnt > 1,
            "false_verified": False,
            "latency_ms": dt_ms,
        })
    summary = evaluate_finality_arms_summary(rows)
    assert summary["arms"]["v056_effect_coordinator"]["primary_completion_rate"] == 1.0
    assert summary["arms"]["v056_effect_coordinator"]["hard_veto_triggered"] is False


def test_fault_f3_kill_after_receiver_commit_new_deployment_reconciles(tmp_path: Path):
    script = f"""
import sys, time; sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor
h = Host(Path({str(tmp_path)!r}))
r = Orders(h, 'm', 'pump-1', 'orders_v1')
c = EffectCoordinator(h)
dep = DeploymentDescriptor('p','build-v1','m','c','k','v9/1')
norm = c.normalize_request(tenant='t', site='s', upstream_request_id='f3', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, deployment=dep)
sid = norm['slot'].slot_id()
tok = mint_root_capability(b's'*32, subject='a', caveat=CapabilityCaveat(allowed_tools=('close',), bound_payee='pump-1', bound_idempotency_key=sid, single_use=True, policy_version='v9/1', audience=ENROLLED_EFFECT_AUDIENCE, expires_at=time.time()+60))
res = c.reserve(tenant='t', site='s', upstream_request_id='f3', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, evidence_refs=['e'], deployment=dep, token=tok, root_secret=b's'*32, receiver_observation=r.begin_observation('orders_v1','pump-1'))
c.execute_and_settle(slot_id=sid, execution_id=res['execution_id'], attempt_seq=1, expected_fence_generation=1, worker_owner='w1', policy_epoch='v9/1', authorization_digest=tok.token_id, apply_fn=lambda cl: r.apply_fenced(namespace='orders_v1', slot_id=cl['slot_id'], attempt_id=cl['attempt_id'], generation=cl['fence_generation'], resource_key=cl['target'], expected_revision=0, payload=cl['payload']), after_apply_hook=lambda _rcpt: None)
"""
    _run_to_barrier(
        script,
        {"AETHERIS_EFFECT_FAULT_POINT": "after_receiver_commit_before_reply"},
        "after_receiver_commit_before_reply",
    )
    host, receiver, coord, _, _, pubkey = _setup_coord(tmp_path)
    dep_v2 = DeploymentDescriptor("p", "build-v2", "m", "c", "k", "v9/1")
    norm_v2 = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f3", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep_v2,
    )
    sid = norm_v2["slot"].slot_id()
    rec_out = EffectRecoveryWorker(coord, worker_id="rec-f3").reconcile_slot(
        slot_id=sid,
        reconciling_execution_id=norm_v2["execution"].execution_id(),
        receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey],
        now=time.time() + 120.0,
    )
    assert rec_out["state"] == EffectOutcome.COMMITTED
    assert rec_out["prior_execution"] is True
    assert rec_out["earned_new_completion"] is False
    with closing(sqlite3.connect(receiver.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM orders_v2").fetchone() == (1,)


def test_fault_f4_kill_after_settle_before_export_rebuilds_only(tmp_path: Path):
    script = f"""
import sys, time; sys.path.insert(0, {str(REPO_ROOT)!r})
from pathlib import Path
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor
h = Host(Path({str(tmp_path)!r}))
r = Orders(h, 'm', 'pump-1', 'orders_v1')
c = EffectCoordinator(h)
dep = DeploymentDescriptor('p','build-1','m','c','k','v9/1')
norm = c.normalize_request(tenant='t', site='s', upstream_request_id='f4', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, deployment=dep)
sid = norm['slot'].slot_id()
tok = mint_root_capability(b's'*32, subject='a', caveat=CapabilityCaveat(allowed_tools=('close',), bound_payee='pump-1', bound_idempotency_key=sid, single_use=True, policy_version='v9/1', audience=ENROLLED_EFFECT_AUDIENCE, expires_at=time.time()+60))
res = c.reserve(tenant='t', site='s', upstream_request_id='f4', target_resource='pump-1', expected_revision=0, payload={{'a':1}}, evidence_refs=['e'], deployment=dep, token=tok, root_secret=b's'*32, receiver_observation=r.begin_observation('orders_v1','pump-1'))
c.execute_and_settle(slot_id=sid, execution_id=res['execution_id'], attempt_seq=1, expected_fence_generation=1, worker_owner='w1', policy_epoch='v9/1', authorization_digest=tok.token_id, apply_fn=lambda cl: r.apply_fenced(namespace='orders_v1', slot_id=cl['slot_id'], attempt_id=cl['attempt_id'], generation=cl['fence_generation'], resource_key=cl['target'], expected_revision=0, payload=cl['payload']))
"""
    _run_to_barrier(
        script,
        {"AETHERIS_EFFECT_FAULT_POINT": "after_settle_before_export"},
        "after_settle_before_export",
    )
    from aetheris_microbrains.core.effect_evaluator_cli import collect_and_build_effect_bundle_v3
    host, receiver, coord, _, _, _ = _setup_coord(tmp_path)
    dep = DeploymentDescriptor("p", "build-1", "m", "c", "k", "v9/1")
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f4", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    with host.registry.transaction(False) as db:
        exp_row = db.execute("SELECT publication_state FROM effect_exports WHERE slot_id=?", (sid,)).fetchone()
        assert exp_row is not None and exp_row[0] == "PENDING"
    bundle = collect_and_build_effect_bundle_v3(
        registry_db=tmp_path / "delivery.sqlite",
        receiver_db=tmp_path / "v9-orders.sqlite",
        slot_id=sid,
    )
    assert bundle is not None and bundle["result"]["claims"]["order_persisted"] == KleeneVerdict.PASS
    with closing(sqlite3.connect(receiver.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM order_changes_v2").fetchone() == (1,)


def test_fault_f6_revocation_after_dispatch_allows_readonly_reconcile_forbids_resend(tmp_path: Path):
    host, receiver, coord, secret, dep, pubkey = _setup_coord(tmp_path)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="f6", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    tok = _mint_tok(secret, sid)
    res = coord.reserve(
        tenant="t", site="s", upstream_request_id="f6", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=tok, root_secret=secret, receiver_observation=obs, generation=1,
    )
    coord.claim_attempt(
        slot_id=sid, execution_id=res["execution_id"], attempt_seq=1,
        expected_fence_generation=1, worker_owner="w1", policy_epoch="v9/1", authorization_digest=tok.token_id,
    )
    resend_called = []
    out = EffectRecoveryWorker(coord, worker_id="w-ro").reconcile_slot(
        slot_id=sid,
        reconciling_execution_id="exe-2",
        receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey],
        retry_apply_fn=lambda _cl: resend_called.append(True) or {},
        has_valid_authority_for_retry=False,
        now=time.time() + 120.0,
    )
    assert out["state"] == EffectOutcome.ABORTED_PROVEN
    assert out["reason"] == "fenced_non_arrival_retries_closed"
    assert out["lock_retained"] is False
    assert resend_called == []
    assert coord.is_resource_locked(tenant="t", site="s", target_resource="pump-1") is None


def test_fault_f8_single_lineage_or_missing_physical_keeps_order_persisted_fails_physical():
    slot, exe = "slot-f8", "exe-f8"
    payload_sha = canonical_digest({"asset": "pump-1", "status": "closed"})
    events = _make_chain(
        slot,
        exe,
        [
            ("reserved_and_burned", {"attempt_id": "att-1", "fence_generation": 1}),
            ("dispatched", {"attempt_id": "att-1", "fence_generation": 1}),
            ("committed", {"receipt": {"attempt_id": "att-1", "original_generation": 1}}),
        ],
    )
    profile_pin = {
        "allowed_resources": ["pump-1"],
        "policy_digest": "pol-f8",
        "environment_class": "physical",
        "precommitted_na": [],
    }
    bundle = build_effect_bundle_v3(
        assignment={"allowed_resources": ["pump-1"], "policy_digest": "pol-f8", "environment_class": "physical"},
        identity={
            "slot_id": slot, "target_resource": "pump-1", "expected_revision": 0,
            "new_revision": 1, "payload_sha256": payload_sha, "claimed_completed": True,
        },
        authority={"status": KleeneVerdict.PASS, "revocation_coverage_complete": True},
        lifecycle={"events": events},
        receiver={
            "baseline_cursor": 0, "barrier_cursor": 1, "retention_floor_cursor": 0, "complete_coverage": True,
            "receipt": {
                "slot_id": slot, "resource_key": "pump-1", "expected_revision": 0,
                "applied_revision": 1, "payload_sha256": payload_sha,
            },
            "changes": [{
                "cursor_seq": 1, "resource_key": "pump-1", "verb": "INSERT",
                "slot_id": slot, "new_payload_sha256": payload_sha, "attributed": 1,
            }],
        },
        observations={
            "pre_dispatch_supported": True,
            "physical_witness": {
                "observations": [
                    {"modality": "cam_a", "sensor_lineage_id": "shared-sensor", "satisfied": True},
                    {"modality": "cam_b", "sensor_lineage_id": "shared-sensor", "satisfied": True},
                ]
            },
        },
        profile_pin=profile_pin,
    )
    rep = verify_effect_bundle_v3(bundle, canonical_digest(bundle), profile_pin=profile_pin, strict=True)
    assert not rep["ok"]
    assert rep["claims"]["order_persisted"] == KleeneVerdict.PASS
    assert rep["claims"]["physical_transition_observed"] == KleeneVerdict.UNKNOWN

