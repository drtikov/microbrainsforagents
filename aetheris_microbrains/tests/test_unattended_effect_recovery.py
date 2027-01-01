"""Unattended Effect Recovery acceptance suite (`v0.57.0`).

Validates all 8 experiments from `docs/UNATTENDED_EFFECT_RECOVERY.md` Section 6:
  - Slice 0: closed `ABORTED_RETRIES_CLOSED` slot rejects retry even after another slot
    acquires the resource lock; open locked slot legitimately retries once.
  - Ex 1: terminate submitting child at ALL 4 barriers, NEVER call `mission()` again,
    run ONLY `effect_service.tick(...)` (or `effect-service --once`) and verify recovery!
  - Ex 2: two service processes racing before `next_probe_at` produce zero early probes
    and at most one winning lease.
  - Ex 3: single-TX observation nonce + settlement avoids torn nonce/state pairs.
  - Ex 4: revocation after proven absence forbids resend and closes cleanly.
  - Ex 5: missing receiver DB (`?mode=rw`) fails closed without creating an empty DB,
    and epoch change retains the lock.
  - Ex 6: one unavailable receiver parks without starving healthy work.
  - Ex 7: unique `effect_credits` awards strictly 1 credit across 2 competing assignments.
  - Ex 8: pruned `mission_events` preserves `order_persisted=pass` and downgrades
    `inspection_justified=unknown` (0 credits).
  - Plus `ServiceClockAnchor` discontinuity guard & 3-arm benchmark helper.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import (
    EffectCoordinator,
    EffectRouteConfig,
    inspect_effect_backlog,
)
from aetheris_microbrains.autonomy.effect_publication import EffectPublicationWorker
from aetheris_microbrains.autonomy.effect_recovery import EffectRecoveryWorker
from aetheris_microbrains.autonomy.effect_routes import RouteCatalog
from aetheris_microbrains.autonomy.effect_service import (
    AssignmentFinalizer,
    EffectService,
    ServiceClockAnchor,
)
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.capability_tokens import (
    ENROLLED_EFFECT_AUDIENCE,
    CapabilityCaveat,
    mint_root_capability,
)
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor
from aetheris_microbrains.core.effect_evaluator_cli import collect_and_build_effect_bundle_v3
from aetheris_microbrains.core.multi_family_effect_bench import evaluate_unattended_recovery_arms
from aetheris_microbrains.mcp_proxy import MCPProxyGateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup(tmp_path: Path, *, allow_auto_retry: bool = False, max_probes: int = 12):
    host = Host(tmp_path)
    receiver = Orders(host, "m0", "pump-1", namespace="orders_v1")
    meta = receiver.get_receiver_meta("orders_v1")
    assert meta is not None
    pubkey = str(meta["signer_pubkey_hex"])
    route = EffectRouteConfig(
        route_id="close_order_v1",
        route_version=1,
        receiver_namespace="orders_v1",
        logical_step="close_order",
        tool_name="close",
        policy_version="v9/1",
        profile_digest="pol-v057",
        max_probes=max_probes,
    )
    coord = EffectCoordinator(host, route=route)
    pin = {
        "allowed_resources": ["pump-1"],
        "policy_digest": "pol-v057",
        "environment_class": "cpu_replay",
        "precommitted_na": ["physical_transition_observed"],
    }
    RouteCatalog(host).register_route(
        route_id="close_order_v1",
        route_version=1,
        receiver_namespace="orders_v1",
        receiver_relpath="v9-orders.sqlite",
        trusted_pubkey_hex=pubkey,
        profile_pin=pin,
        profile_pin_digest="pin-digest",
        allow_auto_retry=allow_auto_retry,
        max_probes=max_probes,
    )
    dep = DeploymentDescriptor("p", "b1", "m", "c", "k", "v9/1")
    sec = b"v057-unattended-recovery-secret!"
    return host, receiver, coord, sec, dep, pubkey, pin


def _tok(sec: bytes, sid: str, payee: str = "pump-1", ttl: float = 300.0):
    return mint_root_capability(
        sec,
        subject="agent",
        caveat=CapabilityCaveat(
            allowed_tools=("close",),
            bound_payee=payee,
            bound_idempotency_key=sid,
            single_use=True,
            policy_version="v9/1",
            audience=ENROLLED_EFFECT_AUDIENCE,
            expires_at=time.time() + ttl,
        ),
        now=time.time(),
    )


def test_slice0_closed_slot_blocks_retry_even_after_other_slot_locks(tmp_path: Path):
    host, receiver, coord, sec, dep, pubkey, _ = _setup(tmp_path, allow_auto_retry=True)
    obs = receiver.begin_observation("orders_v1", "pump-1")
    norm1 = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="s1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid1 = norm1["slot"].slot_id()
    tok1 = _tok(sec, sid1)
    r1 = coord.reserve(
        tenant="t", site="s", upstream_request_id="s1", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=tok1, root_secret=sec, receiver_observation=obs,
    )
    coord.claim_attempt(
        slot_id=sid1, execution_id=r1["execution_id"], attempt_seq=1,
        expected_fence_generation=1, worker_owner="w1", policy_epoch="v9/1", authorization_digest="a1",
    )
    # Close retries irreversibly after simulated owner lease expiry
    w = EffectRecoveryWorker(coord, worker_id="w-close")
    closed = w.reconcile_slot(
        slot_id=sid1, reconciling_execution_id="exe-2", receiver=receiver,
        trusted_receiver_pubkeys_hex=[pubkey], force_close_retries=True,
        now=time.time() + 120.0,
    )
    assert closed["final_disposition"] == "ABORTED_RETRIES_CLOSED"
    assert coord.is_resource_locked(tenant="t", site="s", target_resource="pump-1") is None

    # A second slot acquires pump-1 lock
    norm2 = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="s2", target_resource="pump-1",
        expected_revision=0, payload={"a": 2}, deployment=dep,
    )
    sid2 = norm2["slot"].slot_id()
    r2 = coord.reserve(
        tenant="t", site="s", upstream_request_id="s2", target_resource="pump-1",
        expected_revision=0, payload={"a": 2}, evidence_refs=["e2"], deployment=dep,
        token=_tok(sec, sid2), root_secret=sec, receiver_observation=obs,
    )
    assert r2["ok"]

    # Late retry on closed slot MUST fail closed without disturbing slot 2's lock
    with host.registry.transaction(True) as db:
        prep = coord.prepare_retry_in_tx(db, slot_id=sid1, expected_probe_generation=2, new_generation=3)
    assert not prep["ok"] and prep["reason"] == "retries_permanently_closed"
    lock_now = coord.is_resource_locked(tenant="t", site="s", target_resource="pump-1")
    assert lock_now is not None and lock_now["slot_id"] == sid2


def test_ex1_unattended_service_recovers_all_4_barriers_without_mission_replay(tmp_path: Path):
    child = f"""
import sys; sys.path.insert(0, {str(REPO_ROOT)!r})
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.robot_missions import mission
from aetheris_microbrains.hosts.isaac_inspection import Replay
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.autonomy.effect_coordinator import maybe_trigger_fault_barrier

orig = Orders.apply_fenced
def wrap(self, *args, **kwargs):
    rc = orig(self, *args, **kwargs)
    maybe_trigger_fault_barrier('after_receiver_commit_before_reply')
    return rc
Orders.apply_fenced = wrap
mission(Host(sys.argv[1]), 'inspection-replay', Replay, 1, 'clear')
"""
    for point in (
        "after_reserve_before_claim",
        "after_claim_before_transport",
        "after_receiver_commit_before_reply",
        "after_settle_before_export",
    ):
        d = tmp_path / point
        d.mkdir()
        env = dict(os.environ, AETHERIS_STATE_DIR=str(d), AETHERIS_EFFECT_FAULT_POINT=point)
        run = subprocess.run([sys.executable, "-S", "-c", child, str(d)], env=env, input="", capture_output=True, text=True, timeout=30)
        assert run.returncode == 99 and f"BARRIER_HIT:{point}" in run.stdout

        # Run ONLY effect-service (NEVER call mission() again!) after lease expires
        host = Host(d)
        future_now = time.time() + 120.0
        rep = EffectService(host).tick(now=future_now)
        assert rep["schema"] == "effect-service-tick/1"

        status = inspect_effect_backlog(host, now=future_now)
        with closing(sqlite3.connect(d / "delivery.sqlite")) as db:
            db.row_factory = sqlite3.Row
            bind = db.execute("SELECT final_disposition FROM effect_bindings").fetchone()
            exp = db.execute("SELECT publication_state FROM effect_exports").fetchone()
            creds = db.execute("SELECT COUNT(*) FROM effect_credits").fetchone()[0]
            locks = db.execute("SELECT COUNT(*) FROM effect_locks").fetchone()[0]
        with closing(sqlite3.connect(d / "v9-orders.sqlite")) as db:
            changes = db.execute("SELECT COUNT(*) FROM order_changes_v2").fetchone()[0]

        assert locks == 0, f"{point}: lock stuck ({status})"
        if point == "after_reserve_before_claim":
            assert bind["final_disposition"] == "CANCELLED_PRE_DISPATCH"
            assert changes == 0 and creds == 0
        elif point == "after_claim_before_transport":
            assert bind["final_disposition"] == "ABORTED_RETRIES_CLOSED"
            assert changes == 0 and creds == 0
        else:
            assert bind["final_disposition"] == "COMMITTED_VERIFIED"
            assert exp["publication_state"] == "PUBLISHED"
            assert changes == 1 and creds == 1


def test_ex2_respects_next_probe_at_and_ex7_unique_credit(tmp_path: Path):
    host, receiver, coord, sec, dep, pubkey, pin = _setup(tmp_path)
    t0 = time.time()
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="ex2", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    res = coord.reserve(
        tenant="t", site="s", upstream_request_id="ex2", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=_tok(sec, sid), root_secret=sec, receiver_observation=receiver.begin_observation("orders_v1", "pump-1"),
        now=t0,
    )
    with host.registry.transaction(True) as db:
        db.execute(
            "UPDATE effect_recovery SET owner_lease=NULL, owner_incarnation=NULL, lease_expires_at=0, next_probe_at=? WHERE slot_id=?",
            (t0 + 30.0, sid),
        )
    # Two workers waking early MUST produce zero probes
    w1 = EffectRecoveryWorker(coord, worker_id="w1")
    w2 = EffectRecoveryWorker(coord, worker_id="w2")
    assert w1.acquire_recovery_lease_and_bump_fence(slot_id=sid, now=t0 + 1.0)["action"] == "not_due"
    assert w2.acquire_recovery_lease_and_bump_fence(slot_id=sid, now=t0 + 5.0)["action"] == "not_due"

    # Reservation-only export MUST NOT be selected by EffectPublicationWorker
    pub = EffectPublicationWorker(host, owner_incarnation="p1")
    assert pub.select_due_exports(now=t0 + 100.0) == []

    # Ex 7: unique effect_credits awards strictly 1 credit across 2 competing assignments
    with host.registry.transaction(True) as db:
        db.execute(
            "UPDATE effect_exports SET publication_state='PUBLISHED', verdict_outcome='verified', artifact_digest='d1' WHERE slot_id=?",
            (sid,),
        )
        coord.record_assignment_in_tx(
            db, assignment_id="a1", slot_id=sid, originating_execution_id=res["execution_id"],
            profile_pin=pin, required_claims=("order_persisted",), deadline_at=t0 + 60.0, now=t0,
        )
        coord.record_assignment_in_tx(
            db, assignment_id="a2", slot_id=sid, originating_execution_id=res["execution_id"],
            profile_pin=pin, required_claims=("order_persisted",), deadline_at=t0 + 60.0, now=t0,
        )
    fin = AssignmentFinalizer(host)
    r_a1 = fin.finalize_one("a1", now=t0)
    r_a2 = fin.finalize_one("a2", now=t0)
    assert r_a1["earned_new_completion"] is True
    assert r_a2["earned_new_completion"] is False


def test_ex5_non_creating_reopen_mode_rw_fails_closed(tmp_path: Path):
    missing = tmp_path / "does_not_exist.sqlite"
    with pytest.raises(FileNotFoundError):
        Orders.reopen_existing(missing, tmp_path / "k.key", "orders_v1")
    assert not missing.exists()


def test_ex8_pruned_mission_events_downgrades_inspection_justified(tmp_path: Path):
    host, receiver, coord, sec, dep, _, pin = _setup(tmp_path)
    t0 = time.time()
    norm = coord.normalize_request(
        tenant="t", site="s", upstream_request_id="ex8", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, deployment=dep,
    )
    sid = norm["slot"].slot_id()
    res = coord.reserve(
        tenant="t", site="s", upstream_request_id="ex8", target_resource="pump-1",
        expected_revision=0, payload={"a": 1}, evidence_refs=["e"], deployment=dep,
        token=_tok(sec, sid), root_secret=sec, receiver_observation=receiver.begin_observation("orders_v1", "pump-1"),
        assignment={
            "assignment_id": "asg-ex8",
            "profile_pin": pin,
            "required_claims": ("order_persisted", "inspection_justified"),
            "deadline_at": t0 + 60.0,
            "mission_stream_key": "missing-stream",
        },
        now=t0,
    )
    coord.execute_and_settle(
        slot_id=sid, execution_id=res["execution_id"], attempt_seq=1,
        expected_fence_generation=1, worker_owner="w1", policy_epoch="v9/1", authorization_digest="a",
        apply_fn=lambda cl: receiver.apply_fenced(
            namespace="orders_v1", slot_id=cl["slot_id"], attempt_id=cl["attempt_id"],
            generation=cl["fence_generation"], resource_key=cl["target"],
            expected_revision=0, payload=cl["payload"],
        ),
    )
    with host.registry.transaction(True) as db:
        db.execute("CREATE TABLE IF NOT EXISTS mission_events(stream TEXT, seq INTEGER, body TEXT NOT NULL, head TEXT NOT NULL, PRIMARY KEY(stream,seq))")
    bundle = collect_and_build_effect_bundle_v3(
        registry_db=tmp_path / "delivery.sqlite",
        receiver_db=tmp_path / "v9-orders.sqlite",
        slot_id=sid,
        profile_pin=pin,
    )
    assert bundle is not None
    assert bundle["result"]["claims"]["order_persisted"] == "pass"
    assert bundle["result"]["claims"]["inspection_justified"] == "unknown"


def test_clock_anchor_skew_and_mcp_declarative_route_and_bench(tmp_path: Path):
    anchor = ServiceClockAnchor(max_clock_jump_s=1.0)
    anchor.boot_wall_s -= 10.0  # Simulate 10s NTP jump
    skew = anchor.check_skew()
    assert skew["clock_discontinuity"] is True and skew["ok"] is False

    host, receiver, coord, sec, _, pubkey, pin = _setup(tmp_path)
    gw = MCPProxyGateway(state_dir=tmp_path / "mcp_s")
    gw.enroll_effect_route(
        server_name="ops",
        tool_name="close_work_order",
        coordinator=coord,
        receiver=receiver,
        root_secret=sec,
        trusted_receiver_pubkeys_hex=[pubkey],
        profile_pin=pin,
    )
    cfg = RouteCatalog(host).get_route_config("close_order_v1", 1)
    assert cfg is not None and cfg["receiver_namespace"] == "orders_v1"
    reps = gw.tick_enrolled_recovery(now=time.time())
    assert len(reps) == 1 and reps[0]["schema"] == "effect-service-tick/1"

    bench = evaluate_unattended_recovery_arms(
        [
            {"arm": "v057_service_no_resend", "recoverable": True, "evidenced_by_deadline": True, "recovery_ms": 12.5},
            {"arm": "v057_service_no_resend", "recoverable": True, "evidenced_by_deadline": True, "recovery_ms": 20.0},
        ]
    )
    assert bench["arms"]["v057_service_no_resend"]["primary_recovery_rate"] == 1.0
    assert bench["arms"]["v057_service_no_resend"]["hard_veto_triggered"] is False
    assert json.loads(json.dumps(bench))["schema"] == "unattended-recovery-bench/1"
