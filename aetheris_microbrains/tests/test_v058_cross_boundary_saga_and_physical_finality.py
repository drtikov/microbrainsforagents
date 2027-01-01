"""Cross-Boundary Proof-Carrying Effect Finality, Causal DAG & Physical Witness Suite (`v0.58.0`)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

from aetheris_microbrains import __version__
from aetheris_microbrains.autonomy.contact_workcell import run_enrolled_workcell_effect
from aetheris_microbrains.autonomy.deliveries import Host
from aetheris_microbrains.autonomy.effect_coordinator import EffectCoordinator, EffectRouteConfig
from aetheris_microbrains.autonomy.effect_dag_coordinator import EffectDAGCoordinator, inspect_dag_status
from aetheris_microbrains.autonomy.effect_routes import RouteCatalog
from aetheris_microbrains.autonomy.effect_service import EffectService
from aetheris_microbrains.autonomy.http_effect_receiver import HttpChangeFeedReceiver
from aetheris_microbrains.autonomy.http_workorder_service import (
    GRADE_R0,
    GRADE_R1,
    GRADE_R2,
)
from aetheris_microbrains.autonomy.robot_evidence import Orders
from aetheris_microbrains.core.assurance_case import verify_trust_os_compositional_assurance
from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes
from aetheris_microbrains.core.capability_tokens import (
    ENROLLED_EFFECT_AUDIENCE,
    CapabilityCaveat,
    mint_root_capability,
)
from aetheris_microbrains.core.causal_effect_dag import (
    CausalEffectDAGSpec,
    DagNodeRole,
    DagNodeSpec,
    verify_effect_dag_bundle_v1,
)
from aetheris_microbrains.core.causal_effect_kernel import DeploymentDescriptor, canonical_digest
from aetheris_microbrains.core.effect_bundle import BundleOutcome, KleeneVerdict
from aetheris_microbrains.core.native_rt_bridge import (
    EXPECTED_RT_ABI_VERSION,
    get_native_rt_bridge,
    verify_canonical_lock_rank_order_py,
    verify_causal_dag_predecessor_and_freeze_gate_py,
    verify_physical_dwell_and_innovation_witness_py,
    verify_receiver_grade_and_retry_ceiling_py,
)


def _spawn_http_service(state_dir: Path, grade: str) -> tuple[subprocess.Popen[str], Dict[str, Any]]:
    ready = state_dir / "ready.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "aetheris_microbrains.autonomy.http_workorder_service",
            "--state-dir",
            str(state_dir),
            "--port",
            "0",
            "--grade",
            grade,
            "--ready-file",
            str(ready),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 10.0
    while not ready.is_file():
        if proc.poll() is not None:
            raise RuntimeError(f"http_workorder_service exited early: {proc.stderr.read() if proc.stderr else ''}")
        if time.time() > deadline:
            proc.terminate()
            raise TimeoutError("http_workorder_service failed to publish ready.json")
        time.sleep(0.05)
    info = json.loads(ready.read_text(encoding="utf-8"))
    return proc, info


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def _mint_slot_token(secret: bytes, slot_id: str, target: str, now: float) -> Any:
    return mint_root_capability(
        secret,
        subject="v058-agent",
        caveat=CapabilityCaveat(
            allowed_tools=("close",),
            bound_payee=target,
            bound_idempotency_key=slot_id,
            single_use=True,
            policy_version="v058/1",
            audience=ENROLLED_EFFECT_AUDIENCE,
            expires_at=now + 600.0,
        ),
        now=now,
    )


def test_r2_child_process_tcp_drop_after_commit_and_offline_eval(tmp_path: Path) -> None:
    srv_dir = tmp_path / "remote_r2"
    host_dir = tmp_path / "host_a"
    proc, info = _spawn_http_service(srv_dir, GRADE_R2)
    try:
        host = Host(host_dir)
        recv = HttpChangeFeedReceiver(
            host=host,
            endpoint_url=info["url"],
            namespace="cmms_v1",
            capability_grade=GRADE_R2,
            trusted_pubkey_hex=info["pubkey_hex"],
        )
        obs = recv.begin_observation("cmms_v1", "wo-42")
        profile_pin = {
            "policy_digest": canonical_digest(["pol-r2-drop"]),
            "environment_class": "remote_http_r2",
            "allowed_resources": ["wo-42"],
            "precommitted_na": ["physical_transition_observed"],
            "trusted_receiver_pubkey_hex": info["pubkey_hex"],
        }
        route = EffectRouteConfig(
            route_id="http_cmms_r2",
            route_version=1,
            receiver_namespace="cmms_v1",
            logical_step="close_order",
            tool_name="close",
            policy_version="v058/1",
            profile_digest=profile_pin["policy_digest"],
            max_sends=2,
            receiver_grade=GRADE_R2,
        )
        coord = EffectCoordinator(host, route=route)
        RouteCatalog(host).register_route(
            route_id="http_cmms_r2",
            route_version=1,
            adapter_kind="http_change_feed_v1",
            receiver_namespace="cmms_v1",
            receiver_relpath="remote-http",
            trusted_pubkey_hex=info["pubkey_hex"],
            profile_pin=profile_pin,
            profile_pin_digest=canonical_digest(profile_pin),
            allow_auto_retry=True,
            max_sends=2,
            receiver_grade=GRADE_R2,
            endpoint_url=info["url"],
        )
        dep = DeploymentDescriptor("p", "v0.58.0", "m", "c", "k", "v058/1")
        norm = coord.normalize_request(
            tenant="t1", site="s1", upstream_request_id="req-drop-after",
            target_resource="wo-42", expected_revision=0, payload={"status": "closed"}, deployment=dep,
        )
        sid = norm["slot"].slot_id()
        sec = b"a" * 32
        t0 = time.time()
        tok = _mint_slot_token(sec, sid, "wo-42", t0)
        res = coord.reserve(
            tenant="t1", site="s1", upstream_request_id="req-drop-after",
            target_resource="wo-42", expected_revision=0, payload={"status": "closed"},
            evidence_refs=["obs:wo-42"], deployment=dep, token=tok, root_secret=sec,
            receiver_observation=obs, protected_scope=("wo-42",),
            assignment={
                "assignment_id": "asg-r2-drop",
                "profile_pin": profile_pin,
                "required_claims": ("order_persisted", "inspection_justified"),
                "deadline_at": t0 + 3600.0,
            },
            now=t0,
        )
        assert res["ok"] is True

        exec_res = coord.execute_and_settle(
            slot_id=sid,
            execution_id=res["execution_id"],
            attempt_seq=1,
            expected_fence_generation=1,
            worker_owner="w1",
            policy_epoch="v058/1",
            authorization_digest=tok.token_id,
            apply_fn=lambda claim: recv.apply_close_order(
                slot_id=sid,
                attempt_id=claim["attempt_id"],
                fence_generation=claim["fence_generation"],
                resource_key="wo-42",
                expected_revision=0,
                payload={"status": "closed"},
                if_match=obs["expected_rev_token"],
                fault_mode="drop_after_commit",
            ),
        )
        assert exec_res["state"] == "in_doubt_fenced"

        # Unattended recovery tick discovers committed receipt in remote HTTP server — NO second send!
        svc = EffectService(host)
        svc.tick(now=t0 + 2.0, allow_sends=True)

        with host.registry.transaction(False) as db:
            eff_st = db.execute("SELECT state FROM cek_effects WHERE slot_id=?", (sid,)).fetchone()[0]
            sends_used = int(db.execute("SELECT sends_used FROM effect_recovery WHERE slot_id=?", (sid,)).fetchone()[0])
            cred_cnt = int(db.execute("SELECT COUNT(*) FROM effect_credits WHERE slot_id=?", (sid,)).fetchone()[0])
        assert eff_st == "committed"
        assert sends_used == 1
        assert cred_cnt == 1

        # Airgapped offline subprocess verification with network sockets blocked!
        pin_file = tmp_path / "pin_r2.json"
        pin_file.write_text(json.dumps(profile_pin), encoding="utf-8")
        repo_root = str(Path(__file__).resolve().parents[2])
        out = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {repo_root!r}); "
                    "from aetheris_microbrains.core.effect_evaluator_cli import main; "
                    "sys.exit(main(sys.argv[1:]))"
                ),
                "--registry",
                str(host_dir / "delivery.sqlite"),
                "--slot-id",
                sid,
                "--profile-pin",
                str(pin_file),
                "--require-claim",
                "order_persisted",
                "--strict",
                "--offline",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=repo_root,
        )
        assert out.returncode == 0, out.stdout + out.stderr
        report = json.loads(out.stdout.strip())
        assert report["outcome"] == BundleOutcome.VERIFIED
        assert report["claims"]["order_persisted"] == KleeneVerdict.PASS
    finally:
        _stop_proc(proc)


def test_r2_mvcc_fence_tombstone_rejects_delayed_zombie_attempt_1(tmp_path: Path) -> None:
    srv_dir = tmp_path / "remote_r2_zombie"
    host_dir = tmp_path / "host_z"
    proc, info = _spawn_http_service(srv_dir, GRADE_R2)
    try:
        host = Host(host_dir)
        recv = HttpChangeFeedReceiver(
            host=host,
            endpoint_url=info["url"],
            namespace="cmms_v1",
            capability_grade=GRADE_R2,
            trusted_pubkey_hex=info["pubkey_hex"],
        )
        obs = recv.begin_observation("cmms_v1", "wo-99")
        profile_pin = {
            "policy_digest": canonical_digest(["pol-r2-zombie"]),
            "environment_class": "remote_http_r2",
            "allowed_resources": ["wo-99"],
            "precommitted_na": ["physical_transition_observed"],
            "trusted_receiver_pubkey_hex": info["pubkey_hex"],
        }
        route = EffectRouteConfig(
            route_id="http_cmms_r2_z",
            route_version=1,
            receiver_namespace="cmms_v1",
            logical_step="close_order",
            tool_name="close",
            policy_version="v058/1",
            profile_digest=profile_pin["policy_digest"],
            max_sends=2,
            receiver_grade=GRADE_R2,
        )
        coord = EffectCoordinator(host, route=route)
        RouteCatalog(host).register_route(
            route_id="http_cmms_r2_z",
            route_version=1,
            adapter_kind="http_change_feed_v1",
            receiver_namespace="cmms_v1",
            receiver_relpath="remote-http",
            trusted_pubkey_hex=info["pubkey_hex"],
            profile_pin=profile_pin,
            profile_pin_digest=canonical_digest(profile_pin),
            allow_auto_retry=True,
            max_sends=2,
            receiver_grade=GRADE_R2,
            endpoint_url=info["url"],
        )
        dep = DeploymentDescriptor("p", "v0.58.0", "m", "c", "k", "v058/1")
        norm = coord.normalize_request(
            tenant="t1", site="s1", upstream_request_id="req-zombie",
            target_resource="wo-99", expected_revision=0, payload={"status": "closed"}, deployment=dep,
        )
        sid = norm["slot"].slot_id()
        sec = b"b" * 32
        t0 = time.time()
        tok = _mint_slot_token(sec, sid, "wo-99", t0)
        res = coord.reserve(
            tenant="t1", site="s1", upstream_request_id="req-zombie",
            target_resource="wo-99", expected_revision=0, payload={"status": "closed"},
            evidence_refs=["obs:wo-99"], deployment=dep, token=tok, root_secret=sec,
            receiver_observation=obs, protected_scope=("wo-99",),
            assignment={
                "assignment_id": "asg-zombie",
                "profile_pin": profile_pin,
                "required_claims": ("order_persisted", "inspection_justified"),
                "deadline_at": t0 + 3600.0,
            },
            now=t0,
        )
        assert res["ok"] is True

        # Attempt 1 stalls before commit (simulating delayed packet in proxy)
        exec_res = coord.execute_and_settle(
            slot_id=sid,
            execution_id=res["execution_id"],
            attempt_seq=1,
            expected_fence_generation=1,
            worker_owner="w1",
            policy_epoch="v058/1",
            authorization_digest=tok.token_id,
            apply_fn=lambda claim: recv.apply_close_order(
                slot_id=sid,
                attempt_id=claim["attempt_id"],
                fence_generation=claim["fence_generation"],
                resource_key="wo-99",
                expected_revision=0,
                payload={"status": "closed"},
                if_match="0-init",
                fault_mode="drop_before_commit",
            ),
        )
        assert exec_res["state"] == "in_doubt_fenced"

        # Unattended EffectService writes MVCC Fence-Tombstone (rev 0 -> 1), then Attempt 2 (rev 1 -> 2)
        svc = EffectService(host)
        svc.tick(now=t0 + 2.0, allow_sends=True)

        with host.registry.transaction(False) as db:
            eff_st = db.execute("SELECT state FROM cek_effects WHERE slot_id=?", (sid,)).fetchone()[0]
            sends_used = int(db.execute("SELECT sends_used FROM effect_recovery WHERE slot_id=?", (sid,)).fetchone()[0])
            exp_ver = db.execute("SELECT verdict_outcome FROM effect_exports WHERE slot_id=?", (sid,)).fetchone()[0]
            cred_cnt = int(db.execute("SELECT COUNT(*) FROM effect_credits WHERE slot_id=?", (sid,)).fetchone()[0])
        assert eff_st == "committed"
        assert sends_used == 2
        assert exp_ver == BundleOutcome.VERIFIED
        assert cred_cnt == 1

        # Replay delayed zombie Attempt 1 carrying stale If-Match: "0-init" -> MUST get 409 Conflict!
        code, zombie_resp = recv._request_json(
            "PUT",
            "/v1/orders/cmms_v1/wo-99",
            body={
                "slot_id": "zombie-late-slot",
                "attempt_id": "zombie-att-1",
                "fence_generation": 1,
                "expected_revision": 0,
                "payload": {"status": "stale_zombie"},
            },
            headers={"If-Match": "0-init"},
        )
        assert code == 409
        assert zombie_resp["error"] == "mvcc_revision_conflict"
    finally:
        _stop_proc(proc)


def test_r1_and_r0_clamp_max_sends_and_report_honest_unknown(tmp_path: Path) -> None:
    host = Host(tmp_path / "host_r1")
    EffectCoordinator(host)
    cat = RouteCatalog(host)
    reg_r1 = cat.register_route(
        route_id="r1_rt", route_version=1, adapter_kind="http_change_feed_v1",
        receiver_namespace="ns1", receiver_relpath="remote", trusted_pubkey_hex="00" * 32,
        profile_pin={}, profile_pin_digest="d1", allow_auto_retry=True, max_sends=2,
        receiver_grade=GRADE_R1, endpoint_url="http://127.0.0.1:9999",
    )
    reg_r0 = cat.register_route(
        route_id="r0_rt", route_version=1, adapter_kind="http_change_feed_v1",
        receiver_namespace="ns0", receiver_relpath="remote", trusted_pubkey_hex="00" * 32,
        profile_pin={}, profile_pin_digest="d0", allow_auto_retry=True, max_sends=5,
        receiver_grade=GRADE_R0, endpoint_url="http://127.0.0.1:9999",
    )
    assert reg_r1["effective_max_sends"] == 1 and reg_r1["allow_auto_retry"] is False
    assert reg_r0["effective_max_sends"] == 1 and reg_r0["allow_auto_retry"] is False

    # Verify TCB marks R1/R0 coverage as incomplete (honest UNKNOWN, never PASS)
    for g in (0, 1):
        v, eff_max, allow_r, comp_cov, _ = verify_receiver_grade_and_retry_ceiling_py(
            grade_code=g, is_physical_actuator=False, configured_max_sends=2, sends_used=1,
            has_signed_native_fence=True, has_mvcc_tombstone_cas=True, retention_floor_le_baseline=True,
        )
        assert v == 2 and eff_max == 1 and allow_r is False and comp_cov is False


def test_physical_workcell_enrolled_happy_lie_and_unattended_crash_recovery(tmp_path: Path) -> None:
    # 1. Happy path -> all 3 claims PASS, 1 credit, TCB clamped max_sends == 1
    h_ok = Host(tmp_path / "wc_ok")
    res_ok = run_enrolled_workcell_effect(h_ok, "aligned", use_mujoco_if_available=False)
    assert res_ok["ok"] is True
    assert res_ok["claims"]["order_persisted"] == KleeneVerdict.PASS
    assert res_ok["claims"]["inspection_justified"] == KleeneVerdict.PASS
    assert res_ok["claims"]["physical_transition_observed"] == KleeneVerdict.PASS
    assert res_ok["credits_awarded"] == 1
    assert res_ok["effective_max_sends"] == 1
    assert res_ok["route_registration"]["allow_auto_retry"] is False

    # 2. Controller lie on "partial" seating -> FAIL -> ISOLATED_VIOLATION, 0 credits, route suspended!
    h_lie = Host(tmp_path / "wc_lie")
    res_lie = run_enrolled_workcell_effect(
        h_lie, "partial", controller_lie_seated=True, use_mujoco_if_available=False
    )
    assert res_lie["ok"] is False
    assert res_lie["claims"]["physical_transition_observed"] == KleeneVerdict.FAIL
    assert res_lie["bundle_outcome"] == BundleOutcome.ISOLATED_VIOLATION
    assert res_lie["credits_awarded"] == 0
    assert res_lie["assignment_disposition"] == "ISOLATED_VIOLATION"
    assert res_lie["route_suspended"] is True

    # 3. Crash after physical actuation before settlement -> unattended recovery WITHOUT re-actuating!
    h_cr = Host(tmp_path / "wc_crash")
    res_cr = run_enrolled_workcell_effect(
        h_cr, "aligned", crash_after_actuation=True, use_mujoco_if_available=False
    )
    assert res_cr["execute_result"]["state"] == "in_doubt_fenced"
    assert res_cr["ok"] is True
    assert res_cr["sends_used"] == 1
    assert res_cr["effective_max_sends"] == 1
    assert res_cr["credits_awarded"] == 1


def test_causal_effect_dag_happy_path_and_non_compensating_ambiguity_freeze(tmp_path: Path) -> None:
    host = Host(tmp_path / "dag_host")
    dag_coord = EffectDAGCoordinator(host)
    spec = CausalEffectDAGSpec(
        tenant="t1",
        site="bay1",
        workflow_request_id="wf-loto-workcell-close",
        nodes=[
            DagNodeSpec("isolate", "loto_isolate", "r_iso", "breaker_1", {"state": "open"}),
            DagNodeSpec("workcell", "workcell_insert", "r_wc", "socket_1", {"case": "aligned"}, parents=("isolate",)),
            DagNodeSpec("close_cmms", "close_order", "r_cmms", "wo_1", {"status": "closed"}, parents=("workcell",)),
            DagNodeSpec(
                "release_loto", "loto_release", "r_rel", "breaker_1", {"state": "closed"},
                parents=("isolate",), node_role=DagNodeRole.RELEASE_INTERLOCK,
            ),
        ],
    )

    # First exercise happy path using enrolled workcell + Orders v2
    def _run_local_step(nspec: DagNodeSpec, parent_pins: Dict[str, str]) -> Dict[str, Any]:
        recv = Orders(host, nspec.node_key, nspec.target_resource, f"ns_{nspec.node_key}")
        obs = recv.begin_observation(f"ns_{nspec.node_key}", nspec.target_resource)
        recv_pk = str((recv.get_receiver_meta(f"ns_{nspec.node_key}") or {}).get("signer_pubkey_hex") or "")
        ppin = {
            "policy_digest": canonical_digest(["dag-pol", nspec.node_key]),
            "environment_class": "dag_local_v1",
            "allowed_resources": [nspec.target_resource],
            "precommitted_na": ["physical_transition_observed"],
        }
        rcfg = EffectRouteConfig(
            route_id=nspec.route_id, route_version=1, receiver_namespace=f"ns_{nspec.node_key}",
            logical_step=nspec.logical_step, tool_name="close", policy_version="v058/1",
            profile_digest=ppin["policy_digest"],
        )
        coord = EffectCoordinator(host, route=rcfg)
        RouteCatalog(host).register_route(
            route_id=nspec.route_id, route_version=1, adapter_kind="local_orders_sqlite_v2",
            receiver_namespace=f"ns_{nspec.node_key}", receiver_relpath="v9-orders.sqlite",
            trusted_pubkey_hex=recv_pk, profile_pin=ppin, profile_pin_digest=canonical_digest(ppin),
        )
        dep = DeploymentDescriptor("p", "v0.58.0", "m", "c", "k", "v058/1")
        norm = coord.normalize_request(
            tenant="t1", site="bay1", upstream_request_id=f"wf-{nspec.node_key}",
            target_resource=nspec.target_resource, expected_revision=0, payload=nspec.payload, deployment=dep,
        )
        sid = norm["slot"].slot_id()
        sec = b"d" * 32
        t0 = time.time()
        tok = _mint_slot_token(sec, sid, nspec.target_resource, t0)
        res = coord.reserve(
            tenant="t1", site="bay1", upstream_request_id=f"wf-{nspec.node_key}",
            target_resource=nspec.target_resource, expected_revision=0, payload=nspec.payload,
            evidence_refs=[f"dag:{nspec.node_key}"], deployment=dep, token=tok, root_secret=sec,
            receiver_observation=obs, protected_scope=(nspec.target_resource,),
            assignment={
                "assignment_id": f"asg-{nspec.node_key}",
                "profile_pin": ppin,
                "required_claims": ("order_persisted", "inspection_justified"),
                "deadline_at": t0 + 3600.0,
            },
            now=t0,
        )
        coord.execute_and_settle(
            slot_id=sid, execution_id=res["execution_id"], attempt_seq=1,
            expected_fence_generation=1, worker_owner="dag-w", policy_epoch="v058/1",
            authorization_digest=tok.token_id,
            apply_fn=lambda claim: recv.apply_fenced(
                namespace=f"ns_{nspec.node_key}", resource_key=nspec.target_resource,
                slot_id=sid, attempt_id=claim["attempt_id"], generation=claim["fence_generation"],
                expected_revision=0, payload=nspec.payload,
            ),
        )
        EffectService(host).tick(now=t0 + 1.0)
        return {"slot_id": sid, "state": "COMMITTED_VERIFIED"}

    def _run_wc_step(nspec: DagNodeSpec, parent_pins: Dict[str, str]) -> Dict[str, Any]:
        assert "isolate" in parent_pins
        r = run_enrolled_workcell_effect(host, "aligned", upstream_request_id="wf-wc-aligned", use_mujoco_if_available=False)
        return {"slot_id": r["slot_id"], "state": "COMMITTED_VERIFIED"}

    exec_map = {
        "isolate": _run_local_step,
        "workcell": _run_wc_step,
        "close_cmms": _run_local_step,
        "release_loto": _run_local_step,
    }
    tick1 = dag_coord.step_dag(spec, executors=exec_map)
    # On tick 1, RELEASE_INTERLOCK must be held until coupled nodes commit!
    assert tick1["decisions"]["release_loto"]["dispatch_allowed"] is False
    step_res = dag_coord.step_dag(spec, executors=exec_map)
    assert step_res["ok"] is True
    assert step_res["dag_state"] == "COMPLETED_VERIFIED"
    exp = dag_coord.export_dag_bundle_v1(spec)
    assert exp["ok"] is True
    dag_pin = canonical_digest({k: v for k, v in exp["bundle"].items() if k != "result"})
    ver = verify_effect_dag_bundle_v1(exp["bundle"], dag_pin)
    assert ver["ok"] is True
    assert ver["outcome"] == BundleOutcome.VERIFIED

    # Second: ambiguity freeze! Inject IN_DOUBT_FENCED on Step 2 -> Step 3 & RELEASE_INTERLOCK must NOT execute!
    host_f = Host(tmp_path / "dag_freeze")
    dag_f = EffectDAGCoordinator(host_f)
    dag_f.enroll_dag(spec)
    called: list[str] = []

    def _indoubt_wc(nspec: DagNodeSpec, parent_pins: Dict[str, str]) -> Dict[str, Any]:
        called.append("workcell")
        return {"slot_id": "indoubt-wc-slot", "node_state": "IN_DOUBT_FENCED"}

    def _record_iso(nspec: DagNodeSpec, parent_pins: Dict[str, str]) -> Dict[str, Any]:
        called.append("isolate")
        return {"slot_id": None, "node_state": "PLANNED"}

    def _should_never_run(nspec: DagNodeSpec, parent_pins: Dict[str, str]) -> Dict[str, Any]:
        called.append(nspec.node_key)
        raise AssertionError(f"{nspec.node_key} must stay frozen under ambiguity!")

    dag_f.bind_node_slot(spec.dag_id(), "workcell", "indoubt-wc-slot", "IN_DOUBT_FENCED")
    frz_res = dag_f.step_dag(
        spec,
        executors={
            "isolate": _record_iso,
            "workcell": _indoubt_wc,
            "close_cmms": _should_never_run,
            "release_loto": _should_never_run,
        },
    )
    assert frz_res["ok"] is False
    assert frz_res["dag_state"] == "FROZEN_AMBIGUITY"
    assert "close_cmms" not in called
    assert "release_loto" not in called
    status = inspect_dag_status(host_f, dag_id=spec.dag_id())
    assert status["dags"][0]["dag_state"] == "FROZEN_AMBIGUITY"


def test_rust_cabi_0x003a0001_and_python_differential_parity() -> None:
    assert tuple(int(x) for x in __version__.split(".")[:3]) >= (0, 58, 0)
    assert EXPECTED_RT_ABI_VERSION >= 0x003A0001
    bridge = get_native_rt_bridge()
    if bridge is not None:
        assert bridge.abi_version >= 0x003A0001

    rng = random.Random(58001)
    for _ in range(500):
        g = rng.randint(0, 5)
        is_p = rng.choice([False, True])
        cmax = rng.randint(0, 3)
        used = rng.randint(0, 3)
        nf = rng.choice([False, True])
        mt = rng.choice([False, True])
        rok = rng.choice([False, True])
        assert verify_receiver_grade_and_retry_ceiling_py(
            grade_code=g, is_physical_actuator=is_p, configured_max_sends=cmax, sends_used=used,
            has_signed_native_fence=nf, has_mvcc_tombstone_cas=mt, retention_floor_le_baseline=rok,
            use_native=True,
        ) == verify_receiver_grade_and_retry_ceiling_py(
            grade_code=g, is_physical_actuator=is_p, configured_max_sends=cmax, sends_used=used,
            has_signed_native_fence=nf, has_mvcc_tombstone_cas=mt, retention_floor_le_baseline=rok,
            use_native=False,
        )

        nc = rng.randint(0, 17)
        tn = rng.randint(0, 16)
        ir = rng.choice([False, True])
        pm = rng.randint(0, 0xFFFF)
        cm = rng.randint(0, 0xFFFF)
        comm = rng.randint(0, 0xFFFF)
        pinm = rng.randint(0, 0xFFFF)
        amb = rng.randint(0, 0xFFFF)
        viol = rng.randint(0, 0xFFFF)
        abrt = rng.randint(0, 0xFFFF)
        assert verify_causal_dag_predecessor_and_freeze_gate_py(
            node_count=nc, target_node=tn, is_release_interlock=ir, parent_mask=pm,
            coupled_group_mask=cm, committed_verified_mask=comm, bundle_pin_verified_mask=pinm,
            ambiguous_in_doubt_mask=amb, violation_mask=viol, aborted_closed_mask=abrt,
            use_native=True,
        ) == verify_causal_dag_predecessor_and_freeze_gate_py(
            node_count=nc, target_node=tn, is_release_interlock=ir, parent_mask=pm,
            coupled_group_mask=cm, committed_verified_mask=comm, bundle_pin_verified_mask=pinm,
            ambiguous_in_doubt_mask=amb, violation_mask=viol, aborted_closed_mask=abrt,
            use_native=False,
        )

        k_len = rng.randint(0, 5)
        ranks = [bytes([rng.randint(0, 3)]) + b"\x00" * 31 for _ in range(k_len)]
        assert verify_canonical_lock_rank_order_py(ranks, use_native=True) == verify_canonical_lock_rank_order_py(
            ranks, use_native=False
        )

        sig_v = rng.choice([False, True])
        bnd_v = rng.choice([False, True])
        pmask = rng.randint(0, 0x0F)
        smask = rng.randint(0, 0x03)
        cals = rng.randint(0, 3)
        dt = rng.randint(0, 60)
        pe = rng.randint(-100, 3000)
        sd = rng.randint(-100, 1000)
        pf = rng.randint(-100, 2000)
        pr = rng.randint(-100, 1500)
        assert verify_physical_dwell_and_innovation_witness_py(
            mcap_sig_valid=sig_v, slot_and_attempt_bound=bnd_v, physical_lineage_mask=pmask,
            software_lineage_mask=smask, distinct_calibrations=cals, dwell_ticks=dt, min_dwell_ticks=50,
            max_pos_err_um=pe, pos_tol_um=2000, sensor_delta_um=sd, min_sensor_delta_um=500,
            peak_force_mn=pf, max_safe_force_mn=1500, plant_residual_um=pr, max_residual_um=1000,
            use_native=True,
        ) == verify_physical_dwell_and_innovation_witness_py(
            mcap_sig_valid=sig_v, slot_and_attempt_bound=bnd_v, physical_lineage_mask=pmask,
            software_lineage_mask=smask, distinct_calibrations=cals, dwell_ticks=dt, min_dwell_ticks=50,
            max_pos_err_um=pe, pos_tol_um=2000, sensor_delta_um=sd, min_sensor_delta_um=500,
            peak_force_mn=pf, max_safe_force_mn=1500, plant_residual_um=pr, max_residual_um=1000,
            use_native=False,
        )

    probes = run_behavioral_wiring_probes()
    assert probes["ok"] is True and probes["total"] >= 114 and probes["passed"] == probes["total"]
    tos = verify_trust_os_compositional_assurance(sign_bundle=False)
    assert tos["ok"] is True and tos["stages_total"] >= 41 and tos["stages_passed"] == tos["stages_total"]
