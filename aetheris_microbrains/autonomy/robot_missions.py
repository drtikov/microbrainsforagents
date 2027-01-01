"""Bounded observation policy and recoverable simulation work orders."""

import json
import time

from ..core.mission_authority import Grant
from ..hosts.isaac_inspection import admit, fresh
from ..hosts.jetson_orin_runtime import EdgeHealth
from ..hosts.cosmos_edge import validate_hint
from .view_selection import VIEWS, choose
from .robot_evidence import INSPECTION_VIEW_LIMIT, Orders, payload, record, supported
from .mission_store import Journal
from .effect_store import Effects
from .secure_dispatch import Dispatch
from .verification import digest, encode


def select(arm, frame, remaining, model, hint):
    if arm.startswith("fork/"):
        view = arm.split("/")[1]
        if view == "guided":
            view = hint or model["fallback"]
        return view if len(remaining) == 3 and view in remaining else None
    if arm == "A" or not remaining:
        return None
    if arm == "B":
        return next((v for v in ("left", "right") if v in remaining), None)
    if arm in ("D", "E", "F"):
        view = choose(frame["cue"], remaining, model, hint if arm != "D" else None)
        if view:
            return view
    if arm == "C+hint" and hint in remaining:
        return hint
    direction = {"glare-left": "left", "glare-right": "right"}.get(
        frame["cue"], "refresh"
    )
    return direction if direction in remaining else remaining[0]


def decide(c, rows, model):
    if not rows:
        return "observe", "front"
    m = c["deployment"]
    row = rows[-1]
    packet = row["response"]
    frame = packet["frame"]
    ref = packet["reference"]
    req = row["request"]
    applied = packet["applied"]
    now = packet["now_ms"]
    if (
        not applied
        or encode(packet["admitted"]) != encode(req)
        or type(applied.get("applied_ms")) is not int
        or encode(applied)
        != encode(dict(req, producer=m["producer"], applied_ms=applied["applied_ms"]))
        or type(now) is not int
        or not req["issued_ms"] <= applied["applied_ms"] <= now <= req["expires_ms"]
        or frame["pose"] != req["pose"]
        or frame["seq"] != req["seq"]
        or frame["source"] != m["sensor"]
        or frame["epoch"] != m["epoch"]
        or frame["calibration"] != m["calibration"]
        or frame["asset"] not in (None, c["asset"])
    ):
        return "isolated", "unconfirmed_motion"
    if not fresh(frame, m, now) or frame["acquired_ms"] < applied["applied_ms"]:
        if (
            len(rows) < INSPECTION_VIEW_LIMIT
            and all(r["request"]["action"] != "refresh" for r in rows)
            and c["arm"] != "A"
        ):
            return "observe", "refresh"
        return "abstained", "stale"
    if frame["asset"] is None or frame["value"] is None:
        remaining = [
            v for v in VIEWS if v not in [r["request"]["action"] for r in rows]
        ]
        view = (
            select(c["arm"], frame, remaining, model, row["hint"])
            if len(rows) < INSPECTION_VIEW_LIMIT
            else None
        )
        return ("observe", view) if view else ("abstained", "unresolved")
    if (
        not fresh(ref, m, now)
        or ref["asset"] != c["asset"]
        or ref["source"] != m["reference"]
        or ref["calibration"] != m["reference_calibration"]
        or ref["calibration"] == frame["calibration"]
        or frame["unit"] != "kPa"
        or ref["unit"] != "kPa"
        or any(
            type(i["value"]) is not int
            or type(i["radius"]) is not int
            or not 0 <= i["radius"] <= 2
            or abs(i["value"] - 100) + i["radius"] > 50
            for i in (frame, ref)
        )
        or abs(frame["value"] - ref["value"]) > frame["radius"] + ref["radius"]
    ):
        return "abstained", "insufficient_or_conflicting_support"
    if not supported(c, rows):
        return "isolated", "invalid_trace"
    return "eligible", "independent_match"


def observe(session, c, model, journal=None, head=None):
    rows = []
    health = EdgeHealth()
    m = c["deployment"]
    pose = "front"
    now = 1000
    while True:
        try:
            state, reason = decide(c, rows, model)
        except (ValueError, TypeError, KeyError, AttributeError):
            return rows, "isolated", "malformed_observation", head
        if state != "observe":
            break
        if reason != "refresh":
            pose = reason
        seq = len(rows) + 1
        req = dict(
            seq=seq,
            asset=c["asset"],
            epoch=m["epoch"],
            issued_ms=now,
            expires_ms=now + 150,
            action=reason,
            pose=pose,
            operation=digest([c["mission"], seq]),
        )
        if journal:
            head = journal.append(c["mission"], head, "request", **req)
        try:
            response = session.observe(dict(req))
            raw = encode(response)
            if len(raw.encode()) > 65536:
                raise ValueError("oversized observation")
            response = json.loads(raw)
            if not isinstance(response, dict) or not all(
                isinstance(response.get(k), dict)
                for k in ("frame", "reference", "admitted")
            ):
                raise ValueError("invalid packet")
            now = response["now_ms"]
            if type(now) is not int:
                raise ValueError("invalid timestamp")
            healthy = health.observe(response.get("health"))
            hint = (
                validate_hint(response.get("hint"), response["frame"])
                if healthy
                else None
            )
            row = dict(
                request=req,
                response=response,
                hint=hint,
                geometry_only=not healthy,
                flight=record(req, response),
            )
        except (OSError, ValueError, TypeError, KeyError):
            return rows, "isolated", "observation_unavailable", head
        rows.append(row)
        if journal:
            head = journal.append(c["mission"], head, "observation", **row)
    return rows, state, reason, head


def settle(host, c, rows, case, generation=0, reconcile_only=False, *, scope="pilot"):
    store = Effects(host)
    key = c["mission"]
    asset = c["asset"]
    grant = Grant(
        str(c.get("issuer") or "fixture"),
        str(c.get("subject") or "observer"),
        c["profile"],
        ("close",),
        (asset,),
        ("internal",),
        c["expiry"],
        "v9/1",
    )
    root = store.enroll(key, grant)
    source = store.source(grant.tenant, [key, digest(rows)], ["internal"], c["expiry"])
    dispatcher = Dispatch(
        store, key, root, grant, "result", (source,), digest([asset, c["deployment"]])
    )
    arm_name = str(c.get("arm") or "C")
    scope_name = str(scope or "pilot")
    recv_ns = (
        "orders_v1"
        if (arm_name == "C" and scope_name == "pilot")
        else f"orders_{digest([arm_name, scope_name])[:12]}"
    )
    receiver = Orders(host, key, asset, namespace=recv_ns)
    receiver.fence(c.get("intent", key), generation)
    op = digest([key, "result"])

    # A previous process may have died after commit. Read-back never reissues
    # the effect, even when the original grant has since expired.
    receipt = receiver.lookup(op)
    if receipt is not None:
        ledger = store.trace(key)
        previous = ledger["states"].get(op)
        expected = dict(operation=op, target=asset, payload=digest(payload(c, rows)))
        if receipt != expected or not any(
            e["kind"] == "reserved"
            and e["operation"] == op
            and e["request"]["payload"] == expected["payload"]
            for e in ledger["events"]
        ):
            return "isolated", "conflicting_receipt"
        if previous == "settled":
            # v0.57.0: ensure committed export is published idempotently (never leave PENDING).
            from .effect_coordinator import EffectCoordinator
            coord = EffectCoordinator(host)
            binding = coord.get_binding_by_legacy_mission(key)
            if binding is not None:
                from .effect_publication import EffectPublicationWorker
                EffectPublicationWorker(host, owner_incarnation="mission-reconcile").publish_one(
                    str(binding["slot_id"]), receiver_path=receiver.path
                )
            return "verified", "receipt_reconciled"
        # Enrolled slots must settle through EffectCoordinator, never legacy Effects.transition
        from .effect_coordinator import EffectCoordinator
        coord = EffectCoordinator(host)
        binding = coord.get_binding_by_legacy_mission(key)
        if binding is not None:
            meta = receiver.get_receiver_meta(recv_ns)
            if meta is not None:
                from .effect_recovery import EffectRecoveryWorker
                rec_w = EffectRecoveryWorker(coord, worker_id="robot-mission")
                rec_out = rec_w.reconcile_slot(
                    slot_id=str(binding["slot_id"]),
                    reconciling_execution_id=str(binding["originating_execution_id"]),
                    receiver=receiver,
                    trusted_receiver_pubkeys_hex=[str(meta["signer_pubkey_hex"])],
                    respect_next_probe_at=False,
                )
                if rec_out.get("state") == "committed":
                    from .effect_publication import EffectPublicationWorker
                    EffectPublicationWorker(host, owner_incarnation="mission-reconcile").publish_one(
                        str(binding["slot_id"]), receiver_path=receiver.path
                    )
                    return "verified", "receipt_reconciled"
            return "pending", "receipt_pending"
        if store.transition(op, previous, "settled", dict(evidence=digest(receipt))):
            return "verified", "receipt_reconciled"
        return "pending", "receipt_pending"

    if reconcile_only:
        from .effect_coordinator import EffectCoordinator
        coord = EffectCoordinator(host)
        binding = coord.get_binding_by_legacy_mission(key)
        if binding is not None and binding.get("final_disposition") is None:
            return "pending", "recovery_in_progress"
        return "isolated", "unresolved_prior_effect"

    # v0.56.0: Single authoritative EffectCoordinator path inside host.registry (delivery.sqlite WAL).
    # Revocation happens BEFORE reservation (no fixture-name branching!).
    if case == "revoked":
        store.revoke(root)

    from ..core.capability_tokens import (
        ENROLLED_EFFECT_AUDIENCE,
        CapabilityCaveat,
        mint_root_capability,
    )
    from ..core.causal_effect_kernel import DeploymentDescriptor, EffectOutcome
    from .effect_coordinator import EffectCoordinator, EffectRouteConfig
    from .effect_recovery import EffectRecoveryWorker

    route = EffectRouteConfig(
        route_id="inspection_close_order_v1",
        route_version=1,
        receiver_namespace=recv_ns,
        logical_step="close_order",
        tool_name="close",
        policy_version="v9/1",
    )
    coord = EffectCoordinator(host, route=route)
    order_payload = payload(c, rows)
    leg_req = dispatcher.request("close", asset, order_payload)
    leg_req["labels"] = ["internal"]
    tenant = str(c.get("issuer") or "fixture")
    site = str(c["profile"])
    upstream_req_id = str(c.get("intent", key))

    dep = DeploymentDescriptor(
        provider_id=str(c["profile"]),
        build_digest=str(c["deployment"]),
        model_id="inspection",
        calibration_digest=digest(["calibration/1", c["profile"], c["deployment"]]),
        controller_contract="inspection/2",
        policy_version="v9/1",
    )
    norm = coord.normalize_request(
        tenant=tenant,
        site=site,
        upstream_request_id=upstream_req_id,
        target_resource=str(asset),
        expected_revision=0,
        payload=order_payload,
        deployment=dep,
    )
    slot_id = norm["slot"].slot_id()
    cek_secret = b"aetheris-robot-mission-cek-key32"
    cek_tok = mint_root_capability(
        cek_secret,
        subject=str(c.get("subject") or "observer"),
        caveat=CapabilityCaveat(
            allowed_tools=("close",),
            bound_payee=str(asset),
            bound_idempotency_key=slot_id,
            single_use=True,
            policy_version="v9/1",
            audience=ENROLLED_EFFECT_AUDIENCE,
            expires_at=float(c["expiry"]),
        ),
        now=time.time(),
    )
    obs = receiver.begin_observation(recv_ns, str(asset), protected_scope=())
    from .effect_routes import RouteCatalog
    profile_pin = {
        "allowed_resources": [str(asset)],
        "policy_digest": digest([route.route_id, route.route_version]),
        "environment_class": "cpu_replay",
        "precommitted_na": ["physical_transition_observed"],
    }
    RouteCatalog(host).register_route(
        route_id=route.route_id,
        route_version=route.route_version,
        receiver_namespace=recv_ns,
        receiver_relpath="v9-orders.sqlite",
        trusted_pubkey_hex=obs["signer_pubkey_hex"],
        profile_pin=profile_pin,
        profile_pin_digest=digest(profile_pin),
        allow_auto_retry=False,
    )
    res = coord.reserve(
        tenant=tenant,
        site=site,
        upstream_request_id=upstream_req_id,
        target_resource=str(asset),
        expected_revision=0,
        payload=order_payload,
        evidence_refs=[digest(rows)],
        deployment=dep,
        token=cek_tok,
        root_secret=cek_secret,
        receiver_observation=obs,
        legacy_mission=key,
        legacy_grant_id=root,
        legacy_request=leg_req,
        worker_owner="robot-mission",
        assignment={
            "assignment_id": digest(["assignment/1", key, slot_id]),
            "profile_pin": profile_pin,
            "required_claims": ["order_persisted", "inspection_justified"],
            "deadline_at": float(c["expiry"]),
            "mission_stream_key": key,
        },
        generation=max(1, int(generation) + 1),
    )
    if res.get("action") == "already_committed":
        return "verified", "receipt_reconciled"
    if not res.get("ok"):
        if res.get("action") == "reconcile_required":
            worker = EffectRecoveryWorker(coord, worker_id="robot-mission-reconcile")
            rec_out = worker.reconcile_slot(
                slot_id=slot_id,
                reconciling_execution_id=norm["execution"].execution_id(),
                receiver=receiver,
                trusted_receiver_pubkeys_hex=[obs["signer_pubkey_hex"]],
            )
            if rec_out.get("state") == EffectOutcome.COMMITTED:
                return "verified", "receipt_reconciled"
            return ("isolated" if rec_out.get("state") == EffectOutcome.ISOLATED_VIOLATION else "pending"), str(rec_out.get("reason") or "in_doubt")
        return "abstained", "authority_denied"

    def _apply_fenced(claim):
        rcpt = receiver.apply_fenced(
            namespace=recv_ns,
            slot_id=claim["slot_id"],
            attempt_id=claim["attempt_id"],
            generation=claim["fence_generation"],
            resource_key=claim["target"],
            expected_revision=0,
            payload=claim["payload"],
            legacy_mission=key,
            legacy_op=op,
        )
        if case == "lost_ack":
            raise TimeoutError("receipt lost")
        return rcpt

    settle_out = coord.execute_and_settle(
        slot_id=slot_id,
        execution_id=res["execution_id"],
        attempt_seq=1,
        expected_fence_generation=res["fence_generation"],
        worker_owner="robot-mission",
        policy_epoch="v9/1",
        authorization_digest=digest([root, cek_tok.token_id]),
        apply_fn=_apply_fenced,
    )
    if settle_out.get("state") == EffectOutcome.IN_DOUBT_FENCED:
        worker = EffectRecoveryWorker(coord, worker_id="robot-mission-reconcile")
        settle_out = worker.reconcile_slot(
            slot_id=slot_id,
            reconciling_execution_id=res["execution_id"],
            receiver=receiver,
            trusted_receiver_pubkeys_hex=[obs["signer_pubkey_hex"]],
            respect_next_probe_at=False,
        )

    final_state = str(settle_out.get("state") or "")
    if final_state == EffectOutcome.COMMITTED:
        # Export effect-bundle/3 via pure read-only collector (never synthesized from verdict)
        export_mission_effect_bundle_v3(host, key)
        return "verified", "receipt_verified"
    if final_state == EffectOutcome.ISOLATED_VIOLATION:
        return "isolated", str(settle_out.get("reason") or "isolated")
    return "pending", str(settle_out.get("reason") or final_state)


def export_mission_effect_bundle_v3(host, mission_key, *, profile_pin=None):
    """Collect and atomically persist a content-addressed `effect-bundle/3` via EffectPublicationWorker."""
    from pathlib import Path
    from .effect_coordinator import EffectCoordinator
    from .effect_publication import EffectPublicationWorker

    coord = EffectCoordinator(host)
    binding = coord.get_binding_by_legacy_mission(mission_key)
    if binding is None:
        return None
    slot_id = str(binding["slot_id"])
    pub = EffectPublicationWorker(host, owner_incarnation="mission-export")
    res = pub.publish_one(slot_id, receiver_path=host.root / "v9-orders.sqlite")
    if res.get("ok") and res.get("artifact_path"):
        return json.loads(Path(res["artifact_path"]).read_text(encoding="utf-8"))
    # Fallback read-only collection if already published or caller passed custom profile_pin
    from ..core.effect_evaluator_cli import collect_and_build_effect_bundle_v3
    reg_path = host.root / "delivery.sqlite"
    recv_path = host.root / "v9-orders.sqlite"
    return collect_and_build_effect_bundle_v3(
        registry_db=reg_path,
        receiver_db=recv_path,
        slot_id=slot_id,
        profile_pin=profile_pin,
    )


def export_mission_pceb_v2(host, mission_key):
    """Return the persisted `effect-bundle/2` if present, else project real committed v3 rows (legacy reader)."""
    path = host.root / f"pceb_v2_{mission_key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    from ..core.effect_bundle import build_effect_bundle_v2
    from ..core.effect_evaluator_cli import collect_and_build_effect_bundle_v3

    reg_path = host.root / "delivery.sqlite"
    recv_path = host.root / "v9-orders.sqlite"
    if not reg_path.is_file() or not recv_path.is_file():
        return None
    v3 = collect_and_build_effect_bundle_v3(
        registry_db=reg_path,
        receiver_db=recv_path,
        legacy_operation=digest([mission_key, "result"]),
    )
    if v3 is None:
        return None
    ident = v3["identity"]
    slot_id = str(ident["slot_id"])
    target = str(ident["target_resource"])
    claimed = bool(ident["claimed_completed"])
    recv = v3["receiver"]
    events = list(v3["lifecycle"]["events"])
    changes = list(recv.get("changes") or [])
    commit_feed = [
        {
            "seq": int(ch["cursor_seq"]),
            "kind": "committed_write" if ch.get("attributed") == 1 else "unscoped_write",
            "slot_id": ch.get("slot_id"),
            "target": str(ch.get("resource_key") or ""),
        }
        for ch in changes
    ]
    rcpt_ok = claimed and recv.get("receipt") is not None
    obs_ok = bool(v3["observations"].get("pre_dispatch_supported"))
    # Derive independent simulated sensor lineages directly from mission_events
    # (never equate a database read-back / orders_db to a physical sensor).
    phys_obs = []
    try:
        j_events, _ = Journal(host).read(mission_key)
        obs_rows = [e["data"] for e in j_events if e.get("kind") == "observation"]
        if obs_rows:
            last_pkt = obs_rows[-1].get("response") or {}
            frame = last_pkt.get("frame") or {}
            ref = last_pkt.get("reference") or {}
            cam_lineage = str(frame.get("source") or "inspection_camera")
            ref_lineage = str(ref.get("source") or "reference_gauge")
            cam_ok = bool(obs_ok and frame.get("value") is not None and frame.get("calibration") is not None)
            ref_ok = bool(
                obs_ok
                and ref.get("value") is not None
                and ref.get("calibration") is not None
                and ref.get("calibration") != frame.get("calibration")
            )
            phys_obs = [
                {"modality": "inspection_view_evidence", "sensor_lineage_id": cam_lineage, "satisfied": cam_ok},
                {"modality": "reference_gauge_evidence", "sensor_lineage_id": ref_lineage, "satisfied": ref_ok},
            ]
    except (ValueError, KeyError, TypeError, OSError):
        phys_obs = []
    phys_witness = {"observations": phys_obs} if phys_obs else None
    return build_effect_bundle_v2(
        intent={
            "intent_id": str(ident["intent_id"]),
            "target_resource": target,
            "expected_revision": int(ident["expected_revision"]),
            "transition_spec": {"tool": "close", "mission": str(mission_key)},
        },
        deployment={"policy_version": "v9/1"},
        execution={"execution_id": str(ident["originating_execution_id"]), "deployment_id": "v9"},
        slot_id=slot_id,
        target_resource=target,
        claimed_completed=claimed,
        outbox_events=events,
        applied_intervals=[{"seq": 1, "applied": True}] if rcpt_ok else None,
        before_snapshot={target: {"status": "open"}},
        after_snapshot={target: {"status": "closed"}} if rcpt_ok else {target: {"status": "open"}},
        commit_feed=commit_feed,
        allowed_targets=list(v3["assignment"].get("allowed_resources") or [target]),
        physical_witness=phys_witness,
        require_physical_witness=True,
    )


def mission(
    host,
    profile,
    factory,
    seed,
    case,
    arm="C",
    model=None,
    *,
    scope="pilot",
    guard=None,
    generation=0,
):
    model = model or {}
    journal = Journal(host, actor="supervisor-v9", guard=guard)
    legacy = digest(["inspection/1", profile, seed, case, arm, model, scope])
    intent = digest(["pump-order/1", profile, scope, seed, case, arm, "close", 0])
    bindings, binding_head = journal.read(intent)
    if bindings:
        key = bindings[-1]["data"]["execution"]
    else:
        key = legacy
    events, head = journal.read(key)
    if events and not bindings:
        journal.append(intent, None, "bound", execution=key)
    recovered = False
    if events and events[-1]["kind"] == "terminal":
        result = events[-1]["data"]
        if factory is None:
            return result
        probe = factory(seed, case)
        try:
            admit(profile, probe.manifest)
            current = deployment_id(probe.manifest, model)
        finally:
            probe.close()
        if current != events[0]["data"].get("deployment_id"):
            return dict(result, prior_execution=True, requested_deployment=current)
        return result
    if events:
        c = events[0]["data"]
        recovered = factory is not None
        rows = [e["data"] for e in events if e["kind"] == "observation"]
        try:
            state, reason = decide(c, rows, model)
        except (ValueError, TypeError, KeyError, AttributeError):
            state, reason = "isolated", "malformed_observation"
        if state == "observe" or events[-1]["kind"] == "request":
            state, reason = "isolated", "interrupted_observation"
    else:
        session = factory(seed, case)
        try:
            m = json.loads(encode(session.manifest))
            admit(profile, m)
            deployment = deployment_id(m, model)
            abandoned = key
            key = digest(["inspection/2", intent, deployment])
            c = dict(
                intent=intent,
                deployment_id=deployment,
                mission=key,
                asset=f"pump-{seed}",
                profile=profile,
                arm=arm,
                deployment=m,
                expiry=time.time() + 1800,
            )
            changes = [
                (intent, binding_head, "bound", {"execution": key}),
                (key, None, "inspection", c),
            ]
            if bindings and abandoned != key:
                # An older writer may be attempting to fill the orphan. Fence
                # that stream too, and refuse recovery if it already started.
                changes.append((abandoned, None, "superseded", {"execution": key}))
            _, head, *_ = journal.append_batch(*changes)
            rows, state, reason, head = observe(session, c, model, journal, head)
        finally:
            session.close()
    if state == "eligible":
        if guard:
            with host.registry.transaction(True) as db:
                guard(db)
        state, reason = settle(
            host, c, rows, case, generation, reconcile_only=bool(events), scope=scope
        )
    energy = [r["response"].get("energy_mj") for r in rows]
    result = dict(
        mission=key,
        asset=c["asset"],
        case=case,
        state=state,
        reason=reason,
        evidence=digest(rows),
        views=[r["request"]["action"] for r in rows],
        elapsed_ms=rows[-1]["response"]["now_ms"] - 1000 if rows else None,
        energy_mj=sum(energy)
        if energy and all(type(x) is int and x >= 0 for x in energy)
        else None,
        discarded_hints=sum(
            r["hint"] is None and r["response"].get("hint") is not None for r in rows
        ),
    )
    if state != "pending":
        journal.append(key, head, "terminal", **result)
    return dict(result, prior_execution=True) if recovered else result


def deployment_id(manifest, model):
    stable = {
        k: v
        for k, v in manifest.items()
        if k not in ("epoch", "session", "temperature_c", "timestamp")
    }
    return digest(["deployment/1", stable, model])
