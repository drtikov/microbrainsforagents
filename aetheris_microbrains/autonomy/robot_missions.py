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


def settle(host, c, rows, case, generation=0, reconcile_only=False):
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
    receiver = Orders(host, key, asset)
    receiver.fence(c.get("intent", key), generation)
    # Execute transactional 2PCEC outbox co-commit & PCEB v2 bundle alongside legacy Orders table.
    cek = None
    cek_slot = None
    cek_intent = None
    cek_dep = None
    cek_exe = None
    cek_tok = None
    cek_secret = b"aetheris-robot-mission-cek-key32"
    if not getattr(host, "readonly", False):
        from ..core.capability_tokens import CapabilityCaveat, mint_root_capability
        from ..core.causal_effect_kernel import (
            AttemptFence,
            CausalEffectOutbox,
            DeploymentDescriptor,
            EffectSlot,
            ExecutionContext,
            IntentSpec,
        )
        cek = CausalEffectOutbox(host.root / "cek_v36.sqlite")
        cek_intent = IntentSpec(
            tenant=str(c.get("issuer") or "fixture"),
            site=str(c["profile"]),
            upstream_request_id=str(c.get("intent", key)),
            target_resource=str(asset),
            expected_revision=0,
            transition_spec={"tool": "close", "mission": str(key)},
        )
        cek_dep = DeploymentDescriptor(
            provider_id=str(c["profile"]),
            build_digest=str(c["deployment"]),
            model_id="inspection",
            calibration_digest=digest(["calibration/1", c["profile"], c["deployment"]]),
            controller_contract="inspection/2",
            policy_version="v9/1",
        )
        cek_exe = ExecutionContext(cek_intent.intent_id(), cek_dep.deployment_id(), "default", "v9")
        cek_slot = EffectSlot(cek_intent.intent_id(), str(asset), str(key))
        cek_tok = mint_root_capability(
            cek_secret,
            subject=str(c.get("subject") or "observer"),
            caveat=CapabilityCaveat(
                allowed_tools=("close",),
                bound_payee=str(asset),
                bound_idempotency_key=cek_slot.slot_id(),
                single_use=True,
                policy_version="v9/1",
                expires_at=float(c["expiry"]),
            ),
            now=time.time(),
        )
        cek.register_execution(intent=cek_intent, deployment=cek_dep, execution=cek_exe)
        if not reconcile_only and case != "revoked":
            cek.reserve_and_burn(
                intent=cek_intent,
                deployment=cek_dep,
                execution=cek_exe,
                attempt=AttemptFence(cek_exe.execution_id(), lease_generation=max(1, int(generation) + 1), attempt_seq=1),
                slot=cek_slot,
                token=cek_tok,
                root_secret=cek_secret,
                tool_name="close",
                payload={"mission": str(key), "evidence": digest(rows)},
                payee=str(asset),
                now=time.time(),
            )

    def _record_pceb_v2(outcome_state: str, receipt_obj: object = None) -> None:
        if cek is None or cek_slot is None or cek_intent is None or cek_dep is None or cek_exe is None:
            return
        from ..core.effect_bundle import build_effect_bundle_v2
        bundle_path = host.root / f"pceb_v2_{key}.json"
        verified_ok = outcome_state == "verified" and receipt_obj is not None
        phys_witness = {
            "observations": [
                {"modality": "receiver_receipt_readback", "sensor_lineage_id": "orders_db", "satisfied": verified_ok},
                {"modality": "inspection_view_evidence", "sensor_lineage_id": "inspection_camera", "satisfied": bool(rows)},
            ]
        }
        bundle = build_effect_bundle_v2(
            intent=cek_intent.to_dict(),
            deployment=cek_dep.to_dict(),
            execution=cek_exe.to_dict(),
            slot_id=cek_slot.slot_id(),
            target_resource=str(asset),
            claimed_completed=verified_ok,
            authority_token=cek_tok,
            outbox_events=cek.get_events(cek_slot.slot_id()),
            applied_intervals=[{"seq": 1, "applied": True}] if verified_ok else None,
            before_snapshot={str(asset): {"status": "open"}},
            after_snapshot={str(asset): {"status": "closed"}} if verified_ok else {str(asset): {"status": "open"}},
            commit_feed=[{"seq": 1, "kind": "committed_write", "slot_id": cek_slot.slot_id(), "target": str(asset)}] if verified_ok else [],
            allowed_targets=[str(asset)],
            physical_witness=phys_witness,
            require_physical_witness=True,
        )
        bundle_path.write_text(encode(bundle), encoding="utf-8")

    # A previous process may have died after commit. Read-back never reissues
    # the effect, even when the original grant has since expired.
    op = digest([key, "result"])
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
        if previous == "settled" or store.transition(
            op, previous, "settled", dict(evidence=digest(receipt))
        ):
            _record_pceb_v2("verified", receipt)
            return "verified", "receipt_reconciled"
        return "pending", "receipt_pending"

    if reconcile_only:
        return "isolated", "unresolved_prior_effect"

    def apply(op, data):
        receiver.apply(op, data)
        if case == "lost_ack":
            raise TimeoutError("receipt lost")

    if case == "revoked":
        store.revoke(root)
    try:
        state = dispatcher.send(
            "close", asset, payload(c, rows), apply, receiver.lookup, deduplicate=True
        )
    except PermissionError:
        return "abstained", "authority_denied"
    if state == "settled":
        _record_pceb_v2("verified", receiver.lookup(op))
        return "verified", "receipt_verified"
    _record_pceb_v2("isolated" if state == "isolated" else "pending", None)
    return ("isolated" if state == "isolated" else "pending"), state


def export_mission_pceb_v2(host, mission_key):
    """Return the persisted `effect-bundle/2` with PhysicalEffectWitness for `mission_key`, if present."""
    path = host.root / f"pceb_v2_{mission_key}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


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
            host, c, rows, case, generation, reconcile_only=bool(events)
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
