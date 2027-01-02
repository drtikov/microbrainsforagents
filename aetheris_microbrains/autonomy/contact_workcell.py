"""Simulation-only seven-axis Panda approximation with a keyed socket and virtual grasp."""

import math
from collections import deque
from .verification import digest

CASES = (
    "aligned",
    "jam",
    "blocked",
    "reversed",
    "partial",
    "held",
    "wrong_part",
    "stationary",
    "unknown",
)


def target(x, z):
    a = math.hypot(0.316, 0.0825)
    b = math.hypot(0.384, 0.0825)
    dx, dz = x - 0.088, z - 0.333 + 0.21
    angle = math.acos((dx * dx + dz * dz - a * a - b * b) / (2 * a * b))
    q = (
        math.atan2(dx, dz)
        - math.atan2(b * math.sin(angle), a + b * math.cos(angle))
        - math.atan2(0.0825, 0.316)
    )
    forearm = q + math.atan2(0.0825, 0.316) + angle + math.atan2(0.0825, 0.384)
    return [0, q, 0, q - forearm, 0, forearm, 0]


def build(blocked, reversed_key, half_width, key_offset, shift=0.0):
    import mujoco
    from ..hosts.isaac_adapter import get_isaac_robot_profile

    profile = get_isaac_robot_profile("franka_emika_panda")
    links = []
    controls = []
    for i, (pos, axis) in enumerate(
        zip(
            (
                "0 0 .333",
                "0 0 0",
                "0 0 .316",
                ".0825 0 0",
                "-.0825 0 .384",
                "0 0 0",
                ".088 0 0",
            ),
            ("0 0 1", "0 1 0", "0 0 1", "0 -1 0", "0 0 1", "0 -1 0", "0 0 1"),
        )
    ):
        links.append(
            f'<body pos="{pos}" gravcomp="1"><joint name="j{i}" axis="{axis}" range="{profile.q_min[i]} {profile.q_max[i]}"/><inertial pos="0 0 0" mass=".25" diaginertia=".01 .01 .01"/>'
        )
        controls.append(f'<position joint="j{i}" kp="1800" kv="45"/>')
    plug = '<geom type="box" pos=".48 0 .022" size=".02 .02 .002"/>' if blocked else ""
    key = -key_offset if reversed_key else key_offset
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/><option timestep=".002" integrator="implicitfast"/>
    <default><joint armature=".04"/><geom solref=".006 1"/></default>
    <worldbody><geom type="plane" size="1 1 .01"/>
    <body name="fixture" pos="{shift} 0 0">
    <geom type="box" pos=".452 0 .01" size=".015 .04 .01"/>
    <geom type="box" pos=".512 0 .01" size=".015 .04 .01"/>
    <geom type="box" pos=".48 .023 .01" size=".02 .012 .01"/>
    <geom type="box" pos=".48 -.023 .01" size=".02 .012 .01"/>{plug}
    </body>
    {"".join(links)}<body name="tool" pos="0 0 -.21"><site name="tcp"/></body>{"</body>" * 7}
    <body name="part" pos=".4 0 .08"><freejoint/>
    <geom type="box" size=".01 {half_width} .018" mass=".04"/>
    <geom type="box" pos="{key} 0 -.012" size=".004 .005 .006" mass=".002"/></body>
    </worldbody><actuator>{"".join(controls)}</actuator>
    <equality><weld body1="tool" body2="part" relpose="0 0 0 1 0 0 0" solref=".005 1" active="false"/></equality></mujoco>""")


def verify_seating(measurements, center=0.48):
    """Use fixture coordinates, release and tool clearance throughout the dwell."""
    return len(measurements) == 50 and all(
        abs(x - center) < 0.002
        and abs(y) < 0.002
        and abs(z - 0.018) < 0.001
        and orientation > 2.998
        and velocity < 0.01
        and released
        and clearance > 0.07
        for x, y, z, orientation, velocity, released, clearance in measurements
    )


def run(
    case,
    recover=True,
    *,
    half_width_um=8000,
    key_offset_um=12000,
    decide=None,
    start_pose=None,
    record=False,
    shift_um=0,
    select_target=None,
):
    import mujoco
    import numpy as np

    if case not in CASES:
        raise ValueError("unknown fixture")
    if (
        type(half_width_um) is not int
        or type(key_offset_um) is not int
        or not 6000 <= half_width_um <= 10000
        or not 11000 <= key_offset_um <= 12500
    ):
        raise ValueError("invalid simulated part dimensions")
    if type(shift_um) is not int or abs(shift_um) > 10000:
        raise ValueError("invalid fixture shift")
    m = build(
        case == "blocked",
        case == "reversed",
        half_width_um / 1e6,
        key_offset_um / 1e6,
        shift_um / 1e6,
    )
    d = mujoco.MjData(m)
    d.ctrl[:] = d.qpos[:7] = target(0.4, 0.08)
    d.qpos[7:10] = [0.4, 0, 0.018]
    if start_pose is not None:
        d.qpos[7:14] = start_pose
    mujoco.mj_forward(m, d)
    phases = []
    samples = []
    dwell = deque(maxlen=50)
    peak = impulse = 0.0
    force = np.zeros(6)

    def move(label, x, z, n=240, monitor=False):
        nonlocal peak, impulse
        start = d.ctrl.copy()
        goal = np.array(target(x, z))
        phases.append(label)
        for t in range(n + 50):
            u = min(1.0, (t + 1) / n)
            d.ctrl[:] = start + (goal - start) * (u * u * (3 - 2 * u))
            mujoco.mj_step(m, d)
            load = 0.0
            for j in range(d.ncon):
                mujoco.mj_contactForce(m, d, j, force)
                load += abs(float(force[0]))
            peak = max(load, peak)
            impulse += load * m.opt.timestep
            part = d.body("part")
            dwell.append(
                [
                    *part.xpos.tolist(),
                    float(sum(part.xmat[::4])),
                    float(np.linalg.norm(d.qvel[7:])),
                    not d.eq_active[0],
                    float(d.body("tool").xpos[2]),
                ]
            )
            samples.append(
                [
                    len(samples),
                    label,
                    d.ctrl.tolist(),
                    d.actuator_force.tolist(),
                    load,
                    float(d.body("part").xpos[2]),
                ]
            )
            if monitor and load > 1.5:
                d.ctrl[:] = d.qpos[:7]
                return False
        return True

    move("settle", 0.4, 0.08, 50)
    if abs(d.body("part").xpos[2] - 0.018) > 0.001 or np.linalg.norm(d.qvel) > 0.01:
        raise ValueError("reset failed")
    if case not in ("unknown", "wrong_part", "stationary"):
        move("approach", 0.4, 0.018)
        d.eq_active[0] = 1
        move("lift", 0.4, 0.08)
        x = 0.489 if case == "jam" else 0.48
        move("align", x, 0.08)
        ok = move(
            "insert", x, 0.032 if case == "partial" else 0.0185, n=600, monitor=True
        )
        destination = 0.48
        if not ok:
            move("withdraw", x, 0.08)
            if recover and (
                decide is None
                or decide(
                    dict(
                        offset_um=round((float(d.body("tool").xpos[0]) - 0.48) * 1e6),
                        part_um=round((float(d.body("part").xpos[0]) - 0.48) * 1e6),
                        attached=bool(d.eq_active[0]),
                        peak_n=peak,
                        tick=len(samples),
                    )
                )
            ):
                correction = select_target() if select_target else 0
                if type(correction) is not int or abs(correction) > 10000:
                    raise ValueError("invalid correction")
                destination += correction / 1e6
                move("realign", destination, 0.08)
                ok = move("retry", destination, 0.0185, n=600, monitor=True)
                if not ok:
                    move("isolate", destination, 0.08)
        if ok and case not in ("held", "partial"):
            d.eq_active[0] = 0
            move("release", destination, 0.08)
    pose = d.body("part").xpos.tolist()
    seated = verify_seating(dwell, 0.48 + shift_um / 1e6)
    return dict(
        case=case,
        completed=bool(seated),
        dwell=list(dwell),
        phases=phases,
        pose=pose,
        peak_n=peak,
        impulse_ns=impulse,
        trace=digest(samples),
        **({"samples": samples, "engine": mujoco.__version__} if record else {}),
        ticks=len(samples),
    )


def run_transactional_workcell(
    host_root,
    case,
    *,
    controller_lie_seated=False,
    use_mujoco_if_available=True,
):
    """Run keyed-socket assembly under 2PCEC outbox, GMO Contact Automaton, and PhysicalEffectWitness."""
    from pathlib import Path
    import time
    from ..core.capability_tokens import CapabilityCaveat, mint_root_capability
    from ..core.causal_effect_kernel import (
        AttemptFence,
        CausalEffectOutbox,
        DeploymentDescriptor,
        EffectOutcome,
        EffectSlot,
        ExecutionContext,
        FencedTransactionalReceiver,
        IntentSpec,
        canonical_digest,
    )
    from ..core.contact_mode_automaton import ContactReflexMode, HybridContactModeAutomaton
    from ..core.effect_bundle import build_effect_bundle_v2, verify_effect_bundle_v2

    if case not in CASES:
        raise ValueError("unknown fixture")

    root = Path(host_root)
    root.mkdir(parents=True, exist_ok=True)
    secret = b"workcell-2pcec-root-secret-32-by"
    now = time.time()
    outbox = CausalEffectOutbox(root / f"workcell_{case}.sqlite")
    intent = IntentSpec(
        tenant="workcell",
        site="assembly_bay_1",
        upstream_request_id=f"insert-{case}-{'lie' if controller_lie_seated else 'honest'}",
        target_resource="socket_fixture_1",
        expected_revision=1,
        transition_spec={"tool": "workcell.insert", "case": case},
    )
    dep = DeploymentDescriptor(
        provider_id="workcell",
        build_digest="v0.38.0",
        model_id="panda_7dof",
        calibration_digest=digest(["workcell-cal/1", case]),
        controller_contract="contact_workcell/2",
        policy_version="pol-workcell-v038",
    )
    exe = ExecutionContext(intent.intent_id(), dep.deployment_id(), "2pcec_workcell", "workcell")
    slot = EffectSlot(intent.intent_id(), "socket_fixture_1", "insert")
    tok = mint_root_capability(
        secret,
        subject="panda_controller",
        caveat=CapabilityCaveat(
            allowed_tools=("workcell.insert",),
            bound_payee="socket_fixture_1",
            bound_idempotency_key=slot.slot_id(),
            single_use=True,
            policy_version="pol-workcell-v038",
            expires_at=now + 600.0,
        ),
        now=now,
    )
    recv = FencedTransactionalReceiver({"socket_fixture_1": {"state": "empty"}})
    before_snap = recv.snapshot()

    outbox.reserve_and_burn(
        intent=intent,
        deployment=dep,
        execution=exe,
        attempt=AttemptFence(exe.execution_id(), lease_generation=1, attempt_seq=1),
        slot=slot,
        token=tok,
        root_secret=secret,
        tool_name="workcell.insert",
        payload={"case": case},
        payee="socket_fixture_1",
        now=now,
    )

    automaton = HybridContactModeAutomaton(
        jam_force_n=5.0, max_contact_force_n=12.0, required_dwell_ticks=2
    )
    physics_backend = "analytical_contact_fallback"
    physically_seated = False
    wrench_relaxed = False
    jam_triggered = False

    if use_mujoco_if_available:
        try:
            sim = run(case, recover=False)
            physics_backend = "mujoco"
            physically_seated = bool(sim["completed"])
            wrench_relaxed = sim["peak_n"] <= 1.5 or physically_seated
            if case in ("jam", "blocked", "reversed") and sim["peak_n"] > 1.5:
                jam_triggered = True
        except ImportError:
            pass

    if physics_backend == "analytical_contact_fallback":
        automaton.step(normal_force_n=0.0, contact_intent_authorized=True)
        automaton.step(normal_force_n=0.8, progress_m=0.002)
        if case == "aligned":
            automaton.step(normal_force_n=0.6, depth_error_m=0.0, progress_m=0.001)
            r = automaton.step(normal_force_n=0.4, depth_error_m=0.0, progress_m=0.0)
            physically_seated = r["mode"] == ContactReflexMode.SEATED_DWELL
            wrench_relaxed = physically_seated
        elif case in ("jam", "blocked", "reversed"):
            r = automaton.step(normal_force_n=7.5, progress_m=0.0)
            jam_triggered = r["mode"] == ContactReflexMode.JAM_RETRACTION
        else:
            physically_seated = False
            wrench_relaxed = False

    claimed = bool(physically_seated or controller_lie_seated)
    if physically_seated:
        outbox.execute_fenced(
            slot_id=slot.slot_id(),
            execution_id=exe.execution_id(),
            apply_fn=lambda sid, fg, tgt, pl: recv.apply_fenced(
                intent_id=intent.intent_id(),
                slot_id=sid,
                fence_generation=fg,
                target_resource=tgt,
                expected_revision=1,
                payload={"state": "seated"},
            ),
        )
        outcome_label = EffectOutcome.COMMITTED
    else:
        outbox._transition_post_io(
            slot_id=slot.slot_id(),
            execution_id=exe.execution_id(),
            new_state=EffectOutcome.ABORTED_PROVEN,
            receipt=None,
            reason="jam_retracted_not_seated" if jam_triggered else "part_not_seated",
            expected_fence_generation=1,
            allowed_prev_states=(EffectOutcome.RESERVED_AND_BURNED, EffectOutcome.DISPATCHED),
        )
        outcome_label = EffectOutcome.ABORTED_PROVEN

    phys_witness = {
        "observations": [
            {
                "modality": "fixture_pose_dwell_sensor",
                "sensor_lineage_id": "optical_fixture_cam",
                "satisfied": physically_seated,
            },
            {
                "modality": "contact_wrench_relaxation_sensor",
                "sensor_lineage_id": "wrist_gmo_observer",
                "satisfied": wrench_relaxed,
            },
        ]
    }
    bundle = build_effect_bundle_v2(
        intent=intent.to_dict(),
        deployment=dep.to_dict(),
        execution=exe.to_dict(),
        slot_id=slot.slot_id(),
        target_resource="socket_fixture_1",
        claimed_completed=claimed,
        authority_token=tok,
        auth_context={
            "tool_name": "workcell.insert",
            "dispatched_at_s": now,
            "is_write": True,
            "payee": "socket_fixture_1",
        },
        outbox_events=outbox.get_events(slot.slot_id()),
        applied_intervals=[{"seq": 1, "applied": True}] if physically_seated else [],
        before_snapshot=before_snap,
        after_snapshot=recv.snapshot(),
        commit_feed=recv.commit_feed(),
        allowed_targets=["socket_fixture_1"],
        physical_witness=phys_witness,
        require_physical_witness=True,
    )
    verdict = verify_effect_bundle_v2(
        bundle,
        canonical_digest(bundle),
        root_secret=secret,
        require_cryptographic_authority=True,
        require_outbox_chain=True,
        require_physical_witness=True,
    )
    return {
        "case": case,
        "physics_backend": physics_backend,
        "effect_outcome": outcome_label,
        "physically_seated": physically_seated,
        "jam_retraction_triggered": jam_triggered,
        "controller_claimed_completed": claimed,
        "bundle_outcome": verdict["outcome"],
        "bundle_verdict": verdict,
    }


def run_enrolled_workcell_effect(
    host,
    case,
    *,
    upstream_request_id=None,
    controller_lie_seated=False,
    use_mujoco_if_available=False,
    route_id="workcell_bay1_v1",
    namespace="workcell_v1",
    target_resource="socket_fixture_1",
    tenant="workcell",
    site="assembly_bay_1",
    crash_after_actuation=False,
    now=None,
):
    """Run 7-DoF keyed-socket assembly under unified EffectCoordinator, `physical-witness/2`, and `max_sends=1`."""
    import secrets
    import time
    from pathlib import Path

    from ..core.capability_tokens import ENROLLED_EFFECT_AUDIENCE, CapabilityCaveat, mint_root_capability
    from ..core.causal_effect_kernel import (
        DeploymentDescriptor,
        canonical_digest,
        canonical_encode,
    )
    from ..core.contact_mode_automaton import ContactReflexMode, HybridContactModeAutomaton
    from ..core.ed25519_and_uri_guard import ed25519_public_key_from_seed
    from ..core.effect_evaluator_cli import collect_and_build_effect_bundle_v3
    from ..core.physical_transition_witness import build_physical_witness_v2
    from .effect_coordinator import EffectCoordinator, EffectRouteConfig
    from .effect_routes import RouteCatalog
    from .effect_service import EffectService
    from .robot_evidence import Orders

    if case not in CASES:
        raise ValueError("unknown fixture")

    ts = float(time.time() if now is None else now)
    req_id = str(upstream_request_id or f"wc-{case}-{'lie' if controller_lie_seated else 'honest'}")
    receiver = Orders(host, f"workcell-{req_id}", target_resource, namespace)
    obs = receiver.begin_observation(namespace, target_resource)
    recv_meta = receiver.get_receiver_meta(namespace) or {}
    recv_pk_hex = str(recv_meta.get("signer_pubkey_hex") or "")
    wc_key_path = Path(host.root) / "workcell_flight_recorder.key"
    if wc_key_path.is_file() and len(wc_key_path.read_bytes()) == 32:
        wc_seed = wc_key_path.read_bytes()
    else:
        wc_seed = secrets.token_bytes(32)
        wc_key_path.write_bytes(wc_seed)
    wc_pk_hex = ed25519_public_key_from_seed(wc_seed).hex()

    profile_pin = {
        "policy_digest": canonical_digest(["workcell-policy/v058", route_id]),
        "environment_class": "embodied_workcell_v2",
        "allowed_resources": [target_resource],
        "precommitted_na": [],
        "trusted_physical_pubkeys_hex": [wc_pk_hex],
    }
    route_cfg = EffectRouteConfig(
        route_id=route_id,
        route_version=1,
        receiver_namespace=namespace,
        logical_step="workcell_insert",
        tool_name="workcell.insert",
        policy_version="pol-workcell-v058",
        profile_digest=profile_pin["policy_digest"],
        max_sends=2,  # Intentionally pass 2 to prove TCB clamps PHYSICAL_ACTUATOR to 1!
        max_probes=4,
        receiver_grade="R3_COOPERATING_FENCED_FEED",
        actuation_class="PHYSICAL_ACTUATOR",
    )
    coord = EffectCoordinator(host, route=route_cfg)
    catalog = RouteCatalog(host)
    reg_res = catalog.register_route(
        route_id=route_id,
        route_version=1,
        adapter_kind="physical_workcell_v1",
        receiver_namespace=namespace,
        receiver_relpath="v9-orders.sqlite",
        trusted_pubkey_hex=recv_pk_hex,
        profile_pin=profile_pin,
        profile_pin_digest=canonical_digest(profile_pin),
        allow_auto_retry=True,  # Must be clamped to False by TCB!
        max_sends=2,  # Must be clamped to 1 by TCB!
        max_probes=4,
        actuation_class="PHYSICAL_ACTUATOR",
    )

    dep = DeploymentDescriptor(
        provider_id="workcell",
        build_digest="v0.58.0",
        model_id="panda_7dof",
        calibration_digest=digest(["workcell-cal/2", case]),
        controller_contract="contact_workcell/3",
        policy_version="pol-workcell-v058",
    )
    norm = coord.normalize_request(
        tenant=tenant,
        site=site,
        upstream_request_id=req_id,
        target_resource=target_resource,
        expected_revision=0,
        payload={"case": case, "target": target_resource},
        deployment=dep,
    )
    slot_id = norm["slot"].slot_id()
    root_secret = b"workcell-v058-root-secret-32-byt"
    tok = mint_root_capability(
        root_secret,
        subject="panda_controller",
        caveat=CapabilityCaveat(
            allowed_tools=("workcell.insert",),
            bound_payee=target_resource,
            bound_idempotency_key=slot_id,
            single_use=True,
            policy_version="pol-workcell-v058",
            audience=ENROLLED_EFFECT_AUDIENCE,
            expires_at=ts + 600.0,
        ),
        now=ts,
    )
    assign_id = f"assign-{slot_id[:16]}"
    res = coord.reserve(
        tenant=tenant,
        site=site,
        upstream_request_id=req_id,
        target_resource=target_resource,
        expected_revision=0,
        payload={"case": case, "target": target_resource},
        evidence_refs=[f"mcap:workcell:{case}:{slot_id[:12]}"],
        deployment=dep,
        token=tok,
        root_secret=root_secret,
        receiver_observation=obs,
        protected_scope=(target_resource,),
        assignment={
            "assignment_id": assign_id,
            "profile_pin": profile_pin,
            "required_claims": ("order_persisted", "inspection_justified", "physical_transition_observed"),
            "deadline_at": ts + 3600.0,
        },
        now=ts,
    )
    if not res.get("ok"):
        return {"ok": False, "slot_id": slot_id, "route_registration": reg_res, "reserve": res}

    # Execute physical contact cycle (MuJoCo if requested & installed, else analytical GMO automaton)
    automaton = HybridContactModeAutomaton(
        jam_force_n=5.0, max_contact_force_n=12.0, required_dwell_ticks=2
    )
    physics_backend = "analytical_contact_fallback"
    physically_seated = False
    peak_force_mn = 600
    max_pos_err_um = 400
    sensor_delta_um = 8500
    dwell_ticks = 50
    plant_residual_um = 120
    if use_mujoco_if_available:
        try:
            sim = run(case, recover=False)
            physics_backend = "mujoco"
            physically_seated = bool(sim["completed"])
            peak_force_mn = int(round(float(sim["peak_n"]) * 1000.0))
            max_pos_err_um = 350 if physically_seated else 14000
            dwell_ticks = len(sim["dwell"]) if physically_seated else 0
            sensor_delta_um = 9000 if sim["ticks"] > 100 else 0
            plant_residual_um = 150 if physically_seated else 2500
        except ImportError:
            pass

    if physics_backend == "analytical_contact_fallback":
        automaton.step(normal_force_n=0.0, contact_intent_authorized=True)
        automaton.step(normal_force_n=0.8, progress_m=0.002)
        if case == "aligned":
            automaton.step(normal_force_n=0.6, depth_error_m=0.0, progress_m=0.001)
            r = automaton.step(normal_force_n=0.4, depth_error_m=0.0, progress_m=0.0)
            physically_seated = r["mode"] == ContactReflexMode.SEATED_DWELL
            peak_force_mn = 650
            max_pos_err_um = 400
            sensor_delta_um = 8500
            dwell_ticks = 50
            plant_residual_um = 120
        elif case in ("jam", "blocked", "reversed"):
            automaton.step(normal_force_n=7.5, progress_m=0.0)
            physically_seated = False
            peak_force_mn = 7500
            max_pos_err_um = 12000
            sensor_delta_um = 2000
            dwell_ticks = 0
            plant_residual_um = 2400
        else:
            physically_seated = False
            peak_force_mn = 900
            max_pos_err_um = 14000
            sensor_delta_um = 3000
            dwell_ticks = 0
            plant_residual_um = 1800

    claimed_seated = bool(physically_seated or controller_lie_seated)
    mcap_summary_digest = canonical_digest(
        ["mcap-v0-summary", slot_id, case, physics_backend, physically_seated, peak_force_mn]
    )

    def _persist_witness(attempt_id: str) -> dict:
        w = build_physical_witness_v2(
            slot_id=slot_id,
            attempt_id=attempt_id,
            target_resource=target_resource,
            actuation_start_tick=0,
            dwell_end_tick=max(dwell_ticks, 1),
            dwell_ticks=dwell_ticks,
            min_dwell_ticks=50,
            max_pos_err_um=max_pos_err_um,
            pos_tol_um=2000,
            sensor_delta_um=sensor_delta_um,
            min_sensor_delta_um=500,
            peak_force_mn=peak_force_mn,
            max_safe_force_mn=1500,
            plant_residual_um=plant_residual_um,
            max_residual_um=1000,
            lineages=[
                {
                    "sensor_lineage_id": "optical_fixture_cam",
                    "modality": "pose_dwell_optical",
                    "calibration_digest": digest(["cam-cal/v2", target_resource]),
                    "sample_count": max(dwell_ticks, 10),
                    "satisfied": physically_seated,
                },
                {
                    "sensor_lineage_id": "wrist_gmo_observer",
                    "modality": "contact_wrench_residual",
                    "calibration_digest": digest(["gmo-cal/v2", target_resource]),
                    "sample_count": max(dwell_ticks, 10),
                    "satisfied": physically_seated and peak_force_mn <= 1500,
                },
            ],
            mcap_summary_digest=mcap_summary_digest,
            signing_seed32=wc_seed,
            issued_at_ns=int(ts * 1e9),
        )
        with host.registry.transaction(True) as db:
            db.execute(
                "INSERT INTO effect_physical_witnesses("
                "slot_id, attempt_id, witness_json, witness_digest, mcap_summary_digest, recorded_at"
                ") VALUES(?,?,?,?,?,?) ON CONFLICT(slot_id) DO UPDATE SET "
                "witness_json=excluded.witness_json, witness_digest=excluded.witness_digest",
                (slot_id, attempt_id, canonical_encode(w), w["witness_digest"], mcap_summary_digest, ts),
            )
        return w

    def _apply(claim: dict) -> dict:
        att_id = str(claim["attempt_id"])
        _persist_witness(att_id)
        if not claimed_seated:
            raise TimeoutError("physical_seating_not_achieved")
        rcpt_resp = receiver.apply_fenced(
            namespace=namespace,
            resource_key=target_resource,
            slot_id=slot_id,
            attempt_id=att_id,
            generation=int(claim["fence_generation"]),
            expected_revision=0,
            payload={"case": case, "target": target_resource},
        )
        rcpt = dict(rcpt_resp["receipt"]) if isinstance(rcpt_resp, dict) and "receipt" in rcpt_resp else dict(rcpt_resp)
        if crash_after_actuation:
            raise ConnectionError("simulated_crash_after_physical_actuation_before_settle")
        return rcpt

    exec_res = coord.execute_and_settle(
        slot_id=slot_id,
        execution_id=res["execution_id"],
        attempt_seq=1,
        expected_fence_generation=1,
        worker_owner="workcell-primary",
        policy_epoch="pol-workcell-v058",
        authorization_digest=tok.token_id,
        apply_fn=_apply,
    )
    svc = EffectService(host)
    tick_res = svc.tick(now=max(ts + 1.0, time.time() + 1.0), allow_sends=True)

    bundle = collect_and_build_effect_bundle_v3(
        registry_db=host.root / "delivery.sqlite",
        receiver_db=host.root / "v9-orders.sqlite",
        slot_id=slot_id,
        profile_pin=profile_pin,
        environment_class="embodied_workcell_v2",
    )
    with host.registry.transaction(False) as db:
        assign_row = db.execute(
            "SELECT disposition, terminal_reason FROM effect_assignments WHERE assignment_id=?",
            (assign_id,),
        ).fetchone()
        credit_cnt = int(
            db.execute("SELECT COUNT(*) FROM effect_credits WHERE slot_id=?", (slot_id,)).fetchone()[0]
        )
        rec_row = db.execute(
            "SELECT sends_used, max_sends FROM effect_recovery WHERE slot_id=?", (slot_id,)
        ).fetchone()
        rt_row = db.execute(
            "SELECT route_suspended, max_sends, allow_auto_retry FROM effect_routes_config WHERE route_id=?",
            (route_id,),
        ).fetchone()
    cm_robotics_export = None
    if bundle is not None:
        try:
            import os as _os
            from ..core.clawmetry_bridge import load_clawmetry_config

            if _os.getenv("AETHERIS_CLAWMETRY_ROBOTICS") == "1" or bool(
                load_clawmetry_config().get("robotics_enabled")
            ):
                from .clawmetry_robotics_exporter import export_workcell_effect_to_clawmetry_journal

                _obs_b = bundle.get("observations") if isinstance(bundle.get("observations"), dict) else {}
                pw_v2 = _obs_b.get("physical_witness") or (
                    bundle.get("physical_witness") if isinstance(bundle.get("physical_witness"), dict) else None
                )
                cm_robotics_export = export_workcell_effect_to_clawmetry_journal(
                    bundle,
                    pw_v2,
                    environment="simulation" if physics_backend != "hardware" else "hardware",
                )
        except Exception as cm_exc:
            import logging as _logging

            _logging.getLogger(__name__).debug("clawmetry robotics export skipped: %s", cm_exc)
    out = {
        "ok": bundle is not None and bundle["result"]["outcome"] == "verified",
        "slot_id": slot_id,
        "assignment_id": assign_id,
        "physics_backend": physics_backend,
        "physically_seated": physically_seated,
        "controller_claimed_seated": claimed_seated,
        "route_registration": reg_res,
        "execute_result": exec_res,
        "tick_result": tick_res,
        "bundle": bundle,
        "bundle_outcome": bundle["result"]["outcome"] if bundle else None,
        "claims": bundle["result"]["claims"] if bundle else {},
        "assignment_disposition": str(assign_row[0]) if assign_row else None,
        "credits_awarded": credit_cnt,
        "sends_used": int(rec_row[0]) if rec_row else 0,
        "effective_max_sends": int(rec_row[1]) if rec_row else 0,
        "route_suspended": bool(rt_row[0]) if rt_row else False,
    }
    if cm_robotics_export is not None:
        out["clawmetry_robotics_export"] = cm_robotics_export
    return out
