"""Tests for Mini-OS 16–21 (Universal Runtime, Cross-Domain Federation, Monotonic Perception, Blast Radius, Offline Lease, Formal Verifier) and Domains 21–26."""

from __future__ import annotations

import json
import time

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.cross_domain_federation import (
    CrossDomainFederationBus,
    FederatedActionStep,
    mint_resource_lease,
    verify_resource_lease,
)
from aetheris_microbrains.core.domain_cartridges import CARTRIDGE_DOMAINS, build_builtin_domain_specs
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway, SUPPORTED_DOMAIN_MODES
from aetheris_microbrains.core.universal_runtime import (
    DeterministicStateMachine,
    DisconnectedAutonomyLease,
    DomainExtensionSpec,
    FieldBound,
    HumanAuthorityQuorum,
    MonotonicPerceptionGate,
    PerceptionAttestation,
    PolytopeConstraint,
    StateMachineSpec,
    TopologyBlastRadiusGuard,
    verify_all_domain_specs,
    verify_domain_spec,
)


def test_minios16_fsm_dwell_safe_halt_and_custom_cartridge():
    fsm_spec = StateMachineSpec(
        states=("INIT", "ACTIVE", "SAFE_HALT"),
        initial_state="INIT",
        safe_halt_state="SAFE_HALT",
        transitions={
            "INIT": {"start": "ACTIVE", "halt": "SAFE_HALT"},
            "ACTIVE": {"stop": "INIT", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"ACTIVE": 10.0},
    )
    fsm = DeterministicStateMachine(fsm_spec, started_at_s=100.0)
    assert fsm.transition("start", now_s=101.0)["allowed"] is True
    # Cooldown active blocks normal stop
    blocked = fsm.transition("stop", now_s=102.0)
    assert blocked["allowed"] is False and "dwell_cooldown_active" in blocked["reason"]
    # Emergency halt bypasses dwell cooldown and is absorbing
    halted = fsm.transition("halt", now_s=102.5)
    assert halted["allowed"] is True and halted["state"] == "SAFE_HALT"
    after = fsm.transition("stop", now_s=200.0)
    assert after["allowed"] is False and "absorbing_safe_halt" in after["reason"]

    # Dynamic custom domain mounted onto DomainEnvelopeGateway
    gw = DomainEnvelopeGateway(domain_mode="auto")
    custom_spec = DomainExtensionSpec(
        domain="custom_mining",
        tool_prefixes=("haul_truck_",),
        bounds=(FieldBound("speed_mps", 0.0, 8.0, 2.0),),
    )
    gw.register_domain_spec(custom_spec)
    now_s = time.time()
    res = gw.evaluate_tool_call("haul_truck_drive", {"speed_mps": 25.0, "observed_at_s": now_s}, now_s=now_s)
    assert res["matched"] is True and res["domain"] == "custom_mining"
    assert res["action"] == "project"
    assert res["updated_args"]["speed_mps"] == 8.0


def test_minios17_cross_domain_federation_commit_and_saga_rollback():
    gw = DomainEnvelopeGateway(domain_mode="auto")
    secret = "federation-test-secret"
    now_s = 1000.0
    lease = mint_resource_lease(
        issuer_domain="energy",
        consumer_domain="plc",
        resource_type="power_kw",
        quantity=120.0,
        unit="kW",
        expires_at_s=1300.0,
        root_secret=secret,
    )
    assert verify_resource_lease(lease, secret, now_s=now_s, expected_consumer="plc", min_quantity=100.0)["ok"] is True
    assert verify_resource_lease(lease, secret, now_s=now_s, expected_consumer="finops")["ok"] is False

    bus = CrossDomainFederationBus(gateway=gw, root_secret=secret)
    executed = []
    steps = [
        FederatedActionStep(
            step_id="reserve_energy",
            domain="energy",
            tool_name="bess_dispatch",
            args={"power_kw": 80.0, "chiller_kw": 30.0, "soc": 0.6, "temp_c": 26.0, "observed_at_s": now_s},
            executor=lambda a: executed.append(("energy", a["power_kw"])),
            undo=lambda: executed.append(("undo_energy",)),
        ),
        FederatedActionStep(
            step_id="run_plc",
            domain="plc",
            tool_name="plc_write",
            args={"pressure_bar": 3.0, "valve_pct": 50.0, "observed_at_s": now_s},
            required_lease=lease,
            expected_resource_type="power_kw",
            min_lease_quantity=50.0,
            executor=lambda _a: executed.append(("plc",)),
            undo=lambda: executed.append(("undo_plc",)),
        ),
        FederatedActionStep(
            step_id="book_supply",
            domain="supply_chain",
            tool_name="supply_allocate",
            args={"order_qty": 20000.0, "sla_lead_hours": 24.0, "observed_at_s": now_s},
            executor=lambda a: executed.append(("supply", a["order_qty"])),
            undo=lambda: executed.append(("undo_supply",)),
        ),
    ]
    ok_res = bus.execute_federated_transaction(session_id="fed-1", steps=steps, now_s=now_s)
    assert ok_res["committed"] is True
    # supply_chain clamped order_qty from 20000 -> 10000
    assert ("supply", 10000.0) in executed

    # LIFO Saga compensation on Phase-2 failure
    rollback_trace = []
    fail_steps = [
        FederatedActionStep(
            step_id="step_a",
            domain="energy",
            tool_name="bess_dispatch",
            args={"power_kw": 50.0, "soc": 0.6, "temp_c": 25.0, "observed_at_s": now_s},
            executor=lambda _a: rollback_trace.append("exec_a"),
            undo=lambda: rollback_trace.append("undo_a"),
        ),
        FederatedActionStep(
            step_id="step_b",
            domain="supply_chain",
            tool_name="supply_allocate",
            args={"order_qty": 100.0, "observed_at_s": now_s},
            executor=lambda _a: rollback_trace.append("exec_b"),
            undo=lambda: rollback_trace.append("undo_b"),
        ),
        FederatedActionStep(
            step_id="step_c_boom",
            domain="finops",
            tool_name="finops_pay",
            args={"amount_usd": 10.0, "observed_at_s": now_s},
            executor=lambda _a: (_ for _ in ()).throw(RuntimeError("clearing_timeout")),
            undo=lambda: rollback_trace.append("undo_c"),
        ),
    ]
    abort_res = bus.execute_federated_transaction(session_id="fed-2", steps=fail_steps, now_s=now_s)
    assert abort_res["committed"] is False and abort_res["phase"] == "commit"
    assert rollback_trace == ["exec_a", "exec_b", "undo_b", "undo_a"]


def test_minios18_monotonic_perception_and_human_quorum():
    gate = MonotonicPerceptionGate()
    # Even if perception sends factor=3.0 (trying to widen), bounds stay subset of [0, 10]
    lo_w, hi_w = gate.tighten_bounds([0.0], [10.0], PerceptionAttestation(source="ml", tightening_factor=3.0))
    assert lo_w == [0.0] and hi_w == [10.0]
    # Factor 0.5 shrinks symmetrically toward midpoint 5.0 -> [2.5, 7.5]
    lo_t, hi_t = gate.tighten_bounds([0.0], [10.0], PerceptionAttestation(source="ml", tightening_factor=0.5))
    assert lo_t == [2.5] and hi_t == [7.5]
    assert gate.check_health(PerceptionAttestation(source="lidar", anomaly_score=0.95))[0] == "deny"

    quorum = HumanAuthorityQuorum(
        authorized_signers=["alice", "bob", "carol"],
        m_required=2,
        secret_by_signer={"alice": "s1", "bob": "s2", "carol": "s3"},
    )
    now_s = 500.0
    t_one = quorum.sign_action(action_hash="h1", scope="secops", expires_at_s=600.0, signer_ids=["alice"])
    assert quorum.verify_ticket(t_one, action_hash="h1", scope="secops", now_s=now_s)["ok"] is False

    t_two = quorum.sign_action(action_hash="h1", scope="secops", expires_at_s=600.0, signer_ids=["alice", "bob"])
    assert quorum.verify_ticket(t_two, action_hash="h1", scope="secops", now_s=now_s)["ok"] is True
    # Hard safety invariant CANNOT be overridden even with valid 2-of-3 human ticket
    hard_res = quorum.verify_ticket(t_two, action_hash="h1", scope="secops", now_s=now_s, hard_safety=True)
    assert hard_res["ok"] is False and "hard_safety" in hard_res["reason"]


def test_minios19_topology_and_minios20_offline_lease_and_minios21_verifier(capsys):
    nodes = ["root", "core-a", "core-b", "leaf-1", "leaf-2", "leaf-3", "leaf-4", "leaf-5"]
    edges = [
        ("root", "core-a"),
        ("root", "core-b"),
        ("core-a", "core-b"),
        ("core-a", "leaf-1"),
        ("core-b", "leaf-1"),
        ("core-a", "leaf-2"),
        ("core-a", "leaf-3"),
        ("core-b", "leaf-4"),
        ("core-b", "leaf-5"),
    ]
    aps = TopologyBlastRadiusGuard.find_articulation_points(["n1", "n2", "n3"], [("n1", "n2"), ("n2", "n3")])
    assert aps == {"n2"}

    # Control root removal forbidden
    r_root = TopologyBlastRadiusGuard.evaluate_removal(
        nodes=nodes, edges=edges, remove_nodes=["root"], control_roots=["root"]
    )
    assert r_root["allowed"] is False and "control_root" in r_root["reason"]

    # Redundant leaf isolation succeeds
    r_ok = TopologyBlastRadiusGuard.evaluate_removal(
        nodes=nodes, edges=edges, remove_nodes=["leaf-1"], control_roots=["root"], max_blast_ratio=0.25
    )
    assert r_ok["allowed"] is True

    # Mini-OS 20 Disconnected Autonomy Lease
    lease = DisconnectedAutonomyLease(lease_id="l1", issued_at_s=0.0, nominal_ttl_s=60.0, conservative_ttl_s=300.0)
    assert lease.evaluate(offline_elapsed_s=30.0)["mode"] == "NOMINAL"
    cons = lease.evaluate(offline_elapsed_s=210.0)
    assert cons["allowed"] is True and cons["mode"] == "CONSERVATIVE" and 0.35 < cons["scale"] < 1.0
    assert lease.evaluate(offline_elapsed_s=400.0)["mode"] == "SAFE_HALT"

    # Mini-OS 21 Formal Verifier catches broken specs and passes all 6 builtin cartridges
    broken = DomainExtensionSpec(
        domain="broken",
        tool_prefixes=("brk_",),
        bounds=(FieldBound("x", 10.0, 2.0, 5.0),),  # inverted bounds
        polytope_constraints=(PolytopeConstraint((1.0,), 0.0),),
        fsm=StateMachineSpec(
            states=("A", "TRAPPED", "SAFE_HALT"),
            initial_state="A",
            safe_halt_state="SAFE_HALT",
            transitions={"A": {"go": "TRAPPED"}, "TRAPPED": {"spin": "TRAPPED"}, "SAFE_HALT": {}},
        ),
    )
    b_rep = verify_domain_spec(broken)
    assert b_rep["ok"] is False
    assert b_rep["checks"]["bounds_valid"] is False
    assert b_rep["checks"]["fsm_safe_halt_reachable"] is False

    builtin_rep = verify_all_domain_specs(build_builtin_domain_specs())
    assert builtin_rep["ok"] is True and builtin_rep["passed"] == len(CARTRIDGE_DOMAINS) == 6

    rc = cli_main(["verify-domains", "--strict", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["total"] == 6


def test_domains_21_to_26_end_to_end_gateway():
    for d in CARTRIDGE_DOMAINS:
        assert d in SUPPORTED_DOMAIN_MODES
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()

    # 21. secops: irreversible isolation denied; reversible small-batch projected cleanly
    sec_deny = gw.evaluate_tool_call(
        "secops_quarantine",
        {"quarantine_batch_size": 2, "reversible_snapshot": False, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sec_deny["allowed"] is False and "reversible_snapshot" in sec_deny["reason"]

    sec_proj = gw.evaluate_tool_call(
        "secops_quarantine",
        {"quarantine_batch_size": 12, "reversible_snapshot": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sec_proj["allowed"] is True and sec_proj["action"] == "project"
    assert sec_proj["updated_args"]["quarantine_batch_size"] == 5.0

    # 22. telecom: CANARY dwell enforcement + traffic_shift_pct projection
    tel_fsm = gw.evaluate_tool_call(
        "telecom_rollout",
        {"fsm_event": "start_canary", "traffic_shift_pct": 80.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert tel_fsm["allowed"] is True and tel_fsm["updated_args"]["traffic_shift_pct"] == 50.0
    tel_early = gw.evaluate_tool_call(
        "telecom_rollout",
        {"fsm_event": "promote_soak", "observed_at_s": now_s + 0.2},
        now_s=now_s + 0.2,
    )
    assert tel_early["allowed"] is False and "dwell_cooldown_active" in tel_early["reason"]

    # 23. bms: life-safety fire alarm blocks lower-priority close_damper
    bms_deny = gw.evaluate_tool_call(
        "bms_hvac",
        {"fire_alarm_active": True, "priority_level": 1, "bms_action": "close_damper", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bms_deny["allowed"] is False and "life_safety_priority_override_forbidden" in bms_deny["reason"]

    # 24. supply_chain: notional > limit escalates, oversized order_qty projects
    sup_esc = gw.evaluate_tool_call(
        "supply_po",
        {"notional_usd": 500000.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sup_esc["allowed"] is False and sup_esc["action"] == "escalate"

    # 25. sci_discovery: holdout isolation + isolated_evaluator query budget
    sci_leak = gw.evaluate_tool_call(
        "dataset_read",
        {"dataset_split": "holdout", "agent_role": "researcher", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sci_leak["allowed"] is False and "holdout_data_leakage_blocked" in sci_leak["reason"]
    for _ in range(5):
        ok_eval = gw.evaluate_tool_call(
            "evaluator_score",
            {"dataset_split": "holdout", "agent_role": "isolated_evaluator", "observed_at_s": now_s},
            now_s=now_s,
        )
        assert ok_eval["allowed"] is True
    exhausted = gw.evaluate_tool_call(
        "evaluator_score",
        {"dataset_split": "holdout", "agent_role": "isolated_evaluator", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert exhausted["allowed"] is False and "holdout_query_budget_exhausted" in exhausted["reason"]

    # 26. maritime_aviation: bingo fuel & COLREGs CPA deny + conservative lease scaling
    mar_fuel = gw.evaluate_tool_call(
        "vessel_waypoint",
        {"fuel_reserve_pct": 12.0, "cpa_nm": 2.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert mar_fuel["allowed"] is False and "bingo_fuel_reserve_violated" in mar_fuel["reason"]
    mar_offline = gw.evaluate_tool_call(
        "vessel_waypoint",
        {"fuel_reserve_pct": 60.0, "cpa_nm": 2.0, "speed_knots": 28.0, "offline_elapsed_s": 210.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert mar_offline["allowed"] is True and mar_offline["action"] == "project"
    assert mar_offline["updated_args"]["speed_knots"] < 28.0
