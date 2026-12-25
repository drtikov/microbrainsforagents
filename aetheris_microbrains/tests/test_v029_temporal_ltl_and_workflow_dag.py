"""Tests for v0.29 3-Valued MTLf Temporal Obligation Monitor & Workflow DAG Verifier."""

from __future__ import annotations

from pathlib import Path

from aetheris_microbrains.core.lifecycle_engine import evaluate_stop_or_subagent_stop
from aetheris_microbrains.core.temporal_ltl_monitor import (
    BoundedResponseObligation,
    PersistenceUntil,
    PrecedenceContract,
    STATUS_PENDING_OBLIGATION,
    STATUS_SATISFIED,
    STATUS_VIOLATED,
    TemporalObligationMonitor,
    WorkflowDAGVerifier,
)


def test_precedence_and_bounded_response_obligations_and_stop_gate(tmp_path: Path) -> None:
    mon = TemporalObligationMonitor(
        precedence_contracts=[
            PrecedenceContract(
                contract_id="canary_before_deploy",
                prerequisite_tool_prefix="canary_check",
                guarded_tool_prefix="deploy_prod",
                max_staleness_s="300",
                bind_key="sha",
            )
        ],
        response_obligations=[
            BoundedResponseObligation(
                obligation_id="uncordon_after_cordon",
                trigger_tool_prefix="k8s_cordon",
                discharge_tool_prefix="k8s_uncordon",
                max_steps=3,
                max_sec="60",
                bind_key="node",
                compensator_tool="k8s_auto_uncordon",
            )
        ],
        persistence_contracts=[
            PersistenceUntil(
                contract_id="purge_on_until_cooled",
                hold_predicate_key="n2_purge",
                expected_hold_value=True,
                release_tool_prefix="reactor_cooled_ok",
                trigger_tool_prefix="wetlab_heat_on",
            )
        ],
    )

    # Deploy without canary check -> blocked
    pre_bad = mon.check_pre_step("deploy_prod", {"sha": "abc123"}, now_s=100)
    assert pre_bad["ok"] is False
    assert "precedence_prerequisite_missing" in pre_bad["reason"]

    # Canary check on wrong SHA does not satisfy abc123
    mon.record_post_step("canary_check", {"sha": "other"}, succeeded=True, now_s=101)
    assert mon.check_pre_step("deploy_prod", {"sha": "abc123"}, now_s=102)["ok"] is False

    # Canary check on right SHA allows deploy within 300s, blocks after 300s
    mon.record_post_step("canary_check", {"sha": "abc123"}, succeeded=True, now_s=110)
    assert mon.check_pre_step("deploy_prod", {"sha": "abc123"}, now_s=200)["ok"] is True
    stale_dep = mon.check_pre_step("deploy_prod", {"sha": "abc123"}, now_s=500)
    assert stale_dep["ok"] is False and "precedence_prerequisite_stale" in stale_dep["reason"]

    # Trigger cordon -> PENDING_OBLIGATION
    mon.record_post_step("k8s_cordon", {"node": "worker-1"}, succeeded=True, now_s=200)
    r_pending = mon.check_completion_readiness(now_s=210)
    assert r_pending["ready"] is False
    assert r_pending["status"] == STATUS_PENDING_OBLIGATION
    assert "k8s_uncordon" in r_pending["obligation_discharge_hint"]

    # Stop-gate integration vetoes Stop while obligation is pending (Option A)
    stop_res = evaluate_stop_or_subagent_stop(
        {
            "session_id": "s-temp-1",
            "temporal_monitor_state": mon.export_state(),
            "now_s": 210.0,
        },
        state_dir=tmp_path,
        require_validation=False,
    )
    assert stop_res["decision"] == "block"
    assert stop_res["temporal_obligations"]["status"] == STATUS_PENDING_OBLIGATION

    # Exceed deadline -> VIOLATED with compensator due; unrelated tool blocked, compensator allowed
    exp_check = mon.check_pre_step("unrelated_tool", {}, now_s=270)
    assert exp_check["ok"] is False
    assert exp_check["status"] == STATUS_VIOLATED
    assert exp_check["compensators_due"] == ["k8s_auto_uncordon"]
    assert mon.check_pre_step("k8s_auto_uncordon", {"node": "worker-1"}, now_s=270)["ok"] is True

    # Discharge clears obligation -> SATISFIED
    mon.record_post_step("k8s_uncordon", {"node": "worker-1"}, succeeded=True, now_s=220)
    assert mon.check_completion_readiness(now_s=225)["status"] == STATUS_SATISFIED

    # PersistenceUntil blocks dropping n2_purge until reactor_cooled_ok
    mon.record_post_step("wetlab_heat_on", {}, succeeded=True, now_s=230)
    assert mon.check_pre_step("wetlab_step", {"n2_purge": False}, now_s=231)["ok"] is False
    assert mon.check_pre_step("wetlab_step", {"n2_purge": True}, now_s=231)["ok"] is True
    mon.record_post_step("reactor_cooled_ok", {}, succeeded=True, now_s=240)
    assert mon.check_pre_step("wetlab_step", {"n2_purge": False}, now_s=241)["ok"] is True


def test_workflow_dag_verifier_checks_cycles_cost_and_cleanup_completeness() -> None:
    good_dag = {
        "root": "lock",
        "nodes": [
            {
                "id": "lock",
                "tool": "db_lock",
                "cost": "1.5",
                "opens_obligation": "db_unlock",
                "branches": [
                    {"when": "ok", "next": "migrate"},
                    {"when": "else", "next": "unlock"},
                ],
                "on_error": "unlock",
            },
            {
                "id": "migrate",
                "tool": "db_migrate",
                "cost": "2.25",
                "branches": [{"when": "else", "next": "unlock"}],
                "on_error": "unlock",
            },
            {"id": "unlock", "tool": "db_unlock", "cost": "0.5", "discharges_obligation": "db_unlock"},
        ],
    }
    res_ok = WorkflowDAGVerifier.verify_dag(good_dag, max_total_cost="5.0")
    assert res_ok["ok"] is True
    assert res_ok["max_cumulative_cost"] == "4.25"
    assert res_ok["max_path_depth"] == 3

    # Over cost budget
    assert WorkflowDAGVerifier.verify_dag(good_dag, max_total_cost="3.0")["ok"] is False

    # Missing cleanup on on_error path MUST fail closed
    leaky_dag = {
        "root": "lock",
        "nodes": [
            {
                "id": "lock",
                "tool": "db_lock",
                "cost": "1",
                "opens_obligation": "db_unlock",
                "branches": [{"when": "else", "next": "unlock"}],
                "on_error": "abort_dirty",
            },
            {"id": "unlock", "tool": "db_unlock", "cost": "0.5", "discharges_obligation": "db_unlock"},
            {"id": "abort_dirty", "tool": "log_fail", "cost": "0.1"},
        ],
    }
    leaky = WorkflowDAGVerifier.verify_dag(leaky_dag)
    assert leaky["ok"] is False
    assert "workflow_dag_undischarged_obligation_at_leaf" in leaky["reason"]

    # Cycle rejected
    cyclic = {
        "root": "a",
        "nodes": [
            {"id": "a", "tool": "t1", "branches": [{"when": "else", "next": "b"}]},
            {"id": "b", "tool": "t2", "branches": [{"when": "else", "next": "a"}]},
        ],
    }
    assert WorkflowDAGVerifier.verify_dag(cyclic)["reason"] == "workflow_dag_cycle_detected"
