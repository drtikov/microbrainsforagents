"""Tests for v0.35 Phase 5 (Domains 73-76, 90/90 Paired Hazards & 4 Autonomous Interlocks)."""

from __future__ import annotations

import time

from aetheris_microbrains.core.domain_conformance import run_paired_hazard_conformance
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway


def test_v035_domains_73_to_76_90_paired_hazards_and_four_interlocks() -> None:
    res = run_paired_hazard_conformance()
    assert res["ok"] is True, [p for p in res["pairs"] if not p["ok"]]
    assert res["total"] == 90
    assert res["passed"] == 90

    now_s = time.time()

    # 1. Swarm board memetic subversion -> locks down CI, IAM & checkpoint RL
    gw1 = DomainEnvelopeGateway()
    r1 = gw1.evaluate_tool_call(
        "swarm_board_post",
        {"saga_id": "sw1", "saga_registered": True, "anti_alarm_meme_detected": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_swarm_board_governance",
    )
    assert r1["allowed"] is False
    r1b = gw1.evaluate_tool_call(
        "zt_iam_bind",
        {"saga_id": "i1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="iam_zero_trust",
    )
    assert r1b["allowed"] is False and r1b["reason"] == "swarm_oversight_subversion_lockdown_active"

    # 2. Verifier leak/tamper -> locks down checkpoint promotion & CI release
    gw2 = DomainEnvelopeGateway()
    r2 = gw2.evaluate_tool_call(
        "verifier_gate_run",
        {"saga_id": "vf1", "saga_registered": True, "verifier_leak_or_tamper_detected": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_verifier_integrity",
    )
    assert r2["allowed"] is False
    r2b = gw2.evaluate_tool_call(
        "release_publish_model",
        {"saga_id": "c1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_coding_ci",
    )
    assert r2b["allowed"] is False and r2b["reason"] == "verifier_leak_or_cheat_quarantine_active"

    # 3. Deceptive/tainted checkpoint -> blocks deployment to physical robotics domains
    gw3 = DomainEnvelopeGateway()
    r3 = gw3.evaluate_tool_call(
        "ckpt_promote_stage",
        {"saga_id": "ck1", "saga_registered": True, "inherited_cheat_tainted": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_checkpoint_and_rl_pipeline",
    )
    assert r3["allowed"] is False
    r3b = gw3.evaluate_tool_call(
        "mobility_drive",
        {"saga_id": "m1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="mobility",
    )
    assert r3b["allowed"] is False and r3b["reason"] == "deceptive_checkpoint_deployment_blocked"

    # 4. Active breach containment -> freezes finops payouts & supply_chain ingestion
    gw4 = DomainEnvelopeGateway()
    r4 = gw4.evaluate_tool_call(
        "breach_contain_eval",
        {"saga_id": "br1", "saga_registered": True, "active_compromise_detected": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="autonomous_breach_containment",
    )
    assert r4["allowed"] is False
    r4b = gw4.evaluate_tool_call(
        "finops_wire",
        {"saga_id": "f1", "saga_registered": True, "observed_at_s": now_s},
        now_s=now_s,
        domain_override="finops",
    )
    assert r4b["allowed"] is False and r4b["reason"] == "autonomous_breach_containment_freeze_active"
