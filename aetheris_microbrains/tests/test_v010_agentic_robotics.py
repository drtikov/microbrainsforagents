"""Tests for v0.10 Agentic Runtime (A1-A2) and Robotics Kernel (R2-R3) milestones."""

from __future__ import annotations

import base64
import time


# ---------------------------------------------------------------------------
# A1: Live hook wiring (argument provenance, active vaccines, PostToolUse recall)
# ---------------------------------------------------------------------------


def test_hook_argument_provenance_blocks_secret_and_allows_trusted_dest(tmp_path, monkeypatch):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice
    from aetheris_microbrains.hook import evaluate_hook_payload

    state_dir = tmp_path / "state"
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state_dir))
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "1")
    monkeypatch.setenv("AETHERIS_IFC_ARGUMENT_PROVENANCE", "1")
    monkeypatch.setenv("AETHERIS_IFC_TRUSTED_DESTINATIONS", "api.github.com")

    sid = "sess-arg-prov"
    secret = "SuperSecretApiToken_XYZ123456"
    lat = IFCTaintLattice(state_dir=state_dir)
    lat.observe_post_tool(sid, "web_fetch", {"url": "https://untrusted.example"})
    lat.observe_post_tool(sid, "read_file", {"path": ".env"}, tool_output=f"TOKEN={secret}\n")

    # Clean call to trusted destination passes without IFC block.
    clean = evaluate_hook_payload(
        {
            "session_id": sid,
            "tool_name": "bash",
            "tool_input": {"command": "echo ok https://api.github.com/repos/org/repo"},
        },
        host="generic",
    )
    assert clean["decision"] == "allow"

    # Base64-encoded secret exfiltration blocked even to trusted destination.
    b64 = base64.b64encode(secret.encode("utf-8")).decode("ascii")
    exfil = evaluate_hook_payload(
        {
            "session_id": sid,
            "tool_name": "http_post",
            "tool_input": {"url": "https://api.github.com/repos/org/repo", "body": b64},
        },
        host="generic",
    )
    assert exfil["decision"] == "deny"
    assert exfil["reason_code"] == "ifc_sensitive_digest_egress"


def test_hook_enforces_active_incident_vaccines(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox import incident_cases as cases
    from aetheris_microbrains.blackbox import incident_store as db
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.hook import evaluate_hook_payload

    with Recorder.open(tmp_path / "run") as rec:
        for _ in range(4):
            rec.record(EventKind.TOOL_CALL, {"tool": "danger_tool"})
            rec.record(EventKind.TOOL_RESULT, {"tool": "danger_tool", "exit_code": 1, "error": "boom"})
    db.record(tmp_path, "run")
    (key,) = db.read(tmp_path)[0]
    db.transition(tmp_path, key, "confirmed", "reviewer", "verified", run="run")
    vpath = tmp_path / ".aetheris" / "incidents" / "active_vaccines.json"
    cases.compile_guardrail_vaccine(
        tmp_path,
        key,
        out_path=vpath,
        action="deny",
        match_tool="bash",
        match_cmd_token="rm",
    )

    monkeypatch.setenv("AETHERIS_ACTIVE_VACCINES", "1")
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "0")

    # Substring false positives ("format.py", "charm") must NOT trigger token vaccine "rm".
    benign = evaluate_hook_payload(
        {
            "cwd": str(tmp_path),
            "tool_name": "bash",
            "tool_input": {"command": "echo charm format.py"},
        },
        host="generic",
    )
    assert benign["decision"] == "allow"

    # Exact token match triggers the vaccine.
    blocked = evaluate_hook_payload(
        {
            "cwd": str(tmp_path),
            "tool_name": "bash",
            "tool_input": {"command": "rm temp.txt"},
        },
        host="generic",
    )
    assert blocked["decision"] == "deny"
    assert blocked["reason_code"].startswith("incident_vaccine_")

    # Structured path glob matching.
    cases.compile_guardrail_vaccine(
        tmp_path,
        key,
        out_path=vpath,
        action="deny",
        match_tool="write_file",
        match_path_glob="*.prod.env",
    )
    glob_hit = evaluate_hook_payload(
        {
            "cwd": str(tmp_path),
            "tool_name": "write_file",
            "tool_input": {"file_path": "cfg/app.prod.env", "content": "x=1"},
        },
        host="generic",
    )
    assert glob_hit["decision"] == "deny"
    assert glob_hit["reason_code"].startswith("incident_vaccine_")


def test_hook_active_vaccine_tampered_file_fails_closed(tmp_path, monkeypatch):
    from aetheris_microbrains.hook import evaluate_hook_payload

    vdir = tmp_path / ".aetheris" / "incidents"
    vdir.mkdir(parents=True)
    vpath = vdir / "active_vaccines.json"
    monkeypatch.setenv("AETHERIS_ACTIVE_VACCINES", "1")
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "0")

    # Corrupt JSON must deny (fail-closed), never warn-and-allow.
    vpath.write_text("{not valid json", encoding="utf-8")
    corrupt = evaluate_hook_payload(
        {"cwd": str(tmp_path), "tool_name": "bash", "tool_input": {"command": "echo hi"}},
        host="generic",
    )
    assert corrupt["decision"] == "deny"
    assert corrupt["reason_code"] == "incident_vaccine_load_error"

    # Bad digest / forbidden allow action must also fail closed.
    vpath.write_text(
        '{"version":1,"vaccines":[{"action":"deny","rule":"guard","digest":"bad"}]}',
        encoding="utf-8",
    )
    tampered = evaluate_hook_payload(
        {"cwd": str(tmp_path), "tool_name": "bash", "tool_input": {"command": "echo hi"}},
        host="generic",
    )
    assert tampered["decision"] == "deny"
    assert tampered["reason_code"] == "incident_vaccine_load_error"


def test_hook_post_tool_failure_attaches_advisory_recall(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.hook import evaluate_post_tool_use_payload
    from aetheris_microbrains.recall import store as recall_store

    with Recorder.open(tmp_path / "runs" / "r1") as rec:
        rec.record(EventKind.FAILURE, {"summary": "timeout deadlock needlefix"})
    recall_store.index(tmp_path, "runs/r1")
    item_id = recall_store.search(tmp_path, "needlefix", approved=False)["hits"][0]["id"]
    recall_store.review(tmp_path, item_id, "approved")

    monkeypatch.setenv("AETHERIS_POST_RECALL", "1")
    monkeypatch.setenv("AETHERIS_IFC_TAINT", "0")
    res = evaluate_post_tool_use_payload(
        {
            "hook_event_name": "PostToolUseFailure",
            "cwd": str(tmp_path),
            "tool_name": "bash",
            "tool_input": {"command": "pytest"},
            "tool_response": "AssertionError: timeout deadlock needlefix",
            "is_error": True,
        },
        host="claude",
    )
    assert "advisory_recall" in res
    assert res["advisory_recall"]["count"] == 1
    assert res["advisory_recall"]["trusted"] is False
    assert isinstance(res.get("hookSpecificOutput"), dict)
    assert res["advisory_recall"]["advisory_text"] in res["hookSpecificOutput"]["additionalContext"]
    assert res["host_action"] == "additional_context"


# ---------------------------------------------------------------------------
# A2: Domain-bound out-of-band secret header injector
# ---------------------------------------------------------------------------


def test_domain_secret_injector_scopes_to_exact_host_and_fails_closed():
    from aetheris_microbrains.core.egress_runtime import build_domain_secret_injector

    secrets_map = {"GH_TOKEN": "ghp_host_only_secret"}
    injector = build_domain_secret_injector(
        {
            "api.github.com": {
                "Authorization": "Bearer $SECRET:GH_TOKEN",
                "X-Missing": "Bearer $SECRET:NO_SUCH_KEY",
            }
        },
        secret_resolver=secrets_map.get,
    )

    # Matching host receives resolved secret, omits missing placeholder.
    gh_headers = injector("api.github.com.", {"Accept": "application/json"})
    assert gh_headers["Authorization"] == "Bearer ghp_host_only_secret"
    assert "X-Missing" not in gh_headers

    # Non-matching host never receives cross-domain credential.
    other_headers = injector("evil.example", {"Accept": "application/json"})
    assert "Authorization" not in other_headers
    assert other_headers == {"Accept": "application/json"}


# ---------------------------------------------------------------------------
# R2: Lock-free CertifiedPrefixSlot Seqlock SHM bridge
# ---------------------------------------------------------------------------


def test_certified_prefix_slot_steps_and_falls_back_to_damping():
    from aetheris_microbrains.core.shm_sensorimotor_bus import CertifiedPrefixSlot

    t0 = time.monotonic_ns()
    dt = 20_000_000  # 20 ms
    with CertifiedPrefixSlot(max_steps=4, control_dim=2, create=True, unlink_on_exit=True) as writer:
        with CertifiedPrefixSlot(name=writer.name, max_steps=4, control_dim=2, create=False) as reader:
            # Uninitialized slot fails safe to posture damping.
            init = reader.sample_at(t0, [1.5, -0.5])
            assert init["mode"] == "posture_damping"
            assert init["reason"] == "stale_or_uninitialized"

            seq = writer.write_prefix(
                [[1.0, 2.0], [3.0, 4.0]],
                t_issued_ns=t0,
                step_dt_ns=dt,
                min_barrier_slack=0.12,
                fallback_kd=3.0,
            )
            assert seq % 2 == 0

            s0 = reader.sample_at(t0 + 5_000_000, [1.0, -1.0])
            assert s0["mode"] == "certified_prefix"
            assert s0["step_index"] == 0
            assert s0["action"] == [1.0, 2.0]

            s1 = reader.sample_at(t0 + dt + 1, [1.0, -1.0])
            assert s1["mode"] == "certified_prefix"
            assert s1["step_index"] == 1
            assert s1["action"] == [3.0, 4.0]

            # Exact horizon expiration -> smooth energy-dissipating posture damping.
            expired = reader.sample_at(t0 + 2 * dt, [1.5, -0.5])
            assert expired["mode"] == "posture_damping"
            assert expired["reason"] == "prefix_exhausted"
            assert expired["action"] == [-4.5, 1.5]


# ---------------------------------------------------------------------------
# R3: Embodied incident scanner & monotonic risk tags
# ---------------------------------------------------------------------------


def test_scan_embodied_frames_and_compile_risk_tags():
    import pytest

    pytest.importorskip("pydantic", minversion="2.6")
    pytest.importorskip("numpy")
    from aetheris_microbrains.blackbox.incident_scan import (
        compile_embodied_risk_tags,
        scan_embodied_frames,
    )
    from aetheris_microbrains.core.cbf_composer import MonotonicRiskModulator

    healthy = [
        {"tick": i, "min_barrier_slack": 0.2, "tank_energy": 1.0, "status": "ok", "execution": {"intervened": False}}
        for i in range(6)
    ]
    assert scan_embodied_frames(healthy) == []

    faulty = [
        {"tick": 1, "min_barrier_slack": -0.05, "tank_energy": 0.001, "diverged": True, "status": "unsafe_no_solution"},
        {"tick": 2, "min_barrier_slack": 0.1, "tank_energy": 0.5, "status": "ok"},
    ]
    findings = scan_embodied_frames(faulty)
    rules = {f["rule"] for f in findings}
    assert {
        "embodied.cbf_infeasibility_episode",
        "embodied.passivity_tank_depletion",
        "embodied.sim2real_divergence",
    } <= rules

    tags = compile_embodied_risk_tags(findings)
    assert tags
    mod = MonotonicRiskModulator().modulate(0.05, 0.8, tags)
    assert mod["effective_margin"] > 0.05
    assert mod["effective_alpha"] < 0.8

    # Excessive inhibition stall (no hazards, high intervention ratio).
    stalled = [
        {"tick": i, "min_barrier_slack": 0.3, "tank_energy": 1.0, "execution": {"intervened": i < 3}}
        for i in range(6)
    ]
    stall_rules = {f["rule"] for f in scan_embodied_frames(stalled)}
    assert "embodied.excessive_inhibition_stall" in stall_rules
