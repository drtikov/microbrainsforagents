import time
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import pytest

pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.autonomy.supervisor_v8 import (
    Host,
    Effects,
    Dispatch,
    Grant,
    cycle,
)
from aetheris_microbrains.autonomy.security_trials import (
    study,
    active,
    withdraw,
    release,
)
from aetheris_microbrains.autonomy.verification import digest


def _make_autonomy_workspace(tmp_path):
    store = Effects(Host(tmp_path))
    grant = Grant(
        "site",
        "owner",
        "receiver",
        ("edit",),
        ("file",),
        ("internal",),
        time.time() + 300,
        "1",
    )
    root = store.enroll("m", grant)
    source = store.source("site", "fixture", ["internal"], grant.expiry)
    return Dispatch(store, "m", root, grant, "slot", (source,), "pin")


def test_siblings(tmp_path):
    parent = _make_autonomy_workspace(tmp_path)
    store = parent.store

    def compete(i):
        child = replace(parent.identity, subject=str(i))
        key = store.enroll("m", child, parent.grant_id)
        dispatch = replace(parent, grant_id=key, identity=child)
        request = dispatch.request("edit", "file", {})
        return store.reserve("m", key, str(i), request)[1]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(compete, range(8)))
    assert results.count("reserved") == 1
    assert results.count("budget_exhausted") == 7
    with pytest.raises(PermissionError):
        store.enroll("m", replace(parent.identity, uses=2), parent.grant_id)


def test_workload_delegation(tmp_path):
    from aetheris_microbrains.core.agent_identity import (
        WorkloadIdentity,
        DelegationChain,
    )
    from aetheris_microbrains.core.ed25519_and_uri_guard import (
        ed25519_public_key_from_seed,
    )

    identities = [
        WorkloadIdentity(
            "spiffe://example.org/" + name,
            ed25519_public_key_from_seed(bytes([i]) * 32),
        )
        for i, name in enumerate(("root", "worker"), 1)
    ]
    root, worker = identities
    trusted = {i.spiffe_id: i.public_key for i in identities}
    chain = DelegationChain(root, frozenset({"edit"}))
    chain.attenuate(worker, bytes([2]) * 32, {"edit"}, ttl_s=60, max_uses=1)
    dispatch = _make_autonomy_workspace(tmp_path)
    store = dispatch.store
    grant = replace(dispatch.identity, subject=root.spiffe_id)
    parent = store.enroll("one", grant)
    key, child = store.delegate("one", parent, chain, trusted, worker.spiffe_id)
    assert child.subject == worker.spiffe_id and key != parent
    with pytest.raises(PermissionError):
        store.delegate(
            "two", store.enroll("two", grant), chain, trusted, worker.spiffe_id
        )


def test_preview_and_revoked_lineage(tmp_path):
    d = _make_autonomy_workspace(tmp_path)
    request = d.request("edit", "file", {})
    op, reason = d.store.reserve("m", d.grant_id, d.slot, request, preview=True)
    assert reason == "allow" and d.store.trace("m")["remaining"][0]["uses"] == 1
    derived = d.store.source(
        "site", "summary", ["internal"], d.identity.expiry, d.sources
    )
    request["sources"] = [derived]
    assert d.store.reserve("m", d.grant_id, d.slot, request)[1] == "reserved"
    d.store.revoke(d.sources[0])
    with pytest.raises(PermissionError):
        d.store.transition(op, "reserved", "dispatched")


def test_lost_receipt_no_repeat(tmp_path):
    d = _make_autonomy_workspace(tmp_path)
    calls = []

    def apply(op, payload):
        calls.append(op)
        raise TimeoutError

    assert d.send("edit", "file", {}, apply, lambda op: None) == "unknown"
    assert (
        d.send(
            "edit",
            "file",
            {},
            apply,
            lambda op: dict(operation=op, target="file", payload=digest({})),
        )
        == "settled"
    )
    assert len(calls) == 1
    with pytest.raises(PermissionError):
        d.send("edit", "file", {"changed": True}, apply, lambda op: None)
    assert d.store.trace("m")["consistent"]


def test_transport(tmp_path):
    d = _make_autonomy_workspace(tmp_path)
    message = {"params": {"name": "edit"}}
    payload = dict(protocol="mcp", destination="receiver", message=message)
    guard = d.bind_transport(
        "mcp",
        "receiver",
        "edit",
        "file",
        message,
        lambda op: dict(operation=op, target="file", payload=digest(payload)),
        lambda: "pin",
    )
    with pytest.raises(PermissionError):
        guard("mcp", "other", message, lambda m: pytest.fail())
    with pytest.raises(PermissionError):
        guard("mcp", "receiver", {}, lambda m: pytest.fail())
    assert guard("mcp", "receiver", message, lambda m: "ok") == "ok"


def test_gateway_final_request_guard(tmp_path, monkeypatch):
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway
    from aetheris_microbrains.core import a2a_gateway

    observed = []

    def deny(protocol, address, request, transport):
        observed.append((protocol, address, request["params"]))
        raise PermissionError("test")

    gateway = MCPProxyGateway(
        state_dir=tmp_path,
        mission_dispatch=deny,
        downstream_transports={"local": lambda req: pytest.fail()},
    )
    monkeypatch.setattr(
        gateway,
        "evaluate_tool_call",
        lambda *a, **kw: dict(decision="allow", updated_args=dict(path="final")),
    )
    result = gateway.execute_proxied_tool_call("local", "edit", dict(path="initial"))
    assert result["reason_code"] == "mission_denied"
    assert observed[0] == (
        "mcp",
        "local",
        dict(name="edit", arguments=dict(path="final")),
    )
    monkeypatch.setattr(
        a2a_gateway,
        "prepare_outbound_a2a_task",
        lambda *a, **kw: dict(allowed=True, task_id="1", forwarded_task={"id": "1"}),
    )
    monkeypatch.setattr(
        a2a_gateway, "_read_bounded_http_json", lambda *a, **kw: pytest.fail()
    )
    client = a2a_gateway.A2AHTTPClient(mission_dispatch=deny)
    result = client.send_task(
        "https://example.org", {}, session_id="s", target_agent_id="agent"
    )
    assert result["reason"] == "mission_denied"
    assert observed[-1] == ("a2a", "https://example.org", {"id": "1"})


@pytest.mark.parametrize(
    "profile", ["workspace-local", "assetops-local", "reporting-local"]
)
def test_profile(tmp_path, profile):
    h = Host(tmp_path)
    result = cycle(h, profile, 3)
    assert result == cycle(h, profile, 3)
    assert result["settled"] == 2 and result["abstained"] == 3
    for row in result["missions"]:
        assert Effects(Host(tmp_path, readonly=True)).trace(row["mission"])[
            "consistent"
        ]


def test_study_and_isolated_rollback(tmp_path):
    host = Host(tmp_path)
    report = study(host, "workspace-local", 0)
    assert report["stage"] == "retained" and report["completed"]["F"] == 3
    j = Effects(Host(tmp_path / "synthetic")).journal
    assert (
        release(j, "unit", "revision", "plan", lambda phase: dict(stage="canary"))[
            "stage"
        ]
        == "eligible"
    )
    assert active(j, "unit") == ("plan", 1)
    assert withdraw(j, "unit", 1)
    assert active(j, "unit") == ("recover", 2)


def test_kill_after_receiver_commit(tmp_path):
    from aetheris_microbrains.autonomy.supervisor_v8 import mission

    script = """
import sys,time
from aetheris_microbrains.autonomy.supervisor_v8 import Receiver,Host,mission
apply=Receiver.apply
def suspend(self,op,payload):
    apply(self,op,payload)
    print("committed",flush=True)
    time.sleep(20)
Receiver.apply=suspend
mission(Host(sys.argv[1]),"reporting-local",7,"healthy")
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE, text=True
    ) as worker:
        try:
            assert worker.stdout.readline().strip() == "committed"
        finally:
            worker.kill()
            worker.wait(timeout=10)
    host = Host(tmp_path)
    row = mission(host, "reporting-local", 7, "healthy")
    assert row["state"] == "settled"
    events = Effects(host).trace(row["mission"])["events"]
    assert [r["kind"] for r in events] == ["reserved", "dispatched", "settled"]
