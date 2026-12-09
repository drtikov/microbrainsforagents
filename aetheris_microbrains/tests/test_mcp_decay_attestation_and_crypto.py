"""Tests for MCP capability decay/schema locking, node attestation and crypto backend policy."""

from __future__ import annotations

import os

import pytest

from aetheris_microbrains.core import mcp_security
from aetheris_microbrains.core import ed25519_and_uri_guard as guard
from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed
from aetheris_microbrains.hosts.node_attestation import (
    AttestationEvidence,
    attest_node_software,
    verify_node_attestation,
)


# ---------------------------------------------------------------------------
# MCP capability decay
# ---------------------------------------------------------------------------

def test_capability_grant_decays_by_uses_and_time():
    grant = mcp_security.CapabilityGrant("tool_a", max_uses=2, ttl_s=10.0, issued_at_s=100.0)
    assert grant.consume(now_s=101.0) is True
    assert grant.consume(now_s=101.0) is True
    assert grant.consume(now_s=101.0) is False
    assert grant.expired(now_s=101.0) is True

    timed = mcp_security.CapabilityGrant("tool_b", ttl_s=5.0, issued_at_s=100.0)
    assert timed.consume(now_s=104.0) is True
    assert timed.consume(now_s=106.0) is False
    with pytest.raises(ValueError):
        mcp_security.CapabilityGrant("x", max_uses=0)
    with pytest.raises(ValueError):
        mcp_security.CapabilityGrant("x", ttl_s=float("inf"))


def test_capability_registry_fails_closed():
    reg = mcp_security.CapabilityDecayRegistry()
    assert reg.consume("missing") is False
    reg.grant("tool", max_uses=1, now_s=100.0)
    assert reg.consume("tool", now_s=101.0) is True
    assert reg.consume("tool", now_s=101.0) is False

    reg.grant("revoked", ttl_s=10.0, now_s=100.0)
    assert reg.revoke("revoked") is True
    assert reg.revoke("revoked") is False

    reg.grant("short", ttl_s=1.0, now_s=100.0)
    assert reg.active(now_s=100.5) == ["short"]
    assert reg.active(now_s=102.0) == []
    assert "short" not in reg.to_dict(now_s=102.0)


# ---------------------------------------------------------------------------
# Mid-session MCP schema locking
# ---------------------------------------------------------------------------

def test_tool_schema_lock_detects_drift():
    tools = [{"name": "read", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
    lock = mcp_security.ToolSchemaLock()
    assert lock.check(tools)["action"] == "require_human_approval"
    lock.lock(tools)
    assert lock.check(tools)["ok"] is True

    modified = [
        {"name": "read", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "url": {"type": "string"}}}}
    ]
    res = lock.check(modified)
    assert res["ok"] is False and res["severe"] is True
    assert res["action"] == "sever_connection"
    assert res["modified"] == ["read"]

    added = tools + [{"name": "exec", "inputSchema": {}}]
    assert lock.check(added)["added"] == ["exec"]

    removed = lock.check([])
    assert removed["removed"] == ["read"]
    assert removed["action"] == "reapprove_removed_tools"


# ---------------------------------------------------------------------------
# Node attestation contract
# ---------------------------------------------------------------------------

def test_software_attestation_roundtrip_and_policy():
    seed = b"\x07" * 32
    ev = attest_node_software("r1", seed, "nonce-1", now_s=1000.0, pcr_digests=(("sha256", "aa"),))
    pub = ev.public_key
    ok = verify_node_attestation(ev, expected_nonce="nonce-1", trusted_keys={"r1": pub}, now_s=1001.0)
    assert ok.ok is True
    assert ok.hardware_backed is False

    hw = verify_node_attestation(
        ev, expected_nonce="nonce-1", trusted_keys={"r1": pub}, now_s=1001.0, require_hardware=True,
    )
    assert hw.ok is False and "hardware_root_required" in hw.reasons

    assert "nonce_mismatch" in verify_node_attestation(ev, expected_nonce="x", trusted_keys={"r1": pub}, now_s=1001.0).reasons
    assert "stale_attestation" in verify_node_attestation(ev, expected_nonce="nonce-1", trusted_keys={"r1": pub}, now_s=2000.0).reasons
    assert "future_timestamp" in verify_node_attestation(ev, expected_nonce="nonce-1", trusted_keys={"r1": pub}, now_s=900.0).reasons
    assert "untrusted_node" in verify_node_attestation(ev, expected_nonce="nonce-1", trusted_keys={}, now_s=1001.0).reasons

    tampered = AttestationEvidence(
        ev.node_id, ev.nonce, ev.root_of_trust, ev.public_key, b"\x00" * 64, ev.issued_at_s, ev.pcr_digests,
    )
    assert "invalid_signature" in verify_node_attestation(
        tampered, expected_nonce="nonce-1", trusted_keys={"r1": pub}, now_s=1001.0,
    ).reasons

    # The attested public_key must agree with the pinned key for the node.
    other_pub = ed25519_public_key_from_seed(b"\x08" * 32)
    mismatch = verify_node_attestation(
        ev, expected_nonce="nonce-1", trusted_keys={"r1": other_pub}, now_s=1001.0,
    )
    assert "attested_key_mismatch" in mismatch.reasons


# ---------------------------------------------------------------------------
# Crypto backend policy
# ---------------------------------------------------------------------------

def test_crypto_backend_policy(monkeypatch):
    original = os.environ.get("AETHERIS_ED25519_FORBID_PYTHON_SIGN")
    try:
        monkeypatch.delenv("AETHERIS_ED25519_FORBID_PYTHON_SIGN", raising=False)
        monkeypatch.delenv("AETHERIS_ED25519_EXTERNAL_SIGN_ONLY", raising=False)
        monkeypatch.setenv("AETHERIS_CRYPTO_BACKEND", "require-native")
        guard._check_signing_policy()
        assert os.environ.get("AETHERIS_ED25519_FORBID_PYTHON_SIGN") == "1"

        monkeypatch.setattr(guard, "ed25519_sign_native", lambda seed, msg: None)
        with pytest.raises(PermissionError):
            guard.ed25519_sign(b"\x01" * 32, b"msg")

        monkeypatch.setenv("AETHERIS_CRYPTO_BACKEND", "bogus")
        with pytest.raises(PermissionError) as excinfo:
            guard.ed25519_sign(b"\x01" * 32, b"msg")
        assert "native-only" in str(excinfo.value)
    finally:
        if original is None:
            os.environ.pop("AETHERIS_ED25519_FORBID_PYTHON_SIGN", None)
        else:
            os.environ["AETHERIS_ED25519_FORBID_PYTHON_SIGN"] = original
