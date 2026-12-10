"""Tests for attenuation-only delegation chains."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.agent_identity import (
    DelegationChain,
    DelegationError,
    WorkloadIdentity,
)
from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed

ROOT_SEED = b"\x11" * 32
A_SEED = b"\x22" * 32
B_SEED = b"\x33" * 32


def _identities():
    root = WorkloadIdentity("spiffe://example.org/agent/root", ed25519_public_key_from_seed(ROOT_SEED))
    a = WorkloadIdentity("spiffe://example.org/agent/a", ed25519_public_key_from_seed(A_SEED))
    b = WorkloadIdentity("spiffe://example.org/agent/b", ed25519_public_key_from_seed(B_SEED))
    return root, a, b


def _trusted(root, a, b):
    return {root.spiffe_id: root.public_key, a.spiffe_id: a.public_key, b.spiffe_id: b.public_key}


def _chain():
    root, a, b = _identities()
    chain = DelegationChain(root=root, root_scope=frozenset({"fs.read", "fs.write", "net"}))
    chain.attenuate(a, A_SEED, {"fs.read", "net"}, ttl_s=60.0, max_uses=5, now_s=1000.0, nonce="h1")
    chain.attenuate(b, B_SEED, {"fs.read"}, ttl_s=30.0, max_uses=2, now_s=1001.0, nonce="h2")
    return chain, root, a, b


def test_valid_chain_attenuates():
    chain, root, a, b = _chain()
    report = chain.verify(_trusted(root, a, b), now_s=1002.0)
    assert report["ok"] is True, report["reasons"]
    assert report["effective_scope"] == ["fs.read"]
    assert report["actors"] == [a.spiffe_id, b.spiffe_id]
    assert report["chain_length"] == 2


def test_scope_widening_is_rejected():
    chain, _root, a, _b = _chain()
    with pytest.raises(DelegationError, match="widening"):
        chain.attenuate(a, A_SEED, {"fs.write"}, now_s=1002.0)


def test_expiry_extension_is_rejected():
    root, a, _b = _identities()
    chain = DelegationChain(root=root, root_scope=frozenset({"x"}))
    chain.attenuate(a, A_SEED, {"x"}, ttl_s=10.0, now_s=1000.0, nonce="n1")
    with pytest.raises(DelegationError, match="extend"):
        chain.attenuate(a, A_SEED, {"x"}, ttl_s=100.0, now_s=1001.0, nonce="n2")


def test_use_budget_escalation_is_rejected():
    root, a, _b = _identities()
    chain = DelegationChain(root=root, root_scope=frozenset({"x"}))
    chain.attenuate(a, A_SEED, {"x"}, ttl_s=10.0, max_uses=3, now_s=1000.0, nonce="n1")
    with pytest.raises(DelegationError, match="budget"):
        chain.attenuate(a, A_SEED, {"x"}, ttl_s=10.0, max_uses=4, now_s=1000.0, nonce="n2")
    with pytest.raises(DelegationError, match="budget"):
        chain.attenuate(a, A_SEED, {"x"}, ttl_s=10.0, max_uses=None, now_s=1000.0, nonce="n2")


def test_actor_key_must_match_seed():
    root, a, _b = _identities()
    chain = DelegationChain(root=root, root_scope=frozenset({"x"}))
    with pytest.raises(DelegationError, match="signing seed"):
        chain.attenuate(a, B_SEED, {"x"}, now_s=1000.0)


def test_verification_rejects_tamper_expiry_and_replay():
    chain, root, a, b = _chain()
    trusted = _trusted(root, a, b)
    assert "hop1:expired" in chain.verify(trusted, now_s=2000.0)["reasons"]

    from dataclasses import replace

    tampered_hop = replace(chain.hops[1], scope=frozenset({"fs.read", "fs.write"}))
    tampered = DelegationChain(root=chain.root, root_scope=chain.root_scope, hops=[chain.hops[0], tampered_hop])
    reasons = tampered.verify(trusted, now_s=1002.0)["reasons"]
    assert any("scope_escalation" in r or "signature" in r for r in reasons)

    used = set()
    assert chain.verify(trusted, now_s=1002.0, used_nonces=used)["ok"] is True
    assert "hop0:nonce_replay" in chain.verify(trusted, now_s=1002.0, used_nonces=used)["reasons"]

    assert "hop0:untrusted_actor" in chain.verify({root.spiffe_id: root.public_key}, now_s=1002.0)["reasons"]


def test_identity_validation():
    with pytest.raises(DelegationError):
        WorkloadIdentity("not-a-spiffe-id", b"\x00" * 32)
    with pytest.raises(DelegationError):
        WorkloadIdentity("spiffe://example.org/agent/x", b"\x00")
