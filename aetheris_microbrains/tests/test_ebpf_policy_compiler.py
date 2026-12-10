"""Tests for the eBPF-LSM policy compiler."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.ebpf_policy_compiler import (
    BpfPolicy,
    BpfPolicyError,
    BpfRule,
    compile_capability_policy,
)


def test_compile_and_verify():
    policy = compile_capability_policy({
        "file_allow": ["/workspace/**", "/tmp/scratch"],
        "file_deny": ["/workspace/.env"],
        "network_allow": ["10.0.0.0/8"],
        "process_deny": ["/usr/bin/curl"],
    })
    report = policy.verify()
    assert report["ok"] is True
    assert report["default_action"] == "deny"
    spec = policy.to_map_spec()
    assert spec["maps"]["file_allow"] == ["/workspace/**", "/tmp/scratch"]
    assert spec["maps"]["network_allow"] == ["10.0.0.0/8"]
    header = policy.to_c_header()
    assert "AETHERIS_BPF_DEFAULT_DENY 1" in header
    assert "10.0.0.0/8" in header
    assert header == policy.to_c_header()  # deterministic


def test_wildcard_conflict_and_invalid_cidr():
    wildcard = compile_capability_policy({"file_allow": ["*"]})
    assert wildcard.verify()["ok"] is False
    with pytest.raises(BpfPolicyError):
        wildcard.to_map_spec()

    conflict = BpfPolicy((BpfRule("file", "/x", "allow"), BpfRule("file", "/x", "deny")))
    assert any("conflicting" in p for p in conflict.verify()["problems"])

    bad_cidr = compile_capability_policy({"network_allow": ["not-a-cidr"]})
    assert any("invalid_cidr" in p for p in bad_cidr.verify()["problems"])

    relative = compile_capability_policy({"file_allow": ["relative/path"]})
    assert any("not_absolute" in p for p in relative.verify()["problems"])

    with pytest.raises(BpfPolicyError):
        compile_capability_policy({"kernel_root": ["/"]})
    with pytest.raises(BpfPolicyError):
        BpfRule("fs", "/x")


def test_scope_values_accept_strings():
    policy = compile_capability_policy({"file_allow": "/single"})
    assert policy.to_map_spec()["maps"]["file_allow"] == ["/single"]
