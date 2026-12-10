"""Tests for the typed Policy IR schema."""

from __future__ import annotations

import json

import pytest

from aetheris_microbrains.core.policy_ir_schema import (
    PolicyIRSchema,
    PolicyIRSchemaError,
    parse_version,
    validate_policy_ir,
)


def _ir(**overrides):
    base = {
        "version": "0.9.0",
        "supported_hosts": ["claude", "codex"],
        "control_plane_segments": [".claude"],
        "protected_exact_basenames": [".env"],
        "protected_patterns": ["constitution/"],
        "rust_superset_extensions": {"control_plane_segments": [".zcode-plugin"]},
    }
    base.update(overrides)
    return base


def test_shipped_policy_ir_is_valid_and_deterministic():
    schema = validate_policy_ir()
    assert schema.supported_hosts
    assert schema.digest() == validate_policy_ir().digest()
    assert schema.is_compatible("0.9.0") is True
    assert schema.is_compatible("1.0.0") is False
    assert schema.to_dict()["version"] == schema.version
    consistency = schema.check_consistency()
    assert consistency["ok"] is True


def test_roundtrip_is_lossless_for_known_fields():
    original = _ir()
    schema = PolicyIRSchema.from_dict(original)
    assert schema.to_dict()["supported_hosts"] == original["supported_hosts"]
    assert schema.to_dict()["rust_superset_extensions"] == original["rust_superset_extensions"]
    assert json.loads(schema.canonical()) == schema.to_dict()


def test_unknown_top_level_keys_are_preserved():
    schema = PolicyIRSchema.from_dict(_ir(future_key={"a": 1}))
    assert schema.to_dict()["future_key"] == {"a": 1}


@pytest.mark.parametrize(
    "bad",
    [
        _ir(version="1.0"),
        _ir(version=1),
        _ir(supported_hosts=[]),
        _ir(supported_hosts=["claude", "claude"]),
        _ir(supported_hosts=["claude", ""]),
        _ir(control_plane_segments=".claude"),
        _ir(rust_superset_extensions={"unknown": [".x"]}),
        _ir(rust_superset_extensions={"control_plane_segments": [".claude"]}),
    ],
)
def test_invalid_ir_is_rejected(bad):
    with pytest.raises(PolicyIRSchemaError):
        PolicyIRSchema.from_dict(bad)


def test_consistency_checks():
    schema = PolicyIRSchema.from_dict(_ir())
    assert schema.check_consistency(hosts=["claude"])["ok"] is True
    missing = schema.check_consistency(hosts=["claude", "grok"])
    assert missing["ok"] is False
    assert any("grok" in p for p in missing["problems"])

    bad_segment = PolicyIRSchema.from_dict(_ir(control_plane_segments=["/abs"]))
    assert bad_segment.check_consistency()["ok"] is False
    bad_base = PolicyIRSchema.from_dict(_ir(protected_exact_basenames=["a/b"]))
    assert bad_base.check_consistency()["ok"] is False


def test_parse_version():
    assert parse_version("0.9.5") == (0, 9, 5)
    with pytest.raises(PolicyIRSchemaError):
        parse_version("v1")
