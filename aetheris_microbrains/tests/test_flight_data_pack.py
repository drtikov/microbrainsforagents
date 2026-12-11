"""Tests for versioned flight-data packs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.flight_data_pack import (
    FlightDataPackError,
    create_pack,
    load_pack,
    verify_pack,
)

FRAMES = [
    {"tick": 0, "admitted": True, "action": [0.0, 0.0]},
    {"tick": 1, "admitted": False, "stop_reason": "stale_state:ttl"},
]


def _pack(tmp_path: Path) -> Path:
    target = tmp_path / "pack"
    create_pack(
        target, FRAMES,
        robot="unitree_go2", policy_version="0.9.5",
        policy_digest="a" * 64, created_at_s=1000.0,
    )
    return target


def test_pack_roundtrip(tmp_path):
    target = _pack(tmp_path)
    report = verify_pack(target)
    assert report["ok"] is True, report["problems"]
    manifest, frames = load_pack(target)
    assert manifest["robot"] == "unitree_go2"
    assert manifest["frame_count"] == 2
    assert frames == FRAMES
    assert (target / "policy.lock.json").is_file()


def test_pack_detects_frame_tampering(tmp_path):
    target = _pack(tmp_path)
    frames_path = target / "frames.jsonl"
    frames_path.write_text(frames_path.read_text(encoding="utf-8").replace("true", "false"), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert "hash_mismatch:frames.jsonl" in report["problems"]
    assert "frames_sha256_mismatch" in report["problems"]
    with pytest.raises(FlightDataPackError):
        load_pack(target)


def test_pack_detects_missing_file(tmp_path):
    target = _pack(tmp_path)
    (target / "frames.jsonl").unlink()
    report = verify_pack(target)
    assert report["ok"] is False
    assert "missing_file:frames.jsonl" in report["problems"]


def test_pack_rejects_unsafe_manifest_paths(tmp_path):
    target = _pack(tmp_path)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"].append({"name": "../escape.txt", "sha256": "0" * 64})
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert any(p.startswith("unsafe_manifest_path:") for p in report["problems"])


def test_pack_detects_frame_count_drift(tmp_path):
    target = _pack(tmp_path)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["frame_count"] = 5
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert any(p.startswith("frame_count_mismatch") for p in report["problems"])


def test_pack_rejects_symlink_escape(tmp_path):
    target = _pack(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = target / "frames.jsonl"
    link.unlink()
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted on this platform")
    report = verify_pack(target)
    assert report["ok"] is False
    assert "unsafe_file_path:frames.jsonl" in report["problems"]
    with pytest.raises(FlightDataPackError):
        load_pack(target)


def test_missing_manifest_is_not_ok(tmp_path):
    report = verify_pack(tmp_path / "empty")
    assert report["ok"] is False
    assert report["problems"] == ["missing_manifest"]


def test_signed_manifest_proves_authorship(tmp_path):
    from aetheris_microbrains.core.ed25519_and_uri_guard import ed25519_public_key_from_seed

    seed = b"\x0b" * 32
    pub = ed25519_public_key_from_seed(seed)
    target = tmp_path / "signed"
    create_pack(target, FRAMES, robot="go2", policy_version="v1", signing_seed=seed, signer_id="ops")

    trusted = verify_pack(target, trusted_keys={"ops": pub})
    assert trusted["ok"] is True, trusted["problems"]
    assert trusted["signed"] is True
    assert trusted["signature_trusted"] is True

    wrong = verify_pack(target, trusted_keys={"ops": ed25519_public_key_from_seed(b"\x0c" * 32)})
    assert wrong["ok"] is False
    assert "manifest_key_mismatch" in wrong["problems"]

    untrusted = verify_pack(target, trusted_keys={})
    assert untrusted["ok"] is False
    assert "manifest_signer_untrusted" in untrusted["problems"]

    # Integrity-only check remains possible without a trusted key.
    assert verify_pack(target)["ok"] is True


def test_unsigned_pack_fails_when_signature_is_required(tmp_path):
    target = _pack(tmp_path)
    report = verify_pack(target, require_signature=True)
    assert report["ok"] is False
    assert "unsigned_pack" in report["problems"]
    with pytest.raises(FlightDataPackError):
        load_pack(target, require_signature=True)


def test_manifest_tampering_breaks_signature(tmp_path):
    seed = b"\x0b" * 32
    target = tmp_path / "signed"
    create_pack(target, FRAMES, robot="go2", policy_version="v1", signing_seed=seed, signer_id="ops")
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    manifest["notes"] = "tampered"
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert "manifest_signature_invalid" in report["problems"]


def test_create_pack_validates_metadata(tmp_path):
    with pytest.raises(FlightDataPackError):
        create_pack(tmp_path / "p", FRAMES, robot="", policy_version="v")
    with pytest.raises(FlightDataPackError):
        create_pack(tmp_path / "p", FRAMES, robot="go2", policy_version="")


def test_robo_demo_writes_verifiable_pack(tmp_path, capsys):
    target = tmp_path / "demo-pack"
    assert cli_main(["robo-demo", "--steps", "2", "--pack-dir", str(target), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pack"]["verify"]["ok"] is True
    manifest, frames = load_pack(target)
    assert manifest["policy_version"]
    assert len(frames) == 2
    assert frames[0]["admitted"] is True
    assert "policy.lock.json" in {f["name"] for f in manifest["files"]}
