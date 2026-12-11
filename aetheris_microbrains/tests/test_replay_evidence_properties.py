"""Property-based tests (Hypothesis) for replay evidence.

Covers the stop-latency certificate (statistical honesty of the percentile,
sample-count gating and tamper-evident sealing) and flight-data packs
(round-trip fidelity, tamper detection and unsafe manifest paths).
"""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

try:
    from hypothesis import HealthCheck, given, settings, strategies as st
except ImportError:  # optional dev dependency
    pytest.skip("hypothesis is an optional dev dependency", allow_module_level=True)

from aetheris_microbrains.core.flight_data_pack import (
    FlightDataPackError,
    create_pack,
    load_pack,
    verify_pack,
)
from aetheris_microbrains.core.stop_latency_certificate import (
    StopSample,
    build_certificate,
    percentile,
)

_PROP = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


# ---------------------------------------------------------------------------
# stop_latency_certificate
# ---------------------------------------------------------------------------


@st.composite
def _stop_samples(draw, min_size: int = 0, max_size: int = 6):
    count = draw(st.integers(min_value=min_size, max_value=max_size))
    samples = []
    for _ in range(count):
        t0 = draw(st.integers(min_value=0, max_value=1_000_000_000))
        transport_ns = draw(st.integers(min_value=0, max_value=5_000_000))
        mechanics_ns = draw(st.integers(min_value=0, max_value=45_000_000))
        samples.append(
            StopSample(
                t0_ns=t0,
                t1_ns=t0 + transport_ns,
                t2_ns=t0 + transport_ns + mechanics_ns,
                robot=draw(st.sampled_from(["go2", "h1"])),
                firmware=draw(st.sampled_from(["fw-a", "fw-b"])),
            )
        )
    return samples


@_PROP
@given(
    values=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    ),
    q=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    extra=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_percentile_is_monotone_in_q_and_bounded(values, q, extra):
    ordered = sorted(values)
    q2 = min(1.0, q + extra)
    p1 = percentile(ordered, q)
    p2 = percentile(ordered, q2)
    assert p1 <= p2
    assert ordered[0] <= p1 <= ordered[-1]
    assert ordered[0] <= p2 <= ordered[-1]


@st.composite
def _below_min_samples(draw):
    count = draw(st.integers(min_value=0, max_value=5))
    samples = draw(_stop_samples(min_size=count, max_size=count))
    min_samples = count + 1 + draw(st.integers(min_value=0, max_value=4))
    return samples, min_samples


@_PROP
@given(case=_below_min_samples())
def test_certificate_is_never_certified_below_min_samples(case):
    samples, min_samples = case
    cert = build_certificate(
        samples,
        threshold_ms=10_000.0,
        confidence=0.95,
        min_samples=min_samples,
        n_boot=10,
        seed=0,
    )
    assert cert.status != "certified"
    assert cert.status == "insufficient_samples"
    assert cert.verify() is True


def _mutate(value):
    """Return a value guaranteed to differ from ``value`` for every field type."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return math.nextafter(value, math.inf)
    if isinstance(value, str):
        return value + "!"
    if isinstance(value, dict):
        # Keep the nested Dict[str, Dict[str, float]] shape of ``metrics``.
        return {**value, "__tampered__": {"p99_ms": 1.0}}
    if isinstance(value, list):
        return [*value, "tampered"]
    raise AssertionError(f"cannot mutate {type(value)!r}")


@_PROP
@given(samples=_stop_samples(min_size=1, max_size=5))
def test_certificate_detects_any_field_alteration(samples):
    cert = build_certificate(
        samples,
        threshold_ms=500.0,
        confidence=0.9,
        min_samples=1,
        n_boot=10,
        seed=1,
    )
    assert cert.verify() is True
    for field in dataclasses.fields(cert):
        original = getattr(cert, field.name)
        altered = _mutate(original)
        assert altered != original, field.name
        tampered = dataclasses.replace(cert, **{field.name: altered})
        assert tampered.verify() is False, field.name


# ---------------------------------------------------------------------------
# flight_data_pack
# ---------------------------------------------------------------------------

_JSON_SCALAR = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**53), max_value=2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=20),
)
_JSON_VALUE = st.recursive(
    _JSON_SCALAR,
    lambda children: st.one_of(
        st.lists(children, max_size=3),
        st.dictionaries(st.text(max_size=8), children, max_size=3),
    ),
    max_leaves=8,
)
_FRAMES = st.lists(
    st.dictionaries(st.text(max_size=8), _JSON_VALUE, max_size=4),
    max_size=4,
)
_NONEMPTY_FRAMES = st.lists(
    st.dictionaries(st.text(max_size=8), _JSON_VALUE, max_size=4),
    min_size=1,
    max_size=4,
)


@_PROP
@given(frames=_FRAMES, notes=st.text(max_size=20))
def test_pack_roundtrip_returns_exact_frames(tmp_path, frames, notes):
    target = tmp_path / "pack"
    create_pack(
        target,
        frames,
        robot="go2",
        policy_version="0.9.5",
        notes=notes,
        created_at_s=1000.0,
    )
    report = verify_pack(target)
    assert report["ok"] is True, report["problems"]
    manifest, loaded = load_pack(target)
    assert loaded == frames
    assert manifest["frame_count"] == len(frames)
    assert manifest["notes"] == notes


@_PROP
@given(frames=_NONEMPTY_FRAMES, position=st.integers(min_value=0, max_value=2**31 - 1))
def test_any_frames_byte_flip_breaks_verify(tmp_path, frames, position):
    target = tmp_path / "pack"
    create_pack(target, frames, robot="go2", policy_version="v1", created_at_s=1000.0)
    frames_path = target / "frames.jsonl"
    data = bytearray(frames_path.read_bytes())
    assert data
    index = position % len(data)
    data[index] ^= 0xFF
    frames_path.write_bytes(bytes(data))
    report = verify_pack(target)
    assert report["ok"] is False
    assert "hash_mismatch:frames.jsonl" in report["problems"]
    assert "frames_sha256_mismatch" in report["problems"]
    with pytest.raises(FlightDataPackError):
        load_pack(target)


_MANIFEST_FIELDS = (
    "schema",
    "robot",
    "policy_version",
    "created_at_s",
    "frame_count",
    "frames_sha256",
    "files",
    "notes",
    "signature",
)


def _tamper_manifest_field(name, value):
    if name == "signature":
        block = dict(value)
        block["signature"] = "00" * 64
        return block
    if name == "files":
        return list(value) + [{"name": "extra.bin", "sha256": "0" * 64}]
    if name == "frame_count":
        return int(value) + 1
    if name == "created_at_s":
        return float(value) + 0.5
    if name == "frames_sha256":
        text = str(value)
        return ("1" if text.startswith("0") else "0") + text[1:]
    return str(value) + "tampered"


@_PROP
@given(frames=_FRAMES, field=st.sampled_from(_MANIFEST_FIELDS))
def test_signed_manifest_any_field_tamper_breaks_verify(tmp_path, frames, field):
    target = tmp_path / "signed-pack"
    create_pack(
        target,
        frames,
        robot="go2",
        policy_version="v1",
        created_at_s=1000.0,
        signing_seed=b"\x0b" * 32,
        signer_id="operator",
    )
    manifest_path = target / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert field in payload
    payload[field] = _tamper_manifest_field(field, payload[field])
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert "manifest_signature_invalid" in report["problems"], report["problems"]


_UNSIGNED_INTEGRITY_FIELDS = ("schema", "frame_count", "frames_sha256", "files")


@_PROP
@given(frames=_FRAMES, field=st.sampled_from(_UNSIGNED_INTEGRITY_FIELDS))
def test_unsigned_manifest_integrity_field_tamper_breaks_verify(tmp_path, frames, field):
    target = tmp_path / "pack"
    create_pack(target, frames, robot="go2", policy_version="v1", created_at_s=1000.0)
    manifest_path = target / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload[field] = _tamper_manifest_field(field, payload[field])
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    assert verify_pack(target)["ok"] is False


@_PROP
@given(kind=st.sampled_from(["absolute", "parent"]), name=st.text(max_size=12))
def test_manifest_entry_outside_pack_is_always_rejected(tmp_path, kind, name):
    target = tmp_path / "pack"
    create_pack(target, [{"tick": 0}], robot="go2", policy_version="v1", created_at_s=1000.0)
    manifest_path = target / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    leaf = name or "escape.txt"
    if kind == "absolute":
        unsafe = str(tmp_path / "outside" / leaf)
    else:
        unsafe = "sub/../" + leaf
    payload["files"].append({"name": unsafe, "sha256": "0" * 64})
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    report = verify_pack(target)
    assert report["ok"] is False
    assert any(p.startswith("unsafe_manifest_path:") for p in report["problems"]), report["problems"]
