"""Property-based tests (Hypothesis) for the R27 additions."""

from __future__ import annotations

import numpy as np
import pytest

try:
    from hypothesis import given, settings, strategies as st
except ImportError:  # optional dev dependency
    pytest.skip("hypothesis is an optional dev dependency", allow_module_level=True)

from aetheris_microbrains.core.ethercat_transport import PdoEntry, PdoMapping
from aetheris_microbrains.core.neural_cbf_verification import Interval, ReLULayer, ReLUNetwork
from aetheris_microbrains.core.safety_arbiter import GuardVerdict, SafetyArbiter
from aetheris_microbrains.core.stop_latency_certificate import percentile


@settings(max_examples=40, deadline=None)
@given(
    xs=st.lists(st.floats(min_value=-10, max_value=10, allow_nan=False, allow_infinity=False), min_size=1, max_size=5),
    w=st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
    pad=st.floats(min_value=0, max_value=1, allow_nan=False, allow_infinity=False),
)
def test_interval_forward_contains_samples(xs, w, b, pad):
    W = np.full((1, len(xs)), w, dtype=np.float64)
    net = ReLUNetwork([ReLULayer(W, np.array([b]))])
    box = Interval(np.array(xs) - pad, np.array(xs) + pad)
    out = net.interval_forward(box)
    y = net.forward(xs)[0]
    tol = 1e-6 * max(1.0, abs(y))
    assert out.lo[0] - tol <= y <= out.hi[0] + tol


@settings(max_examples=40, deadline=None)
@given(
    pairs=st.lists(
        st.tuples(st.integers(1, 16), st.integers(0, 2**16 - 1)),
        min_size=1,
        max_size=6,
    )
)
def test_pdo_mapping_roundtrip(pairs):
    entries = []
    values = {}
    for i, (bits, raw) in enumerate(pairs):
        name = f"e{i}"
        entries.append(PdoEntry(name, bits))
        values[name] = raw % (1 << bits)
    mapping = PdoMapping(entries)
    assert mapping.unpack(mapping.pack(values)) == values


@settings(max_examples=50, deadline=None)
@given(st.lists(st.sampled_from(["allow", "escalate", "deny"]), min_size=1, max_size=6))
def test_arbiter_never_more_permissive_than_strictest_guard(decisions):
    verdicts = [GuardVerdict(f"g{i}", d) for i, d in enumerate(decisions)]
    res = SafetyArbiter().arbitrate(verdicts)
    expected = "deny" if "deny" in decisions else ("escalate" if "escalate" in decisions else "allow")
    assert res.decision == expected


@settings(max_examples=30, deadline=None)
@given(st.floats(min_value=11.0, max_value=1000.0, allow_nan=False))
def test_late_permissive_guard_never_governs(latency):
    res = SafetyArbiter().arbitrate([GuardVerdict("slow", "allow", latency_ms=latency, deadline_ms=10.0)])
    assert res.decision == "escalate"
    assert res.degraded is True
    assert res.ignored_guards == ["slow"]


@settings(max_examples=50, deadline=None)
@given(
    values=st.lists(st.floats(min_value=0, max_value=1000, allow_nan=False), min_size=1, max_size=30),
    q=st.floats(min_value=0, max_value=0.9, allow_nan=False),
)
def test_percentile_is_monotone(values, q):
    ordered = sorted(values)
    assert percentile(ordered, q) <= percentile(ordered, min(1.0, q + 0.1))
