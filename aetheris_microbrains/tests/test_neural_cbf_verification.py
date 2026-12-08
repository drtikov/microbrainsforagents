"""Tests for interval neural-CBF verification and branch-and-bound."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.neural_cbf_verification import (
    AnalyticBarrier,
    BranchAndBoundVerifier,
    Interval,
    LinearDynamicsOracle,
    ReLULayer,
    ReLUNetwork,
    verify_box,
)


def _quadratic_barrier() -> AnalyticBarrier:
    def h_int(box: Interval) -> Interval:
        return Interval.constant(1.0) - box * box

    def grad_int(box: Interval) -> Interval:
        return -2.0 * box

    return AnalyticBarrier(h_int, grad_int)


def test_interval_arithmetic():
    a = Interval([1.0], [2.0])
    b = Interval([-1.0], [0.5])
    assert (a + b).lo.tolist() == [0.0]
    assert (a + b).hi.tolist() == [2.5]
    assert (a - b).lo.tolist() == [0.5]
    assert (a - b).hi.tolist() == [3.0]
    assert (a * b).lo.tolist() == [-2.0]
    assert (a * b).hi.tolist() == [1.0]
    with pytest.raises(ValueError):
        Interval([1.0], [0.0])


def test_relu_network_ibp_contains_samples():
    net = ReLUNetwork([ReLULayer(np.array([[1.0, -1.0]]), np.zeros(1))])
    box = Interval([-1.0, -1.0], [1.0, 1.0])
    out = net.interval_forward(box)
    assert np.allclose(out.lo, [0.0])
    assert np.allclose(out.hi, [2.0])
    for a in (-1.0, 0.0, 1.0):
        for b in (-1.0, 0.0, 1.0):
            y = net.forward([a, b])[0]
            assert out.lo[0] <= y <= out.hi[0]


def test_relu_jacobian_interval_symbolic_bounds():
    linear = ReLUNetwork([ReLULayer(np.array([[2.0]]), np.zeros(1))])
    J = linear.jacobian_interval(Interval([-1.0], [1.0]))
    # ReLU(2x) is 0 for x<0 and 2 for x>0, so the box straddling 0 is [0, 2].
    assert np.allclose(J.lo, [[0.0]]) and np.allclose(J.hi, [[2.0]])

    ambiguous = ReLUNetwork([ReLULayer(np.array([[1.0]]), np.zeros(1))])
    J2 = ambiguous.jacobian_interval(Interval([-1.0], [1.0]))
    assert J2.lo[0, 0] == 0.0
    assert J2.hi[0, 0] == 1.0


def test_verify_box_certified_counterexample_outside():
    barrier = _quadratic_barrier()
    uncontrollable = LinearDynamicsOracle(np.array([[0.0]]), np.array([[1.0]]))
    certified = verify_box(barrier, uncontrollable, Interval([-1.0], [-0.8]), alpha=1.0, u_lo=[-1.0], u_hi=[1.0])
    assert certified.status == "certified"
    assert certified.best_lower >= 0.0

    drifting = LinearDynamicsOracle(np.array([[1.0]]), np.array([[0.0]]))
    bad = verify_box(barrier, drifting, Interval([0.8], [0.9]), alpha=1.0, u_lo=[0.0], u_hi=[0.0])
    assert bad.status == "counterexample"
    assert bad.best_upper < 0.0

    outside = verify_box(barrier, uncontrollable, Interval([1.2], [1.5]), alpha=1.0, u_lo=[-1.0], u_hi=[1.0])
    assert outside.status == "outside"


def test_branch_and_bound_resolves_boxes():
    barrier = _quadratic_barrier()
    no_authority = LinearDynamicsOracle(np.array([[0.0]]), np.array([[0.0]]))
    deep = BranchAndBoundVerifier(
        barrier, no_authority, alpha=1.0, u_lo=[0.0], u_hi=[0.0], max_depth=6, max_boxes=400,
    ).verify([-2.0], [2.0])
    shallow = BranchAndBoundVerifier(
        barrier, no_authority, alpha=1.0, u_lo=[0.0], u_hi=[0.0], max_depth=0, max_boxes=400,
    ).verify([-2.0], [2.0])
    assert deep.certified
    assert len(deep.certified) >= len(shallow.certified)
    assert deep.boxes_processed > shallow.boxes_processed
    assert deep.to_dict()["certified_ratio"] >= shallow.to_dict()["certified_ratio"]


def test_branch_and_bound_reports_counterexamples():
    barrier = _quadratic_barrier()
    drifting = LinearDynamicsOracle(np.array([[1.0]]), np.array([[0.0]]))
    rep = BranchAndBoundVerifier(
        barrier, drifting, alpha=1.0, u_lo=[0.0], u_hi=[0.0], max_depth=4, max_boxes=400,
    ).verify([-2.0], [2.0])
    assert rep.counterexamples
    assert rep.certified
