"""Tests for GP residual dynamics with conformal bands and predictive RIL."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.gp_residual_dynamics import ConformalResidualModel, SparseGP
from aetheris_microbrains.core.predictive_ril import LinearLatentModel, PlanConstraint, PredictivePlanReviewer


def test_gp_interpolates_and_variance_grows_with_distance():
    X = np.linspace(0.0, 3.0, 40)[:, None]
    Y = np.sin(X)
    gp = SparseGP(lengthscale=0.5, signal_var=1.0, noise_var=1e-4).fit(X, Y)
    pred = gp.predict(X)
    assert np.max(np.abs(pred.mean - Y)) < 0.05
    near = gp.predict([[1.5]])
    far = gp.predict([[50.0]])
    assert far.std[0] > near.std[0]


def test_gp_subset_selection_is_bounded():
    X = np.linspace(0.0, 1.0, 50)[:, None]
    Y = X.copy()
    gp = SparseGP(max_points=10, noise_var=1e-6).fit(X, Y)
    pred = gp.predict(X)
    assert pred.mean.shape == (50, 1)
    assert gp._X is not None and gp._X.shape[0] == 10


def test_conformal_coverage_interval_and_barrier_tightening():
    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 4.0, 120)[:, None]
    Y = np.sin(X) + 0.05 * rng.standard_normal(X.shape)
    model = ConformalResidualModel(
        gp=SparseGP(lengthscale=0.6, signal_var=1.0, noise_var=0.01), alpha=0.1,
    )
    perm = rng.permutation(len(X))
    train_idx, cal_idx, test_idx = perm[:60], perm[60:90], perm[90:]
    model.fit(X[train_idx], Y[train_idx])
    q = model.calibrate(X[cal_idx], Y[cal_idx])
    assert q > 0.0
    lo, hi = model.interval(X[test_idx])
    assert np.all(hi > lo)
    # Conformal coverage assumes exchangeability, so calibrate/test on a random split.
    assert model.empirical_coverage(X[test_idx], Y[test_idx]) >= 0.75
    assert model.tighten_barrier(2.0) == pytest.approx(2.0 * q)


def test_conformal_requires_calibration():
    model = ConformalResidualModel()
    with pytest.raises(RuntimeError):
        model.interval([[0.0]])


def _true_system():
    A = np.array([[1.0, 0.1], [0.0, 1.0]])
    B = np.array([[0.0], [0.1]])
    Q = 1e-4 * np.eye(2)
    return A, B, Q


def test_fit_recovers_linear_model():
    A, B, _Q = _true_system()
    rng = np.random.default_rng(1)
    states = rng.normal(size=(300, 2))
    actions = rng.normal(size=(300, 1))
    nexts = states @ A.T + actions @ B.T + 0.001 * rng.normal(size=(300, 2))
    fitted = LinearLatentModel.fit(states, actions, nexts)
    assert np.allclose(fitted.A, A, atol=0.02)
    assert np.allclose(fitted.B, B, atol=0.02)


def test_rollout_uncertainty_grows_with_horizon():
    model = LinearLatentModel(np.eye(2), np.ones((2, 1)), 0.01 * np.eye(2))
    mean, std = model.rollout([0.0, 0.0], [[0.0]] * 5)
    assert mean.shape == (6, 2)
    assert std[-1].sum() > std[1].sum()


def test_predictive_reviewer_admits_safe_and_rejects_unsafe():
    A, B, Q = _true_system()
    model = LinearLatentModel(A, B, Q)
    limit = PlanConstraint("x0_limit", lambda x: 1.0 - float(x[0]))
    reviewer = PredictivePlanReviewer(model, [limit], n_samples=64, seed=2, violation_threshold=0.05)
    safe = reviewer.review([0.0, 0.0], [[0.0]] * 10)
    assert safe.admit is True
    unsafe = reviewer.review([0.95, 0.5], [[0.5]] * 20)
    assert unsafe.admit is False
    assert unsafe.violation_probability > 0.05
    assert unsafe.worst_constraint == "x0_limit"
    assert unsafe.to_dict()["admit"] is False


def test_conformal_margin_can_reject():
    A, B, Q = _true_system()
    reviewer = PredictivePlanReviewer(
        LinearLatentModel(A, B, Q),
        [PlanConstraint("always", lambda x: 5.0)],
        n_samples=16,
        seed=0,
        conformal_margin=100.0,
    )
    assert reviewer.review([0.0, 0.0], [[0.0]] * 5).admit is False


def test_review_is_deterministic():
    A, B, Q = _true_system()
    model = LinearLatentModel(A, B, Q)
    constraint = PlanConstraint("x0_limit", lambda x: 1.0 - float(x[0]))
    a = PredictivePlanReviewer(model, [constraint], n_samples=32, seed=5).review([0.5, 0.2], [[0.1]] * 8)
    b = PredictivePlanReviewer(model, [constraint], n_samples=32, seed=5).review([0.5, 0.2], [[0.1]] * 8)
    assert a.to_dict() == b.to_dict()
