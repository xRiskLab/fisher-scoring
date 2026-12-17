"""Numerical and API tests for Firth logistic regression."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import cross_val_score

from fisher_scoring import FirthLogisticRegression


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize("successes", [0, 1, 5, 10])
def test_intercept_analytic(information, successes):
    """Intercept-only Firth probabilities equal (s + 1/2) / (n + 1)."""
    X = np.ones((10, 1))
    y = np.arange(10) < successes
    model = FirthLogisticRegression(
        information=information, use_bias=False, max_iter=1000, epsilon=1e-8
    ).fit(X, y)
    assert model.converged_
    assert_allclose(model.predict_proba(X)[:, 1], (successes + 0.5) / 11, atol=1e-8)


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize("quasi", [False, True])
def test_separation(information, quasi):
    X = np.repeat([0.0, 1.0], 10).reshape(-1, 1)
    y = np.repeat([0, 1], 10)
    if quasi:
        y[0] = 1
    model = FirthLogisticRegression(
        information=information, max_iter=1000, epsilon=1e-8
    ).fit(X, y)
    probabilities = [(y[:10].sum() + 0.5) / 11, 10.5 / 11]
    expected = np.log(np.array(probabilities) / (1 - np.array(probabilities)))
    assert model.converged_
    assert_allclose(model.beta, [expected[0], expected[1] - expected[0]], atol=1e-7)
    assert np.all(np.diff(model.penalized_loss_history_) >= -1e-12)


@pytest.mark.parametrize("information", ["expected", "empirical"])
def test_independent_optimizer_and_inference(information):
    rng = np.random.default_rng(34)
    X = rng.normal(size=(60, 3))
    design = np.column_stack((np.ones(60), X))
    y = rng.binomial(1, expit(design @ [-2, 0.5, -1, 1.5]))

    def objective(beta):
        eta = design @ beta
        p = expit(eta)
        info = (design.T * (p * (1 - p))) @ design
        return (
            np.logaddexp(0, (1 - 2 * y) * eta).sum() - 0.5 * np.linalg.slogdet(info)[1]
        )

    reference = minimize(objective, np.zeros(4), method="BFGS", options={"gtol": 1e-7})
    model = FirthLogisticRegression(information=information, max_iter=1000).fit(X, y)
    assert model.converged_
    assert_allclose(model.beta, reference.x, atol=2e-6)
    p = model.predict_proba(X)[:, 1]
    covariance = np.linalg.inv((design.T * (p * (1 - p))) @ design)
    assert_allclose(model.standard_errors, np.sqrt(np.diag(covariance)))
    assert_allclose(model.covariance_, covariance)
    for method in ("logit", "proba"):
        ci = model.predict_ci(X, method)
        assert np.all(ci[:, 0] <= p)
        assert np.all(ci[:, 1] >= p)
    # Check adjusted-score mathematics independently via finite differences.
    beta = np.array([0.2, -0.1, 0.4, 0.7])
    gradient = []
    for delta in np.eye(4) * 1e-5:
        gradient.append(-(objective(beta + delta) - objective(beta - delta)) / 2e-5)
    assert_allclose(model._state(design, y, beta)[4], gradient, atol=1e-8)


def test_api_and_refit(capsys):
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
    y = rng.binomial(1, 0.4, 80)
    model = FirthLogisticRegression(verbose=True)
    assert clone(model).get_params() == model.get_params()
    model.set_params(verbose=False)
    assert model.fit(X, y) is model
    assert model.max_iter == 100
    assert model.summary()["betas"].shape == (3,)
    assert model.coef_.shape == (1, 2)
    assert model.predict(X).shape == (80,)
    model.display_summary()
    assert "Firth" in capsys.readouterr().out
    assert np.isfinite(cross_val_score(model, X, y, cv=3)).all()
    previous = model.beta.copy()
    count = len(model.beta_history)
    model.fit(X.to_numpy(), y)
    assert model.feature_names is None
    assert len(model.beta_history) == count
    assert_allclose(model.beta, previous)
    with pytest.raises(ValueError):
        model.set_params(unknown=True)
    with pytest.raises(ValueError):
        model.predict(np.ones((3, 3)))


@pytest.mark.parametrize("method", ["predict", "predict_proba", "predict_ci"])
def test_not_fitted(method):
    with pytest.raises(NotFittedError):
        getattr(FirthLogisticRegression(), method)([[1]])


@pytest.mark.parametrize(
    "params",
    [{"epsilon": 0}, {"max_iter": 0}, {"significance": 1}, {"information": "invalid"}],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        FirthLogisticRegression(**params).fit([[0], [1]], [0, 1])


def test_invalid_data_and_nonconvergence():
    with pytest.raises(ValueError, match="full column rank"):
        FirthLogisticRegression().fit(np.ones((5, 1)), [0, 0, 0, 1, 1])
    with pytest.raises(ValueError, match="0/1"):
        FirthLogisticRegression().fit([[0], [1]], [0, 2])
    with pytest.warns(ConvergenceWarning):
        model = FirthLogisticRegression(max_iter=1).fit([[0], [1], [2]], [0, 0, 1])
    assert not model.converged_
    assert model.n_iter_ == 1


@pytest.mark.parametrize("information", ["expected", "empirical"])
def test_offset_matches_direct_optimization(information):
    """The fit with an offset maximizes the penalized likelihood directly."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    offset = rng.normal(size=60)
    y = (rng.random(60) < expit(offset + X @ [0.8, -0.5])).astype(int)
    design = np.column_stack((np.ones(60), X))

    def objective(beta):
        eta = design @ beta + offset
        w = expit(eta) * expit(-eta)
        penalty = 0.5 * np.linalg.slogdet((design.T * w) @ design)[1]
        return -(y @ eta - np.logaddexp(0, eta).sum() + penalty)

    expected = minimize(objective, np.zeros(3), options={"gtol": 1e-9}).x
    model = FirthLogisticRegression(information=information).fit(X, y, offset=offset)
    assert_allclose(model.beta, expected, atol=1e-5)
    assert_allclose(
        model.predict_proba(X, offset=offset)[:, 1],
        expit(design @ model.beta + offset),
    )
    eta = design @ model.beta + offset
    w = expit(eta) * expit(-eta)
    covariance = np.linalg.inv((design.T * w) @ design)
    margin = norm.ppf(0.975) * np.sqrt(np.diag(design @ covariance @ design.T))
    assert_allclose(
        model.predict_ci(X, offset=offset),
        np.column_stack((expit(eta - margin), expit(eta + margin))),
    )


def test_stagewise_fit_with_fitted_offset():
    """Stages with the previous fit as offset reproduce the nested fit, separated or not."""
    first = np.repeat([0, 0, 1, 1], [12, 30, 20, 9])
    second = np.repeat([0, 1, 0, 1], [12, 30, 20, 9])
    y = np.concatenate(
        [
            np.r_[np.ones(s), np.zeros(n - s)]
            for s, n in ((0, 12), (6, 30), (8, 20), (9, 9))
        ]
    )
    stage1 = first.reshape(-1, 1)
    stage2 = np.column_stack((first, second, first * second))
    one = FirthLogisticRegression().fit(stage1, y)
    offset = one.intercept_[0] + stage1 @ one.coef_[0]
    two = FirthLogisticRegression().fit(stage2, y, offset=offset)
    nested = FirthLogisticRegression().fit(stage2, y)
    assert_allclose(
        two.predict_proba(stage2, offset=offset),
        nested.predict_proba(stage2),
        atol=1e-9,
    )
    assert_allclose(np.r_[one.beta, 0, 0] + two.beta, nested.beta, atol=1e-7)
    p = two.predict_proba(stage2, offset=offset)[:, 1]
    assert_allclose(p[[0, 12, 42, 62]], [0.5 / 13, 6.5 / 31, 8.5 / 21, 9.5 / 10])


def test_offset_validation():
    X, y = [[0.0], [1.0], [2.0], [3.0]], [0, 1, 0, 1]
    for offset in ([0.0, 1.0], [0.0, 1.0, np.nan, 0.0], np.zeros((4, 2))):
        with pytest.raises(ValueError, match="offset"):
            FirthLogisticRegression().fit(X, y, offset=offset)
    model = FirthLogisticRegression().fit(X, y, offset=[0.1, 0.2, 0.3, 0.4])
    for method in (model.predict, model.predict_proba, model.predict_ci):
        with pytest.raises(ValueError, match="pass offset"):
            method(X)
    plain = FirthLogisticRegression().fit(X, y)
    zero = FirthLogisticRegression().fit(X, y, offset=np.zeros((4, 1)))
    assert_allclose(plain.beta, zero.beta)
    assert_allclose(plain.predict_proba(X), zero.predict_proba(X, offset=np.zeros(4)))
