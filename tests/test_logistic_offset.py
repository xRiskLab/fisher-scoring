"""Tests for the offset of LogisticRegression."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose
from scipy.special import expit
from sklearn.exceptions import NotFittedError

from fisher_scoring import FirthLogisticRegression, LogisticRegression


@pytest.fixture
def data():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(400, 2))
    offset = rng.normal(size=400)
    y = (rng.random(400) < expit(offset - 0.4 + X @ [0.8, -0.5])).astype(int)
    return X, y, offset


@pytest.mark.parametrize("use_bias", [True, False])
def test_matches_statsmodels(data, use_bias):
    X, y, offset = data
    design = sm.add_constant(X) if use_bias else X
    reference = sm.GLM(y, design, family=sm.families.Binomial(), offset=offset).fit(
        tol=1e-12
    )
    model = LogisticRegression(use_bias=use_bias).fit(X, y, offset=offset)
    assert_allclose(model.beta, reference.params, rtol=1e-7)
    assert_allclose(model.standard_errors, reference.bse, rtol=1e-7)
    assert_allclose(model.loss_history[-1], reference.llf, rtol=1e-9)
    probabilities = model.predict_proba(X, offset=offset)[:, 1]
    assert_allclose(probabilities, reference.fittedvalues, rtol=1e-7)
    assert_allclose(model.predict(X, offset=offset), probabilities > 0.5)
    interval = reference.get_prediction(design, offset=offset).conf_int()
    assert_allclose(model.predict_ci(X, offset=offset), interval, rtol=1e-6)


def test_empirical_information(data):
    """Both kinds of information lead to the same estimates."""
    X, y, offset = data
    expected = LogisticRegression().fit(X, y, offset=offset)
    empirical = LogisticRegression(information="empirical").fit(X, y, offset=offset)
    assert_allclose(empirical.beta, expected.beta, rtol=1e-7)


def test_stagewise_fit_matches_single_fit(data):
    """An earlier fit as offset gives the update and the same standard errors."""
    X, y, _ = data
    first = LogisticRegression().fit(X[:, :1], y)
    log_odds = first.beta[0] + X[:, :1] @ first.beta[1:]
    update = LogisticRegression().fit(X, y, offset=log_odds)
    full = LogisticRegression().fit(X, y)
    assert_allclose(np.append(first.beta, 0) + update.beta, full.beta, atol=1e-9)
    assert_allclose(update.standard_errors, full.standard_errors, rtol=1e-7)


def test_offset_inputs(data):
    """Series, lists and single columns work; a zero offset changes nothing."""
    X, y, offset = data
    beta = LogisticRegression().fit(X, y, offset=offset).beta
    for same in (pd.Series(offset), offset.tolist(), offset.reshape(-1, 1)):
        assert_allclose(LogisticRegression().fit(X, y, offset=same).beta, beta)
    plain = LogisticRegression().fit(X, y)
    zero = LogisticRegression().fit(X, y, offset=np.zeros(400))
    assert_allclose(zero.beta, plain.beta)


def test_offset_validation(data):
    X, y, offset = data
    for bad in (offset[:-1], np.where(offset > 1, np.nan, offset), np.zeros((400, 2))):
        with pytest.raises(ValueError, match="offset"):
            LogisticRegression().fit(X, y, offset=bad)
    model = LogisticRegression().fit(X, y, offset=offset)
    for method in (model.predict, model.predict_proba, model.predict_ci):
        with pytest.raises(ValueError, match="pass offset"):
            method(X)
    model.fit(X, y)  # refitting without an offset clears the requirement
    model.predict_proba(X)


@pytest.mark.parametrize("estimator", [LogisticRegression, FirthLogisticRegression])
def test_score(data, estimator):
    X, y, offset = data
    model = estimator().fit(X, y, offset=offset)
    accuracy = np.mean(model.predict(X, offset=offset) == y)
    assert model.score(X, y, offset=offset) == pytest.approx(accuracy)
    with pytest.raises(ValueError, match="pass offset"):
        model.score(X, y)


def test_failed_refit_is_not_fitted(data):
    X, y, offset = data
    model = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="offset"):
        model.fit(X, y, offset=offset[:-1])
    with pytest.raises(NotFittedError):
        model.predict(X)
