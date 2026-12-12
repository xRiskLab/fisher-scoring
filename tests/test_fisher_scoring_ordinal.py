"""Numerical and API tests for ordinal logistic regression."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import approx_fprime
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score

from fisher_scoring import LogisticRegression, OrdinalLogisticRegression
from fisher_scoring.fisher_scoring_ordinal import (
    _category_terms,
    _expected_information,
    _log_likelihood,
    _scores,
)

BOTH = pytest.mark.parametrize("information", ["expected", "empirical"])


@pytest.fixture(name="data")
def data_fixture():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(800, 2))
    latent = X @ [1.0, -0.5] + rng.logistic(size=800)
    return X, np.digitize(latent, [-1.0, 0.5, 2.0])


def test_score_is_gradient(data):
    X, y = data
    theta = np.array([0.4, -0.2, -1.2, 0.1, 1.5])
    numeric = approx_fprime(theta, lambda t: _log_likelihood(X, y, t), 1e-6)
    assert_allclose(_scores(X, y, theta).sum(axis=0), numeric, rtol=1e-4)


def test_expected_information_is_mean_outer_product(data):
    """Summing p * s s' over every possible outcome gives the expected information."""
    X, _ = data
    theta = np.array([0.4, -0.2, -1.2, 0.1, 1.5])
    total = np.zeros((5, 5))
    for k in range(4):
        outcome = np.full(len(X), k)
        prob = np.exp(_category_terms(X @ theta[:2], theta[2:], outcome)[0])
        scores = _scores(X, outcome, theta)
        total += (scores.T * prob) @ scores
    assert_allclose(_expected_information(X, theta), total, rtol=1e-12, atol=1e-10)


@BOTH
def test_two_categories_equal_logistic_regression(data, information):
    X, y = data
    binary = (y > 1).astype(int)
    ordinal = OrdinalLogisticRegression(information=information).fit(X, binary)
    logistic = LogisticRegression(information=information).fit(X, binary)
    assert_allclose(ordinal.coef_[0], logistic.beta[1:], rtol=1e-7)
    assert_allclose(ordinal.cutoffs_, [-logistic.beta[0]], rtol=1e-7)
    assert_allclose(
        ordinal.standard_errors, np.asarray(logistic.standard_errors)[[1, 2, 0]], 1e-6
    )
    assert_allclose(ordinal.predict_proba(X), logistic.predict_proba(X), atol=1e-8)


@BOTH
def test_reversing_categories_flips_signs(data, information):
    X, y = data
    model = OrdinalLogisticRegression(information=information).fit(X, y)
    reverse = OrdinalLogisticRegression(information=information).fit(X, -y)
    assert_allclose(reverse.coef_, -model.coef_, rtol=1e-7)
    assert_allclose(reverse.cutoffs_, -model.cutoffs_[::-1], rtol=1e-7)


@BOTH
def test_feature_units_do_not_matter(data, information):
    X, y = data
    model = OrdinalLogisticRegression(information=information).fit(X, y)
    scaled = OrdinalLogisticRegression(information=information)
    scaled.fit(X * [1e6, 1e-6] + [2e6, 0], y)
    assert scaled.converged_
    assert_allclose(scaled.coef_ * [1e6, 1e-6], model.coef_, rtol=1e-6)
    assert_allclose(
        scaled.predict_proba(X * [1e6, 1e-6] + [2e6, 0]),
        model.predict_proba(X),
        atol=1e-7,
    )


def test_empirical_scoring_converges_in_small_samples():
    """Full empirical steps overshoot back and forth on some of these samples."""
    for seed in range(30):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(60, 4))
        y = np.digitize(X @ [1, -1, 0.5, 0] + rng.logistic(size=60), [-1, 1])
        expected = OrdinalLogisticRegression().fit(X, y)
        empirical = OrdinalLogisticRegression(information="empirical", max_iter=500)
        assert empirical.fit(X, y).converged_
        assert_allclose(empirical.beta, expected.beta, atol=1e-7)


def test_fit_and_predictions(data):
    X, y = data
    model = OrdinalLogisticRegression().fit(X, y)
    assert np.all(np.diff(model.cutoffs_) > 0)
    assert np.all(np.diff(model.loss_history) >= -1e-9)
    assert len(model.loss_history) == model.n_iter_ + 1
    proba = model.predict_proba(X)
    assert_allclose(proba.sum(axis=1), 1)
    cumulative = expit(model.cutoffs_ - X @ model.coef_.T)
    assert_allclose(np.cumsum(proba, axis=1)[:, :-1], cumulative, atol=1e-12)
    assert_array_equal(model.predict(X), proba.argmax(axis=1))


def test_extreme_linear_predictor(data):
    X, y = data
    model = OrdinalLogisticRegression().fit(X, y)
    with np.errstate(over="raise", invalid="raise"):
        proba = model.predict_proba([[1e5, 0], [-1e5, 0]])
    assert_allclose(proba, [[0, 0, 0, 1], [1, 0, 0, 0]], atol=1e-12)


def test_ordered_categorical_keeps_its_order(data):
    X, y = data
    names = np.array(["low", "medium", "high", "worst"])
    target = pd.Series(
        pd.Categorical(names[y], categories=[*names, "unused"], ordered=True)
    )
    model = OrdinalLogisticRegression().fit(X, target)
    assert_array_equal(model.classes_, names)
    assert_allclose(model.beta, OrdinalLogisticRegression().fit(X, y).beta)
    assert set(model.predict(X)) <= set(names)


def test_columns_are_matched_by_name(data):
    X, y = data
    frame = pd.DataFrame(X, columns=["a", "b"])
    model = OrdinalLogisticRegression().fit(frame, y)
    assert_array_equal(
        model.predict_proba(frame[["b", "a"]]), model.predict_proba(frame)
    )
    with pytest.raises(ValueError, match="different columns"):
        model.predict_proba(frame.rename(columns={"a": "c"}))


def test_numeric_labels(data):
    """Labels need not be 0..K-1, and nullable pandas numbers are accepted."""
    X, y = data
    labels = np.array([10, 25, 30, 90])[y]
    model = OrdinalLogisticRegression().fit(X, labels)
    assert_array_equal(model.classes_, [10, 25, 30, 90])
    best = model.predict_proba(X).argmax(axis=1)
    assert_array_equal(model.predict(X), model.classes_[best])
    nullable = pd.Series(labels, dtype="Int64")
    assert_array_equal(OrdinalLogisticRegression().fit(X, nullable).beta, model.beta)
    nullable[0] = pd.NA
    with pytest.raises(ValueError, match="missing"):
        OrdinalLogisticRegression().fit(X, nullable)


def test_unordered_labels_are_rejected(data):
    X, y = data
    names = np.array(["low", "medium", "high", "worst"])[y]
    for target in (names, pd.Series(names), pd.Categorical(names)):
        with pytest.raises(ValueError, match="order of the categories"):
            OrdinalLogisticRegression().fit(X, target)


def test_invalid_input(data):
    X, y = data
    with pytest.raises(ValueError, match="constant or collinear"):
        OrdinalLogisticRegression().fit(np.column_stack((np.ones(len(X)), X)), y)
    with pytest.raises(ValueError, match="constant or collinear"):
        OrdinalLogisticRegression().fit(np.column_stack((X, X.sum(axis=1))), y)
    with pytest.raises(ValueError, match="at least two"):
        OrdinalLogisticRegression().fit(X, np.zeros(len(X)))
    with pytest.raises(ValueError, match="numbers of rows"):
        OrdinalLogisticRegression().fit(X, y[:-1])
    with pytest.raises(ValueError, match="missing"):
        OrdinalLogisticRegression().fit(X, np.where(y == 0, np.nan, y))
    with pytest.raises(ValueError, match="information"):
        OrdinalLogisticRegression(information="observed").fit(X, y)
    for setting in ({"epsilon": np.inf}, {"epsilon": 0}, {"max_iter": 10.0}):
        with pytest.raises(ValueError, match=next(iter(setting))):
            OrdinalLogisticRegression(**setting).fit(X, y)
    with pytest.raises(NotFittedError):
        OrdinalLogisticRegression().predict(X)
    with pytest.raises(ValueError, match="number of features"):
        OrdinalLogisticRegression().fit(X, y).predict(X[:, :1])


@BOTH
@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.filterwarnings("ignore:The information matrix is singular")
def test_separation_warns(information, complete):
    """No finite estimate exists, so the fit must not be reported as converged."""
    if complete:
        X = np.arange(30.0).reshape(-1, 1)
        y = np.repeat([0, 1, 2], 10)
    else:
        # Every row with the flag is in the top category; the others overlap
        X = np.repeat([0.0, 1.0], [30, 10]).reshape(-1, 1)
        y = np.r_[np.tile([0, 1, 2], 10), np.full(10, 2)]
    model = OrdinalLogisticRegression(information=information)
    with pytest.warns(ConvergenceWarning):
        model.fit(X, y)
    assert not model.converged_


def test_max_iter_warns_and_refit_resets(data):
    X, y = data
    model = OrdinalLogisticRegression(max_iter=1)
    with pytest.warns(ConvergenceWarning):
        model.fit(X, y)
    assert model.n_iter_ == 1
    model.set_params(max_iter=100).fit(X, y)
    n_iter = model.n_iter_
    model.fit(X, y)
    assert model.converged_
    assert model.n_iter_ == n_iter == len(model.information_matrix["information"])


def test_parallel_slopes(data):
    X, y = data
    rng = np.random.default_rng(6)
    # The first feature only matters for the upper cutoff
    low = rng.random(800) < expit(0.5 + 0.5 * X[:, 1])
    high = rng.random(800) < expit(2 * X[:, 0])
    varying = low.astype(int) + (low & high)
    result = OrdinalLogisticRegression().fit(X, varying).parallel_slopes_test()
    assert result.table.loc["Beta 0", "p_value"] < 1e-6
    for k in (0, 1):
        binary = LogisticRegression().fit(X, varying > k)
        assert_allclose(result.slopes[k], binary.beta[1:], rtol=1e-6)
    assert (
        OrdinalLogisticRegression()
        .fit(X, y)
        .parallel_slopes_test()
        .table.loc["All features", "p_value"]
        > 0.01
    )
    with pytest.raises(ValueError, match="three categories"):
        OrdinalLogisticRegression().fit(X, y > 1).parallel_slopes_test()


def test_training_data_is_copied(data):
    X, y = data
    X = X.copy()
    model = OrdinalLogisticRegression().fit(X, y)
    before = model.parallel_slopes_test().table
    X[:] = 0
    pd.testing.assert_frame_equal(model.parallel_slopes_test().table, before)


def test_sklearn_compatibility(data):
    X, y = data
    model = OrdinalLogisticRegression(information="empirical", significance=0.1)
    assert clone(model).get_params() == model.get_params()
    assert cross_val_score(model, X, y, cv=3).mean() > 0.35
    search = GridSearchCV(model, {"information": ["expected", "empirical"]}, cv=3)
    assert search.fit(X, y).best_estimator_.converged_


def test_display_summary(data, capsys):
    X, y = data
    model = OrdinalLogisticRegression().fit(pd.DataFrame(X, columns=["a", "b"]), y)
    assert_array_equal(model.summary()["betas"], np.r_[model.coef_[0], model.cutoffs_])
    model.display_summary()
    output = capsys.readouterr().out
    assert "cutoff 0 | 1" in output
    assert "LR chi2(2)" in output
    assert all(f"{value:.4f}" in output for value in model.beta)
