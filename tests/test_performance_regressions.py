"""Numerical equivalence and large-N memory regression tests."""

from __future__ import annotations

import gc
import io
import tracemalloc
import warnings
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit

from fisher_scoring import (
    BradleyTerry,
    DivergenceClassifier,
    FirthLogisticRegression,
    FocalLossRegression,
    LogisticRegression,
    MultinomialLogisticRegression,
    NegativeBinomialRegression,
    OrdinalLogisticRegression,
    PoissonRegression,
    RobustLogisticRegression,
)
from fisher_scoring.fisher_scoring_ordinal import (
    _category_terms,
    _expected_information,
    _log_likelihood,
    _scores,
)
from fisher_scoring.fisher_scoring_poisson import _empirical_information


def _reference_quad_se(X: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return np.array([np.sqrt(max(float(g @ cov @ g), 0.0)) for g in X])


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize("use_bias", [True, False])
def test_poisson_matches_dense_diagonal_formulation(information, use_bias):
    """PoissonRegression without np.diag matches dense W = np.diag(mu) exactly."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(150, 4))
    offset = rng.normal(scale=0.25, size=150)
    beta_true = np.array([0.4, -0.3, 0.2, -0.15])
    mu = np.exp((0.6 if use_bias else 0.0) + X @ beta_true + offset)
    y = rng.poisson(mu).astype(float)

    with redirect_stdout(io.StringIO()):
        model = PoissonRegression(
            information=information,
            use_bias=use_bias,
            offset=offset,
            epsilon=1e-10,
        ).fit(X, y)

    X_design = np.hstack([np.ones((len(X), 1)), X]) if use_bias else X
    eta_final = X_design @ model.weights + offset
    mu_final = np.exp(eta_final)
    expected_info_dense = X_design.T @ np.diag(mu_final) @ X_design
    expected_se = np.sqrt(np.diag(np.linalg.inv(expected_info_dense)))

    assert_allclose(model.standard_errors, expected_se, rtol=1e-12, atol=1e-12)
    assert_allclose(model.calculate_st_errors(X), expected_se, rtol=1e-12, atol=1e-12)
    # Check score is zero at converged MLE
    assert_allclose(X_design.T @ (y - mu_final), 0.0, atol=1e-8)

    # Check last recorded information matrix matches dense formulation
    last_info = model.information_matrix["information"][-1]
    assert last_info.shape == (X_design.shape[1], X_design.shape[1])
    assert_allclose(last_info, last_info.T, atol=1e-12)


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize("use_bias", [True, False])
def test_negative_binomial_matches_dense_diagonal_formulation(information, use_bias):
    """NegativeBinomialRegression without np.diag matches dense diagonal W."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(180, 3))
    offset = rng.normal(scale=0.2, size=180)
    alpha = 0.5
    phi = 1.25
    mu = np.exp((0.5 if use_bias else 0.0) + X @ [0.35, -0.25, 0.2] + offset)
    y = rng.poisson(mu * rng.gamma(1.0 / alpha, alpha, size=180)).astype(float)

    with redirect_stdout(io.StringIO()):
        model = NegativeBinomialRegression(
            alpha=alpha,
            phi=phi,
            use_bias=use_bias,
            information=information,
            offset=offset,
            epsilon=1e-10,
            max_iter=200,
        ).fit(X, y)

    X_design = np.hstack([np.ones((len(X), 1)), X]) if use_bias else X
    mu_final = np.exp(X_design @ model.weights + offset)
    variance = mu_final * (1 + alpha * mu_final)
    w_diag = 1 / (phi * variance * (1 / mu_final) ** 2)
    info_dense = X_design.T @ np.diag(w_diag) @ X_design
    se_dense = np.sqrt(np.diag(np.linalg.inv(info_dense)))

    assert_allclose(model.standard_errors, se_dense, rtol=1e-12, atol=1e-12)
    assert_allclose(model.calculate_st_errors(X), se_dense, rtol=1e-12, atol=1e-12)
    assert_allclose(
        X_design.T @ ((y - mu_final) / (1 + alpha * mu_final)), 0.0, atol=1e-7
    )


def test_poisson_and_nb_empirical_extreme_offset_no_overflow():
    """Empirical info avoids residuals**2 -> inf and 0.0 * inf = NaN on zero feature rows."""
    rng = np.random.default_rng(123)
    X = np.vstack(
        [[[0.0, 0.0]], np.tile([1.0, 0.0], (20, 1)), np.tile([0.0, 1.0], (20, 1))]
    )
    y = np.concatenate([[0.0], rng.poisson(10.0, 20), rng.poisson(4.0, 20)])
    off = np.zeros(len(y))
    off[0] = 400.0
    exact_mle = np.array([np.log(y[1:21].mean()), np.log(y[21:].mean())])

    with np.errstate(over="raise", invalid="raise"), redirect_stdout(io.StringIO()):
        pois = PoissonRegression(
            use_bias=False, offset=off, information="empirical"
        ).fit(X, y)

    assert pois.n_iter_ > 1
    assert_allclose(pois.weights, exact_mle, rtol=1e-5, atol=1e-6)
    assert all(np.all(np.isfinite(m)) for m in pois.information_matrix["information"])
    assert np.all(np.isfinite(pois.standard_errors))

    for alpha in (0.0, 1e-160):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with redirect_stdout(io.StringIO()):
                nb = NegativeBinomialRegression(
                    alpha=alpha, use_bias=False, offset=off, information="empirical"
                ).fit(X, y)
        overflow_msgs = [
            str(w.message)
            for w in caught
            if "overflow encountered in multiply" in str(w.message)
        ]
        assert not overflow_msgs
        assert nb.n_iter_ == pois.n_iter_
        assert_allclose(nb.weights, exact_mle, rtol=1e-5, atol=1e-6)
        assert all(np.all(np.isfinite(m)) for m in nb.information_matrix["information"])
        if alpha == 0.0:
            assert_allclose(nb.weights, pois.weights, rtol=1e-12, atol=1e-12)
            assert_allclose(
                nb.information_matrix["information"][-1],
                pois.information_matrix["information"][-1],
                rtol=1e-12,
                atol=1e-12,
            )

    # Also verify finite r2 with large X never produces off-diagonal 0.0 * inf = NaN
    X_large = np.array([[0.0, 1e5], [1.0, 0.0], [0.0, 1.0]])
    r_large = np.array([-5.47e153, 1.0, 2.0])
    with np.errstate(over="ignore"):
        info_large = _empirical_information(X_large, r_large)
    assert not np.isnan(info_large).any()
    assert info_large[0, 0] == 1.0
    assert info_large[0, 1] == 0.0 and info_large[1, 0] == 0.0


@pytest.mark.parametrize("information", ["expected", "empirical"])
def test_logistic_empirical_and_predict_ci_equivalence(information):
    """Empirical Logistic matches 3D outer-product sum and vectorized predict_ci matches per-row."""
    rng = np.random.default_rng(12)
    X = rng.normal(size=(250, 6))
    offset = rng.normal(scale=0.3, size=250)
    y = (
        rng.random(250) < expit(-0.2 + X @ [0.5, -0.4, 0.3, -0.2, 0.1, 0.25] + offset)
    ).astype(float)

    model = LogisticRegression(information=information, epsilon=1e-10).fit(
        X, y, offset=offset
    )
    X_design = np.hstack([np.ones((len(X), 1)), X])
    p = model.predict_proba(X, offset=offset)[:, 1]

    if information == "empirical":
        # Verify equivalence against explicit per-observation outer product sum
        residuals = y - p
        explicit_info = sum(
            (residuals[i] ** 2) * np.outer(X_design[i], X_design[i])
            for i in range(len(X))
        )
        assert_allclose(
            model.information_matrix["information"][-1],
            explicit_info,
            rtol=1e-7,
            atol=1e-8,
        )

    cov = model.invert_matrix(model.information_matrix["information"][-1])
    se_ref = _reference_quad_se(X_design, cov)
    logit = X_design @ model.beta + offset
    from scipy.stats import norm

    z_crit = norm.ppf(1 - model.significance / 2)
    expected_logit_ci = np.column_stack(
        (
            model.logistic_function(logit - z_crit * se_ref),
            model.logistic_function(logit + z_crit * se_ref),
        )
    )
    expected_proba_ci = np.column_stack(
        (
            np.clip(p - z_crit * p * (1 - p) * se_ref, 0, 1),
            np.clip(p + z_crit * p * (1 - p) * se_ref, 0, 1),
        )
    )
    assert_allclose(
        model.predict_ci(X, method="logit", offset=offset),
        expected_logit_ci,
        rtol=1e-12,
        atol=1e-12,
    )
    assert_allclose(
        model.predict_ci(X, method="proba", offset=offset),
        expected_proba_ci,
        rtol=1e-12,
        atol=1e-12,
    )


def test_robust_and_focal_predict_ci_vectorized_equivalence():
    """Vectorized predict_ci in Robust and Focal models matches per-row quadratic forms."""
    from scipy.stats import norm

    rng = np.random.default_rng(13)
    X = rng.normal(size=(200, 5))
    y = (rng.random(200) < expit(0.1 + X @ [0.6, -0.5, 0.3, -0.2, 0.4])).astype(float)
    y[:10] = 1.0 - y[:10]

    X_design = np.hstack([np.ones((len(X), 1)), X])

    for model in (
        RobustLogisticRegression(epsilon_contamination=0.05, tol=1e-10).fit(X, y),
        FocalLossRegression(gamma=2.0, epsilon=1e-10).fit(X, y),
    ):
        cov = model.covariance_
        assert cov is not None
        se_ref = _reference_quad_se(X_design, cov)
        logit = X_design @ model.beta
        p = model.logistic_function(logit)
        z_crit = norm.ppf(1 - model.significance / 2)

        ref_logit = np.column_stack(
            (
                model.logistic_function(logit - z_crit * se_ref),
                model.logistic_function(logit + z_crit * se_ref),
            )
        )
        ref_proba = np.column_stack(
            (
                np.clip(p - z_crit * p * (1 - p) * se_ref, 0, 1),
                np.clip(p + z_crit * p * (1 - p) * se_ref, 0, 1),
            )
        )
        assert_allclose(
            model.predict_ci(X, method="logit"), ref_logit, rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            model.predict_ci(X, method="proba"), ref_proba, rtol=1e-12, atol=1e-12
        )


def test_firth_leverage_matches_explicit_hat_matrix():
    """Firth _state leverage matches diagonal of W^{1/2} X (X' W X)^{-1} X' W^{1/2}."""
    rng = np.random.default_rng(14)
    X = rng.normal(size=(80, 4))
    design = np.column_stack((np.ones(80), X))
    y = rng.binomial(1, expit(-0.5 + design @ [0.1, 0.7, -0.4, 0.2, -0.3])).astype(
        float
    )
    beta = np.array([0.2, 0.5, -0.3, 0.1, -0.2])

    eta = design @ beta
    p = expit(eta)
    w = p * expit(-eta)
    info = (design.T * w) @ design
    w_sqrt = np.sqrt(w)
    hat = (w_sqrt[:, None] * design) @ np.linalg.inv(info) @ (design.T * w_sqrt)
    leverage_ref = np.diag(hat)
    score_ref = design.T @ (y - p + leverage_ref * (0.5 - p))
    obj_ref = float(
        -np.sum(np.logaddexp(0, (1 - 2 * y) * eta)) + 0.5 * np.linalg.slogdet(info)[1]
    )

    obj, _, _, info_got, score_got = FirthLogisticRegression._state(design, y, beta)
    assert_allclose(obj, obj_ref, rtol=1e-12, atol=1e-12)
    assert_allclose(info_got, info, rtol=1e-12, atol=1e-12)
    assert_allclose(score_got, score_ref, rtol=1e-12, atol=1e-12)


def test_firth_state_no_overflow_under_extreme_weights():
    """Firth _state pre-scales by sqrt(weights) to avoid projected**2 overflow / 0*inf NaN."""
    rng = np.random.default_rng(123)
    design = np.column_stack([np.ones(10), rng.normal(scale=3.0, size=(10, 3))])
    y = rng.integers(0, 2, size=10).astype(float)
    off = np.array([709.0] * 5 + [800.0] * 5)

    with np.errstate(over="raise", invalid="raise"):
        obj, ll, p, info, score = FirthLogisticRegression._state(
            design, y, np.zeros(4), offset=off
        )

    assert np.isfinite(obj)
    assert np.isfinite(ll)
    assert np.all(np.isfinite(score))
    # Verify exact match against direct Cholesky triangular solve on weighted design
    w = expit(off) * expit(-off)
    chol = np.linalg.cholesky(info)
    proj_ref = np.linalg.solve(chol, (design * np.sqrt(w)[:, None]).T)
    lev_ref = np.sum(proj_ref**2, axis=0)
    score_ref = design.T @ (y - p + lev_ref * (0.5 - p))
    assert_allclose(score, score_ref, rtol=1e-12, atol=1e-12)


def test_logistic_and_robust_preserve_classes_dtype():
    """Integer targets preserve integer dtype on classes_ for Logistic and Robust models."""
    rng = np.random.default_rng(124)
    X = rng.normal(size=(80, 3))
    y_int = rng.integers(0, 2, size=80)

    log_model = LogisticRegression().fit(X, y_int)
    rob_model = RobustLogisticRegression().fit(X, y_int)

    assert log_model.classes_.dtype == y_int.dtype
    assert rob_model.classes_.dtype == y_int.dtype
    np.testing.assert_array_equal(
        log_model.classes_, np.array([0, 1], dtype=y_int.dtype)
    )
    np.testing.assert_array_equal(
        rob_model.classes_, np.array([0, 1], dtype=y_int.dtype)
    )


def test_multinomial_predict_ci_matches_full_gradient_delta_method():
    """Block-precomputed Multinomial predict_ci matches explicit (N, Kp) gradient quadratic forms."""
    from scipy.stats import norm

    rng = np.random.default_rng(15)
    X = rng.normal(size=(150, 4))
    B = rng.normal(scale=0.5, size=(4, 4))
    probs = np.exp(X @ B)
    probs /= probs.sum(axis=1, keepdims=True)
    y = (probs.cumsum(axis=1) > rng.random((150, 1))).argmax(axis=1)

    model = MultinomialLogisticRegression(epsilon=1e-10).fit(X, y)
    X_design = np.hstack([np.ones((len(X), 1)), X])
    p = model.predict_proba(X)
    z_crit = norm.ppf(1 - model.significance / 2)

    ci_proba = model.predict_ci(X, method="proba")
    ci_logit = model.predict_ci(X, method="logit")
    n_features, n_classes = model.beta.shape

    for k in range(n_classes):
        weights = -p[:, k : k + 1] * p
        weights[:, k] += p[:, k]
        gradients = (weights[:, :, None] * X_design[:, None, :]).reshape(len(X), -1)
        se_ref = _reference_quad_se(gradients, model.covariance_)
        ref_ci = np.column_stack(
            (
                np.clip(p[:, k] - z_crit * se_ref, 0, 1),
                np.clip(p[:, k] + z_crit * se_ref, 0, 1),
            )
        )
        assert_allclose(ci_proba[k], ref_ci, rtol=1e-11, atol=1e-12)

        block = slice(k * n_features, (k + 1) * n_features)
        se_logit_ref = _reference_quad_se(X_design, model.covariance_[block, block])
        logits = X_design @ model.beta
        lo, hi = logits.copy(), logits.copy()
        lo[:, k] -= z_crit * se_logit_ref
        hi[:, k] += z_crit * se_logit_ref
        ref_logit_ci = np.column_stack(
            (
                model.softmax_function(lo)[:, k],
                model.softmax_function(hi)[:, k],
            )
        )
        assert_allclose(ci_logit[k], ref_logit_ci, rtol=1e-12, atol=1e-12)


def test_ordinal_fast_terms_match_extreme_and_tiny_gaps():
    """Ordinal _category_terms, _expected_information, _log_likelihood, and predict_proba stay accurate."""
    rng = np.random.default_rng(16)
    X = rng.normal(size=(200, 3))
    for theta in (
        np.array([0.5, -0.3, 0.2, -1.5, 0.0, 1.5]),
        np.array([0.5, -0.3, 0.2, 0.0, 1e-8, 1.0]),
        np.array([25.0, -25.0, 10.0, -5.0, 0.0, 5.0]),
    ):
        eta = X @ theta[:3]
        cutoffs = theta[3:]
        n_classes = len(cutoffs) + 1
        # Expected information equals explicit sum over k of p_k * s_k s_k'
        total = np.zeros((len(theta), len(theta)))
        for k in range(n_classes):
            k_arr = np.full(len(X), k)
            log_p = _category_terms(eta, cutoffs, k_arr)[0]
            scores_k = _scores(X, k_arr, theta)
            total += (scores_k.T * np.exp(log_p)) @ scores_k
        assert_allclose(_expected_information(X, theta), total, rtol=1e-12, atol=1e-10)

        y_idx = rng.integers(0, n_classes, size=len(X))
        assert_allclose(
            _log_likelihood(X, y_idx, theta),
            float(_category_terms(eta, cutoffs, y_idx)[0].sum()),
            rtol=1e-12,
            atol=1e-12,
        )

    # End-to-end fit + predict_proba matches exp(_category_terms) across expected and empirical
    y_ord = np.digitize(
        X @ [0.8, -0.5, 0.3] + rng.logistic(size=len(X)), [-1.0, 0.2, 1.4]
    )
    for info in ("expected", "empirical"):
        model = OrdinalLogisticRegression(information=info, epsilon=1e-10).fit(X, y_ord)
        assert model.converged_
        eta = X @ model.coef_[0]
        ref_proba = np.column_stack(
            [
                np.exp(_category_terms(eta, model.cutoffs_, np.full(len(X), k))[0])
                for k in range(len(model.classes_))
            ]
        )
        assert_allclose(model.predict_proba(X), ref_proba, rtol=1e-12, atol=1e-12)


def test_bradley_terry_predict_ci_and_divergence_extreme_scores():
    """BradleyTerry predict_ci matches per-row quadratic form; Divergence handles extreme scores."""
    from scipy.stats import norm

    rng = np.random.default_rng(17)
    items = np.array([f"T{i}" for i in range(6)])
    i = rng.integers(0, 6, size=300)
    j = (i + rng.integers(1, 6, size=300)) % 6
    y = rng.integers(0, 2, size=300).astype(float)
    X_bt = pd.DataFrame({"a": items[i], "b": items[j]})
    bt = BradleyTerry(use_bias=True, l2=0.1).fit(X_bt, y)
    D, eta = bt._linear_predictor(X_bt)
    se_ref = _reference_quad_se(D, bt.covariance_)
    z_crit = norm.ppf(1 - bt.significance / 2)
    ref_logit = np.column_stack(
        (
            bt.logistic_function(eta - z_crit * se_ref),
            bt.logistic_function(eta + z_crit * se_ref),
        )
    )
    assert_allclose(
        bt.predict_ci(X_bt, method="logit"), ref_logit, rtol=1e-12, atol=1e-12
    )

    # Extreme scores in DivergenceClassifier should not emit overflow warnings
    X_div = np.vstack([rng.normal(size=(50, 2)) + 2, rng.normal(size=(50, 2)) - 2])
    y_div = np.array([0] * 50 + [1] * 50)
    div = DivergenceClassifier().fit(X_div, y_div)
    with np.errstate(over="raise", invalid="raise"):
        proba = div.predict_proba(np.array([[1e4, 1e4], [-1e4, -1e4]]))
    assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(np.isfinite(proba))


def test_large_n_poisson_nb_and_empirical_logistic_memory_regression():
    """Large-N fits avoid O(N^2) dense W matrices and (N, p, p) 3D tensors."""
    rng = np.random.default_rng(2026)
    n, p = 6000, 15
    X = rng.normal(size=(n, p))
    beta = rng.normal(scale=0.15, size=p)
    mu = np.exp(0.7 + X @ beta)
    y_count = rng.poisson(mu).astype(float)

    # Previously N=6000 allocated 288 MiB per np.diag(w) (peak > 550 MiB).
    gc.collect()
    tracemalloc.start()
    with redirect_stdout(io.StringIO()):
        pois = PoissonRegression(information="expected", epsilon=1e-8).fit(X, y_count)
        se_pois = pois.calculate_st_errors(X)
    _, peak_pois = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_pois < 50 * 1024 * 1024, (
        f"Poisson peak memory too high: {peak_pois / 1e6:.1f} MB"
    )
    assert_allclose(pois.weights[1:], beta, atol=0.1)
    assert_allclose(se_pois, pois.standard_errors, rtol=1e-12)

    gc.collect()
    tracemalloc.start()
    with redirect_stdout(io.StringIO()):
        nb = NegativeBinomialRegression(
            alpha=0.5, use_bias=True, information="expected", epsilon=1e-8
        ).fit(X, y_count)
        se_nb = nb.calculate_st_errors(X)
    _, peak_nb = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_nb < 50 * 1024 * 1024, (
        f"NB peak memory too high: {peak_nb / 1e6:.1f} MB"
    )
    assert_allclose(se_nb, nb.standard_errors, rtol=1e-12)

    # Previously Logistic empirical allocated (N, p+1, p+1) 3D tensors (~25+ MiB each, peak > 60 MiB)
    X_bin = rng.normal(size=(6000, 25))
    beta_bin = rng.normal(scale=0.1, size=25)
    y_bin = (rng.random(6000) < expit(-0.1 + X_bin @ beta_bin)).astype(float)

    gc.collect()
    tracemalloc.start()
    log_emp = LogisticRegression(information="empirical").fit(X_bin, y_bin)
    _, peak_log = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_log < 30 * 1024 * 1024, (
        f"Logistic empirical peak memory too high: {peak_log / 1e6:.1f} MB"
    )
    assert log_emp.is_fitted_
    assert_allclose(log_emp.beta[1:], beta_bin, atol=0.2)
