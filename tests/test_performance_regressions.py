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
from fisher_scoring.fisher_scoring_poisson import (
    _empirical_information,
    _starting_weights,
)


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

    # Verify recorded information matrices at iteration 0 (exact at _starting_weights)
    # and at convergence against dense expected or explicit per-observation empirical sums
    w0 = _starting_weights(X_design, y, offset)
    mu_0 = np.exp(np.clip(X_design @ w0 + offset, -500, 500))
    expected_info_0 = X_design.T @ np.diag(mu_0) @ X_design
    first_info = model.information_matrix["information"][0]
    last_info = model.information_matrix["information"][-1]
    assert first_info.shape == (X_design.shape[1], X_design.shape[1])
    assert last_info.shape == (X_design.shape[1], X_design.shape[1])

    if information == "expected":
        assert_allclose(first_info, expected_info_0, rtol=1e-12, atol=1e-12)
        assert_allclose(last_info, expected_info_dense, rtol=1e-7, atol=1e-8)
    else:
        scores_0 = (y - mu_0)[:, None] * X_design
        empirical_info_0 = sum(np.outer(s, s) for s in scores_0)
        assert_allclose(first_info, empirical_info_0, rtol=1e-12, atol=1e-12)
        assert not np.allclose(first_info, expected_info_0, rtol=1e-2, atol=1e-2)

        scores_final = (y - mu_final)[:, None] * X_design
        empirical_info_final = sum(np.outer(s, s) for s in scores_final)
        assert_allclose(last_info, empirical_info_final, rtol=1e-7, atol=1e-8)
        assert not np.allclose(last_info, expected_info_dense, rtol=1e-2, atol=1e-2)
        assert_allclose(
            _empirical_information(X_design, y - mu_final),
            empirical_info_final,
            rtol=1e-12,
            atol=1e-12,
        )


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

    # Verify recorded information matrices at iteration 0 (exact at _starting_weights)
    # and at convergence against dense expected or explicit per-observation empirical sums
    w0 = _starting_weights(X_design, y, offset, alpha)
    mu_0 = np.exp(np.clip(X_design @ w0 + offset, -500, 500))
    expected_info_0 = X_design.T @ np.diag(mu_0 / (1 + alpha * mu_0)) @ X_design
    expected_info_final = (
        X_design.T @ np.diag(mu_final / (1 + alpha * mu_final)) @ X_design
    )
    first_info = model.information_matrix["information"][0]
    last_info = model.information_matrix["information"][-1]
    assert first_info.shape == (X_design.shape[1], X_design.shape[1])
    assert last_info.shape == (X_design.shape[1], X_design.shape[1])

    if information == "expected":
        assert_allclose(first_info, expected_info_0, rtol=1e-12, atol=1e-12)
        assert_allclose(last_info, expected_info_final, rtol=1e-7, atol=1e-8)
    else:
        wr_0 = (y - mu_0) / (1 + alpha * mu_0)
        scores_0 = wr_0[:, None] * X_design
        empirical_info_0 = sum(np.outer(s, s) for s in scores_0)
        assert_allclose(first_info, empirical_info_0, rtol=1e-12, atol=1e-12)
        assert not np.allclose(first_info, expected_info_0, rtol=1e-2, atol=1e-2)

        wr_final = (y - mu_final) / (1 + alpha * mu_final)
        scores_final = wr_final[:, None] * X_design
        empirical_info_final = sum(np.outer(s, s) for s in scores_final)
        assert_allclose(last_info, empirical_info_final, rtol=1e-7, atol=1e-8)
        assert not np.allclose(last_info, expected_info_final, rtol=1e-2, atol=1e-2)
        assert_allclose(
            _empirical_information(X_design, wr_final),
            empirical_info_final,
            rtol=1e-12,
            atol=1e-12,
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


@pytest.mark.parametrize("n_classes", [2, 3, 4, 5, 8])
def test_ordinal_expected_information_exact_parity_across_categories(
    n_classes, monkeypatch
):
    """_expected_information matches explicit category-by-category sum across K >= 2."""
    import fisher_scoring.fisher_scoring_ordinal as fso

    rng = np.random.default_rng(100 + n_classes)
    n, p = 240, 4
    X = rng.normal(size=(n, p))
    beta = rng.normal(scale=0.6, size=p)
    cutoffs = np.linspace(-2.0, 2.0, n_classes - 1)
    theta = np.concatenate([beta, cutoffs])
    eta = X @ beta

    # Direct category-by-category reference matching E[s(theta) s(theta)']
    n_cutoffs = n_classes - 1
    ref_weight = np.zeros(n)
    ref_cross = np.zeros((n, n_cutoffs))
    ref_info = np.zeros((p + n_cutoffs, p + n_cutoffs))
    for k in range(n_classes):
        log_p, d_eta, d_upper, d_lower = _category_terms(eta, cutoffs, np.full(n, k))
        prob = np.exp(log_p)
        ref_weight += prob * d_eta**2
        if k < n_cutoffs:
            ref_cross[:, k] += prob * d_eta * d_upper
            ref_info[p + k, p + k] += np.sum(prob * d_upper**2)
        if k > 0:
            ref_cross[:, k - 1] += prob * d_eta * d_lower
            ref_info[p + k - 1, p + k - 1] += np.sum(prob * d_lower**2)
        if 0 < k < n_cutoffs:
            off_diag = np.sum(prob * d_upper * d_lower)
            ref_info[p + k, p + k - 1] += off_diag
            ref_info[p + k - 1, p + k] += off_diag
    ref_info[:p, :p] = (X.T * ref_weight) @ X
    ref_info[:p, p:] = X.T @ ref_cross
    ref_info[p:, :p] = ref_info[:p, p:].T

    got_info = _expected_information(X, theta)
    assert_allclose(got_info, ref_info, rtol=1e-12, atol=1e-12)
    # Explicitly verify beta-cutoff cross block (top-right and bottom-left)
    assert_allclose(got_info[:p, p:], ref_info[:p, p:], rtol=1e-12, atol=1e-12)
    assert_allclose(got_info[p:, :p], ref_info[p:, :p], rtol=1e-12, atol=1e-12)

    # Verify multi-block cutoff streaming (block_k=1 and block_k=2) gives identical results
    for block_elems in (n, 2 * n):
        monkeypatch.setattr(fso, "_EXPECTED_INFO_BLOCK_ELEMENTS", block_elems)
        assert_allclose(
            _expected_information(X, theta), ref_info, rtol=1e-12, atol=1e-12
        )
    monkeypatch.undo()

    # Full fit covariance and standard errors match inverse of reference information
    y = np.digitize(eta + rng.logistic(size=n), cutoffs)
    model = OrdinalLogisticRegression(information="expected", epsilon=1e-10).fit(X, y)
    assert model.converged_
    eta_hat = X @ model.coef_[0]
    explicit_at_mle = np.zeros((p + n_cutoffs, p + n_cutoffs))
    for k in range(n_classes):
        k_arr = np.full(n, k)
        prob_k = np.exp(_category_terms(eta_hat, model.cutoffs_, k_arr)[0])
        scores_k = _scores(X, k_arr, model.beta)
        explicit_at_mle += (scores_k.T * prob_k) @ scores_k
    cov_ref = np.linalg.inv(explicit_at_mle)
    assert_allclose(model.covariance_, cov_ref, rtol=1e-11, atol=1e-12)
    assert_allclose(
        model.standard_errors, np.sqrt(np.diag(cov_ref)), rtol=1e-11, atol=1e-12
    )


def test_multinomial_and_ordinal_large_nk_bounded_memory_and_parity():
    """Chunked Multinomial predict_ci and Ordinal scoring/predict_proba stay bounded in memory."""
    from scipy.stats import norm

    rng = np.random.default_rng(2027)

    # 1. Multinomial predict_ci with large N * K * K (triggers multi-chunk path)
    n_mn, p_mn, k_mn = 4000, 4, 40
    X_mn = rng.normal(size=(n_mn, p_mn))
    beta_mn = rng.normal(scale=0.15, size=(p_mn, k_mn))
    A = rng.normal(scale=0.03, size=(k_mn * p_mn, k_mn * p_mn))
    cov_mn = A @ A.T
    mn = MultinomialLogisticRegression(use_bias=False)
    mn.is_fitted_ = True
    mn.beta = beta_mn
    mn.covariance_ = cov_mn
    mn.classes_ = np.arange(k_mn)

    # Previously (4000, 40, 40) float64 alone allocated 51.2 MiB (+ intermediates)
    gc.collect()
    tracemalloc.start()
    ci_proba = mn.predict_ci(X_mn, method="proba")
    _, peak_mn_proba = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_mn_proba < 25 * 1024 * 1024, (
        f"Multinomial predict_ci(proba) peak too high: {peak_mn_proba / 1e6:.1f} MB"
    )

    gc.collect()
    tracemalloc.start()
    ci_logit = mn.predict_ci(X_mn, method="logit")
    _, peak_mn_logit = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_mn_logit < 25 * 1024 * 1024, (
        f"Multinomial predict_ci(logit) peak too high: {peak_mn_logit / 1e6:.1f} MB"
    )

    # Verify chunked parity on sampled rows across chunk boundaries
    sample_idx = np.array([0, 1, 79, 80, 81, 1500, n_mn - 1])
    X_sub = X_mn[sample_idx]
    logits_sub = X_sub @ beta_mn
    p_sub = mn.softmax_function(logits_sub)
    z_crit = norm.ppf(1 - mn.significance / 2)
    for k in (0, 1, k_mn // 2, k_mn - 1):
        weights = -p_sub[:, k : k + 1] * p_sub
        weights[:, k] += p_sub[:, k]
        gradients = (weights[:, :, None] * X_sub[:, None, :]).reshape(len(X_sub), -1)
        se_ref = _reference_quad_se(gradients, cov_mn)
        ref_proba = np.column_stack(
            (
                np.clip(p_sub[:, k] - z_crit * se_ref, 0.0, 1.0),
                np.clip(p_sub[:, k] + z_crit * se_ref, 0.0, 1.0),
            )
        )
        assert_allclose(ci_proba[k][sample_idx], ref_proba, rtol=1e-12, atol=1e-13)

        block = slice(k * p_mn, (k + 1) * p_mn)
        se_logit_ref = _reference_quad_se(X_sub, cov_mn[block, block])
        lo, hi = logits_sub.copy(), logits_sub.copy()
        lo[:, k] -= z_crit * se_logit_ref
        hi[:, k] += z_crit * se_logit_ref
        ref_logit = np.column_stack(
            (
                mn.softmax_function(lo)[:, k],
                mn.softmax_function(hi)[:, k],
            )
        )
        assert_allclose(ci_logit[k][sample_idx], ref_logit, rtol=1e-12, atol=1e-13)

    # 2. Ordinal _expected_information and predict_proba with large N * K
    n_ord, p_ord, k_ord = 10000, 6, 100
    X_ord = rng.normal(size=(n_ord, p_ord))
    beta_ord = rng.normal(scale=0.3, size=p_ord)
    cutoffs_ord = np.linspace(-3.0, 3.0, k_ord - 1)
    theta_ord = np.concatenate([beta_ord, cutoffs_ord])

    # Previously 5 * (99, 10000) float64 buffers allocated ~40+ MiB
    gc.collect()
    tracemalloc.start()
    info_ord = _expected_information(X_ord, theta_ord)
    _, peak_ord_info = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_ord_info < 20 * 1024 * 1024, (
        f"Ordinal _expected_information peak too high: {peak_ord_info / 1e6:.1f} MB"
    )
    assert info_ord.shape == (p_ord + k_ord - 1, p_ord + k_ord - 1)
    assert_allclose(info_ord, info_ord.T, rtol=1e-12, atol=1e-12)

    # Parity check on smaller slice across multiple cutoff blocks
    ord_model = OrdinalLogisticRegression()
    ord_model.beta = theta_ord
    ord_model.coef_ = beta_ord.reshape(1, -1)
    ord_model.cutoffs_ = cutoffs_ord
    ord_model.classes_ = np.arange(k_ord)
    ord_model.n_features_in_ = p_ord
    ord_model.feature_names = None

    # Previously u, F, Fm + proba allocated ~32 MiB; streaming allocates only ~8 MiB output + O(N)
    gc.collect()
    tracemalloc.start()
    proba_ord = ord_model.predict_proba(X_ord)
    _, peak_ord_proba = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_ord_proba < 15 * 1024 * 1024, (
        f"Ordinal predict_proba peak too high: {peak_ord_proba / 1e6:.1f} MB"
    )
    assert_allclose(proba_ord.sum(axis=1), 1.0, rtol=1e-12, atol=1e-12)
    eta_sub = X_ord[:50] @ beta_ord
    ref_proba_sub = np.column_stack(
        [
            np.exp(_category_terms(eta_sub, cutoffs_ord, np.full(50, k))[0])
            for k in range(k_ord)
        ]
    )
    assert_allclose(proba_ord[:50], ref_proba_sub, rtol=1e-12, atol=1e-12)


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
