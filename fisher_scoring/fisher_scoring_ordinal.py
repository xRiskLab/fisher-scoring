"""
fisher_scoring_ordinal.py.

Ordinal Logistic Regression (proportional odds)
-----------------------------------------------

Author: xRiskLab (deburky)
GitHub: github.com/xRiskLab
License: MIT

Fisher scoring for an outcome with K ordered categories. One coefficient vector
shifts a latent score and K - 1 increasing cutoffs split that score into the
categories:

    P(y <= k | x) = expit(cutoff_k - x' beta)

A positive coefficient moves observations towards higher categories. This is the
parameterization of Stata's ologit. There is no separate intercept because the
cutoffs play that role.

References:

Peter McCullagh. Regression Models for Ordinal Data. Journal of the Royal
Statistical Society, Series B, 42(2), 1980.

Rollin Brant. Assessing Proportionality in the Proportional Odds Model for
Ordinal Logistic Regression. Biometrics, 46(4), 1990.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, NamedTuple, Tuple, Union

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.special import expit, logit
from scipy.stats import chi2, norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.validation import check_array

from ._typing import MatrixLike, VectorLike


class _ScoringResult(NamedTuple):
    """Outcome of the scoring iterations."""

    theta: np.ndarray
    converged: bool
    log_likelihoods: List[float]
    thetas: List[np.ndarray]
    informations: List[np.ndarray]


class ParallelSlopesTest(NamedTuple):
    """Result of OrdinalLogisticRegression.parallel_slopes_test."""

    table: pd.DataFrame
    slopes: pd.DataFrame


def _category_terms(
    eta: np.ndarray, cutoffs: np.ndarray, k: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Log-probability of category k and its derivatives.

    Returns log p and the derivatives of log p with respect to the linear
    predictor, the upper cutoff and the lower cutoff. They are written so that
    nothing is computed as a difference of two nearly equal probabilities. The
    derivative for a cutoff that does not exist (first or last category) is 0.
    """
    bounds = np.concatenate(([-np.inf], cutoffs, [np.inf]))
    upper = bounds[k + 1] - eta
    lower = bounds[k] - eta
    # expit(u) - expit(l) = expit(u) * expit(-l) * (1 - exp(l - u))
    gap = -np.expm1(bounds[k] - bounds[k + 1])
    log_p = -np.logaddexp(0, -upper) - np.logaddexp(0, lower) + np.log(gap)
    # Equal expressions; each keeps tiny values that the other rounds to 0, which
    # would make a separated outcome look like a converged fit
    d_eta = np.where(
        upper > 0, expit(lower) - expit(-upper), expit(upper) - expit(-lower)
    )
    d_upper = np.exp(np.logaddexp(0, lower) - np.logaddexp(0, upper)) / gap
    d_lower = -np.exp(np.logaddexp(0, -upper) - np.logaddexp(0, -lower)) / gap
    return log_p, d_eta, d_upper, d_lower


def _log_likelihood(X: np.ndarray, y_idx: np.ndarray, theta: np.ndarray) -> float:
    """Log-likelihood; -inf when the cutoffs are not increasing."""
    cutoffs = theta[X.shape[1] :]
    if not np.all(np.isfinite(theta)) or np.any(np.diff(cutoffs) <= 0):
        return -np.inf
    eta = X @ theta[: X.shape[1]]
    return float(_category_terms(eta, cutoffs, y_idx)[0].sum())


def _scores(X: np.ndarray, y_idx: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Score of each observation, shape (n, p + K - 1)."""
    n, p = X.shape
    cutoffs = theta[p:]
    n_cutoffs = len(cutoffs)
    _, d_eta, d_upper, d_lower = _category_terms(X @ theta[:p], cutoffs, y_idx)
    scores = np.zeros((n, p + n_cutoffs))
    scores[:, :p] = X * d_eta[:, None]
    has_upper = np.flatnonzero(y_idx < n_cutoffs)
    has_lower = np.flatnonzero(y_idx > 0)
    scores[has_upper, p + y_idx[has_upper]] = d_upper[has_upper]
    scores[has_lower, p + y_idx[has_lower] - 1] = d_lower[has_lower]
    return scores


def _expected_information(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Expected information: sum over i and k of p_ik * s_ik s_ik'."""
    n, p = X.shape
    cutoffs = theta[p:]
    n_cutoffs = len(cutoffs)
    eta = X @ theta[:p]
    weight = np.zeros(n)
    cross = np.zeros((n, n_cutoffs))
    info = np.zeros((p + n_cutoffs, p + n_cutoffs))
    for k in range(n_cutoffs + 1):
        log_p, d_eta, d_upper, d_lower = _category_terms(eta, cutoffs, np.full(n, k))
        prob = np.exp(log_p)
        weight += prob * d_eta**2
        if k < n_cutoffs:
            cross[:, k] += prob * d_eta * d_upper
            info[p + k, p + k] += np.sum(prob * d_upper**2)
        if k > 0:
            cross[:, k - 1] += prob * d_eta * d_lower
            info[p + k - 1, p + k - 1] += np.sum(prob * d_lower**2)
        if 0 < k < n_cutoffs:
            off_diagonal = np.sum(prob * d_upper * d_lower)
            info[p + k, p + k - 1] += off_diagonal
            info[p + k - 1, p + k] += off_diagonal
    info[:p, :p] = (X.T * weight) @ X
    info[:p, p:] = X.T @ cross
    info[p:, :p] = info[:p, p:].T
    return info


def _inverse(information: np.ndarray) -> np.ndarray:
    """Inverse after scaling to a unit diagonal, so feature units do not matter."""
    diagonal = np.diag(information)
    if not np.all(np.isfinite(information)) or np.any(diagonal <= 0):
        raise np.linalg.LinAlgError("The information matrix is singular.")
    scale = 1 / np.sqrt(diagonal)
    scaled = information * np.outer(scale, scale)
    if np.linalg.cond(scaled) > 1e14:
        raise np.linalg.LinAlgError("The information matrix is singular.")
    return np.asarray(np.linalg.inv(scaled) * np.outer(scale, scale))


def _information(
    X: np.ndarray, y_idx: np.ndarray, theta: np.ndarray, kind: str
) -> np.ndarray:
    if kind == "expected":
        return _expected_information(X, theta)
    scores = _scores(X, y_idx, theta)
    return np.asarray(scores.T @ scores)


def _fit_scoring(
    X: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    information: str,
    epsilon: float,
    max_iter: int,
    verbose: bool = False,
) -> _ScoringResult:
    """Fisher scoring with step halving, started at the model without features."""
    shares = np.bincount(y_idx, minlength=n_classes) / len(y_idx)
    theta = np.concatenate((np.zeros(X.shape[1]), logit(np.cumsum(shares)[:-1])))
    value = _log_likelihood(X, y_idx, theta)
    log_likelihoods, thetas, informations = [value], [theta], []
    converged = False

    # One extra pass only checks convergence of the last update.
    for iteration in range(max_iter + 1):
        score = _scores(X, y_idx, theta).sum(axis=0)
        accepted = False
        # The empirical matrix can give poor steps; expected scoring is the fallback.
        for kind in dict.fromkeys((information, "expected")):
            try:
                info = _information(X, y_idx, theta, kind)
                step = _inverse(info) @ score
            except np.linalg.LinAlgError:
                continue
            if np.linalg.norm(step) <= epsilon * (1 + np.linalg.norm(theta)):
                converged = True
                break
            if iteration == max_iter:
                break
            if kind == "empirical":
                # In small samples full empirical steps can overshoot back and forth
                # around the solution, so cap them at the length that is best under
                # the expected curvature
                curvature = step @ _expected_information(X, theta) @ step
                if curvature > 0:
                    step = step * min(1.0, float(score @ step) / curvature)
            slack = 1e-13 * (1 + abs(value))
            for _ in range(40):
                candidate = theta + step
                candidate_value = _log_likelihood(X, y_idx, candidate)
                if candidate_value >= value - slack:
                    accepted = True
                    break
                step = step / 2
            if accepted:
                break
        if converged or not accepted:
            break
        theta, value = candidate, candidate_value
        informations.append(info)
        thetas.append(theta)
        log_likelihoods.append(value)
        if verbose:
            print(f"Iteration: {iteration + 1}, Log Likelihood: {value:.8f}")
    return _ScoringResult(theta, converged, log_likelihoods, thetas, informations)


class OrdinalLogisticRegression(ClassifierMixin, BaseEstimator):
    """
    Proportional-odds logistic regression fitted with Fisher scoring.

    The model is P(y <= k | x) = expit(cutoff_k - x' beta), as in Stata's ologit:
    one coefficient per feature, and cutoffs in place of an intercept.

    Parameters:
        epsilon: Convergence threshold on the size of the step, relative to the
            size of the parameter vector.
        max_iter: Maximum number of scoring iterations.
        information: 'expected' or 'empirical'. Used for the steps and for the
            standard errors. Empirical scoring falls back to an expected step if
            its own step fails.
        significance: Significance level for confidence intervals.
        verbose: Print the log-likelihood at each iteration.

    Category order: numeric and boolean targets are ordered by value, and an
    ordered pandas Categorical keeps its own order. Text labels are rejected
    because their alphabetical order is rarely the intended one.

    Attributes:
        classes_: Categories from lowest to highest.
        coef_: Coefficients, shape (1, n_features).
        cutoffs_: Increasing cutoffs, shape (n_classes - 1,).
        beta: Coefficients followed by cutoffs; the order of standard_errors,
            p_values, the bounds and covariance_.
        log_likelihood_, null_log_likelihood_: With and without the features.
        loss_history: Log-likelihood at the start and after each iteration.
        n_iter_, converged_: Iterations used, and whether the fit converged.
    """

    def __init__(
        self,
        epsilon: float = 1e-10,
        max_iter: int = 100,
        information: str = "expected",
        significance: float = 0.05,
        verbose: bool = False,
    ) -> None:
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.information = information
        self.significance = significance
        self.verbose = verbose

    @staticmethod
    def _encode_target(y: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return the ordered categories present in y and the index of each row."""
        values = y.array if isinstance(y, (pd.Series, pd.Index)) else y
        if isinstance(values, pd.Categorical) and values.ordered:
            codes = np.asarray(values.codes, dtype=np.int64)
            if np.any(codes < 0):
                raise ValueError("y contains missing values.")
            present, y_idx = np.unique(codes, return_inverse=True)
            return np.asarray(values.categories)[present], y_idx
        if isinstance(
            values, pd.api.extensions.ExtensionArray
        ) and pd.api.types.is_numeric_dtype(values.dtype):
            # Nullable pandas numbers and booleans would become an object array
            values = values.to_numpy(dtype=np.float64, na_value=np.nan)
        labels = np.asarray(values)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        if labels.ndim != 1:
            raise ValueError("y must be one-dimensional.")
        if labels.dtype.kind not in "biuf":
            raise ValueError(
                "The order of the categories in y is not known. Use numbers or an "
                "ordered pandas Categorical, for example pd.Categorical(y, "
                "categories=['low', 'medium', 'high'], ordered=True)."
            )
        if not np.all(np.isfinite(labels)):
            raise ValueError("y contains missing or infinite values.")
        classes, y_idx = np.unique(labels, return_inverse=True)
        return classes, y_idx

    def fit(
        self, X: MatrixLike, y: Union[VectorLike, pd.Categorical]
    ) -> OrdinalLogisticRegression:
        """Fit the model to features X and ordered categories y."""
        if self.information not in ("expected", "empirical"):
            raise ValueError("information must be 'expected' or 'empirical'.")
        if not 0 < self.epsilon < np.inf:
            raise ValueError("epsilon must be positive and finite.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter must be an integer of at least 1.")
        if not 0 < self.significance < 1:
            raise ValueError("significance must be between 0 and 1.")

        feature_names = (
            [str(name) for name in X.columns] if isinstance(X, pd.DataFrame) else None
        )
        # Copied because parallel_slopes_test uses the training data again later
        design = np.array(check_array(X, dtype=np.float64), dtype=np.float64)
        classes, y_idx = self._encode_target(y)
        if len(y_idx) != len(design):
            raise ValueError("X and y have different numbers of rows.")
        if len(classes) < 2:
            raise ValueError("y must contain at least two categories.")
        spread = design.std(axis=0)
        # A constant column can have a tiny nonzero spread from rounding
        constant = spread <= 1e-12 * np.abs(design).max(axis=0)
        standardized = (design - design.mean(axis=0)) / np.where(constant, 1, spread)
        if constant.any() or np.linalg.matrix_rank(standardized) < design.shape[1]:
            raise ValueError(
                "X has constant or collinear columns. Leave out any intercept "
                "column: the cutoffs take its place."
            )

        result = _fit_scoring(
            design,
            y_idx,
            len(classes),
            self.information,
            self.epsilon,
            self.max_iter,
            self.verbose,
        )
        if not result.converged:
            warnings.warn(
                "Ordinal scoring did not converge. Increase max_iter, or check "
                "whether a feature separates the categories perfectly.",
                ConvergenceWarning,
                stacklevel=2,
            )

        n_features = design.shape[1]
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.feature_names = feature_names
        self.beta = result.theta
        self.coef_ = self.beta[:n_features].reshape(1, -1)
        self.cutoffs_ = self.beta[n_features:]
        self.converged_ = result.converged
        self.n_iter_ = len(result.informations)
        self.loss_history = result.log_likelihoods
        self.beta_history = result.thetas[1:]
        self.information_matrix: Dict[str, List[Any]] = {
            "iteration": list(range(self.n_iter_)),
            "information": result.informations,
        }
        self.log_likelihood_ = result.log_likelihoods[-1]
        self.null_log_likelihood_ = result.log_likelihoods[0]
        self._fit_data = (design, y_idx)
        self.compute_statistics()
        return self

    def compute_statistics(self) -> None:
        """Compute standard errors and Wald statistics at the final estimates."""
        X, y_idx = self._fit_data
        info = _information(X, y_idx, self.beta, self.information)
        try:
            self.covariance_ = _inverse(info)
        except np.linalg.LinAlgError:
            warnings.warn(
                "The information matrix is singular; standard errors are not available.",
                stacklevel=3,
            )
            self.covariance_ = np.full_like(info, np.nan)
        self.standard_errors = np.sqrt(np.diag(self.covariance_))
        self.wald_statistic = self.beta / self.standard_errors
        self.p_values = 2 * norm.sf(np.abs(self.wald_statistic))
        margin = norm.ppf(1 - self.significance / 2) * self.standard_errors
        self.lower_bound = self.beta - margin
        self.upper_bound = self.beta + margin

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "beta"):
            raise NotFittedError("Call fit before using this estimator.")

    def predict_proba(self, X: MatrixLike) -> np.ndarray:
        """
        Predict the probability of each category, in the order of classes_.

        If the model was fitted on a DataFrame, the columns of a DataFrame X are
        matched by name.
        """
        self._check_is_fitted()
        if isinstance(X, pd.DataFrame) and self.feature_names is not None:
            names = [str(name) for name in X.columns]
            if names != self.feature_names:
                if sorted(names) != sorted(self.feature_names):
                    raise ValueError(
                        "X has different columns than the training data; expected "
                        f"{self.feature_names}, got {names}."
                    )
                X = X.iloc[:, [names.index(name) for name in self.feature_names]]
        design = np.asarray(check_array(X, dtype=np.float64), dtype=np.float64)
        if design.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has a different number of features than the training data."
            )
        eta = design @ self.coef_[0]
        columns = [
            np.exp(_category_terms(eta, self.cutoffs_, np.full(len(eta), k))[0])
            for k in range(len(self.classes_))
        ]
        return np.column_stack(columns)

    def predict(self, X: MatrixLike) -> np.ndarray:
        """Predict the most likely category."""
        proba = self.predict_proba(X)
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])

    def _feature_labels(self) -> List[str]:
        return self.feature_names or [f"Beta {i}" for i in range(self.n_features_in_)]

    def parallel_slopes_test(self) -> ParallelSlopesTest:
        """
        Wald test that each coefficient is the same at every cutoff.

        Fits a binary logistic regression of y > k at each cutoff and tests that
        the slopes are equal, using the joint sandwich covariance of those fits.
        It is Stata's suest followed by test, and a robust version of the Brant
        test. A small p-value is evidence against proportional odds. In large
        samples it picks up small differences, so look at the slopes as well.

        Returns:
            table: chi2, df and p_value for all features together and for each.
            slopes: The slope of each feature (rows) at each cutoff (columns).
                Column k is the fit of y above category k.
        """
        self._check_is_fitted()
        X, y_idx = self._fit_data
        n, p = X.shape
        n_cutoffs = len(self.cutoffs_)
        if n_cutoffs < 2:
            raise ValueError("The test needs at least three categories.")

        slopes, influences = [], []
        for k in range(n_cutoffs):
            above = (y_idx > k).astype(np.int64)
            fit = _fit_scoring(X, above, 2, "expected", self.epsilon, self.max_iter)
            if not fit.converged:
                raise ValueError(
                    f"The logistic regression for y > {self.classes_[k]} did not "
                    "converge, so the slopes cannot be compared."
                )
            bread = _inverse(_expected_information(X, fit.theta))
            slopes.append(fit.theta[:p])
            influences.append((_scores(X, above, fit.theta) @ bread)[:, :p])
        stacked = np.hstack(influences)
        covariance = n / (n - 1) * stacked.T @ stacked

        # Contrasts of cutoffs 2, ..., K - 1 with the first, feature by feature
        against_first = np.column_stack(
            (-np.ones(n_cutoffs - 1), np.eye(n_cutoffs - 1))
        )

        def wald(features: List[int]) -> Dict[str, float]:
            contrast = np.kron(against_first, np.eye(p)[features])
            difference = contrast @ np.concatenate(slopes)
            try:
                inverse = _inverse(contrast @ covariance @ contrast.T)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "Too few observations to compare the slopes."
                ) from error
            statistic = float(difference @ inverse @ difference)
            df = len(difference)
            return {"chi2": statistic, "df": df, "p_value": chi2.sf(statistic, df)}

        labels = self._feature_labels()
        rows = [wald(list(range(p)))] + [wald([j]) for j in range(p)]
        return ParallelSlopesTest(
            table=pd.DataFrame(rows, index=["All features", *labels]),
            slopes=pd.DataFrame(
                np.column_stack(slopes), index=labels, columns=self.classes_[:-1]
            ),
        )

    def summary(self) -> Dict[str, np.ndarray]:
        """Return estimates and Wald statistics: coefficients, then cutoffs."""
        self._check_is_fitted()
        return {
            "betas": self.beta,
            "standard_errors": self.standard_errors,
            "wald_statistic": self.wald_statistic,
            "p_values": self.p_values,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
        }

    def display_summary(self, style: str = "default") -> None:
        """Display the summary in a notebook or console."""
        summary = self.summary()
        table = Table(title="Fisher Scoring Ordinal Logistic Regression Summary")
        table.add_column("Parameter", justify="right", style=style, no_wrap=True)
        for heading in (
            "Estimate",
            "Std. Error",
            "Wald Statistic",
            "P-value",
            "Lower CI",
            "Upper CI",
        ):
            table.add_column(heading, style=style)
        names = self._feature_labels() + [
            f"cutoff {low} | {high}"
            for low, high in zip(self.classes_[:-1], self.classes_[1:])
        ]
        for i, name in enumerate(names):
            table.add_row(name, *(f"{values[i]:.4f}" for values in summary.values()))
        statistic = 2 * (self.log_likelihood_ - self.null_log_likelihood_)
        p_value = chi2.sf(statistic, self.n_features_in_)
        console = Console()
        console.print(
            Panel.fit(
                f"Total Fisher Scoring Iterations: {self.n_iter_}\n"
                f"Converged: {self.converged_}\n"
                f"Log Likelihood: {self.log_likelihood_:.4f}\n"
                f"LR chi2({self.n_features_in_}): {statistic:.4f}, p = {p_value:.4f}",
                title="Fisher Scoring Ordinal Logistic Regression Fit",
                safe_box=True,
            )
        )
        console.print(table)
