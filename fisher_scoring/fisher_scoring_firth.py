"""Firth bias-reduced binary logistic regression with Fisher scoring."""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.utils.validation import check_array, check_X_y

from ._typing import MatrixLike, VectorLike
from .fisher_scoring_logistic import LogisticRegression


class FirthLogisticRegression(LogisticRegression):
    """Fit binary logistic regression with the Jeffreys-information penalty.

    Uses the same parameters and summary API as LogisticRegression.
    ``information`` selects the scoring matrix only: the penalty and adjusted
    score always use expected information. Empirical scoring falls back to
    expected scoring for ill-conditioned matrices or stalled line searches. Inference uses inverse
    expected information at the final estimates (approximate Wald inference,
    not profile-likelihood or sandwich inference).

    Targets must be 0/1; a single observed outcome is allowed. The design,
    including the optional intercept, must have full column rank.

    ``fit`` accepts a known ``offset`` on the log-odds scale. A model fitted
    with an offset needs one for prediction too. Standard errors treat the
    offset as known. If it is the fitted log odds of an earlier regression on
    the same outcomes whose terms the new model keeps, they are too large.

    ``loss_history`` contains ordinary log likelihoods;
    ``penalized_loss_history_`` contains penalized log likelihoods.
    """

    @staticmethod
    def logistic_function(z: np.ndarray) -> np.ndarray:
        """Return probabilities without overflow or artificial clipping."""
        return np.asarray(expit(z))

    def get_params(self, deep: bool = True) -> Dict[str, Union[float, int, str, bool]]:
        """Return all constructor parameters, including verbose."""
        return BaseEstimator.get_params(self, deep=deep)

    def set_params(
        self, **params: Union[float, int, str, bool]
    ) -> FirthLogisticRegression:
        """Set constructor parameters using scikit-learn validation."""
        BaseEstimator.set_params(self, **params)
        return self

    @staticmethod
    def _state_with_factor(
        X: np.ndarray,
        y: np.ndarray,
        beta: np.ndarray,
        offset: Union[float, np.ndarray] = 0.0,
        min_objective: Optional[float] = None,
    ) -> tuple[
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
    ]:
        """Evaluate objective, expected information, adjusted score and inverse Cholesky."""
        eta = X @ beta + offset
        p = expit(eta)
        weights = p * expit(-eta)
        information = (X.T * weights) @ X
        log_likelihood = float(-np.sum(np.logaddexp(0, (1 - 2 * y) * eta)))
        try:
            chol = np.linalg.cholesky(information)
            objective = log_likelihood + float(np.log(np.diag(chol)).sum())
            if min_objective is not None and (
                not np.isfinite(objective) or objective < min_objective
            ):
                return (
                    objective,
                    log_likelihood,
                    p,
                    information,
                    np.full(X.shape[1], np.nan),
                    None,
                )
            chol_inv = np.linalg.inv(chol)
        except np.linalg.LinAlgError:
            return (
                -np.inf,
                log_likelihood,
                p,
                information,
                np.full(X.shape[1], np.nan),
                None,
            )
        weighted_design = X * np.sqrt(weights)[:, None]
        projected = weighted_design @ np.ascontiguousarray(chol_inv.T)
        leverage = np.einsum("ij,ij->i", projected, projected)
        score = X.T @ (y - p + leverage * (0.5 - p))
        return objective, log_likelihood, p, information, score, chol_inv

    @staticmethod
    def _state(
        X: np.ndarray,
        y: np.ndarray,
        beta: np.ndarray,
        offset: Union[float, np.ndarray] = 0.0,
    ) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the objective, expected information and adjusted score."""
        objective, log_likelihood, p, information, score, _ = (
            FirthLogisticRegression._state_with_factor(X, y, beta, offset)
        )
        return objective, log_likelihood, p, information, score

    def fit(
        self, X: MatrixLike, y: VectorLike, offset: Optional[VectorLike] = None
    ) -> FirthLogisticRegression:
        """Fit with adjusted-score updates and penalized-likelihood step halving.

        ``offset`` is added to the linear predictor with coefficient one.
        """
        self.is_fitted_ = False
        if self.information not in ("expected", "empirical"):
            raise ValueError("information must be 'expected' or 'empirical'.")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        if not 0 < self.significance < 1:
            raise ValueError("significance must lie between 0 and 1.")
        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
        X, y = check_X_y(X, y, dtype=np.float64)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Firth logistic regression requires binary 0/1 targets.")
        off = self._check_offset(offset, len(X))
        self._has_offset = offset is not None
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.array([0, 1])
        if self.use_bias:
            X = np.column_stack((np.ones(len(X)), X))
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError("The design matrix must have full column rank.")
        self.beta = np.zeros(X.shape[1])
        self.loss_history = []
        self.beta_history = []
        self.penalized_loss_history_: list[float] = []
        self.information_matrix = {"iteration": [], "information": []}
        self.converged_ = False
        self.n_iter_ = 0
        state = self._state_with_factor(X, y, self.beta, off)
        if not np.isfinite(state[0]) or state[5] is None:
            raise ValueError("Expected information is numerically singular.")
        self.penalized_loss_history_.append(state[0])
        expected_step = state[5].T @ (state[5] @ state[4])
        for iteration in range(self.max_iter):
            objective, _, p, expected, score, _ = state
            # Check the unhalved expected step, not a tiny line-search step.
            expected_step_norm = float(np.linalg.norm(expected_step))
            if expected_step_norm <= self.epsilon:
                self.converged_ = True
                break
            scoring = expected
            step = expected_step
            if self.information == "empirical":
                empirical = (X.T * (y - p) ** 2) @ X
                if np.linalg.cond(empirical) < 1e12:
                    scoring = empirical
                    step = np.linalg.solve(scoring, score)
            step = step.copy()
            accepted = False
            # Allow roundoff at a stationary point, but not substantive decreases.
            slack = 1e-14 * (1 + abs(objective))
            min_objective = objective - slack
            for halving in range(120):
                if halving == 60:
                    if scoring is expected:
                        break
                    scoring = expected
                    step = expected_step.copy()
                candidate = self.beta + step
                candidate_state = self._state_with_factor(
                    X, y, candidate, off, min_objective=min_objective
                )
                if (
                    np.isfinite(candidate_state[0])
                    and candidate_state[0] >= min_objective
                    and candidate_state[5] is not None
                ):
                    # Below objective precision, require progress in the score
                    # equation rather than accepting oscillating empirical steps.
                    cand_chol_inv = candidate_state[5]
                    candidate_step = cand_chol_inv.T @ (
                        cand_chol_inv @ candidate_state[4]
                    )
                    if (
                        candidate_state[0] > objective + slack
                        or float(np.linalg.norm(candidate_step)) < expected_step_norm
                    ):
                        accepted = True
                        break
                step *= 0.5
            if not accepted:
                break
            self.information_matrix["iteration"].append(iteration)
            self.information_matrix["information"].append(scoring.copy())
            self.beta = candidate
            state = candidate_state
            expected_step = candidate_step
            self.n_iter_ += 1
            self.beta_history.append(self.beta.copy())
            self.loss_history.append(state[1])
            self.penalized_loss_history_.append(state[0])
            if self.verbose:
                print(
                    f"Iteration: {self.n_iter_}, Penalized Log Likelihood: {state[0]:.8f}"
                )
        self.converged_ = self.converged_ or bool(
            np.linalg.norm(expected_step) <= self.epsilon
        )
        if not self.converged_:
            warnings.warn(
                "Firth scoring did not converge; increase max_iter or check feature scaling.",
                ConvergenceWarning,
                stacklevel=2,
            )
        if not self.loss_history:
            self.loss_history.append(state[1])
        self.expected_information_ = state[3]
        assert state[5] is not None
        self.covariance_ = state[5].T @ state[5]
        self.penalized_log_likelihood_ = state[0]
        self.log_likelihood_ = state[1]
        self.bias = float(self.beta[0]) if self.use_bias else 0.0
        self.intercept_ = np.array([self.bias])
        self.coef_ = self.beta[int(self.use_bias) :].reshape(1, -1)
        self.compute_statistics()
        self.is_fitted_ = True
        return self

    def compute_statistics(self) -> None:
        """Compute approximate Wald statistics from final expected information."""
        self.standard_errors = np.sqrt(np.diag(self.covariance_))
        self.wald_statistic = self.beta / self.standard_errors
        self.p_values = 2 * norm.sf(np.abs(self.wald_statistic))
        margin = norm.ppf(1 - self.significance / 2) * self.standard_errors
        self.lower_bound = self.beta - margin
        self.upper_bound = self.beta + margin

    def _prediction_design(self, X: MatrixLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("Call fit before predicting.")
        X = check_array(X, dtype=np.float64)
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has a different number of features than the training data."
            )
        return np.column_stack((np.ones(len(X)), X)) if self.use_bias else X

    def predict_proba(
        self, X: MatrixLike, offset: Optional[VectorLike] = None
    ) -> np.ndarray:
        """Predict probabilities for classes 0 and 1."""
        design = self._prediction_design(X)
        p = expit(design @ self.beta + self._prediction_offset(offset, len(design)))
        return np.column_stack((1 - p, p))

    def predict_ci(
        self,
        X: MatrixLike,
        method: str = "logit",
        offset: Optional[VectorLike] = None,
    ) -> np.ndarray:
        """Return approximate Wald probability intervals using expected information."""
        design = self._prediction_design(X)
        eta = design @ self.beta + self._prediction_offset(offset, len(design))
        se = np.sqrt(
            np.maximum(np.einsum("ij,ij->i", design @ self.covariance_, design), 0.0)
        )
        margin = norm.ppf(1 - self.significance / 2) * se
        if method == "logit":
            return np.column_stack((expit(eta - margin), expit(eta + margin)))
        if method == "proba":
            p = expit(eta)
            margin *= p * (1 - p)
            return np.asarray(np.clip(np.column_stack((p - margin, p + margin)), 0, 1))
        raise ValueError("method must be 'logit' or 'proba'.")

    def display_summary(self, style: str = "default") -> None:
        """Display coefficients and identify the penalty and inference convention."""
        print(
            "Firth bias-reduced logistic regression\n"
            f"Scoring: {self.information}; approximate Wald inference: expected information\n"
            f"Converged: {self.converged_}; "
            f"Penalized log likelihood: {self.penalized_log_likelihood_:.4f}"
        )
        super().display_summary(style=style)
