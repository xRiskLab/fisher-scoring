"""
fisher_scoring_focal.py.

Focal Loss Regression
------------------------------------

Author: xRiskLab (deburky)
GitHub: https://github.com/xRiskLab
License: MIT

Description:
This module provides a Python implementation of the Fisher Scoring algorithm
for logistic regression, incorporating focal loss to address challenges
in imbalanced classification problems. It is particularly suited for datasets
where the positive class is rare and traditional logistic regression may underperform.

Key Features:
- Maximizes the focal objective itself, including the derivative of the focal weight.
- Focal loss integration to prioritize hard-to-classify examples.
- Designed for research and experimental use (not production-ready).

Usage:
This implementation is experimental and should be used with caution.
Extensive testing and validation are recommended for specific applications.

Method:
With pt the predicted probability of the observed class, the fit maximizes

    sum_i (1 - pt_i)^gamma log(pt_i),

which is the log-likelihood of logistic regression when gamma = 0. Steps use the
negative Hessian, with step halving; where it is not positive definite (the objective
is not concave for gamma > 0) they use an outer product of scores instead.

For gamma > 0 the objective is not a log-likelihood, so the inverse information is not
the covariance of the estimates. Standard errors use the sandwich H^-1 S H^-1, with H
the negative Hessian and S the outer product of the per-observation scores. For the
same reason the coefficients are not log-odds ratios of P(y = 1): they are pulled
toward 0, and so are the fitted probabilities toward 0.5.

References:
- Tsung-Yi Lin et al. "Focal Loss for Dense Object Detection." ICCV 2017.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.special import expit, xlogy
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError

from ._typing import MatrixLike, VectorLike


class FocalLossRegression(ClassifierMixin, BaseEstimator):
    """
    Fisher Scoring Focal Loss Regression class.

    Parameters:
        gamma (float): Focusing parameter (>= 0); 0 gives logistic regression.
        epsilon (float): Convergence threshold on the norm of the step.
        max_iter (int): Maximum number of iterations.
        information (str): Outer product of scores used for a step where the negative
            Hessian is not positive definite: its expectation under the model
            ("expected") or its observed value ("empirical").
        significance (float): Significance level for confidence intervals.
        use_bias (bool): Whether to include an intercept term.
        verbose (bool): Whether to print iteration details.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        epsilon: float = 1e-10,
        max_iter: int = 100,
        information: str = "expected",
        significance: float = 0.05,
        use_bias: bool = True,
        verbose: bool = False,
    ) -> None:
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.information = information
        self.use_bias = use_bias
        self.significance = significance
        self.verbose = verbose
        self.beta: Optional[np.ndarray] = None
        self.bias: Optional[np.ndarray] = None
        self.loss_history: List[float] = []
        self.beta_history: List[np.ndarray] = []
        self.iteration_list: List[int] = []
        self.information_list: List[np.ndarray] = []
        self.information_matrix: Dict[str, Any] = {
            "iteration": self.iteration_list,
            "information": self.information_list,
        }
        self.standard_errors: Optional[np.ndarray] = None
        self.wald_statistic: Optional[np.ndarray] = None
        self.p_values: Optional[np.ndarray] = None
        self.lower_bound: Optional[np.ndarray] = None
        self.upper_bound: Optional[np.ndarray] = None
        self.covariance_: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.is_fitted_: bool = False
        self.feature_names: Optional[List[str]] = None
        self.score_vectors = pd.DataFrame()

    @staticmethod
    def logistic_function(z: np.ndarray) -> np.ndarray:
        """
        Compute the logistic function for the input array z.

        Uses a numerically stable formulation that avoids overflow
        in exp() for large positive or negative z values.
        """
        z = np.asarray(z, dtype=np.float64)
        return np.asarray(np.clip(expit(z), 1e-10, 1 - 1e-10))

    @staticmethod
    def safe_log(x: np.ndarray, minval: float = 1e-5) -> np.ndarray:
        """
        Compute the safe log to prevent log(0).
        """
        return np.asarray(np.log(np.clip(x, minval, 1 - minval)))

    @staticmethod
    def generate_focal_parameter(
        y: np.ndarray, p: np.ndarray, gamma: float
    ) -> np.ndarray:
        """
        Focal weight (1 - pt)^gamma, with pt the probability of the observed class.
        """
        pt = np.clip(np.where(y == 1, p, 1 - p), 1e-10, 1 - 1e-10)
        return np.asarray((1 - pt) ** gamma)

    @staticmethod
    def _score_factor(pt: np.ndarray, gamma: float) -> np.ndarray:
        """
        Derivative of (1 - pt)^gamma log(pt) in the log-odds of the observed class.
        """
        return np.asarray((1 - pt) ** gamma * (1 - pt - gamma * pt * np.log(pt)))

    def _score_and_curvature(
        self, y: np.ndarray, p: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Per-observation score weights and negative curvature of the focal objective.
        """
        g = self.gamma
        pt = np.clip(np.where(y == 1, p, 1 - p), 1e-10, 1 - 1e-10)
        sign = np.where(y == 1, 1.0, -1.0)
        one_minus_pt = 1 - pt
        focal_weight = one_minus_pt**g
        log_pt = np.log(pt)
        score_weights = sign * focal_weight * (one_minus_pt - g * pt * log_pt)
        curvature = (
            pt
            * focal_weight
            * (one_minus_pt * (2 * g + 1 + g * log_pt) - g**2 * pt * log_pt)
        )
        return np.asarray(score_weights), np.asarray(curvature)

    def _derivatives(
        self, X: np.ndarray, y: np.ndarray, p: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Per-observation scores and the negative Hessian of the focal objective.
        """
        score_weights, curvature = self._score_and_curvature(y, p)
        scores = score_weights[:, np.newaxis] * X
        return np.asarray(scores), np.asarray((X.T * curvature) @ X)

    def _step_matrix(
        self,
        X: np.ndarray,
        p: np.ndarray,
        score_weights: np.ndarray,
        hessian: np.ndarray,
    ) -> np.ndarray:
        """
        Negative Hessian if positive definite, else an outer product of scores.
        """
        if np.linalg.eigvalsh(hessian)[0] > 1e-9 * np.trace(hessian) / len(hessian):
            return hessian
        if self.information == "empirical":
            return np.asarray((X.T * (score_weights * score_weights)) @ X)
        expected = (
            p * self._score_factor(p, self.gamma) ** 2
            + (1 - p) * self._score_factor(1 - p, self.gamma) ** 2
        )
        return np.asarray((X.T * expected) @ X)

    def compute_loss(self, y: np.ndarray, p: np.ndarray) -> float:
        """
        Compute the focal objective sum (1 - pt)^gamma log(pt) (higher is better).
        """
        pt = np.where(y == 1, p, 1 - p)
        pt = np.clip(pt, 1e-10, 1 - 1e-10)
        focal_weight = (1 - pt) ** self.gamma
        return float(np.sum((xlogy(y, p) + xlogy(1 - y, 1 - p)) * focal_weight))

    @staticmethod
    def invert_matrix(matrix: np.ndarray, cond_threshold: float = 1e12) -> np.ndarray:
        """
        Invert a matrix, falling back to the pseudo-inverse
        if the matrix is singular or near-singular.

        Uses the condition number to detect near-singularity,
        since np.linalg.inv silently returns garbage for
        ill-conditioned matrices without raising an error.
        """
        if not np.all(np.isfinite(matrix)):
            cond = np.inf
        else:
            cond = np.linalg.cond(matrix)
        if cond > cond_threshold:
            warnings.warn(
                f"Near-singular information matrix (condition number: {cond:.2e}). "
                "Using pseudo-inverse. Results may be unreliable due to "
                "multicollinearity or quasi-complete separation.",
                stacklevel=2,
            )
            try:
                return np.linalg.pinv(matrix)
            except np.linalg.LinAlgError:
                return np.zeros_like(matrix)
        try:
            return np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(matrix)

    def fit(self, X: MatrixLike, y: VectorLike) -> FocalLossRegression:
        """
        Fit the focal logistic regression model.
        """
        if self.information not in ("expected", "empirical"):
            raise ValueError(
                f"Unknown Fisher Information type: {self.information}. Use 'expected' or 'empirical'."
            )
        if self.gamma < 0:
            raise ValueError("gamma must be non-negative.")

        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)

        # Initialize bias term if use_bias is True
        if self.use_bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        # Reset fitted state so that refitting does not accumulate history
        self.beta = np.zeros(X.shape[1])
        self.loss_history = []
        self.beta_history = []
        self.iteration_list = []
        self.information_list = []
        self.information_matrix = {
            "iteration": self.iteration_list,
            "information": self.information_list,
        }

        p = self.logistic_function(X @ self.beta)
        loss = self.compute_loss(y, p)

        for iteration in range(self.max_iter):
            score_weights, curvature = self._score_and_curvature(y, p)
            hessian = np.asarray((X.T * curvature) @ X)
            step_matrix = self._step_matrix(X, p, score_weights, hessian)

            self.iteration_list.append(iteration)
            self.information_list.append(step_matrix)
            self.loss_history.append(loss)
            self.n_iter_ = iteration + 1

            if self.verbose:
                if iteration == 0:
                    print("Starting Fisher Scoring Iterations...")
                print(
                    f"Iteration: {iteration + 1}, Focal Loss: {-loss / X.shape[0]:.4f}"
                )

            # Take the step, halving it while it lowers the objective
            step = self.invert_matrix(step_matrix) @ (X.T @ score_weights)
            target = loss - 1e-10 * (1 + abs(loss))
            for _ in range(40):
                p = self.logistic_function(X @ (self.beta + step))
                loss = self.compute_loss(y, p)
                if loss >= target:
                    break
                step = step / 2
            self.beta = self.beta + step
            self.beta_history.append(self.beta.copy())

            # Check for convergence
            if np.linalg.norm(step) < self.epsilon:
                if self.verbose:
                    print(f"Convergence reached after {iteration + 1} iterations.")
                break
        else:
            print("Maximum iterations reached without convergence.")

        # Sandwich covariance at the returned coefficients
        score_weights, curvature = self._score_and_curvature(y, p)
        hessian = np.asarray((X.T * curvature) @ X)
        bread = self.invert_matrix(hessian)
        meat = (X.T * (score_weights * score_weights)) @ X
        self.covariance_ = np.asarray(bread @ meat @ bread)

        self.compute_statistics()
        self.is_fitted_ = True
        return self

    def compute_statistics(self) -> None:
        """
        Compute the standard errors, Wald statistic, p-values, and confidence intervals.
        """
        assert self.covariance_ is not None
        self.standard_errors = np.sqrt(np.diagonal(self.covariance_))

        # Handle division by zero
        if self.standard_errors.any() == 0:
            # Raise warning
            print("WARNING: Standard errors are zero. Setting to 1.")
        self.wald_statistic = self.beta / self.standard_errors
        self.p_values = 2 * (1 - norm.cdf(np.abs(self.wald_statistic)))

        critical_value = norm.ppf(1 - self.significance / 2)
        self.lower_bound = self.beta - critical_value * self.standard_errors
        self.upper_bound = self.beta + critical_value * self.standard_errors

    def predict_proba(self, X: MatrixLike) -> np.ndarray:
        """
        Predict the class probabilities for the input data X.
        """
        if not self.is_fitted_:
            raise NotFittedError(
                "This Classifier instance is not fitted yet. "
                "Call 'fit' with appropriate arguments "
                "before using this estimator."
            )
        X = np.array(X)
        if self.use_bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])
        proba_class_1 = self.logistic_function(X @ self.beta)
        return np.column_stack([1 - proba_class_1, proba_class_1])

    def predict(self, X: MatrixLike) -> np.ndarray:
        """
        Predict the target labels for the input data X.
        """
        probas = self.predict_proba(X)
        return (probas[:, 1] > 0.5).astype(int)

    def predict_ci(self, X: MatrixLike, method: str = "logit") -> np.ndarray:
        """
        Compute confidence intervals for predicted probabilities or logits.

        Parameters:
            X (numpy.ndarray): Input data matrix.
            method (str): Confidence interval method, "logit" (default) or "proba".

        Returns:
            np.ndarray: Array with lower and upper confidence intervals for predictions.
        """
        if method not in ("logit", "proba"):
            raise ValueError(f"Unknown method: {method}. Use 'logit' or 'proba'.")

        X = np.asarray(X, dtype=np.float64)
        if self.use_bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        logit = X @ self.beta
        cov_matrix = self.covariance_
        assert cov_matrix is not None
        z_crit = norm.ppf(1 - self.significance / 2)  # Critical value for CI

        var_logit = np.einsum("ij,ij->i", X @ cov_matrix, X)
        std_errors = np.sqrt(np.maximum(var_logit, 0.0))

        if method == "logit":
            # Gradient for linear logit confidence intervals
            lower_proba = self.logistic_function(logit - z_crit * std_errors)
            upper_proba = self.logistic_function(logit + z_crit * std_errors)
        else:  # Probability confidence intervals
            proba = self.logistic_function(logit)
            proba_se = proba * (1 - proba) * std_errors
            lower_proba = np.clip(proba - z_crit * proba_se, 0, 1)
            upper_proba = np.clip(proba + z_crit * proba_se, 0, 1)

        return np.vstack((lower_proba, upper_proba)).T

    def get_params(self, deep: bool = True) -> Dict[str, Union[float, int, str, bool]]:
        return {
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "max_iter": self.max_iter,
            "information": self.information,
            "use_bias": self.use_bias,
            "verbose": self.verbose,
        }

    def set_params(self, **params: Union[float, int, str, bool]) -> FocalLossRegression:
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def summary(self) -> Dict[str, np.ndarray]:
        assert self.beta is not None, "Model is not fitted yet."
        assert self.standard_errors is not None, "Model is not fitted yet."
        assert self.wald_statistic is not None, "Model is not fitted yet."
        assert self.p_values is not None, "Model is not fitted yet."
        assert self.lower_bound is not None, "Model is not fitted yet."
        assert self.upper_bound is not None, "Model is not fitted yet."
        return {
            "betas": self.beta,
            "standard_errors": self.standard_errors,
            "wald_statistic": self.wald_statistic,
            "p_values": self.p_values,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
        }

    def display_summary(self, style: str = "default") -> None:
        """
        Display a summary for IPython notebooks or console output.
        Args:
            style (str): The style for the summary output.
        """
        console = Console()
        summary_dict = self.summary()

        total_iterations = len(self.information_matrix["iteration"])
        table = Table(title="Fisher Scoring Focal Loss Logistic Regression Summary")

        table.add_column(
            "Parameter",
            justify="right",
            style=style,
            no_wrap=True,
        )
        table.add_column("Estimate", style=style)
        table.add_column("Std. Error", style=style)
        table.add_column("Wald Statistic", style=style)
        table.add_column("P-value", style=style)
        table.add_column("Lower CI", style=style)
        table.add_column("Upper CI", style=style)

        if self.feature_names:
            param_names = (
                ["intercept (bias)"] + self.feature_names
                if self.use_bias
                else self.feature_names
            )
        else:
            param_names = [f"Beta {i}" for i in range(len(summary_dict["betas"]))]
        for i, param in enumerate(param_names):
            table.add_row(
                f"{param}",
                f"{summary_dict['betas'][i]:.4f}",
                f"{summary_dict['standard_errors'][i]:.4f}",
                f"{summary_dict['wald_statistic'][i]:.4f}",
                f"{summary_dict['p_values'][i]:.4f}",
                f"{summary_dict['lower_bound'][i]:.4f}",
                f"{summary_dict['upper_bound'][i]:.4f}",
            )

        summary_stats = f"""
        Total Fisher Scoring Iterations: [{style}]{total_iterations}[/{style}]
        Focal Log Likelihood: [{style}]{self.loss_history[-1]:.4f}[/{style}]
        Beta 0 = intercept (bias): [{style}]{self.use_bias}[/{style}]
        """

        console.print(
            Panel.fit(
                summary_stats,
                title="Fisher Scoring Focal Logistic Regression Fit",
                safe_box=True,
            )
        )
        console.print(table)
