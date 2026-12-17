"""
fisher_scoring_logistic.py.

Logistic Regression
----------------------------------

Author: xRiskLab (deburky)
GitHub: https://github.com/xRiskLab)
License: MIT

Description:
This module contains the `LogisticRegression` class, which is a custom
implementation of logistic regression using the Fisher scoring algorithm. The
Fisher scoring algorithm is an iterative optimization algorithm that uses the
empirical or expected information matrix to update the model parameters. The class provides
methods for fitting the model, making predictions, and computing model statistics.

We provide two types of information matrices: 'expected' and 'empirical'. The 'expected'
information matrix is computed using the Hessian matrix, while the 'empirical' information
matrix is computed using the outer product of the score vectors (variance of the score).

If `use_bias` is set to True, the model will include a bias term in the logistic regression
equation. If `use_bias` is set to True, we add the bias term before the input features in
the design matrix. In the summary output, the bias term will be included as the first element.

References:

Erich L. Lehmann and George Casella. Theory of Point Estimation (2nd ed.). Springer, 1998.

Gareth James, Daniela Witten, Trevor Hastie, and Robert Tibshirani. An Introduction to Statistical
Learning: with Applications in Python. Springer, 2023.

Trevor Hastie, Robert Tibshirani, and Jerome Friedman. The Elements of Statistical Learning:
Data Mining, Inference, and Prediction (2nd ed.). Springer, 2009.

Yudi Pawitan. In All Likelihood: Statistical Modelling and Inference Using Likelihood. Oxford University
Press, 2001.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.special import xlogy
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score

from ._typing import MatrixLike, VectorLike


class LogisticRegression(ClassifierMixin, BaseEstimator):
    """
    Fisher Scoring Logistic Regression class.

    ``fit`` accepts a known ``offset`` on the log-odds scale. A model fitted
    with an offset needs one for prediction too. Standard errors treat the
    offset as known. If it is the fitted log odds of an earlier regression on
    the same outcomes whose terms the new model keeps, they are too large.
    """

    _has_offset: bool = False

    def __init__(
        self,
        epsilon: float = 1e-10,
        max_iter: int = 100,
        information: str = "expected",
        use_bias: bool = True,
        significance: float = 0.05,
        verbose: bool = False,
    ) -> None:
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.information = information
        self.use_bias = use_bias
        self.significance = significance
        self.bias: Optional[float] = None
        self.beta: Optional[np.ndarray] = None
        self.information_matrix: Dict[str, List[Union[int, np.ndarray]]] = {
            "iteration": [],
            "information": [],
        }
        self.loss_history: List[float] = []
        self.beta_history: List[np.ndarray] = []
        self.standard_errors: Optional[np.ndarray] = None
        self.wald_statistic: Optional[np.ndarray] = None
        self.p_values: Optional[np.ndarray] = None
        self.lower_bound: Optional[np.ndarray] = None
        self.upper_bound: Optional[np.ndarray] = None
        self.n_iter_: int = 0
        self.is_fitted_: bool = False
        self.verbose = verbose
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
        p = np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))
        return np.asarray(np.clip(p, 1e-10, 1 - 1e-10))

    @staticmethod
    def compute_loss(y: np.ndarray, p: np.ndarray) -> float:
        """
        Compute the log-likelihood loss for logistic regression.
        """
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return float(np.sum(xlogy(y, p) + xlogy(1 - y, 1 - p)))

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
            import warnings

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

    @staticmethod
    def _check_offset(offset: Optional[VectorLike], n: int) -> np.ndarray:
        """Return the offset as a finite vector of length n (zeros if None)."""
        if offset is None:
            return np.zeros(n)
        values = np.asarray(offset, dtype=np.float64)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.shape != (n,):
            raise ValueError(f"offset must have length {n}.")
        if not np.isfinite(values).all():
            raise ValueError("offset must be finite.")
        return values

    def _prediction_offset(self, offset: Optional[VectorLike], n: int) -> np.ndarray:
        if offset is None and self._has_offset:
            raise ValueError("The model was fitted with an offset; pass offset.")
        return self._check_offset(offset, n)

    def fit(
        self,
        X: MatrixLike,
        y: VectorLike,
        offset: Optional[VectorLike] = None,
    ) -> LogisticRegression:
        """
        Fit the logistic regression model using Fisher scoring.

        ``offset`` is added to the linear predictor with coefficient one.
        """
        self.is_fitted_ = False
        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None

        X = np.array(X)
        y = np.array(y).reshape(-1)
        off = self._check_offset(offset, X.shape[0])
        self._has_offset = offset is not None

        # Reset fitted state so that refitting does not accumulate history
        self.information_matrix = {"iteration": [], "information": []}
        self.loss_history = []
        self.beta_history = []

        self.classes_ = np.unique(y)

        # Initialize bias term if use_bias is True
        if self.use_bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        # Initialize weights (beta) to zero
        self.beta = np.zeros(X.shape[1])

        for iteration in range(self.max_iter):
            p = self.logistic_function(X @ self.beta + off)
            score_vector = (y - p)[:, np.newaxis] * X
            score = np.sum(score_vector, axis=0)

            if self.information == "expected":
                # Expected Fisher Information matrix
                W_diag = (p * (1 - p)).ravel()
                information_matrix = (X.T * W_diag) @ X
            elif self.information == "empirical":
                # Empirical Fisher Information matrix
                score_vector = (y - p).reshape(X.shape[0], 1, 1)
                X_vector = X.reshape(X.shape[0], 1, -1)
                information_matrix = np.sum(
                    X_vector.transpose(0, 2, 1)
                    @ score_vector
                    @ score_vector.transpose(0, 2, 1)
                    @ X_vector,
                    axis=0,
                )
            else:
                raise ValueError(
                    f"Unknown Fisher Information type: {self.information}. Use 'expected' or 'empirical'."
                )

            # Detect quasi-complete separation: when most W_ii = p(1-p) ≈ 0,
            # predictions are near 0 or 1, meaning the MLE may not exist.
            if self.information == "expected":
                near_zero_frac = float(np.mean(W_diag < 1e-6))
                if near_zero_frac > 0.9:
                    import warnings

                    warnings.warn(
                        f"Possible complete or quasi-complete separation detected: "
                        f"{near_zero_frac:.0%} of observations have p*(1-p) < 1e-6 "
                        f"at iteration {iteration + 1}. "
                        f"The MLE may not exist and coefficients may diverge.",
                        stacklevel=2,
                    )

            self.information_matrix["iteration"].append(iteration)
            self.information_matrix["information"].append(information_matrix)

            loss = self.compute_loss(y, p)
            log_loss = -loss / X.shape[0]

            self.loss_history.append(loss)

            if self.verbose:
                loss = self.compute_loss(y, p) / X.shape[0]
                if iteration == 0:
                    print("Starting Fisher Scoring Iterations...")
                print(f"Iteration: {iteration + 1}, Log Loss: {log_loss:.4f}")

            self.n_iter_ = iteration + 1

            # Update beta using the Fisher scoring algorithm
            beta_new = self.beta + self.invert_matrix(information_matrix) @ score

            # Check for convergence
            if np.linalg.norm(beta_new - self.beta) < self.epsilon:
                if self.verbose:
                    print(f"Convergence reached after {iteration + 1} iterations.")
                self.beta = beta_new
                break

            self.beta = beta_new
            self.beta_history.append(self.beta.copy())
            if iteration == self.max_iter - 1:
                print("Maximum iterations reached without convergence.")

        self.compute_statistics()
        self.is_fitted_ = True
        return self

    def compute_statistics(self) -> None:
        """Compute the standard errors, Wald statistic, p-values, and confidence intervals."""
        info = self.information_matrix["information"][-1]
        assert isinstance(info, np.ndarray)
        information_matrix = info  # Information at the MLE

        information_matrix_inv = self.invert_matrix(information_matrix)

        self.standard_errors = np.sqrt(np.diagonal(information_matrix_inv))

        # Handle division by zero
        if self.standard_errors.any() == 0:
            # Raise warning
            print("WARNING: Standard errors are zero. Setting to 1.")
        self.wald_statistic = self.beta / self.standard_errors
        self.p_values = 2 * (1 - norm.cdf(np.abs(self.wald_statistic)))

        critical_value = norm.ppf(1 - self.significance / 2)
        self.lower_bound = self.beta - critical_value * self.standard_errors
        self.upper_bound = self.beta + critical_value * self.standard_errors

    def predict_proba(
        self, X: MatrixLike, offset: Optional[VectorLike] = None
    ) -> np.ndarray:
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
        off = self._prediction_offset(offset, X.shape[0])
        proba_class_1 = self.logistic_function(X @ self.beta + off)
        proba_class_0 = 1 - proba_class_1
        return np.column_stack((proba_class_0, proba_class_1))

    def predict(self, X: MatrixLike, offset: Optional[VectorLike] = None) -> np.ndarray:
        """
        Predict the target labels for the input data X.
        """
        predicted_proba = self.predict_proba(X, offset)[:, 1]
        return (predicted_proba > 0.5).astype(int)

    def score(  # type: ignore[override]
        self,
        X: MatrixLike,
        y: VectorLike,
        sample_weight: Optional[VectorLike] = None,
        offset: Optional[VectorLike] = None,
    ) -> float:
        """Return the accuracy of the predicted labels."""
        return float(
            accuracy_score(y, self.predict(X, offset), sample_weight=sample_weight)
        )

    def predict_ci(
        self,
        X: MatrixLike,
        method: str = "logit",
        offset: Optional[VectorLike] = None,
    ) -> np.ndarray:
        """
        Compute confidence intervals for predicted probabilities or logits.

        Parameters:
            X (numpy.ndarray): Input data matrix.
            method (str): Confidence interval method, "logit" (default) or "proba".
            offset: Known log-odds term per row; required if the model was fitted with one.

        Returns:
            np.ndarray: Array with lower and upper confidence intervals for predictions.
        """
        X = np.asarray(X, dtype=np.float64)
        if self.use_bias:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        logit = X @ self.beta + self._prediction_offset(offset, X.shape[0])
        proba = self.logistic_function(logit)
        info = self.information_matrix["information"][-1]
        assert isinstance(info, np.ndarray)
        cov_matrix = self.invert_matrix(info)
        z_crit = norm.ppf(1 - self.significance / 2)  # Critical value for CI

        if method == "logit":
            # Gradient for linear logit confidence intervals
            std_errors = np.array(
                [np.sqrt(np.dot(np.dot(g, cov_matrix), g)) for g in X]
            )
            lower_proba = self.logistic_function(logit - z_crit * std_errors)
            upper_proba = self.logistic_function(logit + z_crit * std_errors)
        elif method == "proba":  # Probability confidence intervals
            gradients = (proba * (1 - proba))[:, None] * X  # Element-wise gradient
            std_errors = np.sqrt(np.sum(gradients @ cov_matrix * gradients, axis=1))
            lower_proba = np.clip(proba - z_crit * std_errors, 0, 1)
            upper_proba = np.clip(proba + z_crit * std_errors, 0, 1)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'logit' or 'proba'.")

        return np.vstack((lower_proba, upper_proba)).T

    def get_params(self, deep: bool = True) -> Dict[str, Union[float, int, str, bool]]:
        return {
            "epsilon": self.epsilon,
            "max_iter": self.max_iter,
            "information": self.information,
            "significance": self.significance,
            "use_bias": self.use_bias,
        }

    def set_params(self, **params: Union[float, int, str, bool]) -> LogisticRegression:
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def summary(self) -> Dict[str, np.ndarray]:
        """Get a summary of the model parameters, standard errors, p-values, and confidence intervals."""
        assert self.beta is not None, "Model has not been fitted yet."
        assert self.standard_errors is not None, "Model has not been fitted yet."
        assert self.wald_statistic is not None, "Model has not been fitted yet."
        assert self.p_values is not None, "Model has not been fitted yet."
        assert self.lower_bound is not None, "Model has not been fitted yet."
        assert self.upper_bound is not None, "Model has not been fitted yet."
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
        table = Table(title="Fisher Scoring Logistic Regression Summary")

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
        Log Likelihood: [{style}]{self.loss_history[-1]:.4f}[/{style}]
        Beta 0 = intercept (bias): [{style}]{self.use_bias}[/{style}]
        """

        console.print(
            Panel.fit(
                summary_stats,
                title="Fisher Scoring Logistic Regression Fit",
                safe_box=True,
            )
        )
        console.print(table)
