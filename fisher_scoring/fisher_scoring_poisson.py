"""
fisher_scoring_poisson.py.

Fisher Scoring Poisson Regression
----------------------------------

Author: xRiskLab (deburky)
GitHub: https://github.com/xRiskLab)
License: MIT

This module implements Poisson and Negative Binomial regression using the Fisher scoring method.
The implementation details are from J. Hilbe. Modeling Count Data. Cambridge University Press, 2014.
"""

from __future__ import annotations
from typing import Callable, Dict, List, Optional, Union

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.stats import norm

from ._typing import MatrixLike, VectorLike


def _starting_weights(
    X: np.ndarray, y: np.ndarray, offset: np.ndarray, alpha: float = 0.0
) -> np.ndarray:
    """
    Starting coefficients: the usual GLM start, a weighted least-squares fit of
    log(mu) - offset with mu halfway between each count and the mean count.

    From zero, a fit to large counts first overshoots and then comes back by about
    one unit of the linear predictor per iteration.
    """
    mu = np.maximum((y + y.mean()) / 2, 0.1)
    root_weight = np.sqrt(mu / (1 + alpha * mu))
    target = np.log(mu) - offset
    return np.asarray(
        np.linalg.lstsq(
            X * root_weight[:, np.newaxis], target * root_weight, rcond=None
        )[0]
    )


def _damped_update(
    log_likelihood: Callable[[np.ndarray], float],
    weights: np.ndarray,
    step: np.ndarray,
    max_halvings: int = 40,
    current: Optional[float] = None,
) -> np.ndarray:
    """
    Take the Fisher scoring step, halving it while it lowers the log-likelihood.

    A full step can overshoot, and exp(eta) then overflows or the iterations
    oscillate. The tolerance keeps rounding error from rejecting the last steps.
    """
    if current is None:
        current = log_likelihood(weights)
    target = current - 1e-10 * (1 + abs(current))
    for _ in range(max_halvings):
        if log_likelihood(weights + step) >= target:
            break
        step = step / 2
    return np.asarray(weights + step)


def _empirical_information(X: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """
    Empirical Fisher information sum_i (r_i x_i)(r_i x_i)' in O(N * p) memory.

    Scaling X by residuals before the Gram product avoids squaring large
    residuals (e.g. exp(eta) for eta in (355, 500]) into inf and producing
    0.0 * inf = NaN on zero feature entries, while releasing the temporary
    score matrix upon return.
    """
    scores = residuals[:, np.newaxis] * X
    return np.asarray(scores.T @ scores)


class PoissonRegression:
    """Poisson regression using Fisher scoring method."""

    def __init__(
        self,
        max_iter: int = 100,
        epsilon: float = 1e-5,
        use_bias: bool = True,
        offset: Optional[np.ndarray] = None,
        significance: float = 0.05,
        information: str = "expected",
    ) -> None:
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.use_bias = use_bias
        self.weights: Optional[np.ndarray] = None
        self.offset = offset
        self.significance = significance
        self.information = information
        self.standard_errors: Optional[np.ndarray] = None
        self.wald_statistic: Optional[np.ndarray] = None
        self.p_values: Optional[np.ndarray] = None
        self.lower_bound: Optional[np.ndarray] = None
        self.upper_bound: Optional[np.ndarray] = None
        self.fitted_X: Optional[np.ndarray] = None
        self.feature_names: Optional[List[str]] = None
        self.information_matrix: Dict[str, List[Union[int, np.ndarray]]] = {
            "iteration": [],
            "information": [],
        }
        self.loss_history: List[float] = []
        self.offset_: Optional[np.ndarray] = None  # offset used in fit
        self.n_iter_: int = 0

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

    def fit(self, x: MatrixLike, y: VectorLike) -> PoissonRegression:
        """
        Fit the Poisson regression model using Fisher scoring.
        """
        # Extract feature names if x is a pandas DataFrame
        self.feature_names = x.columns.tolist() if hasattr(x, "columns") else None

        # Convert to numpy arrays
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # Add a column of ones to X for the intercept
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x
        offset = np.zeros(len(y)) if self.offset is None else np.asarray(self.offset)
        self.offset_ = offset

        # Reset fitted state so that refitting does not accumulate history
        self.information_matrix = {"iteration": [], "information": []}
        self.loss_history = []
        self.weights = _starting_weights(X, y, offset)

        # Store for statistics computation
        self.fitted_X = X

        def objective(weights: np.ndarray) -> float:
            """Poisson log-likelihood, omitting the constant -log(y!)."""
            eta = np.clip(X @ weights + offset, -500, 500)
            return float(np.sum(y * eta - np.exp(eta)))

        for iteration in range(self.max_iter):
            # Linear predictor
            eta = X @ self.weights + offset
            # Clip eta to prevent overflow in exp(eta)
            eta = np.clip(eta, -500, 500)
            mu = np.exp(eta)  # Mean prediction (inverse link)

            # Poisson score vector
            residuals = y - mu
            score = X.T @ residuals

            # Poisson information matrix
            if self.information == "expected":
                # Expected Fisher Information matrix
                information = (X.T * mu) @ X
            elif self.information == "empirical":
                # Empirical Fisher Information matrix
                information = _empirical_information(X, residuals)
            else:
                raise ValueError(
                    f"Unknown Fisher Information type: {self.information}. Use 'expected' or 'empirical'."
                )

            current_loss = float(np.sum(y * eta - mu))
            self.loss_history.append(current_loss)
            self.information_matrix["iteration"].append(iteration)
            self.information_matrix["information"].append(information)

            self.n_iter_ = iteration + 1

            # Update weights using Fisher scoring method
            step = self.invert_matrix(information) @ score
            beta_new = _damped_update(
                objective, self.weights, step, current=current_loss
            )

            # Check for convergence
            if np.linalg.norm(beta_new - self.weights) < self.epsilon:
                self.weights = beta_new
                print(f"Converged in {iteration + 1} iterations.")
                break

            self.weights = beta_new
        else:
            print("Did not converge within the maximum number of iterations.")

        # Compute statistics for summary output
        self.compute_statistics()
        return self

    def calculate_st_errors(self, x: MatrixLike) -> np.ndarray:
        """
        Calculate standard errors for the coefficients.
        """
        x = np.asarray(x, dtype=np.float64)
        # Add a column of ones to X for the intercept
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x
        eta = X @ self.weights + self.offset_
        mu = np.exp(eta)
        information = (X.T * mu) @ X
        return np.asarray(np.sqrt(np.diag(self.invert_matrix(information))))

    def predict(self, x: MatrixLike, offset: Optional[VectorLike] = None) -> np.ndarray:
        """
        Predict mean values for the Poisson model.

        Parameters:
        - x: Input features
        - offset: Optional offset for prediction. If None, uses the training offset
                 (expanded to match prediction data size if needed)
        """
        x = np.asarray(x, dtype=np.float64)
        # Predict mean values
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x

        if offset is None:
            # Use training offset, handling size mismatch
            if self.offset_ is None:
                offset = np.zeros(X.shape[0])

            elif len(self.offset_) == 1:
                offset = np.full(X.shape[0], self.offset_[0])
            elif len(self.offset_) == X.shape[0]:
                offset = self.offset_
            else:
                # Default to zeros if training offset size doesn't match
                offset = np.zeros(X.shape[0])
        eta = X @ self.weights + np.asarray(offset, dtype=np.float64)
        return np.asarray(np.exp(eta))  # Return mean predictions (inverse link)

    def compute_statistics(self) -> None:
        """Compute the standard errors, Wald statistic, p-values, and confidence intervals."""
        if self.fitted_X is None or self.weights is None:
            raise ValueError("Model must be fitted before computing statistics.")

        # Compute information matrix
        eta = self.fitted_X @ self.weights + self.offset_
        mu = np.exp(eta)
        information_matrix = (self.fitted_X.T * mu) @ self.fitted_X

        # Compute standard errors
        information_matrix_inv = self.invert_matrix(information_matrix)
        self.standard_errors = np.sqrt(np.diagonal(information_matrix_inv))

        # Compute Wald statistics and p-values
        if np.any(self.standard_errors == 0):
            print("WARNING: Some standard errors are zero.")

        self.wald_statistic = self.weights / self.standard_errors
        self.p_values = 2 * (1 - norm.cdf(np.abs(self.wald_statistic)))

        # Compute confidence intervals
        critical_value = norm.ppf(1 - self.significance / 2)
        self.lower_bound = self.weights - critical_value * self.standard_errors
        self.upper_bound = self.weights + critical_value * self.standard_errors

    def summary(self) -> Dict[str, np.ndarray]:
        """Get a summary of the model parameters, standard errors, p-values, and confidence intervals."""
        if self.standard_errors is None:
            self.compute_statistics()

        assert self.weights is not None, "Model must be fitted before calling summary."
        assert self.standard_errors is not None
        assert self.wald_statistic is not None
        assert self.p_values is not None
        assert self.lower_bound is not None
        assert self.upper_bound is not None

        return {
            "coefficients": self.weights,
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

        table = Table(title="Fisher Scoring Poisson Regression Summary")

        table.add_column("Parameter", justify="right", style=style, no_wrap=True)
        table.add_column("Estimate", style=style)
        table.add_column("Std. Error", style=style)
        table.add_column("Wald Statistic", style=style)
        table.add_column("P-value", style=style)
        table.add_column("Lower CI", style=style)
        table.add_column("Upper CI", style=style)

        # Parameter names
        if self.feature_names:
            param_names = (
                ["intercept (bias)"] + self.feature_names
                if self.use_bias
                else self.feature_names
            )
        else:
            param_names = [
                f"Beta {i}" for i in range(len(summary_dict["coefficients"]))
            ]

        for i, param in enumerate(param_names):
            table.add_row(
                f"{param}",
                f"{summary_dict['coefficients'][i]:.4f}",
                f"{summary_dict['standard_errors'][i]:.4f}",
                f"{summary_dict['wald_statistic'][i]:.4f}",
                f"{summary_dict['p_values'][i]:.4f}",
                f"{summary_dict['lower_bound'][i]:.4f}",
                f"{summary_dict['upper_bound'][i]:.4f}",
            )

        total_iterations = len(self.information_matrix["iteration"])

        # Build summary stats like LogisticRegression
        offset_line = ""
        if self.offset is not None and np.any(self.offset != 0):
            offset_line = f"\n        Offset: [{style}]Yes[/{style}]"

        summary_stats = f"""
        Total Fisher Scoring Iterations: [{style}]{total_iterations}[/{style}]
        Log Likelihood: [{style}]{self.loss_history[-1]:.4f}[/{style}]{offset_line}
        Beta 0 = intercept (bias): [{style}]{self.use_bias}[/{style}]
        """

        console.print(
            Panel.fit(
                summary_stats,
                title="Fisher Scoring Poisson Regression Fit",
                safe_box=True,
            )
        )
        console.print(table)


class NegativeBinomialRegression:
    """Fisher scoring method for Negative Binomial regression."""

    def __init__(
        self,
        max_iter: int = 100,
        epsilon: float = 1e-5,
        use_bias: bool = False,
        alpha: float = 1.0,
        phi: float = 1.0,
        offset: Optional[np.ndarray] = None,
        significance: float = 0.05,
        information: str = "expected",
    ) -> None:
        """
        Negative Binomial (NB2) regression with a fixed dispersion alpha,
        Var(Y) = mu + alpha * mu^2.

        Parameters:
        - max_iter: Maximum number of iterations for optimization.
        - epsilon: Convergence tolerance.
        - use_bias: Whether to include an intercept term.
        - alpha: Fixed dispersion parameter (overdispersion adjustment for Negative Binomial).
        - phi: Constant scale parameter.
        - offset: Offset term for the linear predictor.
        - significance: Significance level for confidence intervals.
        """
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.use_bias = use_bias
        self.weights: Optional[np.ndarray] = None
        self.alpha = alpha  # Fixed overdispersion parameter
        self.phi = phi  # Scale parameter
        self.offset = offset
        self.significance = significance
        self.information = information
        self.standard_errors: Optional[np.ndarray] = None
        self.wald_statistic: Optional[np.ndarray] = None
        self.p_values: Optional[np.ndarray] = None
        self.lower_bound: Optional[np.ndarray] = None
        self.upper_bound: Optional[np.ndarray] = None
        self.fitted_X: Optional[np.ndarray] = None
        self.feature_names: Optional[List[str]] = None
        self.information_matrix: Dict[str, List[Union[int, np.ndarray]]] = {
            "iteration": [],
            "information": [],
        }
        self.loss_history: List[float] = []
        self.offset_: Optional[np.ndarray] = None  # offset used in fit
        self.n_iter_: int = 0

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

    def fit(self, x: MatrixLike, y: VectorLike) -> NegativeBinomialRegression:
        """
        Fit the Negative Binomial regression model using Fisher scoring.
        """
        # Extract feature names if x is a pandas DataFrame
        self.feature_names = x.columns.tolist() if hasattr(x, "columns") else None

        # Convert to numpy arrays
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # Add intercept if necessary
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x
        offset = np.zeros(len(y)) if self.offset is None else np.asarray(self.offset)
        self.offset_ = offset

        # Reset fitted state so that refitting does not accumulate history
        self.information_matrix = {"iteration": [], "information": []}
        self.loss_history = []

        self.weights = _starting_weights(X, y, offset, self.alpha)

        # Store for statistics computation
        self.fitted_X = X

        def objective(weights: np.ndarray) -> float:
            """
            Negative Binomial log-likelihood, omitting the terms that do not depend
            on the coefficients. As alpha -> 0 it becomes the Poisson y * eta - mu.
            """
            eta = np.clip(X @ weights + offset, -500, 500)
            mu = np.exp(eta)
            log1p_amu = np.log1p(self.alpha * mu)
            penalty = log1p_amu / self.alpha if self.alpha > 0 else mu
            return float(np.sum(y * (eta - log1p_amu) - penalty))

        for iteration in range(self.max_iter):
            # Linear predictor
            eta = X @ self.weights + offset
            # Clip eta to prevent overflow in exp(eta)
            eta = np.clip(eta, -500, 500)
            mu = np.exp(eta)  # Mean prediction (inverse link)

            # Negative Binomial score vector. The log link is not canonical, so the
            # residual carries the weight mu / Var(Y) = 1 / (1 + alpha * mu).
            # Without it the root is the Poisson estimate.
            amu = self.alpha * mu
            denom = 1 + amu
            weighted_residuals = (y - mu) / denom
            score = X.T @ weighted_residuals

            # Negative Binomial information matrix
            if self.information == "expected":
                # Expected Fisher Information matrix
                # For NB: Var(Y) = μ + α*μ² = μ(1 + α*μ) and dμ/dη = μ, so the
                # weight is μ² / Var(Y) = μ / (1 + α*μ)
                information = (X.T * (mu / denom)) @ X
            elif self.information == "empirical":
                # Empirical Fisher Information matrix
                information = _empirical_information(X, weighted_residuals)
            else:
                raise ValueError(
                    f"Unknown Fisher Information type: {self.information}. Use 'expected' or 'empirical'."
                )

            log1p_amu = np.log1p(amu)
            penalty = log1p_amu / self.alpha if self.alpha > 0 else mu
            current_loss = float(np.sum(y * (eta - log1p_amu) - penalty))
            self.loss_history.append(current_loss)
            self.information_matrix["iteration"].append(iteration)
            self.information_matrix["information"].append(information)

            self.n_iter_ = iteration + 1

            # Update weights using Fisher scoring method
            step = self.invert_matrix(information) @ score
            beta_new = _damped_update(
                objective, self.weights, step, current=current_loss
            )

            # Check for convergence
            if np.linalg.norm(beta_new - self.weights) < self.epsilon:
                self.weights = beta_new
                print(f"Converged in {iteration + 1} iterations.")
                break

            self.weights = beta_new

        else:
            print("Did not converge within the maximum number of iterations.")

        # Compute statistics for summary output
        self.compute_statistics()
        return self

    def calculate_st_errors(self, x: MatrixLike) -> np.ndarray:
        """
        Calculate standard errors for the coefficients.
        """
        x = np.asarray(x, dtype=np.float64)
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x
        eta = X @ self.weights + self.offset_
        mu = np.exp(eta)
        variance = mu * (1 + self.alpha * mu)
        W_diag = 1 / (self.phi * variance * (1 / mu) ** 2)
        XtWX = (X.T * W_diag) @ X
        return np.asarray(np.sqrt(np.diag(self.invert_matrix(XtWX))))

    def predict(self, x: MatrixLike, offset: Optional[VectorLike] = None) -> np.ndarray:
        """
        Predict mean values for the Negative Binomial model.

        Parameters:
        - x: Input features
        - offset: Optional offset for prediction. If None, uses the training offset
                 (expanded to match prediction data size if needed)
        """
        x = np.asarray(x, dtype=np.float64)
        X = np.hstack([np.ones((x.shape[0], 1)), x]) if self.use_bias else x

        if offset is None:
            # Use training offset, handling size mismatch
            if self.offset_ is None:
                offset = np.zeros(X.shape[0])

            elif len(self.offset_) == 1:
                offset = np.full(X.shape[0], self.offset_[0])
            elif len(self.offset_) == X.shape[0]:
                offset = self.offset_
            else:
                # Default to zeros if training offset size doesn't match
                offset = np.zeros(X.shape[0])
        eta = X @ self.weights + np.asarray(offset, dtype=np.float64)
        return np.asarray(np.exp(eta))

    def compute_statistics(self) -> None:
        """Compute the standard errors, Wald statistic, p-values, and confidence intervals."""
        if self.fitted_X is None or self.weights is None:
            raise ValueError("Model must be fitted before computing statistics.")

        # Compute information matrix using negative binomial variance structure
        eta = self.fitted_X @ self.weights + self.offset_
        mu = np.exp(eta)
        variance = mu * (1 + self.alpha * mu)
        W_diag = 1 / (self.phi * variance * (1 / mu) ** 2)
        information_matrix = (self.fitted_X.T * W_diag) @ self.fitted_X

        # Compute standard errors
        information_matrix_inv = self.invert_matrix(information_matrix)
        self.standard_errors = np.sqrt(np.diagonal(information_matrix_inv))

        # Compute Wald statistics and p-values
        if np.any(self.standard_errors == 0):
            print("WARNING: Some standard errors are zero.")

        self.wald_statistic = self.weights / self.standard_errors
        self.p_values = 2 * (1 - norm.cdf(np.abs(self.wald_statistic)))

        # Compute confidence intervals
        critical_value = norm.ppf(1 - self.significance / 2)
        self.lower_bound = self.weights - critical_value * self.standard_errors
        self.upper_bound = self.weights + critical_value * self.standard_errors

    def summary(self) -> Dict[str, np.ndarray]:
        """Get a summary of the model parameters, standard errors, p-values, and confidence intervals."""
        if self.standard_errors is None:
            self.compute_statistics()

        assert self.weights is not None, "Model must be fitted before calling summary."
        assert self.standard_errors is not None
        assert self.wald_statistic is not None
        assert self.p_values is not None
        assert self.lower_bound is not None
        assert self.upper_bound is not None

        return {
            "coefficients": self.weights,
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

        table = Table(title="Fisher Scoring Negative Binomial Regression Summary")

        table.add_column("Parameter", justify="right", style=style, no_wrap=True)
        table.add_column("Estimate", style=style)
        table.add_column("Std. Error", style=style)
        table.add_column("Wald Statistic", style=style)
        table.add_column("P-value", style=style)
        table.add_column("Lower CI", style=style)
        table.add_column("Upper CI", style=style)

        # Parameter names
        if self.feature_names:
            param_names = (
                ["intercept (bias)"] + self.feature_names
                if self.use_bias
                else self.feature_names
            )
        else:
            param_names = [
                f"Beta {i}" for i in range(len(summary_dict["coefficients"]))
            ]

        for i, param in enumerate(param_names):
            table.add_row(
                f"{param}",
                f"{summary_dict['coefficients'][i]:.4f}",
                f"{summary_dict['standard_errors'][i]:.4f}",
                f"{summary_dict['wald_statistic'][i]:.4f}",
                f"{summary_dict['p_values'][i]:.4f}",
                f"{summary_dict['lower_bound'][i]:.4f}",
                f"{summary_dict['upper_bound'][i]:.4f}",
            )

        total_iterations = len(self.information_matrix["iteration"])

        # Build summary stats like LogisticRegression
        offset_line = ""
        if self.offset is not None and np.any(self.offset != 0):
            offset_line = f"\n        Offset: [{style}]Yes[/{style}]"

        summary_stats = f"""
        Total Fisher Scoring Iterations: [{style}]{total_iterations}[/{style}]
        Log Likelihood: [{style}]{self.loss_history[-1]:.4f}[/{style}]{offset_line}
        Beta 0 = intercept (bias): [{style}]{self.use_bias}[/{style}]
        """

        console.print(
            Panel.fit(
                summary_stats,
                title="Fisher Scoring Negative Binomial Regression Fit",
                safe_box=True,
            )
        )
        console.print(table)
