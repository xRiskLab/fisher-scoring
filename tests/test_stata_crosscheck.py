"""Checks against Stata reference fits (tests/data/stata_crosscheck.do)."""

import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone

from fisher_scoring import (
    DivergenceClassifier,
    FocalLossRegression,
    LogisticRegression,
    NegativeBinomialRegression,
    PoissonRegression,
    RobustLogisticRegression,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA = pd.read_csv(DATA_DIR / "stata_crosscheck.csv")
REFERENCE = pd.read_csv(DATA_DIR / "stata_crosscheck_reference.csv")
X = DATA[["x1", "x2"]]


def _reference(model):
    """Stata estimates and standard errors, intercept first."""
    table = REFERENCE[REFERENCE["model"] == model].set_index("term")
    table = table.loc[["_cons", "x1", "x2"]]
    return table["estimate"].to_numpy(), table["std_error"].to_numpy()


class TestStataCrosscheck(unittest.TestCase):
    """Estimates and standard errors agree with Stata."""

    def test_logistic(self):
        """Logistic regression matches logit."""
        model = LogisticRegression().fit(X, DATA["y_binary"])
        estimate, std_error = _reference("logit")
        np.testing.assert_allclose(model.beta, estimate, rtol=1e-8)
        np.testing.assert_allclose(model.standard_errors, std_error, rtol=1e-8)

    def test_negative_binomial(self):
        """The fit is the NB maximum likelihood estimate, not the Poisson one."""
        offset = DATA["offset"].to_numpy()
        estimate, std_error = _reference("negative_binomial")
        for information in ("expected", "empirical"):
            model = NegativeBinomialRegression(
                alpha=0.5,
                use_bias=True,
                offset=offset,
                epsilon=1e-10,
                max_iter=500,
                information=information,
            ).fit(X, DATA["y_count"])
            np.testing.assert_allclose(model.weights, estimate, rtol=1e-6)
            np.testing.assert_allclose(model.standard_errors, std_error, rtol=1e-6)
        poisson = PoissonRegression(offset=offset, epsilon=1e-10)
        poisson.fit(X, DATA["y_count"])
        self.assertGreater(np.abs(poisson.weights - estimate).max(), 1e-3)

    def test_negative_binomial_log_likelihood_increases(self):
        """loss_history is the NB log-likelihood, with the Poisson one as its limit."""
        model = NegativeBinomialRegression(alpha=0.5, use_bias=True, epsilon=1e-10)
        model.fit(X, DATA["y_count"])
        self.assertGreater(model.loss_history[-1], model.loss_history[0])
        poisson = PoissonRegression(epsilon=1e-10).fit(X, DATA["y_count"])
        limit = NegativeBinomialRegression(alpha=0.0, use_bias=True, epsilon=1e-10)
        limit.fit(X, DATA["y_count"])
        np.testing.assert_allclose(limit.weights, poisson.weights, rtol=1e-8)
        np.testing.assert_allclose(limit.loss_history, poisson.loss_history)

    def test_counts_converge_when_means_are_large(self):
        """The starting values and step halving keep the steps from overshooting."""
        rng = np.random.default_rng(0)
        Z = rng.normal(size=(500, 1))
        for mean in (20, 200, 2000):
            mu = mean * np.exp(0.3 * Z[:, 0])
            y = rng.poisson(mu * rng.gamma(2, 0.5, 500))
            nb = NegativeBinomialRegression(alpha=0.5, use_bias=True)
            for model in (PoissonRegression(), nb):
                with self.subTest(cls=type(model).__name__, mean=mean):
                    model.fit(Z, y)
                    self.assertLess(model.n_iter_, 25)
                    np.testing.assert_allclose(
                        model.weights, [np.log(mean), 0.3], atol=0.15
                    )
                    increases = np.diff(model.loss_history)
                    tolerance = 1e-9 * abs(model.loss_history[-1])
                    self.assertTrue(np.all(increases >= -tolerance))

    def test_robust(self):
        """Standard errors allow for the weights depending on the coefficients."""
        model = RobustLogisticRegression(
            epsilon_contamination=0.1, tol=1e-11, max_iter=500
        ).fit(X, DATA["y_contaminated"])
        estimate, std_error = _reference("contaminated")
        np.testing.assert_allclose(model.beta, estimate, rtol=1e-6)
        np.testing.assert_allclose(model.standard_errors, std_error, rtol=1e-6)

    def test_robust_without_contamination_is_logistic(self):
        """With no contamination the model reduces to logistic regression."""
        robust = RobustLogisticRegression(epsilon_contamination=0.0, tol=1e-10)
        robust.fit(X, DATA["y_binary"])
        logistic = LogisticRegression().fit(X, DATA["y_binary"])
        np.testing.assert_allclose(robust.beta, logistic.beta, rtol=1e-8)
        np.testing.assert_allclose(
            robust.standard_errors, logistic.standard_errors, rtol=1e-8
        )

    def test_robust_warns_when_information_is_not_positive_definite(self):
        """Away from a maximum the empirical information is used, with a warning."""
        x = np.linspace(-3, 3, 40)[:, np.newaxis]
        model = RobustLogisticRegression(epsilon_contamination=0.4)
        model.beta = np.array([0.0, 8.0])
        model._fit_data = (np.hstack([np.ones_like(x), x]), (x[:, 0] < 0).astype(int))
        with self.assertWarnsRegex(UserWarning, "not positive definite"):
            model.compute_statistics()
        self.assertTrue(np.all(np.isfinite(model.standard_errors)))

    def test_focal(self):
        """The fit maximizes the focal objective, with sandwich standard errors."""
        estimate, std_error = _reference("focal")
        n = len(DATA)
        for information in ("expected", "empirical"):
            model = FocalLossRegression(gamma=2.0, information=information)
            model.fit(X, DATA["y_binary"])
            np.testing.assert_allclose(model.beta, estimate, rtol=1e-6)
            np.testing.assert_allclose(
                model.standard_errors * np.sqrt(n / (n - 1)), std_error, rtol=1e-6
            )
            self.assertLess(model.n_iter_, 20)

    def test_focal_gamma_zero_is_logistic(self):
        """With gamma = 0 the estimates are those of logistic regression."""
        focal = FocalLossRegression(gamma=0.0).fit(X, DATA["y_binary"])
        logistic = LogisticRegression().fit(X, DATA["y_binary"])
        np.testing.assert_allclose(focal.beta, logistic.beta, rtol=1e-8)

    def test_focal_weight_downweights_easy_rows_of_both_classes(self):
        """A confidently correct negative gets the same small weight as a positive."""
        weights = FocalLossRegression.generate_focal_parameter(
            np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.1, 0.9]), 2.0
        )
        np.testing.assert_allclose(weights, [0.01, 0.01, 0.81, 0.81])

    def test_focal_converges_on_a_rare_class(self):
        """The fit reaches a stationary point when events are rare."""
        rng = np.random.default_rng(0)
        Z = rng.normal(size=(2000, 2))
        y = (rng.uniform(size=2000) < expit(-4 + Z @ [1.0, -0.5])).astype(int)
        for gamma in (0.5, 2.0, 5.0):
            model = FocalLossRegression(gamma=gamma).fit(Z, y)
            self.assertLess(model.n_iter_, 30)
            base = model.compute_loss(y, model.predict_proba(Z)[:, 1])
            for j in range(3):
                for shift in (-1e-3, 1e-3):
                    beta = model.beta.copy()
                    beta[j] += shift
                    p = expit(beta[0] + Z @ beta[1:])
                    self.assertLess(model.compute_loss(y, p), base)


class TestDivergenceIntercept(unittest.TestCase):
    """The divergence score is on the log-odds scale of the Bad class."""

    def test_average_probability_is_close_to_the_bad_rate(self):
        """The intercept carries the log odds of Bad, so probabilities are calibrated."""
        y = DATA["y_binary"]
        model = DivergenceClassifier().fit(X, y)
        score = model.score_samples(X.mean().to_frame().T)[0]
        self.assertAlmostEqual(score, np.log(y.mean() / (1 - y.mean())))
        predicted = model.predict_proba(X)[:, 1].mean()
        self.assertLess(abs(predicted - y.mean()), 0.05)
        majority = max(y.mean(), 1 - y.mean())
        self.assertGreater((model.predict(X) == y).mean(), majority - 0.02)


class TestRefit(unittest.TestCase):
    """Fitting leaves the parameters alone and starts from a clean state."""

    def test_refit_matches_a_fresh_fit(self):
        """A second fit, on fewer rows, equals the fit of a new model."""
        cases = [
            (LogisticRegression, "beta", "y_binary"),
            (FocalLossRegression, "beta", "y_binary"),
            (RobustLogisticRegression, "beta", "y_binary"),
            (PoissonRegression, "weights", "y_count"),
            (NegativeBinomialRegression, "weights", "y_count"),
        ]
        for cls, attribute, target in cases:
            with self.subTest(cls=cls.__name__):
                model = cls()
                model.fit(X, DATA[target])
                self.assertEqual(model.max_iter, 100)
                model.fit(X.to_numpy()[:300], DATA[target][:300])
                fresh = cls().fit(X.to_numpy()[:300], DATA[target][:300])
                np.testing.assert_array_equal(
                    getattr(model, attribute), getattr(fresh, attribute)
                )
                self.assertEqual(model.loss_history, fresh.loss_history)
                self.assertEqual(
                    len(model.information_matrix["information"]), model.n_iter_
                )
                self.assertIsNone(model.feature_names)

    def test_clone_keeps_max_iter(self):
        """Cloning a fitted model does not carry over its iteration count."""
        for cls in (LogisticRegression, FocalLossRegression):
            model = cls(max_iter=50).fit(X, DATA["y_binary"])
            self.assertEqual(clone(model).max_iter, 50)

    def test_fit_does_not_change_the_offset_parameter(self):
        """The default offset is not stored as if the user had passed it."""
        model = PoissonRegression()
        model.fit(X, DATA["y_count"])
        self.assertIsNone(model.offset)


if __name__ == "__main__":
    warnings.simplefilter("default")
    unittest.main()
