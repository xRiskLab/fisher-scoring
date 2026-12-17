# Fisher Scoring with Python

**Author:** [xRiskLab](https://github.com/xRiskLab)<br>
**License:** [MIT License](https://opensource.org/licenses/MIT) (2026)

[![CI](https://github.com/xRiskLab/fisher-scoring/workflows/CI/badge.svg)](https://github.com/xRiskLab/fisher-scoring/actions)
[![Compatibility](https://github.com/xRiskLab/fisher-scoring/workflows/Python%20Version%20Compatibility/badge.svg)](https://github.com/xRiskLab/fisher-scoring/actions)
[![PyPI version](https://img.shields.io/pypi/v/fisher-scoring.svg)](https://pypi.org/project/fisher-scoring/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![Title](https://github.com/xRiskLab/fisher-scoring/raw/main/docs/images/title.png)

This repository contains optimized Python implementations of the Fisher Scoring algorithm for various logistic regression models. With version 2.0, the core algorithms are now significantly faster due to optimized matrix operations and reduced memory usage, providing faster convergence for larger datasets.

```python
%pip install fisher-scoring
from fisher_scoring import LogisticRegression

# Binary Classification
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
confidence_intervals = model.predict_ci(X_test)

model.summary()
model.display_summary()
```

## Overview

### Introduction

This repository contains a Python package with scikit-learn compatible implementations of the Fisher Scoring algorithm for various modeling problems.

The packages provides implementations of logistic regression (MLE for binary, multiclass, and binary imbalanced) for proportions (risk or prevalence), robust logistic regression for outlier-resistant classification, and Poisson and Negative Binomial regression for log-linear regression for incidence rates.

1. Binary classification problems: **Logistic Regression**.
2. Robust binary classification problems: **Robust Logistic Regression**.
3. Multi-class classification problems: **Multinomial Logistic Regression**.
4. Imbalanced classification problems: **Focal Loss Logistic Regression**.
5. Count modeling problems: **Poisson Regression** and **Negative Binomial Regression**.
6. Paired comparison problems: **Bradley-Terry Model**.
7. Ordered categories, such as rating grades: **Ordinal Logistic Regression**.

### Fisher Scoring Algorithm

The Fisher Scoring algorithm is an iterative optimization technique that estimates maximum likelihood estimates by leveraging the expected or observed Fisher information matrix. This second-order optimization method allows to avoid the use of learning rates and provides more stable convergence compared to gradient descent.

There are two types of information matrices used in the Fisher Scoring algorithm:

* **Expected Information Matrix**: Relies on predicted probabilities, providing an efficient approximation for the information matrix.
* **Empirical Information Matrix**: Uses ground truth labels to calculate the information matrix, often resulting in more reliable inference metrics.

These information matrices are used to derive standard errors of estimates to calculate detailed model statistics, including Wald statistics, p-values, and confidence intervals at a chosen level.

Source: [Limitations of the Empirical Fisher Approximation for Natural Gradient Descent](https://arxiv.org/pdf/1905.12558).

### Implementation Notes

- **Multinomial Logistic Regression**  
  The `MultinomialLogisticRegression` model differs from standard statistical multinomial logistic regression by using all classes rather than $K - 1$. This approach allows multi-class classification problems to be converted to binary problems by calculating $1 - P_{Class=1}$. As in scikit-learn, the class coefficients are identified by summing to zero across classes; standard errors come from the full $pK \times pK$ Fisher information, so any contrast $\beta_k - \beta_j$ matches a reference-class fit such as statsmodels `MNLogit`.

- **Focal Loss Regression**  
  The `FocalLossRegression` class maximizes the focal objective $\sum_i (1 - p_{t,i})^\gamma \log p_{t,i}$, where $p_t$ is the predicted probability of the observed class; $\gamma = 0$ gives logistic regression. For $\gamma > 0$ this is not a log-likelihood, so standard errors are sandwich standard errors, and the coefficients and fitted probabilities are not calibrated: coefficients are pulled toward 0 and probabilities toward 0.5.
  The focal loss function, originally developed for object detection, prioritizes difficult-to-classify examples—often the minority class—by reducing the contribution of easy-to-classify samples. It introduces a focusing parameter, *gamma*, which down-weights the influence of easily classified instances, thereby concentrating learning on challenging cases.

  Source: [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).

## Models

### Logistic Regression

The `LogisticRegression` class is a custom implementation of logistic regression using the Fisher scoring algorithm. It provides methods for fitting the model, making predictions, and computing model statistics, including standard errors, Wald statistics, p-values, and confidence intervals.

**Parameters:**
- `epsilon`: Convergence threshold for the algorithm.
- `max_iter`: Maximum number of iterations for the algorithm.
- `information`: Type of information matrix to use ('expected' or 'empirical').
- `use_bias`: Include a bias term in the model.
- `significance`: Significance level for computing confidence intervals.

**Methods:**
- `fit(X, y, offset=None)`: Fit the model to the data.
- `predict(X, offset=None)`: Predict target labels for input data.
- `predict_proba(X, offset=None)`: Predict class probabilities for input data.
- `predict_ci(X, method="logit", offset=None)`: Predict class probabilities with confidence intervals.
- `get_params()`: Get model parameters.
- `set_params(**params)`: Set model parameters.
- `summary()`: Get a summary of model parameters, standard errors, p-values, and confidence intervals.
- `display_summary()`: Display a summary of model parameters, standard errors, p-values, and confidence intervals.

**Offset:** `fit(X, y, offset=...)` adds a known term to the log odds with coefficient one. `predict`, `predict_proba`, `predict_ci` and `score` then require an `offset` as well.

```python
first = LogisticRegression().fit(X[["x1"]], y)
log_odds = first.beta[0] + X[["x1"]].to_numpy() @ first.beta[1:]
update = LogisticRegression().fit(X[["x1", "x2"]], y, offset=log_odds)  # change in the coefficients
```

Standard errors treat the offset as known. In the example it is estimated from the same outcomes, so they are too large. Because the second model keeps the terms of the first, the variance of the change in log odds is the variance of the new log odds minus that of the old, each from an ordinary fit without an offset. This is a large-sample result for correctly specified models.

### Firth Logistic Regression

`FirthLogisticRegression` fits bias-reduced binary logistic regression, including
data with complete or quasi-complete separation, using adjusted-score Fisher scoring.
It shares the parameters and prediction/summary methods of `LogisticRegression`.

```python
from fisher_scoring import FirthLogisticRegression

model = FirthLogisticRegression(information="empirical", max_iter=1000)
model.fit(X_train, y_train)
model.predict_proba(X_test)
model.predict_ci(X_test)
model.display_summary()
```

The objective is $\ell(\beta) + \frac12\log|X^\top W X|$, with
$W_{ii}=p_i(1-p_i)$. The adjusted score is
$X^\top[y-p+h(1/2-p)]$, where $h$ is the weighted hat-matrix diagonal.
`information="expected"` (default) uses $X^\top W X$ for scoring;
`"empirical"` uses $X^\top\operatorname{diag}((y-p)^2)X$ for scoring only,
falling back to expected information when that matrix is ill-conditioned or
the empirical line search stalls.
Both modes retain the standard Firth objective and adjustment. Step halving
guards the penalized likelihood.

Standard errors, p-values, and confidence intervals use inverse **expected**
information at the final coefficients in either mode. These are approximate
Wald statistics, not penalized profile-likelihood intervals or robust sandwich
statistics. Inputs must have 0/1 targets and a full-column-rank design, including
the intercept if `use_bias=True`; a single observed outcome is supported.

`fit` and the prediction methods accept an `offset`, as in `LogisticRegression`.

Additional fitted attributes include `coef_`, `intercept_`, `covariance_`,
`n_iter_`, and `converged_`. Failure to converge emits `ConvergenceWarning`
without changing `max_iter`. `loss_history` records ordinary log likelihoods;
`penalized_loss_history_` records the initial and accepted penalized objectives.
`information_matrix` records the matrices used for accepted scoring updates,
while `expected_information_` contains the final matrix used for inference.

### Robust Logistic Regression

The `RobustLogisticRegression` class implements robust logistic regression using the Fisher scoring algorithm with epsilon-contamination for outlier resistance. This method down-weights observations that are unlikely under the main model, providing robustness against data contamination and outliers.

**Parameters:**
- `epsilon_contamination`: Contamination level (0 ≤ ε ≤ 1). Higher values provide more robustness but may reduce efficiency (default: 0.05).
- `contamination_prob`: Probability for contamination distribution (default: 0.5).
- `tol`: Convergence tolerance for parameter updates.
- `max_iter`: Maximum number of iterations for the algorithm.
- `information`: Type of information matrix to use ('expected' or 'empirical').
- `use_bias`: Include a bias term in the model.
- `significance`: Significance level for computing confidence intervals.

**Methods:**
- `fit(X, y)`: Fit the robust model to the data with automatic outlier down-weighting.
- `predict(X)`: Predict target labels for input data.
- `predict_proba(X)`: Predict class probabilities for input data.
- `predict_ci(X)`: Predict class probabilities with confidence intervals.
- `get_params()`: Get model parameters.
- `set_params(**params)`: Set model parameters.
- `summary()`: Get a summary of model parameters, standard errors, p-values, confidence intervals, and robust weights.
- `display_summary()`: Display a comprehensive summary including robustness metrics (epsilon contamination, average/minimum robust weights).

**Key Features:**
- **Outlier Resistance**: Automatic down-weighting of observations unlikely under the main model.
- **Robust Weights**: Access to individual observation weights showing outlier identification.
- **Fisher Scoring Framework**: Consistent with other models using both expected and empirical information matrices.
- **Statistical Inference**: Standard errors and confidence intervals from the observed information of the contamination mixture, which accounts for the weights being estimated.
- **Rich Output**: Beautiful formatted summaries with robust-specific metrics and diagnostics.

### Multinomial Logistic Regression

The `MultinomialLogisticRegression` class implements the Fisher Scoring algorithm for multinomial logistic regression, suitable for multi-class classification tasks.

**Parameters:**
- `epsilon`: Convergence threshold for the algorithm.
- `max_iter`: Maximum number of iterations for the algorithm.
- `information`: Type of information matrix to use ('expected' or 'empirical').
- `use_bias`: Include a bias term in the model.
- `significance`: Significance level for computing confidence intervals.
- `verbose`: Enable verbose output.

**Methods:**
- `fit(X, y)`: Fit the model to the data.
- `predict(X)`: Predict target labels for input data.
- `predict_proba(X)`: Predict class probabilities for input data.
- `predict_ci(X)`: Predict class probabilities with confidence intervals.
- `summary(class_idx)`: Get a summary of model parameters, standard errors, p-values, and confidence intervals for a specific class.
- `display_summary(class_idx)`: Display a summary of model parameters, standard errors, p-values, and confidence intervals for a specific class.

**Attributes:** `classes_` (labels can be any values; `predict` returns them), `coef_` of shape (n_classes, n_features), `intercept_` of shape (n_classes,), `covariance_` (the $pK \times pK$ covariance, parameters stacked class by class), and `n_iter_`.

### Ordinal Logistic Regression

`OrdinalLogisticRegression` fits the proportional-odds model for categories with an order, such as rating grades or days past due. Each feature has one coefficient, and increasing cutoffs take the place of the intercept:

$$P(y \le k \mid x) = \frac{1}{1 + \exp(-(c_k - x^\top \beta))}$$

A positive coefficient moves observations towards higher categories. This is the parameterization of Stata's `ologit`.

```python
import pandas as pd
from fisher_scoring import OrdinalLogisticRegression

# Numbers are ordered by value; text labels need an explicit order.
grade = pd.Categorical(y_train, categories=["low", "medium", "high"], ordered=True)

model = OrdinalLogisticRegression()
model.fit(X_train, grade)
model.predict_proba(X_test)  # one column per category, in the order of classes_
model.display_summary()

# Is each coefficient the same at every cutoff?
test = model.parallel_slopes_test()
test.table   # chi2, df and p-value for all features together and for each
test.slopes  # the slope of each feature at each cutoff
```

**Parameters:** `epsilon`, `max_iter`, `information` ('expected' or 'empirical'), `significance` and `verbose`, as in the other models. Do not add an intercept column to `X`.

**Attributes:** `classes_`, `coef_` of shape (1, n_features), `cutoffs_`, `covariance_`, `log_likelihood_`, `null_log_likelihood_`, `n_iter_` and `converged_`. `beta`, `standard_errors` and the other statistics list the coefficients first and then the cutoffs.

**Standard errors:** they use the information matrix chosen with `information`. `"empirical"` corresponds to `ologit, vce(opg)`. By default `ologit` uses the observed information, which for this model is not equal to the expected information, so its standard errors differ slightly from `"expected"`.

**Parallel slopes:** the model assumes that a feature has the same effect at every cutoff. `parallel_slopes_test()` compares separate logistic regressions at each cutoff with a Wald test, as Stata's `suest` and `test` do. In large samples small differences become significant, so look at `slopes` as well as the p-value. If the slopes clearly differ, use `MultinomialLogisticRegression`.

### Focal Loss Regression

The `FocalLossRegression` class fits logistic regression with focal loss, designed for imbalanced classification problems where the positive class is rare.

**Parameters:**
- `gamma`: Focusing parameter for focal loss.
- `epsilon`: Convergence threshold for the algorithm.
- `max_iter`: Maximum number of iterations for the algorithm.
- `information`: Outer product of scores ('expected' or 'empirical') used for a step where the Hessian of the focal objective is not positive definite. Standard errors do not depend on it.
- `use_bias`: Include a bias term in the model.
- `verbose`: Enable verbose output.

**Methods:**
- `fit(X, y)`: Fit the model to the data.
- `predict(X)`: Predict target labels for input data.
- `predict_proba(X)`: Predict class probabilities for input data.
- `predict_ci(X)`: Predict class probabilities with confidence intervals.
- `get_params()`: Get model parameters.
- `set_params(**params)`: Set model parameters.
- `summary()`: Get a summary of model parameters, standard errors, p-values, and confidence intervals.
- `display_summary()`: Display a summary of model parameters, standard errors, p-values, and confidence intervals.

### Poisson Regression

The `PoissonRegression` class implements the Fisher Scoring algorithm for Poisson regression, suitable for modeling count data and incidence rates. Features robust matrix operations with automatic fallback to pseudo-inverse for numerical stability.

**Parameters:**
- `max_iter`: Maximum number of iterations for optimization.
- `epsilon`: Convergence tolerance.
- `use_bias`: Whether to include an intercept term.
- `offset`: Offset term for rate modeling (e.g., log exposure times).
- `significance`: Significance level for confidence intervals.
- `information`: Type of information matrix to use ('expected' or 'empirical').

**Methods:**
- `fit(X, y)`: Fit the model to the data.
- `predict(X, offset=None)`: Predict mean values with optional custom offset.
- `calculate_st_errors(X)`: Calculate standard errors for the coefficients.
- `summary()`: Get comprehensive model statistics including coefficients, standard errors, p-values, and confidence intervals.
- `display_summary()`: Display beautiful formatted summary with Rich styling.

**Key Features:**
- **Offset Support**: Full support for rate modeling with log exposure times.
- **Information Matrix Choice**: Both expected and empirical Fisher information matrices supported.
- **Robust Implementation**: Safe matrix inversion with automatic pseudo-inverse fallback.
- **Statistical Summaries**: Complete inference statistics with Wald tests and confidence intervals.
- **Validated Accuracy**: Mathematical correctness verified against statsmodels with machine precision accuracy.

### Negative Binomial Regression

The `NegativeBinomialRegression` class implements the Fisher Scoring algorithm for Negative Binomial regression, suitable for overdispersed count data. The variance is $\mu + \alpha \mu^2$ with $\alpha$ fixed by the user, not estimated.

**Parameters:**
- `max_iter`: Maximum number of iterations for optimization.
- `epsilon`: Convergence tolerance.
- `use_bias`: Whether to include an intercept term.
- `alpha`: Fixed dispersion parameter (overdispersion adjustment).
- `phi`: Constant scale parameter.
- `offset`: Offset term for the linear predictor.
- `significance`: Significance level for confidence intervals.
- `information`: Type of information matrix to use ('expected' or 'empirical').

**Methods:**
- `fit(X, y)`: Fit the model to the data.
- `predict(X, offset=None)`: Predict mean values with proper offset handling.
- `calculate_st_errors(X)`: Calculate standard errors with corrected implementation.
- `summary()`: Get comprehensive model statistics including coefficients, standard errors, p-values, and confidence intervals.
- `display_summary()`: Display beautiful formatted summary with Rich styling.

**Key Improvements:**
- **Fisher Scoring Conversion**: Converted from IWLS to proper Fisher scoring for consistency.
- **Information Matrix Choice**: Both expected and empirical Fisher information matrices supported (empirical recommended for numerical stability).
- **Bug Fixes**: Fixed missing offset in prediction and standard error calculations.
- **Robust Implementation**: Safe matrix inversion with automatic pseudo-inverse fallback.
- **Statistical Summaries**: Complete inference statistics with Wald tests and confidence intervals.
- **Enhanced Reliability**: Comprehensive testing ensures mathematical correctness.

### Bradley-Terry Model

The `BradleyTerry` class implements the Fisher Scoring algorithm for paired comparisons, where `logit P(i beats j) = lambda_i - lambda_j`. Abilities are identified with a sum-to-zero constraint (or relative to a `reference` item), and the expected information matrix is the weighted graph Laplacian of the comparison graph.

Data follow the scikit-learn layout: each row of `X` is one comparison, the first two columns are the items (`item1`, `item2`), and any further columns are comparison-level covariates. `y` is 1 if item1 won, 0 if item2 won and 0.5 for a tie. The model works with `train_test_split`, `cross_val_score` and `GridSearchCV`.

```python
from fisher_scoring import BradleyTerry, pairs_from_counts

# A list of (winner, loser) tuples: y defaults to item1 winning every row.
model = BradleyTerry(l2=0.1).fit([("A", "B"), ("B", "C"), ("A", "C"), ("C", "A")])

# Aggregated win/loss counts with a home advantage.
X, y, w = pairs_from_counts(df, "home", "away", "home_wins", "away_wins")
model = BradleyTerry(use_bias=True, reference="Baltimore")
model.fit(X, y, sample_weight=w)
model.predict_proba([("Milwaukee", "Boston")])
model.display_summary()
```

**Parameters:**
- `epsilon`: Convergence threshold on the parameter update norm.
- `max_iter`: Maximum number of Fisher scoring iterations.
- `information`: Type of information matrix to use ('expected' or 'empirical').
- `use_bias`: Add an order-effect / home-advantage term for the first-listed item.
- `l2`: Ridge penalty that keeps estimates finite for unbeaten or winless items.
- `reference`: Item whose ability is fixed at zero for reporting (default: mean-centered).
- `significance`: Significance level for confidence intervals.
- `max_halvings`: Maximum step halvings per iteration when a full step lowers the likelihood.

**Methods:**
- `fit(X, y=None, sample_weight=None, item_features=None, offset=None)`: Fit the model. `y` defaults to item1 winning every row.
- `predict(X)`: Predict 1 if item1 is favoured.
- `predict_proba(X)`: Predict [P(item2 wins), P(item1 wins)].
- `predict_ci(X, method="logit")`: Confidence intervals for P(item1 wins).
- `score(X, y=None, sample_weight=None)`: Mean log-likelihood per comparison (used by scikit-learn model selection).
- `rank()`: Items sorted by ability with standard errors.
- `fisher_information(information=None, penalized=False)`: Labelled information matrix at the fitted parameters.
- `summary()`, `summary_frame()`, `display_summary()`: Model statistics as a dict, a DataFrame, or a Rich table.

**Key Features:**
- **Extensions**: Order effect, comparison-level covariates (extra columns of `X`), and item-level covariates (`item_features`, where `lambda_i = z_i' gamma`) can be combined.
- **Aggregated Data**: Frequency weights (`sample_weight`) and the `pairs_from_counts` helper fit win/loss counts without expanding rows.
- **Validated Accuracy**: Estimates, standard errors and information matrices match R's `BradleyTerry2` and `glm`, and `choix` (`l2 = 2 * alpha` for `choix.opt_pairwise`).

## Utilities

### Visualization

Plotting needs matplotlib, available as an optional extra: `pip install "fisher-scoring[plot]"`.

The package includes a utility function for visualizing observed vs predicted probabilities for count data, which can be useful for users working with Poisson and Negative Binomial models.

**Function:**
- `plot_observed_vs_predicted(y, mu, max_count=15, alpha=None, title="Observed vs Predicted Probabilities", model_name="Model", ax=None, plot_params=None)`: Plot observed vs predicted probabilities for count data.

**Parameters:**
- `y`: Observed count data.
- `mu`: Predicted mean values from the model.
- `max_count`: Maximum count to consider for probabilities.
- `alpha`: Overdispersion parameter for Negative Binomial. If None, assumes Poisson (alpha=0).
- `title`: Title for the plot.
- `model_name`: Name of the model for labeling.
- `ax`: Matplotlib axis to plot on.

## 📝 Changelog

For a changelog, see [CHANGELOG](CHANGELOG.md).

> [!NOTE]  
> This package is in a beta release mode. The API is not considered stable for production use.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
