# Changelog

- **v2.2.0**
  - **New**: `LogisticRegression` and `FirthLogisticRegression` accept a known `offset` in `fit`, `predict`, `predict_proba`, `predict_ci` and `score`. A model fitted with an offset requires one for prediction. Fits without an offset are unchanged.
  - **Fixed**: A `LogisticRegression` refit that raises an error no longer leaves the model marked as fitted.
  - **Validated**: `LogisticRegression` estimates and standard errors with an offset match statsmodels `GLM`; Firth estimates match direct maximization of the penalized likelihood.

- **v2.1.0**
  - **New**: Added `FirthLogisticRegression`: bias-reduced logistic regression with the Jeffreys penalty, which stays finite under complete or quasi-complete separation. Estimates, standard errors and the penalized log-likelihood match Stata (`tests/data/stata_firth.do`).
  - **New**: Added `OrdinalLogisticRegression`: proportional-odds regression for ordered categories, with expected or empirical information and `parallel_slopes_test()` to check the proportional-odds assumption. Estimates, standard errors and the test match Stata's `ologit` and `suest` (`tests/data/stata_ologit.do`).
  - **Changed**: NumPy 2 is now required (`numpy>=2.0.0,<3.0.0`), and with it scikit-learn 1.4.2 or later.
  - **Fixed**: `NegativeBinomialRegression` did not fit a negative binomial model. The score lacked the weight 1 / (1 + alpha * mu), so a converged fit returned the Poisson coefficients, and the information used for the steps lacked a factor mu, so many fits diverged. Coefficients change; `loss_history` is now the negative binomial log-likelihood.
  - **Fixed**: `PoissonRegression` and `NegativeBinomialRegression` start from the usual GLM starting values and halve steps that lower the log-likelihood. Fits to large counts (means of about 200 and more) previously stopped at `max_iter` far from the solution.
  - **Fixed**: `FocalLossRegression` now maximizes the focal objective. It weighted negatives by (1 - p)^gamma instead of p^gamma and ignored the derivative of the weight, so the coefficients hardly depended on `gamma`. Standard errors are now sandwich standard errors. Coefficients, probabilities and standard errors change for `gamma > 0`; with `gamma = 0` the coefficients are unchanged.
  - **Fixed**: The `DivergenceClassifier` intercept had the wrong sign: it used log(n_good / n_bad) although a higher score means Bad. `predict` and `predict_proba` change; the weights, the divergence and the ranking of scores do not.
  - **Fixed**: `RobustLogisticRegression` standard errors and `predict_ci` ignored that the weights depend on the coefficients and were too small. They now use the observed information of the contamination mixture. Coefficients are unchanged.
  - **Fixed**: Refitting no longer accumulates history or reuses a default offset of the old length, and `LogisticRegression` and `FocalLossRegression` no longer overwrite `max_iter` with the number of iterations used, which `clone` then copied. The count is in `n_iter_`; the offset used in `fit` is in `offset_`.
  - **Validated**: Estimates and standard errors checked against Stata 12 (`tests/data/stata_crosscheck.do`).

- **v2.0.7**
  - **Fixed**: `rich` and `scipy` are now declared runtime dependencies. Previously `import fisher_scoring` failed after a plain `pip install` with `No module named 'rich'`. matplotlib moved to an optional extra, `pip install "fisher-scoring[plot]"`, needed only for `utils.plot_observed_vs_predicted`.
  - **Fixed**: `BradleyTerry` and `MultinomialLogisticRegression` compute standard errors and the reported log-likelihood (`log_likelihood_`) at the returned coefficients rather than at the previous iterate, which mattered when a fit stopped at `max_iter`.
  - **New**: Added `BradleyTerry` class for paired comparisons fitted with Fisher scoring. Supports an order effect / home advantage (`use_bias`), comparison-level covariates, item-level covariates (`item_features`), frequency weights, ties (y = 0.5), a known `offset`, ridge penalty (`l2`), step halving, and sum-to-zero or `reference` item identification.
  - **New**: `BradleyTerry` follows the scikit-learn layout: `fit(X, y, sample_weight=...)` where each row of `X` is `(item1, item2, *covariates)`, and `score` is the mean log-likelihood, so it works with `train_test_split`, `cross_val_score` and `GridSearchCV`.
  - **New**: Added `pairs_from_counts` helper to turn aggregated win/loss tables into `(X, y, sample_weight)`.
  - **New**: `BradleyTerry.fisher_information()` returns the labelled expected or empirical information matrix (a weighted graph Laplacian over the comparison graph); `summary_frame()` and `rank()` return DataFrame summaries.
  - **Validated**: Estimates, standard errors and information matrices checked against R's `BradleyTerry2::BTm` and `glm` on the 1987 AL East baseball data (`tests/data/`), and against `choix`.
  - **Fixed**: `MultinomialLogisticRegression` now uses the full (pK x pK) Fisher information with sum-to-zero identification. Standard errors, p-values, confidence intervals and `predict_ci` were previously computed from a pooled p x p matrix, giving the same (too small) standard errors for every class; class contrasts and their standard errors now match statsmodels `MNLogit`. Fits converge in about 6-8 iterations instead of 80-500 (3-17x faster in benchmarks).
  - **Fixed**: `MultinomialLogisticRegression` accepts any class labels (previously only 0..K-1), `predict` returns labels from `classes_`, and it exposes `coef_`, `intercept_`, `covariance_` and `n_iter_`. Refitting resets the history, output is printed only with `verbose=True`, and reaching `max_iter` raises a warning.
  - **Typing**: Every public function is annotated. `X`/`y` accept arrays, DataFrames/Series or nested lists (`MatrixLike`, `VectorLike`); Poisson and Negative Binomial `predict` and `calculate_st_errors` now also accept DataFrames and lists. The package ships a `py.typed` marker, and mypy now requires annotations on all functions.

- **v2.0.6**
  - **New**: Added `DivergenceClassifier` class — maximizes FICO divergence via quadratic programming, following Hoadley (2000). Supports unconstrained (analytical Fisher LDA) and constrained (score engineering) modes with weight-of-evidence rescaling.
  - **New**: Switched build system from setuptools to hatchling with dynamic versioning.
  - **New**: Moved package from `src/fisher_scoring/` to `fisher_scoring/` at repo root.
  - **New**: Added strict mypy type checking with pandas and scikit-learn stubs.
  - **Fixed**: Numerically stable sigmoid across all logistic models to eliminate overflow warnings.
  - **CI**: Updated workflows for new package paths and enabled mypy in CI.

- **v2.0.5**
  - **New**: Added `RobustLogisticRegression` class with epsilon-contamination for outlier-resistant classification.
  - **Enhanced**: Poisson and Negative Binomial regression with empirical Fisher information matrix support.
  - **Enhanced**: Converted Negative Binomial from IWLS to proper Fisher scoring for consistency.
  - **Added**: Comprehensive offset support for Poisson regression rate modeling.
  - **Fixed**: Critical bugs in Negative Binomial prediction and standard error calculations.
  - **Added**: `summary()` and `display_summary()` methods with rich statistical output.
  - **Validated**: Mathematical correctness verified against statsmodels with machine precision accuracy.

- **v2.0.4**
  - Added a beta version of Poisson and Negative Binomial regression using Fisher Scoring.
  - Changed naming conventions for simplicity and consistency.
  - Changed poetry to uv for packaging.

- **v2.0.3**
  - Added a new functionality of inference of mean responses with confidence intervals for all algorithms.
  - Focal logistic regression now supports all model statistics, including standard errors, Wald statistics, p-values, and confidence intervals.

- **v2.0.2**
  - **Bug Fixes**: Fixed the `MultinomialLogisticRegression` class to have flexible NumPy data types.

- **v2.0.1**
  - **Bug Fixes**: Removed the debug print statement from the `LogisticRegression` class.

- **v2.0**
  - **Performance Improvements**: Performance Enhancements: Optimized matrix calculations for substantial speed and memory efficiency improvements across all models. Leveraging streamlined operations, this version achieves up to 290x faster convergence. Performance gains per model:
    - *Multinomial Logistic Regression*: Training time reduced from 125.10s to 0.43s (~290x speedup).
    - *Logistic Regression*: Training time reduced from 0.24s to 0.05s (~5x speedup).
    - *Focal Loss Logistic Regression*: Training time reduced from 0.26s to 0.01s (~26x speedup).
  - **Bug Fixes**: `verbose` parameter in Focal Loss Logistic Regression now functions as expected, providing accurate logging during training.

- **v0.1.4**
  - Updated log likelihood for Multinomial Regression and minor changes to Logistic Regression for integration with scikit-learn.

- **v0.1.3**
  - Added coefficients, standard errors, p-values, and confidence intervals for Multinomial Regression.

- **v0.1.2**
  - Updated NumPy dependency.

- **v0.1.1**
  - Added support for Python 3.9+ 🐍.

- **v0.1.0**
  - Initial release of Fisher Scoring Logistic, Multinomial, and Focal Loss Regression.
