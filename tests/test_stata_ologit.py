"""Checks of the ordinal model against Stata (tests/data/stata_ologit.do)."""

from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from fisher_scoring import OrdinalLogisticRegression

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA = pd.read_csv(DATA_DIR / "stata_ologit.csv")
REFERENCE = pd.read_csv(DATA_DIR / "stata_ologit_reference.csv")
PARALLEL = pd.read_csv(DATA_DIR / "stata_ologit_parallel.csv")
FEATURES = ["x1", "x2", "z"]


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize("outcome", ["parallel", "varying"])
def test_matches_stata_ologit(outcome, information):
    """Estimates, standard errors and log-likelihoods agree with Stata."""
    table = REFERENCE[REFERENCE["model"] == outcome]
    model = OrdinalLogisticRegression(information=information)
    model.fit(DATA[FEATURES], DATA[f"y_{outcome}"])
    assert model.converged_
    assert_allclose(model.beta, table["estimate"], rtol=1e-6)
    standard_errors = table["se_expected" if information == "expected" else "se_opg"]
    assert_allclose(model.standard_errors, standard_errors, rtol=1e-6)
    assert_allclose(model.log_likelihood_, table["log_likelihood"].iloc[0], rtol=1e-10)
    assert_allclose(
        model.null_log_likelihood_, table["null_log_likelihood"].iloc[0], rtol=1e-10
    )


@pytest.mark.parametrize("outcome", ["parallel", "varying"])
def test_parallel_slopes_matches_stata_suest(outcome):
    model = OrdinalLogisticRegression().fit(DATA[FEATURES], DATA[f"y_{outcome}"])
    reference = PARALLEL[PARALLEL["model"] == outcome].set_index("term")
    reference = reference.loc[["all", *FEATURES]]
    table = model.parallel_slopes_test().table
    assert list(table.index) == ["All features", *FEATURES]
    for column in ("chi2", "df", "p_value"):
        assert_allclose(table[column], reference[column], rtol=1e-5)
