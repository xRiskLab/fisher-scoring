"""Checks of Firth regression against Stata (tests/data/stata_firth.do)."""

from pathlib import Path

import pandas as pd
import pytest
from numpy.testing import assert_allclose

from fisher_scoring import FirthLogisticRegression

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA = pd.read_csv(DATA_DIR / "stata_firth.csv")
REFERENCE = pd.read_csv(DATA_DIR / "stata_firth_reference.csv")


@pytest.mark.parametrize("information", ["expected", "empirical"])
@pytest.mark.parametrize(
    ("outcome", "features"),
    [("rare", ["x1", "x2"]), ("separated", ["x1", "z"])],
)
def test_matches_stata(outcome, features, information):
    """Estimates, standard errors and penalized log likelihood agree with Stata."""
    table = REFERENCE[REFERENCE["model"] == outcome].set_index("term")
    table = table.loc[["_cons", *features]]
    model = FirthLogisticRegression(information=information, max_iter=2000)
    model.fit(DATA[features], DATA[f"y_{outcome}"])
    assert model.converged_
    assert_allclose(model.beta, table["estimate"], rtol=2e-5)
    assert_allclose(model.standard_errors, table["std_error"], rtol=2e-5)
    assert_allclose(
        model.penalized_log_likelihood_, table["penalized_ll"].iloc[0], rtol=1e-9
    )
