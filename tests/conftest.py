"""Shared test data."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def returns() -> pd.DataFrame:
    """Return made-up daily returns of four assets with different risk levels."""
    rng = np.random.default_rng(0)
    market = rng.normal(0, 0.008, (600, 1))
    own = rng.normal([0.0004, 0.0006, 0.0009, 0.0012], [0.004, 0.01, 0.02, 0.03], (600, 4))
    dates = pd.bdate_range("2022-01-03", periods=600)
    return pd.DataFrame(market + own, index=dates, columns=["A", "B", "C", "D"])
