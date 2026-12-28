import pandas as pd
import pytest

from portfolio_optimisation.backtest import cvar, max_drawdown, portfolio_returns


def test_portfolio_returns_match_assets_by_name():
    """Check that the order of the assets does not matter."""
    returns = pd.DataFrame({"A": [0.1], "B": [0.0]})
    assert portfolio_returns(pd.Series({"B": 0.75, "A": 0.25}), returns)[0] == pytest.approx(0.025)


def test_max_drawdown_is_relative_to_the_peak():
    """Check a fall from 2.0 to 1.0, which is 50% and not 1.0."""
    assert max_drawdown(pd.Series([1.0, -0.5, 0.2])) == pytest.approx(0.5)


def test_max_drawdown_counts_a_loss_on_the_first_day():
    """Check that the starting value counts as a peak."""
    assert max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(0.2)


def test_cvar_averages_the_worst_days():
    """Check that 5% of 40 days means the two worst days."""
    assert cvar(pd.Series([-0.10, -0.06] + [0.01] * 38)) == pytest.approx(0.08)
