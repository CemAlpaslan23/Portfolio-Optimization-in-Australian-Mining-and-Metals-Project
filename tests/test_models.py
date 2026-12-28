import numpy as np
import pandas as pd
import pytest

from portfolio_optimisation import models
from portfolio_optimisation.backtest import cvar, performance, portfolio_returns


def random_portfolios(count: int = 500) -> np.ndarray:
    """Return random long-only weights for four assets."""
    return np.random.default_rng(1).dirichlet(np.ones(4), count)


@pytest.mark.parametrize(
    "model",
    [
        models.equal_weight,
        models.min_volatility,
        models.max_sharpe,
        models.risk_parity,
        models.min_cvar,
        lambda r: models.black_litterman(r, "D", "A", 0.2),
    ],
)
def test_weights_are_long_only_and_sum_to_one(model, returns):
    """Check the basic portfolio rules for every model."""
    weights = model(returns)
    assert (weights >= 0).all()
    assert weights.sum() == pytest.approx(1)


def test_max_sharpe_beats_random_portfolios(returns):
    """Check that no random portfolio has a higher Sharpe ratio."""
    mean, covariance = models.annual_mean(returns), models.annual_covariance(returns)

    def sharpe(w):
        """Return the Sharpe ratio of one set of weights."""
        return (w @ mean - models.RISK_FREE_RATE) / np.sqrt(w @ covariance @ w)

    best = sharpe(models.max_sharpe(returns))
    assert best >= max(sharpe(w) for w in random_portfolios()) - 1e-6


def test_max_sharpe_needs_an_asset_above_the_risk_free_rate(returns):
    """Check that the model refuses assets that all lose money."""
    with pytest.raises(ValueError, match="risk-free"):
        models.max_sharpe(returns - 0.01)


def test_min_volatility_beats_random_portfolios(returns):
    """Check that no random portfolio has a lower volatility."""
    covariance = models.annual_covariance(returns)
    best = models.min_volatility(returns)
    assert best @ covariance @ best <= min(w @ covariance @ w for w in random_portfolios()) + 1e-8


def test_min_volatility_reaches_the_target_return(returns):
    """Check the return limit that is used to draw the efficient frontier."""
    mean = models.annual_mean(returns)
    target = (mean.min() + mean.max()) / 2
    assert models.min_volatility(returns, target) @ mean >= target - 1e-6


def test_risk_parity_equalises_risk(returns):
    """Check that all assets contribute the same risk but do not get the same weight."""
    weights = models.risk_parity(returns)
    contributions = models.risk_contributions(weights, returns)
    assert contributions.to_numpy() == pytest.approx(np.full(4, 0.25), abs=1e-4)
    assert weights["A"] > weights["D"]


def test_min_cvar_beats_random_portfolios(returns):
    """Check that no random portfolio has smaller losses on the worst days."""
    best = cvar(portfolio_returns(models.min_cvar(returns), returns))
    others = [
        cvar(portfolio_returns(pd.Series(w, returns.columns), returns)) for w in random_portfolios()
    ]
    assert best <= min(others) + 1e-6


def test_black_litterman_matches_the_general_formula(returns):
    """Compare the one-view shortcut with the full matrix formula."""
    covariance = models.annual_covariance(returns)
    sigma, tau, view = covariance.to_numpy(), 0.05, np.array([[-1, 0, 0, 1]])
    equilibrium = 2.5 * sigma @ np.full(4, 0.25)
    prior_inverse = np.linalg.inv(tau * sigma)
    view_inverse = np.linalg.inv(view @ (tau * sigma) @ view.T)
    expected = np.linalg.solve(
        prior_inverse + view.T @ view_inverse @ view,
        prior_inverse @ equilibrium + view.T @ view_inverse @ [0.2],
    )
    result = models.black_litterman_returns(covariance, "D", "A", 0.2)
    assert result.to_numpy() - models.RISK_FREE_RATE == pytest.approx(expected)


def test_black_litterman_follows_the_view(returns):
    """Check that a stronger view on an asset increases its weight."""
    low = models.black_litterman(returns, "D", "A", 0.0)
    high = models.black_litterman(returns, "D", "A", 0.4)
    assert high["D"] > low["D"]


def test_max_sharpe_agrees_with_performance(returns):
    """Check that the models and the backtest calculate the Sharpe ratio the same way."""
    weights = models.max_sharpe(returns)
    excess = weights @ models.annual_mean(returns) - models.RISK_FREE_RATE
    expected = excess / np.sqrt(weights @ models.annual_covariance(returns) @ weights)
    result = performance(portfolio_returns(weights, returns))["sharpe_ratio"]
    assert result == pytest.approx(expected)
