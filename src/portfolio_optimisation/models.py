"""Long-only portfolio models. Every function returns weights that sum to 1."""

import cvxpy as cp
import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE_RATE = 0.03  # per year


def annual_mean(returns: pd.DataFrame) -> pd.Series:
    """Return the average return of each asset per year."""
    return returns.mean() * TRADING_DAYS


def annual_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Return the covariance matrix of the asset returns per year."""
    return returns.cov() * TRADING_DAYS


def equal_weight(returns: pd.DataFrame) -> pd.Series:
    """Give every asset the same weight."""
    return pd.Series(1 / returns.shape[1], index=returns.columns)


def min_volatility(returns: pd.DataFrame, target_return: float | None = None) -> pd.Series:
    """Minimise volatility, optionally with a lower limit on the expected annual return."""
    weights = cp.Variable(returns.shape[1], nonneg=True)
    constraints = [cp.sum(weights) == 1]
    if target_return is not None:
        constraints.append(annual_mean(returns).to_numpy() @ weights >= target_return)
    _solve(_variance(weights, annual_covariance(returns)), constraints)
    return _to_weights(weights, returns.columns)


def max_sharpe(returns: pd.DataFrame) -> pd.Series:
    """Maximise the Sharpe ratio, using historical average returns."""
    return tangency(annual_mean(returns), annual_covariance(returns))


def tangency(expected: pd.Series, covariance: pd.DataFrame) -> pd.Series:
    """Maximise the Sharpe ratio for given expected annual returns and covariances."""
    excess = expected - RISK_FREE_RATE
    if excess.max() <= 0:
        raise ValueError("No asset has an expected return above the risk-free rate.")
    # Fixing the excess return at 1 turns the ratio into a convex problem. Rescale afterwards.
    scaled = cp.Variable(len(expected), nonneg=True)
    _solve(_variance(scaled, covariance), [excess.to_numpy() @ scaled == 1])
    return _to_weights(scaled, expected.index)


def risk_parity(returns: pd.DataFrame) -> pd.Series:
    """Find the weights at which every asset contributes the same share of portfolio risk."""
    scaled = cp.Variable(returns.shape[1], pos=True)
    objective = _variance(scaled, annual_covariance(returns)) / 2 - cp.sum(cp.log(scaled))
    _solve(objective, [])
    return _to_weights(scaled, returns.columns)


def risk_contributions(weights: pd.Series, returns: pd.DataFrame) -> pd.Series:
    """Return the share of portfolio variance that comes from each asset."""
    covariance = annual_covariance(returns)
    return weights * (covariance @ weights) / (weights @ covariance @ weights)


def black_litterman_returns(
    covariance: pd.DataFrame,
    winner: str,
    loser: str,
    outperformance: float,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> pd.Series:
    """Combine equilibrium returns with the view that one asset beats another by a yearly amount."""
    assets = covariance.columns
    prior_weights = np.full(len(assets), 1 / len(assets))
    equilibrium = risk_aversion * covariance.to_numpy() @ prior_weights

    view = np.zeros(len(assets))
    view[assets.get_loc(winner)] = 1
    view[assets.get_loc(loser)] = -1

    # With one view the Black-Litterman formula needs no matrix inverse. The view gets the same
    # uncertainty as the equilibrium estimate, so the result lies halfway between the two.
    prior_covariance = tau * covariance.to_numpy()
    prior_variance = view @ prior_covariance @ view
    view_variance = prior_variance
    surprise = outperformance - view @ equilibrium
    update = prior_covariance @ view * surprise / (prior_variance + view_variance)
    return pd.Series(RISK_FREE_RATE + equilibrium + update, index=assets)


def black_litterman(
    returns: pd.DataFrame, winner: str, loser: str, outperformance: float
) -> pd.Series:
    """Maximise the Sharpe ratio, using Black-Litterman expected returns."""
    covariance = annual_covariance(returns)
    expected = black_litterman_returns(covariance, winner, loser, outperformance)
    return tangency(expected, covariance)


def min_cvar(returns: pd.DataFrame, confidence: float = 0.95) -> pd.Series:
    """Minimise the average loss on the worst days (5% of days at 95% confidence)."""
    days, assets = returns.shape
    weights = cp.Variable(assets, nonneg=True)
    value_at_risk = cp.Variable()
    excess_loss = cp.Variable(days, nonneg=True)
    losses = -returns.to_numpy() @ weights
    objective = value_at_risk + cp.sum(excess_loss) / ((1 - confidence) * days)
    _solve(objective, [cp.sum(weights) == 1, excess_loss >= losses - value_at_risk])
    return _to_weights(weights, returns.columns)


def _variance(weights: cp.Variable, covariance: pd.DataFrame) -> cp.Expression:
    """Return the portfolio variance as an expression for the solver."""
    return cp.quad_form(weights, cp.psd_wrap(covariance.to_numpy()))


def _solve(objective: cp.Expression, constraints: list[cp.Constraint]) -> None:
    """Minimise the objective and stop with an error if no optimal solution is found."""
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"The solver stopped with status: {problem.status}")


def _to_weights(variable: cp.Variable, assets: pd.Index) -> pd.Series:
    """Remove tiny negative solver values and scale the result to sum to 1."""
    values = np.clip(variable.value, 0, None)
    return pd.Series(values / values.sum(), index=assets)
