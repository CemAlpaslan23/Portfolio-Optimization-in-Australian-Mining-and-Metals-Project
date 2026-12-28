"""Measure how a portfolio performed."""

import numpy as np
import pandas as pd

from portfolio_optimisation.models import RISK_FREE_RATE, TRADING_DAYS


def portfolio_returns(weights: pd.Series, returns: pd.DataFrame) -> pd.Series:
    """Return daily portfolio returns, rebalancing to the given weights every day."""
    return returns[weights.index] @ weights


def growth(returns: pd.Series) -> pd.Series:
    """Return the value over time of 1 dollar invested before the first day."""
    return (1 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    """Return the largest fall from a previous peak, as a fraction of that peak."""
    value = growth(returns)
    peak = value.cummax().clip(lower=1)
    return float((1 - value / peak).max())


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Return the average daily loss on the worst days."""
    worst = int(np.ceil(round((1 - confidence) * len(returns), 6)))
    return float(-returns.nsmallest(worst).mean())


def performance(returns: pd.Series) -> dict[str, float]:
    """Summarise daily returns. Return, volatility and Sharpe ratio are per year."""
    annual_return = returns.mean() * TRADING_DAYS
    volatility = returns.std() * np.sqrt(TRADING_DAYS)
    return {
        "annual_return": float(annual_return),
        "annual_volatility": float(volatility),
        "sharpe_ratio": float((annual_return - RISK_FREE_RATE) / volatility),
        "max_drawdown": max_drawdown(returns),
        "daily_cvar_95": cvar(returns),
    }
