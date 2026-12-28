"""Run the whole analysis: python -m portfolio_optimisation"""

import argparse
import json
from pathlib import Path

import pandas as pd

from portfolio_optimisation import data, models, plots
from portfolio_optimisation.backtest import performance, portfolio_returns

RESULTS = Path("results")
BENCHMARK_NAME = "ASX 200 ETF"

# Investor view for Black-Litterman: Liontown returns 26% per year more than gold.
VIEW = {"winner": "LTR.AX", "loser": "GOLD.AX", "outperformance": 0.26}


def build_portfolios(returns: pd.DataFrame) -> pd.DataFrame:
    """Return the weights of every portfolio, one column per model."""
    return pd.DataFrame(
        {
            "Maximum Sharpe": models.max_sharpe(returns),
            "Minimum volatility": models.min_volatility(returns),
            "Risk parity": models.risk_parity(returns),
            "Black-Litterman": models.black_litterman(returns, **VIEW),
            "Minimum CVaR": models.min_cvar(returns),
            "Equal weight": models.equal_weight(returns),
        }
    )


def returns_by_portfolio(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Return the daily returns of every portfolio and the benchmark."""
    result = weights.apply(portfolio_returns, returns=returns)
    result[BENCHMARK_NAME] = returns[data.BENCHMARK]
    return result


def main() -> None:
    """Choose weights on the training period, test them later, and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="download the prices again")
    if parser.parse_args().refresh:
        data.download()

    train, test = data.split(data.daily_returns(data.load("prices")))
    train_assets = train[list(data.ASSETS)]
    weights = build_portfolios(train_assets)
    train_returns = returns_by_portfolio(weights, train)
    test_returns = returns_by_portfolio(weights, test)
    train_results = pd.DataFrame(train_returns.apply(performance).to_dict()).T
    test_results = pd.DataFrame(test_returns.apply(performance).to_dict()).T

    RESULTS.mkdir(exist_ok=True)
    summary = {
        "train_period": [str(train.index[0].date()), str(train.index[-1].date())],
        "test_period": [str(test.index[0].date()), str(test.index[-1].date())],
        "weights": weights.round(4).to_dict(),
        "train": train_results.round(4).to_dict("index"),
        "test": test_results.round(4).to_dict("index"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plots.plot_weights(weights.drop(columns="Equal weight"), RESULTS / "weights.png")
    plots.plot_frontier(train_assets, RESULTS / "efficient_frontier.png")
    plots.plot_sharpe(
        train_results["sharpe_ratio"], test_results["sharpe_ratio"], RESULTS / "sharpe.png"
    )
    plots.plot_growth(test_returns, BENCHMARK_NAME, RESULTS / "growth.png")

    print("Weights\n", weights.round(3).to_string(), sep="")
    print("\nTest period\n", test_results.round(3).to_string(), sep="")


if __name__ == "__main__":
    main()
