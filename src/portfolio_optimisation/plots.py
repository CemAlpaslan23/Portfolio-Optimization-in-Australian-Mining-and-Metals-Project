"""Charts of the portfolios and their results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from portfolio_optimisation import models
from portfolio_optimisation.backtest import growth

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#898781"


def plot_weights(weights: pd.DataFrame, path: Path) -> None:
    """Draw one bar chart of asset weights per portfolio."""
    fig, axes = plt.subplots(1, weights.shape[1], figsize=(13, 4.8), sharex=True, sharey=True)
    for ax, name in zip(axes, weights.columns, strict=True):
        bars = ax.barh(weights.index, weights[name], color=BLUE, height=0.7)
        labels = [f"{w:.0%}" if w >= 0.005 else "" for w in weights[name]]
        ax.bar_label(bars, labels, padding=3, fontsize=8)
        ax.set_title(name, loc="left", fontsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(0, weights.to_numpy().max() * 1.2)
    axes[0].invert_yaxis()
    fig.suptitle("Portfolio weights chosen on 2021–2023 data", x=0.01, ha="left")
    _save(fig, path)


def plot_frontier(returns: pd.DataFrame, path: Path) -> None:
    """Draw the efficient frontier, the single assets and the two main portfolios."""
    mean = models.annual_mean(returns)
    covariance = models.annual_covariance(returns)
    lowest = models.min_volatility(returns)
    best = models.max_sharpe(returns)

    targets = np.linspace(lowest @ mean, mean.max() * 0.999, 40)
    frontier = [models.min_volatility(returns, target) for target in targets]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        [_volatility(w, covariance) for w in frontier],
        [w @ mean for w in frontier],
        color=BLUE,
        linewidth=2,
    )
    asset_volatility = np.sqrt(np.diag(covariance))
    ax.scatter(asset_volatility, mean, color=GRAY, s=36)
    for ticker, x, y in zip(mean.index, asset_volatility, mean, strict=True):
        ax.annotate(ticker, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
    for name, weights in (("Maximum Sharpe", best), ("Minimum volatility", lowest)):
        point = (_volatility(weights, covariance), weights @ mean)
        ax.scatter(*point, color=ORANGE, s=70, zorder=3)
        ax.annotate(name, point, xytext=(10, -5), textcoords="offset points")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Volatility per year")
    ax.set_ylabel("Average return per year")
    ax.set_title("Efficient frontier, 2021–2023", loc="left")
    _format(ax)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    _save(fig, path)


def plot_sharpe(train: pd.Series, test: pd.Series, path: Path) -> None:
    """Compare each portfolio's Sharpe ratio in the training and test periods."""
    rows = np.arange(len(train))
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, values, color, label in (
        (-0.2, train, GRAY, "2021–2023 (used to choose the weights)"),
        (0.2, test, BLUE, "2024–2025 (test)"),
    ):
        bars = ax.barh(rows + offset, values, height=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_yticks(rows, train.index)
    ax.invert_yaxis()
    ax.margins(x=0.1)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Sharpe ratio")
    ax.set_title("Sharpe ratio in the training and test periods", loc="left", pad=28)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def plot_growth(returns: pd.DataFrame, benchmark: str, path: Path) -> None:
    """Draw the growth of 1 dollar for each portfolio next to the benchmark."""
    names = [name for name in returns.columns if name != benchmark]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names, strict=True):
        ax.plot(growth(returns[benchmark]), color=GRAY, linewidth=1.5, label=benchmark)
        ax.plot(growth(returns[name]), color=BLUE, linewidth=2, label="Portfolio")
        ax.set_title(name, loc="left", fontsize=10)
        ax.tick_params(axis="x", rotation=45)
        _format(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Value of $1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="upper right", frameon=False)
    fig.suptitle("Growth of $1 in the test period", x=0.01, ha="left")
    _save(fig, path)


def _volatility(weights: pd.Series, covariance: pd.DataFrame) -> float:
    """Return the annual volatility of a portfolio."""
    return float(np.sqrt(weights @ covariance @ weights))


def _format(ax: plt.Axes) -> None:
    """Remove the outer frame and add a light grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> None:
    """Write the figure to a file and close it."""
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
