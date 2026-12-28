"""Download, store and prepare the market data."""

from pathlib import Path

import pandas as pd
import yfinance as yf

ASSETS = {
    "BHP.AX": "BHP (iron ore, copper)",
    "EVN.AX": "Evolution Mining (gold)",
    "FMG.AX": "Fortescue (iron ore)",
    "GOLD.AX": "Global X Physical Gold ETF",
    "IGO.AX": "IGO (nickel, lithium)",
    "LTR.AX": "Liontown (lithium)",
    "NST.AX": "Northern Star (gold)",
    "PLS.AX": "Pilbara Minerals (lithium)",
    "RIO.AX": "Rio Tinto (iron ore, aluminium)",
    "SFR.AX": "Sandfire (copper)",
    "SVL.AX": "Silver Mines (silver)",
}
BENCHMARK = "STW.AX"  # an ASX 200 ETF; its adjusted price includes dividends, like the stocks

START = "2021-01-01"
END = "2025-05-23"  # not included
TEST_START = "2024-01-01"

DATA_DIR = Path("data")


def download(data_dir: Path = DATA_DIR) -> None:
    """Download daily adjusted prices and volumes from Yahoo Finance and save them as CSV files."""
    tickers = [*ASSETS, BENCHMARK]
    raw = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)
    missing = [t for t in tickers if raw.empty or raw["Close"][t].isna().all()]
    if missing:
        raise RuntimeError(f"No data downloaded for: {', '.join(missing)}")
    data_dir.mkdir(parents=True, exist_ok=True)
    raw["Close"][tickers].to_csv(data_dir / "prices.csv")
    raw["Volume"][tickers].to_csv(data_dir / "volumes.csv")


def load(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load "prices" or "volumes", downloading the data first if it is not there yet."""
    path = data_dir / f"{name}.csv"
    if not path.exists():
        download(data_dir)
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return simple daily returns, using only days on which every asset has a price."""
    return prices.dropna().pct_change().dropna()


def split(returns: pd.DataFrame, test_start: str = TEST_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split returns by date into a training period and a later test period."""
    cutoff = pd.Timestamp(test_start)
    return returns[returns.index < cutoff], returns[returns.index >= cutoff]
