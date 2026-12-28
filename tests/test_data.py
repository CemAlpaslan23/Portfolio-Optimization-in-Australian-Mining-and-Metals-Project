import numpy as np
import pandas as pd
import pytest

from portfolio_optimisation import data


def test_daily_returns_skip_days_with_missing_prices():
    """Check that a gap gives one return across the gap, not a made-up zero."""
    prices = pd.DataFrame({"A": [100.0, np.nan, 110.0], "B": [10.0, 11.0, 12.0]})
    result = data.daily_returns(prices)
    assert len(result) == 1
    assert result.iloc[0].to_list() == pytest.approx([0.1, 0.2])


def test_split_keeps_the_periods_apart(returns):
    """Check that all training days come before all test days."""
    train, test = data.split(returns, "2023-06-01")
    assert train.index.max() < pd.Timestamp("2023-06-01") <= test.index.min()
    assert len(train) + len(test) == len(returns)


def test_load_uses_the_saved_file(tmp_path, monkeypatch):
    """Check that saved data is read without a new download."""

    def fail(data_dir):
        """Fail the test if a download is attempted."""
        raise AssertionError("download was called")

    monkeypatch.setattr(data, "download", fail)
    (tmp_path / "prices.csv").write_text("Date,A\n2024-01-02,1.5\n")
    assert data.load("prices", tmp_path)["A"].to_list() == [1.5]


def test_download_reports_missing_tickers(tmp_path, monkeypatch):
    """Check that a failed download stops with an error and saves nothing."""
    monkeypatch.setattr(data.yf, "download", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(RuntimeError, match="BHP.AX"):
        data.download(tmp_path)
    assert not list(tmp_path.iterdir())
