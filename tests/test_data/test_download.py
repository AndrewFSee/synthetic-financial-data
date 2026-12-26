"""Tests for data download module."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from synfin.cli import download as download_cli
from synfin.data.download import download_ohlcv, load_ohlcv


@pytest.fixture
def sample_ohlcv_df():
    """Create a sample OHLCV DataFrame."""
    import numpy as np

    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
    return pd.DataFrame(
        {
            "Open": prices + np.random.randn(100) * 0.1,
            "High": prices + abs(np.random.randn(100)) * 0.5,
            "Low": prices - abs(np.random.randn(100)) * 0.5,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, 100).astype(float),
        },
        index=dates,
    )


def test_load_ohlcv_missing_file():
    """load_ohlcv returns None when file does not exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = load_ohlcv("FAKE", data_dir=tmpdir)
        assert result is None


def test_download_ohlcv_saves_parquet(sample_ohlcv_df):
    """download_ohlcv saves a parquet file when given valid mock data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("synfin.data.download.yf.download", return_value=sample_ohlcv_df):
            result = download_ohlcv(
                tickers=["AAPL"],
                start="2020-01-01",
                end="2020-12-31",
                output_dir=tmpdir,
                save_format="parquet",
            )

        assert "AAPL" in result
        assert len(result["AAPL"]) > 0
        assert (Path(tmpdir) / "AAPL_1d.parquet").exists()


def test_download_ohlcv_csv(sample_ohlcv_df):
    """download_ohlcv saves a CSV file when format='csv'."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("synfin.data.download.yf.download", return_value=sample_ohlcv_df):
            result = download_ohlcv(
                tickers=["MSFT"],
                output_dir=tmpdir,
                save_format="csv",
            )
        assert "MSFT" in result
        assert (Path(tmpdir) / "MSFT_1d.csv").exists()


def test_load_ohlcv_finds_csv(sample_ohlcv_df, tmp_path):
    """Regression: training looked for parquet only, so --format csv downloads were unusable."""
    with patch("synfin.data.download.yf.download", return_value=sample_ohlcv_df):
        download_ohlcv("AAPL", output_dir=tmp_path, save_format="csv")
    loaded = load_ohlcv("AAPL", data_dir=tmp_path)
    pd.testing.assert_frame_equal(loaded, sample_ohlcv_df, check_freq=False, check_names=False)


def test_load_ohlcv_prefers_the_most_recent_format(sample_ohlcv_df, tmp_path):
    with patch("synfin.data.download.yf.download", return_value=sample_ohlcv_df):
        download_ohlcv("AAPL", output_dir=tmp_path, save_format="parquet")
    with patch("synfin.data.download.yf.download", return_value=sample_ohlcv_df.head(10)):
        download_ohlcv("AAPL", output_dir=tmp_path, save_format="csv")
    os.utime(tmp_path / "AAPL_1d.parquet", (1, 1))
    assert len(load_ohlcv("AAPL", data_dir=tmp_path)) == 10
    assert len(load_ohlcv("AAPL", data_dir=tmp_path, file_format="parquet")) == 100


def test_download_cli_fails_if_any_ticker_fails(sample_ohlcv_df, tmp_path):
    """Regression: the command exited with status 0 even when nothing was downloaded."""

    def fake(ticker, **kwargs):
        if ticker == "BAD":
            raise RuntimeError("network down")
        return sample_ohlcv_df.copy()

    args = ["--output-dir", str(tmp_path), "--tickers", "AAPL"]
    with patch("synfin.data.download.yf.download", side_effect=fake):
        download_cli.main(args)
        with pytest.raises(SystemExit) as exc:
            download_cli.main(args + ["BAD"])
    assert exc.value.code == 1
    assert (tmp_path / "AAPL_1d.parquet").exists()
