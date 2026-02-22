"""Shared test fixtures for anomalyts tests."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def normal_series() -> pd.Series:
    """Normal distribution series (1000 points, mean=100, std=5) with no anomalies."""
    np.random.seed(42)
    data = np.random.normal(loc=100.0, scale=5.0, size=1000)
    index = pd.date_range("2025-01-01", periods=1000, freq="h")
    return pd.Series(data, index=index, name="cpu_usage")


@pytest.fixture
def series_with_anomalies() -> pd.Series:
    """Normal series with 5 known injected anomalies at specific positions."""
    np.random.seed(42)
    data = np.random.normal(loc=100.0, scale=5.0, size=500)
    # Inject clear anomalies (far from the mean)
    anomaly_indices = [50, 150, 250, 350, 450]
    anomaly_values = [200.0, 0.0, 180.0, 10.0, 250.0]
    for idx, val in zip(anomaly_indices, anomaly_values):
        data[idx] = val
    index = pd.date_range("2025-01-01", periods=500, freq="h")
    return pd.Series(data, index=index, name="cpu_usage")


@pytest.fixture
def anomaly_indices() -> list[int]:
    """The known anomaly positions matching series_with_anomalies."""
    return [50, 150, 250, 350, 450]


@pytest.fixture
def seasonal_series() -> pd.Series:
    """Seasonal series with daily pattern (period=24) and 3 injected anomalies."""
    np.random.seed(42)
    n = 720  # 30 days of hourly data
    t = np.arange(n)
    # Daily seasonal pattern: base=50, amplitude=20, period=24h
    seasonal = 50 + 20 * np.sin(2 * np.pi * t / 24)
    noise = np.random.normal(0, 2, n)
    data = seasonal + noise
    # Inject anomalies
    data[100] = 150.0  # Way above seasonal peak
    data[300] = -20.0  # Way below seasonal trough
    data[500] = 130.0  # Significant deviation
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.Series(data, index=index, name="temperature")


@pytest.fixture
def seasonal_anomaly_indices() -> list[int]:
    """Known anomaly positions in seasonal_series."""
    return [100, 300, 500]


@pytest.fixture
def series_with_nans() -> pd.Series:
    """Series containing NaN values."""
    np.random.seed(42)
    data = np.random.normal(loc=50.0, scale=3.0, size=200)
    data[10] = np.nan
    data[50] = np.nan
    data[100] = np.nan
    data[190] = 200.0  # anomaly
    index = pd.date_range("2025-06-01", periods=200, freq="h")
    return pd.Series(data, index=index, name="memory_pct")


@pytest.fixture
def constant_series() -> pd.Series:
    """All-constant series (edge case)."""
    data = np.full(100, 42.0)
    return pd.Series(data, name="constant")


@pytest.fixture
def short_series() -> pd.Series:
    """Very short series (3 points)."""
    return pd.Series([1.0, 2.0, 100.0], name="short")


@pytest.fixture
def maintenance_windows() -> list[tuple[datetime, datetime]]:
    """Sample maintenance windows matching series_with_anomalies timeframe."""
    return [
        # First window covers index 48-52 (includes anomaly at index 50)
        (datetime(2025, 1, 3, 0, 0), datetime(2025, 1, 3, 4, 0)),
        # Second window covers index 148-152 (includes anomaly at index 150)
        (datetime(2025, 1, 7, 4, 0), datetime(2025, 1, 7, 8, 0)),
    ]


@pytest.fixture
def single_column_df(normal_series: pd.Series) -> pd.DataFrame:
    """A single-column DataFrame."""
    return normal_series.to_frame()


@pytest.fixture
def multi_column_df() -> pd.DataFrame:
    """A multi-column DataFrame."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "cpu": np.random.normal(50, 10, n),
            "memory": np.random.normal(70, 5, n),
            "disk": np.random.normal(40, 8, n),
        }
    )


@pytest.fixture
def csv_file(tmp_path, series_with_anomalies: pd.Series) -> str:
    """Write series to a CSV file and return the path."""
    path = tmp_path / "test_data.csv"
    df = series_with_anomalies.to_frame()
    df.index.name = "timestamp"
    df.to_csv(path)
    return str(path)


@pytest.fixture
def csv_file_no_dates(tmp_path) -> str:
    """CSV file without date index."""
    np.random.seed(42)
    data = np.random.normal(100, 5, 200)
    data[50] = 300.0
    data[150] = -50.0
    path = tmp_path / "test_nodate.csv"
    pd.DataFrame({"value": data}).to_csv(path, index=False)
    return str(path)
