"""Tests for seasonal decomposition anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomalyts.methods.seasonal import _estimate_period, seasonal_detect


class TestEstimatePeriod:
    """Test period auto-detection."""

    def test_detects_known_period(self) -> None:
        np.random.seed(42)
        t = np.arange(500)
        data = pd.Series(np.sin(2 * np.pi * t / 50) + np.random.normal(0, 0.1, 500))
        period = _estimate_period(data)
        # Should be close to 50
        assert 40 <= period <= 60

    def test_no_period_returns_1(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(0, 1, 100))
        period = _estimate_period(data)
        # Random data: likely returns 1 or small value
        assert period >= 1

    def test_short_series(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        period = _estimate_period(data)
        assert period >= 1


class TestSeasonalDetect:
    """Test seasonal anomaly detection."""

    def test_detects_anomaly_in_seasonal_data(
        self, seasonal_series, seasonal_anomaly_indices
    ) -> None:
        result = seasonal_detect(seasonal_series, period=24, threshold=3.0)
        assert result.method == "seasonal"
        assert result.count > 0
        detected = set(result.anomaly_indices.tolist())
        injected = set(seasonal_anomaly_indices)
        assert len(detected & injected) >= 2

    def test_auto_period_detection(self, seasonal_series) -> None:
        # Don't specify period — should auto-detect
        result = seasonal_detect(seasonal_series, period=None, threshold=3.0)
        assert result.count > 0
        assert "period" in result.parameters

    def test_short_series_graceful(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        result = seasonal_detect(data, threshold=3.0)
        assert result.count == 0

    def test_threshold_sensitivity(self, seasonal_series) -> None:
        result_low = seasonal_detect(seasonal_series, period=24, threshold=2.0)
        result_high = seasonal_detect(seasonal_series, period=24, threshold=5.0)
        assert result_low.count >= result_high.count

    def test_parameters_recorded(self, seasonal_series) -> None:
        result = seasonal_detect(seasonal_series, period=24, threshold=2.5)
        assert result.parameters["period"] == 24
        assert result.parameters["threshold"] == 2.5
