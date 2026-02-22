"""Tests for Z-score anomaly detection methods."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomalyts.methods.zscore import rolling_zscore_detect, zscore_detect


class TestZscoreDetect:
    """Test global Z-score detection."""

    def test_detects_known_anomaly(self) -> None:
        data = pd.Series([10.0] * 100 + [1000.0] + [10.0] * 100)
        result = zscore_detect(data, threshold=3.0)
        assert result.anomalies[100] is np.bool_(True)
        assert result.method == "zscore"

    def test_threshold_parameter(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(0, 1, 1000))
        # Lower threshold = more anomalies
        result_low = zscore_detect(data, threshold=2.0)
        result_high = zscore_detect(data, threshold=4.0)
        assert result_low.count >= result_high.count

    def test_result_scores_are_absolute_zscores(self) -> None:
        data = pd.Series([0.0, 0.0, 0.0, 0.0, 10.0])
        result = zscore_detect(data, threshold=1.0)
        # All scores should be >= 0 (absolute values)
        assert np.all(result.scores[~np.isnan(result.scores)] >= 0)

    def test_constant_data_no_anomalies(self) -> None:
        data = pd.Series([5.0] * 100)
        result = zscore_detect(data)
        assert result.count == 0

    def test_nan_values_not_anomalies(self) -> None:
        data = pd.Series([1.0, 2.0, np.nan, 1.0, 100.0])
        result = zscore_detect(data, threshold=2.0)
        assert result.anomalies[2] is np.bool_(False)

    def test_preserves_index(self) -> None:
        index = pd.date_range("2025-01-01", periods=5, freq="h")
        data = pd.Series([1.0, 1.0, 1.0, 1.0, 100.0], index=index)
        result = zscore_detect(data)
        assert result.index is not None
        pd.testing.assert_index_equal(result.index, index)

    def test_parameters_recorded(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        result = zscore_detect(data, threshold=2.5)
        assert result.parameters["threshold"] == 2.5


class TestRollingZscoreDetect:
    """Test rolling window Z-score detection."""

    def test_detects_local_anomaly(self) -> None:
        # Create data with a sudden spike after a stable period
        data = pd.Series([10.0] * 50 + [100.0] + [10.0] * 50)
        result = rolling_zscore_detect(data, window=20, threshold=3.0)
        assert result.anomalies[50] is np.bool_(True)

    def test_window_parameter_affects_detection(self) -> None:
        """Verify different window sizes produce different detection results."""
        np.random.seed(42)
        data = pd.Series(np.random.normal(0, 1, 500))
        data.iloc[250] = 50.0  # Inject spike
        result_small = rolling_zscore_detect(data, window=10, threshold=2.0)
        result_large = rolling_zscore_detect(data, window=100, threshold=2.0)
        # Both should detect the spike (lowered threshold for small window)
        assert result_small.anomalies[250]
        assert result_large.anomalies[250]
        # Scores should differ due to different window contexts
        assert result_small.scores[250] != result_large.scores[250]

    def test_early_points_are_nan(self) -> None:
        data = pd.Series([1.0] * 100)
        result = rolling_zscore_detect(data, window=50, min_periods=50)
        # First 49 points should have NaN scores (not enough history)
        assert np.isnan(result.scores[0])

    def test_parameters_recorded(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = rolling_zscore_detect(data, window=3, threshold=2.0, min_periods=2)
        assert result.parameters["window"] == 3
        assert result.parameters["threshold"] == 2.0
        assert result.parameters["min_periods"] == 2

    def test_method_name(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        result = rolling_zscore_detect(data, window=2)
        assert result.method == "rolling_zscore"
