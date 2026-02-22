"""Tests for percentile-based anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anomalyts.methods.percentile import percentile_detect


class TestPercentileDetect:
    """Test percentile detection method."""

    def test_detects_extreme_values(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(100, 5, 1000))
        data.iloc[500] = 200.0  # Very high
        data.iloc[600] = 0.0  # Very low
        result = percentile_detect(data, lower_percentile=1.0, upper_percentile=99.0)

        assert result.method == "percentile"
        assert result.anomalies[500] is np.bool_(True)
        assert result.anomalies[600] is np.bool_(True)

    def test_percentile_range_validation(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Invalid percentile"):
            percentile_detect(data, lower_percentile=50.0, upper_percentile=50.0)

    def test_percentile_out_of_range(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Invalid percentile"):
            percentile_detect(data, lower_percentile=-1.0, upper_percentile=99.0)

    def test_wider_range_fewer_anomalies(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(50, 10, 500))
        result_tight = percentile_detect(data, lower_percentile=5.0, upper_percentile=95.0)
        result_wide = percentile_detect(data, lower_percentile=0.5, upper_percentile=99.5)
        assert result_tight.count >= result_wide.count

    def test_parameters_contain_thresholds(self) -> None:
        data = pd.Series(np.arange(100, dtype=float))
        result = percentile_detect(data, lower_percentile=5.0, upper_percentile=95.0)
        assert "lower_threshold" in result.parameters
        assert "upper_threshold" in result.parameters

    def test_nan_handling(self) -> None:
        data = pd.Series([1.0, np.nan, 2.0, 3.0, 100.0])
        result = percentile_detect(data, lower_percentile=1.0, upper_percentile=99.0)
        assert result.anomalies[1] is np.bool_(False)

    def test_all_nan(self) -> None:
        data = pd.Series([np.nan, np.nan, np.nan])
        result = percentile_detect(data)
        assert result.count == 0

    def test_scores_nonnegative(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(0, 1, 200))
        result = percentile_detect(data)
        valid = result.scores[~np.isnan(result.scores)]
        assert np.all(valid >= 0)
