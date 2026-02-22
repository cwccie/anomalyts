"""Tests for IQR-based anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomalyts.methods.iqr import iqr_detect


class TestIqrDetect:
    """Test IQR detection method."""

    def test_detects_outlier(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
        result = iqr_detect(data, multiplier=1.5)
        assert result.anomalies[-1] is np.bool_(True)
        assert result.method == "iqr"

    def test_multiplier_sensitivity(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(50, 5, 500))
        data.iloc[100] = 100.0
        result_tight = iqr_detect(data, multiplier=1.0)
        result_loose = iqr_detect(data, multiplier=3.0)
        assert result_tight.count >= result_loose.count

    def test_symmetric_outliers(self) -> None:
        data = pd.Series([50.0] * 100 + [-100.0, 200.0])
        result = iqr_detect(data, multiplier=1.5)
        assert result.anomalies[-1] is np.bool_(True)  # High outlier
        assert result.anomalies[-2] is np.bool_(True)  # Low outlier

    def test_parameters_contain_fences(self) -> None:
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = iqr_detect(data, multiplier=1.5)
        assert "lower_fence" in result.parameters
        assert "upper_fence" in result.parameters
        assert "iqr" in result.parameters

    def test_nan_handling(self) -> None:
        data = pd.Series([1.0, np.nan, 2.0, 3.0, 100.0])
        result = iqr_detect(data, multiplier=1.5)
        assert result.anomalies[1] is np.bool_(False)  # NaN not an anomaly

    def test_all_nan_data(self) -> None:
        data = pd.Series([np.nan, np.nan, np.nan])
        result = iqr_detect(data)
        assert result.count == 0

    def test_constant_data(self) -> None:
        data = pd.Series([42.0] * 50)
        result = iqr_detect(data)
        # IQR is 0, so no outliers (all equal to median)
        assert result.count == 0

    def test_scores_nonnegative(self) -> None:
        np.random.seed(42)
        data = pd.Series(np.random.normal(0, 1, 100))
        result = iqr_detect(data)
        valid_scores = result.scores[~np.isnan(result.scores)]
        assert np.all(valid_scores >= 0)
