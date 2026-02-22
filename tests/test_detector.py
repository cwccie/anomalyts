"""Tests for the main AnomalyDetector class."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anomalyts.detector import AnomalyDetector
from anomalyts.maintenance import MaintenanceWindowManager
from anomalyts.result import AnomalyResult, ConsensusResult


class TestAnomalyDetectorInit:
    """Test AnomalyDetector initialization and data validation."""

    def test_init_with_series(self, normal_series: pd.Series) -> None:
        detector = AnomalyDetector(normal_series)
        assert len(detector.series) == 1000

    def test_init_with_single_column_df(self, single_column_df: pd.DataFrame) -> None:
        detector = AnomalyDetector(single_column_df)
        assert len(detector.series) == 1000

    def test_init_with_multi_column_df_raises(self, multi_column_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="exactly 1 column"):
            AnomalyDetector(multi_column_df)

    def test_init_with_invalid_type_raises(self) -> None:
        with pytest.raises(TypeError, match="Expected pandas"):
            AnomalyDetector([1, 2, 3])  # type: ignore

    def test_repr(self, normal_series: pd.Series) -> None:
        detector = AnomalyDetector(normal_series)
        assert "AnomalyDetector" in repr(detector)
        assert "1000" in repr(detector)


class TestDetect:
    """Test individual detection methods via the detector."""

    def test_zscore_detects_anomalies(
        self, series_with_anomalies: pd.Series, anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect(method="zscore", threshold=3.0)

        assert isinstance(result, AnomalyResult)
        assert result.method == "zscore"
        assert result.count > 0
        # Should detect at least 3 of the 5 injected anomalies
        detected = set(result.anomaly_indices.tolist())
        injected = set(anomaly_indices)
        assert len(detected & injected) >= 3

    def test_iqr_detects_anomalies(
        self, series_with_anomalies: pd.Series, anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect(method="iqr", multiplier=1.5)

        assert result.method == "iqr"
        assert result.count > 0
        detected = set(result.anomaly_indices.tolist())
        injected = set(anomaly_indices)
        assert len(detected & injected) >= 3

    def test_rolling_zscore_detects_anomalies(
        self, series_with_anomalies: pd.Series, anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect(method="rolling_zscore", window=50, threshold=3.0)

        assert result.method == "rolling_zscore"
        assert result.count > 0
        detected = set(result.anomaly_indices.tolist())
        injected = set(anomaly_indices)
        assert len(detected & injected) >= 3

    def test_percentile_detects_anomalies(
        self, series_with_anomalies: pd.Series, anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect(method="percentile", lower_percentile=1.0, upper_percentile=99.0)

        assert result.method == "percentile"
        assert result.count > 0
        detected = set(result.anomaly_indices.tolist())
        injected = set(anomaly_indices)
        assert len(detected & injected) >= 3

    def test_seasonal_detects_anomalies(
        self, seasonal_series: pd.Series, seasonal_anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(seasonal_series)
        result = detector.detect(method="seasonal", period=24, threshold=3.0)

        assert result.method == "seasonal"
        assert result.count > 0
        detected = set(result.anomaly_indices.tolist())
        injected = set(seasonal_anomaly_indices)
        assert len(detected & injected) >= 2

    def test_invalid_method_raises(self, normal_series: pd.Series) -> None:
        detector = AnomalyDetector(normal_series)
        with pytest.raises(ValueError, match="Unknown method"):
            detector.detect(method="nonexistent")

    def test_detects_nothing_on_normal_data(self, normal_series: pd.Series) -> None:
        detector = AnomalyDetector(normal_series)
        result = detector.detect(method="zscore", threshold=5.0)
        # Very high threshold on normal data should find very few or no anomalies
        assert result.fraction < 0.02

    def test_constant_series_no_anomalies(self, constant_series: pd.Series) -> None:
        detector = AnomalyDetector(constant_series)
        result = detector.detect(method="zscore")
        assert result.count == 0


class TestDetectAll:
    """Test consensus detection."""

    def test_detect_all_returns_consensus(
        self, series_with_anomalies: pd.Series, anomaly_indices: list[int]
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect_all(min_agreement=2)

        assert isinstance(result, ConsensusResult)
        assert len(result.individual_results) == 4  # default: 4 methods
        assert result.count > 0

        # Consensus should still find the most extreme anomalies
        detected = set(np.where(result.consensus_anomalies)[0].tolist())
        injected = set(anomaly_indices)
        assert len(detected & injected) >= 2

    def test_detect_all_with_specific_methods(
        self, series_with_anomalies: pd.Series
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect_all(methods=["zscore", "iqr"], min_agreement=2)
        assert len(result.individual_results) == 2
        assert set(result.methods) == {"zscore", "iqr"}

    def test_detect_all_min_agreement_too_high(
        self, series_with_anomalies: pd.Series
    ) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        with pytest.raises(ValueError, match="min_agreement"):
            detector.detect_all(methods=["zscore"], min_agreement=2)

    def test_consensus_summary(self, series_with_anomalies: pd.Series) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect_all(min_agreement=2)
        summary = result.summary()

        assert "methods" in summary
        assert "consensus_anomaly_count" in summary
        assert "per_method" in summary

    def test_consensus_to_dataframe(self, series_with_anomalies: pd.Series) -> None:
        detector = AnomalyDetector(series_with_anomalies)
        result = detector.detect_all(min_agreement=2)
        df = result.to_dataframe()

        assert "consensus" in df.columns
        assert "votes" in df.columns
        assert len(df) == len(series_with_anomalies)


class TestMaintenanceIntegration:
    """Test that maintenance windows integrate with detection."""

    def test_maintenance_masks_anomalies(
        self,
        series_with_anomalies: pd.Series,
        maintenance_windows,
        anomaly_indices: list[int],
    ) -> None:
        maint = MaintenanceWindowManager(maintenance_windows)
        detector = AnomalyDetector(series_with_anomalies, maintenance=maint)

        result_with_maint = detector.detect(method="zscore", threshold=3.0)

        # Without maintenance — verify that with-maintenance detector masks those points

        # Anomalies at indices 50 and 150 should be masked (NaN -> not flagged)
        # So with maintenance should have fewer anomalies at those positions
        assert 50 not in result_with_maint.anomaly_indices
        assert 150 not in result_with_maint.anomaly_indices
