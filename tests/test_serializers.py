"""Tests for serialization utilities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from anomalyts.result import AnomalyResult
from anomalyts.serializers import result_to_csv, result_to_json


class TestResultToJson:
    """Test JSON serialization."""

    def test_returns_valid_json(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True, False]),
            scores=np.array([0.1, 5.0, 0.2]),
            method="zscore",
            parameters={"threshold": 3.0},
        )
        json_str = result_to_json(result)
        data = json.loads(json_str)
        assert data["method"] == "zscore"
        assert "anomaly_indices" in data

    def test_writes_to_file(self, tmp_path) -> None:
        result = AnomalyResult(
            anomalies=np.array([True, False]),
            scores=np.array([5.0, 0.1]),
            method="test",
        )
        path = tmp_path / "result.json"
        result_to_json(result, path=path)
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["anomaly_count"] == 1

    def test_includes_timestamps_when_available(self) -> None:
        index = pd.date_range("2025-01-01", periods=3, freq="h")
        result = AnomalyResult(
            anomalies=np.array([False, True, False]),
            scores=np.array([0.1, 5.0, 0.2]),
            method="test",
            index=index,
        )
        json_str = result_to_json(result)
        data = json.loads(json_str)
        assert "anomaly_timestamps" in data


class TestResultToCsv:
    """Test CSV serialization."""

    def test_writes_csv(self, tmp_path) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True, False]),
            scores=np.array([0.1, 5.0, 0.2]),
            method="test",
        )
        path = tmp_path / "result.csv"
        result_to_csv(result, path)
        assert path.exists()
        df = pd.read_csv(path)
        assert "anomaly" in df.columns
        assert "score" in df.columns
        assert len(df) == 3
