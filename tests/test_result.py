"""Tests for AnomalyResult and ConsensusResult."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomalyts.result import AnomalyResult, ConsensusResult


class TestAnomalyResult:
    """Test AnomalyResult dataclass."""

    def test_count(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True, False, True, False]),
            scores=np.array([0.1, 5.0, 0.2, 4.0, 0.3]),
            method="test",
        )
        assert result.count == 2

    def test_fraction(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([True, True, False, False]),
            scores=np.array([5.0, 4.0, 0.1, 0.2]),
            method="test",
        )
        assert result.fraction == 0.5

    def test_fraction_empty(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([], dtype=bool),
            scores=np.array([]),
            method="test",
        )
        assert result.fraction == 0.0

    def test_anomaly_indices(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True, False, True]),
            scores=np.array([0.1, 5.0, 0.2, 4.0]),
            method="test",
        )
        np.testing.assert_array_equal(result.anomaly_indices, [1, 3])

    def test_summary(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True, False]),
            scores=np.array([0.1, 5.0, 0.2]),
            method="zscore",
            parameters={"threshold": 3.0},
        )
        s = result.summary()
        assert s["method"] == "zscore"
        assert s["anomaly_count"] == 1
        assert s["total_points"] == 3

    def test_to_series(self) -> None:
        index = pd.date_range("2025-01-01", periods=3, freq="h")
        result = AnomalyResult(
            anomalies=np.array([False, True, False]),
            scores=np.array([0.1, 5.0, 0.2]),
            method="test",
            index=index,
        )
        s = result.to_series()
        assert isinstance(s, pd.Series)
        assert len(s) == 3
        pd.testing.assert_index_equal(s.index, index)

    def test_to_dataframe(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([False, True]),
            scores=np.array([0.1, 5.0]),
            method="test",
        )
        df = result.to_dataframe()
        assert "anomaly" in df.columns
        assert "score" in df.columns
        assert len(df) == 2

    def test_repr(self) -> None:
        result = AnomalyResult(
            anomalies=np.array([True, False, False]),
            scores=np.array([5.0, 0.1, 0.2]),
            method="zscore",
        )
        r = repr(result)
        assert "AnomalyResult" in r
        assert "zscore" in r


class TestConsensusResult:
    """Test ConsensusResult."""

    def test_basic_consensus(self) -> None:
        r1 = AnomalyResult(
            anomalies=np.array([True, True, False]),
            scores=np.array([5.0, 4.0, 0.1]),
            method="zscore",
        )
        r2 = AnomalyResult(
            anomalies=np.array([True, False, False]),
            scores=np.array([4.0, 0.2, 0.1]),
            method="iqr",
        )
        consensus = ConsensusResult(
            individual_results=[r1, r2],
            consensus_anomalies=np.array([True, False, False]),
            vote_counts=np.array([2, 1, 0]),
            min_agreement=2,
        )
        assert consensus.count == 1
        assert consensus.methods == ["zscore", "iqr"]

    def test_consensus_summary(self) -> None:
        r1 = AnomalyResult(
            anomalies=np.array([True, False]),
            scores=np.array([5.0, 0.1]),
            method="zscore",
        )
        consensus = ConsensusResult(
            individual_results=[r1],
            consensus_anomalies=np.array([True, False]),
            vote_counts=np.array([1, 0]),
            min_agreement=1,
        )
        s = consensus.summary()
        assert "methods" in s
        assert "per_method" in s

    def test_consensus_repr(self) -> None:
        consensus = ConsensusResult(
            individual_results=[],
            consensus_anomalies=np.array([False]),
            vote_counts=np.array([0]),
            min_agreement=1,
        )
        assert "ConsensusResult" in repr(consensus)
