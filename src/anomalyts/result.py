"""Anomaly detection result container and summary utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Container for anomaly detection results.

    Attributes:
        anomalies: Boolean mask where True indicates an anomaly.
        scores: Numeric anomaly scores for each data point.
        method: Name of the detection method used.
        parameters: Dictionary of method parameters.
        index: Original index from the input data, if available.
    """

    anomalies: np.ndarray
    scores: np.ndarray
    method: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    index: Optional[pd.Index] = None

    @property
    def count(self) -> int:
        """Number of detected anomalies."""
        return int(np.sum(self.anomalies))

    @property
    def fraction(self) -> float:
        """Fraction of data points that are anomalies."""
        if len(self.anomalies) == 0:
            return 0.0
        return float(np.mean(self.anomalies))

    @property
    def anomaly_indices(self) -> np.ndarray:
        """Integer indices of anomalous points."""
        return np.where(self.anomalies)[0]

    def summary(self) -> Dict[str, Any]:
        """Return a summary dictionary of the result."""
        return {
            "method": self.method,
            "parameters": self.parameters,
            "total_points": len(self.anomalies),
            "anomaly_count": self.count,
            "anomaly_fraction": round(self.fraction, 6),
            "score_mean": float(np.nanmean(self.scores)) if len(self.scores) > 0 else None,
            "score_std": float(np.nanstd(self.scores)) if len(self.scores) > 0 else None,
            "score_max": float(np.nanmax(self.scores)) if len(self.scores) > 0 else None,
        }

    def to_series(self) -> pd.Series:
        """Return anomalies as a pandas Series."""
        idx = self.index if self.index is not None else pd.RangeIndex(len(self.anomalies))
        return pd.Series(self.anomalies, index=idx, name=f"anomaly_{self.method}")

    def to_dataframe(self) -> pd.DataFrame:
        """Return full results as a DataFrame."""
        idx = self.index if self.index is not None else pd.RangeIndex(len(self.anomalies))
        return pd.DataFrame(
            {
                "anomaly": self.anomalies,
                "score": self.scores,
            },
            index=idx,
        )

    def __repr__(self) -> str:
        return (
            f"AnomalyResult(method={self.method!r}, "
            f"anomalies={self.count}/{len(self.anomalies)}, "
            f"fraction={self.fraction:.4f})"
        )


@dataclass
class ConsensusResult:
    """Container for multi-method consensus results.

    Attributes:
        individual_results: List of AnomalyResult from each method.
        consensus_anomalies: Boolean mask — True where >= min_agreement methods agree.
        vote_counts: Integer array of how many methods flagged each point.
        min_agreement: Minimum number of methods required to flag a point.
    """

    individual_results: List[AnomalyResult]
    consensus_anomalies: np.ndarray
    vote_counts: np.ndarray
    min_agreement: int
    index: Optional[pd.Index] = None

    @property
    def count(self) -> int:
        """Number of consensus anomalies."""
        return int(np.sum(self.consensus_anomalies))

    @property
    def fraction(self) -> float:
        """Fraction of consensus anomalies."""
        if len(self.consensus_anomalies) == 0:
            return 0.0
        return float(np.mean(self.consensus_anomalies))

    @property
    def methods(self) -> List[str]:
        """Names of methods used."""
        return [r.method for r in self.individual_results]

    def summary(self) -> Dict[str, Any]:
        """Return a summary dictionary."""
        return {
            "methods": self.methods,
            "min_agreement": self.min_agreement,
            "total_points": len(self.consensus_anomalies),
            "consensus_anomaly_count": self.count,
            "consensus_anomaly_fraction": round(self.fraction, 6),
            "per_method": {r.method: r.summary() for r in self.individual_results},
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Return full results as a DataFrame."""
        idx = self.index if self.index is not None else pd.RangeIndex(len(self.consensus_anomalies))
        data: Dict[str, Any] = {"consensus": self.consensus_anomalies, "votes": self.vote_counts}
        for r in self.individual_results:
            data[f"anomaly_{r.method}"] = r.anomalies
            data[f"score_{r.method}"] = r.scores
        return pd.DataFrame(data, index=idx)

    def __repr__(self) -> str:
        return (
            f"ConsensusResult(methods={self.methods}, "
            f"consensus={self.count}/{len(self.consensus_anomalies)}, "
            f"min_agreement={self.min_agreement})"
        )
