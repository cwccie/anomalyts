"""Main AnomalyDetector class — unified interface for all detection methods."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from anomalyts.maintenance import MaintenanceWindowManager
from anomalyts.methods.iqr import iqr_detect
from anomalyts.methods.percentile import percentile_detect
from anomalyts.methods.seasonal import seasonal_detect
from anomalyts.methods.zscore import rolling_zscore_detect, zscore_detect
from anomalyts.result import AnomalyResult, ConsensusResult

logger = logging.getLogger(__name__)

AVAILABLE_METHODS = ("zscore", "iqr", "rolling_zscore", "percentile", "seasonal")


class AnomalyDetector:
    """Unified anomaly detector for infrastructure time series.

    Wraps multiple detection methods with a consistent API and supports
    maintenance window masking.

    Args:
        data: Input time series. Can be a pandas Series or a single-column DataFrame.
        maintenance: Optional MaintenanceWindowManager to exclude known maintenance periods.

    Example::

        import pandas as pd
        from anomalyts import AnomalyDetector

        series = pd.Series([1.0, 1.1, 0.9, 1.0, 50.0, 1.0])
        detector = AnomalyDetector(series)
        result = detector.detect(method="zscore", threshold=2.0)
        print(result.anomalies)
    """

    def __init__(
        self,
        data: Union[pd.Series, pd.DataFrame],
        maintenance: Optional[MaintenanceWindowManager] = None,
    ) -> None:
        self._series = self._validate_data(data)
        self._maintenance = maintenance
        self._prepared: Optional[pd.Series] = None

    @staticmethod
    def _validate_data(data: Union[pd.Series, pd.DataFrame]) -> pd.Series:
        """Convert input to a pandas Series."""
        if isinstance(data, pd.DataFrame):
            if data.shape[1] != 1:
                raise ValueError(
                    f"DataFrame must have exactly 1 column, got {data.shape[1]}. "
                    "Pass a specific column as a Series instead."
                )
            return data.iloc[:, 0].copy()
        elif isinstance(data, pd.Series):
            return data.copy()
        else:
            raise TypeError(
                f"Expected pandas Series or single-column DataFrame, got {type(data).__name__}."
            )

    @property
    def series(self) -> pd.Series:
        """The raw input series."""
        return self._series

    @property
    def prepared_series(self) -> pd.Series:
        """The series after maintenance window masking (cached)."""
        if self._prepared is None:
            if self._maintenance and isinstance(self._series.index, pd.DatetimeIndex):
                self._prepared = self._maintenance.mask_series(self._series, fill="nan")
                n_masked = int(self._prepared.isna().sum() - self._series.isna().sum())
                logger.info("Maintenance masking: %d additional points set to NaN.", n_masked)
            else:
                self._prepared = self._series.copy()
        return self._prepared

    def detect(
        self,
        method: str = "zscore",
        **kwargs: Any,
    ) -> AnomalyResult:
        """Run anomaly detection using the specified method.

        Args:
            method: Detection method name. One of: zscore, iqr, rolling_zscore,
                    percentile, seasonal.
            **kwargs: Method-specific parameters (e.g., threshold, window, multiplier).

        Returns:
            AnomalyResult with anomaly mask, scores, and metadata.

        Raises:
            ValueError: If method name is not recognized.
        """
        data = self.prepared_series

        if method == "zscore":
            return zscore_detect(data, **kwargs)
        elif method == "iqr":
            return iqr_detect(data, **kwargs)
        elif method == "rolling_zscore":
            return rolling_zscore_detect(data, **kwargs)
        elif method == "percentile":
            return percentile_detect(data, **kwargs)
        elif method == "seasonal":
            return seasonal_detect(data, **kwargs)
        else:
            raise ValueError(
                f"Unknown method {method!r}. Available methods: {AVAILABLE_METHODS}"
            )

    def detect_all(
        self,
        methods: Optional[List[str]] = None,
        min_agreement: int = 2,
        **kwargs: Any,
    ) -> ConsensusResult:
        """Run all (or specified) methods and return consensus results.

        A point is flagged as an anomaly if at least `min_agreement` methods
        agree that it is anomalous.

        Args:
            methods: List of method names to use. If None, uses all non-seasonal methods.
            min_agreement: Minimum number of methods that must agree for consensus.
            **kwargs: Parameters forwarded to each method. Method-specific params
                      can be prefixed, e.g. zscore_threshold=3.0, iqr_multiplier=1.5.

        Returns:
            ConsensusResult with per-method results and consensus mask.
        """
        if methods is None:
            methods = ["zscore", "iqr", "rolling_zscore", "percentile"]

        if min_agreement > len(methods):
            raise ValueError(
                f"min_agreement ({min_agreement}) cannot exceed "
                f"number of methods ({len(methods)})."
            )

        results: List[AnomalyResult] = []
        for method in methods:
            # Extract method-specific kwargs
            method_kwargs: Dict[str, Any] = {}
            prefix = f"{method}_"
            for key, value in kwargs.items():
                if key.startswith(prefix):
                    method_kwargs[key[len(prefix) :]] = value
                elif key not in [f"{m}_" for m in methods]:
                    # Only pass generic kwargs if they are not prefixed for another method
                    pass
            # Also pass generic kwargs that might apply
            for key, value in kwargs.items():
                if "_" not in key or not any(key.startswith(f"{m}_") for m in methods):
                    method_kwargs.setdefault(key, value)

            try:
                result = self.detect(method=method, **method_kwargs)
                results.append(result)
            except Exception as e:
                logger.warning("Method %s failed: %s", method, e)

        if not results:
            n = len(self.prepared_series)
            return ConsensusResult(
                individual_results=[],
                consensus_anomalies=np.zeros(n, dtype=bool),
                vote_counts=np.zeros(n, dtype=int),
                min_agreement=min_agreement,
                index=self.prepared_series.index,
            )

        n = len(self.prepared_series)
        vote_counts = np.zeros(n, dtype=int)
        for r in results:
            vote_counts += r.anomalies.astype(int)

        consensus = vote_counts >= min_agreement

        logger.info(
            "Consensus: %d anomalies (min_agreement=%d, methods=%s)",
            np.sum(consensus),
            min_agreement,
            [r.method for r in results],
        )

        return ConsensusResult(
            individual_results=results,
            consensus_anomalies=consensus,
            vote_counts=vote_counts,
            min_agreement=min_agreement,
            index=self.prepared_series.index,
        )

    def __repr__(self) -> str:
        maint_str = f", maintenance={self._maintenance}" if self._maintenance else ""
        return f"AnomalyDetector(points={len(self._series)}{maint_str})"
