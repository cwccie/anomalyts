"""Z-score based anomaly detection (global and rolling window)."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from anomalyts.result import AnomalyResult

logger = logging.getLogger(__name__)


def zscore_detect(
    data: pd.Series,
    threshold: float = 3.0,
) -> AnomalyResult:
    """Detect anomalies using global Z-score.

    Points with |z-score| > threshold are flagged as anomalies.

    Args:
        data: Input time series.
        threshold: Z-score threshold for anomaly classification.

    Returns:
        AnomalyResult with boolean anomaly mask and z-scores.
    """
    values = data.values.astype(float)
    mean = np.nanmean(values)
    std = np.nanstd(values)

    if std == 0 or np.isnan(std):
        logger.warning("Standard deviation is zero or NaN; no anomalies detected.")
        scores = np.zeros_like(values)
        anomalies = np.zeros(len(values), dtype=bool)
    else:
        scores = np.abs((values - mean) / std)
        anomalies = scores > threshold

    # NaN values are not anomalies
    nan_mask = np.isnan(values)
    anomalies[nan_mask] = False
    scores[nan_mask] = np.nan

    logger.info("zscore: detected %d anomalies (threshold=%.2f)", np.sum(anomalies), threshold)

    return AnomalyResult(
        anomalies=anomalies,
        scores=scores,
        method="zscore",
        parameters={"threshold": threshold},
        index=data.index,
    )


def rolling_zscore_detect(
    data: pd.Series,
    window: int = 30,
    threshold: float = 3.0,
    min_periods: Optional[int] = None,
) -> AnomalyResult:
    """Detect anomalies using rolling window Z-score.

    Computes a rolling mean and std, then flags points where the
    deviation from the rolling mean exceeds the threshold.

    Args:
        data: Input time series.
        window: Rolling window size.
        threshold: Z-score threshold for anomaly classification.
        min_periods: Minimum observations in window for a valid result.

    Returns:
        AnomalyResult with boolean anomaly mask and rolling z-scores.
    """
    if min_periods is None:
        min_periods = max(1, window // 2)

    rolling_mean = data.rolling(window=window, min_periods=min_periods, center=False).mean()
    rolling_std = data.rolling(window=window, min_periods=min_periods, center=False).std()

    values = data.values.astype(float)
    rm = rolling_mean.values.astype(float)
    rs = rolling_std.values.astype(float)

    # Avoid division by zero
    rs_safe = np.where((rs == 0) | np.isnan(rs), np.inf, rs)
    scores = np.abs((values - rm) / rs_safe)

    # Where rolling stats are NaN (beginning of series), score is NaN
    nan_mask = np.isnan(rm) | np.isnan(rs) | np.isnan(values)
    scores[nan_mask] = np.nan

    anomalies = scores > threshold
    anomalies[nan_mask] = False

    logger.info(
        "rolling_zscore: detected %d anomalies (window=%d, threshold=%.2f)",
        np.sum(anomalies),
        window,
        threshold,
    )

    return AnomalyResult(
        anomalies=anomalies,
        scores=scores,
        method="rolling_zscore",
        parameters={"window": window, "threshold": threshold, "min_periods": min_periods},
        index=data.index,
    )
