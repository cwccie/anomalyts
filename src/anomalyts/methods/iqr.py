"""IQR (Interquartile Range) based anomaly detection."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from anomalyts.result import AnomalyResult

logger = logging.getLogger(__name__)


def iqr_detect(
    data: pd.Series,
    multiplier: float = 1.5,
) -> AnomalyResult:
    """Detect anomalies using the Interquartile Range method.

    Points outside [Q1 - multiplier*IQR, Q3 + multiplier*IQR] are flagged.

    Args:
        data: Input time series.
        multiplier: IQR multiplier for fence calculation. Default 1.5 (standard),
                    use 3.0 for extreme outliers only.

    Returns:
        AnomalyResult with boolean anomaly mask and distance-from-fence scores.
    """
    values = data.values.astype(float)
    clean_values = values[~np.isnan(values)]

    if len(clean_values) == 0:
        logger.warning("All values are NaN; no anomalies detected.")
        return AnomalyResult(
            anomalies=np.zeros(len(values), dtype=bool),
            scores=np.full(len(values), np.nan),
            method="iqr",
            parameters={"multiplier": multiplier},
            index=data.index,
        )

    q1 = np.percentile(clean_values, 25)
    q3 = np.percentile(clean_values, 75)
    iqr = q3 - q1

    lower_fence = q1 - multiplier * iqr
    upper_fence = q3 + multiplier * iqr

    # Score: distance beyond the nearest fence, normalized by IQR
    scores = np.zeros_like(values)
    if iqr > 0:
        below = values < lower_fence
        above = values > upper_fence
        scores[below] = (lower_fence - values[below]) / iqr
        scores[above] = (values[above] - upper_fence) / iqr
    else:
        # IQR is zero — use absolute distance from median
        median = np.percentile(clean_values, 50)
        scores = np.abs(values - median)

    anomalies = (values < lower_fence) | (values > upper_fence)

    # NaN values are not anomalies
    nan_mask = np.isnan(values)
    anomalies[nan_mask] = False
    scores[nan_mask] = np.nan

    logger.info(
        "iqr: detected %d anomalies (multiplier=%.2f, fences=[%.2f, %.2f])",
        np.sum(anomalies),
        multiplier,
        lower_fence,
        upper_fence,
    )

    return AnomalyResult(
        anomalies=anomalies,
        scores=scores,
        method="iqr",
        parameters={
            "multiplier": multiplier,
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_fence": float(lower_fence),
            "upper_fence": float(upper_fence),
        },
        index=data.index,
    )
