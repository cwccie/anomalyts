"""Percentile-based anomaly detection."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from anomalyts.result import AnomalyResult

logger = logging.getLogger(__name__)


def percentile_detect(
    data: pd.Series,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> AnomalyResult:
    """Detect anomalies using extreme percentile thresholds.

    Points below the lower percentile or above the upper percentile are flagged.

    Args:
        data: Input time series.
        lower_percentile: Lower bound percentile (0-100). Points below are anomalies.
        upper_percentile: Upper bound percentile (0-100). Points above are anomalies.

    Returns:
        AnomalyResult with boolean anomaly mask and distance scores.

    Raises:
        ValueError: If percentile values are out of range or lower >= upper.
    """
    if not (0 <= lower_percentile < upper_percentile <= 100):
        raise ValueError(
            f"Invalid percentile range: lower={lower_percentile}, upper={upper_percentile}. "
            "Must satisfy 0 <= lower < upper <= 100."
        )

    values = data.values.astype(float)
    clean_values = values[~np.isnan(values)]

    if len(clean_values) == 0:
        logger.warning("All values are NaN; no anomalies detected.")
        return AnomalyResult(
            anomalies=np.zeros(len(values), dtype=bool),
            scores=np.full(len(values), np.nan),
            method="percentile",
            parameters={
                "lower_percentile": lower_percentile,
                "upper_percentile": upper_percentile,
            },
            index=data.index,
        )

    lower_threshold = np.percentile(clean_values, lower_percentile)
    upper_threshold = np.percentile(clean_values, upper_percentile)
    data_range = upper_threshold - lower_threshold

    # Score: how far outside the percentile bounds, normalized
    scores = np.zeros_like(values)
    if data_range > 0:
        below = values < lower_threshold
        above = values > upper_threshold
        scores[below] = (lower_threshold - values[below]) / data_range
        scores[above] = (values[above] - upper_threshold) / data_range
    else:
        median = np.median(clean_values)
        scores = np.abs(values - median)

    anomalies = (values < lower_threshold) | (values > upper_threshold)

    # NaN values are not anomalies
    nan_mask = np.isnan(values)
    anomalies[nan_mask] = False
    scores[nan_mask] = np.nan

    logger.info(
        "percentile: detected %d anomalies (range=[%.1f%%, %.1f%%], "
        "thresholds=[%.4f, %.4f])",
        np.sum(anomalies),
        lower_percentile,
        upper_percentile,
        lower_threshold,
        upper_threshold,
    )

    return AnomalyResult(
        anomalies=anomalies,
        scores=scores,
        method="percentile",
        parameters={
            "lower_percentile": lower_percentile,
            "upper_percentile": upper_percentile,
            "lower_threshold": float(lower_threshold),
            "upper_threshold": float(upper_threshold),
        },
        index=data.index,
    )
