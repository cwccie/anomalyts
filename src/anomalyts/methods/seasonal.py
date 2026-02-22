"""Seasonal decomposition residual analysis for anomaly detection."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal

from anomalyts.result import AnomalyResult

logger = logging.getLogger(__name__)


def _estimate_period(data: pd.Series, max_period: Optional[int] = None) -> int:
    """Estimate the dominant period of a time series using autocorrelation.

    Args:
        data: Input time series.
        max_period: Maximum period to consider. Defaults to len(data)//2.

    Returns:
        Estimated period in number of samples.
    """
    values = data.dropna().values.astype(float)
    n = len(values)
    if max_period is None:
        max_period = n // 2

    if n < 4:
        return 1

    # Subtract mean for autocorrelation
    centered = values - np.mean(values)
    autocorr = np.correlate(centered, centered, mode="full")
    autocorr = autocorr[n - 1 :]  # Take only positive lags
    autocorr = autocorr / (autocorr[0] + 1e-10)  # Normalize

    # Find peaks in autocorrelation (skip lag 0)
    min_dist = max(2, n // 20)
    peaks, properties = signal.find_peaks(
        autocorr[1 : max_period + 1],
        distance=min_dist,
        height=0.1,
    )

    if len(peaks) == 0:
        logger.debug("No periodic signal detected; defaulting to period=1.")
        return 1

    # Return the lag of the highest autocorrelation peak
    best_peak_idx = np.argmax(properties["peak_heights"])
    period = int(peaks[best_peak_idx]) + 1  # +1 because we skipped lag 0

    logger.debug("Estimated period: %d", period)
    return period


def _moving_average_decompose(
    data: pd.Series,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose time series into trend, seasonal, and residual using moving averages.

    This is a simple additive decomposition: data = trend + seasonal + residual.

    Args:
        data: Input time series.
        period: Seasonal period.

    Returns:
        Tuple of (trend, seasonal, residual) arrays.
    """
    values = data.values.astype(float)
    n = len(values)

    # Step 1: Trend via centered moving average
    if period > 1:
        trend = pd.Series(values).rolling(window=period, center=True, min_periods=1).mean().values
    else:
        trend = pd.Series(values).rolling(window=3, center=True, min_periods=1).mean().values

    # Step 2: Detrended series
    detrended = values - trend

    # Step 3: Seasonal component — average of detrended values at each seasonal position
    seasonal = np.zeros(n)
    if period > 1:
        for i in range(period):
            positions = range(i, n, period)
            pos_values = [detrended[j] for j in positions if not np.isnan(detrended[j])]
            if pos_values:
                seasonal_mean = np.mean(pos_values)
            else:
                seasonal_mean = 0.0
            for j in positions:
                seasonal[j] = seasonal_mean

    # Step 4: Residual
    residual = values - trend - seasonal

    return trend, seasonal, residual


def seasonal_detect(
    data: pd.Series,
    period: Optional[int] = None,
    threshold: float = 3.0,
) -> AnomalyResult:
    """Detect anomalies via seasonal decomposition residual analysis.

    Decomposes the series into trend + seasonal + residual, then flags points
    where the absolute residual exceeds threshold * residual_std.

    Args:
        data: Input time series (should have at least 2 * period data points).
        period: Seasonal period. If None, auto-detected via autocorrelation.
        threshold: Number of standard deviations for anomaly threshold on residuals.

    Returns:
        AnomalyResult with boolean anomaly mask and residual-based scores.
    """
    values = data.values.astype(float)
    n = len(values)

    if n < 6:
        logger.warning("Series too short for seasonal decomposition (%d points).", n)
        return AnomalyResult(
            anomalies=np.zeros(n, dtype=bool),
            scores=np.zeros(n),
            method="seasonal",
            parameters={"period": period, "threshold": threshold},
            index=data.index,
        )

    if period is None:
        period = _estimate_period(data)
        logger.info("Auto-detected period: %d", period)

    trend, seasonal, residual = _moving_average_decompose(data, period)

    # Score residuals by z-score
    residual_clean = residual[~np.isnan(residual)]
    if len(residual_clean) == 0 or np.std(residual_clean) == 0:
        scores = np.zeros(n)
        anomalies = np.zeros(n, dtype=bool)
    else:
        res_std = np.std(residual_clean)
        res_mean = np.mean(residual_clean)
        scores = np.abs((residual - res_mean) / res_std)
        anomalies = scores > threshold

    # NaN handling
    nan_mask = np.isnan(values)
    anomalies[nan_mask] = False
    scores[nan_mask] = np.nan

    logger.info(
        "seasonal: detected %d anomalies (period=%d, threshold=%.2f)",
        np.sum(anomalies),
        period,
        threshold,
    )

    return AnomalyResult(
        anomalies=anomalies,
        scores=scores,
        method="seasonal",
        parameters={"period": period, "threshold": threshold},
        index=data.index,
    )
