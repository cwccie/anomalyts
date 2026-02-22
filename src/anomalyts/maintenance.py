"""Maintenance window management for infrastructure time series."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Type alias for a maintenance window: (start, end) datetime pair
MaintenanceWindow = Tuple[datetime, datetime]


class MaintenanceWindowManager:
    """Manage maintenance windows for time series anomaly detection.

    Maintenance windows represent known periods of planned downtime or
    unusual activity that should be excluded from anomaly detection.

    Args:
        windows: List of (start, end) datetime tuples defining maintenance periods.
    """

    def __init__(self, windows: Optional[List[MaintenanceWindow]] = None) -> None:
        self._windows: List[MaintenanceWindow] = []
        if windows:
            for start, end in windows:
                self.add_window(start, end)

    @property
    def windows(self) -> List[MaintenanceWindow]:
        """Return the list of maintenance windows."""
        return list(self._windows)

    def add_window(self, start: datetime, end: datetime) -> None:
        """Add a maintenance window.

        Args:
            start: Window start time.
            end: Window end time.

        Raises:
            ValueError: If start >= end.
        """
        if start >= end:
            raise ValueError(f"Window start ({start}) must be before end ({end}).")
        self._windows.append((start, end))
        logger.debug("Added maintenance window: %s to %s", start, end)

    def clear(self) -> None:
        """Remove all maintenance windows."""
        self._windows.clear()

    def is_maintenance(self, timestamp: datetime) -> bool:
        """Check if a timestamp falls within any maintenance window.

        Args:
            timestamp: The point in time to check.

        Returns:
            True if the timestamp is within a maintenance window.
        """
        for start, end in self._windows:
            if start <= timestamp <= end:
                return True
        return False

    def get_mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Create a boolean mask for a DatetimeIndex.

        Args:
            index: DatetimeIndex to evaluate.

        Returns:
            Boolean array where True means the point is in a maintenance window.
        """
        mask = np.zeros(len(index), dtype=bool)
        timestamps = index.to_pydatetime()
        for i, ts in enumerate(timestamps):
            # Handle timezone-aware timestamps
            ts_naive = ts.replace(tzinfo=None) if ts.tzinfo else ts
            for start, end in self._windows:
                s = (
                    start.replace(tzinfo=None)
                    if hasattr(start, "tzinfo") and start.tzinfo
                    else start
                )
                e = end.replace(tzinfo=None) if hasattr(end, "tzinfo") and end.tzinfo else end
                if s <= ts_naive <= e:
                    mask[i] = True
                    break
        return mask

    def mask_series(
        self,
        series: pd.Series,
        fill: Union[float, str] = "nan",
    ) -> pd.Series:
        """Mask maintenance periods in a time series.

        Args:
            series: Input time series with a DatetimeIndex.
            fill: How to fill maintenance periods. "nan" sets them to NaN,
                  "drop" removes them, or provide a float value.

        Returns:
            Series with maintenance periods masked.

        Raises:
            TypeError: If the series does not have a DatetimeIndex.
        """
        if not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError(
                f"Series must have a DatetimeIndex, got {type(series.index).__name__}."
            )

        if not self._windows:
            return series.copy()

        mask = self.get_mask(series.index)
        n_masked = int(np.sum(mask))
        logger.info("Masking %d points in %d maintenance windows.", n_masked, len(self._windows))

        result = series.copy()
        if fill == "drop":
            return result[~mask]
        elif fill == "nan":
            result.iloc[mask] = np.nan
        else:
            result.iloc[mask] = float(fill)

        return result

    def mask_dataframe(
        self,
        df: pd.DataFrame,
        fill: Union[float, str] = "nan",
    ) -> pd.DataFrame:
        """Mask maintenance periods in a DataFrame.

        Args:
            df: Input DataFrame with a DatetimeIndex.
            fill: How to fill maintenance periods.

        Returns:
            DataFrame with maintenance periods masked.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                f"DataFrame must have a DatetimeIndex, got {type(df.index).__name__}."
            )

        if not self._windows:
            return df.copy()

        mask = self.get_mask(df.index)
        result = df.copy()
        if fill == "drop":
            return result[~mask]
        elif fill == "nan":
            result.iloc[mask] = np.nan
        else:
            result.iloc[mask] = float(fill)

        return result

    def __len__(self) -> int:
        return len(self._windows)

    def __repr__(self) -> str:
        return f"MaintenanceWindowManager(windows={len(self._windows)})"
