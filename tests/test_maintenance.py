"""Tests for maintenance window management."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from anomalyts.maintenance import MaintenanceWindowManager


class TestMaintenanceWindowManager:
    """Test MaintenanceWindowManager functionality."""

    def test_init_empty(self) -> None:
        mgr = MaintenanceWindowManager()
        assert len(mgr) == 0
        assert mgr.windows == []

    def test_init_with_windows(self, maintenance_windows) -> None:
        mgr = MaintenanceWindowManager(maintenance_windows)
        assert len(mgr) == 2

    def test_add_window(self) -> None:
        mgr = MaintenanceWindowManager()
        start = datetime(2025, 1, 1, 0, 0)
        end = datetime(2025, 1, 1, 2, 0)
        mgr.add_window(start, end)
        assert len(mgr) == 1

    def test_add_window_invalid_raises(self) -> None:
        mgr = MaintenanceWindowManager()
        start = datetime(2025, 1, 1, 2, 0)
        end = datetime(2025, 1, 1, 0, 0)
        with pytest.raises(ValueError, match="must be before"):
            mgr.add_window(start, end)

    def test_add_window_same_time_raises(self) -> None:
        mgr = MaintenanceWindowManager()
        ts = datetime(2025, 1, 1, 0, 0)
        with pytest.raises(ValueError, match="must be before"):
            mgr.add_window(ts, ts)

    def test_clear(self, maintenance_windows) -> None:
        mgr = MaintenanceWindowManager(maintenance_windows)
        assert len(mgr) == 2
        mgr.clear()
        assert len(mgr) == 0

    def test_is_maintenance_inside(self) -> None:
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 0, 0), datetime(2025, 1, 1, 4, 0)),
        ])
        assert mgr.is_maintenance(datetime(2025, 1, 1, 2, 0)) is True

    def test_is_maintenance_at_boundary(self) -> None:
        start = datetime(2025, 1, 1, 0, 0)
        end = datetime(2025, 1, 1, 4, 0)
        mgr = MaintenanceWindowManager([(start, end)])
        assert mgr.is_maintenance(start) is True
        assert mgr.is_maintenance(end) is True

    def test_is_maintenance_outside(self) -> None:
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 0, 0), datetime(2025, 1, 1, 4, 0)),
        ])
        assert mgr.is_maintenance(datetime(2025, 1, 1, 5, 0)) is False

    def test_is_maintenance_no_windows(self) -> None:
        mgr = MaintenanceWindowManager()
        assert mgr.is_maintenance(datetime(2025, 1, 1, 0, 0)) is False

    def test_get_mask(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 2, 0), datetime(2025, 1, 1, 4, 0)),
        ])
        mask = mgr.get_mask(index)
        assert mask.dtype == bool
        assert mask[2] is np.bool_(True)  # 02:00
        assert mask[3] is np.bool_(True)  # 03:00
        assert mask[4] is np.bool_(True)  # 04:00
        assert mask[0] is np.bool_(False)  # 00:00
        assert mask[5] is np.bool_(False)  # 05:00

    def test_mask_series_nan(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        series = pd.Series(np.arange(10, dtype=float), index=index)
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 2, 0), datetime(2025, 1, 1, 4, 0)),
        ])
        masked = mgr.mask_series(series, fill="nan")
        assert np.isnan(masked.iloc[2])
        assert np.isnan(masked.iloc[3])
        assert np.isnan(masked.iloc[4])
        assert masked.iloc[0] == 0.0
        assert masked.iloc[5] == 5.0

    def test_mask_series_drop(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        series = pd.Series(np.arange(10, dtype=float), index=index)
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 2, 0), datetime(2025, 1, 1, 4, 0)),
        ])
        masked = mgr.mask_series(series, fill="drop")
        assert len(masked) == 7  # 10 - 3 masked

    def test_mask_series_fill_value(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        series = pd.Series(np.arange(10, dtype=float), index=index)
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 2, 0), datetime(2025, 1, 1, 3, 0)),
        ])
        masked = mgr.mask_series(series, fill=0.0)
        assert masked.iloc[2] == 0.0
        assert masked.iloc[3] == 0.0

    def test_mask_series_no_datetime_index_raises(self) -> None:
        series = pd.Series([1.0, 2.0, 3.0])
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 0, 0), datetime(2025, 1, 1, 1, 0)),
        ])
        with pytest.raises(TypeError, match="DatetimeIndex"):
            mgr.mask_series(series)

    def test_mask_series_empty_windows(self) -> None:
        index = pd.date_range("2025-01-01", periods=5, freq="h")
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=index)
        mgr = MaintenanceWindowManager()
        masked = mgr.mask_series(series)
        pd.testing.assert_series_equal(masked, series)

    def test_mask_dataframe(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        df = pd.DataFrame(
            {"a": np.arange(10, dtype=float), "b": np.arange(10, dtype=float)},
            index=index,
        )
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 2, 0), datetime(2025, 1, 1, 3, 0)),
        ])
        masked = mgr.mask_dataframe(df, fill="nan")
        assert np.isnan(masked.iloc[2, 0])
        assert np.isnan(masked.iloc[2, 1])

    def test_mask_dataframe_drop(self) -> None:
        index = pd.date_range("2025-01-01", periods=10, freq="h")
        df = pd.DataFrame({"a": np.arange(10, dtype=float)}, index=index)
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 0, 0), datetime(2025, 1, 1, 1, 0)),
        ])
        masked = mgr.mask_dataframe(df, fill="drop")
        assert len(masked) == 8

    def test_mask_dataframe_no_datetime_raises(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        mgr = MaintenanceWindowManager([
            (datetime(2025, 1, 1, 0, 0), datetime(2025, 1, 1, 1, 0)),
        ])
        with pytest.raises(TypeError, match="DatetimeIndex"):
            mgr.mask_dataframe(df)

    def test_repr(self) -> None:
        mgr = MaintenanceWindowManager()
        assert "MaintenanceWindowManager" in repr(mgr)
        assert "0" in repr(mgr)

    def test_windows_property_returns_copy(self, maintenance_windows) -> None:
        mgr = MaintenanceWindowManager(maintenance_windows)
        windows = mgr.windows
        windows.clear()
        assert len(mgr) == 2  # Internal list not affected
