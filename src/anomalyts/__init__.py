"""anomalyts — Lightweight anomaly detection for infrastructure time series."""

from anomalyts.detector import AnomalyDetector
from anomalyts.maintenance import MaintenanceWindowManager
from anomalyts.result import AnomalyResult

__version__ = "0.1.0"
__all__ = [
    "AnomalyDetector",
    "AnomalyResult",
    "MaintenanceWindowManager",
    "__version__",
]
