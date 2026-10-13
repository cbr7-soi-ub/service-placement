"""Abstract base interface for all telemetry collectors in the placement controller."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T = TypeVar("T")


class MetricCollector(ABC, Generic[T]):
    """Abstract MetricCollector interface (Open/Closed Principle).

    Concrete collectors (PrometheusNodeCollector, SLOCollector, MobilityCollector)
    implement `collect()` so new telemetry sources can be injected into the control
    loop without modifying the orchestration pipeline.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this collector."""

    @abstractmethod
    def collect(self) -> T:
        """Fetch and return the latest telemetry snapshot."""

    def health_check(self) -> bool:
        """Return True if the underlying telemetry source is reachable."""
        return True

