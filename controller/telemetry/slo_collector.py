"""Stub collector for upcoming Envoy / vLLM SLO latency metrics (p90 TTFT/TPOT)."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SLOMetricsSnapshot:
    """Placeholder data structure for Envoy p90 latency and request queue telemetry."""

    service_p90_latency_ms: dict[str, float] = field(default_factory=dict)
    vllm_queue_depth: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class SLOCollector(MetricCollector[SLOMetricsSnapshot]):
    """Stub collector for Envoy p90 latency and SLO violation detection.

    Future Iteration Hook:
      Will query Envoy / Istio / vLLM Prometheus histograms (`histogram_quantile(0.90, ...)`)
      to drive the SLO-Driven Autoscaler & Closed-Loop Trigger Module.
    """

    @property
    def name(self) -> str:
        return "slo-collector-stub"

    def collect(self) -> SLOMetricsSnapshot:
        """Return an empty SLO snapshot until Envoy/vLLM SLO telemetry is enabled."""
        logger.debug("SLOCollector stub invoked (no-op in current scope).")
        return SLOMetricsSnapshot()

