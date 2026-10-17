"""SLO Telemetry Collector querying UPF Envoy Prometheus recording rules."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any
import urllib.parse
import urllib.request
import json

from config.settings import PrometheusSettings
from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SLOMetricsSnapshot:
    """SLO and in-flight request telemetry snapshot from UPF Envoy / Prometheus."""

    p90_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    mean_latency_ms: float = 0.0
    active_inflight_requests: int = 0
    node_p90_latency_ms: dict[str, float] = field(default_factory=dict)
    node_active_inflight: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class SLOCollector(MetricCollector[SLOMetricsSnapshot]):
    """Queries Prometheus recording rules for Envoy response time and active in-flight requests."""

    def __init__(
        self,
        settings: PrometheusSettings | None = None,
        mock_snapshot: SLOMetricsSnapshot | None = None,
    ) -> None:
        self._settings = settings or PrometheusSettings()
        self._mock_snapshot = mock_snapshot

    @property
    def name(self) -> str:
        return "prometheus-slo-collector"

    def _query_prometheus(self, query: str) -> list[dict[str, Any]]:
        """Execute instant PromQL query via HTTP API."""
        encoded_query = urllib.parse.urlencode({"query": query})
        target_url = f"{self._settings.base_url.rstrip('/')}/api/v1/query?{encoded_query}"
        req = urllib.request.Request(target_url, headers={"User-Agent": "5g-placement-slo-collector"})

        try:
            with urllib.request.urlopen(req, timeout=self._settings.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "success":
                    return data.get("data", {}).get("result", [])
                logger.warning("Prometheus query '%s' returned status: %s", query, data.get("status"))
        except Exception as exc:
            logger.debug("Prometheus query failed for '%s': %s", query, exc)
        return []

    def collect(self) -> SLOMetricsSnapshot:
        """Collect current P90/P50/Mean latency and active in-flight request counts."""
        if self._mock_snapshot is not None:
            return self._mock_snapshot

        p90_results = self._query_prometheus("upf:response_time_ms:p90")
        p50_results = self._query_prometheus("upf:response_time_ms:p50")
        mean_results = self._query_prometheus("upf:response_time_ms:mean")
        active_results = self._query_prometheus("upf:requests:active")

        node_p90: dict[str, float] = {}
        for item in p90_results:
            node = item.get("metric", {}).get("node") or item.get("metric", {}).get("upf") or "default"
            try:
                node_p90[node] = float(item.get("value", [0, 0])[1])
            except (IndexError, ValueError):
                pass

        node_active: dict[str, int] = {}
        for item in active_results:
            node = item.get("metric", {}).get("node") or item.get("metric", {}).get("upf") or "default"
            try:
                node_active[node] = int(float(item.get("value", [0, 0])[1]))
            except (IndexError, ValueError):
                pass

        # Aggregate max/overall P90 and total in-flight across nodes
        overall_p90 = max(node_p90.values()) if node_p90 else 0.0
        total_inflight = sum(node_active.values())

        p50_val = 0.0
        if p50_results:
            try:
                p50_val = max(float(x.get("value", [0, 0])[1]) for x in p50_results)
            except (IndexError, ValueError):
                pass

        mean_val = 0.0
        if mean_results:
            try:
                mean_val = max(float(x.get("value", [0, 0])[1]) for x in mean_results)
            except (IndexError, ValueError):
                pass

        return SLOMetricsSnapshot(
            p90_latency_ms=overall_p90,
            p50_latency_ms=p50_val,
            mean_latency_ms=mean_val,
            active_inflight_requests=total_inflight,
            node_p90_latency_ms=node_p90,
            node_active_inflight=node_active,
            raw={
                "p90": p90_results,
                "p50": p50_results,
                "mean": mean_results,
                "active": active_results,
            },
        )
