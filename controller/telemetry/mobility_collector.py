"""Mobility Telemetry Collector querying UPF Envoy request arrival rates lambda_n."""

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
class MobilityMetricsSnapshot:
    """Traffic arrival rate (lambda_n) and mobility share (M_n) telemetry snapshot."""

    node_arrival_rates_lambda: dict[str, float] = field(default_factory=dict)
    total_lambda: float = 0.0
    traffic_shares: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class MobilityCollector(MetricCollector[MobilityMetricsSnapshot]):
    """Queries Prometheus recording rules for Envoy arrival rate upf:request_rate:lambda."""

    def __init__(
        self,
        settings: PrometheusSettings | None = None,
        mock_snapshot: MobilityMetricsSnapshot | None = None,
    ) -> None:
        self._settings = settings or PrometheusSettings()
        self._mock_snapshot = mock_snapshot

    @property
    def name(self) -> str:
        return "prometheus-mobility-collector"

    def _query_prometheus(self, query: str) -> list[dict[str, Any]]:
        """Execute instant PromQL query via HTTP API."""
        encoded_query = urllib.parse.urlencode({"query": query})
        target_url = f"{self._settings.base_url.rstrip('/')}/api/v1/query?{encoded_query}"
        req = urllib.request.Request(
            target_url, headers={"User-Agent": "5g-placement-mobility-collector"}
        )

        try:
            with urllib.request.urlopen(req, timeout=self._settings.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "success":
                    return data.get("data", {}).get("result", [])
                logger.warning(
                    "Prometheus query '%s' returned status: %s", query, data.get("status")
                )
        except Exception as exc:
            logger.debug("Prometheus query failed for '%s': %s", query, exc)
        return []

    def collect(self) -> MobilityMetricsSnapshot:
        """Collect current arrival rates lambda_n and compute mobility shares M_n = lambda_n / sum(lambda)."""
        if self._mock_snapshot is not None:
            return self._mock_snapshot

        lambda_results = self._query_prometheus("upf:request_rate:lambda")
        node_lambda: dict[str, float] = {}

        for item in lambda_results:
            node = (
                item.get("metric", {}).get("node")
                or item.get("metric", {}).get("upf")
                or "default"
            )
            try:
                rate = float(item.get("value", [0, 0])[1])
                node_lambda[node] = max(0.0, rate)
            except (IndexError, ValueError):
                pass

        total_lambda = sum(node_lambda.values())
        shares: dict[str, float] = {}
        for node, rate in node_lambda.items():
            shares[node] = (rate / total_lambda) if total_lambda > 0 else 0.0

        return MobilityMetricsSnapshot(
            node_arrival_rates_lambda=node_lambda,
            total_lambda=total_lambda,
            traffic_shares=shares,
            raw={"lambda": lambda_results},
        )
