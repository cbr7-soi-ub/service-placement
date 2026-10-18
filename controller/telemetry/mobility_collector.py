"""Mobility Telemetry Collector querying serving gNodeB request arrival rates lambda_n."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from typing import Any
import urllib.parse
import urllib.request

from config.settings import PrometheusSettings
from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MobilityMetricsSnapshot:
    """Traffic arrival rate (lambda_n) and mobility share (M_n) telemetry snapshot."""

    node_arrival_rates_lambda: dict[str, float] = field(default_factory=dict)
    total_lambda: float = 0.0
    traffic_shares: dict[str, float] = field(default_factory=dict)
    gnb_arrival_rates: dict[str, float] = field(default_factory=dict)
    gnb_total_requests: dict[str, float] = field(default_factory=dict)
    gnb_active_inflight: dict[str, int] = field(default_factory=dict)
    serving_gnb_ue_count: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class MobilityCollector(MetricCollector[MobilityMetricsSnapshot]):
    """Queries Prometheus recording rules for serving gNodeB and UPF arrival rates."""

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
        """Collect current arrival rates lambda_n and compute mobility shares M_n."""
        if self._mock_snapshot is not None:
            return self._mock_snapshot

        # 1. Query gNB-specific arrival rate recording rules first
        gnb_lambda_results = self._query_prometheus("gnb:request_rate:lambda")
        gnb_lambda: dict[str, float] = {}
        for item in gnb_lambda_results:
            gnb = (
                item.get("metric", {}).get("gnb")
                or item.get("metric", {}).get("node")
                or "default"
            )
            try:
                rate = float(item.get("value", [0, 0])[1])
                gnb_lambda[gnb] = gnb_lambda.get(gnb, 0.0) + max(0.0, rate)
            except (IndexError, ValueError):
                pass

        # 2. Query UPF-level lambda as fallback or baseline
        node_lambda: dict[str, float] = {}
        if gnb_lambda:
            node_lambda = dict(gnb_lambda)
        else:
            upf_lambda_results = self._query_prometheus("upf:request_rate:lambda")
            for item in upf_lambda_results:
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

        # 3. Query window-15s (or total) and active requests per serving gNB
        gnb_totals_raw = self._query_prometheus("gnb:requests:window15s") or self._query_prometheus("gnb:requests:total")
        gnb_totals: dict[str, float] = {}
        for item in gnb_totals_raw:
            gnb = item.get("metric", {}).get("gnb") or "default"
            try:
                gnb_totals[gnb] = gnb_totals.get(gnb, 0.0) + float(item.get("value", [0, 0])[1])
            except (IndexError, ValueError):
                pass

        gnb_active_raw = self._query_prometheus("gnb:requests:active")
        gnb_active: dict[str, int] = {}
        for item in gnb_active_raw:
            gnb = item.get("metric", {}).get("gnb") or "default"
            try:
                gnb_active[gnb] = gnb_active.get(gnb, 0) + int(float(item.get("value", [0, 0])[1]))
            except (IndexError, ValueError):
                pass

        total_lambda = sum(node_lambda.values())
        shares: dict[str, float] = {}
        if total_lambda > 0:
            for node, rate in node_lambda.items():
                shares[node] = rate / total_lambda
        else:
            # Cold start: Ignore mobility, all nodes have equal 0.0 share
            for node in node_lambda:
                shares[node] = 0.0

        return MobilityMetricsSnapshot(
            node_arrival_rates_lambda=node_lambda,
            total_lambda=total_lambda,
            traffic_shares=shares,
            gnb_arrival_rates=gnb_lambda or node_lambda,
            gnb_total_requests=gnb_totals,
            gnb_active_inflight=gnb_active,
            serving_gnb_ue_count={},
            raw={
                "gnb_lambda": gnb_lambda_results,
                "node_lambda": node_lambda,
                "traffic_shares": shares,
                "total_lambda": total_lambda,
                "gnb_arrival_rates": gnb_lambda or node_lambda,
                "gnb_totals": gnb_totals,
                "gnb_active": gnb_active,
            },
        )
