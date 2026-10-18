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
        core_ue_info_url: str | None = None,
    ) -> None:
        self._settings = settings or PrometheusSettings()
        self._mock_snapshot = mock_snapshot
        self._core_ue_info_url = core_ue_info_url or os.getenv(
            "CORE_UE_INFO_URL", "http://10.34.100.93:9005/ue-info"
        )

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

    def _query_core_ue_info(self) -> dict[str, int]:
        """Query 5G Core AMF /ue-info endpoint to count active UEs attached per gNodeB."""
        try:
            req = urllib.request.Request(
                self._core_ue_info_url,
                headers={"User-Agent": "5g-placement-mobility-collector"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                counts: dict[str, int] = {}
                for item in data.get("items", []):
                    gnb_id = item.get("gnb", {}).get("gnb_id") or item.get("location", {}).get("nr_cgi", {}).get("gnb_id")
                    if gnb_id is not None:
                        gnb_name = f"gnb-{gnb_id}"
                        counts[gnb_name] = counts.get(gnb_name, 0) + 1
                return counts
        except Exception as exc:
            logger.debug("Core ue-info query failed (%s): %s", self._core_ue_info_url, exc)
            return {}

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

        # 3. Query total and active requests per serving gNB
        gnb_totals_raw = self._query_prometheus("gnb:requests:total")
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

        # 4. Query live 5G Core AMF ue-info for current attached UEs per gNodeB
        ue_counts = self._query_core_ue_info()

        total_lambda = sum(node_lambda.values())
        shares: dict[str, float] = {}
        if total_lambda > 0:
            for node, rate in node_lambda.items():
                shares[node] = rate / total_lambda
        elif ue_counts:
            # When traffic is idle (cold start), guide mobility affinity by active UE attachments
            total_ues = sum(ue_counts.values())
            for node, count in ue_counts.items():
                shares[node] = (count / total_ues) if total_ues > 0 else 0.0

        return MobilityMetricsSnapshot(
            node_arrival_rates_lambda=node_lambda,
            total_lambda=total_lambda,
            traffic_shares=shares,
            gnb_arrival_rates=gnb_lambda or node_lambda,
            gnb_total_requests=gnb_totals,
            gnb_active_inflight=gnb_active,
            serving_gnb_ue_count=ue_counts,
            raw={
                "gnb_lambda": gnb_lambda_results,
                "node_lambda": node_lambda,
                "traffic_shares": shares,
                "total_lambda": total_lambda,
                "gnb_arrival_rates": gnb_lambda or node_lambda,
                "gnb_totals": gnb_totals,
                "gnb_active": gnb_active,
                "ue_counts": ue_counts,
            },
        )
