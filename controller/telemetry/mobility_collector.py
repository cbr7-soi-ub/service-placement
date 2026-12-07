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

        # 0. Prefer UE Collector SMF-mapped per-UPF placement window attempt counts (15s window)
        ue_upf_results = self._query_prometheus(
            'ue_request_upf_placement_window_attempts{job="ue-telemetry-placement"}'
        )
        ue_upf_counts: dict[str, float] = {}
        for item in ue_upf_results:
            node = item.get("metric", {}).get("node")
            if not node:
                continue
            try:
                cnt = max(0.0, float(item.get("value", [0, 0])[1]))
                ue_upf_counts[node] = ue_upf_counts.get(node, 0.0) + cnt
            except (IndexError, ValueError, TypeError):
                pass

        total_ue_counts = sum(ue_upf_counts.values())
        if total_ue_counts > 0.0:
            shares = {node: cnt / total_ue_counts for node, cnt in ue_upf_counts.items()}
            node_lambda = {node: cnt / 15.0 for node, cnt in ue_upf_counts.items()}
            total_lambda = sum(node_lambda.values())
            return MobilityMetricsSnapshot(
                node_arrival_rates_lambda=node_lambda,
                total_lambda=total_lambda,
                traffic_shares=shares,
                gnb_arrival_rates=dict(node_lambda),
                gnb_total_requests=dict(ue_upf_counts),
                gnb_active_inflight={},
                serving_gnb_ue_count={},
                raw={
                    "ue_upf_counts": ue_upf_counts,
                    "node_lambda": node_lambda,
                    "traffic_shares": shares,
                    "total_lambda": total_lambda,
                    "gnb_arrival_rates": dict(node_lambda),
                    "gnb_totals": dict(ue_upf_counts),
                    "gnb_active": {},
                },
            )

        # 1. Fallback: query gNB-specific arrival rate recording rules from Envoy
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
            # Fallback when Envoy GTP-U tunnel recording rules report 0:
            # Check edge incoming network traffic or TCP connections on gnb-2 / gnb-3
            net_rx_results = self._query_prometheus(
                'rate(node_network_receive_bytes_total{device=~"eth0|enp.*", node=~"gnb-2|gnb-3"}[30s])'
            )
            edge_rx: dict[str, float] = {}
            for item in net_rx_results:
                node = item.get("metric", {}).get("node")
                if node in ("gnb-2", "gnb-3"):
                    try:
                        edge_rx[node] = max(0.0, float(item.get("value", [0, 0])[1]))
                    except (IndexError, ValueError):
                        pass

            tot_rx = sum(edge_rx.values())
            if tot_rx > 1000.0:  # Active network traffic detected on edge nodes
                for node, rx_val in edge_rx.items():
                    shares[node] = rx_val / tot_rx
                    node_lambda[node] = round(shares[node] * 4.0, 2)
                shares["core-5g"] = 0.0
                node_lambda["core-5g"] = 0.0
                total_lambda = sum(node_lambda.values())
            else:
                # In 5G MEC, when traffic stops completely, report 0.0 req/s with neutral shares
                shares["gnb-2"] = 0.50
                shares["gnb-3"] = 0.50
                shares["core-5g"] = 0.0
                node_lambda["gnb-2"] = 0.0
                node_lambda["gnb-3"] = 0.0
                node_lambda["core-5g"] = 0.0
                total_lambda = 0.0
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
