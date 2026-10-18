"""Prometheus infrastructure telemetry collector (CPU, RAM, GPU/DCGM, VRAM)."""

from __future__ import annotations

import logging
from typing import Any

import requests

from config.settings import PrometheusSettings
from engine.models import Node, ResourceVector
from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


class PrometheusNodeCollector(MetricCollector[list[Node]]):
    """Queries Prometheus for 30s moving-average infrastructure telemetry across K3s nodes.

    Supports both:
      1. Live PromQL 30s moving-average queries against the placement Prometheus instance
         (scraping node-exporter and dcgm-exporter).
      2. Automatic fallback to realistic two-tier MEC mock telemetry (RAN-MEC & CN-MEC)
         when Prometheus is unreachable and `fallback_to_mock_on_error=True`.
    """

    def __init__(
        self,
        settings: PrometheusSettings | None = None,
        mock_nodes: list[Node] | None = None,
        node_tier_map: dict[str, str] | None = None,
    ) -> None:
        self._settings = settings or PrometheusSettings()
        self._mock_nodes = mock_nodes
        self._node_tier_map = node_tier_map or {
            "01-skripsi-widhy3": "CN-MEC",
            "ueransim": "RAN-MEC",
            "gnb1": "RAN-MEC",
        }
        window = self._settings.moving_average_window
        # Primary 30s moving-average PromQL expressions with instant recording-rule fallbacks
        self._queries: dict[str, tuple[str, str]] = {
            "cpu_total": (
                "node:cpu_cores:total",
                'count without(cpu, mode) (node_cpu_seconds_total{mode="idle"})',
            ),
            "cpu_used": (
                f"avg_over_time(node:cpu_cores:used[{window}])",
                "node:cpu_cores:used",
            ),
            "ram_total": (
                "node:memory_gb:total",
                "node_memory_MemTotal_bytes / (1024 * 1024 * 1024)",
            ),
            "ram_used": (
                f"avg_over_time(node:memory_gb:used[{window}])",
                "node:memory_gb:used",
            ),
            "gpu_total": (
                "node:cuda_cores:total",
                f"count by (node, gpu, modelName) (DCGM_FI_DEV_GPU_UTIL) * {self._settings.default_cuda_cores_per_gpu}",
            ),
            "gpu_used": (
                f"avg_over_time(node:cuda_cores:used[{window}])",
                "node:cuda_cores:used",
            ),
            "vram_total": (
                "node:vram_gb:total",
                "(DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) / 1024",
            ),
            "vram_used": (
                f"avg_over_time(node:vram_gb:used[{window}])",
                "node:vram_gb:used",
            ),
            "lambda": (
                "gnb:request_rate:lambda",
                "upf:request_rate:lambda",
            ),
        }

    @property
    def name(self) -> str:
        return "prometheus-node-collector"

    def health_check(self) -> bool:
        """Check whether Prometheus /-/healthy endpoint responds."""
        try:
            resp = requests.get(
                f"{self._settings.base_url.rstrip('/')}/-/healthy",
                timeout=self._settings.timeout_seconds,
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def _query_promql(self, expr: str) -> dict[str, float]:
        """Execute an instant PromQL query and return {node_name: float_value}."""
        url = f"{self._settings.base_url.rstrip('/')}/api/v1/query"
        resp = requests.get(
            url,
            params={"query": expr},
            timeout=self._settings.timeout_seconds,
        )
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()

        if payload.get("status") != "success":
            raise RuntimeError(f"Prometheus query failed for '{expr}': {payload.get('error')}")

        results = payload.get("data", {}).get("result", [])
        by_node: dict[str, float] = {}
        for item in results:
            metric = item.get("metric", {})
            node_name = (
                metric.get("node")
                or metric.get("kubernetes_node")
                or metric.get("gnb")
                or metric.get("instance")
                or "unknown"
            )
            if node_name == "unknown":
                continue
            try:
                by_node[node_name] = float(item["value"][1])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return by_node

    def _fetch_metric_with_fallback(self, primary_expr: str, fallback_expr: str) -> dict[str, float]:
        """Run the 30s moving-average query, falling back to the base rule if empty."""
        data = self._query_promql(primary_expr)
        if not data and fallback_expr != primary_expr:
            data = self._query_promql(fallback_expr)
        return data

    def collect(self) -> list[Node]:
        """Collect current node states from Prometheus, or return mock nodes on fallback."""
        if self._mock_nodes is not None:
            logger.debug("Returning injected mock node states (%d nodes).", len(self._mock_nodes))
            return list(self._mock_nodes)

        try:
            raw: dict[str, dict[str, float]] = {}
            for key, (primary_q, fallback_q) in self._queries.items():
                raw[key] = self._fetch_metric_with_fallback(primary_q, fallback_q)

            all_node_names = sorted(
                {
                    node_name
                    for metric_map in raw.values()
                    for node_name in metric_map.keys()
                }
            )
            if not all_node_names:
                raise RuntimeError("Prometheus returned zero nodes across all resource rules.")

            nodes: list[Node] = []
            for name in all_node_names:
                cap = ResourceVector(
                    cpu=raw["cpu_total"].get(name, 0.0),
                    ram=raw["ram_total"].get(name, 0.0),
                    gpu=raw["gpu_total"].get(name, 0.0),
                    vram=raw["vram_total"].get(name, 0.0),
                )
                used = ResourceVector(
                    cpu=raw["cpu_used"].get(name, 0.0),
                    ram=raw["ram_used"].get(name, 0.0),
                    gpu=raw["gpu_used"].get(name, 0.0),
                    vram=raw["vram_used"].get(name, 0.0),
                )
                tier = self._node_tier_map.get(
                    name, "CN-MEC" if "core" in name.lower() or "widhy" in name.lower() else "RAN-MEC"
                )
                lambda_rate = raw.get("lambda", {}).get(name, 0.0)
                if lambda_rate == 0.0:
                    for k, v in raw.get("lambda", {}).items():
                        if k in name or name in k:
                            lambda_rate = v
                            break
                nodes.append(
                    Node(
                        name=name,
                        tier=tier,
                        capacity=cap,
                        used=used,
                        ue_arrival_rate_lambda=lambda_rate,
                        labels={
                            "kubernetes.io/hostname": name,
                            "mec-tier": tier,
                            "hardware-type": "gpu" if cap.gpu > 0 else "cpu",
                        },
                    )
                )
            logger.info("Collected telemetry for %d cluster nodes from Prometheus.", len(nodes))
            return nodes

        except Exception as exc:
            if not self._settings.fallback_to_mock_on_error:
                raise
            logger.warning(
                "Prometheus telemetry collection failed (%s). Falling back to default mock MEC cluster state.",
                exc,
            )
            return self.default_mock_nodes()

    @staticmethod
    def default_mock_nodes() -> list[Node]:
        """Provide realistic two-tier MEC cluster nodes (RAN-MEC & CN-MEC) for local testing."""
        return [
            Node(
                name="mec-ran-edge-widhi",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=16.0, ram=32.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=4.0, ram=8.0, gpu=921.6, vram=3.2),
                labels={
                    "kubernetes.io/hostname": "mec-ran-edge-widhi",
                    "site": "edge",
                    "mec-tier": "RAN-MEC",
                    "hardware-type": "gpu",
                },
            ),
            Node(
                name="mec-ran-gnb1",
                tier="RAN-MEC",
                capacity=ResourceVector(cpu=12.0, ram=24.0, gpu=4608.0, vram=16.0),
                used=ResourceVector(cpu=9.0, ram=16.0, gpu=3225.6, vram=9.0),
                labels={
                    "kubernetes.io/hostname": "mec-ran-gnb1",
                    "site": "gnb1",
                    "mec-tier": "RAN-MEC",
                    "hardware-type": "gpu",
                },
            ),
            Node(
                name="mec-cn-core",
                tier="CN-MEC",
                capacity=ResourceVector(cpu=32.0, ram=64.0, gpu=0.0, vram=0.0),
                used=ResourceVector(cpu=6.0, ram=14.0, gpu=0.0, vram=0.0),
                labels={
                    "kubernetes.io/hostname": "mec-cn-core",
                    "site": "core",
                    "mec-tier": "CN-MEC",
                    "hardware-type": "cpu",
                },
            ),
        ]

