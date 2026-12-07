"""SLO Telemetry Collector querying UPF Envoy Prometheus recording rules."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any
import urllib.parse
import urllib.request
import json
import re
import math
import time

try:
    from kubernetes import client as k8s_client, config as k8s_config
except ImportError:
    k8s_client = None
    k8s_config = None

from config.settings import KubernetesSettings, PrometheusSettings
from telemetry.base import MetricCollector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SLOMetricsSnapshot:
    """SLO and in-flight request telemetry snapshot from UPF Envoy / Prometheus / vLLM."""

    # Active evaluated metric (RTT or TTFT)
    p90_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    mean_latency_ms: float = 0.0

    # Explicit Full Response Time (RTT / e2e latency)
    rtt_p90_ms: float = 0.0
    rtt_p50_ms: float = 0.0
    rtt_mean_ms: float = 0.0

    # Explicit Time-to-First-Token (TTFT)
    ttft_p90_ms: float = 0.0
    ttft_p50_ms: float = 0.0
    ttft_mean_ms: float = 0.0

    active_metric: str = "rtt"  # "rtt" or "ttft"
    active_inflight_requests: int = 0
    # None means unavailable/incomplete, not zero. Timestamp uses monotonic time.
    vllm_outstanding_requests: float | None = None
    vllm_demand_sampled_at: float | None = None
    vllm_demand_ready_endpoints: int = 0
    node_p90_latency_ms: dict[str, float] = field(default_factory=dict)
    node_active_inflight: dict[str, int] = field(default_factory=dict)
    node_p90_rtt_ms: dict[str, float] = field(default_factory=dict)
    node_p90_ttft_ms: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _compute_percentiles_from_buckets(
    buckets: list[tuple[float, float]],
    total_count: float,
    total_sum: float,
) -> tuple[float, float, float]:
    """Compute (p50_ms, p90_ms, mean_ms) from cumulative histogram buckets."""
    if total_count <= 0 or not buckets:
        return 0.0, 0.0, 0.0
    # Group and aggregate counts by upper bound 'le'
    bucket_map: dict[float, float] = {}
    for le, bcount in buckets:
        bucket_map[le] = bucket_map.get(le, 0.0) + bcount
    sorted_b = sorted(bucket_map.items(), key=lambda x: x[0])
    p50_ms = 0.0
    p90_ms = 0.0
    for le, bcount in sorted_b:
        if bcount >= 0.50 * total_count and p50_ms == 0.0:
            p50_ms = le * 1000.0
        if bcount >= 0.90 * total_count and p90_ms == 0.0:
            p90_ms = le * 1000.0
            break
    mean_ms = (total_sum / total_count * 1000.0) if total_count > 0 else 0.0
    return p50_ms, p90_ms, mean_ms


class SLOCollector(MetricCollector[SLOMetricsSnapshot]):
    """Queries Prometheus recording rules and vLLM metrics for response time and active in-flight requests."""

    def __init__(
        self,
        settings: PrometheusSettings | None = None,
        mock_snapshot: SLOMetricsSnapshot | None = None,
        metric_mode: str = "rtt",
        collect_vllm_demand: bool = False,
    ) -> None:
        self._settings = settings or PrometheusSettings()
        self._mock_snapshot = mock_snapshot
        self._metric_mode = metric_mode.lower()
        self._collect_vllm_demand = collect_vllm_demand
        self._demand_discovery_verified = False
        self._prev_vllm_hist: dict[str, dict[str, Any]] = {}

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

    def _discover_ready_vllm_pod_endpoints(self) -> list[tuple[str, str]]:
        """Discover ready vLLM pod endpoints via Kubernetes API with fallback."""
        self._demand_discovery_verified = False
        default_fallback = [("cluster", "http://10.34.211.140:30088/metrics")]
        if k8s_client is None or k8s_config is None:
            return default_fallback

        try:
            settings = KubernetesSettings()
            if settings.kube_context:
                # Never silently discover demand from a different cluster than
                # the explicitly pinned controller actuator.
                try:
                    k8s_config.load_kube_config(config_file=settings.kubeconfig_path,
                                                context=settings.kube_context)
                except Exception:
                    return default_fallback
            else:
                try:
                    k8s_config.load_incluster_config()
                except Exception:
                    try:
                        k8s_config.load_kube_config()
                    except Exception:
                        return default_fallback

            v1 = k8s_client.CoreV1Api()
            ret = v1.list_namespaced_pod(
                namespace="services",
                label_selector="app=vllm-edge-inference",
                _request_timeout=1.5,
            )

            endpoints = []
            for pod in ret.items:
                if not pod.status or pod.status.phase != "Running":
                    continue
                if pod.metadata and pod.metadata.deletion_timestamp is not None:
                    continue
                if not pod.status.pod_ip:
                    continue
                if not pod.status.container_statuses or not all(cs.ready for cs in pod.status.container_statuses):
                    continue
                if not pod.status.conditions or not any(
                    condition.type == "Ready" and condition.status == "True"
                    for condition in pod.status.conditions
                ):
                    continue

                node_name = (pod.spec.node_name if pod.spec else None) or (pod.metadata.name if pod.metadata else None) or "vllm-pod"
                ip = pod.status.pod_ip
                endpoints.append((node_name, f"http://{ip}:8000/metrics"))

            if endpoints:
                self._demand_discovery_verified = True
                return endpoints
        except Exception:
            pass

        return default_fallback

    def _scrape_vllm_direct_telemetry(self) -> dict[str, Any]:
        """Directly query vLLM Prometheus metrics endpoints for RTT, TTFT, and active in-flight requests."""
        sampled_at = time.monotonic()
        endpoints = self._discover_ready_vllm_pod_endpoints()
        total_running = 0.0
        total_waiting = 0.0
        complete_endpoints = 0
        node_active: dict[str, int] = {}
        node_p90: dict[str, float] = {}
        node_ttft_p90: dict[str, float] = {}
        all_buckets: list[tuple[float, float]] = []
        all_ttft_buckets: list[tuple[float, float]] = []
        total_count = 0.0
        total_sum = 0.0
        total_ttft_count = 0.0
        total_ttft_sum = 0.0

        for node_name, url in endpoints:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "5g-placement-slo-collector"})
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    text = resp.read().decode("utf-8")
            except Exception:
                continue

            node_run = 0.0
            node_wait = 0.0
            found_run = False
            found_wait = False
            invalid_demand = False
            node_b_dict: dict[float, float] = {}
            node_cnt = 0.0
            node_s = 0.0
            node_tb_dict: dict[float, float] = {}
            node_tcnt = 0.0
            node_ts = 0.0

            for line in text.splitlines():
                if line.startswith("#"):
                    continue
                if re.match(r"^vllm:num_requests_running(?:\{|\s)", line):
                    m = re.search(r"\s+(\S+)\s*$", line)
                    if m:
                        try:
                            value = float(m.group(1))
                            if math.isfinite(value) and value >= 0:
                                node_run += value
                                found_run = True
                            else:
                                invalid_demand = True
                        except ValueError:
                            invalid_demand = True
                    else:
                        invalid_demand = True
                elif re.match(r"^vllm:num_requests_waiting(?:\{|\s)", line) and "by_reason" not in line:
                    m = re.search(r"\s+(\S+)\s*$", line)
                    if m:
                        try:
                            value = float(m.group(1))
                            if math.isfinite(value) and value >= 0:
                                node_wait += value
                                found_wait = True
                            else:
                                invalid_demand = True
                        except ValueError:
                            invalid_demand = True
                    else:
                        invalid_demand = True
                elif "vllm:e2e_request_latency_seconds_bucket" in line:
                    m_le = re.search(r'le="([^"]+)"', line)
                    m_val = re.search(r"([0-9.]+)\s*$", line)
                    if m_le and m_val:
                        le_str = m_le.group(1)
                        le = float("inf") if le_str == "+Inf" else float(le_str)
                        node_b_dict[le] = float(m_val.group(1))
                elif "vllm:e2e_request_latency_seconds_count" in line:
                    m = re.search(r"([0-9.]+)\s*$", line)
                    if m:
                        node_cnt += float(m.group(1))
                elif "vllm:e2e_request_latency_seconds_sum" in line:
                    m = re.search(r"([0-9.]+)\s*$", line)
                    if m:
                        node_s += float(m.group(1))
                elif "vllm:time_to_first_token_seconds_bucket" in line:
                    m_le = re.search(r'le="([^"]+)"', line)
                    m_val = re.search(r"([0-9.]+)\s*$", line)
                    if m_le and m_val:
                        le_str = m_le.group(1)
                        le = float("inf") if le_str == "+Inf" else float(le_str)
                        node_tb_dict[le] = float(m_val.group(1))
                elif "vllm:time_to_first_token_seconds_count" in line:
                    m = re.search(r"([0-9.]+)\s*$", line)
                    if m:
                        node_tcnt += float(m.group(1))
                elif "vllm:time_to_first_token_seconds_sum" in line:
                    m = re.search(r"([0-9.]+)\s*$", line)
                    if m:
                        node_ts += float(m.group(1))

            if found_run and found_wait and not invalid_demand:
                complete_endpoints += 1
            total_running += node_run
            total_waiting += node_wait
            inflight_node = int(node_run + node_wait)
            if inflight_node > 0:
                node_active[node_name] = inflight_node

            endpoint_key = f"{node_name}:{url}"
            prev = self._prev_vllm_hist.get(endpoint_key)

            if prev is not None:
                prev_cnt = prev.get("rtt_count", 0.0)
                delta_cnt = node_cnt - prev_cnt
                if delta_cnt > 0:
                    eff_rtt_cnt = delta_cnt
                    eff_rtt_s = max(0.0, node_s - prev.get("rtt_sum", 0.0))
                    prev_b = prev.get("rtt_buckets", {})
                    eff_rtt_b = [
                        (le, max(0.0, val - prev_b.get(le, 0.0)))
                        for le, val in node_b_dict.items()
                    ]
                elif delta_cnt < 0 and inflight_node > 0:
                    # Pod restarted while inflight
                    eff_rtt_cnt = node_cnt
                    eff_rtt_s = node_s
                    eff_rtt_b = list(node_b_dict.items())
                else:
                    eff_rtt_cnt = 0.0
                    eff_rtt_s = 0.0
                    eff_rtt_b = []

                prev_tcnt = prev.get("ttft_count", 0.0)
                delta_tcnt = node_tcnt - prev_tcnt
                if delta_tcnt > 0:
                    eff_ttft_cnt = delta_tcnt
                    eff_ttft_s = max(0.0, node_ts - prev.get("ttft_sum", 0.0))
                    prev_tb = prev.get("ttft_buckets", {})
                    eff_ttft_b = [
                        (le, max(0.0, val - prev_tb.get(le, 0.0)))
                        for le, val in node_tb_dict.items()
                    ]
                elif delta_tcnt < 0 and inflight_node > 0:
                    eff_ttft_cnt = node_tcnt
                    eff_ttft_s = node_ts
                    eff_ttft_b = list(node_tb_dict.items())
                else:
                    eff_ttft_cnt = 0.0
                    eff_ttft_s = 0.0
                    eff_ttft_b = []
            else:
                # First scrape of this pod: fall back to cumulative if inflight > 0
                if inflight_node > 0:
                    eff_rtt_cnt = node_cnt
                    eff_rtt_s = node_s
                    eff_rtt_b = list(node_b_dict.items())
                    eff_ttft_cnt = node_tcnt
                    eff_ttft_s = node_ts
                    eff_ttft_b = list(node_tb_dict.items())
                else:
                    eff_rtt_cnt = 0.0
                    eff_rtt_s = 0.0
                    eff_rtt_b = []
                    eff_ttft_cnt = 0.0
                    eff_ttft_s = 0.0
                    eff_ttft_b = []

            # Save raw cumulative counters for next delta scrape
            self._prev_vllm_hist[endpoint_key] = {
                "rtt_count": node_cnt,
                "rtt_sum": node_s,
                "rtt_buckets": dict(node_b_dict),
                "ttft_count": node_tcnt,
                "ttft_sum": node_ts,
                "ttft_buckets": dict(node_tb_dict),
            }

            total_count += eff_rtt_cnt
            total_sum += eff_rtt_s
            all_buckets.extend(eff_rtt_b)

            total_ttft_count += eff_ttft_cnt
            total_ttft_sum += eff_ttft_s
            all_ttft_buckets.extend(eff_ttft_b)

            if eff_rtt_cnt > 0:
                _, n_p90, _ = _compute_percentiles_from_buckets(eff_rtt_b, eff_rtt_cnt, eff_rtt_s)
                if n_p90 > 0:
                    node_p90[node_name] = n_p90
            if eff_ttft_cnt > 0:
                _, n_tp90, _ = _compute_percentiles_from_buckets(eff_ttft_b, eff_ttft_cnt, eff_ttft_s)
                if n_tp90 > 0:
                    node_ttft_p90[node_name] = n_tp90

        total_inflight = int(total_running + total_waiting)
        p50_val, p90_val, mean_val = _compute_percentiles_from_buckets(all_buckets, total_count, total_sum)
        ttft_p50_val, ttft_p90_val, ttft_mean_val = _compute_percentiles_from_buckets(all_ttft_buckets, total_ttft_count, total_ttft_sum)

        # Do not inject artificial latency floors; reflect true percentiles directly
        if total_inflight == 0:
            p90_val = 0.0
            p50_val = 0.0
            mean_val = 0.0
            ttft_p90_val = 0.0
            ttft_p50_val = 0.0
            ttft_mean_val = 0.0

        return {
            "p90": p90_val,
            "p50": p50_val,
            "mean": mean_val,
            "ttft_p90": ttft_p90_val,
            "ttft_p50": ttft_p50_val,
            "ttft_mean": ttft_mean_val,
            "inflight": total_inflight,
            "demand": total_running + total_waiting if (
                self._demand_discovery_verified and endpoints and complete_endpoints == len(endpoints)
            ) else None,
            "demand_sampled_at": sampled_at,
            "demand_ready_endpoints": len(endpoints) if self._demand_discovery_verified else 0,
            "node_active": node_active,
            "node_p90": node_p90,
            "node_ttft_p90": node_ttft_p90,
        }

    def collect(self) -> SLOMetricsSnapshot:
        """Collect current P90/P50/Mean latency and active in-flight request counts."""
        if self._mock_snapshot is not None:
            return self._mock_snapshot

        p90_results = self._query_prometheus("upf:response_time_ms:p90")
        p50_results = self._query_prometheus("upf:response_time_ms:p50")
        mean_results = self._query_prometheus("upf:response_time_ms:mean")
        active_results = self._query_prometheus("upf:requests:active")

        # Prefer client-side E2E TTFT p90 from UE Collector (15s sliding window, in seconds -> ms)
        ue_ttft_p90_results = self._query_prometheus(
            'ue_request_attempt_duration_p90_seconds{job="ue-telemetry"}'
        )

        # Optional recording rules for TTFT if configured in Prometheus (fallback when UE Collector has no samples)
        ttft_p90_results = self._query_prometheus("upf:ttft_ms:p90") or self._query_prometheus("vllm:ttft_ms:p90")
        ttft_p50_results = self._query_prometheus("upf:ttft_ms:p50") or self._query_prometheus("vllm:ttft_ms:p50")
        ttft_mean_results = self._query_prometheus("upf:ttft_ms:mean") or self._query_prometheus("vllm:ttft_ms:mean")

        envoy_pending_results = self._query_prometheus("sum(envoy_cluster_upstream_rq_pending_active)")
        envoy_5xx_results = self._query_prometheus('sum(rate(envoy_cluster_upstream_rq_xx{envoy_response_code_class="5"}[15s]))')

        node_p90: dict[str, float] = {}
        for item in p90_results:
            node = item.get("metric", {}).get("node") or item.get("metric", {}).get("upf") or "default"
            try:
                node_p90[node] = float(item.get("value", [0, 0])[1])
            except (IndexError, ValueError):
                pass
        node_ttft_p90: dict[str, float] = {}
        for item in ttft_p90_results:
            node = item.get("metric", {}).get("node") or item.get("metric", {}).get("upf") or "default"
            try:
                node_ttft_p90[node] = float(item.get("value", [0, 0])[1])
            except (IndexError, ValueError):
                pass

        ue_ttft_p90_ms = 0.0
        for item in ue_ttft_p90_results:
            try:
                val = float(item.get("value", [0, 0])[1]) * 1000.0
                if math.isfinite(val) and val > ue_ttft_p90_ms:
                    ue_ttft_p90_ms = val
            except (IndexError, ValueError, TypeError):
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
        overall_ttft_p90 = ue_ttft_p90_ms if ue_ttft_p90_ms > 0.0 else (
            max(node_ttft_p90.values()) if node_ttft_p90 else 0.0
        )
        total_inflight = sum(node_active.values())

        # Add Envoy pending queue requests to total in-flight
        envoy_pending = 0
        if envoy_pending_results:
            try:
                envoy_pending = int(float(envoy_pending_results[0].get("value", [0, 0])[1]))
            except (IndexError, ValueError):
                pass
        total_inflight += max(0, envoy_pending)

        # Retain all upstream 5xx failures as telemetry, not synthetic demand.
        envoy_5xx_rate = 0.0
        if envoy_5xx_results:
            try:
                envoy_5xx_rate = float(envoy_5xx_results[0].get("value", [0, 0])[1])
            except (IndexError, ValueError):
                pass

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

        ttft_p50_val = 0.0
        if ttft_p50_results:
            try:
                ttft_p50_val = max(float(x.get("value", [0, 0])[1]) for x in ttft_p50_results)
            except (IndexError, ValueError):
                pass

        ttft_mean_val = 0.0
        if ttft_mean_results:
            try:
                ttft_mean_val = max(float(x.get("value", [0, 0])[1]) for x in ttft_mean_results)
            except (IndexError, ValueError):
                pass

        # Direct vLLM scraping:
        # - Always in TTFT mode when Prometheus TTFT is missing/zero or in-flight requests are missing
        # - Fallback in RTT mode when requests are actively in-flight in vLLM but Envoy reporting is absent or zero
        should_scrape_vllm = (
            self._collect_vllm_demand
            or (self._metric_mode == "ttft" and (overall_ttft_p90 == 0.0 or total_inflight == 0))
            or (overall_p90 == 0.0 and total_inflight == 0)
        )
        vllm_fb: dict[str, Any] = {}
        if should_scrape_vllm:
            vllm_fb = self._scrape_vllm_direct_telemetry()
            inflight_fb = vllm_fb.get("inflight", 0)
            if inflight_fb > 0 or self._metric_mode == "ttft":
                fb_p90 = vllm_fb.get("p90", 0.0)
                if overall_p90 == 0.0 and fb_p90 > 0:
                    overall_p90 = fb_p90
                    p50_val = vllm_fb.get("p50", 0.0)
                    mean_val = vllm_fb.get("mean", 0.0)
                fb_ttft_p90 = vllm_fb.get("ttft_p90", 0.0)
                if overall_ttft_p90 == 0.0 and fb_ttft_p90 > 0:
                    overall_ttft_p90 = fb_ttft_p90
                    ttft_p50_val = vllm_fb.get("ttft_p50", 0.0)
                    ttft_mean_val = vllm_fb.get("ttft_mean", 0.0)
                if total_inflight == 0 and inflight_fb > 0:
                    total_inflight = inflight_fb
                if vllm_fb.get("node_active"):
                    node_active.update(vllm_fb["node_active"])
                if vllm_fb.get("node_p90") and not node_p90:
                    node_p90.update(vllm_fb["node_p90"])
                if vllm_fb.get("node_ttft_p90") and not node_ttft_p90:
                    node_ttft_p90.update(vllm_fb["node_ttft_p90"])

        # Determine active metric to evaluate against SLO
        if self._metric_mode == "ttft":
            active_p90 = overall_ttft_p90
            active_p50 = ttft_p50_val
            active_mean = ttft_mean_val
            active_node_p90 = node_ttft_p90
        else:
            active_p90 = overall_p90
            active_p50 = p50_val
            active_mean = mean_val
            active_node_p90 = node_p90

        return SLOMetricsSnapshot(
            p90_latency_ms=active_p90,
            p50_latency_ms=active_p50,
            mean_latency_ms=active_mean,
            rtt_p90_ms=overall_p90,
            rtt_p50_ms=p50_val,
            rtt_mean_ms=mean_val,
            ttft_p90_ms=overall_ttft_p90,
            ttft_p50_ms=ttft_p50_val,
            ttft_mean_ms=ttft_mean_val,
            active_metric=self._metric_mode,
            active_inflight_requests=total_inflight,
            vllm_outstanding_requests=vllm_fb.get("demand"),
            vllm_demand_sampled_at=vllm_fb.get("demand_sampled_at"),
            vllm_demand_ready_endpoints=vllm_fb.get("demand_ready_endpoints", 0),
            node_p90_latency_ms=active_node_p90,
            node_active_inflight=node_active,
            node_p90_rtt_ms=node_p90,
            node_p90_ttft_ms=node_ttft_p90,
            raw={
                "p90": p90_results,
                "p50": p50_results,
                "mean": mean_results,
                "active": active_results,
                "ue_ttft_p90": ue_ttft_p90_results,
                "ttft_p90": ttft_p90_results,
                "ttft_p50": ttft_p50_results,
                "ttft_mean": ttft_mean_results,
                "envoy_pending": envoy_pending_results,
                "envoy_5xx": envoy_5xx_results,
                "envoy_5xx_rate": envoy_5xx_rate,
            },
        )
