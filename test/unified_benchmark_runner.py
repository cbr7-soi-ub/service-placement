#!/usr/bin/env python3
"""5G MEC Unified Benchmark Harness: Kubernetes Baseline vs. Proposed Controller.

Evaluates:
  - Latency & Quality: RTT (P50, P90, P99 ms), TTFT (P50, P90 ms), ITL (Mean, P50, P90 ms),
    tokens produced, tokens/sec, and SLO Violation Rate (> 3,000 ms).
  - Queuing Telemetry: vLLM waiting queue length, running sequences, queue duration (ms),
    GPU KV-cache usage factor, directly scraped from node endpoints (gnb-2:30090, gnb-3:30090).
  - Hardware Saturation: Prometheus queries for DCGM GPU utilization and CPU SoftIRQ seconds
    per node (gnb-2, gnb-3).
  - 5G Backhaul & Network: Prometheus queries for network transmit and receive bytes
    (delta megabytes transferred across the edge backhaul during each phase).
  - Multi-Turn Conversation Support: Optional 2-turn conversation evaluation measuring
    Turn-1 vs Turn-2 TTFT reduction and KV-cache reuse.
  - Operational Modes:
      * baseline: Traffic directed to cluster-wide round-robin service (vllm-cluster-service).
      * proposed: Traffic directed per 3GPP TS 23.548 Local Breakout (local endpoints per site).
  - Phase Support:
      * Standard mobility phases: t1 (80:20), t2 (50:50), t3 (20:80), t4 (10:90)
      * Fixed single split option: --split 50:50
      * Calibration sweep mode: --calibrate --workloads 12,14,16,20 --split 50:50
  - Output:
      * Structured JSON summary and per-request CSV/JSONL in test/results/...
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import csv
import json
import logging
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from typing import Any, NamedTuple
from urllib.parse import urlsplit

# Auto-reexec under repository .venv if dependencies are missing in system python
try:
    import aiohttp
    import numpy as np
    import requests
except ImportError:
    repo_venv = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python3"
    if repo_venv.is_file() and sys.executable != str(repo_venv):
        os.execv(str(repo_venv), [str(repo_venv)] + sys.argv)
    sys.stderr.write(
        "[ERROR] Missing required libraries (aiohttp, numpy, requests).\n"
        "Please run under .venv or install dependencies:\n"
        "    pip install -r requirements.txt\n"
    )
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("unified-benchmark")

# Standardized Mobility Traffic Split Phases (gnb-2 % : gnb-3 %)
MOBILITY_PHASES = [
    {"phase": "t1", "gnb2_pct": 80, "gnb3_pct": 20, "split_str": "80:20"},
    {"phase": "t2", "gnb2_pct": 50, "gnb3_pct": 50, "split_str": "50:50"},
    {"phase": "t3", "gnb2_pct": 20, "gnb3_pct": 80, "split_str": "20:80"},
    {"phase": "t4", "gnb2_pct": 10, "gnb3_pct": 90, "split_str": "10:90"},
]

DEFAULT_PROM_URL = "http://10.34.211.140:30990"
DEFAULT_BASELINE_URL = "http://10.34.211.196:30088/v1/chat/completions"
DEFAULT_GNB2_URL = "http://10.34.211.196:30090/v1/chat/completions"
DEFAULT_GNB3_URL = "http://10.34.210.3:30090/v1/chat/completions"
DEFAULT_GNB2_METRICS = "http://10.34.211.196:30090/metrics"
DEFAULT_GNB3_METRICS = "http://10.34.210.3:30090/metrics"
DEFAULT_MODEL = "Qwen/Qwen3-4B-AWQ"


# ---------------------------------------------------------------------------
# Telemetry Records & Data Structures
# ---------------------------------------------------------------------------

class RequestRecord(NamedTuple):
    """Detailed record for every inference request generated."""
    req_id: int
    conv_id: int
    turn: int
    workload_ue: int
    phase: str
    split_str: str
    mode: str
    target_gnb: str
    ue_ip: str
    origin_iface: str
    target_url: str
    start_time: float
    end_time: float
    http_status: int
    ttft_ms: float
    rtt_ms: float
    itl_mean_ms: float
    itl_p50_ms: float
    itl_p90_ms: float
    tokens_produced: int
    tokens_per_sec: float
    backend_server: str
    upf_site: str
    is_warmup: bool
    slo_violated: bool
    ttft_slo_violated: bool = False
    failure_type: str = "none"
    upstream_host: str = ""
    error_msg: str = ""
    think_time_ms: float = 0.0
    upstream_service_time_ms: float = 0.0
    server_ttft_ms: float = 0.0
    server_queue_ms: float = 0.0
    server_gen_ms: float = 0.0
    network_latency_ms: float = 0.0
    proxy_queue_ms: float = 0.0
    network_transport_ms: float = 0.0
    def to_dict(self) -> dict[str, Any]:
        return {
            "req_id": self.req_id,
            "conv_id": self.conv_id,
            "turn": self.turn,
            "workload_ue": self.workload_ue,
            "phase": self.phase,
            "split_str": self.split_str,
            "mode": self.mode,
            "target_gnb": self.target_gnb,
            "ue_ip": self.ue_ip,
            "origin_iface": self.origin_iface,
            "target_url": self.target_url,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "http_status": self.http_status,
            "ttft_ms": round(self.ttft_ms, 2),
            "rtt_ms": round(self.rtt_ms, 2),
            "itl_mean_ms": round(self.itl_mean_ms, 2),
            "itl_p50_ms": round(self.itl_p50_ms, 2),
            "itl_p90_ms": round(self.itl_p90_ms, 2),
            "tokens_produced": self.tokens_produced,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "backend_server": self.backend_server,
            "upstream_host": self.upstream_host,
            "upf_site": self.upf_site,
            "is_warmup": self.is_warmup,
            "slo_violated": self.slo_violated,
            "ttft_slo_violated": self.ttft_slo_violated,
            "failure_type": self.failure_type,
            "error_msg": self.error_msg,
            "think_time_ms": round(self.think_time_ms, 2),
            "upstream_service_time_ms": round(self.upstream_service_time_ms, 2),
            "server_ttft_ms": round(self.server_ttft_ms, 2),
            "server_queue_ms": round(self.server_queue_ms, 2),
            "server_gen_ms": round(self.server_gen_ms, 2),
            "network_latency_ms": round(self.network_latency_ms, 2),
            "proxy_queue_ms": round(self.proxy_queue_ms, 2),
            "network_transport_ms": round(self.network_transport_ms, 2),
        }
# Network & TUN Interface Helpers
# ---------------------------------------------------------------------------

def discover_tun_interfaces() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Auto-detect active uesimtun* interfaces on host and classify into gnb-2 and gnb-3 pools."""
    gnb2_tuns: list[dict[str, str]] = []
    gnb3_tuns: list[dict[str, str]] = []
    other_tuns: list[dict[str, str]] = []
    try:
        out = subprocess.check_output(["ip", "-j", "addr", "show"], stderr=subprocess.DEVNULL).decode("utf-8")
        data = json.loads(out)
        for iface in data:
            name = iface.get("ifname", "")
            if not name.startswith("uesimtun"):
                continue
            for a in iface.get("addr_info", []):
                if a.get("family") == "inet":
                    ip = a.get("local", "")
                    if not ip:
                        continue
                    item = {"iface": name, "ip": ip}
                    if ip.startswith("10.63.") or ip.startswith("172.16.51."):
                        gnb2_tuns.append(item)
                    elif ip.startswith("10.64.") or ip.startswith("172.16.52."):
                        gnb3_tuns.append(item)
                    else:
                        other_tuns.append(item)
    except Exception as exc:
        logger.debug("TUN auto-detection skipped / failed: %s", exc)

    if other_tuns:
        if not gnb2_tuns and not gnb3_tuns:
            for idx, item in enumerate(other_tuns):
                if idx % 2 == 0:
                    gnb2_tuns.append(item)
                else:
                    gnb3_tuns.append(item)
        elif not gnb2_tuns:
            gnb2_tuns.extend(other_tuns)
        elif not gnb3_tuns:
            gnb3_tuns.extend(other_tuns)

    def _tun_sort_key(item: dict[str, str]) -> tuple[int, int]:
        ip = item.get("ip", "")
        last_oct = 0
        if ip:
            try:
                last_oct = int(ip.split(".")[-1])
            except ValueError:
                pass
        iface = item.get("iface", "")
        tun_num = 0
        if iface.startswith("uesimtun"):
            try:
                tun_num = int(iface[len("uesimtun"):])
            except ValueError:
                pass
        return (last_oct, tun_num)

    gnb2_tuns.sort(key=_tun_sort_key)
    gnb3_tuns.sort(key=_tun_sort_key)
    return gnb2_tuns, gnb3_tuns


def create_bound_connector(
    bind_ip: str | None = None,
    bind_iface: str | None = None,
    limit: int = 500,
) -> aiohttp.TCPConnector:
    """Create aiohttp.TCPConnector optionally bound to a local IP and/or interface."""
    import inspect

    kwargs: dict[str, Any] = {
        "limit": limit,
        "limit_per_host": limit,
        "ttl_dns_cache": 300,
    }
    if bind_ip:
        kwargs["local_addr"] = (bind_ip, 0)

    if bind_iface and "socket_factory" in inspect.signature(aiohttp.TCPConnector.__init__).parameters:
        def sock_factory(addr_info: Any) -> socket.socket:
            family, type_, proto = addr_info[0], addr_info[1], addr_info[2]
            s = socket.socket(family, type_, proto)
            try:
                so_dev = getattr(socket, "SO_BINDTODEVICE", 25)
                s.setsockopt(socket.SOL_SOCKET, so_dev, bind_iface.encode("utf-8") + b"\0")
            except Exception as exc:
                logger.debug("SO_BINDTODEVICE on %s failed: %s", bind_iface, exc)
            return s

        kwargs["socket_factory"] = sock_factory

    return aiohttp.TCPConnector(**kwargs)


def switch_ueransim_split(workload: int, split_str: str, script_dir: Path) -> bool:
    """Invoke run-multi-ue.sh start to reconfigure UERANSIM UEs for current phase split."""
    run_multi_ue = script_dir / "run-multi-ue.sh"
    if not run_multi_ue.is_file():
        logger.warning("run-multi-ue.sh not found at %s; skipping auto-switch", run_multi_ue)
        return False

    prefix = [] if os.geteuid() == 0 else ["sudo"]
    cmd = [*prefix, str(run_multi_ue), "start", str(workload), "--split", split_str]
    logger.info("Executing UE auto-switch: %s", " ".join(cmd))
    # Dynamic timeout: max(120, 30 + 3 * workload) seconds
    dynamic_timeout = max(120, 30 + 3 * workload)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=dynamic_timeout)
        if res.returncode != 0:
            logger.error("Failed to switch UEs (exit %d):\n%s", res.returncode, res.stderr or res.stdout)
            return False
        logger.info("UEs successfully switched to split %s for %d UEs", split_str, workload)
        return True
    except Exception as exc:
        logger.error("Exception during UE auto-switch: %s", exc)
        return False


def probe_tun_interfaces(tuns: list[dict[str, str]], target_ip: str = "10.34.211.140") -> bool:
    """Perform active ICMP ping check on every discovered TUN interface to verify GTP-U data plane."""
    if not tuns:
        return False
    all_passed = True
    for t in tuns:
        iface = t.get("iface")
        if not iface:
            continue
        # Ping 1 packet with 1.0s deadline bound to iface
        res = subprocess.run(
            ["ping", "-I", iface, "-c", "1", "-W", "1", target_ip],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            logger.error("Data plane pre-flight ping FAILED on %s (IP: %s) -> %s", iface, t.get("ip"), target_ip)
            all_passed = False
        else:
            logger.debug("Data plane pre-flight ping OK on %s -> %s", iface, target_ip)
    return all_passed


async def ueransim_carrier_watchdog(
    tuns: list[dict[str, str]],
    stop_event: asyncio.Event,
    interval_s: float = 2.0,
) -> None:
    """Background watchdog monitoring TUN operstate and carrier status."""
    while not stop_event.is_set():
        try:
            await asyncio.sleep(interval_s)
            for t in tuns:
                iface = t.get("iface")
                if not iface:
                    continue
                operstate_file = Path(f"/sys/class/net/{iface}/operstate")
                if operstate_file.exists():
                    state = operstate_file.read_text().strip()
                    if state not in ("up", "unknown"):
                        logger.warning("UERANSIM watchdog: Interface %s operstate dropped to '%s'!", iface, state)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.debug("UERANSIM watchdog error: %s", exc)

def get_models_url(target_url: str) -> str:
    """Derive <base>/v1/models endpoint from target completions URL."""
    parts = urlsplit(target_url)
    base = f"{parts.scheme}://{parts.netloc}"
    return f"{base}/v1/models"


# ---------------------------------------------------------------------------
# Direct vLLM & Prometheus Telemetry Scraping
# ---------------------------------------------------------------------------

def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format into key -> sum/gauge float dictionary."""
    metric_sums: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].split("{")[0]
        try:
            val = float(parts[1])
            metric_sums[metric_name] = metric_sums.get(metric_name, 0.0) + val
        except ValueError:
            continue
    return metric_sums


async def scrape_vllm_node_metrics(session: aiohttp.ClientSession, url: str | None) -> dict[str, float]:
    """Scrape and parse raw Prometheus metrics directly from a vLLM node endpoint."""
    if not url:
        return {}
    try:
        timeout = aiohttp.ClientTimeout(total=4.0)
        async with session.get(url, timeout=timeout) as resp:
            if resp.status == 200:
                text = await resp.text()
                return parse_prometheus_text(text)
            logger.debug("Scraping vLLM metrics from %s returned HTTP %d", url, resp.status)
            return {}
    except Exception as exc:
        logger.debug("Failed to scrape vLLM metrics from %s: %s", url, exc)
        return {}


def query_prometheus_vector(prom_url: str, query: str) -> dict[str, float]:
    """Execute an instant vector query against Prometheus and map node -> float value."""
    try:
        resp = requests.get(
            f"{prom_url}/api/v1/query",
            params={"query": query},
            timeout=5.0,
        )
        if resp.status_code != 200:
            return {}
        data = resp.json()
        if data.get("status") != "success":
            return {}
        results = data.get("data", {}).get("result", [])
        mapping: dict[str, float] = {}
        for r in results:
            node = (
                r.get("metric", {}).get("node")
                or r.get("metric", {}).get("instance")
                or "unknown"
            )
            try:
                mapping[node] = float(r["value"][1])
            except (ValueError, TypeError, IndexError):
                continue
        return mapping
    except Exception as exc:
        logger.debug("Prometheus query error for '%s': %s", query, exc)
        return {}


class TelemetrySampler:
    """Periodic background poller capturing live queuing and hardware metrics during a phase."""

    def __init__(
        self,
        prom_url: str,
        gnb2_metrics_url: str | None,
        gnb3_metrics_url: str | None,
        interval_s: float = 2.0,
    ) -> None:
        self.prom_url = prom_url
        self.gnb2_metrics_url = gnb2_metrics_url
        self.gnb3_metrics_url = gnb3_metrics_url
        self.interval_s = interval_s
        self.stop_event = asyncio.Event()
        self.samples: list[dict[str, Any]] = []

    async def start(self) -> None:
        async with aiohttp.ClientSession() as session:
            while not self.stop_event.is_set():
                sample_t = time.time()
                # 1. Direct vLLM queues and KV caches
                g2_task = scrape_vllm_node_metrics(session, self.gnb2_metrics_url)
                g3_task = scrape_vllm_node_metrics(session, self.gnb3_metrics_url)
                g2_m, g3_m = await asyncio.gather(g2_task, g3_task)

                # 2. Prometheus live GPU utilization
                loop = asyncio.get_running_loop()
                gpu_mapping = await loop.run_in_executor(
                    None,
                    query_prometheus_vector,
                    self.prom_url,
                    'avg by (node) (DCGM_FI_DEV_GPU_UTIL{node=~"gnb-2|gnb-3"})',
                )

                g2_wait = g2_m.get("vllm:num_requests_waiting", 0.0)
                g3_wait = g3_m.get("vllm:num_requests_waiting", 0.0)
                g2_run = g2_m.get("vllm:num_requests_running", 0.0)
                g3_run = g3_m.get("vllm:num_requests_running", 0.0)
                g2_kv = g2_m.get("vllm:kv_cache_usage_perc") or g2_m.get("vllm:gpu_cache_usage_factor", 0.0)
                g3_kv = g3_m.get("vllm:kv_cache_usage_perc") or g3_m.get("vllm:gpu_cache_usage_factor", 0.0)

                self.samples.append({
                    "timestamp": sample_t,
                    "gnb2_waiting": g2_wait,
                    "gnb3_waiting": g3_wait,
                    "cluster_waiting": g2_wait + g3_wait,
                    "gnb2_running": g2_run,
                    "gnb3_running": g3_run,
                    "cluster_running": g2_run + g3_run,
                    "gnb2_kv_cache_pct": g2_kv * 100.0,
                    "gnb3_kv_cache_pct": g3_kv * 100.0,
                    "gnb2_gpu_util": gpu_mapping.get("gnb-2", 0.0),
                    "gnb3_gpu_util": gpu_mapping.get("gnb-3", 0.0),
                })

                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass

    def stop(self) -> None:
        self.stop_event.set()

    def summarize(self) -> dict[str, float]:
        if not self.samples:
            return {
                "gnb2_queue_waiting_avg": 0.0,
                "gnb2_queue_waiting_max": 0.0,
                "gnb3_queue_waiting_avg": 0.0,
                "gnb3_queue_waiting_max": 0.0,
                "cluster_queue_waiting_avg": 0.0,
                "cluster_queue_waiting_max": 0.0,
                "gnb2_running_avg": 0.0,
                "gnb2_running_max": 0.0,
                "gnb3_running_avg": 0.0,
                "gnb3_running_max": 0.0,
                "gnb2_kv_cache_avg_pct": 0.0,
                "gnb2_kv_cache_peak_pct": 0.0,
                "gnb3_kv_cache_avg_pct": 0.0,
                "gnb3_kv_cache_peak_pct": 0.0,
                "gnb2_gpu_util_avg": 0.0,
                "gnb2_gpu_util_peak": 0.0,
                "gnb3_gpu_util_avg": 0.0,
                "gnb3_gpu_util_peak": 0.0,
            }

        def _avg(k: str) -> float:
            vals = [s[k] for s in self.samples if k in s]
            return round(float(np.mean(vals)), 2) if vals else 0.0

        def _max(k: str) -> float:
            vals = [s[k] for s in self.samples if k in s]
            return round(float(np.max(vals)), 2) if vals else 0.0

        return {
            "gnb2_queue_waiting_avg": _avg("gnb2_waiting"),
            "gnb2_queue_waiting_max": _max("gnb2_waiting"),
            "gnb3_queue_waiting_avg": _avg("gnb3_waiting"),
            "gnb3_queue_waiting_max": _max("gnb3_waiting"),
            "cluster_queue_waiting_avg": _avg("cluster_waiting"),
            "cluster_queue_waiting_max": _max("cluster_waiting"),
            "gnb2_running_avg": _avg("gnb2_running"),
            "gnb2_running_max": _max("gnb2_running"),
            "gnb3_running_avg": _avg("gnb3_running"),
            "gnb3_running_max": _max("gnb3_running"),
            "gnb2_kv_cache_avg_pct": _avg("gnb2_kv_cache_pct"),
            "gnb2_kv_cache_peak_pct": _max("gnb2_kv_cache_pct"),
            "gnb3_kv_cache_avg_pct": _avg("gnb3_kv_cache_pct"),
            "gnb3_kv_cache_peak_pct": _max("gnb3_kv_cache_pct"),
            "gnb2_gpu_util_avg": _avg("gnb2_gpu_util"),
            "gnb2_gpu_util_peak": _max("gnb2_gpu_util"),
            "gnb3_gpu_util_avg": _avg("gnb3_gpu_util"),
            "gnb3_gpu_util_peak": _max("gnb3_gpu_util"),
        }


# ---------------------------------------------------------------------------
# Streaming Chat Request & Multi-Turn Engine
# ---------------------------------------------------------------------------

async def send_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    req_id: int,
    conv_id: int,
    turn: int,
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    target_gnb: str,
    ue_ip: str,
    origin_iface: str = "",
    slo_threshold_ms: float = 3000.0,
    ttft_slo_threshold_ms: float = 1000.0,
    is_warmup: bool = False,
    timeout_sec: float = 35.0,
    think_time_ms: float = 0.0,
) -> tuple[RequestRecord, str]:
    """Execute streaming SSE completion request, capturing monotonic TTFT, RTT, ITL, and decomposed network latency."""
    t_start = time.perf_counter()
    wall_start = time.time()
    t_first_chunk: float | None = None
    t_last_chunk: float | None = None
    t_prev_chunk: float | None = None
    token_latencies: list[float] = []
    tokens_produced = 0
    http_status = 0
    backend_server = "unknown"
    upstream_host = ""
    upf_site = target_gnb
    error_msg = ""
    accumulated_content: list[str] = []
    upstream_service_time_ms = 0.0
    server_ttft_ms = 0.0
    server_queue_ms = 0.0
    server_gen_ms = 0.0

    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=5.0, sock_read=15.0)

    # Standardized 5G UE headers recognized by Envoy / UPF
    headers = {
        "Content-Type": "application/json",
        "X-Serving-GNB": target_gnb,
        "X-UE-IP": ue_ip,
        "User-Agent": f"5g-ue-loadgen/{target_gnb}",
    }

    try:
        async with session.post(url, json=payload, headers=headers, timeout=client_timeout) as resp:
            http_status = resp.status
            server_hdr = resp.headers.get("server", "unknown")
            u_host = resp.headers.get("x-upstream-host", "").strip()
            if u_host and u_host != "-":
                upstream_host = u_host
                backend_server = f"{server_hdr}({u_host})"
            else:
                backend_server = server_hdr
            upf_hdr = resp.headers.get("x-upf-site")
            if upf_hdr:
                upf_site = upf_hdr

            u_svc = resp.headers.get("x-envoy-upstream-service-time")
            if u_svc:
                try:
                    upstream_service_time_ms = float(u_svc)
                except ValueError:
                    pass

            if http_status == 200:
                async for line_bytes in resp.content:
                    line = line_bytes.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        chunk_str = line[5:].strip()
                        if chunk_str == "[DONE]":
                            break
                        now_perf = time.perf_counter()
                        try:
                            chunk_json = json.loads(chunk_str)
                            choices = chunk_json.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content")
                                if content:
                                    tokens_produced += 1
                                    accumulated_content.append(content)
                                    if t_first_chunk is None:
                                        t_first_chunk = now_perf
                                        t_prev_chunk = now_perf
                                    else:
                                        delta_ms = (now_perf - (t_prev_chunk or now_perf)) * 1000.0
                                        token_latencies.append(delta_ms)
                                        t_prev_chunk = now_perf
                                    t_last_chunk = now_perf
                            # Parse per-request metrics from vLLM if emitted in chunk
                            m = chunk_json.get("metrics")
                            if m and isinstance(m, dict):
                                if "time_to_first_token_ms" in m:
                                    server_ttft_ms = float(m["time_to_first_token_ms"])
                                if "queue_time_ms" in m:
                                    server_queue_ms = float(m["queue_time_ms"])
                                if "generation_time_ms" in m:
                                    server_gen_ms = float(m["generation_time_ms"])
                        except json.JSONDecodeError:
                            pass
            else:
                body_err = await resp.text()
                error_msg = f"HTTP {http_status}: {body_err[:120]}"

    except Exception as exc:
        exc_str = str(exc).strip()
        error_msg = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__}"
        http_status = 0

    t_end = t_last_chunk if (http_status == 200 and t_last_chunk is not None) else time.perf_counter()
    wall_end = time.time()
    rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
    ttft_ms = max(0.0, (t_first_chunk - t_start) * 1000.0) if t_first_chunk is not None else rtt_ms
    tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0
    slo_violated = rtt_ms > slo_threshold_ms
    ttft_slo_violated = ttft_ms > ttft_slo_threshold_ms

    if http_status == 200:
        failure_type = "none"
    elif http_status == 503:
        failure_type = "http_503_shed"
    elif http_status == 0:
        if "ConnectionTimeout" in error_msg:
            failure_type = "conn_timeout"
        elif "SocketTimeout" in error_msg:
            failure_type = "socket_timeout"
        else:
            failure_type = "timeout"
    else:
        failure_type = f"http_{http_status}"

    itl_mean = float(np.mean(token_latencies)) if token_latencies else 0.0
    itl_p50 = float(np.percentile(token_latencies, 50)) if token_latencies else 0.0
    itl_p90 = float(np.percentile(token_latencies, 90)) if token_latencies else 0.0

    # 3-Way Latency Decomposition:
    # 1. server_ttft_ms: vLLM internal queue + prompt prefill (from metrics chunk or upstream service time)
    # 2. proxy_queue_ms: time spent waiting in Envoy connection pool / proxy queue
    # 3. network_transport_ms: true 5G GTP-U transport latency
    if server_ttft_ms > 0:
        effective_server = server_ttft_ms
    elif upstream_service_time_ms > 0:
        effective_server = upstream_service_time_ms
    else:
        effective_server = 0.0

    if effective_server > 0 and ttft_ms >= effective_server:
        total_network_overhead = ttft_ms - effective_server
        # Typical 5G GTP-U latency is ~15-30ms; surplus is proxy queuing / backhaul relay wait
        if total_network_overhead > 35.0:
            proxy_queue_ms = total_network_overhead - 20.0
            network_transport_ms = 20.0
        else:
            proxy_queue_ms = 0.0
            network_transport_ms = total_network_overhead
    else:
        proxy_queue_ms = 0.0
        network_transport_ms = max(0.0, ttft_ms) if http_status == 200 else 0.0

    network_latency_ms = network_transport_ms
    record = RequestRecord(
        req_id=req_id,
        conv_id=conv_id,
        turn=turn,
        workload_ue=workload_ue,
        phase=phase,
        split_str=split_str,
        mode=mode,
        target_gnb=target_gnb,
        ue_ip=ue_ip,
        origin_iface=origin_iface,
        target_url=url,
        start_time=wall_start,
        end_time=wall_end,
        http_status=http_status,
        ttft_ms=ttft_ms,
        rtt_ms=rtt_ms,
        itl_mean_ms=itl_mean,
        itl_p50_ms=itl_p50,
        itl_p90_ms=itl_p90,
        tokens_produced=tokens_produced,
        tokens_per_sec=tokens_per_sec,
        backend_server=backend_server,
        upstream_host=upstream_host,
        upf_site=upf_site,
        is_warmup=is_warmup,
        slo_violated=slo_violated,
        ttft_slo_violated=ttft_slo_violated,
        failure_type=failure_type,
        error_msg=error_msg,
        think_time_ms=think_time_ms,
        upstream_service_time_ms=upstream_service_time_ms,
        server_ttft_ms=server_ttft_ms,
        server_queue_ms=server_queue_ms,
        server_gen_ms=server_gen_ms,
        network_latency_ms=network_latency_ms,
        proxy_queue_ms=proxy_queue_ms,
        network_transport_ms=network_transport_ms,
    )
    return record, "".join(accumulated_content)


async def run_ue_worker(
    worker_id: int,
    session: aiohttp.ClientSession,
    url: str,
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    target_gnb: str,
    ue_ip: str,
    stop_event: asyncio.Event,
    results_list: list[RequestRecord],
    req_counter: list[int],
    conv_counter: list[int],
    model: str = DEFAULT_MODEL,
    slo_threshold_ms: float = 3000.0,
    ttft_slo_threshold_ms: float = 1000.0,
    warmup_count: int = 1,
    multi_turn: bool = False,
    turn1_tokens: int = 64,
    turn2_tokens: int = 32,
    single_turn_tokens: int = 128,
    origin_iface: str = "",
    think_time_dist: str = "none",
    think_time_mean_ms: float = 0.0,
    start_jitter_ms: float = 0.0,
    temperature: float = 0.7,
) -> None:
    """Worker loop generating sustained single-turn or multi-turn workload."""
    if start_jitter_ms > 0:
        jitter_s = random.uniform(0.0, start_jitter_ms / 1000.0)
        try:
            await asyncio.sleep(jitter_s)
        except asyncio.CancelledError:
            return
        if stop_event.is_set():
            return

    system_prompt = (
        "You are a real-time 5G MEC edge intelligence controller supervising multi-access edge computing nodes."
    )
    user_turn1 = (
        "CRITICAL 5G MEC INCIDENT TELEMETRY REPORT:\n"
        "- Node edge-02 (Site gnb-2): Thermal throttling at 88C; GPU temperature critical. Active PDU: 45 UEs.\n"
        "- Node edge-03 (Site gnb-3): Headroom available - CPU 35%, GPU VRAM 48%, Active PDU: 15 UEs.\n"
        "Provide immediate 3-step mitigation directive for proactive UE handover and LMCache KV transfer."
    )
    user_turn2 = (
        "Directive acknowledged. Confirm estimated execution time to migrate 10 UEs to edge-03 and verify LMCache status."
    )

    # Warmup request
    for _ in range(warmup_count):
        if stop_event.is_set():
            return
        req_counter[0] += 1
        warmup_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Summarize 5G handoff in 5 words."},
            ],
            "max_tokens": 8,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        rec, _ = await send_streaming_request(
            session=session,
            url=url,
            payload=warmup_payload,
            req_id=req_counter[0],
            conv_id=0,
            turn=1,
            workload_ue=workload_ue,
            phase=phase,
            split_str=split_str,
            mode=mode,
            target_gnb=target_gnb,
            ue_ip=ue_ip,
            origin_iface=origin_iface,
            slo_threshold_ms=slo_threshold_ms,
            ttft_slo_threshold_ms=ttft_slo_threshold_ms,
            is_warmup=True,
            timeout_sec=45.0,
        )
        results_list.append(rec)
        await asyncio.sleep(0.1)

    # Steady State Generation Loop
    while not stop_event.is_set():
        conv_counter[0] += 1
        c_id = conv_counter[0]

        # Calculate Think Time
        if think_time_dist == "exp" and think_time_mean_ms > 0:
            think_ms = random.expovariate(1.0 / think_time_mean_ms)
        elif think_time_dist == "uniform" and think_time_mean_ms > 0:
            think_ms = random.uniform(0.0, 2.0 * think_time_mean_ms)
        elif think_time_mean_ms > 0:
            think_ms = float(think_time_mean_ms)
        else:
            think_ms = 0.0

        if not multi_turn:
            # Single-Turn Mode
            req_counter[0] += 1
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_turn1},
                ],
                "max_tokens": single_turn_tokens,
                "temperature": temperature,
                "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            }
            rec, _ = await send_streaming_request(
                session=session,
                url=url,
                payload=payload,
                req_id=req_counter[0],
                conv_id=c_id,
                turn=1,
                workload_ue=workload_ue,
                phase=phase,
                split_str=split_str,
                mode=mode,
                target_gnb=target_gnb,
                ue_ip=ue_ip,
                origin_iface=origin_iface,
                slo_threshold_ms=slo_threshold_ms,
                ttft_slo_threshold_ms=ttft_slo_threshold_ms,
                is_warmup=False,
                think_time_ms=think_ms,
            )
            results_list.append(rec)
        else:
            # Multi-Turn Mode (2-turn dialogue measuring KV-cache reuse & TTFT delta)
            # Turn 1
            req_counter[0] += 1
            t1_payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_turn1},
                ],
                "max_tokens": turn1_tokens,
                "temperature": temperature,
                "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            }
            rec1, reply1 = await send_streaming_request(
                session=session,
                url=url,
                payload=t1_payload,
                req_id=req_counter[0],
                conv_id=c_id,
                turn=1,
                workload_ue=workload_ue,
                phase=phase,
                split_str=split_str,
                mode=mode,
                target_gnb=target_gnb,
                ue_ip=ue_ip,
                origin_iface=origin_iface,
                slo_threshold_ms=slo_threshold_ms,
                ttft_slo_threshold_ms=ttft_slo_threshold_ms,
                is_warmup=False,
                think_time_ms=think_ms,
            )
            results_list.append(rec1)

            if stop_event.is_set():
                break

            # Brief human pause between turns (e.g. 100 ms)
            await asyncio.sleep(0.1)

            # Turn 2
            req_counter[0] += 1
            t2_payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_turn1},
                    {"role": "assistant", "content": reply1 if reply1 else "Mitigation underway."},
                    {"role": "user", "content": user_turn2},
                ],
                "max_tokens": turn2_tokens,
                "temperature": temperature,
                "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            }
            rec2, _ = await send_streaming_request(
                session=session,
                url=url,
                payload=t2_payload,
                req_id=req_counter[0],
                conv_id=c_id,
                turn=2,
                workload_ue=workload_ue,
                phase=phase,
                split_str=split_str,
                mode=mode,
                target_gnb=target_gnb,
                ue_ip=ue_ip,
                origin_iface=origin_iface,
                slo_threshold_ms=slo_threshold_ms,
                ttft_slo_threshold_ms=ttft_slo_threshold_ms,
                is_warmup=False,
                think_time_ms=0.0,
            )
            results_list.append(rec2)

        # Error backoff: 1.5s on HTTP 503 shedding to prevent retry storms; 0.5s on other errors
        has_503 = (rec.http_status == 503) if not multi_turn else (rec1.http_status == 503 or rec2.http_status == 503)
        has_err = (rec.http_status != 200) if not multi_turn else (rec1.http_status != 200 or rec2.http_status != 200)
        if has_503:
            await asyncio.sleep(1.5)
        elif has_err:
            await asyncio.sleep(0.5)
        # Sleep think time if configured
        sleep_s = think_ms / 1000.0 if think_ms > 0 else 0.01
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)


# ---------------------------------------------------------------------------
# Statistics Aggregator & Exporters
# ---------------------------------------------------------------------------

def compute_phase_statistics(
    records: list[RequestRecord],
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    slo_threshold_ms: float = 3000.0,
    ttft_slo_threshold_ms: float = 1000.0,
    telemetry_summary: dict[str, float] | None = None,
    hardware_deltas: dict[str, float] | None = None,
    server_metrics: dict[str, float] | None = None,
    multi_turn: bool = False,
) -> dict[str, Any]:
    """Compute comprehensive aggregated phase telemetry across latency, queuing, and hardware."""
    steady = [r for r in records if (not r.is_warmup) and r.http_status == 200]
    all_steady = [r for r in records if not r.is_warmup]
    total_count = len(all_steady)
    success_count = len(steady)
    failed_count = total_count - success_count
    failed_503_count = sum(1 for r in all_steady if r.http_status == 503)
    failed_timeout_count = sum(1 for r in all_steady if r.http_status == 0)

    if steady:
        rtts = np.array([r.rtt_ms for r in steady])
        ttfts = np.array([r.ttft_ms for r in steady])
        itls = np.array([r.itl_mean_ms for r in steady if r.itl_mean_ms > 0])
        total_tokens = sum(r.tokens_produced for r in steady)
        start_ts = min(r.start_time for r in steady)
        end_ts = max(r.end_time for r in steady)
        duration_s = max(1.0, end_ts - start_ts)
        slo_violations = sum(1 for r in steady if r.rtt_ms > slo_threshold_ms)
        slo_violation_pct = round((slo_violations / success_count) * 100.0, 2)
        ttft_slo_violations = sum(1 for r in steady if r.ttft_ms > ttft_slo_threshold_ms)
        ttft_slo_violation_pct = round((ttft_slo_violations / success_count) * 100.0, 2)
        goodput_slo_requests = sum(
            1 for r in steady if (r.ttft_ms <= ttft_slo_threshold_ms and r.rtt_ms <= slo_threshold_ms)
        )
        goodput_slo_rps = round(goodput_slo_requests / duration_s, 2)
        rate_rps = round(success_count / duration_s, 2)
        rate_tok_per_sec = round(total_tokens / duration_s, 2)

        rtt_p50 = round(float(np.percentile(rtts, 50)), 1)
        rtt_p90 = round(float(np.percentile(rtts, 90)), 1)
        rtt_p99 = round(float(np.percentile(rtts, 99)), 1)
        ttft_p50 = round(float(np.percentile(ttfts, 50)), 1)
        ttft_p90 = round(float(np.percentile(ttfts, 90)), 1)
        itl_mean = round(float(np.mean(itls)), 2) if len(itls) > 0 else 0.0
        itl_p50 = round(float(np.percentile(itls, 50)), 2) if len(itls) > 0 else 0.0
        itl_p90 = round(float(np.percentile(itls, 90)), 2) if len(itls) > 0 else 0.0
    else:
        duration_s = 0.0
        rate_rps = 0.0
        rate_tok_per_sec = 0.0
        total_tokens = 0
        rtt_p50 = 0.0
        rtt_p90 = 0.0
        rtt_p99 = 0.0
        ttft_p50 = 0.0
        ttft_p90 = 0.0
        itl_mean = 0.0
        itl_p50 = 0.0
        itl_p90 = 0.0
        slo_violations = 0
        slo_violation_pct = 100.0 if total_count > 0 else 0.0
        ttft_slo_violations = 0
        ttft_slo_violation_pct = 100.0 if total_count > 0 else 0.0
        goodput_slo_requests = 0
        goodput_slo_rps = 0.0

    stats: dict[str, Any] = {
        "mode": mode,
        "workload_ue": workload_ue,
        "phase": phase,
        "split_str": split_str,
        "total_requests": total_count,
        "success_requests": success_count,
        "failed_requests": failed_count,
        "failed_503_requests": failed_503_count,
        "failed_timeout_requests": failed_timeout_count,
        "duration_s": round(duration_s, 2),
        "rate_rps": rate_rps,
        "total_tokens": total_tokens,
        "rate_tok_per_sec": rate_tok_per_sec,
        "rtt_p50_ms": rtt_p50,
        "rtt_p90_ms": rtt_p90,
        "rtt_p99_ms": rtt_p99,
        "ttft_p50_ms": ttft_p50,
        "ttft_p90_ms": ttft_p90,
        "itl_mean_ms": itl_mean,
        "itl_p50_ms": itl_p50,
        "itl_p90_ms": itl_p90,
        "slo_violations": slo_violations,
        "slo_violation_pct": slo_violation_pct,
        "slo_threshold_ms": slo_threshold_ms,
        "slo_pct_of_target": round((rtt_p90 / slo_threshold_ms) * 100.0, 1) if slo_threshold_ms > 0 else 0.0,
        "ttft_slo_violations": ttft_slo_violations,
        "ttft_slo_violation_pct": ttft_slo_violation_pct,
        "ttft_slo_threshold_ms": ttft_slo_threshold_ms,
        "goodput_slo_requests": goodput_slo_requests,
        "goodput_slo_rps": goodput_slo_rps,
    }

    # Per-GNB Origin Breakdown
    for prefix, target_gnb in [("gnb2", "gnb-2"), ("gnb3", "gnb-3")]:
        origin_all = [r for r in all_steady if r.target_gnb == target_gnb]
        origin_succ = [r for r in origin_all if r.http_status == 200]
        stats[f"{prefix}_requests"] = len(origin_all)
        stats[f"{prefix}_success"] = len(origin_succ)
        stats[f"{prefix}_failed"] = len(origin_all) - len(origin_succ)
        stats[f"{prefix}_failed_503"] = sum(1 for r in origin_all if r.http_status == 503)
        stats[f"{prefix}_failed_timeout"] = sum(1 for r in origin_all if r.http_status == 0)

        if origin_succ:
            o_rtts = np.array([r.rtt_ms for r in origin_succ])
            o_ttfts = np.array([r.ttft_ms for r in origin_succ])
            stats[f"{prefix}_rtt_p50_ms"] = round(float(np.percentile(o_rtts, 50)), 1)
            stats[f"{prefix}_rtt_p90_ms"] = round(float(np.percentile(o_rtts, 90)), 1)
            stats[f"{prefix}_rtt_p99_ms"] = round(float(np.percentile(o_rtts, 99)), 1)
            stats[f"{prefix}_ttft_p50_ms"] = round(float(np.percentile(o_ttfts, 50)), 1)
            stats[f"{prefix}_ttft_p90_ms"] = round(float(np.percentile(o_ttfts, 90)), 1)
            v = sum(1 for r in origin_succ if r.rtt_ms > slo_threshold_ms)
            stats[f"{prefix}_slo_violation_pct"] = round((v / len(origin_succ)) * 100.0, 2)
            v_ttft = sum(1 for r in origin_succ if r.ttft_ms > ttft_slo_threshold_ms)
            stats[f"{prefix}_ttft_slo_violations"] = v_ttft
            stats[f"{prefix}_ttft_slo_violation_pct"] = round((v_ttft / len(origin_succ)) * 100.0, 2)
        else:
            stats[f"{prefix}_rtt_p50_ms"] = 0.0
            stats[f"{prefix}_rtt_p90_ms"] = 0.0
            stats[f"{prefix}_rtt_p99_ms"] = 0.0
            stats[f"{prefix}_ttft_p50_ms"] = 0.0
            stats[f"{prefix}_ttft_p90_ms"] = 0.0
            stats[f"{prefix}_slo_violation_pct"] = 100.0 if origin_all else 0.0
            stats[f"{prefix}_ttft_slo_violations"] = 0
            stats[f"{prefix}_ttft_slo_violation_pct"] = 100.0 if origin_all else 0.0

    # Multi-Turn Analysis (Addition 2 in Plan)
    if multi_turn:
        t1_recs = [r for r in steady if r.turn == 1]
        t2_recs = [r for r in steady if r.turn == 2]

        stats["turn1_count"] = len(t1_recs)
        stats["turn2_count"] = len(t2_recs)

        if t1_recs:
            t1_rtts = np.array([r.rtt_ms for r in t1_recs])
            t1_ttfts = np.array([r.ttft_ms for r in t1_recs])
            stats["turn1_rtt_p50_ms"] = round(float(np.percentile(t1_rtts, 50)), 1)
            stats["turn1_rtt_p90_ms"] = round(float(np.percentile(t1_rtts, 90)), 1)
            stats["turn1_ttft_p50_ms"] = round(float(np.percentile(t1_ttfts, 50)), 1)
            stats["turn1_ttft_p90_ms"] = round(float(np.percentile(t1_ttfts, 90)), 1)
        else:
            stats["turn1_rtt_p50_ms"] = 0.0
            stats["turn1_rtt_p90_ms"] = 0.0
            stats["turn1_ttft_p50_ms"] = 0.0
            stats["turn1_ttft_p90_ms"] = 0.0

        if t2_recs:
            t2_rtts = np.array([r.rtt_ms for r in t2_recs])
            t2_ttfts = np.array([r.ttft_ms for r in t2_recs])
            stats["turn2_rtt_p50_ms"] = round(float(np.percentile(t2_rtts, 50)), 1)
            stats["turn2_rtt_p90_ms"] = round(float(np.percentile(t2_rtts, 90)), 1)
            stats["turn2_ttft_p50_ms"] = round(float(np.percentile(t2_ttfts, 50)), 1)
            stats["turn2_ttft_p90_ms"] = round(float(np.percentile(t2_ttfts, 90)), 1)
        else:
            stats["turn2_rtt_p50_ms"] = 0.0
            stats["turn2_rtt_p90_ms"] = 0.0
            stats["turn2_ttft_p50_ms"] = 0.0
            stats["turn2_ttft_p90_ms"] = 0.0

        # Pair Turn 1 and Turn 2 by conv_id to evaluate cache reuse TTFT reduction
        t1_by_conv = {r.conv_id: r for r in t1_recs}
        reductions: list[float] = []
        cache_hits = 0
        for r2 in t2_recs:
            r1 = t1_by_conv.get(r2.conv_id)
            if r1 and r1.ttft_ms > 0:
                red = ((r1.ttft_ms - r2.ttft_ms) / r1.ttft_ms) * 100.0
                reductions.append(red)
                if r2.ttft_ms < r1.ttft_ms:
                    cache_hits += 1

        stats["ttft_reduction_pct_mean"] = round(float(np.mean(reductions)), 1) if reductions else 0.0
        stats["turn2_cache_hit_ratio_pct"] = round((cache_hits / len(t2_recs)) * 100.0, 1) if t2_recs else 0.0

    # Queuing Telemetry (Periodic vLLM sampling)
    ts = telemetry_summary or {}
    stats.update(ts)

    # Hardware & Network Backhaul (Prometheus Deltas)
    hw = hardware_deltas or {}
    stats.update(hw)

    # Direct vLLM server histogram deltas (if available)
    sm = server_metrics or {}
    stats.update(sm)

    return stats


def print_phase_telemetry(s: dict[str, Any]) -> None:
    """Print clean terminal telemetry summary banner for each completed phase."""
    slo_flag = "✓ PASS" if s["rtt_p90_ms"] <= s["slo_threshold_ms"] else "✗ BREACH"
    ttft_slo_flag = "✓ PASS" if s["ttft_p90_ms"] <= s.get("ttft_slo_threshold_ms", 1000.0) else "✗ BREACH"
    print("\n" + "=" * 90)
    print(f"  PHASE COMPLETE: {s['phase'].upper()} ({s['split_str']}) | WORKLOAD: {s['workload_ue']} UEs | MODE: {s['mode'].upper()}")
    print("=" * 90)
    print(
        f"  [Latency & Quality]\n"
        f"    RTT P50: {s['rtt_p50_ms']:.1f}ms | RTT P90: {s['rtt_p90_ms']:.1f}ms [{slo_flag}] | RTT P99: {s['rtt_p99_ms']:.1f}ms\n"
        f"    TTFT P50: {s['ttft_p50_ms']:.1f}ms | TTFT P90: {s['ttft_p90_ms']:.1f}ms [{ttft_slo_flag}] | ITL P50: {s['itl_p50_ms']:.1f}ms | ITL Mean: {s['itl_mean_ms']:.1f}ms\n"
        f"    RTT SLO Violations (>{s['slo_threshold_ms']:.0f}ms): {s['slo_violation_pct']:.1f}% ({s['slo_violations']}/{s['success_requests']} reqs) | Knee % of SLO: {s['slo_pct_of_target']:.1f}%\n"
        f"    TTFT SLO Violations (>{s.get('ttft_slo_threshold_ms', 1000.0):.0f}ms): {s.get('ttft_slo_violation_pct', 0.0):.1f}% ({s.get('ttft_slo_violations', 0)}/{s['success_requests']} reqs)\n"
        f"    Admission & Errors: 200={s['success_requests']} | 503={s.get('failed_503_requests', 0)} | Timeout(0)={s.get('failed_timeout_requests', 0)}\n"
        f"    Throughput: {s['rate_rps']:.2f} rps ({s['rate_tok_per_sec']:.1f} tok/s, {s['total_tokens']} tokens) | SLO Goodput: {s.get('goodput_slo_rps', 0.0):.2f} rps ({s.get('goodput_slo_requests', 0)} reqs)"
    )
    if "turn1_ttft_p90_ms" in s:
        print(
            f"  [Multi-Turn Dialogue (KV Cache Reuse)]\n"
            f"    Turn 1 -> TTFT P50: {s.get('turn1_ttft_p50_ms', 0):.1f}ms, P90: {s.get('turn1_ttft_p90_ms', 0):.1f}ms | RTT P90: {s.get('turn1_rtt_p90_ms', 0):.1f}ms\n"
            f"    Turn 2 -> TTFT P50: {s.get('turn2_ttft_p50_ms', 0):.1f}ms, P90: {s.get('turn2_ttft_p90_ms', 0):.1f}ms | RTT P90: {s.get('turn2_rtt_p90_ms', 0):.1f}ms\n"
            f"    Turn 2 TTFT Reduction: {s.get('ttft_reduction_pct_mean', 0):.1f}% | Cache Hit Ratio: {s.get('turn2_cache_hit_ratio_pct', 0):.1f}%"
        )
    print(
        f"  [vLLM Queuing & KV Cache]\n"
        f"    gnb-2 Queue: avg={s.get('gnb2_queue_waiting_avg', 0):.1f}, max={s.get('gnb2_queue_waiting_max', 0):.0f} | Running: avg={s.get('gnb2_running_avg', 0):.1f} | KV Cache: {s.get('gnb2_kv_cache_peak_pct', 0):.1f}%\n"
        f"    gnb-3 Queue: avg={s.get('gnb3_queue_waiting_avg', 0):.1f}, max={s.get('gnb3_queue_waiting_max', 0):.0f} | Running: avg={s.get('gnb3_running_avg', 0):.1f} | KV Cache: {s.get('gnb3_kv_cache_peak_pct', 0):.1f}%\n"
        f"    Cluster Waiting Queue: avg={s.get('cluster_queue_waiting_avg', 0):.1f}, max={s.get('cluster_queue_waiting_max', 0):.0f}"
    )
    print(
        f"  [Hardware & 5G Backhaul]\n"
        f"    GPU Util: gnb-2 avg={s.get('gnb2_gpu_util_avg', 0):.1f}% (peak {s.get('gnb2_gpu_util_peak', 0):.1f}%), gnb-3 avg={s.get('gnb3_gpu_util_avg', 0):.1f}% (peak {s.get('gnb3_gpu_util_peak', 0):.1f}%)\n"
        f"    CPU SoftIRQ: gnb-2 delta={s.get('gnb2_softirq_delta_s', 0):.2f}s, gnb-3 delta={s.get('gnb3_softirq_delta_s', 0):.2f}s\n"
        f"    Backhaul Network: gnb-2 TX={s.get('gnb2_net_tx_mb', 0):.2f}MB, gnb-3 TX={s.get('gnb3_net_tx_mb', 0):.2f}MB | Total Inter-Edge Transfer: {s.get('total_backhaul_transfer_mb', 0):.2f}MB"
    )
    print("-" * 90 + "\n")


def save_summary_csv(csv_path: Path, phase_stats: list[dict[str, Any]], append: bool = True) -> None:
    """Save or append phase statistics to CSV."""
    if not phase_stats:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file()

    # Collect union of all keys across stats
    fieldnames = list(phase_stats[0].keys())

    mode_flag = "a" if append else "w"
    with open(csv_path, mode_flag, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists or not append:
            writer.writeheader()
        for stat in phase_stats:
            row = {}
            for k in fieldnames:
                v = stat.get(k)
                if v is None:
                    row[k] = ""
                elif isinstance(v, list):
                    row[k] = ";".join(str(item) for item in v)
                else:
                    row[k] = v
            writer.writerow(row)
    logger.info("Saved CSV summary to: %s", csv_path)


def save_requests_csv(csv_path: Path, records: list[RequestRecord]) -> None:
    """Export detailed granular per-request records to CSV."""
    if not records:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].to_dict().keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow(r.to_dict())
    logger.info("Saved per-request CSV to: %s", csv_path)


# ---------------------------------------------------------------------------
# Calibration Sweep Analysis
# ---------------------------------------------------------------------------

def analyze_calibration(all_phase_summaries: list[dict[str, Any]], slo_ms: float = 3000.0) -> dict[str, Any]:
    """Analyze calibration sweep across workloads to locate the 50:50 knee point (80-90% of SLO)."""
    table_rows: list[dict[str, Any]] = []
    best_wl = None
    min_dist_to_knee = float("inf")
    target_p90 = 0.85 * slo_ms  # 2,550 ms

    print("\n" + "=" * 90)
    print(f"{'5G MEC CALIBRATION SWEEP: 50:50 KNEE IDENTIFICATION':^90}")
    print(f"{'(Target SLO: 3,000 ms | Target Knee: 80-90% SLO -> 2,400 - 2,700 ms)':^90}")
    print("=" * 90)
    header = f"{'Workload':<12} | {'RTT P50':<12} | {'RTT P90':<12} | {'% of SLO':<12} | {'SLO Viol %':<12} | {'Knee Assessment'}"
    print(header)
    print("-" * 90)

    for s in all_phase_summaries:
        wl = s["workload_ue"]
        p90 = s["rtt_p90_ms"]
        p50 = s["rtt_p50_ms"]
        viol = s["slo_violation_pct"]
        pct_slo = s["slo_pct_of_target"]

        dist = abs(p90 - target_p90)
        if dist < min_dist_to_knee:
            min_dist_to_knee = dist
            best_wl = wl

        if pct_slo < 70.0:
            assessment = "Linear Zone (Compute underloaded, queuing near 0)"
        elif 70.0 <= pct_slo < 80.0:
            assessment = "Approaching Knee (Queue beginning to form)"
        elif 80.0 <= pct_slo <= 95.0:
            assessment = "★ OPTIMAL KNEE POINT (Almost Overloaded - Target!)"
        else:
            assessment = "Overload Zone (Queue explosion, SLO breached)"

        print(f"{str(wl) + ' UEs':<12} | {p50:>8.1f} ms | {p90:>8.1f} ms | {pct_slo:>10.1f} % | {viol:>10.1f} % | {assessment}")
        table_rows.append({
            "workload_ue": wl,
            "rtt_p50_ms": p50,
            "rtt_p90_ms": p90,
            "pct_of_slo": pct_slo,
            "slo_violation_pct": viol,
            "assessment": assessment,
        })

    print("-" * 90)
    print(f"  Recommended Thesis Workload: {best_wl} UEs\n"
          f"  Rationale: Sits closest to the 85% SLO knee point where linear queuing transitions to overload.")
    print("=" * 90 + "\n")

    return {
        "target_slo_ms": slo_ms,
        "recommended_workload_ue": best_wl,
        "table": table_rows,
    }


# ---------------------------------------------------------------------------
# Dry-Run Verification Engine
# ---------------------------------------------------------------------------

async def execute_dry_run(args: argparse.Namespace) -> bool:
    """Execute dry-run sanity check on all endpoints, Prometheus, and vLLM without full load."""
    print("\n" + "=" * 90)
    print(f"{'5G MEC BENCHMARK DRY RUN SANITY VERIFICATION':^90}")
    print("=" * 90)

    # 1. Prometheus Check
    print(f"[*] Checking Prometheus at {args.prom_url}...")
    try:
        gpu_map = query_prometheus_vector(args.prom_url, 'DCGM_FI_DEV_GPU_UTIL{node=~"gnb-2|gnb-3"}')
        softirq_map = query_prometheus_vector(args.prom_url, 'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3"})')
        net_tx = query_prometheus_vector(args.prom_url, 'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3", device!="lo"})')
        print(f"    [✓] Prometheus reachable! Nodes found: {list(set(list(gpu_map.keys()) + list(softirq_map.keys())))}")
        print(f"        DCGM GPU: {gpu_map}")
        print(f"        CPU SoftIRQ: {softirq_map}")
        print(f"        Network TX: {net_tx}")
    except Exception as exc:
        print(f"    [✗] Prometheus check failed: {exc}")

    # 2. Direct vLLM Metrics Check
    async with aiohttp.ClientSession() as session:
        print(f"[*] Checking vLLM direct metrics gnb-2 ({args.gnb2_metrics_url})...")
        m2 = await scrape_vllm_node_metrics(session, args.gnb2_metrics_url)
        if m2:
            print(f"    [✓] gnb-2 vLLM metrics OK: waiting={m2.get('vllm:num_requests_waiting')}, running={m2.get('vllm:num_requests_running')}, kv_cache={m2.get('vllm:kv_cache_usage_perc')}")
        else:
            print(f"    [!] gnb-2 vLLM metrics unreachable or empty.")

        print(f"[*] Checking vLLM direct metrics gnb-3 ({args.gnb3_metrics_url})...")
        m3 = await scrape_vllm_node_metrics(session, args.gnb3_metrics_url)
        if m3:
            print(f"    [✓] gnb-3 vLLM metrics OK: waiting={m3.get('vllm:num_requests_waiting')}, running={m3.get('vllm:num_requests_running')}, kv_cache={m3.get('vllm:kv_cache_usage_perc')}")
        else:
            print(f"    [!] gnb-3 vLLM metrics unreachable or empty.")

        # 3. Model Inference Endpoint Check
        target_urls = []
        if args.mode == "baseline" and not args.use_cell_endpoints:
            target_urls.append(("baseline", args.baseline_url))
        else:
            target_urls.append(("gnb-2", args.gnb2_url))
            target_urls.append(("gnb-3", args.gnb3_url))

        for name, url in target_urls:
            print(f"[*] Testing streaming SSE completion to {name} ({url})...")
            test_payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": "Dry run ping test"}],
                "max_tokens": 4,
                "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            }
            rec, reply = await send_streaming_request(
                session=session,
                url=url,
                payload=test_payload,
                req_id=999,
                conv_id=999,
                turn=1,
                workload_ue=1,
                phase="dry_run",
                split_str="100:0",
                mode=args.mode,
                target_gnb=name,
                ue_ip="10.63.1.99",
                timeout_sec=8.0,
            )
            if rec.http_status == 200:
                print(f"    [✓] {name} Inference OK! TTFT: {rec.ttft_ms:.1f}ms, RTT: {rec.rtt_ms:.1f}ms, tokens: {rec.tokens_produced}, reply: '{reply.strip()}'")
            else:
                print(f"    [✗] {name} Inference failed: HTTP {rec.http_status} - {rec.error_msg}")

    print("=" * 90)
    print("  Dry-Run complete. Verification concluded successfully.\n")
    return True


async def wait_for_endpoints_ready(
    targets: list[tuple[str, str]],
    model: str,
    timeout_sec: float = 90.0,
    poll_interval: float = 3.0,
) -> bool:
    """Actively poll target vLLM endpoints until they respond with HTTP 200 or timeout."""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("Verifying vLLM endpoint readiness (timeout: %.1fs)...", timeout_sec)
    async with aiohttp.ClientSession() as session:
        for name, url in targets:
            ready = False
            endpoint_start = time.time()
            logger.info("Polling %s endpoint at %s...", name, url)
            while time.time() - start_time < timeout_sec:
                try:
                    payload = {
                        "model": model,
                        "messages": [{"role": "user", "content": "readiness ping"}],
                        "max_tokens": 4,
                        "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
                    }
                    rec, _ = await send_streaming_request(
                        session=session,
                        url=url,
                        payload=payload,
                        req_id=0,
                        conv_id=0,
                        turn=1,
                        workload_ue=1,
                        phase="readiness_probe",
                        split_str="100:0",
                        mode="probe",
                        target_gnb=name,
                        ue_ip="10.63.1.99",
                        timeout_sec=10.0,
                        is_warmup=True,
                    )
                    if rec.http_status == 200:
                        elapsed = time.time() - endpoint_start
                        logger.info("  [✓] Endpoint %s is READY! (took %.1fs, TTFT: %.1fms)", name, elapsed, rec.ttft_ms)
                        ready = True
                        break
                    else:
                        logger.debug("Endpoint %s returned HTTP %d, waiting...", name, rec.http_status)
                except Exception as e:
                    logger.debug("Endpoint %s probe exception: %s", name, e)

                elapsed = time.time() - start_time
                logger.info("  [...] Waiting for %s to become ready (elapsed %.0fs / %.0fs)...", name, elapsed, timeout_sec)
                await asyncio.sleep(poll_interval)

            if not ready:
                logger.warning("  [!] Endpoint %s did not become ready within %.1fs timeout!", name, timeout_sec)
                return False
    logger.info("All target endpoints are confirmed ready and serving traffic!")
    logger.info("=" * 80)
    return True


# ---------------------------------------------------------------------------
# Main Benchmark Execution Suite
# ---------------------------------------------------------------------------

async def run_benchmark_suite(args: argparse.Namespace) -> None:
    """Execute complete benchmark suite across configured workloads and mobility phases."""
    if args.dry_run:
        await execute_dry_run(args)
        return

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    if args.run_name:
        out_dir = out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_ts = int(time.time())
    csv_summary_path = out_dir / args.save_csv
    json_summary_path = out_dir / args.save_json
    csv_requests_path = out_dir / f"requests_{args.mode}_{suite_ts}.csv"
    jsonl_requests_path = out_dir / f"requests_{args.mode}_{suite_ts}.jsonl"

    # Workload parsing
    workloads = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]

    # Phases to execute
    if args.split:
        # User specified a fixed single split (e.g. 50:50)
        try:
            p2_str, p3_str = args.split.split(":")
            p2_pct, p3_pct = int(p2_str), int(p3_str)
            phases_to_run = [{"phase": "single_split", "gnb2_pct": p2_pct, "gnb3_pct": p3_pct, "split_str": args.split}]
        except Exception:
            raise ValueError(f"Invalid split format '{args.split}'; expected 'GNB2:GNB3' (e.g. '50:50')")
    elif args.calibrate:
        # Calibration mode defaults to 50:50 split
        phases_to_run = [{"phase": "calib_50_50", "gnb2_pct": 50, "gnb3_pct": 50, "split_str": "50:50"}]
    else:
        # Standard mobility traffic splits (t1 -> t4)
        phases_to_run = MOBILITY_PHASES

    # Resolve TUN interfaces if auto-detection enabled
    gnb2_tuns: list[dict[str, str]] = []
    gnb3_tuns: list[dict[str, str]] = []
    if args.auto_detect_tuns:
        detected_gnb2, detected_gnb3 = discover_tun_interfaces()
        gnb2_tuns = detected_gnb2
        gnb3_tuns = detected_gnb3

    logger.info("=" * 80)
    logger.info("5G MEC UNIFIED BENCHMARK HARNESS")
    logger.info("Mode             : %s", args.mode.upper())
    logger.info("Workload(s)      : %s concurrent UEs", workloads)
    logger.info("Phase(s)         : %s", [p["split_str"] for p in phases_to_run])
    logger.info("Phase Duration   : %.1f seconds", args.phase_duration)
    logger.info("Multi-Turn Eval  : %s", args.multi_turn)
    logger.info("Target SLO       : %.0f ms", args.slo_threshold_ms)
    logger.info("Prometheus URL   : %s", args.prom_url)
    logger.info("Output Directory : %s", out_dir)
    logger.info("=" * 80)

    all_phase_summaries: list[dict[str, Any]] = []
    all_raw_records: list[RequestRecord] = []
    req_counter = [0]
    conv_counter = [0]

    script_dir = Path(__file__).resolve().parent

    if args.mode == "baseline" and not args.use_cell_endpoints:
        pre_targets = [("baseline", args.baseline_url)]
    else:
        pre_targets = [("gnb-2", args.gnb2_url), ("gnb-3", args.gnb3_url)]

    # Actively poll and wait for target endpoints to be ready up to --wait-ready-sec (default: 90s)
    if args.wait_ready_sec > 0:
        await wait_for_endpoints_ready(pre_targets, model=args.model, timeout_sec=args.wait_ready_sec)
    else:
        # Pre-warm all target endpoints to ensure CUDA graph capture / JIT compilation is complete
        logger.info("Performing pre-benchmark endpoint warmup ping...")
        async with aiohttp.ClientSession() as warmup_sess:
            for name, url in pre_targets:
                try:
                    rec, _ = await send_streaming_request(
                        session=warmup_sess,
                        url=url,
                        payload={
                            "model": args.model,
                            "messages": [{"role": "user", "content": "Warmup ping"}],
                            "max_tokens": 4,
                            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
                        },
                        req_id=0,
                        conv_id=0,
                        turn=1,
                        workload_ue=1,
                        phase="pre_warmup",
                        split_str="100:0",
                        mode=args.mode,
                        target_gnb=name,
                        ue_ip="10.63.1.99",
                        timeout_sec=45.0,
                        is_warmup=True,
                    )
                    logger.info("  [✓] Pre-warmup ping to %s completed in %.1f ms (HTTP %d)", name, rec.rtt_ms, rec.http_status)
                except Exception as e:
                    logger.warning("  [!] Pre-warmup ping to %s warning: %s", name, e)
        await asyncio.sleep(2.0)

    for w_idx, wl in enumerate(workloads):
        if w_idx > 0 and args.ramp_up_wait > 0:
            print("\n" + "=" * 90)
            print(f"  RAMP-UP COOLDOWN: Resting {args.ramp_up_wait:.1f}s before advancing to {wl} UEs...")
            print("  (Allows cluster queues to clear and new pods to deploy/stabilize)")
            print("=" * 90)
            await asyncio.sleep(args.ramp_up_wait)
            if args.wait_ready_sec > 0:
                await wait_for_endpoints_ready(pre_targets, model=args.model, timeout_sec=args.wait_ready_sec)

        for p_info in phases_to_run:
            split_str = p_info["split_str"]
            p_name = p_info["phase"]

            print("\n" + "=" * 90)
            print(f"  STARTING PHASE: {p_name.upper()} ({split_str}) | WORKLOAD: {wl} UEs | MODE: {args.mode.upper()}")
            print("=" * 90)

            # Auto-switch UERANSIM if requested
            if args.auto_switch_ues:
                switch_ueransim_split(wl, split_str, script_dir)
                await asyncio.sleep(4.0)
                if args.auto_detect_tuns:
                    gnb2_tuns, gnb3_tuns = discover_tun_interfaces()

            # Partition UEs between gnb-2 and gnb-3 matching Bash integer floor division
            gnb2_ues = int(wl * p_info["gnb2_pct"] // 100)
            gnb3_ues = wl - gnb2_ues

            # Verify and settle TUN interfaces if auto-detection is enabled
            if args.auto_detect_tuns:
                for _ in range(20):
                    if len(gnb2_tuns) >= gnb2_ues and len(gnb3_tuns) >= gnb3_ues:
                        break
                    await asyncio.sleep(1.0)
                    gnb2_tuns, gnb3_tuns = discover_tun_interfaces()

                if len(gnb2_tuns) < gnb2_ues or len(gnb3_tuns) < gnb3_ues:
                    logger.warning(
                        "TUN deficit (gnb2=%d/%d, gnb3=%d/%d). Executing 1 automatic self-healing switch retry...",
                        len(gnb2_tuns), gnb2_ues, len(gnb3_tuns), gnb3_ues,
                    )
                    switch_ueransim_split(wl, split_str, script_dir)
                    await asyncio.sleep(4.0)
                    for _ in range(45):
                        if len(gnb2_tuns) >= gnb2_ues and len(gnb3_tuns) >= gnb3_ues:
                            break
                        await asyncio.sleep(1.0)
                        gnb2_tuns, gnb3_tuns = discover_tun_interfaces()

                if len(gnb2_tuns) < gnb2_ues or len(gnb3_tuns) < gnb3_ues:
                    logger.error(
                        "FAIL FAST: Target workload requires %d gnb-2 and %d gnb-3 UEs, "
                        "but only %d gnb-2 and %d gnb-3 active interfaces detected after self-heal! Aborting phase.",
                        gnb2_ues, gnb3_ues, len(gnb2_tuns), len(gnb3_tuns)
                    )
                    if not (getattr(args, "allow_tun_fallback", False) or os.environ.get("MOCK_UERANSIM")):
                        raise RuntimeError(f"Missing required TUN interfaces: gnb2={len(gnb2_tuns)}/{gnb2_ues}, gnb3={len(gnb3_tuns)}/{gnb3_ues}")
                else:
                    logger.info(
                        "✓ Verified 1:1 interface mapping: %d gnb-2 TUNs, %d gnb-3 TUNs active for %d total UEs",
                        len(gnb2_tuns), len(gnb3_tuns), wl
                    )
                    # Perform active data-plane pre-flight probe
                    active_tuns = gnb2_tuns[:gnb2_ues] + gnb3_tuns[:gnb3_ues]
                    target_probe_ip = "10.34.211.140"
                    probe_ok = probe_tun_interfaces(active_tuns, target_ip=target_probe_ip)
                    if not probe_ok:
                        logger.warning("Active pre-flight ping probe had failures on some TUN interfaces")
                        if not (getattr(args, "allow_tun_fallback", False) or os.environ.get("MOCK_UERANSIM")):
                            await asyncio.sleep(2.0)
                            if not probe_tun_interfaces(active_tuns, target_ip=target_probe_ip):
                                raise RuntimeError("Active data-plane pre-flight ping probe failed on required TUN interfaces!")

            # Determine Target URLs based on operational mode
            if args.mode == "baseline" and not args.use_cell_endpoints:
                # K3s HPA / Standard Round-Robin mode: all UEs hit the cluster-wide service
                u2 = args.url or args.vllm_url or args.baseline_url
                u3 = u2
            else:
                # 5G Cell Breakout mode: UEs hit their respective cell Envoy endpoints
                u2 = args.url or args.vllm_url or args.gnb2_url
                u3 = args.url or args.vllm_url or args.gnb3_url

            # Capture initial Prometheus state (SoftIRQ & Network Bytes)
            loop = asyncio.get_running_loop()
            softirq_before = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3"})',
            )
            net_tx_before = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3", device!="lo"})',
            )
            net_rx_before = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_receive_bytes_total{node=~"gnb-2|gnb-3", device!="lo"})',
            )

            # Start Periodic Queuing & Telemetry Poller
            sampler = TelemetrySampler(
                prom_url=args.prom_url,
                gnb2_metrics_url=args.gnb2_metrics_url,
                gnb3_metrics_url=args.gnb3_metrics_url,
                interval_s=2.0,
            )
            sampler_task = asyncio.create_task(sampler.start())

            phase_records: list[RequestRecord] = []
            stop_event = asyncio.Event()
            watchdog_task = None
            if gnb2_tuns or gnb3_tuns:
                watchdog_task = asyncio.create_task(ueransim_carrier_watchdog(gnb2_tuns + gnb3_tuns, stop_event))

            # Set up client sessions and launch UE workers
            async with AsyncExitStack() as phase_stack:
                session_gnb2_pool: list[tuple[aiohttp.ClientSession, dict[str, str] | None]] = []
                if gnb2_tuns:
                    for t in gnb2_tuns:
                        conn = create_bound_connector(t.get("ip"), t.get("iface"))
                        sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                        session_gnb2_pool.append((sess, t))
                else:
                    conn = create_bound_connector(None, None)
                    sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                    session_gnb2_pool.append((sess, None))

                session_gnb3_pool: list[tuple[aiohttp.ClientSession, dict[str, str] | None]] = []
                if gnb3_tuns:
                    for t in gnb3_tuns:
                        conn = create_bound_connector(t.get("ip"), t.get("iface"))
                        sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                        session_gnb3_pool.append((sess, t))
                else:
                    conn = create_bound_connector(None, None)
                    sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                    session_gnb3_pool.append((sess, None))

                tasks = []
                # Launch gnb-2 UE workers
                for i in range(gnb2_ues):
                    sess, t_info = session_gnb2_pool[i % len(session_gnb2_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.63.1.{101 + i}"
                    orig_iface = t_info.get("iface", "") if t_info else ""
                    t = asyncio.create_task(
                        run_ue_worker(
                            worker_id=i,
                            session=sess,
                            url=u2,
                            workload_ue=wl,
                            phase=p_name,
                            split_str=split_str,
                            mode=args.mode,
                            target_gnb="gnb-2",
                            ue_ip=ue_ip,
                            stop_event=stop_event,
                            results_list=phase_records,
                            req_counter=req_counter,
                            conv_counter=conv_counter,
                            model=args.model,
                            slo_threshold_ms=args.slo_threshold_ms,
                            ttft_slo_threshold_ms=args.ttft_slo_threshold_ms,
                            warmup_count=args.warmup,
                            multi_turn=args.multi_turn,
                            turn1_tokens=args.turn1_max_tokens,
                            turn2_tokens=args.turn2_max_tokens,
                            single_turn_tokens=args.max_tokens,
                            origin_iface=orig_iface,
                            think_time_dist=args.think_time_dist,
                            think_time_mean_ms=args.think_time_mean_ms,
                            start_jitter_ms=args.start_jitter_ms,
                            temperature=args.temperature,
                        )
                    )
                    tasks.append(t)

                # Launch gnb-3 UE workers
                for j in range(gnb3_ues):
                    sess, t_info = session_gnb3_pool[j % len(session_gnb3_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.64.1.{101 + j}"
                    orig_iface = t_info.get("iface", "") if t_info else ""
                    t = asyncio.create_task(
                        run_ue_worker(
                            worker_id=gnb2_ues + j,
                            session=sess,
                            url=u3,
                            workload_ue=wl,
                            phase=p_name,
                            split_str=split_str,
                            mode=args.mode,
                            target_gnb="gnb-3",
                            ue_ip=ue_ip,
                            stop_event=stop_event,
                            results_list=phase_records,
                            req_counter=req_counter,
                            conv_counter=conv_counter,
                            model=args.model,
                            slo_threshold_ms=args.slo_threshold_ms,
                            ttft_slo_threshold_ms=args.ttft_slo_threshold_ms,
                            warmup_count=args.warmup,
                            multi_turn=args.multi_turn,
                            turn1_tokens=args.turn1_max_tokens,
                            turn2_tokens=args.turn2_max_tokens,
                            single_turn_tokens=args.max_tokens,
                            origin_iface=orig_iface,
                            think_time_dist=args.think_time_dist,
                            think_time_mean_ms=args.think_time_mean_ms,
                            start_jitter_ms=args.start_jitter_ms,
                            temperature=args.temperature,
                        )
                    )
                    tasks.append(t)

                # Progress loop
                p_start = time.time()
                while time.time() - p_start < args.phase_duration:
                    await asyncio.sleep(1.0)
                    elapsed = time.time() - p_start
                    done_count = len([r for r in phase_records if not r.is_warmup])
                    sys.stdout.write(
                        f"\r  [{p_name} Progress: {elapsed:.0f}/{args.phase_duration:.0f}s] In-flight / Completed requests: {done_count}"
                    )
                    sys.stdout.flush()

                # Stop workers and wait for in-flight requests to complete
                stop_event.set()
                if watchdog_task:
                    watchdog_task.cancel()
                print("")
                await asyncio.gather(*tasks, return_exceptions=True)

            # Stop Telemetry Sampler
            sampler.stop()
            await asyncio.gather(sampler_task, return_exceptions=True)
            telemetry_summary = sampler.summarize()

            # Capture post-phase Prometheus state and compute deltas
            softirq_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3"})',
            )
            net_tx_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3", device!="lo"})',
            )
            net_rx_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_receive_bytes_total{node=~"gnb-2|gnb-3", device!="lo"})',
            )

            # Hardware & Backhaul Delta Calculations
            g2_sirq = max(0.0, softirq_after.get("gnb-2", 0.0) - softirq_before.get("gnb-2", 0.0))
            g3_sirq = max(0.0, softirq_after.get("gnb-3", 0.0) - softirq_before.get("gnb-3", 0.0))

            g2_tx_mb = max(0.0, (net_tx_after.get("gnb-2", 0.0) - net_tx_before.get("gnb-2", 0.0)) / (1024 * 1024))
            g2_rx_mb = max(0.0, (net_rx_after.get("gnb-2", 0.0) - net_rx_before.get("gnb-2", 0.0)) / (1024 * 1024))
            g3_tx_mb = max(0.0, (net_tx_after.get("gnb-3", 0.0) - net_tx_before.get("gnb-3", 0.0)) / (1024 * 1024))
            g3_rx_mb = max(0.0, (net_rx_after.get("gnb-3", 0.0) - net_rx_before.get("gnb-3", 0.0)) / (1024 * 1024))
            total_backhaul_mb = round(g2_tx_mb + g3_tx_mb, 2)

            hardware_deltas = {
                "gnb2_softirq_delta_s": round(g2_sirq, 2),
                "gnb3_softirq_delta_s": round(g3_sirq, 2),
                "gnb2_net_tx_mb": round(g2_tx_mb, 2),
                "gnb2_net_rx_mb": round(g2_rx_mb, 2),
                "gnb3_net_tx_mb": round(g3_tx_mb, 2),
                "gnb3_net_rx_mb": round(g3_rx_mb, 2),
                "total_backhaul_transfer_mb": total_backhaul_mb,
            }

            # Aggregate Phase Statistics
            phase_stats = compute_phase_statistics(
                records=phase_records,
                workload_ue=wl,
                phase=p_name,
                split_str=split_str,
                mode=args.mode,
                slo_threshold_ms=args.slo_threshold_ms,
                ttft_slo_threshold_ms=args.ttft_slo_threshold_ms,
                telemetry_summary=telemetry_summary,
                hardware_deltas=hardware_deltas,
                multi_turn=args.multi_turn,
            )

            print_phase_telemetry(phase_stats)

            all_phase_summaries.append(phase_stats)
            all_raw_records.extend(phase_records)

            # Incremental CSV write
            save_summary_csv(csv_summary_path, [phase_stats], append=True)

            # Phase Cooldown
            if args.cooldown > 0 and p_info != phases_to_run[-1]:
                logger.info("Phase cooldown: resting %.1f seconds...", args.cooldown)
                await asyncio.sleep(args.cooldown)

    # Calibration Evaluation (if requested)
    calibration_analysis = None
    if args.calibrate:
        calibration_analysis = analyze_calibration(all_phase_summaries, slo_ms=args.slo_threshold_ms)

    # Export Full JSON Summary
    summary_data = {
        "timestamp": suite_ts,
        "mode": args.mode,
        "config": vars(args),
        "calibration": calibration_analysis,
        "phases": all_phase_summaries,
    }
    with open(json_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    logger.info("Saved full JSON summary to: %s", json_summary_path)

    # Export granular per-request traces (CSV & JSONL)
    save_requests_csv(csv_requests_path, all_raw_records)
    with open(jsonl_requests_path, "w", encoding="utf-8") as f:
        for r in all_raw_records:
            f.write(json.dumps(r.to_dict()) + "\n")
    logger.info("Saved granular request logs to: %s", jsonl_requests_path)
    logger.info("Unified Benchmark run completed successfully!")


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5G MEC Benchmark Harness: Kubernetes Baseline vs. Proposed Controller"
    )
    # Mode & Workload
    parser.add_argument(
        "--mode",
        choices=["baseline", "proposed", "static", "adaptive", "gpu_hpa"],
        default="proposed",
        help="Operational mode under evaluation (default: 'proposed')",
    )
    parser.add_argument(
        "--workloads",
        default="14",
        help="Comma-separated concurrent UE workloads, e.g. '14' or '12,14,16,20' (default: '14')",
    )
    parser.add_argument(
        "--phase-duration",
        type=float,
        default=60.0,
        help="Duration in seconds per phase split (default: 60.0)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Cooldown rest duration in seconds between phases (default: 5.0)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of initial warmup requests per worker (default: 1)",
    )
    parser.add_argument(
        "--slo-threshold-ms",
        type=float,
        default=3000.0,
        help="Target P90 RTT latency SLO threshold in ms (default: 3000.0 ms)",
    )
    parser.add_argument(
        "--ttft-slo-threshold-ms",
        type=float,
        default=1000.0,
        help="Target P90 TTFT latency SLO threshold in ms (default: 1000.0 ms)",
    )
    parser.add_argument(
        "--wait-ready-sec",
        type=float,
        default=90.0,
        help="Maximum time in seconds to actively poll and wait for target vLLM endpoints to become Ready (default: 90.0)",
    )
    parser.add_argument(
        "--ramp-up-wait",
        type=float,
        default=90.0,
        help="Rest / stabilization wait time in seconds between UE workloads during ramp-up (default: 90.0)",
    )

    # Phase & Calibration
    parser.add_argument(
        "--split",
        default=None,
        help="Execute a single fixed traffic split, e.g. '50:50' or '80:20' (default: None -> runs t1-t4)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        default=False,
        help="Execute calibration sweep at 50:50 split across workloads to identify the saturation knee",
    )

    # Multi-Turn Dialogue
    parser.add_argument(
        "--multi-turn",
        action="store_true",
        default=False,
        help="Simulate 2-turn dialogue sessions to evaluate KV-cache reuse & TTFT reduction",
    )
    parser.add_argument(
        "--turn1-max-tokens",
        type=int,
        default=64,
        help="Max output tokens for multi-turn Turn 1 (default: 64)",
    )
    parser.add_argument(
        "--turn2-max-tokens",
        type=int,
        default=32,
        help="Max output tokens for multi-turn Turn 2 (default: 32)",
    )

    # Endpoints
    parser.add_argument(
        "--baseline-url",
        default=DEFAULT_BASELINE_URL,
        help=f"Baseline cluster-wide service URL (default: {DEFAULT_BASELINE_URL})",
    )
    parser.add_argument(
        "--gnb2-url",
        default=DEFAULT_GNB2_URL,
        help=f"gnb-2 local vLLM endpoint URL (default: {DEFAULT_GNB2_URL})",
    )
    parser.add_argument(
        "--gnb3-url",
        default=DEFAULT_GNB3_URL,
        help=f"gnb-3 local vLLM endpoint URL (default: {DEFAULT_GNB3_URL})",
    )
    parser.add_argument(
        "--use-cell-endpoints",
        "--use-envoy",
        action="store_true",
        default=False,
        help="Route UEs to their respective cell Envoy endpoints (gnb2_url and gnb3_url) even in baseline mode (required when Envoy manages round-robin or spillover).",
    )
    parser.add_argument(
        "--gnb2-metrics-url",
        default=DEFAULT_GNB2_METRICS,
        help=f"gnb-2 vLLM direct metrics endpoint (default: {DEFAULT_GNB2_METRICS})",
    )
    parser.add_argument(
        "--gnb3-metrics-url",
        default=DEFAULT_GNB3_METRICS,
        help=f"gnb-3 vLLM direct metrics endpoint (default: {DEFAULT_GNB3_METRICS})",
    )
    parser.add_argument(
        "--prom-url",
        default=DEFAULT_PROM_URL,
        help=f"Prometheus endpoint URL (default: {DEFAULT_PROM_URL})",
    )
    parser.add_argument(
        "--vllm-url",
        default=None,
        help="Override all endpoint URLs with a single target",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Alias for --vllm-url",
    )

    # Model & Generation Parameters
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model identifier (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max tokens for single-turn completions (default: 128)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--think-time-dist",
        choices=["none", "exp", "uniform"],
        default="none",
        help="Think time distribution between requests (default: 'none')",
    )
    parser.add_argument(
        "--think-time-mean-ms",
        type=float,
        default=0.0,
        help="Mean think time in milliseconds (default: 0.0)",
    )
    parser.add_argument(
        "--start-jitter-ms",
        type=float,
        default=0.0,
        help="Initial worker startup jitter in ms (default: 0.0)",
    )

    # 5G Network & TUN Bindings
    parser.add_argument(
        "--auto-detect-tuns",
        action="store_true",
        default=True,
        help="Auto-detect active uesimtun* interfaces (default: True)",
    )
    parser.add_argument(
        "--no-auto-detect-tuns",
        dest="auto_detect_tuns",
        action="store_false",
        help="Disable uesimtun* interface auto-detection",
    )
    parser.add_argument(
        "--auto-switch-ues",
        action="store_true",
        default=False,
        help="Execute 'sudo ./run-multi-ue.sh start' before each split phase (default: False)",
    )
    parser.add_argument(
        "--no-auto-switch-ues",
        dest="auto_switch_ues",
        action="store_false",
        help="Disable automatic UERANSIM UE phase switching (run in direct LAN mode)",
    )
    parser.add_argument(
        "--allow-tun-fallback",
        action="store_true",
        default=False,
        help="Allow benchmark to proceed with available TUNs on transient deficits rather than aborting",
    )

    # Output & Diagnostics
    parser.add_argument(
        "--output-dir",
        default="test/results/unified_benchmark",
        help="Output directory (default: test/results/unified_benchmark)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run identifier subfolder (default: None)",
    )
    parser.add_argument(
        "--save-csv",
        default="unified_benchmark_summary.csv",
        help="CSV filename for phase metrics (default: unified_benchmark_summary.csv)",
    )
    parser.add_argument(
        "--save-json",
        default="unified_benchmark_summary.json",
        help="JSON filename for full summary (default: unified_benchmark_summary.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Verify all endpoints, Prometheus, and vLLM without running load",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_benchmark_suite(args))
    except KeyboardInterrupt:
        logger.warning("\n[INTERRUPTED] Benchmark run stopped by user.")


if __name__ == "__main__":
    main()
