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
import signal
import subprocess
import sys
import time
import uuid
from typing import Any, Callable, NamedTuple
from urllib.parse import urlsplit

try:
    from network_counter_collector import NetworkCounterCollector, load_sources
except ModuleNotFoundError:
    from test.network_counter_collector import NetworkCounterCollector, load_sources

try:
    from network_gate import collect_network_gate, phase_gate
except ModuleNotFoundError:
    from test.network_gate import collect_network_gate, phase_gate

try:
    from owned_ue_lifecycle import OwnedUELifecycle
except ModuleNotFoundError:
    from test.owned_ue_lifecycle import OwnedUELifecycle

try:
    from resource_coverage import ResourceCollector
except ModuleNotFoundError:
    from test.resource_coverage import ResourceCollector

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
    request_id: str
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
    upstream_service_time_ms: float | None = None
    server_ttft_ms: float = 0.0
    server_queue_ms: float = 0.0
    server_gen_ms: float = 0.0
    # No request-correlated Envoy/network timing is available in this runner.
    network_latency_ms: float | None = None
    proxy_queue_ms: float | None = None
    network_transport_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    content_chunk_count: int = 0
    token_count_basis: str = "unavailable"
    stream_done: bool = False
    finish_reason: str = ""
    stream_valid: bool = False

    @property
    def succeeded(self) -> bool:
        return self.http_status == 200 and self.stream_valid and self.failure_type == "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "req_id": self.req_id,
            "request_id": self.request_id,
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
            "upstream_service_time_ms": round(self.upstream_service_time_ms, 2) if self.upstream_service_time_ms is not None else None,
            "server_ttft_ms": round(self.server_ttft_ms, 2),
            "server_queue_ms": round(self.server_queue_ms, 2),
            "server_gen_ms": round(self.server_gen_ms, 2),
            "network_latency_ms": self.network_latency_ms,
            "proxy_queue_ms": self.proxy_queue_ms,
            "network_transport_ms": self.network_transport_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "content_chunk_count": self.content_chunk_count,
            "token_count_basis": self.token_count_basis,
            "stream_done": self.stream_done,
            "finish_reason": self.finish_reason,
            "stream_valid": self.stream_valid,
            "success": self.succeeded,
            "chunk_gap_mean_ms": round(self.itl_mean_ms, 2),
            "chunk_gap_p50_ms": round(self.itl_p50_ms, 2),
            "chunk_gap_p90_ms": round(self.itl_p90_ms, 2),
            "itl_basis": "content_chunk_gap_not_token_itl",
        }


def append_durable_jsonl(path: Path, data: dict[str, Any], sync: bool = True) -> None:
    """Flush every append; fsync checkpoints at phase boundaries."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data) + "\n")
        stream.flush()
        if sync:
            os.fsync(stream.fileno())


class DurableRequestRecords(list[RequestRecord]):
    """Persist each completed attempt before exposing it to phase accounting.

    The suite creates the JSONL exclusively once; phases only append and flush.
    Phase boundaries fsync the request trace; a write failure is never retried.
    """

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def append(self, record: RequestRecord) -> None:
        append_durable_jsonl(self.path, record.to_dict(), sync=False)
        super().append(record)


async def iter_sse_data(content: Any):
    """Assemble SSE data fields; aiohttp content iteration yields complete lines."""
    fields: list[str] = []
    async for line_bytes in content:
        line = line_bytes.decode("utf-8").rstrip("\r\n")
        if not line:
            if fields:
                yield "\n".join(fields)
                fields.clear()
        elif line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))
    if fields:
        yield "\n".join(fields)

# Network & TUN Interface Helpers
# ---------------------------------------------------------------------------

def discover_tun_interfaces() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Auto-detect active uesimtun* interfaces on host and classify into gnb-2 and gnb-3 pools."""
    gnb2_tuns: list[dict[str, str]] = []
    gnb3_tuns: list[dict[str, str]] = []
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
                        logger.warning("Ignoring unclassified TUN address %s on %s", ip, name)
    except Exception as exc:
        logger.debug("TUN auto-detection skipped / failed: %s", exc)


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
            except Exception:
                s.close()
                raise
            return s

        kwargs["socket_factory"] = sock_factory

    return aiohttp.TCPConnector(**kwargs)




def read_interface_counters(iface: str) -> dict[str, int | None]:
    """Read interface counters without aggregating unrelated host devices."""
    fields = (
        "rx_bytes", "rx_packets", "rx_dropped", "rx_errors",
        "tx_bytes", "tx_packets", "tx_dropped", "tx_errors",
    )
    base = Path("/sys/class/net") / iface / "statistics"
    counters: dict[str, int | None] = {}
    for field in fields:
        try:
            counters[field] = int((base / field).read_text().strip())
        except (OSError, ValueError):
            counters[field] = None
    return counters


async def sample_tun_network(
    tuns_by_target: list[tuple[dict[str, str], str]],
    output_path: Path,
    stop_event: asyncio.Event,
    phase: str,
    workload_ue: int,
    split_str: str,
    interval_s: float = 5.0,
) -> None:
    """Persist timestamped UE-bound RTT/loss and per-TUN counters."""
    loop = asyncio.get_running_loop()
    while not stop_event.is_set():
        cycle_started = time.time()
        for tun, target in tuns_by_target:
            iface = tun["iface"]
            source_ip = tun["ip"]

            def run_probe() -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["ping", "-n", "-I", iface, "-c", "1", "-W", "1", target],
                    capture_output=True, text=True, timeout=3,
                )

            failure = ""
            rtt_ms: float | None = None
            try:
                result = await loop.run_in_executor(None, run_probe)
                output = result.stdout + result.stderr
                marker = "time="
                if result.returncode == 0 and marker in output:
                    value = output.split(marker, 1)[1].split()[0]
                    rtt_ms = float(value)
                elif result.returncode != 0:
                    failure = f"ping_exit_{result.returncode}"
                else:
                    failure = "rtt_unparsed"
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
            append_durable_jsonl(output_path, {
                "timestamp": time.time(),
                "phase": phase,
                "workload_ue": workload_ue,
                "split_str": split_str,
                "source_iface": iface,
                "source_ip": source_ip,
                "target": target,
                "rtt_ms": rtt_ms,
                "loss": rtt_ms is None,
                "failure": failure,
                "interface_counters": read_interface_counters(iface),
            }, sync=False)
        delay = max(0.1, interval_s - (time.time() - cycle_started))
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass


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


def query_prometheus_raw(prom_url: str, query: str) -> list[dict[str, Any]] | None:
    """Execute an instant vector query against Prometheus and return raw result objects.

    Returns None on connection/HTTP error or non-success status, distinguishing network/query
    failures from genuine zero-match responses.
    """
    if not prom_url:
        return None
    try:
        resp = requests.get(
            f"{prom_url}/api/v1/query",
            params={"query": query},
            timeout=5.0,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("status") != "success":
            return None
        return data.get("data", {}).get("result", [])
    except Exception as exc:
        logger.debug("Prometheus query error for '%s': %s", query, exc)
        return None


def parse_vllm_pod_metrics(series_list: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map unique pod name -> {'node': node, 'value': float} from Prometheus series."""
    if series_list is None:
        return {}
    pod_map: dict[str, dict[str, Any]] = {}
    for item in series_list:
        metric = item.get("metric", {})
        pod = metric.get("pod")
        if not pod:
            continue
        node = metric.get("node") or metric.get("instance") or "unknown"
        try:
            val = float(item["value"][1])
            pod_map[pod] = {"node": node, "value": val}
        except (ValueError, TypeError, IndexError):
            continue
    return pod_map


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
        sample_path: Path | None = None,
        phase_context: dict[str, Any] | None = None,
    ) -> None:
        self.prom_url = prom_url
        self.gnb2_metrics_url = gnb2_metrics_url
        self.gnb3_metrics_url = gnb3_metrics_url
        self.interval_s = interval_s
        self.sample_path = sample_path
        self.phase_context = phase_context or {}
        self.stop_event = asyncio.Event()
        self.samples: list[dict[str, Any]] = []

    async def start(self) -> None:
        async with aiohttp.ClientSession() as session:
            while not self.stop_event.is_set():
                sample_t = time.time()
                loop = asyncio.get_running_loop()

                # 1. Primary path: Query Prometheus for per-pod series across all nodes
                prom_waiting_raw = None
                prom_running_raw = None
                prom_kv_raw = None
                gpu_mapping: dict[str, float] = {}

                if self.prom_url:
                    prom_waiting_raw = await loop.run_in_executor(
                        None,
                        query_prometheus_raw,
                        self.prom_url,
                        'vllm:num_requests_waiting{pod=~"vllm-edge-inference-.*"}',
                    )
                    prom_running_raw = await loop.run_in_executor(
                        None,
                        query_prometheus_raw,
                        self.prom_url,
                        'vllm:num_requests_running{pod=~"vllm-edge-inference-.*"}',
                    )
                    prom_kv_raw = await loop.run_in_executor(
                        None,
                        query_prometheus_raw,
                        self.prom_url,
                        'vllm:kv_cache_usage_perc{pod=~"vllm-edge-inference-.*"}',
                    )
                    gpu_mapping = await loop.run_in_executor(
                        None,
                        query_prometheus_vector,
                        self.prom_url,
                        'avg by (node) (DCGM_FI_DEV_GPU_UTIL{node=~"gnb-2|gnb-3|core-5g"})',
                    )

                waiting_pods = parse_vllm_pod_metrics(prom_waiting_raw)
                running_pods = parse_vllm_pod_metrics(prom_running_raw)
                kv_pods = parse_vllm_pod_metrics(prom_kv_raw)

                if waiting_pods or running_pods or kv_pods:
                    # De-duplicated unique per-pod Prometheus series
                    cluster_waiting = sum(p["value"] for p in waiting_pods.values()) if waiting_pods else 0.0
                    cluster_running = sum(p["value"] for p in running_pods.values()) if running_pods else 0.0
                    cluster_kv = float(np.mean([p["value"] for p in kv_pods.values()])) if kv_pods else 0.0

                    def _node_sum(pod_dict: dict[str, dict[str, Any]], node_name: str) -> float | None:
                        vals = [p["value"] for p in pod_dict.values() if p["node"] == node_name]
                        return sum(vals) if vals else None

                    def _node_avg(pod_dict: dict[str, dict[str, Any]], node_name: str) -> float | None:
                        vals = [p["value"] for p in pod_dict.values() if p["node"] == node_name]
                        return float(np.mean(vals)) if vals else None

                    g2_wait = _node_sum(waiting_pods, "gnb-2")
                    g3_wait = _node_sum(waiting_pods, "gnb-3")
                    core_wait = _node_sum(waiting_pods, "core-5g")

                    g2_run = _node_sum(running_pods, "gnb-2")
                    g3_run = _node_sum(running_pods, "gnb-3")
                    core_run = _node_sum(running_pods, "core-5g")

                    g2_kv = _node_avg(kv_pods, "gnb-2")
                    g3_kv = _node_avg(kv_pods, "gnb-3")
                    core_kv = _node_avg(kv_pods, "core-5g")
                else:
                    # 2. Fallback: Direct node scraping when Prometheus has no series or is not reachable
                    g2_task = scrape_vllm_node_metrics(session, self.gnb2_metrics_url)
                    g3_task = scrape_vllm_node_metrics(session, self.gnb3_metrics_url)
                    g2_m, g3_m = await asyncio.gather(g2_task, g3_task)

                    g2_wait = g2_m.get("vllm:num_requests_waiting") if g2_m else None
                    g3_wait = g3_m.get("vllm:num_requests_waiting") if g3_m else None
                    core_wait = None

                    g2_run = g2_m.get("vllm:num_requests_running") if g2_m else None
                    g3_run = g3_m.get("vllm:num_requests_running") if g3_m else None
                    core_run = None

                    g2_kv = (g2_m.get("vllm:kv_cache_usage_perc") or g2_m.get("vllm:gpu_cache_usage_factor")) if g2_m else None
                    g3_kv = (g3_m.get("vllm:kv_cache_usage_perc") or g3_m.get("vllm:gpu_cache_usage_factor")) if g3_m else None
                    core_kv = None

                    valid_waits = [w for w in (g2_wait, g3_wait) if w is not None]
                    cluster_waiting = sum(valid_waits) if valid_waits else None
                    valid_runs = [r for r in (g2_run, g3_run) if r is not None]
                    cluster_running = sum(valid_runs) if valid_runs else None
                    valid_kvs = [k for k in (g2_kv, g3_kv) if k is not None]
                    cluster_kv = float(np.mean(valid_kvs)) if valid_kvs else None

                sample = {
                    "timestamp": sample_t,
                    **self.phase_context,
                    "gnb2_waiting": g2_wait,
                    "gnb3_waiting": g3_wait,
                    "core5g_waiting": core_wait,
                    "cluster_waiting": cluster_waiting,
                    "gnb2_running": g2_run,
                    "gnb3_running": g3_run,
                    "core5g_running": core_run,
                    "cluster_running": cluster_running,
                    "gnb2_kv_cache_pct": (g2_kv * 100.0) if g2_kv is not None else None,
                    "gnb3_kv_cache_pct": (g3_kv * 100.0) if g3_kv is not None else None,
                    "core5g_kv_cache_pct": (core_kv * 100.0) if core_kv is not None else None,
                    "cluster_kv_cache_pct": (cluster_kv * 100.0) if cluster_kv is not None else None,
                    "gnb2_gpu_util": gpu_mapping.get("gnb-2"),
                    "gnb3_gpu_util": gpu_mapping.get("gnb-3"),
                    "core5g_gpu_util": gpu_mapping.get("core-5g"),
                    "reporting_pods": list(waiting_pods.keys()) if waiting_pods else [],
                }
                self.samples.append(sample)
                if self.sample_path is not None:
                    append_durable_jsonl(self.sample_path, sample, sync=False)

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
                "core5g_queue_waiting_avg": 0.0,
                "core5g_queue_waiting_max": 0.0,
                "cluster_queue_waiting_avg": 0.0,
                "cluster_queue_waiting_max": 0.0,
                "gnb2_running_avg": 0.0,
                "gnb2_running_max": 0.0,
                "gnb3_running_avg": 0.0,
                "gnb3_running_max": 0.0,
                "core5g_running_avg": 0.0,
                "core5g_running_max": 0.0,
                "cluster_running_avg": 0.0,
                "cluster_running_max": 0.0,
                "gnb2_kv_cache_avg_pct": 0.0,
                "gnb2_kv_cache_peak_pct": 0.0,
                "gnb3_kv_cache_avg_pct": 0.0,
                "gnb3_kv_cache_peak_pct": 0.0,
                "core5g_kv_cache_avg_pct": 0.0,
                "core5g_kv_cache_peak_pct": 0.0,
                "cluster_kv_cache_avg_pct": 0.0,
                "cluster_kv_cache_peak_pct": 0.0,
                "gnb2_gpu_util_avg": 0.0,
                "gnb2_gpu_util_peak": 0.0,
                "gnb3_gpu_util_avg": 0.0,
                "gnb3_gpu_util_peak": 0.0,
                "core5g_gpu_util_avg": 0.0,
                "core5g_gpu_util_peak": 0.0,
            }

        def _avg(k: str) -> float:
            vals = [s[k] for s in self.samples if k in s and s[k] is not None]
            return round(float(np.mean(vals)), 2) if vals else 0.0

        def _max(k: str) -> float:
            vals = [s[k] for s in self.samples if k in s and s[k] is not None]
            return round(float(np.max(vals)), 2) if vals else 0.0

        return {
            "gnb2_queue_waiting_avg": _avg("gnb2_waiting"),
            "gnb2_queue_waiting_max": _max("gnb2_waiting"),
            "gnb3_queue_waiting_avg": _avg("gnb3_waiting"),
            "gnb3_queue_waiting_max": _max("gnb3_waiting"),
            "core5g_queue_waiting_avg": _avg("core5g_waiting"),
            "core5g_queue_waiting_max": _max("core5g_waiting"),
            "cluster_queue_waiting_avg": _avg("cluster_waiting"),
            "cluster_queue_waiting_max": _max("cluster_waiting"),
            "gnb2_running_avg": _avg("gnb2_running"),
            "gnb2_running_max": _max("gnb2_running"),
            "gnb3_running_avg": _avg("gnb3_running"),
            "gnb3_running_max": _max("gnb3_running"),
            "core5g_running_avg": _avg("core5g_running"),
            "core5g_running_max": _max("core5g_running"),
            "cluster_running_avg": _avg("cluster_running"),
            "cluster_running_max": _max("cluster_running"),
            "gnb2_kv_cache_avg_pct": _avg("gnb2_kv_cache_pct"),
            "gnb2_kv_cache_peak_pct": _max("gnb2_kv_cache_pct"),
            "gnb3_kv_cache_avg_pct": _avg("gnb3_kv_cache_pct"),
            "gnb3_kv_cache_peak_pct": _max("gnb3_kv_cache_pct"),
            "core5g_kv_cache_avg_pct": _avg("core5g_kv_cache_pct"),
            "core5g_kv_cache_peak_pct": _max("core5g_kv_cache_pct"),
            "cluster_kv_cache_avg_pct": _avg("cluster_kv_cache_pct"),
            "cluster_kv_cache_peak_pct": _max("cluster_kv_cache_pct"),
            "gnb2_gpu_util_avg": _avg("gnb2_gpu_util"),
            "gnb2_gpu_util_peak": _max("gnb2_gpu_util"),
            "gnb3_gpu_util_avg": _avg("gnb3_gpu_util"),
            "gnb3_gpu_util_peak": _max("gnb3_gpu_util"),
            "core5g_gpu_util_avg": _avg("core5g_gpu_util"),
            "core5g_gpu_util_peak": _max("core5g_gpu_util"),
        }

# ---------------------------------------------------------------------------
# Streaming Chat Request & Multi-Turn Engine
# ---------------------------------------------------------------------------

async def _post_ue_observation(
    session: aiohttp.ClientSession,
    telemetry_url: str,
    telemetry_token: str,
    *,
    ue_ip: str,
    duration_ms: float,
    http_status: int | None,
    success: bool,
    timed_out: bool = False,
) -> None:
    """Best-effort async report of client-side E2E TTFT/failure to UE Collector."""
    payload = {
        "ue_ip": ue_ip,
        "duration_ms": round(max(0.0, float(duration_ms)), 3),
        "http_status": http_status,
        "success": bool(success),
        "timed_out": bool(timed_out),
        "traffic_class": "user",
    }
    headers = {"Content-Type": "application/json"}
    if telemetry_token:
        headers["Authorization"] = f"Bearer {telemetry_token}"
    try:
        async with session.post(
            telemetry_url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=2.0),
        ) as resp:
            await resp.release()
    except Exception:
        pass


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
    record_sink: Callable[[RequestRecord], None] | None = None,
    telemetry_url: str = "",
    telemetry_token: str = "",
    telemetry_session: aiohttp.ClientSession | None = None,
) -> tuple[RequestRecord, str]:
    """Capture content-chunk timing, actual usage, and validated SSE completion."""
    t_start = time.perf_counter()
    wall_start = time.time()
    t_first_chunk: float | None = None
    t_prev_chunk: float | None = None
    token_latencies: list[float] = []
    content_chunk_count = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    stream_done = False
    finish_reason = ""
    stream_failure = ""
    cancelled = False
    http_status = 0
    backend_server = "unknown"
    upstream_host = ""
    upf_site = target_gnb
    error_msg = ""
    accumulated_content: list[str] = []
    upstream_service_time_ms: float | None = None
    server_ttft_ms = 0.0
    server_queue_ms = 0.0
    server_gen_ms = 0.0
    obs_sent = False

    request_id = str(uuid.uuid4())
    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=5.0, sock_read=15.0)

    # Standardized 5G UE headers recognized by Envoy / UPF
    headers = {
        "Content-Type": "application/json",
        "X-Serving-GNB": target_gnb,
        "X-UE-IP": ue_ip,
        "User-Agent": f"5g-ue-loadgen/{target_gnb}",
        "X-Request-ID": request_id,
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
                async for chunk_str in iter_sse_data(resp.content):
                    if chunk_str == "[DONE]":
                        stream_done = True
                        break
                    now_perf = time.perf_counter()
                    try:
                        chunk_json = json.loads(chunk_str)
                        if not isinstance(chunk_json, dict) or chunk_json.get("error"):
                            raise ValueError("Invalid or error SSE event")
                        usage = chunk_json.get("usage")
                        if usage is not None:
                            if not isinstance(usage, dict):
                                raise ValueError("Invalid usage event")
                            for key in ("prompt_tokens", "completion_tokens"):
                                value = usage.get(key)
                                if value is not None and (type(value) is not int or value < 0):
                                    raise ValueError(f"Invalid usage {key}")
                            # Continuous usage is cumulative, not additive.
                            if usage.get("prompt_tokens") is not None:
                                prompt_tokens = usage["prompt_tokens"]
                            if usage.get("completion_tokens") is not None:
                                completion_tokens = usage["completion_tokens"]
                        choices = chunk_json.get("choices", [])
                        if not isinstance(choices, list):
                            raise ValueError("Invalid choices event")
                        if choices:
                            choice = choices[0]
                            delta = choice.get("delta", {})
                            content = delta.get("content")
                            reason = choice.get("finish_reason")
                            if reason is not None:
                                if not isinstance(reason, str):
                                    raise ValueError("Invalid finish reason")
                                finish_reason = reason
                            if content:
                                if not isinstance(content, str):
                                    raise ValueError("Non-text content")
                                content_chunk_count += 1
                                accumulated_content.append(content)
                                if t_first_chunk is None:
                                    t_first_chunk = now_perf
                                    if telemetry_url and not is_warmup and ue_ip:
                                        obs_sent = True
                                        asyncio.create_task(
                                            _post_ue_observation(
                                                telemetry_session or session,
                                                telemetry_url,
                                                telemetry_token,
                                                ue_ip=ue_ip,
                                                duration_ms=(t_first_chunk - t_start) * 1000.0,
                                                http_status=http_status,
                                                success=(200 <= http_status < 300),
                                                timed_out=False,
                                            )
                                        )
                                elif t_prev_chunk is not None:
                                    token_latencies.append((now_perf - t_prev_chunk) * 1000.0)
                                t_prev_chunk = now_perf
                        m = chunk_json.get("metrics")
                        if isinstance(m, dict):
                            server_ttft_ms = float(m.get("time_to_first_token_ms", server_ttft_ms))
                            server_queue_ms = float(m.get("queue_time_ms", server_queue_ms))
                            server_gen_ms = float(m.get("generation_time_ms", server_gen_ms))
                    except (ValueError, TypeError, AttributeError, IndexError) as exc:
                        stream_failure = "stream_invalid"
                        error_msg = f"Invalid SSE event: {exc}"
                        break
            else:
                body_err = await resp.text()
                error_msg = f"HTTP {http_status}: {body_err[:120]}"

    except asyncio.CancelledError:
        cancelled = True
        stream_failure = "cancelled"
        error_msg = "Request cancelled before a valid completed stream"
    except Exception as exc:
        exc_str = str(exc).strip()
        error_msg = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__}"
        if isinstance(exc, asyncio.TimeoutError):
            stream_failure = "timeout"
        elif isinstance(exc, aiohttp.ClientConnectionError):
            stream_failure = "connection_error"
        else:
            stream_failure = "client_error"

    # RTT includes finish/usage/DONE, not just the last content chunk.
    t_end = time.perf_counter()
    wall_end = time.time()
    rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
    ttft_ms = max(0.0, (t_first_chunk - t_start) * 1000.0) if t_first_chunk is not None else rtt_ms
    if not obs_sent and telemetry_url and not is_warmup and ue_ip and not cancelled:
        obs_sent = True
        asyncio.create_task(
            _post_ue_observation(
                telemetry_session or session,
                telemetry_url,
                telemetry_token,
                ue_ip=ue_ip,
                duration_ms=ttft_ms,
                http_status=http_status if http_status > 0 else None,
                success=False,
                timed_out=(stream_failure == "timeout"),
            )
        )
    tokens_produced = completion_tokens if completion_tokens is not None else 0
    tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0
    stream_valid = (
        http_status == 200 and not stream_failure and stream_done
        and bool(accumulated_content) and finish_reason in ("stop", "length")
    )
    slo_violated = not stream_valid or rtt_ms > slo_threshold_ms
    ttft_slo_violated = not stream_valid or ttft_ms > ttft_slo_threshold_ms

    if stream_failure:
        failure_type = stream_failure
    elif http_status == 200 and not stream_valid:
        if not stream_done:
            failure_type = "stream_truncated"
        elif not accumulated_content:
            failure_type = "stream_empty"
        else:
            failure_type = "stream_missing_or_invalid_finish"
        error_msg = failure_type
    elif stream_valid:
        failure_type = "none"
    elif http_status == 503:
        failure_type = "http_503_shed"
    elif http_status == 0:
        failure_type = "client_error"
    else:
        failure_type = f"http_{http_status}"

    itl_mean = float(np.mean(token_latencies)) if token_latencies else 0.0
    itl_p50 = float(np.percentile(token_latencies, 50)) if token_latencies else 0.0
    itl_p90 = float(np.percentile(token_latencies, 90)) if token_latencies else 0.0

    # No request-correlated Envoy timing or interface-attributed transport
    # measurement is available here. Keep these values explicitly unknown;
    # client-minus-vLLM residuals are derived outside this request record and
    # must be labeled network + Envoy + client, never pure network.
    network_latency_ms = None
    proxy_queue_ms = None
    network_transport_ms = None
    record = RequestRecord(
        req_id=req_id,
        request_id=request_id,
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
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        content_chunk_count=content_chunk_count,
        token_count_basis="server_usage" if completion_tokens is not None else "unavailable",
        stream_done=stream_done,
        finish_reason=finish_reason,
        stream_valid=stream_valid,
    )
    if record_sink is not None:
        record_sink(record)
    if cancelled:
        raise asyncio.CancelledError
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
    telemetry_url: str = "",
    telemetry_token: str = "",
    telemetry_session: aiohttp.ClientSession | None = None,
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
            "chat_template_kwargs": {"enable_thinking": False},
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
            record_sink=results_list.append,
        )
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
                "chat_template_kwargs": {"enable_thinking": False},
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
                record_sink=results_list.append,
                telemetry_url=telemetry_url,
                telemetry_token=telemetry_token,
                telemetry_session=telemetry_session,
            )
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
                "chat_template_kwargs": {"enable_thinking": False},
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
                record_sink=results_list.append,
                telemetry_url=telemetry_url,
                telemetry_token=telemetry_token,
                telemetry_session=telemetry_session,
            )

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
                "chat_template_kwargs": {"enable_thinking": False},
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
                record_sink=results_list.append,
                telemetry_url=telemetry_url,
                telemetry_token=telemetry_token,
                telemetry_session=telemetry_session,
            )

        # Error backoff: 1.5s on HTTP 503 shedding to prevent retry storms; 0.5s on other errors
        has_503 = (rec.http_status == 503) if not multi_turn else (rec1.http_status == 503 or rec2.http_status == 503)
        has_err = (not rec.succeeded) if not multi_turn else (not rec1.succeeded or not rec2.succeeded)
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
    measurement_start_time: float | None = None,
    measurement_end_time: float | None = None,
) -> dict[str, Any]:
    """Compute comprehensive aggregated phase telemetry across latency, queuing, and hardware."""
    all_steady = [r for r in records if not r.is_warmup]
    steady = [r for r in all_steady if r.succeeded]
    total_count = len(all_steady)
    success_count = len(steady)
    failed_count = total_count - success_count
    failed_503_count = sum(1 for r in all_steady if r.http_status == 503)
    failed_timeout_count = sum(1 for r in all_steady if "timeout" in r.failure_type)
    explicit_window = measurement_start_time is not None and measurement_end_time is not None
    if (measurement_start_time is None) != (measurement_end_time is None):
        raise ValueError("Both measurement window boundaries are required")
    if not explicit_window:
        measurement_start_time = min((r.start_time for r in records), default=0.0)
        measurement_end_time = max((r.end_time for r in records), default=measurement_start_time)
    duration_s = measurement_end_time - measurement_start_time
    if duration_s < 0 or (explicit_window and duration_s == 0):
        raise ValueError("Measurement window must have positive duration")
    def rate(count: float) -> float:
        return round(count / duration_s, 4) if duration_s > 0 else 0.0

    if steady:
        rtts = np.array([r.rtt_ms for r in steady])
        ttfts = np.array([r.ttft_ms for r in steady])
        itls = np.array([r.itl_mean_ms for r in steady if r.itl_mean_ms > 0])
        total_tokens = sum(r.completion_tokens or 0 for r in steady)
        slo_violations = sum(1 for r in steady if r.rtt_ms > slo_threshold_ms)
        slo_violation_pct = round((slo_violations / success_count) * 100.0, 2)
        ttft_slo_violations = sum(1 for r in steady if r.ttft_ms > ttft_slo_threshold_ms)
        ttft_slo_violation_pct = round((ttft_slo_violations / success_count) * 100.0, 2)
        goodput_slo_requests = sum(
            1 for r in steady if (r.ttft_ms <= ttft_slo_threshold_ms and r.rtt_ms <= slo_threshold_ms)
        )
        goodput_slo_rps = rate(goodput_slo_requests)
        rate_rps = rate(success_count)
        rate_tok_per_sec = rate(total_tokens)

        rtt_p50 = round(float(np.percentile(rtts, 50)), 1)
        rtt_p90 = round(float(np.percentile(rtts, 90)), 1)
        rtt_p99 = round(float(np.percentile(rtts, 99)), 1)
        ttft_p50 = round(float(np.percentile(ttfts, 50)), 1)
        ttft_p90 = round(float(np.percentile(ttfts, 90)), 1)
        itl_mean = round(float(np.mean(itls)), 2) if len(itls) > 0 else 0.0
        itl_p50 = round(float(np.percentile(itls, 50)), 2) if len(itls) > 0 else 0.0
        itl_p90 = round(float(np.percentile(itls, 90)), 2) if len(itls) > 0 else 0.0
    else:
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
        "measurement_start_time": measurement_start_time,
        "measurement_end_time": measurement_end_time,
        "measurement_window_basis": "explicit_phase_including_warmup_and_drain" if explicit_window else "all_attempt_span_fallback",
        "rate_basis": "non_warmup_attempt_cohort_over_full_phase_window",
        "offered_rps": rate(total_count),
        "admitted_requests": sum(r.http_status == 200 for r in all_steady),
        "admitted_rps": rate(sum(r.http_status == 200 for r in all_steady)),
        "completed_rps": rate_rps,
        "availability_pct": round(success_count / total_count * 100.0, 2) if total_count else 0.0,
        "all_attempt_joint_attainment_pct": round(goodput_slo_requests / total_count * 100.0, 2) if total_count else 0.0,
        "failed_stream_requests": sum(r.http_status == 200 and not r.succeeded for r in all_steady),
        "failed_connection_requests": sum(r.failure_type == "connection_error" for r in all_steady),
        "failed_client_requests": sum(r.failure_type == "client_error" for r in all_steady),
        "total_prompt_tokens": sum(r.prompt_tokens or 0 for r in steady),
        "usage_known_requests": sum(r.completion_tokens is not None for r in steady),
        "usage_missing_requests": sum(r.completion_tokens is None for r in steady),
        "token_count_basis": "server_usage_only_missing_not_estimated",
        "chunk_gap_mean_ms": itl_mean,
        "chunk_gap_p50_ms": itl_p50,
        "chunk_gap_p90_ms": itl_p90,
        "itl_basis": "content_chunk_gap_not_token_itl",
    }

    # Per-GNB Origin Breakdown
    for prefix, target_gnb in [("gnb2", "gnb-2"), ("gnb3", "gnb-3")]:
        origin_all = [r for r in all_steady if r.target_gnb == target_gnb]
        origin_succ = [r for r in origin_all if r.succeeded]
        stats[f"{prefix}_requests"] = len(origin_all)
        stats[f"{prefix}_success"] = len(origin_succ)
        stats[f"{prefix}_failed"] = len(origin_all) - len(origin_succ)
        stats[f"{prefix}_failed_503"] = sum(1 for r in origin_all if r.http_status == 503)
        stats[f"{prefix}_failed_timeout"] = sum(1 for r in origin_all if "timeout" in r.failure_type)
        stats[f"{prefix}_offered_rps"] = rate(len(origin_all))
        stats[f"{prefix}_completed_rps"] = rate(len(origin_succ))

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
    slo_flag = "✓ PASS" if s["success_requests"] and s["rtt_p90_ms"] <= s["slo_threshold_ms"] else "✗ BREACH/NO DATA"
    ttft_slo_flag = "✓ PASS" if s["success_requests"] and s["ttft_p90_ms"] <= s.get("ttft_slo_threshold_ms", 1000.0) else "✗ BREACH/NO DATA"
    print("\n" + "=" * 90)
    print(f"  PHASE COMPLETE: {s['phase'].upper()} ({s['split_str']}) | WORKLOAD: {s['workload_ue']} UEs | MODE: {s['mode'].upper()}")
    print("=" * 90)
    print(
        f"  [Latency & Quality: valid-success-conditioned percentiles]\n"
        f"    RTT P50: {s['rtt_p50_ms']:.1f}ms | RTT P90: {s['rtt_p90_ms']:.1f}ms [{slo_flag}] | RTT P99: {s['rtt_p99_ms']:.1f}ms\n"
        f"    TTFT P50: {s['ttft_p50_ms']:.1f}ms | TTFT P90: {s['ttft_p90_ms']:.1f}ms [{ttft_slo_flag}] | Content-chunk gap P50: {s['itl_p50_ms']:.1f}ms | Mean: {s['itl_mean_ms']:.1f}ms (NOT token ITL)\n"
        f"    RTT SLO Violations (>{s['slo_threshold_ms']:.0f}ms): {s['slo_violation_pct']:.1f}% ({s['slo_violations']}/{s['success_requests']} reqs) | Knee % of SLO: {s['slo_pct_of_target']:.1f}%\n"
        f"    TTFT SLO Violations (>{s.get('ttft_slo_threshold_ms', 1000.0):.0f}ms): {s.get('ttft_slo_violation_pct', 0.0):.1f}% ({s.get('ttft_slo_violations', 0)}/{s['success_requests']} reqs)\n"
        f"    Admission & Errors: HTTP200={s['admitted_requests']} | Valid={s['success_requests']} | Failed={s['failed_requests']} | 503={s.get('failed_503_requests', 0)} | Timeout={s.get('failed_timeout_requests', 0)}\n"
        f"    Throughput: {s['rate_rps']:.2f} rps ({s['rate_tok_per_sec']:.1f} server-usage tok/s; usage known {s['usage_known_requests']}/{s['success_requests']}) | SLO Goodput: {s.get('goodput_slo_rps', 0.0):.2f} rps\n"
        f"    All-attempt joint attainment: {s['all_attempt_joint_attainment_pct']:.2f}% | Availability: {s['availability_pct']:.2f}% | Full phase window: {s['duration_s']:.2f}s"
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

async def execute_dry_run(args: argparse.Namespace, record_path: Path | None = None) -> bool:
    """Execute dry-run sanity check on all endpoints, Prometheus, and vLLM without full load."""
    print("\n" + "=" * 90)
    print(f"{'5G MEC BENCHMARK DRY RUN SANITY VERIFICATION':^90}")
    print("=" * 90)
    checks_ok = True

    # 1. Prometheus Check
    print(f"[*] Checking Prometheus at {args.prom_url}...")
    try:
        gpu_map = query_prometheus_vector(args.prom_url, 'DCGM_FI_DEV_GPU_UTIL{node=~"gnb-2|gnb-3|core-5g"}')
        softirq_map = query_prometheus_vector(args.prom_url, 'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3|core-5g"})')
        net_tx = query_prometheus_vector(args.prom_url, 'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3|core-5g", device!="lo"})')
        if not gpu_map or not softirq_map or not net_tx:
            raise RuntimeError("Required Prometheus queries returned missing data")
        print(f"    [✓] Prometheus reachable! Nodes found: {list(set(list(gpu_map.keys()) + list(softirq_map.keys())))}")
        print(f"        DCGM GPU: {gpu_map}")
        print(f"        CPU SoftIRQ: {softirq_map}")
        print(f"        Network TX: {net_tx}")
    except Exception as exc:
        print(f"    [✗] Prometheus check failed: {exc}")
        checks_ok = False

    # 2. Direct vLLM Metrics Check
    async with aiohttp.ClientSession() as session:
        prom_pods_raw = query_prometheus_raw(args.prom_url, 'vllm:num_requests_waiting{pod=~"vllm-edge-inference-.*"}') if args.prom_url else None
        prom_pods = parse_vllm_pod_metrics(prom_pods_raw)
        if prom_pods:
            print(f"    [✓] Prometheus vLLM metrics active for {len(prom_pods)} pod(s): {list(prom_pods.keys())}")

        print(f"[*] Checking vLLM direct metrics gnb-2 ({args.gnb2_metrics_url})...")
        m2 = await scrape_vllm_node_metrics(session, args.gnb2_metrics_url)
        if m2:
            print(f"    [✓] gnb-2 vLLM metrics OK: waiting={m2.get('vllm:num_requests_waiting')}, running={m2.get('vllm:num_requests_running')}, kv_cache={m2.get('vllm:kv_cache_usage_perc')}")
        else:
            if not prom_pods:
                checks_ok = False
            print(f"    [!] gnb-2 vLLM direct metrics unreachable or empty.")

        print(f"[*] Checking vLLM direct metrics gnb-3 ({args.gnb3_metrics_url})...")
        m3 = await scrape_vllm_node_metrics(session, args.gnb3_metrics_url)
        if m3:
            print(f"    [✓] gnb-3 vLLM metrics OK: waiting={m3.get('vllm:num_requests_waiting')}, running={m3.get('vllm:num_requests_running')}, kv_cache={m3.get('vllm:kv_cache_usage_perc')}")
        else:
            if not prom_pods and not m2:
                checks_ok = False
            print(f"    [!] gnb-3 vLLM direct metrics unreachable or empty.")
        # 3. Model Inference Endpoint Check
        target_urls = []
        if args.mode == "baseline" and not args.use_cell_endpoints:
            target_urls.append(("baseline", args.url or args.vllm_url or args.baseline_url))
        else:
            target_urls.append(("gnb-2", args.url or args.vllm_url or args.gnb2_url))
            target_urls.append(("gnb-3", args.url or args.vllm_url or args.gnb3_url))

        for name, url in target_urls:
            print(f"[*] Testing streaming SSE completion to {name} ({url})...")
            test_payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": "Dry run ping test"}],
                "max_tokens": 4,
                "chat_template_kwargs": {"enable_thinking": False},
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
                is_warmup=True,
                record_sink=DurableRequestRecords(record_path).append if record_path is not None else None,
            )
            if rec.succeeded:
                print(f"    [✓] {name} Inference OK! TTFT: {rec.ttft_ms:.1f}ms, RTT: {rec.rtt_ms:.1f}ms, tokens: {rec.tokens_produced}, reply: '{reply.strip()}'")
            else:
                checks_ok = False
                print(f"    [✗] {name} Inference failed: HTTP {rec.http_status} - {rec.error_msg}")

    print("=" * 90)
    print("  Dry-Run complete. " + ("Verification succeeded.\n" if checks_ok else "Verification FAILED.\n"))
    return checks_ok


async def wait_for_endpoints_ready(
    targets: list[tuple[str, str]],
    model: str,
    timeout_sec: float = 90.0,
    poll_interval: float = 3.0,
    record_path: Path | None = None,
) -> bool:
    """Poll until every endpoint returns a valid, terminated content stream."""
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
                        "chat_template_kwargs": {"enable_thinking": False},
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
                        record_sink=DurableRequestRecords(record_path).append if record_path is not None else None,
                    )
                    if rec.succeeded:
                        elapsed = time.time() - endpoint_start
                        logger.info("  [✓] Endpoint %s is READY! (took %.1fs, TTFT: %.1fms)", name, elapsed, rec.ttft_ms)
                        ready = True
                        break
                    else:
                        logger.debug("Endpoint %s returned HTTP %d, waiting...", name, rec.http_status)
                except OSError:
                    # Network errors are captured in the request record; this is
                    # a persistence failure and must not be treated as readiness retry.
                    raise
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
def collect_optional_network_gate(path: Path, clock_limit: float) -> dict[str, Any]:
    """Preserve attribution collection failures as diagnostics, not phase gates."""
    try:
        return collect_network_gate(path, max_clock_bound_ms=clock_limit)
    except Exception as exc:
        return {"ready": False, "blockers": [f"collection failed: {type(exc).__name__}: {exc}"]}


def check_phase_coverage(resource_gate: dict[str, Any] | None,
                         network_gate: dict[str, Any] | None) -> None:
    """Enforce resource coverage while reporting optional attribution gaps."""
    if resource_gate is not None and not resource_gate["ready"]:
        raise RuntimeError("phase resource coverage gate blocked; evidence retained")
    if network_gate is not None and not network_gate["ready"]:
        logger.warning("Optional network/clock attribution incomplete; boundary evidence retained")



def parse_phase_schedule(value: str) -> list[dict[str, Any]]:
    """Parse exact ordered UE allocations as total:gnb2:gnb3 entries."""
    phases = []
    for index, entry in enumerate(value.split(","), start=1):
        fields = [field.strip() for field in entry.split(":")]
        if len(fields) != 3 or any(not field.isdecimal() for field in fields):
            raise ValueError("phase schedule entries must be total:gnb2:gnb3")
        total, gnb2, gnb3 = map(int, fields)
        if total < 1 or gnb2 + gnb3 != total:
            raise ValueError("phase schedule counts must be nonnegative and sum to total UEs")
        phases.append({
            "phase": f"phase_{index:02d}",
            "workload_ue": total,
            "gnb2_ues": gnb2,
            "gnb3_ues": gnb3,
            "split_str": f"{gnb2}:{gnb3}",
            "exact_counts": True,
        })
    if not phases:
        raise ValueError("phase schedule must contain at least one phase")
    return phases

async def run_benchmark_suite(args: argparse.Namespace, lifecycle: OwnedUELifecycle | None = None) -> None:
    """Execute complete benchmark suite across configured workloads and mobility phases."""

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
    # Refuse collisions rather than overwriting evidence from an earlier attempt.
    with jsonl_requests_path.open("x", encoding="utf-8") as trace:
        trace.flush()
        os.fsync(trace.fileno())
    checkpoint_path = out_dir / f"phases_{args.mode}_{suite_ts}.jsonl"
    network_samples_path = out_dir / f"network_samples_{args.mode}_{suite_ts}.jsonl"
    telemetry_samples_path = out_dir / f"telemetry_samples_{args.mode}_{suite_ts}.jsonl"
    network_counter_path = out_dir / f"network_counters_{args.mode}_{suite_ts}.jsonl"
    network_sources = load_sources(Path(args.network_sources)) if getattr(args, "network_sources", None) else []
    args.chat_template_kwargs = {"enable_thinking": False}
    if args.dry_run:
        if not await execute_dry_run(args, record_path=jsonl_requests_path):
            raise RuntimeError("Dry-run verification failed; aborting")
        return
    if getattr(args, "allow_tun_fallback", False):
        raise ValueError("--allow-tun-fallback is unsafe and no longer supported")

    # Workload parsing and optional exact per-phase allocation.
    scheduled_phases = parse_phase_schedule(args.phase_schedule) if args.phase_schedule else None
    workloads = (
        [phase["workload_ue"] for phase in scheduled_phases]
        if scheduled_phases
        else [int(w.strip()) for w in args.workloads.split(",") if w.strip()]
    )
    if not workloads or any(w <= 0 for w in workloads) or args.phase_duration <= 0:
        raise ValueError("Positive workloads and phase duration are required")

    if scheduled_phases:
        phases_to_run = [{"phase": "scheduled", "gnb2_pct": 50,
                          "gnb3_pct": 50, "split_str": "scheduled"}]
    elif args.split:
        try:
            p2_str, p3_str = args.split.split(":")
            p2_pct, p3_pct = int(p2_str), int(p3_str)
            if p2_pct < 0 or p3_pct < 0 or p2_pct + p3_pct != 100:
                raise ValueError("Split percentages must be nonnegative and sum to 100")
            phases_to_run = [{"phase": "single_split", "gnb2_pct": p2_pct, "gnb3_pct": p3_pct, "split_str": args.split}]
        except Exception:
            raise ValueError(f"Invalid split format '{args.split}'; expected 'GNB2:GNB3' (e.g. '50:50')")
    elif args.calibrate:
        phases_to_run = [{"phase": "calib_50_50", "gnb2_pct": 50, "gnb3_pct": 50, "split_str": "50:50"}]
    else:
        phases_to_run = MOBILITY_PHASES

    # Resolve TUN interfaces if auto-detection enabled
    gnb2_tuns: list[dict[str, str]] = []
    gnb3_tuns: list[dict[str, str]] = []
    if args.auto_detect_tuns and lifecycle is None:
        detected_gnb2, detected_gnb3 = discover_tun_interfaces()
        gnb2_tuns = detected_gnb2
        gnb3_tuns = detected_gnb3

    logger.info("=" * 80)
    logger.info("5G MEC UNIFIED BENCHMARK HARNESS")
    logger.info("Mode             : %s", args.mode.upper())
    logger.info("Workload(s)      : %s concurrent UEs", workloads)
    phase_labels = (
        [phase["split_str"] for phase in scheduled_phases]
        if scheduled_phases else [phase["split_str"] for phase in phases_to_run]
    )
    logger.info("Phase(s)         : %s", phase_labels)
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

    if args.mode == "baseline" and not args.use_cell_endpoints:
        pre_targets = [("baseline", args.url or args.vllm_url or args.baseline_url)]
    else:
        pre_targets = [("gnb-2", args.url or args.vllm_url or args.gnb2_url),
                       ("gnb-3", args.url or args.vllm_url or args.gnb3_url)]

    # Actively poll and wait for target endpoints to be ready up to --wait-ready-sec (default: 90s)
    if args.wait_ready_sec > 0:
        if not await wait_for_endpoints_ready(pre_targets, model=args.model, timeout_sec=args.wait_ready_sec, record_path=jsonl_requests_path):
            raise RuntimeError("Required inference endpoints failed readiness; aborting")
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
                            "chat_template_kwargs": {"enable_thinking": False},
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
                        record_sink=DurableRequestRecords(jsonl_requests_path).append,
                    )
                    if not rec.succeeded:
                        raise RuntimeError(f"Pre-warmup failed for {name}: {rec.failure_type}")
                    logger.info("  [✓] Pre-warmup ping to %s completed in %.1f ms (HTTP %d)", name, rec.rtt_ms, rec.http_status)
                except Exception as e:
                    raise RuntimeError(f"Pre-warmup failed for {name}") from e
        await asyncio.sleep(2.0)

    for w_idx, wl in enumerate(workloads):
        if w_idx > 0 and not scheduled_phases and args.ramp_up_wait > 0:
            print("\n" + "=" * 90)
            print(f"  RAMP-UP COOLDOWN: Resting {args.ramp_up_wait:.1f}s before advancing to {wl} UEs...")
            print("  (Allows cluster queues to clear and new pods to deploy/stabilize)")
            print("=" * 90)
            await asyncio.sleep(args.ramp_up_wait)
            if args.wait_ready_sec > 0:
                if not await wait_for_endpoints_ready(pre_targets, model=args.model, timeout_sec=args.wait_ready_sec, record_path=jsonl_requests_path):
                    raise RuntimeError("Required inference endpoints failed readiness after cooldown")

        for phase_info in phases_to_run:
            p_info = scheduled_phases[w_idx] if scheduled_phases else phase_info
            if scheduled_phases and p_info["workload_ue"] != wl:
                raise RuntimeError("scheduled workload sequence is inconsistent")
            split_str = p_info["split_str"]
            p_name = p_info["phase"]

            clock_limit = getattr(args, "max_clock_bound_ms", None)
            if clock_limit is not None:
                boundary_prefix = f"network_gate_{args.mode}_{suite_ts}_{w_idx}_{p_name}"
                before_path = out_dir / f"{boundary_prefix}_before.json"
                before_gate = await asyncio.to_thread(
                    collect_optional_network_gate, before_path, clock_limit)

            print("\n" + "=" * 90)
            print(f"  STARTING PHASE: {p_name.upper()} ({split_str}) | WORKLOAD: {wl} UEs | MODE: {args.mode.upper()}")
            print("=" * 90)

            # Auto-switch UERANSIM if requested
            if args.auto_switch_ues:
                if lifecycle is None:
                    raise RuntimeError("Owned UE lifecycle is required for auto-switch")
                if w_idx > 0:
                    await asyncio.sleep(2.0)
                if p_info.get("exact_counts"):
                    gnb2_tuns, gnb3_tuns = lifecycle.switch_counts(
                        wl, p_info["gnb2_ues"], p_info["gnb3_ues"])
                else:
                    gnb2_tuns, gnb3_tuns = lifecycle.switch(wl, split_str)

            # Exact schedules retain integer UE counts; percentage schedules use floor division.
            if p_info.get("exact_counts"):
                gnb2_ues, gnb3_ues = p_info["gnb2_ues"], p_info["gnb3_ues"]
            else:
                gnb2_ues = int(wl * p_info["gnb2_pct"] // 100)
                gnb3_ues = wl - gnb2_ues
            if p_info.get("gnb2_pct") == 50 and gnb2_ues != gnb3_ues:
                raise ValueError("A 50:50 phase requires an even UE population")
            append_durable_jsonl(checkpoint_path, {
                "event": "phase_preflight", "timestamp": time.time(), "phase": p_name,
                "workload_ue": wl, "split_str": split_str,
                "gnb2_ues": gnb2_ues, "gnb3_ues": gnb3_ues,
                "traffic_path": "ue_tun" if args.auto_detect_tuns else "lan_diagnostic",
            })

            # Verify and settle TUN interfaces if auto-detection is enabled
            if args.auto_detect_tuns:
                if lifecycle is None:
                    for _ in range(20):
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
                'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3|core-5g"})',
            )
            net_tx_before = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3|core-5g", device!="lo"})',
            )
            net_rx_before = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_receive_bytes_total{node=~"gnb-2|gnb-3|core-5g", device!="lo"})',
            )

            resource_collector = None
            resource_task = None
            resource_stop = asyncio.Event()
            if getattr(args, "resource_coverage", False):
                resource_collector = ResourceCollector(
                    out_dir / f"resources_{args.mode}_{suite_ts}_{w_idx}_{p_name}.jsonl",
                    args.prom_url, {"phase": p_name, "workload_ue": wl, "split_str": split_str},
                    kubectl_host=getattr(args, "resource_kubectl_host", None),
                    inventory_file=getattr(args, "resource_inventory_file", None),
                    inventory_id=getattr(args, "resource_inventory_id", None))
                issues = await asyncio.to_thread(resource_collector.sample, "phase_start")
                if issues:
                    append_durable_jsonl(checkpoint_path, {
                        "event": "resource_gate", "timestamp": time.time(), "phase": p_name,
                        "workload_ue": wl, "ready": False, "issues": issues,
                        "artifact": str(resource_collector.path),
                    })
                    raise RuntimeError("phase resource coverage unavailable before workload")
                resource_task = asyncio.create_task(resource_collector.periodic(resource_stop))

            # Start Periodic Queuing & Telemetry Poller
            sampler = TelemetrySampler(
                prom_url=args.prom_url,
                gnb2_metrics_url=args.gnb2_metrics_url,
                gnb3_metrics_url=args.gnb3_metrics_url,
                interval_s=2.0,
                sample_path=telemetry_samples_path,
                phase_context={"phase": p_name, "workload_ue": wl, "split_str": split_str},
            )
            sampler_task = asyncio.create_task(sampler.start())

            phase_records: list[RequestRecord] = DurableRequestRecords(jsonl_requests_path)
            stop_event = asyncio.Event()
            watchdog_task = None
            network_probe_task = None
            network_probe_stop = asyncio.Event()
            if gnb2_tuns or gnb3_tuns:
                watchdog_task = asyncio.create_task(ueransim_carrier_watchdog(gnb2_tuns + gnb3_tuns, stop_event))
                probe_targets = [
                    *((tun, "10.34.211.196") for tun in gnb2_tuns[:gnb2_ues]),
                    *((tun, "10.34.210.3") for tun in gnb3_tuns[:gnb3_ues]),
                ]
                network_probe_task = asyncio.create_task(
                    sample_tun_network(
                        probe_targets, network_samples_path, network_probe_stop,
                        p_name, wl, split_str,
                    )
                )

            counter_sources = list(network_sources)
            active_tuns = [tun["iface"] for tun, _ in probe_targets] if (gnb2_tuns or gnb3_tuns) else []
            if active_tuns:
                if any(source["name"] == "nuc-active-tuns" for source in counter_sources):
                    raise ValueError("network source name nuc-active-tuns is reserved")
                counter_sources.append({"name": "nuc-active-tuns", "namespace": "runner network namespace",
                                        "kind": "local", "interfaces": active_tuns})
            counter_collector = NetworkCounterCollector(
                counter_sources, network_counter_path,
                {"phase": p_name, "workload_ue": wl, "split_str": split_str},
            )
            counter_stop = asyncio.Event()
            await asyncio.to_thread(counter_collector.sample, "phase_start")
            counter_task = asyncio.create_task(counter_collector.periodic(counter_stop))

            # Set up client sessions and launch UE workers
            async with AsyncExitStack() as phase_stack:
                telemetry_session: aiohttp.ClientSession | None = None
                if args.ue_telemetry_url:
                    telemetry_session = await phase_stack.enter_async_context(aiohttp.ClientSession())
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
                            telemetry_url=args.ue_telemetry_url,
                            telemetry_token=args.ue_telemetry_token,
                            telemetry_session=telemetry_session,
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
                            telemetry_url=args.ue_telemetry_url,
                            telemetry_token=args.ue_telemetry_token,
                            telemetry_session=telemetry_session,
                        )
                    )
                    tasks.append(t)

                # Progress loop
                p_start = time.time()
                append_durable_jsonl(checkpoint_path, {
                    "event": "phase_started", "timestamp": p_start, "phase": p_name,
                    "workload_ue": wl, "split_str": split_str,
                    "planned_generation_duration_s": args.phase_duration,
                    "gnb2_tuns": gnb2_tuns[:gnb2_ues], "gnb3_tuns": gnb3_tuns[:gnb3_ues],
                })
                next_checkpoint = p_start + 30.0
                while time.time() - p_start < args.phase_duration:
                    await asyncio.sleep(1.0)
                    elapsed = time.time() - p_start
                    if time.time() >= next_checkpoint:
                        append_durable_jsonl(checkpoint_path, {
                            "event": "phase_checkpoint", "timestamp": time.time(),
                            "phase": p_name, "workload_ue": wl, "split_str": split_str,
                            "elapsed_s": elapsed,
                            "completed_attempts": len([r for r in phase_records if not r.is_warmup]),
                        })
                        next_checkpoint += 30.0
                    if resource_task and resource_task.done():
                        stop_event.set()
                        break
                    if any(t.done() and (t.cancelled() or t.exception() is not None) for t in tasks):
                        stop_event.set()
                        break
                    done_count = len([r for r in phase_records if not r.is_warmup])
                    sys.stdout.write(
                        f"\r  [{p_name} Progress: {elapsed:.0f}/{args.phase_duration:.0f}s] In-flight / Completed requests: {done_count}"
                    )
                    sys.stdout.flush()

                # Stop workers and wait for in-flight requests to complete
                stop_event.set()
                generation_end = time.time()
                resource_outcomes = []
                if resource_collector:
                    resource_stop.set()
                    resource_outcomes.extend(await asyncio.gather(resource_task, return_exceptions=True))
                    await asyncio.to_thread(resource_collector.sample, "generation_end")
                    resource_stop = asyncio.Event()
                    resource_task = asyncio.create_task(resource_collector.periodic(resource_stop))
                counter_stop.set()
                await counter_task
                await asyncio.to_thread(counter_collector.sample, "generation_end")
                counter_stop = asyncio.Event()
                counter_task = asyncio.create_task(counter_collector.periodic(counter_stop))
                if watchdog_task:
                    watchdog_task.cancel()
                print("")
                worker_outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                if telemetry_session is not None:
                    await asyncio.sleep(0.25)
                p_end = time.time()
                network_probe_stop.set()
                if network_probe_task:
                    await asyncio.gather(network_probe_task, return_exceptions=True)
                counter_stop.set()
                await counter_task
                await asyncio.to_thread(counter_collector.sample, "phase_drained")
                resource_gate = None
                if resource_collector:
                    resource_stop.set()
                    resource_outcomes.extend(await asyncio.gather(resource_task, return_exceptions=True))
                    await asyncio.to_thread(resource_collector.sample, "phase_drained")
                    resource_gate = resource_collector.gate()
                    for outcome in resource_outcomes:
                        if isinstance(outcome, BaseException):
                            resource_gate["ready"] = False
                            resource_gate["issues"].append("resource collector failed: " + str(outcome))
                    append_durable_jsonl(checkpoint_path, {
                        "event": "resource_gate", "timestamp": time.time(), "phase": p_name,
                        "workload_ue": wl, **resource_gate,
                    })
                if clock_limit is not None:
                    after_path = out_dir / f"{boundary_prefix}_after.json"
                    after_gate = await asyncio.to_thread(
                        collect_optional_network_gate, after_path, clock_limit)
                    gate = phase_gate(before_gate, after_gate, counter_collector.issues)
                    append_durable_jsonl(checkpoint_path, {
                        "event": "network_gate", "timestamp": time.time(), "phase": p_name,
                        "workload_ue": wl, "before": str(before_path), "after": str(after_path),
                        **gate,
                    })
                with jsonl_requests_path.open("a", encoding="utf-8") as trace:
                    os.fsync(trace.fileno())
                append_durable_jsonl(checkpoint_path, {
                    "event": "phase_drained", "timestamp": p_end, "phase": p_name,
                    "workload_ue": wl, "generation_start_time": p_start,
                    "generation_end_time": generation_end, "drain_end_time": p_end,
                })

            # Stop Telemetry Sampler
            sampler.stop()
            await asyncio.gather(sampler_task, return_exceptions=True)
            for outcome in worker_outcomes:
                if isinstance(outcome, BaseException):
                    raise RuntimeError("UE worker failed; partial request JSONL retained") from outcome
            check_phase_coverage(resource_gate, gate if clock_limit is not None else None)
            telemetry_summary = sampler.summarize()

            # Capture post-phase Prometheus state and compute deltas
            softirq_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_cpu_seconds_total{mode="softirq", node=~"gnb-2|gnb-3|core-5g"})',
            )
            net_tx_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_transmit_bytes_total{node=~"gnb-2|gnb-3|core-5g", device!="lo"})',
            )
            net_rx_after = await loop.run_in_executor(
                None,
                query_prometheus_vector,
                args.prom_url,
                'sum by (node) (node_network_receive_bytes_total{node=~"gnb-2|gnb-3|core-5g", device!="lo"})',
            )

            # Hardware & Backhaul Delta Calculations
            g2_sirq = max(0.0, softirq_after.get("gnb-2", 0.0) - softirq_before.get("gnb-2", 0.0))
            g3_sirq = max(0.0, softirq_after.get("gnb-3", 0.0) - softirq_before.get("gnb-3", 0.0))
            core_sirq = max(0.0, softirq_after.get("core-5g", 0.0) - softirq_before.get("core-5g", 0.0))

            g2_tx_mb = max(0.0, (net_tx_after.get("gnb-2", 0.0) - net_tx_before.get("gnb-2", 0.0)) / (1024 * 1024))
            g2_rx_mb = max(0.0, (net_rx_after.get("gnb-2", 0.0) - net_rx_before.get("gnb-2", 0.0)) / (1024 * 1024))
            g3_tx_mb = max(0.0, (net_tx_after.get("gnb-3", 0.0) - net_tx_before.get("gnb-3", 0.0)) / (1024 * 1024))
            g3_rx_mb = max(0.0, (net_rx_after.get("gnb-3", 0.0) - net_rx_before.get("gnb-3", 0.0)) / (1024 * 1024))
            core_tx_mb = max(0.0, (net_tx_after.get("core-5g", 0.0) - net_tx_before.get("core-5g", 0.0)) / (1024 * 1024))
            core_rx_mb = max(0.0, (net_rx_after.get("core-5g", 0.0) - net_rx_before.get("core-5g", 0.0)) / (1024 * 1024))
            total_backhaul_mb = round(g2_tx_mb + g3_tx_mb, 2)

            hardware_deltas = {
                "gnb2_softirq_delta_s": round(g2_sirq, 2),
                "gnb3_softirq_delta_s": round(g3_sirq, 2),
                "core5g_softirq_delta_s": round(core_sirq, 2),
                "gnb2_net_tx_mb": round(g2_tx_mb, 2),
                "gnb2_net_rx_mb": round(g2_rx_mb, 2),
                "gnb3_net_tx_mb": round(g3_tx_mb, 2),
                "gnb3_net_rx_mb": round(g3_rx_mb, 2),
                "core5g_net_tx_mb": round(core_tx_mb, 2),
                "core5g_net_rx_mb": round(core_rx_mb, 2),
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
                measurement_start_time=p_start,
                measurement_end_time=p_end,
            )

            print_phase_telemetry(phase_stats)

            all_phase_summaries.append(phase_stats)
            all_raw_records.extend(phase_records)

            # Incremental CSV write
            save_summary_csv(csv_summary_path, [phase_stats], append=True)
            append_durable_jsonl(checkpoint_path, {"event": "phase_completed", "timestamp": time.time(), **phase_stats})


            has_next_phase = (
                w_idx < len(workloads) - 1
                or (not scheduled_phases and p_info != phases_to_run[-1])
            )
            if args.cooldown > 0 and has_next_phase:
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
        default=180.0,
        help="Maximum time in seconds to actively poll and wait for target vLLM endpoints to become Ready (default: 180.0)",
    )
    parser.add_argument(
        "--ramp-up-wait",
        type=float,
        default=90.0,
        help="Rest / stabilization wait time in seconds between UE workloads during ramp-up (default: 90.0)",
    )

    parser.add_argument(
        "--phase-schedule",
        help="Exact ordered phases as comma-separated total:gnb2:gnb3 UE counts",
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
        "--network-sources",
        help="JSON array of explicitly scoped read-only network counter sources",
    )
    parser.add_argument(
        "--resource-coverage", action="store_true",
        help="Require phase-wide serving-node and generator resource evidence",
    )
    parser.add_argument(
        "--resource-kubectl-host",
        help="SSH destination where the read-only pod inventory kubectl runs (for example member@core)",
    )
    parser.add_argument(
        "--resource-inventory-file",
        help="Workstation-published pod inventory JSON on this host",
    )
    parser.add_argument(
        "--resource-inventory-id",
        help="Expected unique workstation pod inventory identity",
    )
    parser.add_argument(
        "--max-clock-bound-ms", type=float,
        help="Collect optional phase-boundary host/route inventory and clock evidence with this pairwise limit",
    )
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
        help="Start and clean up campaign-owned UEs (root worker required)",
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
        help="Rejected: incomplete TUN mapping always aborts; use --no-auto-detect-tuns only for labeled LAN diagnostics",
    )
    parser.add_argument(
        "--ue-telemetry-url",
        default=os.getenv("UE_TELEMETRY_URL", ""),
        help="UE Collector /observations URL for async E2E TTFT reporting (default: disabled)",
    )
    parser.add_argument(
        "--ue-telemetry-token",
        default=os.getenv("UE_TELEMETRY_TOKEN", ""),
        help="Bearer token for UE Collector /observations (default: UE_TELEMETRY_TOKEN env)",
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


async def run_with_owned_ues(args: argparse.Namespace) -> None:
    if not args.auto_switch_ues or args.dry_run:
        await run_benchmark_suite(args)
        return
    if not args.auto_detect_tuns:
        raise ValueError("Owned UEs require TUN detection")
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent.parent / out_dir
    if args.run_name:
        out_dir /= args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    lifecycle = OwnedUELifecycle(out_dir / ("owned_ues_" + uuid.uuid4().hex))
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await run_benchmark_suite(args, lifecycle)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        lifecycle.close()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_with_owned_ues(args))
    except KeyboardInterrupt:
        logger.warning("\n[INTERRUPTED] Benchmark run stopped by user.")
        raise SystemExit(130)
    except Exception:
        logger.exception("Benchmark failed; retained request/checkpoint artifacts must be marked invalid")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
