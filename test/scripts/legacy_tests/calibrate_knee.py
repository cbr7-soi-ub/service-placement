#!/usr/bin/env python3
"""UE Knee Calibration Script for 5G MEC Head-to-Head Evaluation.

Evaluates the 'Almost Overloaded' 50:50 Knee across UE workloads N in [12, 14, 16, 20]:
- 50:50 Split: N/2 concurrent UEs hitting gnb-2, N/2 hitting gnb-3
- Cluster Capacity: 2 pods * 6 max-num-seqs = 12 concurrent execution slots
- Measures client-side streaming SSE: RTT (P50, P90, P99), TTFT (P50, P90), Throughput, SLO Violations (>3000ms)
- Concurrently scrapes server-side metrics: vLLM waiting queue length & DCGM GPU utilization.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.parse

try:
    import aiohttp
    import numpy as np
except ImportError:
    sys.stderr.write(
        "[ERROR] Required packages 'aiohttp' and 'numpy' are missing.\n"
        "Run with the repository virtualenv: .venv/bin/python test/calibrate_knee.py\n"
    )
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CalibrateKnee")

DEFAULT_WORKLOADS = [12, 14, 16, 20]
DEFAULT_DURATION = 35.0  # seconds per workload
DEFAULT_COOLDOWN = 8.0   # seconds between workloads
SLO_THRESHOLD_MS = 3000.0

DEFAULT_GNB2_URL = "http://10.34.211.196:30090/v1/chat/completions"
DEFAULT_GNB3_URL = "http://10.34.210.3:30090/v1/chat/completions"
DEFAULT_GNB2_METRICS = "http://10.34.211.196:30090/metrics"
DEFAULT_GNB3_METRICS = "http://10.34.210.3:30090/metrics"
DEFAULT_PROMETHEUS_URL = "http://10.34.211.140:30990"
DEFAULT_MODEL = "Qwen/Qwen3-4B-AWQ"

STANDARD_PROMPT = (
    "CRITICAL 5G MEC INCIDENT TELEMETRY REPORT:\n"
    "- Node edge-02 (Site gnb-2): Thermal throttling at 88C; GPU temperature is critical. "
    "vLLM token generation latency degraded; active PDU sessions: 45 connected UEs.\n"
    "- Node edge-03 (Site gnb-3): Available headroom - CPU 35% utilized, GPU VRAM 48% utilized, "
    "active PDU sessions: 15 UEs.\n"
    "OPERATIONAL DIRECTIVE:\n"
    "Provide an immediate, actionable 3-step mitigation plan for proactive UE handover, "
    "LMCache KV-cache transfer, and GPU workload rebalancing across edge cells."
)


def parse_vllm_metrics_text(text: str) -> Dict[str, float]:
    """Extract key vLLM gauges from Prometheus formatted text."""
    metrics: Dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_full = parts[0]
        val_str = parts[1]
        try:
            val = float(val_str)
        except ValueError:
            continue
        metric_base = metric_full.split("{")[0]
        # Keep base name and specific reason metrics if available
        if metric_base == "vllm:num_requests_waiting" and "reason=" not in metric_full:
            metrics["num_requests_waiting"] = val
        elif metric_base == "vllm:num_requests_running":
            metrics["num_requests_running"] = val
        elif metric_base == "vllm:gpu_cache_usage_factor":
            metrics["gpu_cache_usage_factor"] = val
    return metrics


async def scrape_vllm_node_metrics(session: aiohttp.ClientSession, metrics_url: str) -> Dict[str, float]:
    """Scrape instant vLLM metrics from a pod."""
    try:
        timeout = aiohttp.ClientTimeout(total=2.0)
        async with session.get(metrics_url, timeout=timeout) as resp:
            if resp.status == 200:
                text = await resp.text()
                return parse_vllm_metrics_text(text)
    except Exception as exc:
        logger.debug("Failed to scrape vLLM metrics from %s: %s", metrics_url, exc)
    return {}


async def scrape_prometheus_gpu_util(session: aiohttp.ClientSession, prom_url: str) -> Dict[str, float]:
    """Scrape current DCGM GPU utilization for gnb-2 and gnb-3."""
    gpu_utils: Dict[str, float] = {"gnb-2": 0.0, "gnb-3": 0.0}
    try:
        query_url = f"{prom_url}/api/v1/query"
        params = {"query": 'DCGM_FI_DEV_GPU_UTIL{node=~"gnb-2|gnb-3"}'}
        timeout = aiohttp.ClientTimeout(total=2.0)
        async with session.get(query_url, params=params, timeout=timeout) as resp:
            if resp.status == 200:
                data = await resp.json()
                results = data.get("data", {}).get("result", [])
                for item in results:
                    node = item.get("metric", {}).get("node")
                    val_str = item.get("value", [0, "0"])[1]
                    try:
                        val = float(val_str)
                        if node in gpu_utils:
                            gpu_utils[node] = val
                    except (ValueError, TypeError):
                        pass
    except Exception as exc:
        logger.debug("Failed to query Prometheus GPU util: %s", exc)
    return gpu_utils


class TelemetryCollector:
    """Periodically samples vLLM waiting queue length and GPU utilization."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        gnb2_metrics_url: str,
        gnb3_metrics_url: str,
        prom_url: str,
        sample_interval: float = 1.0,
    ):
        self.session = session
        self.gnb2_metrics_url = gnb2_metrics_url
        self.gnb3_metrics_url = gnb3_metrics_url
        self.prom_url = prom_url
        self.sample_interval = sample_interval
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self.samples: List[Dict[str, Any]] = []

    def start(self):
        self._stop_event.clear()
        self.samples.clear()
        self._task = asyncio.create_task(self._collector_loop())

    async def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        return self._summarize()

    async def _collector_loop(self):
        while not self._stop_event.is_set():
            t_now = time.time()
            m2_task = scrape_vllm_node_metrics(self.session, self.gnb2_metrics_url)
            m3_task = scrape_vllm_node_metrics(self.session, self.gnb3_metrics_url)
            gpu_task = scrape_prometheus_gpu_util(self.session, self.prom_url)

            m2, m3, gpu = await asyncio.gather(m2_task, m3_task, gpu_task, return_exceptions=True)

            sample = {
                "timestamp": t_now,
                "gnb2_waiting": m2.get("num_requests_waiting", 0.0) if isinstance(m2, dict) else 0.0,
                "gnb2_running": m2.get("num_requests_running", 0.0) if isinstance(m2, dict) else 0.0,
                "gnb3_waiting": m3.get("num_requests_waiting", 0.0) if isinstance(m3, dict) else 0.0,
                "gnb3_running": m3.get("num_requests_running", 0.0) if isinstance(m3, dict) else 0.0,
                "gnb2_gpu_util": gpu.get("gnb-2", 0.0) if isinstance(gpu, dict) else 0.0,
                "gnb3_gpu_util": gpu.get("gnb-3", 0.0) if isinstance(gpu, dict) else 0.0,
            }
            self.samples.append(sample)

            try:
                await asyncio.sleep(self.sample_interval)
            except asyncio.CancelledError:
                break

    def _summarize(self) -> Dict[str, Any]:
        if not self.samples:
            return {
                "gnb2_waiting_mean": 0.0,
                "gnb2_waiting_max": 0.0,
                "gnb3_waiting_mean": 0.0,
                "gnb3_waiting_max": 0.0,
                "cluster_waiting_mean": 0.0,
                "cluster_waiting_max": 0.0,
                "gnb2_gpu_util_mean": 0.0,
                "gnb2_gpu_util_max": 0.0,
                "gnb3_gpu_util_mean": 0.0,
                "gnb3_gpu_util_max": 0.0,
                "sample_count": 0,
            }

        q2 = [s["gnb2_waiting"] for s in self.samples]
        q3 = [s["gnb3_waiting"] for s in self.samples]
        q_tot = [s["gnb2_waiting"] + s["gnb3_waiting"] for s in self.samples]
        gpu2 = [s["gnb2_gpu_util"] for s in self.samples]
        gpu3 = [s["gnb3_gpu_util"] for s in self.samples]

        return {
            "gnb2_waiting_mean": round(float(np.mean(q2)), 2),
            "gnb2_waiting_max": round(float(np.max(q2)), 2),
            "gnb3_waiting_mean": round(float(np.mean(q3)), 2),
            "gnb3_waiting_max": round(float(np.max(q3)), 2),
            "cluster_waiting_mean": round(float(np.mean(q_tot)), 2),
            "cluster_waiting_max": round(float(np.max(q_tot)), 2),
            "gnb2_gpu_util_mean": round(float(np.mean(gpu2)), 1),
            "gnb2_gpu_util_max": round(float(np.max(gpu2)), 1),
            "gnb3_gpu_util_mean": round(float(np.mean(gpu3)), 1),
            "gnb3_gpu_util_max": round(float(np.max(gpu3)), 1),
            "sample_count": len(self.samples),
        }


class RequestRecord:
    __slots__ = (
        "worker_id",
        "target_node",
        "rtt_ms",
        "ttft_ms",
        "tokens",
        "slo_violated",
        "http_status",
        "error",
    )

    def __init__(
        self,
        worker_id: int,
        target_node: str,
        rtt_ms: float,
        ttft_ms: float,
        tokens: int,
        slo_violated: bool,
        http_status: int,
        error: str = "",
    ):
        self.worker_id = worker_id
        self.target_node = target_node
        self.rtt_ms = rtt_ms
        self.ttft_ms = ttft_ms
        self.tokens = tokens
        self.slo_violated = slo_violated
        self.http_status = http_status
        self.error = error


async def execute_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    payload: Dict[str, Any],
    worker_id: int,
    target_node: str,
    slo_threshold_ms: float = 3000.0,
    timeout_sec: float = 60.0,
) -> RequestRecord:
    """Executes a single SSE streaming completion request and measures exact RTT and TTFT."""
    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    tokens_produced = 0
    http_status = 0
    error_msg = ""

    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    try:
        async with session.post(url, json=payload, timeout=timeout) as resp:
            http_status = resp.status
            if http_status == 200:
                async for line_bytes in resp.content:
                    line = line_bytes.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    now_perf = time.perf_counter()
                    if t_first_token is None:
                        t_first_token = now_perf
                    try:
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            if delta.get("content"):
                                tokens_produced += 1
                            if choices[0].get("finish_reason") in ("stop", "length"):
                                break
                    except Exception:
                        pass
            else:
                err_text = await resp.text()
                error_msg = f"HTTP {http_status}: {err_text[:120]}"
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)[:100]}"

    t_end = time.perf_counter()
    rtt_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first_token - t_start) * 1000.0) if t_first_token else rtt_ms
    slo_violated = rtt_ms > slo_threshold_ms

    return RequestRecord(
        worker_id=worker_id,
        target_node=target_node,
        rtt_ms=rtt_ms,
        ttft_ms=ttft_ms,
        tokens=tokens_produced,
        slo_violated=slo_violated,
        http_status=http_status,
        error=error_msg,
    )


async def ue_worker(
    worker_id: int,
    session: aiohttp.ClientSession,
    url: str,
    target_node: str,
    payload: Dict[str, Any],
    stop_event: asyncio.Event,
    results_list: List[RequestRecord],
    start_jitter_ms: float = 100.0,
    slo_threshold_ms: float = 3000.0,
):
    """Simulates a continuous closed-loop UE making back-to-back streaming completions."""
    # Worker initial start jitter to establish steady stochastic queueing
    if start_jitter_ms > 0:
        jitter_s = random.uniform(0.0, start_jitter_ms / 1000.0)
        try:
            await asyncio.sleep(jitter_s)
        except asyncio.CancelledError:
            return

    while not stop_event.is_set():
        rec = await execute_streaming_request(
            session=session,
            url=url,
            payload=payload,
            worker_id=worker_id,
            target_node=target_node,
            slo_threshold_ms=slo_threshold_ms,
        )
        results_list.append(rec)

        # Brief yield / micro-sleep between consecutive requests
        try:
            await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            break


async def perform_warmup(
    session: aiohttp.ClientSession,
    gnb2_url: str,
    gnb3_url: str,
    model: str,
):
    """Executes pre-calibration warmup requests to both nodes to ensure warm CUDA execution."""
    logger.info("--> Executing warm-up requests on gnb-2 and gnb-3...")
    warmup_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Warmup request. State system operational."}],
        "max_tokens": 16,
        "stream": True,
    }

    t2 = execute_streaming_request(session, gnb2_url, warmup_payload, -1, "gnb-2")
    t3 = execute_streaming_request(session, gnb3_url, warmup_payload, -2, "gnb-3")
    r2, r3 = await asyncio.gather(t2, t3)

    logger.info(
        "    Warmup complete: gnb-2 (status=%d, rtt=%.1fms, tokens=%d) | gnb-3 (status=%d, rtt=%.1fms, tokens=%d)",
        r2.http_status, r2.rtt_ms, r2.tokens,
        r3.http_status, r3.rtt_ms, r3.tokens,
    )
    if r2.http_status != 200 or r3.http_status != 200:
        logger.warning("One or more pods failed warmup! Please verify pod status.")


async def run_calibration_for_workload(
    workload_n: int,
    duration: float,
    session: aiohttp.ClientSession,
    gnb2_url: str,
    gnb3_url: str,
    collector: TelemetryCollector,
    payload: Dict[str, Any],
    slo_threshold_ms: float = 3000.0,
) -> Dict[str, Any]:
    """Runs a single workload calibration for workload_n UEs with 50:50 distribution."""
    gnb2_ues = workload_n // 2
    gnb3_ues = workload_n - gnb2_ues

    logger.info(
        "=== Starting Workload N=%d UEs (50:50 split: %d on gnb-2, %d on gnb-3) for %.1fs ===",
        workload_n, gnb2_ues, gnb3_ues, duration,
    )

    records: List[RequestRecord] = []
    stop_event = asyncio.Event()

    # Start telemetry collector
    collector.start()

    # Spawn UE workers
    workers = []
    # gnb-2 workers
    for i in range(gnb2_ues):
        w = asyncio.create_task(
            ue_worker(
                worker_id=i,
                session=session,
                url=gnb2_url,
                target_node="gnb-2",
                payload=payload,
                stop_event=stop_event,
                results_list=records,
                slo_threshold_ms=slo_threshold_ms,
            )
        )
        workers.append(w)

    # gnb-3 workers
    for j in range(gnb3_ues):
        w = asyncio.create_task(
            ue_worker(
                worker_id=gnb2_ues + j,
                session=session,
                url=gnb3_url,
                target_node="gnb-3",
                payload=payload,
                stop_event=stop_event,
                results_list=records,
                slo_threshold_ms=slo_threshold_ms,
            )
        )
        workers.append(w)

    # Active run timer with live logging
    t_start = time.time()
    while time.time() - t_start < duration:
        await asyncio.sleep(2.0)
        elapsed = time.time() - t_start
        done_cnt = len(records)
        latest_rtts = [r.rtt_ms for r in records[-10:]] if records else []
        avg_rtt = np.mean(latest_rtts) if latest_rtts else 0.0
        sys.stdout.write(
            f"\r    [{elapsed:4.1f}s / {duration:4.1f}s] Completed: {done_cnt:4d} reqs | Recent avg RTT: {avg_rtt:6.1f}ms"
        )
        sys.stdout.flush()

    stop_event.set()
    sys.stdout.write("\n")
    logger.info("    Stopping workers and draining active requests...")
    await asyncio.gather(*workers, return_exceptions=True)
    t_end = time.time()
    total_elapsed = t_end - t_start

    # Stop telemetry collector and get summary
    telemetry_summary = await collector.stop()

    # Calculate statistics
    valid_records = [r for r in records if r.http_status == 200]
    error_records = [r for r in records if r.http_status != 200]
    total_completed = len(valid_records)

    throughput = total_completed / total_elapsed if total_elapsed > 0 else 0.0

    all_rtts = [r.rtt_ms for r in valid_records]
    all_ttfts = [r.ttft_ms for r in valid_records]
    slo_viol_cnt = sum(1 for r in valid_records if r.slo_violated)
    slo_viol_rate = (slo_viol_cnt / total_completed * 100.0) if total_completed > 0 else 0.0

    rtt_p50 = float(np.percentile(all_rtts, 50)) if all_rtts else 0.0
    rtt_p90 = float(np.percentile(all_rtts, 90)) if all_rtts else 0.0
    rtt_p99 = float(np.percentile(all_rtts, 99)) if all_rtts else 0.0
    rtt_mean = float(np.mean(all_rtts)) if all_rtts else 0.0

    ttft_p50 = float(np.percentile(all_ttfts, 50)) if all_ttfts else 0.0
    ttft_p90 = float(np.percentile(all_ttfts, 90)) if all_ttfts else 0.0
    ttft_mean = float(np.mean(all_ttfts)) if all_ttfts else 0.0

    # Per-node metrics
    gnb2_records = [r for r in valid_records if r.target_node == "gnb-2"]
    gnb3_records = [r for r in valid_records if r.target_node == "gnb-3"]

    gnb2_rtts = [r.rtt_ms for r in gnb2_records]
    gnb3_rtts = [r.rtt_ms for r in gnb3_records]

    gnb2_p90 = float(np.percentile(gnb2_rtts, 90)) if gnb2_rtts else 0.0
    gnb3_p90 = float(np.percentile(gnb3_rtts, 90)) if gnb3_rtts else 0.0

    result = {
        "workload_total_ue": workload_n,
        "split_ratio": "50:50",
        "gnb2_ue": gnb2_ues,
        "gnb3_ue": gnb3_ues,
        "duration_seconds": round(total_elapsed, 2),
        "requests_completed": total_completed,
        "requests_failed": len(error_records),
        "throughput_req_per_sec": round(throughput, 2),
        "slo_threshold_ms": slo_threshold_ms,
        "slo_violations": slo_viol_cnt,
        "slo_violation_rate_pct": round(slo_viol_rate, 2),
        "rtt_ms": {
            "p50": round(rtt_p50, 1),
            "p90": round(rtt_p90, 1),
            "p99": round(rtt_p99, 1),
            "mean": round(rtt_mean, 1),
            "min": round(float(np.min(all_rtts)), 1) if all_rtts else 0.0,
            "max": round(float(np.max(all_rtts)), 1) if all_rtts else 0.0,
        },
        "ttft_ms": {
            "p50": round(ttft_p50, 1),
            "p90": round(ttft_p90, 1),
            "mean": round(ttft_mean, 1),
        },
        "per_node": {
            "gnb2": {
                "ue_count": gnb2_ues,
                "completed": len(gnb2_records),
                "rtt_p50": round(float(np.percentile(gnb2_rtts, 50)), 1) if gnb2_rtts else 0.0,
                "rtt_p90": round(gnb2_p90, 1),
                "waiting_queue_mean": telemetry_summary["gnb2_waiting_mean"],
                "waiting_queue_max": telemetry_summary["gnb2_waiting_max"],
                "gpu_util_mean": telemetry_summary["gnb2_gpu_util_mean"],
                "gpu_util_max": telemetry_summary["gnb2_gpu_util_max"],
            },
            "gnb3": {
                "ue_count": gnb3_ues,
                "completed": len(gnb3_records),
                "rtt_p50": round(float(np.percentile(gnb3_rtts, 50)), 1) if gnb3_rtts else 0.0,
                "rtt_p90": round(gnb3_p90, 1),
                "waiting_queue_mean": telemetry_summary["gnb3_waiting_mean"],
                "waiting_queue_max": telemetry_summary["gnb3_waiting_max"],
                "gpu_util_mean": telemetry_summary["gnb3_gpu_util_mean"],
                "gpu_util_max": telemetry_summary["gnb3_gpu_util_max"],
            },
        },
        "telemetry": telemetry_summary,
    }

    logger.info(
        "    [N=%d Summary] RTT P50: %6.1fms | P90: %6.1fms | P99: %6.1fms | TTFT P90: %5.1fms | Throughput: %4.2f req/s | SLO Viol: %5.1f%% | Queue Mean: (gnb2=%.2f, gnb3=%.2f) | GPU: (gnb2=%.1f%%, gnb3=%.1f%%)",
        workload_n, rtt_p50, rtt_p90, rtt_p99, ttft_p90, throughput, slo_viol_rate,
        telemetry_summary["gnb2_waiting_mean"], telemetry_summary["gnb3_waiting_mean"],
        telemetry_summary["gnb2_gpu_util_mean"], telemetry_summary["gnb3_gpu_util_mean"],
    )

    return result


async def main_async():
    parser = argparse.ArgumentParser(description="UE Knee Calibration (12, 14, 16, 20 UEs) at 50:50 ratio")
    parser.add_argument("--workloads", nargs="+", type=int, default=DEFAULT_WORKLOADS, help="List of UE counts (default: 12 14 16 20)")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="Duration in seconds per workload (default: 35.0)")
    parser.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN, help="Cooldown in seconds between workloads (default: 8.0)")
    parser.add_argument("--slo-ms", type=float, default=SLO_THRESHOLD_MS, help="SLO threshold in ms (default: 3000.0)")
    parser.add_argument("--gnb2-url", default=DEFAULT_GNB2_URL, help="gnb-2 completions endpoint")
    parser.add_argument("--gnb3-url", default=DEFAULT_GNB3_URL, help="gnb-3 completions endpoint")
    parser.add_argument("--gnb2-metrics", default=DEFAULT_GNB2_METRICS, help="gnb-2 vLLM metrics endpoint")
    parser.add_argument("--gnb3-metrics", default=DEFAULT_GNB3_METRICS, help="gnb-3 vLLM metrics endpoint")
    parser.add_argument("--prometheus-url", default=DEFAULT_PROMETHEUS_URL, help="Prometheus base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens per response")
    parser.add_argument("--min-tokens", type=int, default=120, help="Min tokens per response")
    parser.add_argument("--output", default="test/results/calibration_knee_results.json", help="Output JSON path")

    args = parser.parse_args()

    # Resolve repo root relative paths
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    if not os.path.isabs(args.output):
        output_path = repo_root / args.output
    else:
        output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("5G MEC UE KNEE CALIBRATION SWEEP")
    print("=" * 80)
    print(f"Workloads to test : {args.workloads}")
    print(f"Split ratio       : 50:50 (N/2 on gnb-2, N/2 on gnb-3)")
    print(f"Duration per run  : {args.duration} s")
    print(f"Cooldown between  : {args.cooldown} s")
    print(f"SLO Target        : {args.slo_ms} ms")
    print(f"Model             : {args.model} (max_tokens={args.max_tokens}, min_tokens={args.min_tokens})")
    print(f"Endpoints         : gnb-2 -> {args.gnb2_url}")
    print(f"                    gnb-3 -> {args.gnb3_url}")
    print(f"Prometheus        : {args.prometheus_url}")
    print(f"Output File       : {output_path}")
    print("=" * 80)

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": "You are a real-time 5G MEC edge intelligence controller supervising multi-access edge computing nodes.",
            },
            {"role": "user", "content": STANDARD_PROMPT},
        ],
        "max_tokens": args.max_tokens,
        "min_tokens": args.min_tokens,
        "temperature": 0.7,
        "stream": True,
    }

    results: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "cluster_nodes": ["gnb-2", "gnb-3"],
            "max_num_seqs_per_pod": 6,
            "cluster_total_capacity_seqs": 12,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "min_tokens": args.min_tokens,
            "duration_per_workload_sec": args.duration,
            "slo_threshold_ms": args.slo_ms,
        },
        "workload_runs": [],
    }

    conn = aiohttp.TCPConnector(limit=100)
    async with aiohttp.ClientSession(connector=conn) as session:
        # Pre-calibration warmup
        await perform_warmup(session, args.gnb2_url, args.gnb3_url, args.model)
        await asyncio.sleep(3.0)

        collector = TelemetryCollector(
            session=session,
            gnb2_metrics_url=args.gnb2_metrics,
            gnb3_metrics_url=args.gnb3_metrics,
            prom_url=args.prometheus_url,
            sample_interval=1.0,
        )

        for idx, n in enumerate(args.workloads):
            workload_res = await run_calibration_for_workload(
                workload_n=n,
                duration=args.duration,
                session=session,
                gnb2_url=args.gnb2_url,
                gnb3_url=args.gnb3_url,
                collector=collector,
                payload=payload,
                slo_threshold_ms=args.slo_ms,
            )
            results["workload_runs"].append(workload_res)

            if idx < len(args.workloads) - 1 and args.cooldown > 0:
                logger.info("--> Cooling down for %.1fs before next workload...", args.cooldown)
                await asyncio.sleep(args.cooldown)

    # Save results to JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Results successfully saved to %s", output_path)

    # Print Comparative Table
    print("\n" + "=" * 105)
    print("CALIBRATION SUMMARY: UE KNEE IDENTIFICATION (50:50 RATIO)")
    print("=" * 105)
    header = (
        f"{'UEs':<5} | {'RTT P50':<9} | {'RTT P90':<9} | {'RTT P99':<9} | {'TTFT P90':<9} | "
        f"{'Req/s':<7} | {'SLO Viol%':<10} | {'Q_wait(g2/g3)':<15} | {'GPU%(g2/g3)':<12} | {'Knee Status':<12}"
    )
    print(header)
    print("-" * 105)

    recommended_n = None
    min_dist_to_target = float("inf")
    target_p90 = 0.85 * args.slo_ms  # 2550 ms (85% of 3000ms)

    for run in results["workload_runs"]:
        n = run["workload_total_ue"]
        p50 = run["rtt_ms"]["p50"]
        p90 = run["rtt_ms"]["p90"]
        p99 = run["rtt_ms"]["p99"]
        ttft_p90 = run["ttft_ms"]["p90"]
        rps = run["throughput_req_per_sec"]
        viol = run["slo_violation_rate_pct"]
        q2 = run["per_node"]["gnb2"]["waiting_queue_mean"]
        q3 = run["per_node"]["gnb3"]["waiting_queue_mean"]
        gpu2 = run["per_node"]["gnb2"]["gpu_util_mean"]
        gpu3 = run["per_node"]["gnb3"]["gpu_util_mean"]

        # Knee classification
        if p90 < 2200 and viol < 1.0 and (q2 + q3) < 0.2:
            status = "Linear Zone"
        elif 2200 <= p90 <= 2800 or (0.0 < viol <= 10.0 and (q2 + q3) > 0.1):
            status = "Target Knee"
        else:
            status = "Overloaded"

        dist = abs(p90 - target_p90)
        if dist < min_dist_to_target:
            min_dist_to_target = dist
            recommended_n = n

        q_str = f"{q2:.2f} / {q3:.2f}"
        gpu_str = f"{gpu2:.1f}% / {gpu3:.1f}%"

        print(
            f"{n:<5} | {p50:<7.1f}ms | {p90:<7.1f}ms | {p99:<7.1f}ms | {ttft_p90:<7.1f}ms | "
            f"{rps:<7.2f} | {viol:<8.1f}% | {q_str:<15} | {gpu_str:<12} | {status:<12}"
        )

    print("=" * 105)
    print(f"Target P90 Range: 2,400 ms - 2,700 ms (80% - 90% of {args.slo_ms:.0f} ms SLO)")
    print(f"Recommended Calibrated Workload: N = {recommended_n} UEs")
    print("=" * 105)


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
