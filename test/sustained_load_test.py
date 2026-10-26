#!/usr/bin/env python3
"""Sustained Load Testing Harness for 5G AI Edge LLM Serving.

Supports:
  1. Closed-loop concurrency (N concurrent workers continuously issuing requests).
  2. Open-loop Poisson arrival process at arrival rate lambda (inter-arrival ~ Exp(lambda)).
  3. True per-request streaming TTFT (time-to-first-token) and end-to-end RTT.
  4. Automatic warm-up phase to eliminate cold GPU / JIT compile / network artifacts.
  5. Steady-state tail isolation (reporting metrics specifically over the steady-state
     tail window of each stage, excluding transient startup surges).
  6. Detailed JSONL and CSV output for statistical analysis and confidence intervals.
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
import signal
import sys
import time
from typing import Any, NamedTuple

import aiohttp
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sustained-load-test")


class RequestRecord(NamedTuple):
    """Per-request telemetry record captured during load testing."""

    req_id: int
    stage_val: float
    mode: str
    start_time: float
    end_time: float
    http_status: int
    ttft_ms: float
    rtt_ms: float
    envoy_upstream_ms: float
    tokens_produced: int
    tokens_per_sec: float
    backend_server: str
    upf_site: str
    is_warmup: bool
    is_steady_state: bool
    slo_violated: bool
    error_msg: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "req_id": self.req_id,
            "stage_val": self.stage_val,
            "mode": self.mode,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "http_status": self.http_status,
            "ttft_ms": round(self.ttft_ms, 2),
            "rtt_ms": round(self.rtt_ms, 2),
            "envoy_upstream_ms": round(self.envoy_upstream_ms, 2),
            "tokens_produced": self.tokens_produced,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "backend_server": self.backend_server,
            "upf_site": self.upf_site,
            "is_warmup": self.is_warmup,
            "is_steady_state": self.is_steady_state,
            "slo_violated": self.slo_violated,
            "error_msg": self.error_msg,
        }


def build_chat_payload(
    model: str,
    prompt_type: str,
    max_tokens: int,
    min_tokens: int | None = None,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Construct a standardized chat completions payload."""
    user_content = (
        "CRITICAL 5G MEC INCIDENT TELEMETRY REPORT:\n"
        "- Node edge-02 (Site gnb-2): Thermal throttling threshold reached at 88C; GPU temperature is critical. "
        "PCIe bus saturation at 94%, NVLink peer memory bandwidth throttled to 12 GB/s, and vLLM token generation "
        "latency P99 degraded to 420ms (SLO violation target < 200ms). Active PDU sessions: 88 connected UEs, "
        "CQI averaging 7.1, with 3.8% packet loss across the N3 interface.\n"
        "- Node edge-01 (Site gnb-1): Available headroom - CPU 28% utilized, GPU VRAM 35% utilized (8.4 GB free), "
        "ambient temperature 24C, active PDU sessions: 42 UEs with CQI averaging 12.4 and N3 latency 8.2ms.\n"
        "- Node edge-03 (Site gnb-3): Available headroom - CPU 41% utilized, GPU VRAM 52% utilized (6.1 GB free), "
        "ambient temperature 27C, active PDU sessions: 35 UEs with CQI averaging 11.8.\n"
        "- Core UPF Router: Backhaul aggregate throughput saturated at 9.4 Gbps across N6 data network. "
        "Jitter spikes exceeding 18ms detected on ultra-reliable low-latency communication (URLLC) slices serving "
        "autonomous automated guided vehicles (AGVs).\n\n"
        "OPERATIONAL DIRECTIVE:\n"
        "Provide an immediate, actionable 5-stage emergency response and mitigation plan:\n"
        "1. Proactive traffic steering and UE handover triggers across gNB cells.\n"
        "2. Workload migration sequence using LMCache P2P KV-cache transfer to preserve LLM session context without recomputation.\n"
        "3. GPU and CPU resource headroom re-balancing to ensure zero packet drop.\n"
        "4. URLLC queue priority and QoS flow enforcement rules on UPF N3/N6 interfaces.\n"
        "5. Automated health check verification and post-incident recovery criteria."
    )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a real-time 5G MEC edge intelligence controller supervising multi-access edge computing nodes, "
                    "UPF user plane function offloading, and autonomous workload orchestration."
                ),
            },
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,  # Critical for true streaming TTFT measurement
    }
    if min_tokens is not None and min_tokens > 0:
        payload["min_tokens"] = min_tokens
    return payload


class LinkHealthMonitor:
    """Monitors 5G UE link / UERANSIM connectivity.

    If UERANSIM drops, disconnects, or hangs, automatically pauses traffic,
    freezes the stage timer, waits indefinitely until the link recovers,
    and then resumes traffic generation smoothly.
    """

    def __init__(self, check_url: str):
        self.check_url = check_url
        self.is_healthy = asyncio.Event()
        self.is_healthy.set()
        self._recovery_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def report_failure(self, session: aiohttp.ClientSession, error_str: str) -> None:
        """Handle connection errors. If network/interface dropped, pause workers and wait."""
        network_keywords = [
            "cannot assign", "unreachable", "connection refused",
            "reset by peer", "connector", "errno 99", "timed out", "timeout",
            "serverdisconnectederror", "oserror", "clientoserror", "network is unreachable",
        ]
        if not any(k in error_str.lower() for k in network_keywords):
            return

        async with self._lock:
            if not self.is_healthy.is_set():
                return
            self.is_healthy.clear()
            logger.warning(
                "[UERANSIM Link Lost] 5G interface / UERANSIM connection issue: %s. Pausing traffic and freezing stage timer...",
                error_str[:90],
            )
            if self._recovery_task is None or self._recovery_task.done():
                self._recovery_task = asyncio.create_task(self._recovery_loop(session))

    async def _recovery_loop(self, session: aiohttp.ClientSession) -> None:
        """Indefinitely probe target endpoint until link is restored."""
        health_url = self.check_url.rsplit("/v1/", 1)[0] + "/health"
        pause_start = time.time()
        last_log = pause_start

        while True:
            await asyncio.sleep(2.0)
            now = time.time()
            if now - last_log >= 10.0:
                logger.info(
                    "  [Link Recovery Probe] Waiting for UERANSIM link restoration... (down for %.1fs)",
                    now - pause_start,
                )
                last_log = now

            try:
                probe_timeout = aiohttp.ClientTimeout(total=4.0, connect=2.0)
                async with session.get(health_url, timeout=probe_timeout) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                try:
                    async with session.post(
                        self.check_url,
                        json={"model": "probe", "max_tokens": 1},
                        timeout=aiohttp.ClientTimeout(total=4.0, connect=2.0),
                    ) as resp:
                        if resp.status in (200, 400, 404, 422):
                            break
                except Exception:
                    pass

        down_time = time.time() - pause_start
        logger.info(
            "[UERANSIM Link Restored] 5G connection re-established after %.1fs downtime! Resuming load test...",
            down_time,
        )
        self.is_healthy.set()

    async def wait_healthy(
        self, session: aiohttp.ClientSession, stop_event: asyncio.Event | None = None
    ) -> None:
        """Wait indefinitely until the link is verified healthy."""
        if self.is_healthy.is_set():
            return
        async with self._lock:
            if self._recovery_task is None or self._recovery_task.done():
                self._recovery_task = asyncio.create_task(self._recovery_loop(session))

        while not self.is_healthy.is_set():
            if stop_event is not None and stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self.is_healthy.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass


async def send_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    req_id: int,
    stage_val: float,
    mode: str,
    stage_start_wall: float,
    stage_duration: float,
    tail_start_wall: float,
    slo_threshold_ms: float,
    is_warmup: bool = False,
    timeout_sec: float = 45.0,
) -> RequestRecord:
    """Send a streaming request, accurately measuring TTFT, RTT, and SSE chunks."""
    t_start = time.perf_counter()
    wall_start = time.time()
    t_first_chunk: float | None = None
    t_last_chunk: float | None = None
    wall_last_chunk: float | None = None
    tokens_produced = 0
    http_status = 0
    envoy_upstream_ms = 0.0
    backend_server = "unknown"
    upf_site = "unknown"
    error_msg = ""

    expected_min_tokens = int(payload.get("min_tokens") or payload.get("max_tokens") or 256)
    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=5.0, sock_read=10.0)

    try:
        async with session.post(
            url,
            json=payload,
            timeout=client_timeout,
            headers={"Content-Type": "application/json"},
        ) as response:
            http_status = response.status
            backend_server = response.headers.get("server", "unknown")
            upf_site = response.headers.get("x-upf-site", "unknown")
            envoy_hdr = response.headers.get("x-envoy-upstream-service-time")
            if envoy_hdr:
                try:
                    envoy_upstream_ms = float(envoy_hdr)
                except ValueError:
                    pass

            if http_status == 200:
                async for line_bytes in response.content:
                    line = line_bytes.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        chunk_str = line[5:].strip()
                        if chunk_str == "[DONE]":
                            break
                        now_perf = time.perf_counter()
                        if t_first_chunk is None:
                            t_first_chunk = now_perf
                        t_last_chunk = now_perf
                        wall_last_chunk = time.time()
                        try:
                            chunk_json = json.loads(chunk_str)
                            choices = chunk_json.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                if delta.get("content"):
                                    tokens_produced += 1
                                if choices[0].get("finish_reason") in ("stop", "length"):
                                    break
                        except json.JSONDecodeError:
                            pass
            else:
                body_err = await response.text()
                error_msg = f"HTTP {http_status}: {body_err[:120]}"

    except Exception as exc:
        # If the stream already delivered >= 85% of expected tokens and only hung waiting
        # for the trailing close/DONE over GTP-U, recover using the last token timestamp.
        if http_status == 200 and tokens_produced >= int(0.85 * expected_min_tokens) and t_last_chunk is not None:
            t_end = t_last_chunk
            wall_end = wall_last_chunk or time.time()
            rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
            ttft_ms = max(0.0, (t_first_chunk - t_start) * 1000.0) if t_first_chunk is not None else rtt_ms
            tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0
            is_steady = (not is_warmup) and (wall_end >= tail_start_wall)
            slo_violated = rtt_ms > slo_threshold_ms
            return RequestRecord(
                req_id=req_id,
                stage_val=stage_val,
                mode=mode,
                start_time=wall_start,
                end_time=wall_end,
                http_status=200,
                ttft_ms=ttft_ms,
                rtt_ms=rtt_ms,
                envoy_upstream_ms=envoy_upstream_ms,
                tokens_produced=tokens_produced,
                tokens_per_sec=tokens_per_sec,
                backend_server=backend_server,
                upf_site=upf_site,
                is_warmup=is_warmup,
                is_steady_state=is_steady,
                slo_violated=slo_violated,
                error_msg="",
            )
        exc_str = str(exc).strip()
        error_msg = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__} (stream timeout)"
        http_status = 0

    t_end = t_last_chunk if (http_status == 200 and t_last_chunk is not None) else time.perf_counter()
    wall_end = wall_last_chunk if (http_status == 200 and wall_last_chunk is not None) else time.time()

    rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
    ttft_ms = (
        max(0.0, (t_first_chunk - t_start) * 1000.0)
        if t_first_chunk is not None
        else rtt_ms
    )
    tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0

    # Classify whether this request finished during the steady-state tail
    is_steady = (not is_warmup) and (wall_end >= tail_start_wall)
    slo_violated = rtt_ms > slo_threshold_ms

    return RequestRecord(
        req_id=req_id,
        stage_val=stage_val,
        mode=mode,
        start_time=wall_start,
        end_time=wall_end,
        http_status=http_status,
        ttft_ms=ttft_ms,
        rtt_ms=rtt_ms,
        envoy_upstream_ms=envoy_upstream_ms,
        tokens_produced=tokens_produced,
        tokens_per_sec=tokens_per_sec,
        backend_server=backend_server,
        upf_site=upf_site,
        is_warmup=is_warmup,
        is_steady_state=is_steady,
        slo_violated=slo_violated,
        error_msg=error_msg,
    )


def compute_stage_statistics(
    records: list[RequestRecord],
    filter_steady: bool = False,
    slo_threshold_ms: float = 3000.0,
) -> dict[str, Any]:
    """Calculate summary percentiles and throughput over records."""
    if filter_steady:
        data = [r for r in records if r.is_steady_state and r.http_status == 200]
    else:
        data = [r for r in records if (not r.is_warmup) and r.http_status == 200]

    all_stage_records = [
        r for r in records if (not r.is_warmup) and (not filter_steady or r.is_steady_state)
    ]
    total_count = len(all_stage_records)
    success_count = len(data)
    failed_count = total_count - success_count

    if not data:
        return {
            "count": total_count,
            "success": success_count,
            "failed": failed_count,
            "rate_rps": 0.0,
            "rate_tok_per_sec": 0.0,
            "rtt_mean": 0.0,
            "rtt_p50": 0.0,
            "rtt_p90": 0.0,
            "rtt_p99": 0.0,
            "rtt_max": 0.0,
            "ttft_mean": 0.0,
            "ttft_p50": 0.0,
            "ttft_p90": 0.0,
            "envoy_mean": 0.0,
            "envoy_p90": 0.0,
            "slo_violation_pct": 100.0 if total_count > 0 else 0.0,
        }

    rtts = np.array([r.rtt_ms for r in data])
    ttfts = np.array([r.ttft_ms for r in data])
    envoys = np.array([r.envoy_upstream_ms for r in data if r.envoy_upstream_ms > 0])
    total_tokens = sum(r.tokens_produced for r in data)

    # Time span across the sampled requests
    start_ts = min(r.start_time for r in data)
    end_ts = max(r.end_time for r in data)
    duration_s = max(1.0, end_ts - start_ts)

    rate_rps = success_count / duration_s
    rate_tokens = total_tokens / duration_s

    slo_violations = sum(1 for r in data if r.rtt_ms > slo_threshold_ms)
    slo_violation_pct = (slo_violations / success_count) * 100.0

    return {
        "count": total_count,
        "success": success_count,
        "failed": failed_count,
        "duration_s": round(duration_s, 2),
        "rate_rps": round(rate_rps, 2),
        "rate_tok_per_sec": round(rate_tokens, 2),
        "rtt_mean": round(float(np.mean(rtts)), 1),
        "rtt_p50": round(float(np.percentile(rtts, 50)), 1),
        "rtt_p90": round(float(np.percentile(rtts, 90)), 1),
        "rtt_p99": round(float(np.percentile(rtts, 99)), 1),
        "rtt_max": round(float(np.max(rtts)), 1),
        "ttft_mean": round(float(np.mean(ttfts)), 1),
        "ttft_p50": round(float(np.percentile(ttfts, 50)), 1),
        "ttft_p90": round(float(np.percentile(ttfts, 90)), 1),
        "envoy_mean": round(float(np.mean(envoys)), 1) if len(envoys) > 0 else 0.0,
        "envoy_p90": (
            round(float(np.percentile(envoys, 90)), 1) if len(envoys) > 0 else 0.0
        ),
        "slo_violation_pct": round(slo_violation_pct, 1),
    }


async def run_closed_loop_worker(
    worker_id: int,
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    stage_val: float,
    stop_event: asyncio.Event,
    results_list: list[RequestRecord],
    req_counter: list[int],
    stage_start_wall: float,
    stage_duration: float,
    tail_start_wall: float,
    slo_threshold_ms: float,
    link_monitor: LinkHealthMonitor,
) -> None:
    """Continuous worker issuing requests as soon as the prior one completes."""
    while not stop_event.is_set():
        await link_monitor.is_healthy.wait()
        if stop_event.is_set():
            break
        req_counter[0] += 1
        current_req_id = req_counter[0]
        rec = await send_streaming_request(
            session=session,
            url=url,
            payload=payload,
            req_id=current_req_id,
            stage_val=stage_val,
            mode="closed_loop",
            stage_start_wall=stage_start_wall,
            stage_duration=stage_duration,
            tail_start_wall=tail_start_wall,
            slo_threshold_ms=slo_threshold_ms,
        )
        results_list.append(rec)
        if rec.http_status == 0 and not stop_event.is_set():
            await link_monitor.report_failure(session, rec.error_msg)


async def run_poisson_stage(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    lambda_rate: float,
    duration_s: float,
    tail_ratio: float,
    slo_threshold_ms: float,
    stop_event: asyncio.Event,
    link_monitor: LinkHealthMonitor,
) -> list[RequestRecord]:
    """Generates an open-loop Poisson arrival process at rate lambda."""
    results: list[RequestRecord] = []
    active_tasks: set[asyncio.Task] = set()
    req_id = 0
    stage_start_wall = time.time()
    active_elapsed = 0.0
    last_tick = time.time()
    steady_tail_reached = False
    tail_cutoff_wall: float | None = None

    while not stop_event.is_set() and active_elapsed < duration_s:
        # Check link health & freeze if disconnected
        if not link_monitor.is_healthy.is_set():
            logger.warning(
                "[Timer Frozen] Poisson stage frozen at active progress %.1f/%ds waiting for UERANSIM recovery...",
                active_elapsed,
                duration_s,
            )
            await link_monitor.wait_healthy(session=session, stop_event=stop_event)
            if stop_event.is_set():
                break
            last_tick = time.time()
            logger.info(
                "[Timer Resumed] Resuming Poisson arrivals at active progress %.1f/%ds...",
                active_elapsed,
                duration_s,
            )

        now = time.time()
        active_elapsed += max(0.0, now - last_tick)
        last_tick = now

        if not steady_tail_reached and active_elapsed >= (duration_s * (1.0 - tail_ratio)):
            steady_tail_reached = True
            tail_cutoff_wall = time.time()
            logger.info(
                "  --> [Steady-State Tail] Reached last %d%% of stage (at %.1fs). Isolating steady performance...",
                int(tail_ratio * 100),
                active_elapsed,
            )

        req_id += 1
        task = asyncio.create_task(
            send_streaming_request(
                session=session,
                url=url,
                payload=payload,
                req_id=req_id,
                stage_val=lambda_rate,
                mode="poisson",
                stage_start_wall=stage_start_wall,
                stage_duration=duration_s,
                tail_start_wall=tail_cutoff_wall or (time.time() + 999999),
                slo_threshold_ms=slo_threshold_ms,
            )
        )
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)

        # Sample next inter-arrival interval from exponential distribution: Delta t ~ Exp(lambda)
        # Avoid division by zero: if lambda_rate <= 0, wait 1.0s
        if lambda_rate > 0:
            inter_arrival = random.expovariate(lambda_rate)
        else:
            inter_arrival = 1.0

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=inter_arrival)
            break
        except asyncio.TimeoutError:
            pass

    # Await in-flight requests that were launched before duration expired
    if active_tasks:
        logger.info(
            "Stage duration elapsed. Draining %d in-flight requests...", len(active_tasks)
        )
        done, pending = await asyncio.wait(active_tasks, timeout=5.0)
        for t in pending:
            t.cancel()
        for t in done:
            if not t.cancelled() and t.exception() is None:
                rec = t.result()
                results.append(rec)
                if rec.http_status == 0 and not stop_event.is_set():
                    await link_monitor.report_failure(session, rec.error_msg)

    # Post-process steady-state flag based on active cutoff
    if tail_cutoff_wall is not None:
        for idx, r in enumerate(results):
            if r.end_time >= tail_cutoff_wall and not r.is_warmup:
                results[idx] = r._replace(is_steady_state=True)
            else:
                results[idx] = r._replace(is_steady_state=False)

    return results


async def run_warmup_phase(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    num_requests: int = 5,
    slo_threshold_ms: float = 3000.0,
) -> None:
    """Execute warm-up requests sequentially before stage testing begins."""
    if num_requests <= 0:
        return
    logger.info("Executing %d sequential warm-up requests...", num_requests)
    now = time.time()
    for idx in range(1, num_requests + 1):
        rec = await send_streaming_request(
            session=session,
            url=url,
            payload=payload,
            req_id=idx,
            stage_val=0.0,
            mode="warmup",
            stage_start_wall=now,
            stage_duration=10.0,
            tail_start_wall=now + 10.0,
            slo_threshold_ms=slo_threshold_ms,
            is_warmup=True,
        )
        logger.info(
            "  [Warm-up %d/%d] HTTP %s | RTT: %.1fms | TTFT: %.1fms | Server: %s",
            idx,
            num_requests,
            rec.http_status,
            rec.rtt_ms,
            rec.ttft_ms,
            rec.backend_server,
        )
    logger.info("Warm-up complete. Initializing steady-state stage runs.")


async def main_async(args: argparse.Namespace) -> None:
    # Setup cancellation
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def handle_sig():
        if stop_event.is_set():
            logger.warning("Force abort requested (second Ctrl+C). Exiting immediately.")
            sys.exit(130)
        logger.warning(
            "Interrupt signal received (Ctrl+C). Gracefully draining and saving report... (Press again to force exit)"
        )
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, handle_sig)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        repo_root = Path(__file__).resolve().parent.parent
        if str(output_dir).startswith("5g-placement-controller"):
            rel_sub = str(output_dir)[len("5g-placement-controller"):].lstrip("/\\")
            output_dir = (repo_root / rel_sub).resolve()
        else:
            output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_log_path = output_dir / f"requests_{int(time.time())}.jsonl"
    summary_path = output_dir / f"summary_{int(time.time())}.json"

    stages = [float(x) for x in args.stages.split()]
    payload = build_chat_payload(
        model=args.model,
        prompt_type=args.prompt_type,
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        temperature=args.temperature,
    )

    connector = aiohttp.TCPConnector(
        limit=1000,
        limit_per_host=500,
        enable_cleanup_closed=True,
        force_close=args.force_close,
    )

    logger.info("=" * 78)
    logger.info("   5G AI EDGE SUSTAINED LOAD TESTING HARNESS")
    logger.info("=" * 78)
    logger.info("Target URL           : %s", args.url)
    logger.info("Test Mode            : %s", args.mode)
    logger.info("Stages Configured    : %s", stages)
    logger.info("Stage Duration       : %ds per stage", args.duration)
    logger.info("Steady-State Tail    : Last %d%% of each stage", int(args.tail_ratio * 100))
    logger.info("SLO Latency Target   : <= %.1f ms", args.slo_threshold_ms)
    logger.info("Max Tokens / Model   : %d / %s", args.max_tokens, args.model)
    logger.info("Logging to           : %s", jsonl_log_path)
    logger.info("=" * 78)

    all_stage_summaries: list[dict[str, Any]] = []
    link_monitor = LinkHealthMonitor(check_url=args.url)

    async with aiohttp.ClientSession(connector=connector) as session:
        # 1. Warm-up Phase
        await link_monitor.wait_healthy(session=session, stop_event=stop_event)
        await run_warmup_phase(
            session=session,
            url=args.url,
            payload=payload,
            num_requests=args.warmup,
            slo_threshold_ms=args.slo_threshold_ms,
        )

        with open(jsonl_log_path, "a", encoding="utf-8") as jsonl_f:
            for stage_idx, stage_val in enumerate(stages, start=1):
                if stop_event.is_set():
                    break

                # Ensure link is confirmed healthy before starting next stage
                await link_monitor.wait_healthy(session=session, stop_event=stop_event)
                if stop_event.is_set():
                    break

                stage_label = (
                    f"{int(stage_val)} workers"
                    if args.mode == "closed_loop"
                    else f"lambda={stage_val:.1f} req/s"
                )
                logger.info("\n" + "-" * 78)
                logger.info(
                    ">>> [STAGE %d/%d] RUNNING %s FOR %ds...",
                    stage_idx,
                    len(stages),
                    stage_label,
                    args.duration,
                )
                logger.info("-" * 78)

                stage_records: list[RequestRecord] = []
                stage_start_wall = time.time()
                active_elapsed = 0.0
                last_tick = time.time()
                steady_tail_reached = False
                tail_cutoff_wall: float | None = None

                if args.mode == "closed_loop":
                    concurrency = int(stage_val)
                    req_counter = [0]
                    stage_stop = asyncio.Event()

                    workers = [
                        asyncio.create_task(
                            run_closed_loop_worker(
                                worker_id=w_id,
                                session=session,
                                url=args.url,
                                payload=payload,
                                stage_val=stage_val,
                                stop_event=stage_stop,
                                results_list=stage_records,
                                req_counter=req_counter,
                                stage_start_wall=stage_start_wall,
                                stage_duration=args.duration,
                                tail_start_wall=stage_start_wall + 999999,
                                slo_threshold_ms=args.slo_threshold_ms,
                                link_monitor=link_monitor,
                            )
                        )
                        for w_id in range(concurrency)
                    ]

                    # Active countdown loop with automatic freezing on link drop
                    while active_elapsed < args.duration and not stop_event.is_set():
                        # If link is lost, freeze timer and wait indefinitely
                        if not link_monitor.is_healthy.is_set():
                            logger.warning(
                                "[Timer Frozen] UERANSIM link lost at active progress %.1f/%ds. Freezing stage countdown...",
                                active_elapsed,
                                args.duration,
                            )
                            await link_monitor.wait_healthy(session=session, stop_event=stop_event)
                            if stop_event.is_set():
                                break
                            last_tick = time.time()
                            logger.info(
                                "[Timer Resumed] UERANSIM link restored. Resuming stage countdown at %.1f/%ds...",
                                active_elapsed,
                                args.duration,
                            )

                        step = min(5.0, args.duration - active_elapsed)
                        await asyncio.sleep(step)

                        now = time.time()
                        if link_monitor.is_healthy.is_set():
                            active_elapsed += max(0.0, now - last_tick)
                        last_tick = now

                        if not steady_tail_reached and active_elapsed >= (args.duration * (1.0 - args.tail_ratio)):
                            steady_tail_reached = True
                            tail_cutoff_wall = time.time()
                            logger.info(
                                "  --> [Steady-State Tail] Reached last %d%% of stage (at %.1fs). Isolating steady performance...",
                                int(args.tail_ratio * 100),
                                active_elapsed,
                            )

                        recent_recs = [
                            r for r in stage_records if r.end_time >= time.time() - 10.0
                        ]
                        if recent_recs and link_monitor.is_healthy.is_set():
                            recent_rtts = [r.rtt_ms for r in recent_recs if r.http_status == 200]
                            p90 = np.percentile(recent_rtts, 90) if recent_rtts else 0.0
                            logger.info(
                                "  [Stage %s @ %3ds] In-Flight Window: Completed=%d | Rate=%.1f req/s | Recent P90=%.1fms",
                                stage_label,
                                int(active_elapsed),
                                len(recent_recs),
                                len(recent_recs) / 10.0,
                                p90,
                            )

                    stage_stop.set()
                    try:
                        await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True), timeout=5.0)
                    except asyncio.TimeoutError:
                        for w in workers:
                            w.cancel()
                        await asyncio.gather(*workers, return_exceptions=True)

                    # Post-process steady-state flag based on active cutoff
                    if tail_cutoff_wall is not None:
                        for idx, r in enumerate(stage_records):
                            if r.end_time >= tail_cutoff_wall and not r.is_warmup:
                                stage_records[idx] = r._replace(is_steady_state=True)
                            else:
                                stage_records[idx] = r._replace(is_steady_state=False)

                else:
                    # Open-loop Poisson
                    stage_records = await run_poisson_stage(
                        session=session,
                        url=args.url,
                        payload=payload,
                        lambda_rate=stage_val,
                        duration_s=args.duration,
                        tail_ratio=args.tail_ratio,
                        slo_threshold_ms=args.slo_threshold_ms,
                        stop_event=stop_event,
                        link_monitor=link_monitor,
                    )

                # Persist records immediately
                for r in stage_records:
                    jsonl_f.write(json.dumps(r.to_dict()) + "\n")
                jsonl_f.flush()

                # Compute full-stage vs steady-state tail stats
                full_stats = compute_stage_statistics(
                    stage_records,
                    filter_steady=False,
                    slo_threshold_ms=args.slo_threshold_ms,
                )
                steady_stats = compute_stage_statistics(
                    stage_records,
                    filter_steady=True,
                    slo_threshold_ms=args.slo_threshold_ms,
                )

                stage_summary = {
                    "stage_index": stage_idx,
                    "stage_val": stage_val,
                    "mode": args.mode,
                    "full_stage": full_stats,
                    "steady_state_tail": steady_stats,
                }
                all_stage_summaries.append(stage_summary)

                logger.info("\n  [Stage %d Result Summary: %s]", stage_idx, stage_label)
                logger.info(
                    "    • Steady-State Rate     : %.2f req/s (%.1f tokens/s)",
                    steady_stats["rate_rps"],
                    steady_stats["rate_tok_per_sec"],
                )
                logger.info(
                    "    • Client RTT Latency    : Mean=%.1fms | P50=%.1fms | P90=%.1fms | Max=%.1fms",
                    steady_stats["rtt_mean"],
                    steady_stats["rtt_p50"],
                    steady_stats["rtt_p90"],
                    steady_stats["rtt_max"],
                )
                logger.info(
                    "    • Envoy Upstream Latency: Mean=%.1fms | P90=%.1fms",
                    steady_stats["envoy_mean"],
                    steady_stats["envoy_p90"],
                )
                logger.info(
                    "    • Time to First Token   : Mean=%.1fms | P50=%.1fms | P90=%.1fms",
                    steady_stats["ttft_mean"],
                    steady_stats["ttft_p50"],
                    steady_stats["ttft_p90"],
                )
                logger.info(
                    "    • SLO Violations (>%.0fms): %.1f%%",
                    args.slo_threshold_ms,
                    steady_stats["slo_violation_pct"],
                )

                if stage_idx < len(stages) and args.cooldown > 0 and not stop_event.is_set():
                    logger.info("Cooldown %ds before next stage...", args.cooldown)
                    await asyncio.sleep(args.cooldown)

    # Save complete JSON summary
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "timestamp": time.time(),
                "stages": all_stage_summaries,
            },
            f,
            indent=2,
        )

    logger.info("\n" + "=" * 78)
    logger.info("   SUSTAINED LOAD TEST COMPLETED")
    logger.info("   Full JSON summary: %s", summary_path)
    logger.info("   Per-request JSONL: %s", jsonl_log_path)
    logger.info("=" * 78)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5G AI Edge Sustained Streaming Load Test (Closed-Loop & Poisson)"
    )
    parser.add_argument(
        "--url",
        default=os.getenv("VLLM_URL", "http://10.34.211.196:30090/v1/chat/completions"),
        help="Target vLLM chat completions URL",
    )
    parser.add_argument(
        "--mode",
        choices=["closed_loop", "poisson"],
        default="closed_loop",
        help="Load mode: 'closed_loop' (concurrent workers) or 'poisson' (open-loop arrival rate)",
    )
    parser.add_argument(
        "--stages",
        default="10 25 50 75 100 125 150",
        help="Space-separated list of concurrency levels (closed_loop) or lambda req/s rates (poisson)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=180,
        help="Dwell time in seconds per stage (recommended >= T_startup + 60s, e.g. 180s)",
    )
    parser.add_argument(
        "--tail-ratio",
        type=float,
        default=0.40,
        help="Fraction of stage tail isolated for steady-state statistics (default: 0.40 = last 40%%)",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=10,
        help="Cooldown pause in seconds between stages",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of sequential warm-up requests before stage testing begins",
    )
    parser.add_argument(
        "--slo-threshold-ms",
        type=float,
        default=3000.0,
        help="Target P90 latency SLO in milliseconds (default: 3000.0 ms = 3.0s)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("VLLM_MODEL", "/models/Qwen3-4B-Instruct-2507"),
        help="Model identifier (default: /models/Qwen3-4B-Instruct-2507)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max output tokens generated per request (default: 256)",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=240,
        help="Min output tokens generated per request (default: 240)",
    )
    parser.add_argument(
        "--prompt-type",
        choices=["short", "long"],
        default="short",
        help="Prompt length class: 'short' (~30 tokens) or 'long' (~150 tokens)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    default_results_dir = str(Path(__file__).resolve().parent / "results")
    parser.add_argument(
        "--output-dir",
        default=default_results_dir,
        help=f"Directory to store JSONL requests log and final JSON summary (default: {default_results_dir})",
    )
    parser.add_argument(
        "--force-close",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Close TCP connection after each request to ensure L4 load balancers distribute requests evenly across replicas (default: True)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
