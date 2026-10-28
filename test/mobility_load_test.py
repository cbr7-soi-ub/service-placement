#!/usr/bin/env python3
"""5G MEC Mobility Hypothesis Load Testing Harness.

Evaluates:
  "End-to-End Service P90 Response Time and SLO Violation Rate vs. Mobility Traffic Split"
Across:
  - Single Static Replica (no controller / no pod migration) or Comparative Mode
  - Low (10 UE), Medium (20 UE), and High (50 UE) Workloads (or custom workloads)
  - Target SLO: 3,000 ms
  - 4 Mobility Traffic Split steps (gnb-2 % : gnb-3 %):
      t1: 80% gnb-2, 20% gnb-3
      t2: 50% gnb-2, 50% gnb-3
      t3: 20% gnb-2, 80% gnb-3
      t4: 10% gnb-2, 90% gnb-3

Endpoint Routing:
  - Direct per-gNB routing: --gnb2-url (10.34.211.196:30090) & --gnb3-url (10.34.210.3:30090)
  - Unified single endpoint: --vllm-url (or --url)
  - Optional local IP binding for multi-TUN / UERANSIM setups: --gnb2-bind-ip & --gnb3-bind-ip

All input, output, and logging paths are strictly relative to allow seamless execution
from a user's laptop or the testbed cluster.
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

try:
    import aiohttp
    import numpy as np
except ImportError as err:
    sys.stderr.write(
        f"[ERROR] Missing required library: {err}\n"
        "Please install requirements using:\n"
        "    pip install -r requirements.txt\n"
        "or: pip install aiohttp numpy matplotlib\n"
    )
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mobility-load-test")

# Standardized Mobility Traffic Split Phases
MOBILITY_PHASES = [
    {"phase": "t1", "gnb2_pct": 80, "gnb3_pct": 20, "split_str": "80:20"},
    {"phase": "t2", "gnb2_pct": 50, "gnb3_pct": 50, "split_str": "50:50"},
    {"phase": "t3", "gnb2_pct": 20, "gnb3_pct": 80, "split_str": "20:80"},
    {"phase": "t4", "gnb2_pct": 10, "gnb3_pct": 90, "split_str": "10:90"},
]


def discover_tun_interfaces() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Auto-detect active uesimtun* interfaces on host and classify into gnb-2 and gnb-3 pools.

    Classification heuristics:
      - gnb-2: Subnet 10.63.0.0/16 or 172.16.51.0/24 (Open5GS UPF on gnb-2)
      - gnb-3: Subnet 10.64.0.0/16 or 172.16.52.0/24 (Open5GS UPF on gnb-3)
      - Unmatched: Even-indexed to gnb-2, odd-indexed to gnb-3
    """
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


def switch_ueransim_split(
    workload: int,
    p_info: dict[str, Any],
    script_dir: Path,
) -> bool:
    """Invoke run-multi-ue.sh start to reconfigure UERANSIM UEs for current phase split."""
    run_multi_ue = script_dir / "run-multi-ue.sh"
    if not run_multi_ue.is_file():
        logger.warning("run-multi-ue.sh not found at %s; skipping auto-switch", run_multi_ue)
        return False

    split_str = p_info["split_str"]
    prefix = [] if os.geteuid() == 0 else ["sudo"]
    cmd = [*prefix, str(run_multi_ue), "start", str(workload), "--split", split_str]
    logger.info("Executing UE auto-switch: %s", " ".join(cmd))
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            logger.error("Failed to switch UEs (exit %d):\n%s", res.returncode, res.stderr or res.stdout)
            return False
        logger.info("UEs successfully switched to split %s for %d UEs", split_str, workload)
        return True
    except Exception as exc:
        logger.error("Exception during UE auto-switch: %s", exc)
        return False


def create_bound_connector(
    bind_ip: str | None = None,
    bind_iface: str | None = None,
    limit: int = 500,
) -> aiohttp.TCPConnector:
    """Create TCPConnector optionally bound to a local IP and/or interface (SO_BINDTODEVICE)."""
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


class RequestRecord(NamedTuple):
    """Per-request telemetry record captured during load testing."""

    req_id: int
    workload_ue: int
    phase: str
    split_str: str
    mode: str
    target_gnb: str
    ue_ip: str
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
    slo_violated: bool
    error_msg: str = ""
    think_time_ms: float = 0.0
    max_tokens_req: int = 128
    origin_iface: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "req_id": self.req_id,
            "workload_ue": self.workload_ue,
            "phase": self.phase,
            "split_str": self.split_str,
            "mode": self.mode,
            "target_gnb": self.target_gnb,
            "ue_ip": self.ue_ip,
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
            "slo_violated": self.slo_violated,
            "error_msg": self.error_msg,
            "think_time_ms": round(self.think_time_ms, 2),
            "max_tokens_req": self.max_tokens_req,
            "origin_iface": self.origin_iface,
        }


def build_chat_payload(
    model: str,
    prompt_type: str = "standard",
    max_tokens: int = 128,
    min_tokens: int = 120,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Construct standardized chat completions payload."""
    if prompt_type == "short":
        user_content = (
            "Summarize the 5G MEC edge handoff protocol between gNodeB cells in 2 concise sentences."
        )
    else:
        user_content = (
            "CRITICAL 5G MEC INCIDENT TELEMETRY REPORT:\n"
            "- Node edge-02 (Site gnb-2): Thermal throttling at 88C; GPU temperature is critical. "
            "vLLM token generation latency degraded; active PDU sessions: 45 connected UEs.\n"
            "- Node edge-03 (Site gnb-3): Available headroom - CPU 35% utilized, GPU VRAM 48% utilized, "
            "active PDU sessions: 15 UEs.\n"
            "OPERATIONAL DIRECTIVE:\n"
            "Provide an immediate, actionable 3-step mitigation plan for proactive UE handover, "
            "LMCache KV-cache transfer, and GPU workload rebalancing across edge cells."
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a real-time 5G MEC edge intelligence controller supervising multi-access edge computing nodes."
                ),
            },
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,  # Monotonic streaming TTFT measurement
    }
    if min_tokens > 0:
        payload["min_tokens"] = min_tokens
    return payload


def get_models_url(target_url: str) -> str:
    """Derive <base>/v1/models endpoint from target completions URL."""
    parts = urlsplit(target_url)
    base = f"{parts.scheme}://{parts.netloc}"
    return f"{base}/v1/models"


def parse_output_len_range(val: str | None) -> tuple[int, int] | None:
    """Parse 'MIN:MAX' string into (min_tokens, max_tokens) tuple."""
    if not val:
        return None
    try:
        parts = val.split(":")
        if len(parts) != 2:
            raise ValueError()
        min_tok, max_tok = int(parts[0]), int(parts[1])
        if min_tok > max_tok or min_tok < 1:
            raise ValueError()
        return (min_tok, max_tok)
    except Exception:
        raise argparse.ArgumentTypeError(f"Invalid --output-len-range '{val}'; expected MIN:MAX (e.g. 16:32)")


async def check_tun_health(
    session: aiohttp.ClientSession,
    models_url: str,
    retries: int = 5,
    timeout_sec: float = 3.0,
    backoff_sec: float = 2.0,
) -> tuple[bool, str]:
    """Issue GET /v1/models through session connector, retrying on failure."""
    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=timeout_sec)
    last_err = ""
    for attempt in range(retries):
        try:
            async with session.get(models_url, timeout=client_timeout) as resp:
                if resp.status == 200:
                    return True, ""
                last_err = f"HTTP {resp.status}"
        except Exception as exc:
            exc_str = str(exc).strip()
            last_err = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__}"
        if attempt < retries - 1:
            await asyncio.sleep(backoff_sec)
    return False, last_err


async def probe_tun(
    session: aiohttp.ClientSession,
    models_url: str,
    probe_count: int,
    phase: str,
    split_str: str,
    workload_ue: int,
    target_gnb: str,
    ue_ip: str,
    iface: str,
    timeout_sec: float = 3.0,
) -> list[dict[str, Any]]:
    """Sequentially issue probe_count GET /v1/models requests through bound session."""
    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=timeout_sec)
    probes: list[dict[str, Any]] = []
    for idx in range(probe_count):
        t0 = time.perf_counter()
        ok = False
        err_msg = ""
        try:
            async with session.get(models_url, timeout=client_timeout) as resp:
                ok = (resp.status == 200)
                if not ok:
                    err_msg = f"HTTP {resp.status}"
        except Exception as exc:
            exc_str = str(exc).strip()
            err_msg = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__}"
        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        probes.append({
            "phase": phase,
            "split_str": split_str,
            "workload_ue": workload_ue,
            "target_gnb": target_gnb,
            "ue_ip": ue_ip,
            "iface": iface,
            "probe_idx": idx,
            "ok": ok,
            "latency_ms": round(latency_ms, 2),
            "error_msg": err_msg,
            "timestamp": time.time(),
        })
    return probes


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus text format, summing metric values across label sets by metric base name."""
    metric_sums: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_part = parts[0]
        val_str = parts[1]
        try:
            val = float(val_str)
        except ValueError:
            continue
        metric_name = metric_part.split("{")[0]
        metric_sums[metric_name] = metric_sums.get(metric_name, 0.0) + val
    return metric_sums


async def scrape_prometheus_metrics(metrics_url: str | None) -> dict[str, float] | None:
    """Scrape Prometheus text metrics endpoint with non-fatal error handling."""
    if not metrics_url:
        return None
    try:
        timeout = aiohttp.ClientTimeout(total=5.0)
        async with aiohttp.ClientSession() as session:
            async with session.get(metrics_url, timeout=timeout) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    return parse_prometheus_text(text)
                logger.warning("Scraping vLLM metrics from %s returned HTTP %d", metrics_url, resp.status)
                return None
    except Exception as exc:
        logger.warning("Failed to scrape vLLM metrics from %s: %s", metrics_url, exc)
        return None


def compute_metric_mean_ms(
    m_before: dict[str, float] | None,
    m_after: dict[str, float] | None,
    metric_base: str,
) -> float | None:
    """Calculate delta mean in milliseconds for Prometheus histogram sum/count."""
    if not m_before or not m_after:
        return None
    sum_key = f"{metric_base}_sum"
    cnt_key = f"{metric_base}_count"
    if sum_key not in m_after or cnt_key not in m_after:
        return None
    delta_sum = m_after.get(sum_key, 0.0) - m_before.get(sum_key, 0.0)
    delta_count = m_after.get(cnt_key, 0.0) - m_before.get(cnt_key, 0.0)
    if delta_count > 0 and delta_sum >= 0:
        return round((delta_sum / delta_count) * 1000.0, 2)
    return None


def compute_itl_mean_ms(
    m_before: dict[str, float] | None,
    m_after: dict[str, float] | None,
) -> float | None:
    """Calculate mean ITL in ms with fallback to time_per_output_token_seconds."""
    itl = compute_metric_mean_ms(m_before, m_after, "vllm:inter_token_latency_seconds")
    if itl is not None:
        return itl
    return compute_metric_mean_ms(m_before, m_after, "vllm:time_per_output_token_seconds")


async def send_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    req_id: int,
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    target_gnb: str,
    ue_ip: str,
    slo_threshold_ms: float = 3000.0,
    is_warmup: bool = False,
    timeout_sec: float = 30.0,
    think_time_ms: float = 0.0,
    max_tokens_req: int = 128,
    origin_iface: str = "",
) -> RequestRecord:
    """Send streaming SSE request, capturing true monotonic TTFT, RTT, and chunk stats."""
    t_start = time.perf_counter()
    wall_start = time.time()
    t_first_chunk: float | None = None
    t_last_chunk: float | None = None
    tokens_produced = 0
    http_status = 0
    envoy_upstream_ms = 0.0
    backend_server = "unknown"
    upf_site = target_gnb
    error_msg = ""

    expected_min_tokens = int(payload.get("min_tokens") or payload.get("max_tokens") or 120)
    client_timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=5.0, sock_read=10.0)

    # Simulated 5G UE headers recognized by UPF Envoy & telemetry
    headers = {
        "Content-Type": "application/json",
        "X-Serving-GNB": target_gnb,
        "X-UE-IP": ue_ip,
        "User-Agent": f"5g-ue-loadgen/{target_gnb}",
    }

    try:
        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=client_timeout,
        ) as response:
            http_status = response.status
            backend_server = response.headers.get("server", "unknown")
            upf_hdr = response.headers.get("x-upf-site")
            if upf_hdr:
                upf_site = upf_hdr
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
        if http_status == 200 and tokens_produced >= int(0.85 * expected_min_tokens) and t_last_chunk is not None:
            t_end = t_last_chunk
            rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
            ttft_ms = max(0.0, (t_first_chunk - t_start) * 1000.0) if t_first_chunk is not None else rtt_ms
            tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0
            slo_violated = rtt_ms > slo_threshold_ms
            return RequestRecord(
                req_id=req_id,
                workload_ue=workload_ue,
                phase=phase,
                split_str=split_str,
                mode=mode,
                target_gnb=target_gnb,
                ue_ip=ue_ip,
                start_time=wall_start,
                end_time=wall_start + (rtt_ms / 1000.0),
                http_status=200,
                ttft_ms=ttft_ms,
                rtt_ms=rtt_ms,
                envoy_upstream_ms=envoy_upstream_ms,
                tokens_produced=tokens_produced,
                tokens_per_sec=tokens_per_sec,
                backend_server=backend_server,
                upf_site=upf_site,
                is_warmup=is_warmup,
                slo_violated=slo_violated,
                error_msg="",
                think_time_ms=think_time_ms,
                max_tokens_req=max_tokens_req,
                origin_iface=origin_iface,
            )
        exc_str = str(exc).strip()
        error_msg = f"{type(exc).__name__}: {exc_str}" if exc_str else f"{type(exc).__name__}"
        http_status = 0

    t_end = t_last_chunk if (http_status == 200 and t_last_chunk is not None) else time.perf_counter()
    wall_end = time.time()
    rtt_ms = max(0.0, (t_end - t_start) * 1000.0)
    ttft_ms = max(0.0, (t_first_chunk - t_start) * 1000.0) if t_first_chunk is not None else rtt_ms
    tokens_per_sec = (tokens_produced / (rtt_ms / 1000.0)) if rtt_ms > 0 else 0.0
    slo_violated = rtt_ms > slo_threshold_ms

    return RequestRecord(
        req_id=req_id,
        workload_ue=workload_ue,
        phase=phase,
        split_str=split_str,
        mode=mode,
        target_gnb=target_gnb,
        ue_ip=ue_ip,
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
        slo_violated=slo_violated,
        error_msg=error_msg,
        think_time_ms=think_time_ms,
        max_tokens_req=max_tokens_req,
        origin_iface=origin_iface,
    )


async def run_ue_worker(
    worker_id: int,
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    target_gnb: str,
    ue_ip: str,
    stop_event: asyncio.Event,
    results_list: list[RequestRecord],
    req_counter: list[int],
    slo_threshold_ms: float = 3000.0,
    warmup_count: int = 2,
    origin_iface: str = "",
    think_time_dist: str = "none",
    think_time_mean_ms: float = 0.0,
    start_jitter_ms: float = 0.0,
    output_len_range: tuple[int, int] | None = None,
) -> None:
    """Continuous closed-loop UE worker issuing requests until phase completion."""
    # Worker startup jitter
    if start_jitter_ms > 0:
        jitter_s = random.uniform(0.0, start_jitter_ms / 1000.0)
        try:
            await asyncio.sleep(jitter_s)
        except asyncio.CancelledError:
            return
        if stop_event.is_set():
            return

    # Warmup requests
    for _ in range(warmup_count):
        if stop_event.is_set():
            return
        req_counter[0] += 1
        rid = req_counter[0]
        max_tok = payload.get("max_tokens", 128)
        rec = await send_streaming_request(
            session=session,
            url=url,
            payload=payload,
            req_id=rid,
            workload_ue=workload_ue,
            phase=phase,
            split_str=split_str,
            mode=mode,
            target_gnb=target_gnb,
            ue_ip=ue_ip,
            slo_threshold_ms=slo_threshold_ms,
            is_warmup=True,
            think_time_ms=0.0,
            max_tokens_req=max_tok,
            origin_iface=origin_iface,
        )
        results_list.append(rec)
        await asyncio.sleep(0.1)

    # Steady state loop
    while not stop_event.is_set():
        req_counter[0] += 1
        rid = req_counter[0]

        if output_len_range is not None:
            sampled_tokens = random.randint(output_len_range[0], output_len_range[1])
            req_payload = dict(payload)
            req_payload["max_tokens"] = sampled_tokens
            req_payload["min_tokens"] = sampled_tokens
            max_tok = sampled_tokens
        else:
            req_payload = payload
            max_tok = payload.get("max_tokens", 128)

        # Sample think time for this request
        if think_time_dist == "exp" and think_time_mean_ms > 0:
            think_ms = random.expovariate(1.0 / think_time_mean_ms)
        elif think_time_dist == "uniform" and think_time_mean_ms > 0:
            think_ms = random.uniform(0.0, 2.0 * think_time_mean_ms)
        elif think_time_mean_ms > 0:
            think_ms = float(think_time_mean_ms)
        else:
            think_ms = 0.0

        rec = await send_streaming_request(
            session=session,
            url=url,
            payload=req_payload,
            req_id=rid,
            workload_ue=workload_ue,
            phase=phase,
            split_str=split_str,
            mode=mode,
            target_gnb=target_gnb,
            ue_ip=ue_ip,
            slo_threshold_ms=slo_threshold_ms,
            is_warmup=False,
            think_time_ms=think_ms,
            max_tokens_req=max_tok,
            origin_iface=origin_iface,
        )
        results_list.append(rec)

        if think_time_dist != "none" or think_time_mean_ms > 0:
            sleep_s = think_ms / 1000.0
        else:
            sleep_s = 0.01

        if sleep_s > 0:
            await asyncio.sleep(sleep_s)


def compute_phase_stats(
    records: list[RequestRecord],
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    slo_threshold_ms: float = 3000.0,
    ttft_slo_ms: float | None = None,
    gnb2_unreachable_ues: int = 0,
    gnb3_unreachable_ues: int = 0,
    unreachable_ue_ips: list[str] | None = None,
    gnb2_probe_p50_ms: float | None = None,
    gnb2_probe_p90_ms: float | None = None,
    gnb3_probe_p50_ms: float | None = None,
    gnb3_probe_p90_ms: float | None = None,
    server_metrics: dict[str, float | None] | None = None,
    network_label: str = "unknown",
    run_name: str | None = None,
) -> dict[str, Any]:
    """Aggregate statistics for a completed phase."""
    steady = [r for r in records if (not r.is_warmup) and r.http_status == 200]
    all_steady = [r for r in records if not r.is_warmup]
    total_count = len(all_steady)
    success_count = len(steady)
    failed_count = total_count - success_count

    gnb2_reqs = sum(1 for r in steady if r.target_gnb == "gnb-2")
    gnb3_reqs = sum(1 for r in steady if r.target_gnb == "gnb-3")

    if steady:
        rtts = np.array([r.rtt_ms for r in steady])
        ttfts = np.array([r.ttft_ms for r in steady])
        total_tokens = sum(r.tokens_produced for r in steady)
        start_ts = min(r.start_time for r in steady)
        end_ts = max(r.end_time for r in steady)
        duration_s = max(1.0, end_ts - start_ts)
        slo_violations = sum(1 for r in steady if r.rtt_ms > slo_threshold_ms)
        slo_violation_pct = round((slo_violations / success_count) * 100.0, 1)
        rate_rps = round(success_count / duration_s, 2)
        rate_tok_per_sec = round(total_tokens / duration_s, 2)
        rtt_mean = round(float(np.mean(rtts)), 1)
        rtt_p50 = round(float(np.percentile(rtts, 50)), 1)
        rtt_p90 = round(float(np.percentile(rtts, 90)), 1)
        rtt_p99 = round(float(np.percentile(rtts, 99)), 1)
        ttft_p90 = round(float(np.percentile(ttfts, 90)), 1)
    else:
        duration_s = 0.0
        rate_rps = 0.0
        rate_tok_per_sec = 0.0
        rtt_mean = 0.0
        rtt_p50 = 0.0
        rtt_p90 = 0.0
        rtt_p99 = 0.0
        ttft_p90 = 0.0
        slo_violations = 0
        slo_violation_pct = 100.0 if total_count > 0 else 0.0

    stats: dict[str, Any] = {
        "mode": mode,
        "workload_ue": workload_ue,
        "phase": phase,
        "split_str": split_str,
        "total_count": total_count,
        "success_count": success_count,
        "failed_count": failed_count,
        "duration_s": round(duration_s, 2),
        "rate_rps": rate_rps,
        "rate_tok_per_sec": rate_tok_per_sec,
        "rtt_mean": rtt_mean,
        "rtt_p50": rtt_p50,
        "rtt_p90": rtt_p90,
        "rtt_p99": rtt_p99,
        "ttft_p90": ttft_p90,
        "slo_violations": slo_violations,
        "slo_violation_pct": slo_violation_pct,
        "gnb2_requests": gnb2_reqs,
        "gnb3_requests": gnb3_reqs,
    }

    # Per-origin statistics (gnb-2 and gnb-3)
    for prefix, target_gnb in [("gnb2", "gnb-2"), ("gnb3", "gnb-3")]:
        origin_all = [r for r in all_steady if r.target_gnb == target_gnb]
        origin_steady = [r for r in origin_all if r.http_status == 200]
        orig_total = len(origin_all)
        orig_success = len(origin_steady)
        orig_failed = orig_total - orig_success
        orig_unique = len(set(r.ue_ip for r in origin_all if r.ue_ip))

        stats[f"{prefix}_success"] = orig_success
        stats[f"{prefix}_failed"] = orig_failed
        stats[f"{prefix}_unique_ues"] = orig_unique

        if origin_steady:
            orig_rtts = np.array([r.rtt_ms for r in origin_steady])
            orig_ttfts = np.array([r.ttft_ms for r in origin_steady])
            stats[f"{prefix}_rtt_p50"] = round(float(np.percentile(orig_rtts, 50)), 1)
            stats[f"{prefix}_rtt_p90"] = round(float(np.percentile(orig_rtts, 90)), 1)
            stats[f"{prefix}_rtt_p99"] = round(float(np.percentile(orig_rtts, 99)), 1)
            stats[f"{prefix}_ttft_p50"] = round(float(np.percentile(orig_ttfts, 50)), 1)
            stats[f"{prefix}_ttft_p90"] = round(float(np.percentile(orig_ttfts, 90)), 1)
            orig_slo_viol = sum(1 for r in origin_steady if r.rtt_ms > slo_threshold_ms)
            stats[f"{prefix}_slo_violation_pct"] = round((orig_slo_viol / orig_success) * 100.0, 1)
        else:
            stats[f"{prefix}_rtt_p50"] = 0.0
            stats[f"{prefix}_rtt_p90"] = 0.0
            stats[f"{prefix}_rtt_p99"] = 0.0
            stats[f"{prefix}_ttft_p50"] = 0.0
            stats[f"{prefix}_ttft_p90"] = 0.0
            stats[f"{prefix}_slo_violation_pct"] = 100.0 if orig_total > 0 else 0.0

    # TTFT SLO violations
    if ttft_slo_ms is not None:
        ttft_slo_viol = sum(1 for r in steady if r.ttft_ms > ttft_slo_ms)
        stats["ttft_slo_violation_pct"] = round((ttft_slo_viol / success_count) * 100.0, 1) if success_count > 0 else 0.0
        for prefix, target_gnb in [("gnb2", "gnb-2"), ("gnb3", "gnb-3")]:
            orig_steady = [r for r in steady if r.target_gnb == target_gnb]
            if orig_steady:
                v = sum(1 for r in orig_steady if r.ttft_ms > ttft_slo_ms)
                stats[f"{prefix}_ttft_slo_violation_pct"] = round((v / len(orig_steady)) * 100.0, 1)
            else:
                stats[f"{prefix}_ttft_slo_violation_pct"] = 0.0

    # Health check & unreachable UEs
    stats["gnb2_unreachable_ues"] = gnb2_unreachable_ues
    stats["gnb3_unreachable_ues"] = gnb3_unreachable_ues
    stats["unreachable_ue_ips"] = unreachable_ue_ips if unreachable_ue_ips is not None else []

    # Network-path probes
    stats["gnb2_probe_p50_ms"] = gnb2_probe_p50_ms
    stats["gnb2_probe_p90_ms"] = gnb2_probe_p90_ms
    stats["gnb3_probe_p50_ms"] = gnb3_probe_p50_ms
    stats["gnb3_probe_p90_ms"] = gnb3_probe_p90_ms

    # Server-side vLLM metrics
    sm = server_metrics or {}
    stats["server_ttft_mean_ms"] = sm.get("server_ttft_mean_ms")
    stats["server_queue_mean_ms"] = sm.get("server_queue_mean_ms")
    stats["server_e2e_mean_ms"] = sm.get("server_e2e_mean_ms")
    stats["server_itl_mean_ms"] = sm.get("server_itl_mean_ms")

    # Run labelling
    stats["network_label"] = network_label
    stats["run_name"] = run_name or ""

    return stats


def save_summary_csv(
    csv_path: Path,
    phase_stats: list[dict[str, Any]],
    append: bool = True,
) -> None:
    """Save or append phase statistics to relative CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file()

    fieldnames = [
        "mode",
        "workload_ue",
        "phase",
        "split_str",
        "total_count",
        "success_count",
        "failed_count",
        "duration_s",
        "rate_rps",
        "rate_tok_per_sec",
        "rtt_mean",
        "rtt_p50",
        "rtt_p90",
        "rtt_p99",
        "ttft_p90",
        "slo_violations",
        "slo_violation_pct",
        "gnb2_requests",
        "gnb3_requests",
        "gnb2_success",
        "gnb2_failed",
        "gnb2_rtt_p50",
        "gnb2_rtt_p90",
        "gnb2_rtt_p99",
        "gnb2_ttft_p50",
        "gnb2_ttft_p90",
        "gnb2_slo_violation_pct",
        "gnb2_unique_ues",
        "gnb3_success",
        "gnb3_failed",
        "gnb3_rtt_p50",
        "gnb3_rtt_p90",
        "gnb3_rtt_p99",
        "gnb3_ttft_p50",
        "gnb3_ttft_p90",
        "gnb3_slo_violation_pct",
        "gnb3_unique_ues",
        "ttft_slo_violation_pct",
        "gnb2_ttft_slo_violation_pct",
        "gnb3_ttft_slo_violation_pct",
        "gnb2_unreachable_ues",
        "gnb3_unreachable_ues",
        "unreachable_ue_ips",
        "gnb2_probe_p50_ms",
        "gnb2_probe_p90_ms",
        "gnb3_probe_p50_ms",
        "gnb3_probe_p90_ms",
        "server_ttft_mean_ms",
        "server_queue_mean_ms",
        "server_e2e_mean_ms",
        "server_itl_mean_ms",
        "network_label",
        "run_name",
    ]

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


def save_summary_json(
    json_path: Path,
    all_results: dict[str, Any],
) -> None:
    """Save full structured summary JSON to relative path."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved JSON summary to: %s", json_path)


def print_banner(workload: int, phase_info: dict[str, Any], mode: str) -> None:
    """Print readable phase transition banner."""
    print("\n" + "=" * 80)
    print(f"  WORKLOAD: {workload} UE  |  PHASE: {phase_info['phase']} ({phase_info['split_str']})  |  MODE: {mode.upper()}")
    print(f"  Traffic Split -> gnb-2: {phase_info['gnb2_pct']}%  |  gnb-3: {phase_info['gnb3_pct']}%")
    print("=" * 80)


def print_phase_result(s: dict[str, Any], slo_ms: float = 3000.0) -> None:
    """Print formatted phase telemetry results."""
    slo_flag = "✓ PASS" if s["rtt_p90"] <= slo_ms else "✗ BREACH"
    print("-" * 80)
    print(
        f"  [RESULT {s['phase']} ({s['split_str']})] "
        f"Reqs: {s['success_count']}/{s['total_count']} | "
        f"P90: {s['rtt_p90']:.1f}ms [{slo_flag}] | "
        f"P50: {s['rtt_p50']:.1f}ms | "
        f"TTFT P90: {s['ttft_p90']:.1f}ms | "
        f"SLO Viol: {s['slo_violation_pct']:.1f}% ({s['slo_violations']} reqs)"
    )
    print(f"  Traffic Origin: gnb-2={s['gnb2_requests']} reqs, gnb-3={s['gnb3_requests']} reqs")
    print(
        f"    gnb-2: Reqs {s.get('gnb2_success', 0)}/{s.get('gnb2_success', 0) + s.get('gnb2_failed', 0)} | "
        f"RTT P50: {s.get('gnb2_rtt_p50', 0.0):.1f}ms, P90: {s.get('gnb2_rtt_p90', 0.0):.1f}ms, P99: {s.get('gnb2_rtt_p99', 0.0):.1f}ms | "
        f"TTFT P50: {s.get('gnb2_ttft_p50', 0.0):.1f}ms, P90: {s.get('gnb2_ttft_p90', 0.0):.1f}ms | "
        f"SLO Viol: {s.get('gnb2_slo_violation_pct', 0.0):.1f}% | UEs: {s.get('gnb2_unique_ues', 0)}"
    )
    print(
        f"    gnb-3: Reqs {s.get('gnb3_success', 0)}/{s.get('gnb3_success', 0) + s.get('gnb3_failed', 0)} | "
        f"RTT P50: {s.get('gnb3_rtt_p50', 0.0):.1f}ms, P90: {s.get('gnb3_rtt_p90', 0.0):.1f}ms, P99: {s.get('gnb3_rtt_p99', 0.0):.1f}ms | "
        f"TTFT P50: {s.get('gnb3_ttft_p50', 0.0):.1f}ms, P90: {s.get('gnb3_ttft_p90', 0.0):.1f}ms | "
        f"SLO Viol: {s.get('gnb3_slo_violation_pct', 0.0):.1f}% | UEs: {s.get('gnb3_unique_ues', 0)}"
    )
    if "ttft_slo_violation_pct" in s and s["ttft_slo_violation_pct"] is not None:
        p2_ttft_slo = f"{s.get('gnb2_ttft_slo_violation_pct', 0.0):.1f}%" if s.get('gnb2_ttft_slo_violation_pct') is not None else "N/A"
        p3_ttft_slo = f"{s.get('gnb3_ttft_slo_violation_pct', 0.0):.1f}%" if s.get('gnb3_ttft_slo_violation_pct') is not None else "N/A"
        print(
            f"  TTFT SLO Viol: {s['ttft_slo_violation_pct']:.1f}% "
            f"(gnb-2: {p2_ttft_slo}, gnb-3: {p3_ttft_slo})"
        )
    if s.get("gnb2_probe_p50_ms") is not None or s.get("gnb3_probe_p50_ms") is not None:
        p2_p50 = f"{s['gnb2_probe_p50_ms']:.1f}ms" if s.get("gnb2_probe_p50_ms") is not None else "N/A"
        p2_p90 = f"{s['gnb2_probe_p90_ms']:.1f}ms" if s.get("gnb2_probe_p90_ms") is not None else "N/A"
        p3_p50 = f"{s['gnb3_probe_p50_ms']:.1f}ms" if s.get("gnb3_probe_p50_ms") is not None else "N/A"
        p3_p90 = f"{s['gnb3_probe_p90_ms']:.1f}ms" if s.get("gnb3_probe_p90_ms") is not None else "N/A"
        print(f"  Probes: gnb-2 (P50: {p2_p50}, P90: {p2_p90}) | gnb-3 (P50: {p3_p50}, P90: {p3_p90})")
    if s.get("server_ttft_mean_ms") is not None:
        q_str = f"{s['server_queue_mean_ms']:.1f}ms" if s.get("server_queue_mean_ms") is not None else "N/A"
        e2e_str = f"{s['server_e2e_mean_ms']:.1f}ms" if s.get("server_e2e_mean_ms") is not None else "N/A"
        itl_str = f"{s['server_itl_mean_ms']:.1f}ms" if s.get("server_itl_mean_ms") is not None else "N/A"
        print(
            f"  vLLM Server Metrics: TTFT Mean: {s['server_ttft_mean_ms']:.1f}ms | "
            f"Queue: {q_str} | E2E: {e2e_str} | ITL: {itl_str}"
        )
    print("-" * 80 + "\n")


async def run_experiment_suite(args: argparse.Namespace) -> None:
    """Run full hypothesis evaluation across workloads and mobility phases."""
    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = script_dir / out_dir
    if args.run_name:
        out_dir = out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / args.save_csv
    json_path = out_dir / args.save_json

    if args.run_name and csv_path.is_file():
        csv_path.unlink()

    suite_ts = int(time.time())
    probes_jsonl_path = out_dir / f"probes_{args.mode}_{suite_ts}.jsonl"

    workloads = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]
    output_len_range = parse_output_len_range(args.output_len_range)

    # Resolve target endpoints
    # By default, all UEs hit the single vLLM endpoint on gnb-2 (10.34.211.196:30090)
    vllm_target = args.url or args.vllm_url or "http://10.34.211.196:30090/v1/chat/completions"
    gnb2_url = args.gnb2_url or vllm_target
    gnb3_url = args.gnb3_url or vllm_target
    gnb2_models_url = get_models_url(gnb2_url)
    gnb3_models_url = get_models_url(gnb3_url)

    # Resolve TUN pools and source bindings
    detected_gnb2, detected_gnb3 = ([], [])
    if args.auto_detect_tuns:
        detected_gnb2, detected_gnb3 = discover_tun_interfaces()

    gnb2_tuns: list[dict[str, str]] = []
    if args.gnb2_bind_ip or args.gnb2_bind_iface:
        ips = [s.strip() for s in (args.gnb2_bind_ip or "").split(",") if s.strip()]
        ifaces = [s.strip() for s in (args.gnb2_bind_iface or "").split(",") if s.strip()]
        for idx in range(max(len(ips), len(ifaces), 1)):
            ip = ips[idx % len(ips)] if ips else ""
            iface = ifaces[idx % len(ifaces)] if ifaces else ""
            gnb2_tuns.append({"iface": iface, "ip": ip})
    elif detected_gnb2:
        gnb2_tuns = detected_gnb2

    gnb3_tuns: list[dict[str, str]] = []
    if args.gnb3_bind_ip or args.gnb3_bind_iface:
        ips = [s.strip() for s in (args.gnb3_bind_ip or "").split(",") if s.strip()]
        ifaces = [s.strip() for s in (args.gnb3_bind_iface or "").split(",") if s.strip()]
        for idx in range(max(len(ips), len(ifaces), 1)):
            ip = ips[idx % len(ips)] if ips else ""
            iface = ifaces[idx % len(ifaces)] if ifaces else ""
            gnb3_tuns.append({"iface": iface, "ip": ip})
    elif detected_gnb3:
        gnb3_tuns = detected_gnb3

    logger.info("Starting Mobility Traffic Split Evaluation")
    logger.info("Mode             : %s", args.mode)
    logger.info("Workloads        : %s UEs", workloads)
    logger.info("Target SLO       : %.0f ms", args.slo_threshold_ms)
    logger.info("Phase Duration   : %.1f seconds per split", args.phase_duration)
    logger.info("gnb-2 Target URL : %s", gnb2_url)
    logger.info("gnb-3 Target URL : %s", gnb3_url)
    if gnb2_tuns:
        logger.info("gnb-2 TUN Binding: %s", [f"{t.get('iface') or 'sock'}:{t.get('ip') or 'any'}" for t in gnb2_tuns])
    else:
        logger.info("gnb-2 TUN Binding: Virtual simulated mode (X-Serving-GNB / 10.63.1.x header injection)")

    if gnb3_tuns:
        logger.info("gnb-3 TUN Binding: %s", [f"{t.get('iface') or 'sock'}:{t.get('ip') or 'any'}" for t in gnb3_tuns])
    else:
        logger.info("gnb-3 TUN Binding: Virtual simulated mode (X-Serving-GNB / 10.64.1.x header injection)")
    logger.info("Output Directory : %s", out_dir)

    chat_payload = build_chat_payload(
        model=args.model,
        prompt_type=args.prompt_type,
        max_tokens=args.max_tokens,
        min_tokens=args.min_tokens,
        temperature=args.temperature,
    )

    all_phase_summaries: list[dict[str, Any]] = []
    all_raw_records: list[RequestRecord] = []
    req_counter = [0]

    for wl in workloads:
        for p_info in MOBILITY_PHASES:
            print_banner(wl, p_info, args.mode)

            # Partition UEs between gnb-2 and gnb-3 according to split ratio
            gnb2_ratio = p_info["gnb2_pct"] / 100.0
            gnb2_ues = max(1, round(wl * gnb2_ratio)) if wl > 1 else (1 if p_info["gnb2_pct"] >= 50 else 0)
            gnb3_ues = wl - gnb2_ues
            if gnb3_ues < 0:
                gnb3_ues = 0

            max_restarts = args.max_ue_restarts if (args.restart_on_unreachable and args.auto_switch_ues) else 0

            for restart_attempt in range(max_restarts + 1):
                if args.auto_switch_ues:
                    if restart_attempt == 0:
                        logger.info("Auto-switch enabled: reconfiguring UERANSIM UE split to %s for %d UEs...", p_info["split_str"], wl)
                    else:
                        logger.warning(
                            "[*] Auto-recovery: restarting UERANSIM UEs to recover dead interface(s) (Attempt %d/%d)...",
                            restart_attempt,
                            max_restarts,
                        )
                    if switch_ueransim_split(wl, p_info, script_dir):
                        await asyncio.sleep(4.0)
                        if args.auto_detect_tuns:
                            detected_gnb2, detected_gnb3 = discover_tun_interfaces()
                            gnb2_tuns = detected_gnb2
                            gnb3_tuns = detected_gnb3

                logger.info(
                    "Deploying %d UEs: %d assigned to gnb-2, %d assigned to gnb-3",
                    wl,
                    gnb2_ues,
                    gnb3_ues,
                )

                async with AsyncExitStack() as phase_stack:
                    session_gnb2_pool: list[tuple[aiohttp.ClientSession, dict[str, str] | None]] = []
                    if gnb2_tuns:
                        for t in gnb2_tuns:
                            conn = create_bound_connector(t.get("ip") or None, t.get("iface") or None)
                            sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                            session_gnb2_pool.append((sess, t))
                    else:
                        conn = create_bound_connector(None, None)
                        sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                        session_gnb2_pool.append((sess, None))

                    session_gnb3_pool: list[tuple[aiohttp.ClientSession, dict[str, str] | None]] = []
                    if gnb3_tuns:
                        for t in gnb3_tuns:
                            conn = create_bound_connector(t.get("ip") or None, t.get("iface") or None)
                            sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                            session_gnb3_pool.append((sess, t))
                    else:
                        conn = create_bound_connector(None, None)
                        sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                        session_gnb3_pool.append((sess, None))

                    # Pre-phase UE health check
                    gnb2_unreachable_ues = 0
                    gnb3_unreachable_ues = 0
                    unreachable_ue_ips: list[str] = []
                    if args.health_check:
                        p2_checks = [check_tun_health(sess, gnb2_models_url, retries=args.health_retries) for sess, _ in session_gnb2_pool]
                        p3_checks = [check_tun_health(sess, gnb3_models_url, retries=args.health_retries) for sess, _ in session_gnb3_pool]
                        h_results_p2 = await asyncio.gather(*p2_checks)
                        h_results_p3 = await asyncio.gather(*p3_checks)

                        healthy_p2 = []
                        dead_p2 = []
                        for (sess, t_info), (ok, err) in zip(session_gnb2_pool, h_results_p2):
                            if ok:
                                healthy_p2.append((sess, t_info))
                            else:
                                dead_p2.append((sess, t_info, "gnb-2", err))

                        healthy_p3 = []
                        dead_p3 = []
                        for (sess, t_info), (ok, err) in zip(session_gnb3_pool, h_results_p3):
                            if ok:
                                healthy_p3.append((sess, t_info))
                            else:
                                dead_p3.append((sess, t_info, "gnb-3", err))

                        dead_all = dead_p2 + dead_p3

                        # If dead UEs were found and we have restart attempts remaining, retry full auto-switch
                        if dead_all and restart_attempt < max_restarts:
                            logger.warning(
                                "[!] Health check detected %d unreachable UE TUN(s). Re-initializing UERANSIM to recover...",
                                len(dead_all),
                            )
                            continue

                        gnb2_unreachable_ues = len(dead_p2)
                        gnb3_unreachable_ues = len(dead_p3)
                        unreachable_ue_ips = [
                            (t.get("ip") if t else "unbound")
                            for _, t, _, _ in dead_all
                            if (t and t.get("ip")) or not t
                        ]

                        if dead_all:
                            table_lines = [
                                "\n" + "=" * 80,
                                f"  [WARNING] Unreachable UE TUN Interfaces in Phase {p_info['phase']} ({p_info['split_str']})",
                                f"  {'IFACE':<15} {'IP':<18} {'TARGET':<10} {'LAST ERROR'}",
                                "  " + "-" * 76,
                            ]
                            for _, t, tgt, err in dead_all:
                                iface = t.get("iface", "unbound") if t else "unbound"
                                ip = t.get("ip", "none") if t else "none"
                                table_lines.append(f"  {iface:<15} {ip:<18} {tgt:<10} {err}")
                            table_lines.append("=" * 80)
                            logger.warning("\n".join(table_lines))

                            if args.fail_on_unreachable:
                                logger.error("Aborting run due to --fail-on-unreachable (%d dead UEs)", len(dead_all))
                                sys.exit(1)

                            session_gnb2_pool = healthy_p2
                            session_gnb3_pool = healthy_p3
                            logger.warning(
                                "Dropped %d dead TUN(s) for phase %s. Active TUNs: gnb-2=%d, gnb-3=%d. Worker count per TUN changes.",
                                len(dead_all),
                                p_info["phase"],
                                len(session_gnb2_pool),
                                len(session_gnb3_pool),
                            )

                            if not session_gnb2_pool and gnb2_ues > 0:
                                logger.warning("All gnb-2 TUNs dead; falling back to unbound session for gnb-2 workers")
                                conn = create_bound_connector(None, None)
                                sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                                session_gnb2_pool.append((sess, None))

                            if not session_gnb3_pool and gnb3_ues > 0:
                                logger.warning("All gnb-3 TUNs dead; falling back to unbound session for gnb-3 workers")
                                conn = create_bound_connector(None, None)
                                sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                                session_gnb3_pool.append((sess, None))
                        elif restart_attempt > 0:
                            logger.info("[✓] All UEs successfully verified healthy after restart recovery!")
                            logger.warning("All gnb-3 TUNs dead; falling back to unbound session for gnb-3 workers")
                            conn = create_bound_connector(None, None)
                            sess = await phase_stack.enter_async_context(aiohttp.ClientSession(connector=conn))
                            session_gnb3_pool.append((sess, None))

                if gnb2_tuns:
                    mapping_type2 = "1:1 dedicated" if gnb2_ues <= len(session_gnb2_pool) else f"shared round-robin ({gnb2_ues} workers on {len(session_gnb2_pool)} TUNs)"
                    logger.info("  gnb-2 TUN bindings: %s (Available: %s)", mapping_type2, [t['iface'] for _, t in session_gnb2_pool if t])
                if gnb3_tuns:
                    mapping_type3 = "1:1 dedicated" if gnb3_ues <= len(session_gnb3_pool) else f"shared round-robin ({gnb3_ues} workers on {len(session_gnb3_pool)} TUNs)"
                    logger.info("  gnb-3 TUN bindings: %s (Available: %s)", mapping_type3, [t['iface'] for _, t in session_gnb3_pool if t])

                # Network-path probes
                gnb2_probe_p50_ms = None
                gnb2_probe_p90_ms = None
                gnb3_probe_p50_ms = None
                gnb3_probe_p90_ms = None
                if args.probe_count > 0:
                    probe_tasks = []
                    for sess, t_info in session_gnb2_pool:
                        iface = t_info.get("iface", "") if t_info else ""
                        ip = t_info.get("ip", "") if t_info else ""
                        probe_tasks.append(
                            probe_tun(
                                session=sess,
                                models_url=gnb2_models_url,
                                probe_count=args.probe_count,
                                phase=p_info["phase"],
                                split_str=p_info["split_str"],
                                workload_ue=wl,
                                target_gnb="gnb-2",
                                ue_ip=ip,
                                iface=iface,
                            )
                        )
                    for sess, t_info in session_gnb3_pool:
                        iface = t_info.get("iface", "") if t_info else ""
                        ip = t_info.get("ip", "") if t_info else ""
                        probe_tasks.append(
                            probe_tun(
                                session=sess,
                                models_url=gnb3_models_url,
                                probe_count=args.probe_count,
                                phase=p_info["phase"],
                                split_str=p_info["split_str"],
                                workload_ue=wl,
                                target_gnb="gnb-3",
                                ue_ip=ip,
                                iface=iface,
                            )
                        )
                    nested_probes = await asyncio.gather(*probe_tasks)
                    phase_probes = [p for sub in nested_probes for p in sub]
                    with open(probes_jsonl_path, "a", encoding="utf-8") as pf:
                        for p in phase_probes:
                            pf.write(json.dumps(p) + "\n")

                    gnb2_lats = [p["latency_ms"] for p in phase_probes if p["target_gnb"] == "gnb-2" and p["ok"]]
                    gnb3_lats = [p["latency_ms"] for p in phase_probes if p["target_gnb"] == "gnb-3" and p["ok"]]
                    if gnb2_lats:
                        gnb2_probe_p50_ms = round(float(np.percentile(gnb2_lats, 50)), 2)
                        gnb2_probe_p90_ms = round(float(np.percentile(gnb2_lats, 90)), 2)
                    if gnb3_lats:
                        gnb3_probe_p50_ms = round(float(np.percentile(gnb3_lats, 50)), 2)
                        gnb3_probe_p90_ms = round(float(np.percentile(gnb3_lats, 90)), 2)

                # Prewarm
                if args.prewarm:
                    prewarm_payload = build_chat_payload(
                        model=args.model,
                        prompt_type="short",
                        max_tokens=1,
                        min_tokens=1,
                        temperature=args.temperature,
                    )
                    pw_tasks = []
                    for sess, t_info in session_gnb2_pool:
                        ip = t_info.get("ip", "") if t_info else "10.63.1.101"
                        pw_tasks.append(
                            send_streaming_request(
                                session=sess,
                                url=gnb2_url,
                                payload=prewarm_payload,
                                req_id=0,
                                workload_ue=wl,
                                phase=p_info["phase"],
                                split_str=p_info["split_str"],
                                mode=args.mode,
                                target_gnb="gnb-2",
                                ue_ip=ip,
                                is_warmup=True,
                                timeout_sec=5.0,
                            )
                        )
                    for sess, t_info in session_gnb3_pool:
                        ip = t_info.get("ip", "") if t_info else "10.64.1.101"
                        pw_tasks.append(
                            send_streaming_request(
                                session=sess,
                                url=gnb3_url,
                                payload=prewarm_payload,
                                req_id=0,
                                workload_ue=wl,
                                phase=p_info["phase"],
                                split_str=p_info["split_str"],
                                mode=args.mode,
                                target_gnb="gnb-3",
                                ue_ip=ip,
                                is_warmup=True,
                                timeout_sec=5.0,
                            )
                        )
                    if pw_tasks:
                        await asyncio.gather(*pw_tasks, return_exceptions=True)
                        logger.info("Pre-warmed %d worker TUN session(s)", len(pw_tasks))

                # Scrape vLLM Prometheus metrics before phase load
                m_before = None
                if args.vllm_metrics_url:
                    m_before = await scrape_prometheus_metrics(args.vllm_metrics_url)

                phase_records: list[RequestRecord] = []
                stop_event = asyncio.Event()

                tasks = []
                # Launch gnb-2 UE workers
                for i in range(gnb2_ues):
                    sess, t_info = session_gnb2_pool[i % len(session_gnb2_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.63.1.{101 + i}"
                    origin_iface = t_info.get("iface", "") if t_info else ""
                    t = asyncio.create_task(
                        run_ue_worker(
                            worker_id=i,
                            session=sess,
                            url=gnb2_url,
                            payload=chat_payload,
                            workload_ue=wl,
                            phase=p_info["phase"],
                            split_str=p_info["split_str"],
                            mode=args.mode,
                            target_gnb="gnb-2",
                            ue_ip=ue_ip,
                            stop_event=stop_event,
                            results_list=phase_records,
                            req_counter=req_counter,
                            slo_threshold_ms=args.slo_threshold_ms,
                            warmup_count=args.warmup,
                            origin_iface=origin_iface,
                            think_time_dist=args.think_time_dist,
                            think_time_mean_ms=args.think_time_mean_ms,
                            start_jitter_ms=args.start_jitter_ms,
                            output_len_range=output_len_range,
                        )
                    )
                    tasks.append(t)

                # Launch gnb-3 UE workers
                for j in range(gnb3_ues):
                    sess, t_info = session_gnb3_pool[j % len(session_gnb3_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.64.1.{101 + j}"
                    origin_iface = t_info.get("iface", "") if t_info else ""
                    t = asyncio.create_task(
                        run_ue_worker(
                            worker_id=gnb2_ues + j,
                            session=sess,
                            url=gnb3_url,
                            payload=chat_payload,
                            workload_ue=wl,
                            phase=p_info["phase"],
                            split_str=p_info["split_str"],
                            mode=args.mode,
                            target_gnb="gnb-3",
                            ue_ip=ue_ip,
                            stop_event=stop_event,
                            results_list=phase_records,
                            req_counter=req_counter,
                            slo_threshold_ms=args.slo_threshold_ms,
                            warmup_count=args.warmup,
                            origin_iface=origin_iface,
                            think_time_dist=args.think_time_dist,
                            think_time_mean_ms=args.think_time_mean_ms,
                            start_jitter_ms=args.start_jitter_ms,
                            output_len_range=output_len_range,
                        )
                    )
                    tasks.append(t)

                # Run phase for specified duration
                phase_start = time.time()
                while time.time() - phase_start < args.phase_duration:
                    await asyncio.sleep(1.0)
                    elapsed = time.time() - phase_start
                    curr_done = len([r for r in phase_records if not r.is_warmup])
                    sys.stdout.write(
                        f"\r  [{p_info['phase']} Progress: {elapsed:.0f}/{args.phase_duration:.0f}s] Completed requests: {curr_done}"
                    )
                    sys.stdout.flush()

                # Signal workers to finish current requests
                stop_event.set()
                print("")
                await asyncio.gather(*tasks, return_exceptions=True)

                # Scrape vLLM Prometheus metrics after phase load
                server_metrics = {}
                if args.vllm_metrics_url:
                    m_after = await scrape_prometheus_metrics(args.vllm_metrics_url)
                    server_metrics["server_ttft_mean_ms"] = compute_metric_mean_ms(m_before, m_after, "vllm:time_to_first_token_seconds")
                    server_metrics["server_queue_mean_ms"] = compute_metric_mean_ms(m_before, m_after, "vllm:request_queue_time_seconds")
                    server_metrics["server_e2e_mean_ms"] = compute_metric_mean_ms(m_before, m_after, "vllm:e2e_request_latency_seconds")
                    server_metrics["server_itl_mean_ms"] = compute_itl_mean_ms(m_before, m_after)

                # Compute statistics for this phase
                stats = compute_phase_stats(
                    records=phase_records,
                    workload_ue=wl,
                    phase=p_info["phase"],
                    split_str=p_info["split_str"],
                    mode=args.mode,
                    slo_threshold_ms=args.slo_threshold_ms,
                    ttft_slo_ms=args.ttft_slo_ms,
                    gnb2_unreachable_ues=gnb2_unreachable_ues,
                    gnb3_unreachable_ues=gnb3_unreachable_ues,
                    unreachable_ue_ips=unreachable_ue_ips,
                    gnb2_probe_p50_ms=gnb2_probe_p50_ms,
                    gnb2_probe_p90_ms=gnb2_probe_p90_ms,
                    gnb3_probe_p50_ms=gnb3_probe_p50_ms,
                    gnb3_probe_p90_ms=gnb3_probe_p90_ms,
                    server_metrics=server_metrics,
                    network_label=args.network_label,
                    run_name=args.run_name,
                )
                print_phase_result(stats, slo_ms=args.slo_threshold_ms)

                all_phase_summaries.append(stats)
                all_raw_records.extend(phase_records)

                # Save incremental results after each phase
                save_summary_csv(csv_path, [stats], append=True)

            # Cooldown between phases if requested
            if args.cooldown > 0:
                logger.info("Phase cooldown: resting %.1fs before next phase...", args.cooldown)
                await asyncio.sleep(args.cooldown)

    # Write full JSON summary
    summary_data = {
        "timestamp": time.time(),
        "config": vars(args),
        "phases": all_phase_summaries,
    }
    save_summary_json(json_path, summary_data)

    # Write per-request JSONL trace for detailed audit
    raw_jsonl_path = out_dir / f"requests_{args.mode}_{suite_ts}.jsonl"
    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        for r in all_raw_records:
            f.write(json.dumps(r.to_dict()) + "\n")
    logger.info("Raw request logs written to: %s", raw_jsonl_path)
    logger.info("Hypothesis load testing completed successfully!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="5G MEC Multi-UE Mobility Traffic Split Load Generator"
    )
    parser.add_argument(
        "--mode",
        choices=["static", "baseline", "proposed", "gpu_hpa", "adaptive"],
        default="static",
        help="Experiment approach mode under evaluation (default: 'static')",
    )
    parser.add_argument(
        "--workloads",
        default="10,20,50",
        help="Comma-separated concurrent UE workloads, e.g. '20' or '10,20,50' (default: '10,20,50')",
    )
    parser.add_argument(
        "--phase-duration",
        type=float,
        default=60.0,
        help="Dwell duration in seconds per mobility split phase t1..t4 (default: 60.0)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Rest interval in seconds between phases (default: 5.0)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of initial warmup requests per UE worker (default: 2)",
    )
    parser.add_argument(
        "--slo-threshold-ms",
        type=float,
        default=3000.0,
        help="Target P90 latency SLO threshold in ms (default: 3000.0 ms)",
    )
    parser.add_argument(
        "--ttft-slo-ms",
        type=float,
        default=None,
        help="Target TTFT latency SLO threshold in ms (default: None)",
    )
    default_endpoint = "http://10.34.211.196:30090/v1/chat/completions"
    parser.add_argument(
        "--vllm-url",
        default=default_endpoint,
        help="Unified target endpoint URL for vLLM (default: http://10.34.211.196:30090/v1/chat/completions)",
    )
    parser.add_argument(
        "--gnb2-url",
        default=None,
        help="Target endpoint URL for gnb-2 UEs (default: same as --vllm-url)",
    )
    parser.add_argument(
        "--gnb3-url",
        default=None,
        help="Target endpoint URL for gnb-3 UEs (default: same as --vllm-url)",
    )
    parser.add_argument(
        "--gnb2-bind-ip",
        default=None,
        help="Optional local source IP(s) to bind for gnb-2 UEs (e.g., 10.63.1.2 or comma-separated)",
    )
    parser.add_argument(
        "--gnb3-bind-ip",
        default=None,
        help="Optional local source IP(s) to bind for gnb-3 UEs (e.g., 10.64.1.2 or comma-separated)",
    )
    parser.add_argument(
        "--gnb2-bind-iface",
        default=None,
        help="Optional interface name(s) to bind for gnb-2 UEs (e.g., uesimtun0 or comma-separated)",
    )
    parser.add_argument(
        "--gnb3-bind-iface",
        default=None,
        help="Optional interface name(s) to bind for gnb-3 UEs (e.g., uesimtun1 or comma-separated)",
    )
    parser.add_argument(
        "--auto-detect-tuns",
        action="store_true",
        default=True,
        help="Auto-detect uesimtun* interfaces and partition them into gnb-2 and gnb-3 pools (default: True)",
    )
    parser.add_argument(
        "--no-auto-detect-tuns",
        dest="auto_detect_tuns",
        action="store_false",
        help="Disable auto-detection of uesimtun* interfaces",
    )
    parser.add_argument(
        "--auto-switch-ues",
        action="store_true",
        default=False,
        help="Automatically invoke 'sudo ./run-multi-ue.sh start <count> --split <ratio>' before each mobility split phase",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Alias for --vllm-url",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-AWQ",
        help="LLM model identifier (default: Qwen/Qwen3-4B-AWQ)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max output tokens per completion request (default: 128)",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=120,
        help="Min output tokens enforced in request (default: 120)",
    )
    parser.add_argument(
        "--output-len-range",
        default=None,
        help="Uniform random token output length range MIN:MAX per request (default: None)",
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
        help="Max random initial delay in milliseconds per worker (default: 0.0)",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        default=True,
        help="Pre-phase UE reachability health check (default: True)",
    )
    parser.add_argument(
        "--no-health-check",
        dest="health_check",
        action="store_false",
        help="Disable pre-phase UE health check",
    )
    parser.add_argument(
        "--health-retries",
        type=int,
        default=5,
        help="Number of retries for pre-phase UE health check (default: 5)",
    )
    parser.add_argument(
        "--fail-on-unreachable",
        action="store_true",
        default=False,
        help="Abort run if any UE is unreachable during health check (default: False)",
    )
    parser.add_argument(
        "--restart-on-unreachable",
        action="store_true",
        default=True,
        help="Automatically restart UERANSIM UEs if dead TUNs are detected during health check (default: True)",
    )
    parser.add_argument(
        "--no-restart-on-unreachable",
        dest="restart_on_unreachable",
        action="store_false",
        help="Disable automatic UE restart on unreachable TUNs",
    )
    parser.add_argument(
        "--max-ue-restarts",
        type=int,
        default=2,
        help="Max automatic UE restart recovery attempts per phase if dead TUNs are found (default: 2)",
    )
    parser.add_argument(
        "--prewarm",
        action="store_true",
        default=True,
        help="Send 1 non-recorded completion with max_tokens=1 per worker-TUN before phase (default: True)",
    )
    parser.add_argument(
        "--no-prewarm",
        dest="prewarm",
        action="store_false",
        help="Disable pre-phase prewarm completion request",
    )
    parser.add_argument(
        "--probe-count",
        type=int,
        default=10,
        help="Number of sequential GET /v1/models probes per TUN before load (default: 10, 0 disables)",
    )
    parser.add_argument(
        "--vllm-metrics-url",
        default=None,
        help="Prometheus text metrics endpoint URL for vLLM (default: None)",
    )
    parser.add_argument(
        "--network-label",
        default="unknown",
        help="Network medium label, e.g. wifi, lan (default: 'unknown')",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run identifier; writes outputs into <output-dir>/<run-name>/ (default: None)",
    )
    parser.add_argument(
        "--prompt-type",
        choices=["standard", "short"],
        default="standard",
        help="Prompt length preset (default: 'standard')",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--output-dir",
        default="results/mobility_hypothesis",
        help="Relative output directory for test results (default: results/mobility_hypothesis)",
    )
    parser.add_argument(
        "--save-csv",
        default="hypothesis_summary.csv",
        help="CSV filename for phase metrics (default: hypothesis_summary.csv)",
    )
    parser.add_argument(
        "--save-json",
        default="hypothesis_summary.json",
        help="JSON filename for phase metrics (default: hypothesis_summary.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_experiment_suite(args))
    except KeyboardInterrupt:
        logger.warning("\n[INTERRUPTED] Experiment stopped by user.")


if __name__ == "__main__":
    main()
