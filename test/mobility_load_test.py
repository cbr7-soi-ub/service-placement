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
) -> None:
    """Continuous closed-loop UE worker issuing requests until phase completion."""
    # Warmup requests
    for _ in range(warmup_count):
        if stop_event.is_set():
            return
        req_counter[0] += 1
        rid = req_counter[0]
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
        )
        results_list.append(rec)
        await asyncio.sleep(0.1)

    # Steady state loop
    while not stop_event.is_set():
        req_counter[0] += 1
        rid = req_counter[0]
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
            is_warmup=False,
        )
        results_list.append(rec)
        await asyncio.sleep(0.01)


def compute_phase_stats(
    records: list[RequestRecord],
    workload_ue: int,
    phase: str,
    split_str: str,
    mode: str,
    slo_threshold_ms: float = 3000.0,
) -> dict[str, Any]:
    """Aggregate statistics for a completed phase."""
    steady = [r for r in records if (not r.is_warmup) and r.http_status == 200]
    all_steady = [r for r in records if not r.is_warmup]
    total_count = len(all_steady)
    success_count = len(steady)
    failed_count = total_count - success_count

    if not steady:
        return {
            "mode": mode,
            "workload_ue": workload_ue,
            "phase": phase,
            "split_str": split_str,
            "total_count": total_count,
            "success_count": 0,
            "failed_count": failed_count,
            "rate_rps": 0.0,
            "rate_tok_per_sec": 0.0,
            "rtt_mean": 0.0,
            "rtt_p50": 0.0,
            "rtt_p90": 0.0,
            "rtt_p99": 0.0,
            "ttft_p90": 0.0,
            "slo_violations": 0,
            "slo_violation_pct": 100.0 if total_count > 0 else 0.0,
            "gnb2_requests": 0,
            "gnb3_requests": 0,
        }

    rtts = np.array([r.rtt_ms for r in steady])
    ttfts = np.array([r.ttft_ms for r in steady])
    total_tokens = sum(r.tokens_produced for r in steady)
    start_ts = min(r.start_time for r in steady)
    end_ts = max(r.end_time for r in steady)
    duration_s = max(1.0, end_ts - start_ts)

    slo_violations = sum(1 for r in steady if r.rtt_ms > slo_threshold_ms)
    slo_violation_pct = (slo_violations / success_count) * 100.0

    gnb2_reqs = sum(1 for r in steady if r.target_gnb == "gnb-2")
    gnb3_reqs = sum(1 for r in steady if r.target_gnb == "gnb-3")

    return {
        "mode": mode,
        "workload_ue": workload_ue,
        "phase": phase,
        "split_str": split_str,
        "total_count": total_count,
        "success_count": success_count,
        "failed_count": failed_count,
        "duration_s": round(duration_s, 2),
        "rate_rps": round(success_count / duration_s, 2),
        "rate_tok_per_sec": round(total_tokens / duration_s, 2),
        "rtt_mean": round(float(np.mean(rtts)), 1),
        "rtt_p50": round(float(np.percentile(rtts, 50)), 1),
        "rtt_p90": round(float(np.percentile(rtts, 90)), 1),
        "rtt_p99": round(float(np.percentile(rtts, 99)), 1),
        "ttft_p90": round(float(np.percentile(ttfts, 90)), 1),
        "slo_violations": slo_violations,
        "slo_violation_pct": round(slo_violation_pct, 1),
        "gnb2_requests": gnb2_reqs,
        "gnb3_requests": gnb3_reqs,
    }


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
    ]

    mode_flag = "a" if append else "w"
    with open(csv_path, mode_flag, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists or not append:
            writer.writeheader()
        for stat in phase_stats:
            row = {k: stat.get(k, "") for k in fieldnames}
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
    print("-" * 80 + "\n")


async def run_experiment_suite(args: argparse.Namespace) -> None:
    """Run full hypothesis evaluation across workloads and mobility phases."""
    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = script_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / args.save_csv
    json_path = out_dir / args.save_json

    workloads = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]

    # Resolve target endpoints
    # By default, all UEs hit the single vLLM endpoint on gnb-2 (10.34.211.196:30090)
    vllm_target = args.url or args.vllm_url or "http://10.34.211.196:30090/v1/chat/completions"
    gnb2_url = args.gnb2_url or vllm_target
    gnb3_url = args.gnb3_url or vllm_target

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

            # Auto-switch UERANSIM UEs if requested
            if args.auto_switch_ues:
                logger.info("Auto-switch enabled: reconfiguring UERANSIM UE split to %s for %d UEs...", p_info["split_str"], wl)
                if switch_ueransim_split(wl, p_info, script_dir):
                    await asyncio.sleep(4.0)
                    if args.auto_detect_tuns:
                        detected_gnb2, detected_gnb3 = discover_tun_interfaces()
                        gnb2_tuns = detected_gnb2
                        gnb3_tuns = detected_gnb3

            # Partition UEs between gnb-2 and gnb-3 according to split ratio
            gnb2_ratio = p_info["gnb2_pct"] / 100.0
            gnb2_ues = max(1, round(wl * gnb2_ratio)) if wl > 1 else (1 if p_info["gnb2_pct"] >= 50 else 0)
            gnb3_ues = wl - gnb2_ues
            if gnb3_ues < 0:
                gnb3_ues = 0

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

                if gnb2_tuns:
                    mapping_type2 = "1:1 dedicated" if gnb2_ues <= len(session_gnb2_pool) else f"shared round-robin ({gnb2_ues} workers on {len(session_gnb2_pool)} TUNs)"
                    logger.info("  gnb-2 TUN bindings: %s (Available: %s)", mapping_type2, [t['iface'] for _, t in session_gnb2_pool if t])
                if gnb3_tuns:
                    mapping_type3 = "1:1 dedicated" if gnb3_ues <= len(session_gnb3_pool) else f"shared round-robin ({gnb3_ues} workers on {len(session_gnb3_pool)} TUNs)"
                    logger.info("  gnb-3 TUN bindings: %s (Available: %s)", mapping_type3, [t['iface'] for _, t in session_gnb3_pool if t])

                phase_records: list[RequestRecord] = []
                stop_event = asyncio.Event()

                tasks = []
                # Launch gnb-2 UE workers
                for i in range(gnb2_ues):
                    sess, t_info = session_gnb2_pool[i % len(session_gnb2_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.63.1.{101 + i}"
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
                        )
                    )
                    tasks.append(t)

                # Launch gnb-3 UE workers
                for j in range(gnb3_ues):
                    sess, t_info = session_gnb3_pool[j % len(session_gnb3_pool)]
                    ue_ip = t_info.get("ip") if (t_info and t_info.get("ip")) else f"10.64.1.{101 + j}"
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

                # Compute statistics for this phase
                stats = compute_phase_stats(
                    records=phase_records,
                    workload_ue=wl,
                    phase=p_info["phase"],
                    split_str=p_info["split_str"],
                    mode=args.mode,
                    slo_threshold_ms=args.slo_threshold_ms,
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
    ts = int(time.time())
    raw_jsonl_path = out_dir / f"requests_{args.mode}_{ts}.jsonl"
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
