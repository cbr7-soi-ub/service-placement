#!/usr/bin/env python3
"""Comprehensive 5G MEC Propagation Delay Benchmark & Telemetry Harness.

Features:
  1. Interleaved rounds with N >= 30 per target, reporting Median, P95, P99, and Mean.
  2. Concurrent background probes during every request:
     - Ping to Wi-Fi / physical local gateway.
     - Ping through the 5G UE tunnel to UPF.
  3. Automatic spike tagging:
     - "server" (vLLM compute/queue delay)
     - "5g_tunnel" (radio slot scheduling / GTP-U queue delay)
     - "wifi_local" (physical Wi-Fi / host LAN jitter)
     - "normal"
  4. Prometheus resource telemetry logging (GPU util, VRAM, CPU, RAM) per run.
  5. Timestamped logging to `test/results/propagation_delay/<timestamp>/`:
     - runs.jsonl
     - summary.json
     - report.txt
     - summary_chart.png
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_NAMESPACE = "services"
DEFAULT_MODEL = "Qwen/Qwen3-4B-AWQ"
DEFAULT_PROMPT = "Explain in one concise sentence the role of a 5G User Plane Function at the network edge."
NODEPORT_DEFAULT = 30090
DEFAULT_PROM_URL = "http://10.34.211.194:30990"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results" / "propagation_delay"

DEFAULT_NODE_MAP = {
    "gnb-2": "10.34.211.196",
    "gnb2": "10.34.211.196",
    "gnb-3": "10.34.211.197",
    "gnb3": "10.34.211.197",
    "gnb1": "10.34.211.157",
    "gnb-1": "10.34.211.157",
    "core-5g": "10.34.211.194",
    "core": "10.34.211.194",
}

# Known UPF gateway IPs for 5G tunnels
KNOWN_TUNNEL_GWS = {
    "10.63.1.": "10.63.1.1",     # gnb-2 UPF
    "10.64.1.": "10.64.1.1",     # gnb-3 UPF
    "172.16.45.": "172.16.45.1", # Core UPF (embb)
    "172.16.48.": "172.16.48.1", # Edge UPF (mec)
}


# ==============================================================================
# 1. NETWORK & PROMETHEUS HELPERS
# ==============================================================================

def detect_default_gateway() -> Optional[str]:
    """Detect default physical/Wi-Fi gateway from system routing table."""
    try:
        res = subprocess.run(["ip", "route", "show", "default"], stdout=subprocess.PIPE, text=True, timeout=1.0)
        for line in res.stdout.splitlines():
            parts = line.split()
            if "via" in parts:
                idx = parts.index("via")
                if idx + 1 < len(parts):
                    return parts[idx + 1]
    except Exception:
        pass
    return None


def detect_tunnel_gateway(ue_ip: Optional[str] = None) -> Optional[str]:
    """Detect 5G UPF tunnel gateway from UE IP or routing table."""
    if ue_ip:
        for prefix, gw in KNOWN_TUNNEL_GWS.items():
            if ue_ip.startswith(prefix):
                return gw

    try:
        res = subprocess.run(["ip", "route"], stdout=subprocess.PIPE, text=True, timeout=1.0)
        for line in res.stdout.splitlines():
            if "uesimtun" in line or "ogstun" in line:
                for prefix, gw in KNOWN_TUNNEL_GWS.items():
                    if prefix in line:
                        return gw
    except Exception:
        pass
    return None


def ping_host(host: Optional[str], interface: Optional[str] = None, timeout_sec: float = 1.0) -> Optional[float]:
    """Send a single ICMP ping and return round-trip latency in milliseconds."""
    if not host:
        return None

    cmd = ["ping", "-c", "1", "-W", str(max(1, int(timeout_sec)))]
    if interface:
        cmd.extend(["-I", interface])
    cmd.append(host)

    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_sec + 0.3)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if "time=" in line:
                    match = re.search(r"time=([\d\.]+)", line)
                    if match:
                        return float(match.group(1))
    except Exception:
        pass
    return None


def get_node_telemetry(node_name: str, prom_url: str = DEFAULT_PROM_URL) -> Dict[str, Optional[float]]:
    """Query Prometheus for node-level GPU/VRAM/CPU/RAM metrics."""
    # Normalize node name for recording rules
    normalized = "core-5g" if node_name in ("core", "core-5g") else node_name
    queries = {
        "gpu_util_pct": f'node:gpu_utilization:percent{{node="{normalized}"}}',
        "vram_used_gb": f'node:vram_gb:used{{node="{normalized}"}}',
        "cpu_used_cores": f'node:cpu_cores:used{{node="{normalized}"}}',
        "ram_used_gb": f'node:memory_gb:used{{node="{normalized}"}}',
    }
    telemetry: Dict[str, Optional[float]] = {}
    for key, q in queries.items():
        try:
            url = f"{prom_url}/api/v1/query?query={urllib.parse.quote(q)}"
            req = urllib.request.Request(url, headers={"User-Agent": "5G-Probe/1.0"})
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                data = json.loads(resp.read().decode())
                res = data.get("data", {}).get("result", [])
                if res:
                    telemetry[key] = round(float(res[0]["value"][1]), 3)
                else:
                    telemetry[key] = None
        except Exception:
            telemetry[key] = None
    return telemetry


# ==============================================================================
# 2. VLLM EXECUTION & CONCURRENT PROBING
# ==============================================================================

def execute_vllm_request(
    url: str,
    payload: Dict[str, Any],
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Execute a single HTTP request to vLLM and return timing and metrics."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path or "/v1/chat/completions"

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body_bytes)),
        "User-Agent": "5G-MEC-Benchmark/1.0",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
    t0_dispatch = time.perf_counter()
    conn.request("POST", path, body=body_bytes, headers=headers)
    response = conn.getresponse()
    t_first_byte = time.perf_counter()
    raw_resp_data = response.read()
    t_complete = time.perf_counter()
    conn.close()

    total_rtt_ms = (t_complete - t0_dispatch) * 1000.0
    ttfb_ms = (t_first_byte - t0_dispatch) * 1000.0

    if response.status != 200:
        return {
            "status_code": response.status,
            "success": False,
            "client_rtt_ms": round(total_rtt_ms, 3),
            "client_ttfb_ms": round(ttfb_ms, 3),
            "error": f"HTTP {response.status}: {raw_resp_data.decode('utf-8', errors='replace')[:150]}",
        }

    try:
        resp_json = json.loads(raw_resp_data.decode("utf-8"))
    except Exception as exc:
        return {
            "status_code": response.status,
            "success": False,
            "client_rtt_ms": round(total_rtt_ms, 3),
            "error": f"JSON decode failed: {exc}",
        }

    vllm_metrics = resp_json.get("metrics") or {}
    usage = resp_json.get("usage") or {}

    server_ttft_ms = vllm_metrics.get("time_to_first_token_ms")
    server_gen_ms = vllm_metrics.get("generation_time_ms")
    server_queue_ms = vllm_metrics.get("queue_time_ms")
    server_tps = vllm_metrics.get("tokens_per_second")

    net_overhead_ms = None
    if server_ttft_ms is not None and server_gen_ms is not None:
        net_overhead_ms = max(0.0, total_rtt_ms - (server_ttft_ms + server_gen_ms))

    completion_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    tpot_ms = (server_gen_ms / max(1, completion_tokens - 1)) if server_gen_ms and completion_tokens > 1 else None

    return {
        "status_code": response.status,
        "success": True,
        "client_rtt_ms": round(total_rtt_ms, 3),
        "client_ttfb_ms": round(ttfb_ms, 3),
        "server_ttft_ms": round(server_ttft_ms, 3) if server_ttft_ms is not None else None,
        "server_gen_ms": round(server_gen_ms, 3) if server_gen_ms is not None else None,
        "server_queue_ms": round(server_queue_ms, 3) if server_queue_ms is not None else None,
        "server_tokens_per_sec": round(server_tps, 2) if server_tps is not None else None,
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "est_network_overhead_ms": round(net_overhead_ms, 3) if net_overhead_ms is not None else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def execute_run_with_probes(
    target_info: Dict[str, Any],
    payload: Dict[str, Any],
    wifi_gw: Optional[str],
    tunnel_gw: Optional[str],
    prom_url: str,
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Execute vLLM request concurrently with background Wi-Fi and 5G tunnel pings."""
    url = target_info["url"]
    node_name = target_info["node"]
    ue_ip = target_info.get("ue_ip")

    # Run vLLM request and background ping probes in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        fut_vllm = executor.submit(execute_vllm_request, url, payload, timeout_sec)
        fut_wifi = executor.submit(ping_host, wifi_gw, None, 1.2)
        fut_tunnel = executor.submit(ping_host, tunnel_gw, None, 1.2)

        vllm_res = fut_vllm.result()
        wifi_ping = fut_wifi.result()
        tunnel_ping = fut_tunnel.result()

    # Query Prometheus telemetry for target node
    prom_metrics = get_node_telemetry(node_name, prom_url)

    result = dict(vllm_res)
    result["target"] = target_info["name"]
    result["target_node"] = node_name
    result["target_url"] = url
    result["ue_ip"] = ue_ip
    result["wifi_gw_ping_ms"] = wifi_ping
    result["tunnel_gw_ping_ms"] = tunnel_ping
    result["telemetry"] = prom_metrics
    result["timestamp"] = datetime.now().isoformat()
    return result


# ==============================================================================
# 3. SPIKE CLASSIFICATION & STATISTICAL REPORTING
# ==============================================================================

def classify_spikes(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tag each run as 'normal', 'server', '5g_tunnel', or 'wifi_local' based on telemetry."""
    valid_runs = [r for r in runs if r.get("success")]
    if not valid_runs:
        return runs

    rtts = [r["client_rtt_ms"] for r in valid_runs]
    med_rtt = float(np.median(rtts))
    std_rtt = float(np.std(rtts))
    rtt_threshold = med_rtt + max(25.0, 1.5 * std_rtt)

    gens = [r["server_gen_ms"] for r in valid_runs if r.get("server_gen_ms") is not None]
    med_gen = float(np.median(gens)) if gens else 295.0

    ttfts = [r["server_ttft_ms"] for r in valid_runs if r.get("server_ttft_ms") is not None]
    med_ttft = float(np.median(ttfts)) if ttfts else 20.0

    wifi_pings = [r["wifi_gw_ping_ms"] for r in valid_runs if r.get("wifi_gw_ping_ms") is not None]
    med_wifi = float(np.median(wifi_pings)) if wifi_pings else 1.0

    tunnel_pings = [r["tunnel_gw_ping_ms"] for r in valid_runs if r.get("tunnel_gw_ping_ms") is not None]
    med_tunnel = float(np.median(tunnel_pings)) if tunnel_pings else 15.0

    for r in runs:
        if not r.get("success"):
            r["spike_tag"] = "failed"
            r["spike_reason"] = r.get("error", "HTTP error")
            continue

        rtt = r["client_rtt_ms"]
        server_comp = (r.get("server_gen_ms") or 0.0) + (r.get("server_ttft_ms") or 0.0)
        baseline_comp = med_gen + med_ttft
        wifi_ping = r.get("wifi_gw_ping_ms")
        tunnel_ping = r.get("tunnel_gw_ping_ms")
        net_overhead = r.get("est_network_overhead_ms") or 0.0

        if rtt <= rtt_threshold:
            r["spike_tag"] = "normal"
            r["spike_reason"] = "Within steady-state envelope"
        else:
            # Latency is elevated: determine root cause
            if (server_comp - baseline_comp) > 20.0:
                r["spike_tag"] = "server"
                r["spike_reason"] = f"GPU compute/TTFT surge: +{server_comp - baseline_comp:.1f}ms over baseline"
            elif wifi_ping is not None and (wifi_ping > 20.0 or (wifi_ping - med_wifi) > 15.0):
                r["spike_tag"] = "wifi_local"
                r["spike_reason"] = f"Wi-Fi/LAN gateway ping elevated ({wifi_ping:.1f}ms vs med {med_wifi:.1f}ms)"
            elif tunnel_ping is not None and (tunnel_ping > 45.0 or (tunnel_ping - med_tunnel) > 25.0):
                r["spike_tag"] = "5g_tunnel"
                r["spike_reason"] = f"5G tunnel probe spiked ({tunnel_ping:.1f}ms vs med {med_tunnel:.1f}ms)"
            elif net_overhead > 60.0:
                r["spike_tag"] = "5g_tunnel"
                r["spike_reason"] = f"5G radio/tunnel queue delay ({net_overhead:.1f}ms network overhead)"
            else:
                r["spike_tag"] = "unclassified"
                r["spike_reason"] = f"RTT elevated (+{rtt - med_rtt:.1f}ms) without single isolated probe spike"

    return runs


def compute_target_statistics(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute comprehensive percentiles (Median, P95, P99, Mean, Std) for a target's runs."""
    successful = [r for r in runs if r.get("success")]
    if not successful:
        return {"count": 0, "success_rate": 0.0}

    def _stats(values: List[float]) -> Dict[str, float]:
        arr = np.array(values, dtype=float)
        return {
            "mean": round(float(np.mean(arr)), 3),
            "std": round(float(np.std(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "min": round(float(np.min(arr)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    rtts = [r["client_rtt_ms"] for r in successful]
    ttfts = [r["server_ttft_ms"] for r in successful if r.get("server_ttft_ms") is not None]
    gens = [r["server_gen_ms"] for r in successful if r.get("server_gen_ms") is not None]
    queues = [r["server_queue_ms"] for r in successful if r.get("server_queue_ms") is not None]
    net_overheads = [r["est_network_overhead_ms"] for r in successful if r.get("est_network_overhead_ms") is not None]
    wifi_pings = [r["wifi_gw_ping_ms"] for r in successful if r.get("wifi_gw_ping_ms") is not None]
    tunnel_pings = [r["tunnel_gw_ping_ms"] for r in successful if r.get("tunnel_gw_ping_ms") is not None]

    # Spike breakdown count
    spike_counts: Dict[str, int] = {}
    for r in successful:
        tag = r.get("spike_tag", "normal")
        spike_counts[tag] = spike_counts.get(tag, 0) + 1

    # Filtered steady state (excluding tagged spikes)
    steady_runs = [r for r in successful if r.get("spike_tag") == "normal"]
    steady_stats = _stats([r["client_rtt_ms"] for r in steady_runs]) if steady_runs else None

    # Telemetry averages
    gpu_utils = [r["telemetry"]["gpu_util_pct"] for r in successful if r.get("telemetry", {}).get("gpu_util_pct") is not None]
    vram_vals = [r["telemetry"]["vram_used_gb"] for r in successful if r.get("telemetry", {}).get("vram_used_gb") is not None]
    cpu_vals = [r["telemetry"]["cpu_used_cores"] for r in successful if r.get("telemetry", {}).get("cpu_used_cores") is not None]
    ram_vals = [r["telemetry"]["ram_used_gb"] for r in successful if r.get("telemetry", {}).get("ram_used_gb") is not None]

    return {
        "total_requests": len(runs),
        "successful_requests": len(successful),
        "success_rate_pct": round((len(successful) / len(runs)) * 100.0, 2),
        "rtt_ms": _stats(rtts),
        "server_ttft_ms": _stats(ttfts) if ttfts else None,
        "server_gen_ms": _stats(gens) if gens else None,
        "server_queue_ms": _stats(queues) if queues else None,
        "net_overhead_ms": _stats(net_overheads) if net_overheads else None,
        "wifi_gw_ping_ms": _stats(wifi_pings) if wifi_pings else None,
        "tunnel_gw_ping_ms": _stats(tunnel_pings) if tunnel_pings else None,
        "spike_classification": spike_counts,
        "steady_state_rtt_ms": steady_stats,
        "node_telemetry_avg": {
            "gpu_util_pct": round(float(np.mean(gpu_utils)), 2) if gpu_utils else None,
            "vram_used_gb": round(float(np.mean(vram_vals)), 2) if vram_vals else None,
            "cpu_used_cores": round(float(np.mean(cpu_vals)), 2) if cpu_vals else None,
            "ram_used_gb": round(float(np.mean(ram_vals)), 2) if ram_vals else None,
        },
    }


# ==============================================================================
# 4. PLOTTING & LOGGING
# ==============================================================================

def generate_summary_plots(all_runs: List[Dict[str, Any]], stats_by_target: Dict[str, Any], output_path: Path):
    """Generate high-resolution summary visualization in the results directory."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.style.use("seaborn-v0_8-whitegrid")
    targets = list(stats_by_target.keys())
    if not targets:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"5G AI Edge Interleaved Benchmark (N={stats_by_target[targets[0]]['total_requests']} per target)", y=0.98, fontsize=15, fontweight="bold")

    x_pos = np.arange(len(targets))
    width = 0.28
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    # 1. Median vs P95 vs Mean RTT
    ax1 = axes[0, 0]
    meds = [stats_by_target[t]["rtt_ms"]["median"] for t in targets]
    p95s = [stats_by_target[t]["rtt_ms"]["p95"] for t in targets]
    means = [stats_by_target[t]["rtt_ms"]["mean"] for t in targets]

    b1 = ax1.bar(x_pos - width, meds, width, label="Median (P50)", color="#2ecc71", edgecolor="black")
    b2 = ax1.bar(x_pos, p95s, width, label="P95 Latency", color="#e74c3c", edgecolor="black")
    b3 = ax1.bar(x_pos + width, means, width, label="Mean", color="#3498db", alpha=0.7, edgecolor="black")

    ax1.set_ylabel("Response Time (ms)", fontweight="bold")
    ax1.set_title("A. Latency Metrics Comparison (Median vs P95 vs Mean)", fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([t.replace("_", " ") for t in targets], fontweight="bold")
    ax1.legend(loc="upper right", frameon=True)

    for bar, val in zip(b1, meds):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 5, f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, val in zip(b2, p95s):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 5, f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#c0392b")

    # 2. Latency Breakdown
    ax2 = axes[0, 1]
    net_arr = [stats_by_target[t]["net_overhead_ms"]["median"] for t in targets]
    ttft_arr = [stats_by_target[t]["server_ttft_ms"]["median"] for t in targets]
    gen_arr = [stats_by_target[t]["server_gen_ms"]["median"] for t in targets]

    ax2.bar(x_pos, net_arr, width=0.45, label="5G Access & Transport Network", color="#2980b9", edgecolor="black")
    ax2.bar(x_pos, ttft_arr, width=0.45, bottom=net_arr, label="vLLM TTFT", color="#e67e22", edgecolor="black")
    ax2.bar(x_pos, gen_arr, width=0.45, bottom=np.array(net_arr)+np.array(ttft_arr), label="Token Generation (32 tok)", color="#27ae60", edgecolor="black")

    ax2.set_ylabel("Time (ms)", fontweight="bold")
    ax2.set_title("B. Stacked Latency Breakdown (Medians)", fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([t.replace("_", " ") for t in targets], fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=8)

    for i in range(len(targets)):
        tot = net_arr[i] + ttft_arr[i] + gen_arr[i]
        ax2.text(x_pos[i], tot + 4, f"Net: {net_arr[i]:.1f}ms\nTot: {tot:.1f}ms", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # 3. Interleaved Time Series Scatter
    ax3 = axes[1, 0]
    for idx, t in enumerate(targets):
        t_runs = [r for r in all_runs if r.get("target") == t and r.get("success")]
        rounds = [i for i in range(1, len(t_runs) + 1)]
        rtts = [r["client_rtt_ms"] for r in t_runs]
        col = colors[idx % len(colors)]
        ax3.plot(rounds, rtts, marker="o", markersize=4, linestyle="-", alpha=0.8, color=col, label=f"{t} (P50: {stats_by_target[t]['rtt_ms']['median']}ms)")

    ax3.set_xlabel("Interleaved Round Index", fontweight="bold")
    ax3.set_ylabel("Client RTT (ms)", fontweight="bold")
    ax3.set_title("C. Interleaved Round Time Series", fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, fontsize=8)

    # 4. Spike Tag Breakdown
    ax4 = axes[1, 1]
    tags = ["normal", "5g_tunnel", "server", "wifi_local", "unclassified"]
    tag_colors = ["#2ecc71", "#e67e22", "#9b59b6", "#e74c3c", "#95a5a6"]
    tag_counts = {t: [stats_by_target[t]["spike_classification"].get(tag, 0) for tag in tags] for t in targets}

    bottom = np.zeros(len(targets))
    for tag, col in zip(tags, tag_colors):
        counts = [stats_by_target[t]["spike_classification"].get(tag, 0) for t in targets]
        ax4.bar(x_pos, counts, width=0.45, bottom=bottom, label=tag.replace("_", " ").title(), color=col, edgecolor="black")
        bottom += np.array(counts)

    ax4.set_ylabel("Request Count", fontweight="bold")
    ax4.set_title("D. Telemetry Spike Root-Cause Classification", fontweight="bold")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([t.replace("_", " ") for t in targets], fontweight="bold")
    ax4.legend(loc="upper right", frameon=True, fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()


# ==============================================================================
# 5. MAIN BENCHMARK RUNNER
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run interleaved 5G MEC propagation delay benchmark with background probes & telemetry."
    )
    # Targets
    parser.add_argument("--targets", default="gnb-2,gnb-3,core", help="Comma-separated targets: e.g. 'gnb-2,gnb-3,core' or single 'gnb-2'")
    parser.add_argument("--node", help="Shortcut for single target node (e.g. gnb-2, gnb-3, core)")
    parser.add_argument("--rounds", "-N", type=int, default=30, help="Number of measured rounds per target (default: 30)")
    parser.add_argument("--warmup-rounds", type=int, default=2, help="Number of warm-up requests per target prior to recording (default: 2)")
    parser.add_argument("--interval", type=float, default=1.0, help="Delay interval between requests in seconds (default: 1.0s)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt text to send")
    parser.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens (default: 32)")

    # Probe configuration
    parser.add_argument("--wifi-gw", help="Wi-Fi / physical local gateway IP (auto-detected if omitted)")
    parser.add_argument("--tunnel-gw", help="5G UPF tunnel gateway IP (auto-detected if omitted)")
    parser.add_argument("--ue-ip", help="Explicit UE IP bound by nr-binder (e.g. 10.63.1.5 or 172.16.45.2)")
    parser.add_argument("--prom-url", default=DEFAULT_PROM_URL, help=f"Prometheus URL (default: {DEFAULT_PROM_URL})")

    # Output directory
    parser.add_argument("--output-dir", help="Custom output directory (default: results/propagation_delay/<timestamp>/)")

    args = parser.parse_args()

    # Resolve target list
    target_names = [args.node] if args.node else [t.strip() for t in args.targets.split(",") if t.strip()]
    targets: List[Dict[str, Any]] = []

    for name in target_names:
        norm_node = name.lower()
        node_ip = DEFAULT_NODE_MAP.get(norm_node, name)
        url = f"http://{node_ip}:{NODEPORT_DEFAULT}/v1/chat/completions"
        targets.append({
            "name": name,
            "node": norm_node,
            "ip": node_ip,
            "url": url,
            "ue_ip": args.ue_ip,
        })

    # Gateway auto-detection
    wifi_gw = args.wifi_gw or detect_default_gateway()
    tunnel_gw = args.tunnel_gw or detect_tunnel_gateway(args.ue_ip)

    # Setup timestamped output folder
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (DEFAULT_RESULTS_DIR / ts_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"{'5G MEC ADVANCED PROPAGATION DELAY & TELEMETRY BENCHMARK':^80}")
    print("=" * 80)
    print(f"Targets              : {', '.join([t['name'] for t in targets])}")
    print(f"Interleaved Rounds   : {args.rounds} (Total Measured: {args.rounds * len(targets)})")
    print(f"Warm-up Rounds       : {args.warmup_rounds} per target")
    print(f"Request Interval     : {args.interval}s")
    print(f"Wi-Fi/LAN Gateway    : {wifi_gw or 'Auto-detecting / None'}")
    print(f"5G Tunnel Gateway    : {tunnel_gw or 'Auto-detecting / None'}")
    print(f"Prometheus Telemetry : {args.prom_url}")
    print(f"Logging Directory    : {out_dir}")
    print("=" * 80 + "\n")

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
    }

    # Warm-up phase
    if args.warmup_rounds > 0:
        print(f"[*] Executing Warm-Up Phase ({args.warmup_rounds} requests per target) ...")
        for t in targets:
            for w in range(args.warmup_rounds):
                w_payload = dict(payload)
                w_payload["max_tokens"] = 5
                try:
                    res = execute_vllm_request(t["url"], w_payload, timeout_sec=60.0)
                    print(f"    [Warmup] {t['name']:<10} -> RTT: {res.get('client_rtt_ms', 'FAIL')} ms")
                except Exception as exc:
                    print(f"    [Warmup FAIL] {t['name']}: {exc}")
                time.sleep(0.5)
        print("[*] Warm-up complete. Commencing interleaved measurement.\n")

    # Interleaved measurement phase
    all_runs: List[Dict[str, Any]] = []
    runs_file = out_dir / "runs.jsonl"

    with open(runs_file, "w", encoding="utf-8") as jf:
        for r_idx in range(1, args.rounds + 1):
            for t in targets:
                print(f"--> [Round {r_idx:02d}/{args.rounds:02d}] Targeting {t['name']:<8} ... ", end="", flush=True)
                run_res = execute_run_with_probes(
                    target_info=t,
                    payload=payload,
                    wifi_gw=wifi_gw,
                    tunnel_gw=tunnel_gw,
                    prom_url=args.prom_url,
                )
                run_res["round"] = r_idx
                all_runs.append(run_res)

                # Stream to JSONL
                jf.write(json.dumps(run_res) + "\n")
                jf.flush()

                if run_res.get("success"):
                    rtt = run_res["client_rtt_ms"]
                    ttft = run_res.get("server_ttft_ms", -1)
                    gen = run_res.get("server_gen_ms", -1)
                    wifi_ms = run_res.get("wifi_gw_ping_ms")
                    tun_ms = run_res.get("tunnel_gw_ping_ms")
                    print(f"RTT: {rtt:>7.2f}ms | TTFT: {ttft:>5.1f}ms | Gen: {gen:>5.1f}ms | WiFi: {str(wifi_ms):>5}ms | 5G-Tun: {str(tun_ms):>5}ms")
                else:
                    print(f"FAILED: {run_res.get('error')}")

                time.sleep(args.interval)

    # Spike classification & statistical aggregation
    classified_runs = classify_spikes(all_runs)

    # Re-write runs.jsonl with classified spike tags
    with open(runs_file, "w", encoding="utf-8") as jf:
        for r in classified_runs:
            jf.write(json.dumps(r) + "\n")

    stats_by_target = {}
    for t in targets:
        t_name = t["name"]
        t_runs = [r for r in classified_runs if r.get("target") == t_name]
        stats_by_target[t_name] = compute_target_statistics(t_runs)

    # Save summary.json
    summary_file = out_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as sf:
        json.dump(stats_by_target, sf, indent=2)

    # Generate charts
    chart_file = out_dir / "summary_chart.png"
    generate_summary_plots(classified_runs, stats_by_target, chart_file)

    # Generate human-readable text report
    report_file = out_dir / "report.txt"
    report_lines = []
    report_lines.append("=" * 95)
    report_lines.append(f"{'5G MEC INTERLEAVED BENCHMARK FINAL REPORT':^95}")
    report_lines.append("=" * 95)
    report_lines.append(f"Timestamp            : {ts_str}")
    report_lines.append(f"Rounds Per Target    : {args.rounds}")
    report_lines.append(f"Prompt / Max Tokens  : 29 / {args.max_tokens}")
    report_lines.append(f"Wi-Fi Gateway        : {wifi_gw}")
    report_lines.append(f"5G Tunnel Gateway    : {tunnel_gw}")
    report_lines.append("-" * 95)
    report_lines.append(f"{'TARGET':<12} | {'MEDIAN RTT':<11} | {'P95 RTT':<9} | {'MEAN ± STD':<16} | {'NET MED':<9} | {'TTFT MED':<9} | {'SPIKES'}")
    report_lines.append("-" * 95)

    for t_name, s in stats_by_target.items():
        if s.get("successful_requests", 0) > 0:
            rtt_s = s["rtt_ms"]
            net_med = f"{s['net_overhead_ms']['median']:.1f}ms" if s.get("net_overhead_ms") else "N/A"
            ttft_med = f"{s['server_ttft_ms']['median']:.1f}ms" if s.get("server_ttft_ms") else "N/A"
            spikes_str = ", ".join([f"{k}:{v}" for k, v in s["spike_classification"].items() if k != "normal" and v > 0]) or "None"
            line = f"{t_name:<12} | {rtt_s['median']:>8.2f} ms | {rtt_s['p95']:>6.2f} ms | {rtt_s['mean']:>6.1f}±{rtt_s['std']:<5.1f} ms | {net_med:>9} | {ttft_med:>9} | {spikes_str}"
            report_lines.append(line)

    report_lines.append("-" * 95)
    report_lines.append("\nNODE RESOURCE TELEMETRY (AVERAGES DURING RUN):")
    report_lines.append(f"{'TARGET':<12} | {'GPU UTIL %':<12} | {'VRAM (GB)':<12} | {'CPU (CORES)':<14} | {'RAM (GB)':<12}")
    report_lines.append("-" * 95)
    for t_name, s in stats_by_target.items():
        telem = s.get("node_telemetry_avg", {})
        gpu = f"{telem.get('gpu_util_pct', 'N/A')}%"
        vram = f"{telem.get('vram_used_gb', 'N/A')} GB"
        cpu = f"{telem.get('cpu_used_cores', 'N/A')}"
        ram = f"{telem.get('ram_used_gb', 'N/A')} GB"
        report_lines.append(f"{t_name:<12} | {gpu:<12} | {vram:<12} | {cpu:<14} | {ram:<12}")

    report_lines.append("=" * 95 + "\n")

    report_text = "\n".join(report_lines)
    with open(report_file, "w", encoding="utf-8") as rf:
        rf.write(report_text)

    print("\n" + report_text)
    print(f"[OK] Full telemetry logged to: {out_dir}")
    print(f"     - Data stream: {runs_file}")
    print(f"     - Statistics : {summary_file}")
    print(f"     - Report     : {report_file}")
    print(f"     - Chart      : {chart_file}\n")


if __name__ == "__main__":
    main()

