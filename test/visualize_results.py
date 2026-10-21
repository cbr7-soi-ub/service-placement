#!/usr/bin/env python3
"""Publication-Quality Benchmark & Cluster Telemetry Visualizer.

Visualizes 5G AI Edge LLM sustained load test summaries and controller telemetry logs.
Generates:
  1. benchmark_summary.png   - 4-panel analysis of Throughput, Latency, TTFT, and SLO Violations.
  2. telemetry_timeline.png  - 4-panel time-series of Influx, Scaling Decisions, VRAM, and CPU.
  3. integrated_dashboard.png - Unified 6-panel executive dashboard correlating load with cluster state.

Usage:
  python3 test/visualize_results.py
  python3 test/visualize_results.py --summary test/results/summary_1792572418.json --telemetry test/results/telemetry_1792570912.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Apply clean, modern aesthetics
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "grid.alpha": 0.5,
    "grid.linestyle": "--",
})

# Color palette
COLOR_PRIMARY = "#2563eb"     # Royal Blue
COLOR_SECONDARY = "#059669"   # Emerald Green
COLOR_ACCENT = "#d97706"      # Amber
COLOR_DANGER = "#dc2626"      # Crimson Red
COLOR_PURPLE = "#7c3aed"      # Purple
COLOR_CYAN = "#0891b2"        # Cyan
COLOR_GRAY = "#64748b"        # Slate Gray

NODE_COLORS = {
    "core-5g": "#2563eb",  # Blue
    "gnb-2": "#059669",    # Green
    "gnb-3": "#d97706",    # Amber
    "gnb1": "#9333ea",     # Purple
}


def find_latest_file(pattern: str) -> Optional[str]:
    """Find the most recently modified file matching pattern."""
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_telemetry_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


# ==============================================================================
# 1. BENCHMARK SUMMARY VISUALIZATION
# ==============================================================================
def plot_benchmark_summary(data: Dict[str, Any], output_path: str) -> None:
    """Generate 4-panel benchmark performance figure."""
    stages = data.get("stages", [])
    if not stages:
        print("[WARN] No stages found in summary data.")
        return

    concurrencies = [s["stage_val"] for s in stages]
    x_indices = np.arange(len(concurrencies))
    x_labels = [str(int(c)) if c.is_integer() else f"{c:.1f}" for c in concurrencies]
    slo_target = data.get("config", {}).get("slo_threshold_ms", 3000.0)

    # Metrics extraction
    tail_rps = [s["steady_state_tail"]["rate_rps"] for s in stages]
    full_rps = [s["full_stage"]["rate_rps"] for s in stages]
    tail_tok = [s["steady_state_tail"]["rate_tok_per_sec"] for s in stages]
    full_tok = [s["full_stage"]["rate_tok_per_sec"] for s in stages]

    tail_p50 = [s["steady_state_tail"]["rtt_p50"] for s in stages]
    tail_p90 = [s["steady_state_tail"]["rtt_p90"] for s in stages]
    tail_p99 = [s["steady_state_tail"]["rtt_p99"] for s in stages]
    full_p90 = [s["full_stage"]["rtt_p90"] for s in stages]

    tail_ttft_p50 = [s["steady_state_tail"]["ttft_p50"] for s in stages]
    tail_ttft_p90 = [s["steady_state_tail"]["ttft_p90"] for s in stages]
    tail_envoy_p90 = [s["steady_state_tail"]["envoy_p90"] for s in stages]

    tail_slo_viol = [s["steady_state_tail"]["slo_violation_pct"] for s in stages]
    full_slo_viol = [s["full_stage"]["slo_violation_pct"] for s in stages]
    failed_counts = [s["full_stage"]["failed"] for s in stages]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"5G AI Edge LLM Inference Benchmark Analysis\nModel: {data.get('config', {}).get('model', 'vLLM')} | SLO Target: <= {slo_target:.0f} ms",
                 fontsize=14, y=0.98)

    # -------------------------------------------------------------------------
    # Panel 1: Throughput (RPS) & Token Rate vs Concurrency
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()

    l1 = ax1.plot(x_indices, tail_rps, "o-", color=COLOR_PRIMARY, label="Throughput (Tail req/s)", linewidth=2.2, zorder=3)
    l2 = ax1.plot(x_indices, full_rps, "s--", color=COLOR_PRIMARY, alpha=0.5, label="Throughput (Full req/s)", linewidth=1.5, zorder=2)
    l3 = ax1_twin.plot(x_indices, tail_tok, "^-", color=COLOR_SECONDARY, label="Token Rate (Tail tok/s)", linewidth=2.2, zorder=3)

    ax1.set_xlabel("Concurrency Stage (Concurrent Workers)")
    ax1.set_ylabel("Request Throughput (req/s)", color=COLOR_PRIMARY)
    ax1_twin.set_ylabel("Token Generation Rate (tokens/s)", color=COLOR_SECONDARY)
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(x_labels)
    ax1.set_title("(A) System Throughput & Token Generation")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Annotate Knee/Scaling
    knee_idx = 3  # Stage 4 (50 workers)
    ax1.annotate("Saturation Knee\n(1 Replica ~16.6 req/s)",
                 xy=(knee_idx, tail_rps[knee_idx]),
                 xytext=(knee_idx - 0.8, tail_rps[knee_idx] + 8),
                 arrowprops=dict(facecolor=COLOR_PRIMARY, arrowstyle="->", lw=1.2),
                 fontsize=8.5, weight="bold", color="#1e3a8a",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=1))

    scale_idx = 6  # Stage 7 (300 workers)
    ax1.annotate(f"3 Replicas Max\n({tail_rps[scale_idx]:.1f} req/s | {tail_tok[scale_idx]:.0f} tok/s)",
                 xy=(scale_idx, tail_rps[scale_idx]),
                 xytext=(scale_idx - 1.5, tail_rps[scale_idx] - 8),
                 arrowprops=dict(facecolor=COLOR_SECONDARY, arrowstyle="->", lw=1.2),
                 fontsize=8.5, weight="bold", color="#065f46",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#a7f3d0", lw=1))

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 2: Latency Percentiles vs Concurrency
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(x_indices, tail_p50, "o-", color=COLOR_SECONDARY, label="RTT P50 (Tail)", linewidth=2.0)
    ax2.plot(x_indices, tail_p90, "s-", color=COLOR_ACCENT, label="RTT P90 (Tail)", linewidth=2.2)
    ax2.plot(x_indices, tail_p99, "^-", color=COLOR_DANGER, label="RTT P99 (Tail)", linewidth=2.0)
    ax2.plot(x_indices, full_p90, "d--", color=COLOR_PURPLE, alpha=0.6, label="RTT P90 (Full Stage)", linewidth=1.5)

    ax2.axhline(y=slo_target, color=COLOR_DANGER, linestyle=":", linewidth=2.0, label=f"SLO Target ({slo_target:.0f} ms)")

    ax2.set_xlabel("Concurrency Stage (Concurrent Workers)")
    ax2.set_ylabel("End-to-End Latency RTT (ms)")
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels(x_labels)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.set_title("(B) Latency Percentiles vs SLO Target (Log Scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)

    # Highlight Stage 5 Latency Explosion
    st5_idx = 4
    ax2.annotate("RollingUpdate Spike\n(P99: 6.0s tail, 28.9s full)",
                 xy=(st5_idx, tail_p99[st5_idx]),
                 xytext=(st5_idx - 1.2, tail_p99[st5_idx] * 2.2),
                 arrowprops=dict(facecolor=COLOR_DANGER, arrowstyle="->", lw=1.2),
                 fontsize=8.5, weight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=1))

    ax2.legend(loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 3: TTFT & Network Overhead Breakdown
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.plot(x_indices, tail_ttft_p50, "o-", color=COLOR_CYAN, label="TTFT P50 (Tail)", linewidth=2.0)
    ax3.plot(x_indices, tail_ttft_p90, "s-", color=COLOR_PURPLE, label="TTFT P90 (Tail)", linewidth=2.0)
    ax3.plot(x_indices, tail_envoy_p90, "^-", color=COLOR_GRAY, label="Envoy Overhead P90", linewidth=1.8)

    ax3.set_xlabel("Concurrency Stage (Concurrent Workers)")
    ax3.set_ylabel("Latency Breakdown (ms)")
    ax3.set_xticks(x_indices)
    ax3.set_xticklabels(x_labels)
    ax3.set_yscale("log")
    ax3.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax3.set_title("(C) Time-to-First-Token (TTFT) vs Gateway Overhead")
    ax3.grid(True, which="both", linestyle="--", alpha=0.5)

    ax3.annotate("Gateway Overhead < 20ms\n(Bottleneck is GPU Queueing)",
                 xy=(3, tail_envoy_p90[3]),
                 xytext=(2.2, tail_envoy_p90[3] * 3.5),
                 arrowprops=dict(facecolor=COLOR_GRAY, arrowstyle="->", lw=1.0),
                 fontsize=8.5, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", lw=1))

    ax3.legend(loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 4: SLO Violation Rate & Failed Requests
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    bar_width = 0.35
    b1 = ax4.bar(x_indices - bar_width/2, full_slo_viol, width=bar_width, color="#f87171", label="Full Stage SLO Viol %", alpha=0.85)
    b2 = ax4.bar(x_indices + bar_width/2, tail_slo_viol, width=bar_width, color="#dc2626", label="Tail SLO Viol %", alpha=0.95)

    ax4.set_xlabel("Concurrency Stage (Concurrent Workers)")
    ax4.set_ylabel("SLO Violation Rate (%)", color=COLOR_DANGER)
    ax4.set_ylim(-2, 115)
    ax4.set_xticks(x_indices)
    ax4.set_xticklabels(x_labels)
    ax4.set_title("(D) SLO Compliance & Request Failure Impact")
    ax4.grid(True, linestyle="--", alpha=0.5)

    # Secondary axis for failed requests count
    ax4_twin = ax4.twinx()
    ax4_twin.plot(x_indices, failed_counts, "X--", color="#1e1b4b", linewidth=2.0, markersize=8, label="Failed Requests (Timeouts)")
    ax4_twin.set_ylabel("Failed Request Count", color="#1e1b4b")
    ax4_twin.set_ylim(0, max(failed_counts) * 1.35 if max(failed_counts) > 0 else 10)
    ax4_twin.grid(False)

    for i, count in enumerate(failed_counts):
        if count > 0:
            ax4_twin.annotate(f"{count} errs",
                              xy=(x_indices[i], count),
                              xytext=(x_indices[i] - 0.25, count + 18),
                              fontweight="bold", color="#1e1b4b", fontsize=8.5)

    # Combine legends
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Benchmark summary saved: {output_path}")


# ==============================================================================
# 2. CLUSTER TELEMETRY TIMELINE VISUALIZATION
# ==============================================================================
def plot_telemetry_timeline(records: List[Dict[str, Any]], output_path: str, slo_target: float = 3000.0) -> None:
    """Generate 4-panel time-series correlating load, controller scaling, and node hardware."""
    if not records:
        print("[WARN] No telemetry records to plot.")
        return

    # Extract time series
    t0 = records[0]["timestamp"]
    times_min = np.array([(r["timestamp"] - t0) / 60.0 for r in records])
    iterations = [r.get("iteration", i + 1) for i, r in enumerate(records)]

    inflight = np.array([r.get("slo", {}).get("inflight", 0) for r in records])
    p90_lat = np.array([r.get("slo", {}).get("p90_ms", 0.0) for r in records])

    ready_rep = np.array([r.get("ready_replicas", 0) for r in records])
    pending_rep = np.array([r.get("pending_replicas", 0) for r in records])
    desired_rep = np.array([r.get("desired_replicas", 0) for r in records])

    # Per-node pod counts
    all_nodes = ["core-5g", "gnb-2", "gnb-3"]
    node_pods = {n: np.array([r.get("pods_per_node", {}).get(n, 0) for r in records]) for n in all_nodes}

    # Per-node VRAM and GPU
    node_vram = {n: np.array([r.get("nodes", {}).get(n, {}).get("vram_used_gb", 0.0) for r in records]) for n in all_nodes}
    node_gpu = {n: np.array([r.get("nodes", {}).get(n, {}).get("gpu_util_pct", 0.0) for r in records]) for n in all_nodes}
    node_cpu = {n: np.array([r.get("nodes", {}).get(n, {}).get("cpu_cores_used", 0.0) for r in records]) for n in all_nodes}
    node_ram = {n: np.array([r.get("nodes", {}).get(n, {}).get("ram_used_gb", 0.0) for r in records]) for n in all_nodes}

    fig, axes = plt.subplots(4, 1, figsize=(15, 14), sharex=True)
    fig.suptitle("MEC Autonomous Placement Controller Telemetry & Scaling Timeline\nReal-time Reactive Scaling Across 7 Concurrency Stages",
                 fontsize=14, y=0.98)

    # Detect stage changes for vertical dividers
    stage_change_indices = []
    prev_inf = inflight[0]
    for i, inf in enumerate(inflight):
        if inf != prev_inf and inf > 0:
            stage_change_indices.append(i)
            prev_inf = inf

    # -------------------------------------------------------------------------
    # Panel 1: In-Flight Traffic vs P90 Latency
    # -------------------------------------------------------------------------
    ax1 = axes[0]
    ax1_twin = ax1.twinx()

    l1 = ax1.step(times_min, inflight, where="post", color=COLOR_PRIMARY, linewidth=2.2, label="In-Flight Concurrency (Workers)")
    l2 = ax1_twin.plot(times_min, p90_lat, "-", color=COLOR_DANGER, linewidth=1.8, label="SLO P90 Latency (ms)")
    l3 = ax1_twin.axhline(y=slo_target, color="#991b1b", linestyle=":", linewidth=1.5, label=f"SLO Target ({slo_target:.0f} ms)")

    ax1.set_ylabel("In-Flight Workers", color=COLOR_PRIMARY)
    ax1_twin.set_ylabel("P90 Latency (ms)", color=COLOR_DANGER)
    ax1.set_title("(A) Workload Traffic Influx & Controller Measured P90 Latency")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Mark stage transitions
    for idx in stage_change_indices:
        t_val = times_min[idx]
        inf_val = inflight[idx]
        ax1.axvline(x=t_val, color=COLOR_GRAY, linestyle="--", alpha=0.4)
        ax1.text(t_val + 0.1, max(inflight) * 0.88, f"{int(inf_val)}w", fontsize=8, weight="bold", color="#334155")

    lines = l1 + l2 + [l3]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 2: Replica Scaling Dynamics & Topology Placement
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    ax2.step(times_min, desired_rep, where="post", color=COLOR_PURPLE, linestyle=":", linewidth=2.0, label="Desired Replicas")
    ax2.step(times_min, ready_rep, where="post", color=COLOR_SECONDARY, linewidth=2.5, label="Ready Replicas")
    ax2.step(times_min, pending_rep, where="post", color=COLOR_ACCENT, linewidth=1.8, label="Pending Replicas")

    # Highlight pending deadlock / rolling update
    deadlock_mask = pending_rep > 0
    if np.any(deadlock_mask):
        ax2.fill_between(times_min, 0, pending_rep, where=deadlock_mask, color=COLOR_ACCENT, alpha=0.2, step="post", label="Pending Deadlock Area")

    # Annotate Rolling Update eviction anomaly
    # Iteration ~76 to ~105
    if len(records) > 95:
        anomaly_t = times_min[85]
        ax2.annotate("RollingUpdate Triggered:\nOld pod evicted before new pod ready\n(nodeSelector host mismatch)",
                     xy=(anomaly_t, 1),
                     xytext=(anomaly_t - 4.5, 2.3),
                     arrowprops=dict(facecolor=COLOR_DANGER, arrowstyle="->", lw=1.2),
                     fontsize=8.5, weight="bold", color="#991b1b",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=1))

    # Annotate scale out to 3 replicas
    if len(records) > 135:
        scale_t = times_min[135]
        ax2.annotate("Multi-Node Scale Out: 3 Replicas\n(core-5g + gnb-2 + gnb-3)",
                     xy=(scale_t, 3),
                     xytext=(scale_t - 5.0, 3.2),
                     arrowprops=dict(facecolor=COLOR_SECONDARY, arrowstyle="->", lw=1.2),
                     fontsize=8.5, weight="bold", color="#065f46",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#a7f3d0", lw=1))

    ax2.set_ylabel("Replica Count")
    ax2.set_ylim(-0.2, 4.0)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_title("(B) Autonomous Replica Lifecycle & Placement Decisions")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 3: GPU & VRAM Utilization Across Cluster Nodes
    # -------------------------------------------------------------------------
    ax3 = axes[2]
    for node in all_nodes:
        color = NODE_COLORS.get(node, COLOR_GRAY)
        ax3.plot(times_min, node_vram[node], label=f"{node} (VRAM GB)", color=color, linewidth=2.0)

    ax3.set_ylabel("VRAM Used (GB)")
    ax3.set_title("(C) GPU VRAM Allocation Across MEC Worker Nodes")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper left", framealpha=0.9)

    # -------------------------------------------------------------------------
    # Panel 4: Node CPU Utilization
    # -------------------------------------------------------------------------
    ax4 = axes[3]
    for node in all_nodes:
        color = NODE_COLORS.get(node, COLOR_GRAY)
        ax4.plot(times_min, node_cpu[node], label=f"{node} (CPU cores)", color=color, linewidth=1.8)

    ax4.set_xlabel("Elapsed Experiment Time (Minutes)")
    ax4.set_ylabel("CPU Cores Used")
    ax4.set_title("(D) Host CPU Utilization Across Cluster Nodes")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Telemetry timeline saved: {output_path}")


# ==============================================================================
# 3. INTEGRATED EXECUTIVE DASHBOARD
# ==============================================================================
def plot_integrated_dashboard(summary_data: Dict[str, Any], telemetry_records: List[Dict[str, Any]], output_path: str) -> None:
    """Generate 6-panel unified dashboard integrating benchmark metrics with telemetry dynamics."""
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

    fig.suptitle("5G AI Edge Autonomous Placement Controller: Performance & Telemetry Dashboard",
                 fontsize=15, weight="bold", y=0.98)

    stages = summary_data.get("stages", [])
    concurrencies = [s["stage_val"] for s in stages]
    x_indices = np.arange(len(concurrencies))
    x_labels = [str(int(c)) if c.is_integer() else f"{c:.1f}" for c in concurrencies]
    slo_target = summary_data.get("config", {}).get("slo_threshold_ms", 3000.0)

    # Subplot 1: Throughput (RPS & Tok/s)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1_twin = ax1.twinx()
    tail_rps = [s["steady_state_tail"]["rate_rps"] for s in stages]
    tail_tok = [s["steady_state_tail"]["rate_tok_per_sec"] for s in stages]
    l1 = ax1.plot(x_indices, tail_rps, "o-", color=COLOR_PRIMARY, linewidth=2.2, label="Throughput (req/s)")
    l2 = ax1_twin.plot(x_indices, tail_tok, "^-", color=COLOR_SECONDARY, linewidth=2.0, label="Token Rate (tok/s)")
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("req/s", color=COLOR_PRIMARY)
    ax1_twin.set_ylabel("tok/s", color=COLOR_SECONDARY)
    ax1.set_title("(1) Steady-State Throughput vs Concurrency")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")

    # Subplot 2: Latency Percentiles
    ax2 = fig.add_subplot(gs[0, 1])
    tail_p50 = [s["steady_state_tail"]["rtt_p50"] for s in stages]
    tail_p90 = [s["steady_state_tail"]["rtt_p90"] for s in stages]
    tail_p99 = [s["steady_state_tail"]["rtt_p99"] for s in stages]
    ax2.plot(x_indices, tail_p50, "o-", color=COLOR_SECONDARY, label="RTT P50")
    ax2.plot(x_indices, tail_p90, "s-", color=COLOR_ACCENT, label="RTT P90")
    ax2.plot(x_indices, tail_p99, "^-", color=COLOR_DANGER, label="RTT P99")
    ax2.axhline(y=slo_target, color=COLOR_DANGER, linestyle=":", label=f"SLO Target ({slo_target:.0f}ms)")
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels(x_labels)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.set_ylabel("RTT (ms)")
    ax2.set_title("(2) Latency Percentiles vs SLO Target (Log)")
    ax2.legend(loc="upper left")

    # Subplot 3: SLO Violation & Errors
    ax3 = fig.add_subplot(gs[1, 0])
    viol_pct = [s["steady_state_tail"]["slo_violation_pct"] for s in stages]
    failed = [s["full_stage"]["failed"] for s in stages]
    ax3.bar(x_indices, viol_pct, color="#f87171", alpha=0.8, label="Tail SLO Viol %")
    ax3.set_xticks(x_indices)
    ax3.set_xticklabels(x_labels)
    ax3.set_ylabel("SLO Violation %", color=COLOR_DANGER)
    ax3.set_ylim(-2, 115)
    ax3_twin = ax3.twinx()
    ax3_twin.plot(x_indices, failed, "X--", color="#1e1b4b", label="Failed Requests")
    ax3_twin.set_ylabel("Failures", color="#1e1b4b")
    ax3.set_title("(3) SLO Violation Rate & Request Failures")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left")

    # Subplot 4: TTFT & Envoy Gateway Overhead
    ax4 = fig.add_subplot(gs[1, 1])
    ttft_p90 = [s["steady_state_tail"]["ttft_p90"] for s in stages]
    envoy_p90 = [s["steady_state_tail"]["envoy_p90"] for s in stages]
    ax4.plot(x_indices, ttft_p90, "s-", color=COLOR_PURPLE, label="TTFT P90 (GPU Prefill)")
    ax4.plot(x_indices, envoy_p90, "^-", color=COLOR_GRAY, label="Envoy Gateway P90")
    ax4.set_xticks(x_indices)
    ax4.set_xticklabels(x_labels)
    ax4.set_yscale("log")
    ax4.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax4.set_ylabel("Latency (ms)")
    ax4.set_title("(4) TTFT vs Gateway Transport Overhead")
    ax4.legend(loc="upper left")

    # If telemetry records exist, plot timeline correlation in bottom row
    if telemetry_records:
        t0 = telemetry_records[0]["timestamp"]
        times_min = np.array([(r["timestamp"] - t0) / 60.0 for r in telemetry_records])
        inflight = np.array([r.get("slo", {}).get("inflight", 0) for r in telemetry_records])
        p90_lat = np.array([r.get("slo", {}).get("p90_ms", 0.0) for r in telemetry_records])
        ready_rep = np.array([r.get("ready_replicas", 0) for r in telemetry_records])
        pending_rep = np.array([r.get("pending_replicas", 0) for r in telemetry_records])

        # Subplot 5: Timeline Load & Latency
        ax5 = fig.add_subplot(gs[2, 0])
        ax5_twin = ax5.twinx()
        ax5.step(times_min, inflight, where="post", color=COLOR_PRIMARY, label="In-Flight Workers")
        ax5_twin.plot(times_min, p90_lat, "-", color=COLOR_DANGER, label="Telemetry P90 (ms)")
        ax5.set_xlabel("Elapsed Time (min)")
        ax5.set_ylabel("Workers", color=COLOR_PRIMARY)
        ax5_twin.set_ylabel("P90 (ms)", color=COLOR_DANGER)
        ax5.set_title("(5) Real-Time Influx & P90 Latency Timeline")

        # Subplot 6: Timeline Replica Scaling
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.step(times_min, ready_rep, where="post", color=COLOR_SECONDARY, linewidth=2.2, label="Ready Replicas")
        ax6.step(times_min, pending_rep, where="post", color=COLOR_ACCENT, linewidth=1.8, label="Pending Replicas")
        ax6.fill_between(times_min, 0, pending_rep, where=(pending_rep > 0), color=COLOR_ACCENT, alpha=0.25, step="post", label="Deadlock Gap")
        ax6.set_xlabel("Elapsed Time (min)")
        ax6.set_ylabel("Pod Count")
        ax6.set_yticks([0, 1, 2, 3])
        ax6.set_title("(6) Placement Controller Replica State Timeline")
        ax6.legend(loc="upper left")

    fig.subplots_adjust(top=0.93, bottom=0.07, left=0.07, right=0.93, hspace=0.38, wspace=0.28)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Integrated dashboard saved: {output_path}")


# ==============================================================================
# CLI & MAIN ENTRYPOINT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize 5G AI Edge LLM Benchmarking & Telemetry")
    parser.add_argument("--summary", type=str, default=None, help="Path to sustained load test summary JSON")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to controller telemetry JSONL")
    parser.add_argument("--output-dir", type=str, default="test/results", help="Directory to save generated charts")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-resolve summary file if not provided
    summary_path = args.summary
    if not summary_path:
        summary_path = find_latest_file(str(output_dir / "summary_*.json"))
        if not summary_path:
            # Fallback to any uploaded json
            summary_path = find_latest_file(str(repo_root / "test/results/*.json"))

    # Auto-resolve telemetry file if not provided
    telemetry_path = args.telemetry
    if not telemetry_path:
        telemetry_path = find_latest_file(str(output_dir / "telemetry_*.jsonl"))

    print("=" * 70)
    print(" 5G AI EDGE VISUALIZATION ENGINE")
    print("=" * 70)
    print(f"Summary JSON   : {summary_path}")
    print(f"Telemetry JSONL: {telemetry_path}")
    print(f"Output Dir     : {output_dir}")
    print("=" * 70)

    summary_data = None
    if summary_path and os.path.exists(summary_path):
        summary_data = load_json(summary_path)
        out_summary = str(output_dir / "benchmark_performance.png")
        plot_benchmark_summary(summary_data, out_summary)
    else:
        print("[INFO] No summary JSON found; skipping benchmark summary plots.")

    telemetry_records = []
    if telemetry_path and os.path.exists(telemetry_path):
        telemetry_records = load_telemetry_jsonl(telemetry_path)
        out_telemetry = str(output_dir / "telemetry_timeline.png")
        slo_val = summary_data.get("config", {}).get("slo_threshold_ms", 3000.0) if summary_data else 3000.0
        plot_telemetry_timeline(telemetry_records, out_telemetry, slo_target=slo_val)
    else:
        print("[INFO] No telemetry JSONL found; skipping telemetry timeline plots.")

    if summary_data and telemetry_records:
        out_dash = str(output_dir / "integrated_dashboard.png")
        plot_integrated_dashboard(summary_data, telemetry_records, out_dash)

    print("\nVisualization generation complete!")


if __name__ == "__main__":
    main()
