#!/usr/bin/env python3
"""Publication-Quality Benchmark & Cluster Telemetry Visualizer.

Visualizes 5G AI Edge LLM sustained load test summaries, per-request logs, and controller telemetry.
Generates:
  1. benchmark_performance.png - 4-panel analysis of Throughput, Latency, TTFT, and SLO Violations.
  2. telemetry_timeline.png    - 4-panel time-series of Influx, Scaling Decisions, VRAM, and CPU.
  3. integrated_dashboard.png  - Unified 6-panel executive dashboard correlating load with cluster state.
  4. requests_distribution.png - ECDF curves, latency boxplots, and per-request scatter timeline.

Usage:
  python3 test/visualize_results.py
  python3 test/visualize_results.py --requests test/results/requests_1792571031.jsonl
  python3 test/visualize_results.py --summary test/results/summary_1792571031.json --telemetry test/results/telemetry_1792570912.jsonl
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

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import numpy as np
except ImportError as e:
    sys.stderr.write(
        f"\n[ERROR] Missing required Python package: {e}\n"
        "Please install requirements using your virtualenv:\n"
        "  pip install -r requirements.txt\n"
        "  OR: pip install matplotlib numpy\n\n"
    )
    sys.exit(1)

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

STAGE_COLORS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#1e1b4b"]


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


def load_requests_jsonl(path: str) -> List[Dict[str, Any]]:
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


def compute_summary_from_requests(records: List[Dict[str, Any]], slo_threshold_ms: float = 3000.0) -> Dict[str, Any]:
    """Aggregate per-request JSONL data into standard benchmark summary format."""
    stages_data: Dict[float, List[Dict[str, Any]]] = {}
    for r in records:
        if r.get("is_warmup", False):
            continue
        stage_val = float(r.get("stage_val", 0.0))
        stages_data.setdefault(stage_val, []).append(r)

    stages_summary = []
    for idx, stage_val in enumerate(sorted(stages_data.keys()), start=1):
        st_records = stages_data[stage_val]
        steady_records = [r for r in st_records if r.get("is_steady_state", False)]

        def calc_block(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not recs:
                return {
                    "count": 0, "success": 0, "failed": 0, "duration_s": 0.0,
                    "rate_rps": 0.0, "rate_tok_per_sec": 0.0,
                    "rtt_mean": 0.0, "rtt_p50": 0.0, "rtt_p90": 0.0, "rtt_p99": 0.0, "rtt_max": 0.0,
                    "ttft_mean": 0.0, "ttft_p50": 0.0, "ttft_p90": 0.0,
                    "envoy_mean": 0.0, "envoy_p90": 0.0, "slo_violation_pct": 0.0,
                }
            succ = [r for r in recs if r.get("http_status") == 200]
            failed = len(recs) - len(succ)
            rtts = np.array([r["rtt_ms"] for r in succ if "rtt_ms" in r]) if succ else np.array([])
            ttfts = np.array([r["ttft_ms"] for r in succ if "ttft_ms" in r]) if succ else np.array([])
            envoys = np.array([r["envoy_upstream_ms"] for r in succ if r.get("envoy_upstream_ms", 0) > 0]) if succ else np.array([])

            t_span = max(1.0, max(r["end_time"] for r in recs) - min(r["start_time"] for r in recs)) if len(recs) > 1 else 1.0
            rps = len(succ) / t_span
            tok_rate = sum(r.get("tokens_produced", 0) for r in succ) / t_span
            viol = sum(1 for r in succ if r.get("rtt_ms", 0.0) > slo_threshold_ms) + failed
            viol_pct = (viol / len(recs) * 100.0) if recs else 0.0

            return {
                "count": len(recs),
                "success": len(succ),
                "failed": failed,
                "duration_s": round(t_span, 2),
                "rate_rps": round(rps, 2),
                "rate_tok_per_sec": round(tok_rate, 2),
                "rtt_mean": round(float(np.mean(rtts)), 1) if len(rtts) else 0.0,
                "rtt_p50": round(float(np.percentile(rtts, 50)), 1) if len(rtts) else 0.0,
                "rtt_p90": round(float(np.percentile(rtts, 90)), 1) if len(rtts) else 0.0,
                "rtt_p99": round(float(np.percentile(rtts, 99)), 1) if len(rtts) else 0.0,
                "rtt_max": round(float(np.max(rtts)), 1) if len(rtts) else 0.0,
                "ttft_mean": round(float(np.mean(ttfts)), 1) if len(ttfts) else 0.0,
                "ttft_p50": round(float(np.percentile(ttfts, 50)), 1) if len(ttfts) else 0.0,
                "ttft_p90": round(float(np.percentile(ttfts, 90)), 1) if len(ttfts) else 0.0,
                "envoy_mean": round(float(np.mean(envoys)), 1) if len(envoys) else 0.0,
                "envoy_p90": round(float(np.percentile(envoys, 90)), 1) if len(envoys) else 0.0,
                "slo_violation_pct": round(viol_pct, 1),
            }

        stages_summary.append({
            "stage_index": idx,
            "stage_val": stage_val,
            "mode": "closed_loop",
            "full_stage": calc_block(st_records),
            "steady_state_tail": calc_block(steady_records),
        })

    return {
        "config": {
            "slo_threshold_ms": slo_threshold_ms,
            "model": "vLLM",
        },
        "stages": stages_summary,
    }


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

    if len(concurrencies) >= 4:
        knee_idx = min(3, len(concurrencies) - 1)
        ax1.annotate("Saturation Knee\n(1 Replica ~16.6 req/s)",
                     xy=(knee_idx, tail_rps[knee_idx]),
                     xytext=(max(0, knee_idx - 0.8), tail_rps[knee_idx] + 8),
                     arrowprops=dict(facecolor=COLOR_PRIMARY, arrowstyle="->", lw=1.2),
                     fontsize=8.5, weight="bold", color="#1e3a8a",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=1))

    if len(concurrencies) >= 7:
        scale_idx = len(concurrencies) - 1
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

    if len(concurrencies) >= 5:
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

    if len(concurrencies) >= 4:
        ax3.annotate("Gateway Overhead < 20ms\n(Bottleneck is GPU Queueing)",
                     xy=(3, tail_envoy_p90[3]),
                     xytext=(max(0, 3 - 0.8), tail_envoy_p90[3] * 3.5),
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

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Benchmark summary saved: {output_path}")


# ==============================================================================
# 2. RAW PER-REQUEST DETAILED DISTRIBUTIONS & TIMELINE
# ==============================================================================
def plot_requests_distribution(records: List[Dict[str, Any]], output_path: str, slo_threshold_ms: float = 3000.0) -> None:
    """Generate 4-panel empirical distributions and scatter timeline from raw requests JSONL."""
    if not records:
        print("[WARN] No per-request records to plot.")
        return

    non_warmup = [r for r in records if not r.get("is_warmup", False)]
    if not non_warmup:
        print("[WARN] Only warmup records found.")
        return

    stages_sorted = sorted(set(r["stage_val"] for r in non_warmup))

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(f"Per-Request Latency Distributions & Execution Timeline (N={len(non_warmup):,} requests)\nSLO Target: <= {slo_threshold_ms:.0f} ms",
                 fontsize=14, y=0.98)

    # -------------------------------------------------------------------------
    # Panel 1: ECDF of End-to-End Latency (RTT) per Stage
    # -------------------------------------------------------------------------
    ax1 = axes[0, 0]
    for idx, stage in enumerate(stages_sorted):
        st_succ = [r["rtt_ms"] for r in non_warmup if r["stage_val"] == stage and r.get("http_status") == 200 and "rtt_ms" in r]
        if st_succ:
            sorted_rtts = np.sort(st_succ)
            ecdf = np.arange(1, len(sorted_rtts) + 1) / len(sorted_rtts)
            color = STAGE_COLORS[idx % len(STAGE_COLORS)]
            ax1.plot(sorted_rtts, ecdf, label=f"Stage {int(stage)}w (N={len(st_succ)})", color=color, linewidth=2.0)

    ax1.axvline(x=slo_threshold_ms, color=COLOR_DANGER, linestyle=":", linewidth=2.0, label=f"SLO Target ({slo_threshold_ms:.0f}ms)")
    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax1.set_xlabel("End-to-End Latency RTT (ms)")
    ax1.set_ylabel("Empirical CDF P(RTT <= x)")
    ax1.set_title("(A) End-to-End Latency CDF Across Stages")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", framealpha=0.9, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 2: ECDF of Time-to-First-Token (TTFT) per Stage
    # -------------------------------------------------------------------------
    ax2 = axes[0, 1]
    for idx, stage in enumerate(stages_sorted):
        st_ttfts = [r["ttft_ms"] for r in non_warmup if r["stage_val"] == stage and r.get("http_status") == 200 and "ttft_ms" in r]
        if st_ttfts:
            sorted_ttfts = np.sort(st_ttfts)
            ecdf = np.arange(1, len(sorted_ttfts) + 1) / len(sorted_ttfts)
            color = STAGE_COLORS[idx % len(STAGE_COLORS)]
            ax2.plot(sorted_ttfts, ecdf, label=f"Stage {int(stage)}w", color=color, linewidth=2.0)

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.set_xlabel("Time-to-First-Token TTFT (ms)")
    ax2.set_ylabel("Empirical CDF P(TTFT <= x)")
    ax2.set_title("(B) TTFT (Model Prefill & Queueing) CDF")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.9, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 3: Full Scatter Timeline of all requests
    # -------------------------------------------------------------------------
    ax3 = axes[1, 0]
    t0 = non_warmup[0]["start_time"]
    times_min = [(r["start_time"] - t0) / 60.0 for r in non_warmup]
    rtts = [r.get("rtt_ms", 0.0) for r in non_warmup]
    statuses = [r.get("http_status", 0) for r in non_warmup]

    # Partition points for high-contrast scatter
    ok_mask = [s == 200 and r <= slo_threshold_ms for s, r in zip(statuses, rtts)]
    viol_mask = [s == 200 and r > slo_threshold_ms for s, r in zip(statuses, rtts)]
    err_mask = [s != 200 for s in statuses]

    t_arr = np.array(times_min)
    r_arr = np.array(rtts)

    if any(ok_mask):
        ax3.scatter(t_arr[ok_mask], r_arr[ok_mask], c=COLOR_SECONDARY, s=4, alpha=0.35, label="HTTP 200 (Within SLO)", rasterized=True)
    if any(viol_mask):
        ax3.scatter(t_arr[viol_mask], r_arr[viol_mask], c=COLOR_ACCENT, s=6, alpha=0.5, label="HTTP 200 (SLO Violated)", rasterized=True)
    if any(err_mask):
        # Clip error latencies if 0 to show at bottom
        err_rtts = np.where(r_arr[err_mask] > 0, r_arr[err_mask], 100.0)
        ax3.scatter(t_arr[err_mask], err_rtts, c=COLOR_DANGER, marker="x", s=14, alpha=0.85, label="Failures / Timeouts", zorder=4)

    ax3.axhline(y=slo_threshold_ms, color=COLOR_DANGER, linestyle=":", linewidth=1.5)
    ax3.set_yscale("log")
    ax3.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax3.set_xlabel("Elapsed Experiment Time (Minutes)")
    ax3.set_ylabel("Latency RTT (ms)")
    ax3.set_title("(C) Real-Time Request Scatter Timeline")
    ax3.grid(True, which="both", linestyle="--", alpha=0.5)
    ax3.legend(loc="upper left", framealpha=0.9, markerscale=2.5, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 4: Per-Stage Boxplot
    # -------------------------------------------------------------------------
    ax4 = axes[1, 1]
    box_data = []
    box_labels = []
    for stage in stages_sorted:
        st_rtts = [r["rtt_ms"] for r in non_warmup if r["stage_val"] == stage and r.get("http_status") == 200 and "rtt_ms" in r]
        box_data.append(st_rtts if st_rtts else [0])
        box_labels.append(f"{int(stage)}w")

    bplot = ax4.boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=False,
                        medianprops=dict(color="#1e1b4b", linewidth=2.0),
                        whiskerprops=dict(linewidth=1.5),
                        capprops=dict(linewidth=1.5))

    for patch, col in zip(bplot['boxes'], STAGE_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)

    ax4.axhline(y=slo_threshold_ms, color=COLOR_DANGER, linestyle=":", linewidth=1.5, label=f"SLO Target ({slo_threshold_ms:.0f}ms)")
    ax4.set_yscale("log")
    ax4.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax4.set_xlabel("Concurrency Stage (Concurrent Workers)")
    ax4.set_ylabel("Latency RTT (ms)")
    ax4.set_title("(D) Steady-State Latency Dispersion & Quantiles")
    ax4.grid(True, which="both", linestyle="--", alpha=0.5)
    ax4.legend(loc="upper left", framealpha=0.9, fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Requests distribution saved: {output_path}")


# ==============================================================================
# 3. CLUSTER TELEMETRY TIMELINE VISUALIZATION
# ==============================================================================
def plot_telemetry_timeline(records: List[Dict[str, Any]], output_path: str, slo_target: float = 3000.0) -> None:
    """Generate 4-panel time-series correlating load, controller scaling, and node hardware."""
    if not records:
        print("[WARN] No telemetry records to plot.")
        return

    t0 = records[0]["timestamp"]
    times_min = np.array([(r["timestamp"] - t0) / 60.0 for r in records])

    inflight = np.array([r.get("slo", {}).get("inflight", 0) for r in records])
    p90_lat = np.array([r.get("slo", {}).get("p90_ms", 0.0) for r in records])

    ready_rep = np.array([r.get("ready_replicas", 0) for r in records])
    pending_rep = np.array([r.get("pending_replicas", 0) for r in records])
    desired_rep = np.array([r.get("desired_replicas", 0) for r in records])

    all_nodes = ["core-5g", "gnb-2", "gnb-3"]
    node_vram = {n: np.array([r.get("nodes", {}).get(n, {}).get("vram_used_gb", 0.0) for r in records]) for n in all_nodes}
    node_cpu = {n: np.array([r.get("nodes", {}).get(n, {}).get("cpu_cores_used", 0.0) for r in records]) for n in all_nodes}

    fig, axes = plt.subplots(4, 1, figsize=(15, 14), sharex=True)
    fig.suptitle("MEC Autonomous Placement Controller Telemetry & Scaling Timeline\nReal-time Reactive Scaling Across 7 Concurrency Stages",
                 fontsize=14, y=0.98)

    stage_change_indices = []
    prev_inf = inflight[0]
    for i, inf in enumerate(inflight):
        if inf != prev_inf and inf > 0:
            stage_change_indices.append(i)
            prev_inf = inf

    # Panel 1: In-Flight Traffic vs P90 Latency
    ax1 = axes[0]
    ax1_twin = ax1.twinx()

    l1 = ax1.step(times_min, inflight, where="post", color=COLOR_PRIMARY, linewidth=2.2, label="In-Flight Concurrency (Workers)")
    l2 = ax1_twin.plot(times_min, p90_lat, "-", color=COLOR_DANGER, linewidth=1.8, label="SLO P90 Latency (ms)")
    l3 = ax1_twin.axhline(y=slo_target, color="#991b1b", linestyle=":", linewidth=1.5, label=f"SLO Target ({slo_target:.0f} ms)")

    ax1.set_ylabel("In-Flight Workers", color=COLOR_PRIMARY)
    ax1_twin.set_ylabel("P90 Latency (ms)", color=COLOR_DANGER)
    ax1.set_title("(A) Workload Traffic Influx & Controller Measured P90 Latency")
    ax1.grid(True, linestyle="--", alpha=0.5)

    for idx in stage_change_indices:
        t_val = times_min[idx]
        inf_val = inflight[idx]
        ax1.axvline(x=t_val, color=COLOR_GRAY, linestyle="--", alpha=0.4)
        ax1.text(t_val + 0.1, max(inflight) * 0.88, f"{int(inf_val)}w", fontsize=8, weight="bold", color="#334155")

    lines = l1 + l2 + [l3]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", framealpha=0.9)

    # Panel 2: Replica Scaling Dynamics & Topology Placement
    ax2 = axes[1]
    ax2.step(times_min, desired_rep, where="post", color=COLOR_PURPLE, linestyle=":", linewidth=2.0, label="Desired Replicas")
    ax2.step(times_min, ready_rep, where="post", color=COLOR_SECONDARY, linewidth=2.5, label="Ready Replicas")
    ax2.step(times_min, pending_rep, where="post", color=COLOR_ACCENT, linewidth=1.8, label="Pending Replicas")

    deadlock_mask = pending_rep > 0
    if np.any(deadlock_mask):
        ax2.fill_between(times_min, 0, pending_rep, where=deadlock_mask, color=COLOR_ACCENT, alpha=0.2, step="post", label="Pending Deadlock Area")

    if len(records) > 95:
        anomaly_t = times_min[85]
        ax2.annotate("RollingUpdate Triggered:\nOld pod evicted before new pod ready\n(nodeSelector host mismatch)",
                     xy=(anomaly_t, 1),
                     xytext=(anomaly_t - 4.5, 2.3),
                     arrowprops=dict(facecolor=COLOR_DANGER, arrowstyle="->", lw=1.2),
                     fontsize=8.5, weight="bold", color="#991b1b",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=1))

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

    # Panel 3: GPU & VRAM Utilization Across Cluster Nodes
    ax3 = axes[2]
    for node in all_nodes:
        color = NODE_COLORS.get(node, COLOR_GRAY)
        ax3.plot(times_min, node_vram[node], label=f"{node} (VRAM GB)", color=color, linewidth=2.0)

    ax3.set_ylabel("VRAM Used (GB)")
    ax3.set_title("(C) GPU VRAM Allocation Across MEC Worker Nodes")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper left", framealpha=0.9)

    # Panel 4: Node CPU Utilization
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
# 4. INTEGRATED EXECUTIVE DASHBOARD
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

    # Subplots 5 & 6: Timeline correlation
    if telemetry_records:
        t0 = telemetry_records[0]["timestamp"]
        times_min = np.array([(r["timestamp"] - t0) / 60.0 for r in telemetry_records])
        inflight = np.array([r.get("slo", {}).get("inflight", 0) for r in telemetry_records])
        p90_lat = np.array([r.get("slo", {}).get("p90_ms", 0.0) for r in telemetry_records])
        ready_rep = np.array([r.get("ready_replicas", 0) for r in telemetry_records])
        pending_rep = np.array([r.get("pending_replicas", 0) for r in telemetry_records])

        ax5 = fig.add_subplot(gs[2, 0])
        ax5_twin = ax5.twinx()
        ax5.step(times_min, inflight, where="post", color=COLOR_PRIMARY, label="In-Flight Workers")
        ax5_twin.plot(times_min, p90_lat, "-", color=COLOR_DANGER, label="Telemetry P90 (ms)")
        ax5.set_xlabel("Elapsed Time (min)")
        ax5.set_ylabel("Workers", color=COLOR_PRIMARY)
        ax5_twin.set_ylabel("P90 (ms)", color=COLOR_DANGER)
        ax5.set_title("(5) Real-Time Influx & P90 Latency Timeline")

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
    parser.add_argument("--requests", type=str, default=None, help="Path to raw per-request JSONL log (e.g. requests_*.jsonl)")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to controller telemetry JSONL")
    parser.add_argument("--output-dir", type=str, default="test/results", help="Directory to save generated charts")
    parser.add_argument("--slo-ms", type=float, default=3000.0, help="SLO latency target in ms (default: 3000.0)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve raw requests JSONL
    requests_path = args.requests
    if not requests_path:
        requests_path = find_latest_file(str(output_dir / "requests_*.jsonl"))

    # 2. Resolve summary JSON
    summary_path = args.summary
    if not summary_path:
        summary_path = find_latest_file(str(output_dir / "summary_*.json"))

    # 3. Resolve telemetry JSONL
    telemetry_path = args.telemetry
    if not telemetry_path:
        telemetry_path = find_latest_file(str(output_dir / "telemetry_*.jsonl"))

    print("=" * 70)
    print(" 5G AI EDGE VISUALIZATION ENGINE")
    print("=" * 70)
    print(f"Summary JSON   : {summary_path}")
    print(f"Requests JSONL : {requests_path}")
    print(f"Telemetry JSONL: {telemetry_path}")
    print(f"Output Dir     : {output_dir}")
    print("=" * 70)

    # Load or compute summary
    summary_data = None
    if summary_path and os.path.exists(summary_path):
        summary_data = load_json(summary_path)
    elif requests_path and os.path.exists(requests_path):
        print(f"[INFO] Computing summary metrics from raw requests log: {requests_path}")
        raw_reqs = load_requests_jsonl(requests_path)
        summary_data = compute_summary_from_requests(raw_reqs, slo_threshold_ms=args.slo_ms)

    if summary_data:
        out_summary = str(output_dir / "benchmark_performance.png")
        plot_benchmark_summary(summary_data, out_summary)
    else:
        print("[INFO] No summary JSON or requests JSONL found; skipping benchmark summary plots.")

    # Plot per-request distributions if requests log exists
    if requests_path and os.path.exists(requests_path):
        print(f"[INFO] Parsing per-request distributions from {requests_path}...")
        raw_reqs = load_requests_jsonl(requests_path)
        out_dist = str(output_dir / "requests_distribution.png")
        plot_requests_distribution(raw_reqs, out_dist, slo_threshold_ms=args.slo_ms)

    # Plot telemetry timeline if telemetry log exists
    telemetry_records = []
    if telemetry_path and os.path.exists(telemetry_path):
        telemetry_records = load_telemetry_jsonl(telemetry_path)
        out_telemetry = str(output_dir / "telemetry_timeline.png")
        slo_val = summary_data.get("config", {}).get("slo_threshold_ms", args.slo_ms) if summary_data else args.slo_ms
        plot_telemetry_timeline(telemetry_records, out_telemetry, slo_target=slo_val)
    else:
        print("[INFO] No telemetry JSONL found; skipping telemetry timeline plots.")

    # Plot integrated dashboard if both summary and telemetry are available
    if summary_data and telemetry_records:
        out_dash = str(output_dir / "integrated_dashboard.png")
        plot_integrated_dashboard(summary_data, telemetry_records, out_dash)

    print("\n[COMPLETE] All visual figures generated successfully!")


if __name__ == "__main__":
    main()
