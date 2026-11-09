#!/usr/bin/env python3
"""Reproducible plotting script for Arm A (KEDA Waiting-Queue Baseline) ramp results.

Conforms to repository instructions:
- Connects every ordered sample against phase index.
- Retains repeated load tiers (e.g. ascent vs descent) as distinct phases.
- Includes standalone SVG fallbacks so strokes remain visible without injected CSS.
- Explicit metric labels, units, and non-overlapping legends outside data axes.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PHASE_LABELS = ["2", "8", "16", "32", "50", "32", "16", "8", "2"]


def load_summary(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def plot_latency_and_scaling(data: list[dict], out_path: Path) -> None:
    phases = list(range(len(data)))
    ttft_p50 = [float(row["ttft_p50_ms"]) for row in data]
    ttft_p90 = [float(row["ttft_p90_ms"]) for row in data]
    rtt_p50 = [float(row["rtt_p50_ms"]) for row in data]
    rtt_p90 = [float(row["rtt_p90_ms"]) for row in data]
    attainment = [float(row["all_attempt_joint_attainment_pct"]) for row in data]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    plt.subplots_adjust(hspace=0.28, top=0.87, bottom=0.10, right=0.88, left=0.10)

    # Panel 1: TTFT vs SLO (1000 ms)
    ax1.plot(phases, ttft_p50, marker="o", color="#1F618D", lw=2.2, label="TTFT P50 (ms)")
    ax1.plot(phases, ttft_p90, marker="s", color="#B01E28", lw=2.0, linestyle="--", label="TTFT P90 (ms)")
    ax1.axhline(1000.0, color="#C0392B", linestyle=":", lw=1.5, label="TTFT SLO (1000ms)")
    ax1.set_ylabel("TTFT (ms)", fontsize=11, fontweight="bold")
    ax1.set_title("Time-to-First-Token (TTFT) Dynamics across Offered Load", fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    # Panel 2: E2E Response Time (RTT) vs SLO (3000 ms)
    ax2.plot(phases, rtt_p50, marker="o", color="#27AE60", lw=2.2, label="RTT P50 (ms)")
    ax2.plot(phases, rtt_p90, marker="s", color="#D35400", lw=2.0, linestyle="--", label="RTT P90 (ms)")
    ax2.axhline(3000.0, color="#962D3E", linestyle=":", lw=1.5, label="RTT SLO (3000ms)")
    ax2.set_ylabel("Response RTT (ms)", fontsize=11, fontweight="bold")
    ax2.set_title("End-to-End Response Time (RTT) across Offered Load", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    # Panel 3: all-attempt joint SLO attainment
    ax3.plot(phases, attainment, marker="D", color="#8E44AD", lw=2.4, linestyle="--", label="Joint SLO Attainment (%)")
    ax3.set_ylabel("Attainment (%)", fontsize=11, fontweight="bold")
    ax3.set_ylim(-5, 105)
    ax3.set_title("Joint Latency Attainment across Load Tiers", fontsize=12, fontweight="bold", pad=10)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.set_xticks(phases)
    ax3.set_xticklabels(PHASE_LABELS, rotation=25, ha="right", fontsize=9.5)
    ax3.set_xlabel("Concurrent UEs (ramp order)", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    fig.suptitle(
        "Arm A: KEDA Waiting-Queue Autoscaler Baseline (Load Ramp Performance)\n"
        "Policy: Aggregate Queue Scaler (Threshold=6 waiting reqs/rep, HPA 1-3, 180s Cooldown)",
        fontsize=13, fontweight="bold", y=0.97
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    png_path = out_path.with_suffix(".png")
    plt.savefig(png_path, format="png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Generated {out_path} and {png_path}")


def plot_resource_breakdown(data: list[dict], out_path: Path) -> None:
    phases = list(range(len(data)))
    rate_rps = [float(row["rate_rps"]) for row in data]
    goodput_rps = [float(row["goodput_slo_rps"]) for row in data]
    tok_rps = [float(row["rate_tok_per_sec"]) for row in data]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    plt.subplots_adjust(hspace=0.25, top=0.88, bottom=0.12, right=0.85, left=0.10)

    # Throughput (req/s)
    ax1.plot(phases, rate_rps, marker="o", color="#2980B9", lw=2.2, linestyle="--", label="Completed requests (req/s)")
    ax1.plot(phases, goodput_rps, marker="s", color="#D35400", lw=2.2, linestyle="--", label="Joint SLO goodput (req/s)")
    ax1.set_ylabel("Requests / sec", fontsize=11, fontweight="bold")
    ax1.set_title("Completed throughput and SLO goodput", fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    # Token Generation Rate
    ax2.plot(phases, tok_rps, marker="^", color="#27AE60", lw=2.2, label="Generation Rate (tok/s)")
    ax2.set_ylabel("Tokens / sec", fontsize=11, fontweight="bold")
    ax2.set_title("Server Token Generation Throughput (tok/s)", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_xticks(phases)
    ax2.set_xticklabels(PHASE_LABELS, rotation=25, ha="right", fontsize=9.5)
    ax2.set_xlabel("Concurrent UEs (ramp order)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    fig.suptitle(
        "Arm A: KEDA Baseline System Throughput & Token Generation Capacity",
        fontsize=13, fontweight="bold", y=0.96
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, format="svg", bbox_inches="tight")
    png_path = out_path.with_suffix(".png")
    plt.savefig(png_path, format="png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Generated {out_path} and {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Path to unified_benchmark_summary.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("plots"), help="Output directory for plots")
    args = parser.parse_args()

    data = load_summary(args.summary)
    if [int(row["workload_ue"]) for row in data] != [2, 8, 16, 32, 50, 32, 16, 8, 2]:
        raise RuntimeError("Summary does not contain the expected nine ordered workload phases")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_latency_and_scaling(data, args.out_dir / "arm_a_keda_baseline_latency.svg")
    plot_resource_breakdown(data, args.out_dir / "arm_a_keda_baseline_throughput.svg")


if __name__ == "__main__":
    main()
