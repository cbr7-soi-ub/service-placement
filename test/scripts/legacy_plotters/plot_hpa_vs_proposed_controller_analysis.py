#!/usr/bin/env python3
"""
Comprehensive Comparative Analysis: K3s HPA vs. Proposed Two-Tier Controller
=============================================================================
Visualizes:
1. Panel A: SLO Latency (P90 and P50) of both approaches across mobility phases (t1 -> t4).
2. Panel B: Response Time (RT) Composition Breakdown (TTFT vs. Decode Time) per phase.
3. Panel C: SLO Violation Rate (%) & Execution Stability (Success Rate / Churn).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    repo_venv = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python3"
    if repo_venv.is_file() and sys.executable != str(repo_venv):
        os.execv(str(repo_venv), [str(repo_venv)] + sys.argv)
    raise


def parse_request_records(csv_path: Path) -> dict[str, dict[str, float]]:
    phases = ["t1", "t2", "t3", "t4"]
    metrics: dict[str, dict[str, float]] = {}

    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV at: {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Consider all successful requests (http_status == 200)
    for p in phases:
        p_rows = [r for r in rows if r.get("phase") == p and r.get("http_status") == "200"]
        all_p_rows = [r for r in rows if r.get("phase") == p]

        if not p_rows:
            metrics[p] = {
                "n_succ": 0,
                "n_total": len(all_p_rows),
                "rtt_p50": 0.0,
                "rtt_p90": 0.0,
                "rtt_mean": 0.0,
                "ttft_p50": 0.0,
                "ttft_p90": 0.0,
                "ttft_mean": 0.0,
                "decode_mean": 0.0,
                "slo_viol_pct": 100.0 if all_p_rows else 0.0,
            }
            continue

        rtts = np.array([float(r["rtt_ms"]) for r in p_rows])
        ttfts = np.array([float(r["ttft_ms"]) for r in p_rows])
        decodes = rtts - ttfts
        viols = np.mean(rtts > 3000.0) * 100.0

        metrics[p] = {
            "n_succ": len(p_rows),
            "n_total": len(all_p_rows),
            "rtt_p50": float(np.percentile(rtts, 50)),
            "rtt_p90": float(np.percentile(rtts, 90)),
            "rtt_mean": float(np.mean(rtts)),
            "ttft_p50": float(np.percentile(ttfts, 50)),
            "ttft_p90": float(np.percentile(ttfts, 90)),
            "ttft_mean": float(np.mean(ttfts)),
            "decode_mean": float(np.mean(decodes)),
            "slo_viol_pct": float(viols),
        }

    return metrics


def generate_comparative_plot(hpa_csv: Path, prop_csv: Path, output_png: Path) -> None:
    hpa = parse_request_records(hpa_csv)
    prop = parse_request_records(prop_csv)

    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "T1\n(80:20)",
        "T2\n(50:50)",
        "T3\n(20:80)",
        "T4\n(10:90)",
    ]
    x = np.arange(len(phase_keys))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 8.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    fig.suptitle(
        "Empirical Comparison: Kubernetes HPA Baseline vs. Proposed Two-Tier 5G Controller",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.965,
    )
    plt.figtext(
        0.5,
        0.925,
        "14 UEs Workload | Dual vLLM Replicas (Qwen3-4B-AWQ) | Open5GS 5G SA Testbed | Target SLO = 3,000 ms",
        ha="center",
        fontsize=10.0,
        fontstyle="italic",
        color="#475569",
    )

    # -------------------------------------------------------------------------
    # Panel A: SLO Latency (P90 & P50) for Both Approaches
    # -------------------------------------------------------------------------
    ax1.set_title("Panel A: SLO Latency Curves (P90 & P50)\n(Stability Under Mobility Shifts)",
                  fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="SLO Threshold (3,000 ms)", zorder=2)
    ax1.axhspan(3000, 18000, color="#fef2f2", alpha=0.45, zorder=0)

    # Proposed Controller: Blue Curves
    prop_p90 = [prop[p]["rtt_p90"] for p in phase_keys]
    prop_p50 = [prop[p]["rtt_p50"] for p in phase_keys]
    ax1.plot(x, prop_p90, marker="o", markersize=8.0, linewidth=2.3, color="#2563eb",
             label="Proposed Controller - P90", zorder=4)
    ax1.plot(x, prop_p50, marker="o", markersize=6.5, linewidth=1.8, linestyle="--", color="#3b82f6",
             label="Proposed Controller - P50", zorder=3)

    # HPA Baseline: Orange Curves
    hpa_p90 = [hpa[p]["rtt_p90"] for p in phase_keys]
    hpa_p50 = [hpa[p]["rtt_p50"] for p in phase_keys]
    ax1.plot(x, hpa_p90, marker="s", markersize=8.0, linewidth=2.3, color="#ea580c",
             label="Kubernetes HPA - P90", zorder=4)
    ax1.plot(x, hpa_p50, marker="s", markersize=6.5, linewidth=1.8, linestyle="--", color="#f97316",
             label="Kubernetes HPA - P50", zorder=3)

    # Text Annotations for Panel A
    for i in range(len(x)):
        # Proposed values: annotated below points
        ax1.annotate(f"P90: {prop_p90[i]:.0f}ms\nP50: {prop_p50[i]:.0f}ms",
                     (x[i], prop_p50[i]), textcoords="offset points", xytext=(0, -26),
                     ha="center", fontsize=7.8, fontweight="bold", color="#1d4ed8")

        # HPA values: annotated above points (adjust t1 specifically)
        if i == 0:
            ax1.annotate(f"P90: {hpa_p90[i]:.0f}ms!\nP50: {hpa_p50[i]:.0f}ms",
                         (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=7.8, fontweight="bold", color="#c2410c")
        elif i == 2:
            ax1.annotate(f"HPA Churn\n(1224 fail)",
                         (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 10),
                         ha="center", fontsize=7.8, fontweight="bold", color="#b91c1c")
        else:
            ax1.annotate(f"P90: {hpa_p90[i]:.0f}ms",
                         (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=7.8, fontweight="bold", color="#c2410c")

    ax1.set_ylabel("Response Time (ms)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax1.set_ylim(500, 18500)
    ax1.set_yscale("log")
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel B: Breakdown of Response Time Composition (TTFT vs. Decode)
    # -------------------------------------------------------------------------
    ax2.set_title("Panel B: Response Time (RT) Breakdown\n(TTFT Prefill vs. Autoregressive Decode)",
                  fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)

    width = 0.35
    x_hpa = x - width / 2
    x_prop = x + width / 2

    # HPA Data
    hpa_ttft = [hpa[p]["ttft_mean"] for p in phase_keys]
    hpa_dec = [hpa[p]["decode_mean"] for p in phase_keys]

    # Proposed Data
    prop_ttft = [prop[p]["ttft_mean"] for p in phase_keys]
    prop_dec = [prop[p]["decode_mean"] for p in phase_keys]

    # Stacked Bars for HPA
    p1 = ax2.bar(x_hpa, hpa_ttft, width=width, label="HPA: TTFT (Prefill + Queue)", color="#ea580c", edgecolor="#9a3412", zorder=3)
    p2 = ax2.bar(x_hpa, hpa_dec, bottom=hpa_ttft, width=width, label="HPA: Decode Time", color="#fed7aa", edgecolor="#ea580c", zorder=3)

    # Stacked Bars for Proposed
    p3 = ax2.bar(x_prop, prop_ttft, width=width, label="Proposed: TTFT (Prefill + Queue)", color="#2563eb", edgecolor="#1e40af", zorder=3)
    p4 = ax2.bar(x_prop, prop_dec, bottom=prop_ttft, width=width, label="Proposed: Decode Time", color="#bfdbfe", edgecolor="#2563eb", zorder=3)

    ax2.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="SLO (3,000 ms)", zorder=2)

    # Annotate total mean RT on top of each bar
    for i in range(len(x)):
        tot_hpa = hpa_ttft[i] + hpa_dec[i]
        tot_prop = prop_ttft[i] + prop_dec[i]
        ax2.text(x_hpa[i], tot_hpa + 100, f"{tot_hpa:.0f}ms", ha="center", fontsize=7.6, fontweight="bold", color="#9a3412")
        ax2.text(x_prop[i], tot_prop + 100, f"{tot_prop:.0f}ms", ha="center", fontsize=7.6, fontweight="bold", color="#1e40af")

    ax2.set_ylabel("Mean Response Time Breakdown (ms)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 8500)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel C: SLO Violation Rate & Churn Analysis
    # -------------------------------------------------------------------------
    ax3.set_title("Panel C: SLO Violation Rate (% > 3,000 ms)\n(Autoscaler Hysteresis & Guard Comparison)",
                  fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)

    hpa_viol = [hpa[p]["slo_viol_pct"] for p in phase_keys]
    prop_viol = [prop[p]["slo_viol_pct"] for p in phase_keys]

    ax3.plot(x, prop_viol, marker="o", markersize=8.5, linewidth=2.5, color="#2563eb",
             label="Proposed Controller (Adaptive Guarded)", zorder=4)
    ax3.plot(x, hpa_viol, marker="s", markersize=8.5, linewidth=2.5, color="#ea580c",
             label="Kubernetes HPA (GPU Util Threshold)", zorder=4)

    for i in range(len(x)):
        ax3.annotate(f"{prop_viol[i]:.1f}%", (x[i], prop_viol[i]), textcoords="offset points", xytext=(0, -18),
                     ha="center", fontsize=8.2, fontweight="bold", color="#1d4ed8")
        ax3.annotate(f"{hpa_viol[i]:.1f}%", (x[i], hpa_viol[i]), textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8.2, fontweight="bold", color="#c2410c")

    # Callout for HPA instability
    ax3.annotate("HPA Eviction Churn (t3):\nDCGM GPU util dropped < 75% -> HPA triggered\npremature scale-down & evicted pod, failing 1224 reqs!",
                 xy=(2, hpa_viol[2]), xytext=(1.2, 75.0),
                 arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74", lw=1),
                 fontsize=7.8, fontweight="bold", color="#9a3412", ha="center")

    ax3.set_ylabel("SLO Violation Rate (%)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax3.set_xticks(x)
    ax3.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax3.set_ylim(-10, 110)
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Bottom Takeaway Box
    # -------------------------------------------------------------------------
    takeaway = (
        "CORE EXPERIMENTAL TAKEAWAY FOR LECTURER:\n"
        "1. Latency Breakdown (Panel B): TTFT (prompt prefill + queue wait) accounts for ~60-70% of total response time, while Autoregressive Decode remains flat (~1,320 ms). "
        "High queuing in HPA during scaling churn drives TTFT to 5,074 ms in t1.\n"
        "2. Stability vs. Churn (Panel C): Kubernetes GPU-HPA oscillates: when GPU utilization briefly dips below 75%, HPA prematurely scales down to 1 pod, causing endpoint dropouts "
        "(1,224 connection failures in t3) and 89.8% violations in t4. In contrast, the Proposed Controller uses Little's Law queueing guards and cooldown stabilization, "
        "maintaining 100% request completion with predictable P50 (~3,000 ms) and P90 (~4,220 ms)."
    )
    bbox_props = dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2)
    fig.text(0.5, 0.075, takeaway, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#334155", bbox=bbox_props, wrap=True)

    plt.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.23, wspace=0.22)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated and saved comparative analysis plot to: {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate K3s HPA vs Proposed Controller Comparative Analysis Plot")
    parser.add_argument("--hpa-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_k3s_hpa/requests_baseline_1793346706.csv"))
    parser.add_argument("--prop-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_proposed_controller/requests_baseline_1793347146.csv"))
    parser.add_argument("--output", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/hpa_vs_proposed_controller_analysis.png"))
    args = parser.parse_args()

    generate_comparative_plot(args.hpa_csv, args.prop_csv, args.output)


if __name__ == "__main__":
    main()

