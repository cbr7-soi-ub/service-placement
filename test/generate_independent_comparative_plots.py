#!/usr/bin/env python3
"""
Generate Independent Comparative Figures: K3s HPA vs. Proposed Controller
===========================================================================
Outputs:
1. 01_slo_latency_p90_p50_comparison.png: Standalone P90 and P50 latency curves.
2. 02_rt_composition_breakdown_comparison.png: Detailed 4-component RT breakdown:
   - 5G Network Transport (~20ms)
   - Prompt Prefill (~40ms)
   - Scheduler Queuing Delay W_q (Queue wait time)
   - Autoregressive Token Decode Time
3. 03_slo_violation_and_stability_comparison.png: SLO violation rate & eviction churn.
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


def extract_detailed_metrics(csv_path: Path) -> dict[str, dict[str, float]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    phases = ["t1", "t2", "t3", "t4"]
    out: dict[str, dict[str, float]] = {}

    for p in phases:
        succ_rows = [r for r in rows if r.get("phase") == p and r.get("http_status") == "200"]
        total_rows = [r for r in rows if r.get("phase") == p]

        if not succ_rows:
            out[p] = {
                "count_succ": 0,
                "count_total": len(total_rows),
                "rtt_p50": 0.0,
                "rtt_p90": 0.0,
                "rtt_mean": 0.0,
                "ttft_mean": 0.0,
                "decode_mean": 0.0,
                "net_mean": 20.0,
                "prefill_mean": 40.0,
                "queue_mean": 0.0,
                "viol_pct": 100.0 if total_rows else 0.0,
            }
            continue

        rtts = np.array([float(r["rtt_ms"]) for r in succ_rows])
        ttfts = np.array([float(r["ttft_ms"]) for r in succ_rows])
        decodes = rtts - ttfts

        # Architectural breakdown:
        # One-way & backhaul network latency ~15-20ms
        net_est = 20.0
        # Prompt prefill time for 64 prompt tokens on Qwen3-4B-AWQ ~40ms
        prefill_est = 40.0
        # The remainder of TTFT is vLLM FIFO scheduling queue delay W_q
        queue_est = np.maximum(0.0, ttfts - (net_est + prefill_est))

        out[p] = {
            "count_succ": len(succ_rows),
            "count_total": len(total_rows),
            "rtt_p50": float(np.percentile(rtts, 50)),
            "rtt_p90": float(np.percentile(rtts, 90)),
            "rtt_mean": float(np.mean(rtts)),
            "ttft_mean": float(np.mean(ttfts)),
            "decode_mean": float(np.mean(decodes)),
            "net_mean": net_est,
            "prefill_mean": prefill_est,
            "queue_mean": float(np.mean(queue_est)),
            "viol_pct": float(np.mean(rtts > 3000.0) * 100.0),
        }

    return out


def plot_01_latency_curves(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = ["Phase T1\n(80:20 Split)", "Phase T2\n(50:50 Split)", "Phase T3\n(20:80 Split)", "Phase T4\n(10:90 Split)"]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="SLO Threshold (3,000 ms)", zorder=2)
    ax.axhspan(3000, 20000, color="#fef2f2", alpha=0.5, zorder=0)

    # Proposed curves
    prop_p90 = [prop[p]["rtt_p90"] for p in phase_keys]
    prop_p50 = [prop[p]["rtt_p50"] for p in phase_keys]
    ax.plot(x, prop_p90, marker="o", markersize=8.5, linewidth=2.4, color="#2563eb",
            label="Proposed Controller - P90 Latency", zorder=4)
    ax.plot(x, prop_p50, marker="o", markersize=7.0, linewidth=2.0, linestyle="--", color="#60a5fa",
            label="Proposed Controller - P50 Latency", zorder=4)

    # HPA curves
    hpa_p90 = [hpa[p]["rtt_p90"] for p in phase_keys]
    hpa_p50 = [hpa[p]["rtt_p50"] for p in phase_keys]
    ax.plot(x, hpa_p90, marker="s", markersize=8.5, linewidth=2.4, color="#ea580c",
            label="Kubernetes HPA - P90 Latency", zorder=4)
    ax.plot(x, hpa_p50, marker="s", markersize=7.0, linewidth=2.0, linestyle="--", color="#fb923c",
            label="Kubernetes HPA - P50 Latency", zorder=4)

    # Value annotations
    for i in range(len(x)):
        # Proposed
        ax.annotate(f"P90: {prop_p90[i]:.0f}ms\nP50: {prop_p50[i]:.0f}ms",
                    (x[i], prop_p50[i]), textcoords="offset points", xytext=(0, -28),
                    ha="center", fontsize=8.2, fontweight="bold", color="#1d4ed8")
        # HPA
        if i == 0:
            ax.annotate(f"P90: {hpa_p90[i]:.0f}ms!\nP50: {hpa_p50[i]:.0f}ms",
                        (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8.2, fontweight="bold", color="#c2410c")
        elif i == 2:
            ax.annotate(f"HPA Eviction Churn\n(1,224 Conn Failed)",
                        (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=8.0, fontweight="bold", color="#b91c1c")
        else:
            ax.annotate(f"P90: {hpa_p90[i]:.0f}ms\nP50: {hpa_p50[i]:.0f}ms",
                        (x[i], hpa_p90[i]), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8.2, fontweight="bold", color="#c2410c")

    ax.set_title("SLO Latency Comparison: Kubernetes HPA vs. Proposed Two-Tier Controller\n(P90 & P50 Curves Across 5G Mobility Phases)",
                 fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylabel("Response Time RTT (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(800, 22000)
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.95)

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved 01 Latency Curves to: {out_file}")


def plot_02_rt_breakdown(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = ["Phase T1\n(80:20 Split)", "Phase T2\n(50:50 Split)", "Phase T3\n(20:80 Split)", "Phase T4\n(10:90 Split)"]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(12.0, 6.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    width = 0.35
    x_hpa = x - width / 2
    x_prop = x + width / 2

    # HPA layers
    hpa_net = [hpa[p]["net_mean"] for p in phase_keys]
    hpa_pref = [hpa[p]["prefill_mean"] for p in phase_keys]
    hpa_q = [hpa[p]["queue_mean"] for p in phase_keys]
    hpa_dec = [hpa[p]["decode_mean"] for p in phase_keys]

    # Proposed layers
    prop_net = [prop[p]["net_mean"] for p in phase_keys]
    prop_pref = [prop[p]["prefill_mean"] for p in phase_keys]
    prop_q = [prop[p]["queue_mean"] for p in phase_keys]
    prop_dec = [prop[p]["decode_mean"] for p in phase_keys]

    # Stack HPA
    b1_hpa = np.array(hpa_net)
    b2_hpa = b1_hpa + np.array(hpa_pref)
    b3_hpa = b2_hpa + np.array(hpa_q)

    # Stack Proposed
    b1_prop = np.array(prop_net)
    b2_prop = b1_prop + np.array(prop_pref)
    b3_prop = b2_prop + np.array(prop_q)

    # Colors
    c_net = "#94a3b8"       # Grey-slate
    c_pref = "#38bdf8"      # Light cyan/blue
    c_q_hpa = "#ea580c"     # Deep Orange (HPA Queue)
    c_q_prop = "#2563eb"    # Royal Blue (Prop Queue)
    c_dec_hpa = "#fed7aa"   # Soft peach (HPA Decode)
    c_dec_prop = "#bfdbfe"  # Soft blue (Prop Decode)

    # Draw HPA Stack
    ax.bar(x_hpa, hpa_net, width=width, label="5G Network Transport (~20ms)", color=c_net, edgecolor="#475569", zorder=3)
    ax.bar(x_hpa, hpa_pref, bottom=b1_hpa, width=width, label="Prompt Prefill (~40ms)", color=c_pref, edgecolor="#0284c7", zorder=3)
    ax.bar(x_hpa, hpa_q, bottom=b2_hpa, width=width, label="HPA: vLLM Queuing Delay (W_q)", color=c_q_hpa, edgecolor="#9a3412", zorder=3)
    ax.bar(x_hpa, hpa_dec, bottom=b3_hpa, width=width, label="HPA: Autoregressive Decode Time", color=c_dec_hpa, edgecolor="#ea580c", zorder=3)

    # Draw Proposed Stack
    ax.bar(x_prop, prop_net, width=width, color=c_net, edgecolor="#475569", zorder=3)
    ax.bar(x_prop, prop_pref, bottom=b1_prop, width=width, color=c_pref, edgecolor="#0284c7", zorder=3)
    ax.bar(x_prop, prop_q, bottom=b2_prop, width=width, label="Proposed: vLLM Queuing Delay (W_q)", color=c_q_prop, edgecolor="#1e40af", zorder=3)
    ax.bar(x_prop, prop_dec, bottom=b3_prop, width=width, label="Proposed: Autoregressive Decode Time", color=c_dec_prop, edgecolor="#2563eb", zorder=3)

    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="SLO Threshold (3,000 ms)", zorder=2)

    # Text totals on top
    for i in range(len(x)):
        tot_hpa = hpa[phase_keys[i]]["rtt_mean"]
        tot_prop = prop[phase_keys[i]]["rtt_mean"]
        ax.text(x_hpa[i], tot_hpa + 110, f"HPA:\n{tot_hpa:.0f}ms", ha="center", fontsize=7.8, fontweight="bold", color="#9a3412")
        ax.text(x_prop[i], tot_prop + 110, f"Prop:\n{tot_prop:.0f}ms", ha="center", fontsize=7.8, fontweight="bold", color="#1e40af")

    ax.set_title("Response Time (RT) Composition Breakdown across Mobility Phases\n(5G Network Transport vs. Prefill vs. Scheduler Queue W_q vs. Decode)",
                 fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylabel("Mean Response Time Composition (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 8500)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved 02 RT Breakdown to: {out_file}")


def plot_03_slo_violations(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = ["Phase T1\n(80:20 Split)", "Phase T2\n(50:50 Split)", "Phase T3\n(20:80 Split)", "Phase T4\n(10:90 Split)"]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    hpa_viol = [hpa[p]["viol_pct"] for p in phase_keys]
    prop_viol = [prop[p]["viol_pct"] for p in phase_keys]

    ax.plot(x, prop_viol, marker="o", markersize=9.0, linewidth=2.5, color="#2563eb",
            label="Proposed Controller (Adaptive Guarded)", zorder=4)
    ax.plot(x, hpa_viol, marker="s", markersize=9.0, linewidth=2.5, color="#ea580c",
            label="Kubernetes HPA (GPU Util Threshold)", zorder=4)

    for i in range(len(x)):
        ax.annotate(f"{prop_viol[i]:.1f}%", (x[i], prop_viol[i]), textcoords="offset points", xytext=(0, -18),
                     ha="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")
        ax.annotate(f"{hpa_viol[i]:.1f}%", (x[i], hpa_viol[i]), textcoords="offset points", xytext=(0, 10),
                     ha="center", fontsize=8.5, fontweight="bold", color="#c2410c")

    ax.annotate("HPA Eviction Churn (T3):\nDCGM GPU util dropped < 75% -> HPA triggered\npremature scale-down & evicted pod, failing 1,224 reqs!",
                 xy=(2, hpa_viol[2]), xytext=(1.4, 75.0),
                 arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7ed", edgecolor="#fdba74", lw=1),
                 fontsize=8.0, fontweight="bold", color="#9a3412", ha="center")

    ax.set_title("SLO Violation Rate & Autoscaler Stability across 5G Mobility Phases\n(Threshold > 3,000 ms)",
                 fontsize=12.5, fontweight="bold", color="#0f172a", pad=12)
    ax.set_ylabel("SLO Violation Rate (%)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(-10, 105)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95)

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved 03 SLO Violations to: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Separated Comparative Analysis Figures")
    parser.add_argument("--hpa-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_k3s_hpa/requests_baseline_1793346706.csv"))
    parser.add_argument("--prop-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_proposed_controller/requests_baseline_1793347146.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/comparative_hpa_vs_proposed"))
    args = parser.parse_args()

    hpa = extract_detailed_metrics(args.hpa_csv)
    prop = extract_detailed_metrics(args.prop_csv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Independent Latency Curves
    plot_01_latency_curves(hpa, prop, args.out_dir / "01_slo_latency_p90_p50_comparison.png")

    # 2. Independent RT Breakdown
    plot_02_rt_breakdown(hpa, prop, args.out_dir / "02_rt_composition_breakdown_comparison.png")

    # 3. Independent SLO Violations & Stability
    plot_03_slo_violations(hpa, prop, args.out_dir / "03_slo_violation_and_stability_comparison.png")

    # Also save individual copies in their respective run directories
    hpa_dir = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_k3s_hpa")
    prop_dir = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_proposed_controller")

    import shutil
    for fname in ["01_slo_latency_p90_p50_comparison.png", "02_rt_composition_breakdown_comparison.png", "03_slo_violation_and_stability_comparison.png"]:
        shutil.copy2(args.out_dir / fname, hpa_dir / fname)
        shutil.copy2(args.out_dir / fname, prop_dir / fname)
    print(f"[✓] Also organized and copied all plots into respective run directories:\n    - {hpa_dir}\n    - {prop_dir}")


if __name__ == "__main__":
    main()
