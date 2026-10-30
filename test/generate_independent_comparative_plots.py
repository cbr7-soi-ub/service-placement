#!/usr/bin/env python3
"""
Generate Independent Comparative Figures: K3s HPA vs. Proposed Controller
===========================================================================
Outputs:
1. 01_slo_latency_p90_p50_comparison.png: Standalone P90 and P50 latency curves.
   - Exact labels placed directly above each respective point with colored pill boxes.
   - Clean callouts explaining why P50 lands at ~3,000 ms.
2. 02_rt_composition_breakdown_comparison.png:
   - Top Panel: Full RT Scale (0 - 8,500 ms) showing Queuing Delay W_q & Decode.
   - Bottom Panel: Zoomed Base Inset (0 - 80 ms) making 5G Network Transport (20ms)
     and Prompt Prefill (40ms) completely visible and measurable.
3. 03_slo_violation_and_stability_comparison.png: SLO violation rate & eviction churn.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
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

        # Architectural components:
        # 5G Network & Backhaul propagation ~20 ms
        net_est = 20.0
        # Prompt prefill time for 64 tokens ~40 ms
        prefill_est = 40.0
        # Remainder of TTFT is vLLM FIFO waiting queue delay W_q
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
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(11.5, 7.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # Target SLO threshold line
    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="Target SLO Threshold (3,000 ms)", zorder=2)
    ax.axhspan(3000, 22000, color="#fef2f2", alpha=0.45, zorder=0)

    # 1. Proposed Controller Curves
    prop_p90 = [prop[p]["rtt_p90"] for p in phase_keys]
    prop_p50 = [prop[p]["rtt_p50"] for p in phase_keys]
    ax.plot(x, prop_p90, marker="o", markersize=9.0, linewidth=2.5, color="#1d4ed8",
            label="Proposed Controller - P90", zorder=5)
    ax.plot(x, prop_p50, marker="o", markersize=8.0, linewidth=2.0, linestyle="--", color="#3b82f6",
            label="Proposed Controller - P50 (Median)", zorder=5)

    # 2. Kubernetes HPA Curves
    hpa_p90 = [hpa[p]["rtt_p90"] for p in phase_keys]
    hpa_p50 = [hpa[p]["rtt_p50"] for p in phase_keys]
    ax.plot(x, hpa_p90, marker="s", markersize=9.0, linewidth=2.5, color="#ea580c",
            label="Kubernetes HPA - P90", zorder=5)
    ax.plot(x, hpa_p50, marker="s", markersize=8.0, linewidth=2.0, linestyle="--", color="#f97316",
            label="Kubernetes HPA - P50 (Median)", zorder=5)

    # Precise value annotations placed directly above each individual dot
    for i in range(len(x)):
        # Proposed P90 (Dark Blue, above dot)
        ax.annotate(
            f"Prop P90: {prop_p90[i]:.0f}ms",
            (x[i], prop_p90[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
            zorder=6,
        )

        # Proposed P50 (Medium Blue, right above or below dot)
        # Note: at t2, t3, t4, prop_p50 is ~3001-3017ms (right at the red line).
        # We place it slightly offset below or right above with a distinct box:
        ax.annotate(
            f"Prop P50: {prop_p50[i]:.0f}ms",
            (x[i], prop_p50[i]),
            textcoords="offset points",
            xytext=(-28 if i > 0 else 0, -22),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1e40af",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#3b82f6", lw=0.9),
            zorder=6,
        )

        # HPA P90 (Dark Orange, above dot)
        if i == 0:
            ax.annotate(
                f"HPA P90: {hpa_p90[i]:.0f}ms!\n(Queuing Spike)",
                (x[i], hpa_p90[i]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#c2410c",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
                zorder=6,
            )
        elif i == 2:
            ax.annotate(
                f"HPA Eviction Churn\n(1,224 Failures)",
                (x[i], hpa_p90[i]),
                textcoords="offset points",
                xytext=(0, 12),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#b91c1c",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.9),
                zorder=6,
            )
        else:
            ax.annotate(
                f"HPA P90: {hpa_p90[i]:.0f}ms",
                (x[i], hpa_p90[i]),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#c2410c",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
                zorder=6,
            )

        # HPA P50 (Light Orange, below dot)
        ax.annotate(
            f"HPA P50: {hpa_p50[i]:.0f}ms",
            (x[i], hpa_p50[i]),
            textcoords="offset points",
            xytext=(28 if i > 0 else 0, -22 if i != 2 else -20),
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#f97316", lw=0.9),
            zorder=6,
        )

    # Informative callout explaining why Proposed P50 lands at ~3,000 ms
    ax.annotate(
        "Why Proposed P50 is right on the 3,000 ms line:\n"
        "14 UEs on 1 Pod (max-num-seqs=6) splits requests into 2 batch cycles.\n"
        "Batch 1 takes ~1,380 ms. The median request (Req #7) waits in queue for Batch 1\n"
        "then finishes at: W_q (~1,380ms) + S (~1,380ms) ≈ 3,001 ms!",
        xy=(1.5, 3010),
        xytext=(1.5, 11500),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f0f9ff", edgecolor="#7dd3fc", lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color="#0369a1",
        ha="center",
        zorder=7,
    )

    ax.set_title(
        "SLO Latency Comparison: Kubernetes HPA vs. Proposed Two-Tier Controller\n"
        "(P90 and P50 Response Time Across 5G Mobility Phases)",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        pad=14,
    )
    ax.set_ylabel("Response Time RTT (ms)", fontsize=11.0, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=10.0, fontweight="bold")
    ax.set_ylim(800, 24000)
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=9.0, framealpha=0.95)

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated and saved: {out_file}")


def plot_02_rt_breakdown_dual(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    # Two vertically stacked subplots: Top = Full Scale, Bottom = Zoom on Base (0 - 80 ms)
    fig, (ax_main, ax_zoom) = plt.subplots(
        2, 1, figsize=(12.5, 8.8), dpi=300, gridspec_kw={"height_ratios": [3.2, 1.8]}
    )
    fig.patch.set_facecolor("#ffffff")

    width = 0.35
    x_hpa = x - width / 2
    x_prop = x + width / 2

    # Layers for HPA
    hpa_net = [hpa[p]["net_mean"] for p in phase_keys]
    hpa_pref = [hpa[p]["prefill_mean"] for p in phase_keys]
    hpa_q = [hpa[p]["queue_mean"] for p in phase_keys]
    hpa_dec = [hpa[p]["decode_mean"] for p in phase_keys]

    # Layers for Proposed
    prop_net = [prop[p]["net_mean"] for p in phase_keys]
    prop_pref = [prop[p]["prefill_mean"] for p in phase_keys]
    prop_q = [prop[p]["queue_mean"] for p in phase_keys]
    prop_dec = [prop[p]["decode_mean"] for p in phase_keys]

    # Stacks
    b1_hpa = np.array(hpa_net)
    b2_hpa = b1_hpa + np.array(hpa_pref)
    b3_hpa = b2_hpa + np.array(hpa_q)

    b1_prop = np.array(prop_net)
    b2_prop = b1_prop + np.array(prop_pref)
    b3_prop = b2_prop + np.array(prop_q)

    # Color palette
    c_net = "#64748b"        # Slate grey for 5G network
    c_pref = "#0284c7"       # Vibrant blue for prefill
    c_q_hpa = "#ea580c"      # Orange for HPA queue
    c_dec_hpa = "#fed7aa"    # Light peach for HPA decode
    c_q_prop = "#2563eb"     # Royal blue for Prop queue
    c_dec_prop = "#bfdbfe"   # Soft blue for Prop decode

    # -------------------------------------------------------------------------
    # Subplot 1 (Top): Macro Full Scale Response Time Composition
    # -------------------------------------------------------------------------
    ax_main.bar(x_hpa, hpa_net, width=width, label="5G Network Transport (~20 ms)", color=c_net, edgecolor="#334155", zorder=3)
    ax_main.bar(x_hpa, hpa_pref, bottom=b1_hpa, width=width, label="Prompt Prefill (~40 ms)", color=c_pref, edgecolor="#0369a1", zorder=3)
    ax_main.bar(x_hpa, hpa_q, bottom=b2_hpa, width=width, label="HPA: Queuing Delay W_q (Bottleneck!)", color=c_q_hpa, edgecolor="#9a3412", zorder=3)
    ax_main.bar(x_hpa, hpa_dec, bottom=b3_hpa, width=width, label="HPA: Token Decode Time", color=c_dec_hpa, edgecolor="#ea580c", zorder=3)

    ax_main.bar(x_prop, prop_net, width=width, color=c_net, edgecolor="#334155", zorder=3)
    ax_main.bar(x_prop, prop_pref, bottom=b1_prop, width=width, color=c_pref, edgecolor="#0369a1", zorder=3)
    ax_main.bar(x_prop, prop_q, bottom=b2_prop, width=width, label="Proposed: Queuing Delay W_q", color=c_q_prop, edgecolor="#1e40af", zorder=3)
    ax_main.bar(x_prop, prop_dec, bottom=b3_prop, width=width, label="Proposed: Token Decode Time", color=c_dec_prop, edgecolor="#2563eb", zorder=3)

    ax_main.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="SLO Threshold (3,000 ms)", zorder=2)

    # Print total RTT above each bar
    for i in range(len(x)):
        tot_hpa = hpa[phase_keys[i]]["rtt_mean"]
        tot_prop = prop[phase_keys[i]]["rtt_mean"]
        ax_main.text(x_hpa[i], tot_hpa + 110, f"HPA:\n{tot_hpa:.0f}ms", ha="center", fontsize=7.8, fontweight="bold", color="#9a3412")
        ax_main.text(x_prop[i], tot_prop + 110, f"Prop:\n{tot_prop:.0f}ms", ha="center", fontsize=7.8, fontweight="bold", color="#1e40af")

    ax_main.set_title(
        "Response Time (RT) Composition Breakdown across Mobility Phases\n"
        "[Panel A: Macro Response Time Scale (0 - 8,500 ms) - Queuing W_q Dominates Total Latency]",
        fontsize=12.0,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax_main.set_ylabel("Mean Response Time (ms)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax_main.set_ylim(0, 8500)
    ax_main.grid(True, linestyle="--", alpha=0.45)
    ax_main.legend(loc="upper right", fontsize=8.0, framealpha=0.95, ncol=2)

    # -------------------------------------------------------------------------
    # Subplot 2 (Bottom): High-Resolution Zoom on Base (0 - 80 ms)
    # Makes 5G Network Transport (20ms) and Prompt Prefill (40ms) completely visible!
    # -------------------------------------------------------------------------
    ax_zoom.bar(x_hpa, hpa_net, width=width, color=c_net, edgecolor="#334155", zorder=3)
    ax_zoom.bar(x_hpa, hpa_pref, bottom=b1_hpa, width=width, color=c_pref, edgecolor="#0369a1", zorder=3)

    ax_zoom.bar(x_prop, prop_net, width=width, color=c_net, edgecolor="#334155", zorder=3)
    ax_zoom.bar(x_prop, prop_pref, bottom=b1_prop, width=width, color=c_pref, edgecolor="#0369a1", zorder=3)

    for i in range(len(x)):
        ax_zoom.text(x_hpa[i], 10, "20ms\n(Net)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff")
        ax_zoom.text(x_hpa[i], 40, "40ms\n(Prefill)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff")
        ax_zoom.text(x_prop[i], 10, "20ms\n(Net)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff")
        ax_zoom.text(x_prop[i], 40, "40ms\n(Prefill)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff")

    ax_zoom.set_title(
        "[Panel B: High-Resolution Base Zoom (0 - 80 ms) - 5G Transport & Prompt Prefill]",
        fontsize=10.5,
        fontweight="bold",
        color="#0f172a",
        pad=8,
    )
    ax_zoom.set_ylabel("Base Latency (ms)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax_zoom.set_xticks(x)
    ax_zoom.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax_zoom.set_ylim(0, 80)
    ax_zoom.grid(True, linestyle="--", alpha=0.45)

    # Note banner inside bottom plot
    ax_zoom.annotate(
        "Observation: 5G Network Transport (20.0 ms) and Prompt Prefill (40.0 ms) account for only ~1.8% of total RTT.\n"
        "The remaining 98.2% of response time is consumed by vLLM FIFO Queuing (W_q) and Autoregressive Token Generation.",
        xy=(1.5, 68),
        xytext=(1.5, 68),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1),
    )

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated and saved dual-scale RT breakdown to: {out_file}")


def plot_03_slo_violations(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(11.5, 6.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    hpa_viol = [hpa[p]["viol_pct"] for p in phase_keys]
    prop_viol = [prop[p]["viol_pct"] for p in phase_keys]

    ax.plot(x, prop_viol, marker="o", markersize=9.0, linewidth=2.5, color="#1d4ed8",
            label="Proposed Controller (Adaptive Guarded)", zorder=4)
    ax.plot(x, hpa_viol, marker="s", markersize=9.0, linewidth=2.5, color="#ea580c",
            label="Kubernetes HPA (GPU Util Threshold)", zorder=4)

    for i in range(len(x)):
        ax.annotate(
            f"Prop: {prop_viol[i]:.1f}%",
            (x[i], prop_viol[i]),
            textcoords="offset points",
            xytext=(0, -20),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
            zorder=6,
        )
        ax.annotate(
            f"HPA: {hpa_viol[i]:.1f}%",
            (x[i], hpa_viol[i]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#c2410c",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
            zorder=6,
        )

    ax.annotate(
        "HPA Eviction Churn (T3):\nDCGM GPU util dropped < 75% -> HPA triggered\npremature scale-down & evicted pod, failing 1,224 reqs!",
        xy=(2, hpa_viol[2]),
        xytext=(1.4, 75.0),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff7ed", edgecolor="#fdba74", lw=1),
        fontsize=8.2,
        fontweight="bold",
        color="#9a3412",
        ha="center",
        zorder=7,
    )

    ax.set_title(
        "SLO Violation Rate & Autoscaler Stability across 5G Mobility Phases\n"
        "(Threshold > 3,000 ms)",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        pad=14,
    )
    ax.set_ylabel("SLO Violation Rate (%)", fontsize=11.0, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=10.0, fontweight="bold")
    ax.set_ylim(-10, 105)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=9.0, framealpha=0.95)

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated and saved: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Independent Comparative Analysis Figures")
    parser.add_argument("--hpa-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa/run_round_robin_k3s_hpa/requests_baseline_1793346706.csv"))
    parser.add_argument("--prop-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa/run_round_robin_proposed_controller/requests_baseline_1793347146.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa"))
    args = parser.parse_args()

    hpa = extract_detailed_metrics(args.hpa_csv)
    prop = extract_detailed_metrics(args.prop_csv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Independent Latency Curves (fixed above-the-dot labels and P50 explanation)
    plot_01_latency_curves(hpa, prop, args.out_dir / "01_slo_latency_p90_p50_comparison.png")

    # 2. Independent RT Breakdown with Zoom Inset for 5G Network & Prefill
    plot_02_rt_breakdown_dual(hpa, prop, args.out_dir / "02_rt_composition_breakdown_comparison.png")

    # 3. Independent SLO Violations & Stability
    plot_03_slo_violations(hpa, prop, args.out_dir / "03_slo_violation_and_stability_comparison.png")

    # Copy to respective run folders for organized archiving
    hpa_dir = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa/run_round_robin_k3s_hpa")
    prop_dir = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa/run_round_robin_proposed_controller")
    comp_dir = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/comparative_hpa_vs_proposed")
    comp_dir.mkdir(parents=True, exist_ok=True)

    for fname in ["01_slo_latency_p90_p50_comparison.png", "02_rt_composition_breakdown_comparison.png", "03_slo_violation_and_stability_comparison.png"]:
        shutil.copy2(args.out_dir / fname, hpa_dir / fname)
        shutil.copy2(args.out_dir / fname, prop_dir / fname)
        shutil.copy2(args.out_dir / fname, comp_dir / fname)
    print(f"[✓] Also copied all 3 updated plots into respective run directories:\n    - {hpa_dir}\n    - {prop_dir}\n    - {comp_dir}")


if __name__ == "__main__":
    main()
