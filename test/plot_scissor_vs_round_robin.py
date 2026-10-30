#!/usr/bin/env python3
"""
Plot Comparison: Cell-Local Routing (Scissor Effect) vs. K3s Round-Robin
========================================================================
Compares:
1. Cell-Local Routing (without controller): Exhibits classic X-shaped Scissor Effect.
2. K3s Cluster Round-Robin: Flattens compute latency but floods 5G inter-gNB backhaul.
"""

from __future__ import annotations

import argparse
import csv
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


def load_summary_csv(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing summary CSV at: {csv_path}")
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_comparison_plot(scissor_csv: Path, rr_csv: Path, output_png: Path) -> None:
    s_rows = load_summary_csv(scissor_csv)
    r_rows = load_summary_csv(rr_csv)

    phases = [r.get("split_str", r.get("phase", "")) for r in s_rows]
    phase_names = [f"{r.get('phase','').upper()}\n({r.get('split_str','')})" for r in s_rows]
    x = np.arange(len(phases))

    # Extract metrics for Scissor Run
    s_p90_g2 = [float(r.get("gnb2_rtt_p90_ms", 0)) for r in s_rows]
    s_p90_g3 = [float(r.get("gnb3_rtt_p90_ms", 0)) for r in s_rows]
    s_p90_tot = [float(r.get("rtt_p90_ms", 0)) for r in s_rows]
    s_backhaul = [float(r.get("total_backhaul_transfer_mb", 0)) for r in s_rows]
    s_slo_viol = [float(r.get("slo_violation_pct", 0)) for r in s_rows]

    # Extract metrics for Round-Robin Run
    r_p90_g2 = [float(r.get("gnb2_rtt_p90_ms", 0)) for r in r_rows]
    r_p90_g3 = [float(r.get("gnb3_rtt_p90_ms", 0)) for r in r_rows]
    r_p90_tot = [float(r.get("rtt_p90_ms", 0)) for r in r_rows]
    r_backhaul = [float(r.get("total_backhaul_transfer_mb", 0)) for r in r_rows]
    r_slo_viol = [float(r.get("slo_violation_pct", 0)) for r in r_rows]

    fig = plt.figure(figsize=(16, 10.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    fig.suptitle(
        "5G MEC Architectural Tradeoff: Cell-Local (Scissor Effect) vs. Kubernetes Round-Robin",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    plt.figtext(
        0.5,
        0.935,
        "14 UEs Workload | max-num-seqs = 6 per Pod | 1 Pod on gNB-2 & 1 Pod on gNB-3 | Target SLO = 3,000 ms",
        ha="center",
        fontsize=10.5,
        fontstyle="italic",
        color="#475569",
    )

    gs = fig.add_gridspec(2, 2, left=0.07, right=0.95, top=0.90, bottom=0.12, wspace=0.22, hspace=0.32)

    # -------------------------------------------------------------------------
    # Panel 1: Scissor Effect (Cell-Local Routing)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("Panel A: Cell-Local Routing (True Scissor Effect X)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="Target SLO (3,000 ms)")

    ax1.plot(x, s_p90_g2, marker="o", markersize=7.5, linewidth=2.2, color="#2563eb", label="gNB-2 Pod (Local Cell)")
    ax1.plot(x, s_p90_g3, marker="s", markersize=7.5, linewidth=2.2, color="#ea580c", label="gNB-3 Pod (Remote Cell)")
    ax1.plot(x, s_p90_tot, marker="^", markersize=6.5, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Aggregate P90")

    for i in range(len(x)):
        ax1.annotate(f"{s_p90_g2[i]:.0f}ms", (x[i], s_p90_g2[i]), textcoords="offset points", xytext=(-12, 8), fontsize=8.2, fontweight="bold", color="#1d4ed8")
        ax1.annotate(f"{s_p90_g3[i]:.0f}ms", (x[i], s_p90_g3[i]), textcoords="offset points", xytext=(12, -12), fontsize=8.2, fontweight="bold", color="#c2410c")

    # Annotate Crossover
    if len(x) >= 2:
        ax1.annotate("50:50 Crossover Point\n(Both Pods at Safe Knee)", xy=(1, s_p90_tot[1] if len(s_p90_tot)>1 else 2800), xytext=(0.4, 4200),
                     arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.3),
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef08a", edgecolor="#ca8a04", lw=1),
                     fontsize=8.0, fontweight="bold", color="#854d0e")

    ax1.set_ylabel("P90 Response Time (ms)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(1000, 5500)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel 2: Round-Robin Routing (Flattened Compute)
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("Panel B: Kubernetes Round-Robin (Flattens Latency)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
    ax2.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="Target SLO (3,000 ms)")

    ax2.plot(x, r_p90_g2, marker="o", markersize=7.5, linewidth=2.2, color="#2563eb", label="gNB-2 Origin UEs")
    ax2.plot(x, r_p90_g3, marker="s", markersize=7.5, linewidth=2.2, color="#ea580c", label="gNB-3 Origin UEs")
    ax2.plot(x, r_p90_tot, marker="^", markersize=6.5, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Aggregate P90")

    for i in range(len(x)):
        ax2.annotate(f"{r_p90_tot[i]:.0f}ms", (x[i], r_p90_tot[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.2, fontweight="bold", color="#334155")

    ax2.set_ylabel("P90 Response Time (ms)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(1000, 5500)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel 3: SLO Violations Comparison
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_title("Panel C: SLO Violation Rate (% > 3,000 ms)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
    bw = 0.35
    b1 = ax3.bar(x - bw/2, s_slo_viol, bw, label="Cell-Local (Scissor)", color="#ef4444", alpha=0.85, edgecolor="#991b1b")
    b2 = ax3.bar(x + bw/2, r_slo_viol, bw, label="Round-Robin", color="#3b82f6", alpha=0.85, edgecolor="#1e40af")

    for b in b1:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991b1b")
    for b in b2:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e40af")

    ax3.set_ylabel("SLO Violations (%)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax3.set_xticks(x)
    ax3.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax3.set_ylim(0, 115)
    ax3.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax3.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel 4: 5G Backhaul Flooding (The 3GPP Penalty)
    # -------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_title("Panel D: Inter-gNB 5G Backhaul Overhead (3GPP Penalty)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
    b3 = ax4.bar(x - bw/2, s_backhaul, bw, label="Cell-Local (3GPP Compliant)", color="#10b981", alpha=0.85, edgecolor="#047857")
    b4 = ax4.bar(x + bw/2, r_backhaul, bw, label="Round-Robin (Backhaul Flooding)", color="#f59e0b", alpha=0.85, edgecolor="#b45309")

    for b in b3:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width()/2, h + 0.1, f"{h:.1f}MB", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")
    for b in b4:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width()/2, h + 0.1, f"{h:.1f}MB", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")

    ax4.set_ylabel("Inter-Edge Backhaul Transfer (MB)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax4.set_xticks(x)
    ax4.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax4.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    # Bottom Takeaway Banner
    takeaway = (
        "CORE THESIS TAKEAWAY: While Kubernetes Round-Robin eliminates the Scissor Effect by artificially balancing GPU compute across nodes, "
        "it directly violates 3GPP TS 23.548 by flooding the inter-gNB backhaul network with cross-node traffic and thrashing LLM KV-Caches on multi-turn chats. "
        "The Proposed Two-Tier Controller preserves 3GPP Local Breakout (zero backhaul waste) while dynamically relocating pods to dissolve cell hotspots."
    )
    bbox_props = dict(boxstyle="round,pad=0.55", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.3)
    fig.text(0.5, 0.045, takeaway, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e3a8a", bbox=bbox_props, wrap=True)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved Scissor vs Round-Robin Comparison Chart to: {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Scissor Effect vs Round-Robin Comparison")
    parser.add_argument("--scissor-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_scissor_cell_local/unified_benchmark_summary.csv"))
    parser.add_argument("--rr-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_cluster/unified_benchmark_summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/scissor_vs_round_robin_comparison.png"))
    args = parser.parse_args()

    generate_comparison_plot(args.scissor_csv, args.rr_csv, args.output)


if __name__ == "__main__":
    main()

