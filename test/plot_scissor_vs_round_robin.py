#!/usr/bin/env python3
"""
Plot Comparison: Cell-Local Routing (Scissor Effect) vs. K3s Round-Robin
========================================================================
Compares:
1. Panel A: Cell-Local Routing (without controller) -> Exhibits classic X-shaped Scissor Effect.
2. Panel B: K3s Cluster Round-Robin -> Flattens compute latency (~2.8s - 2.9s).
3. Panel C: SLO Violation Rate Line Plot -> Highlights that Round-Robin stays consistently low (~0%),
   completely invariant to traffic split shifts, while Cell-Local spikes to 74% at t4.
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
    s_slo_viol = [float(r.get("slo_violation_pct", 0)) for r in s_rows]

    # Extract metrics for Round-Robin Run
    r_p90_g2 = [float(r.get("gnb2_rtt_p90_ms", 0)) for r in r_rows]
    r_p90_g3 = [float(r.get("gnb3_rtt_p90_ms", 0)) for r in r_rows]
    r_p90_tot = [float(r.get("rtt_p90_ms", 0)) for r in r_rows]
    r_slo_viol = [float(r.get("slo_violation_pct", 0)) for r in r_rows]

    # 1 Row x 3 Panels Layout (16:9 widescreen style, 300 DPI)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 6.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    fig.suptitle(
        "Traffic Ingress Dilemma: Cell-Local Routing (Scissor Effect) vs. Kubernetes Round-Robin",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    plt.figtext(
        0.5,
        0.925,
        "14 UEs Workload | max-num-seqs = 6 per Pod | Static 1:1 Pod Placement (1 on gNB-2, 1 on gNB-3) | Target SLO = 3,000 ms",
        ha="center",
        fontsize=9.8,
        fontstyle="italic",
        color="#475569",
    )

    # -------------------------------------------------------------------------
    # Panel A: Scissor Effect (Cell-Local Routing)
    # -------------------------------------------------------------------------
    ax1.set_title("Panel A: Cell-Local Routing\n(True Scissor Effect X)", fontsize=11.2, fontweight="bold", color="#0f172a", pad=10)
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="Target SLO (3,000 ms)", zorder=1)
    ax1.axhspan(3000, 5200, color="#fef2f2", alpha=0.5, zorder=0)

    ax1.plot(x, s_p90_g2, marker="o", markersize=7.5, linewidth=2.3, color="#2563eb", label="gNB-2 Pod (West Edge)", zorder=3)
    ax1.plot(x, s_p90_g3, marker="s", markersize=7.5, linewidth=2.3, color="#ea580c", label="gNB-3 Pod (East Edge)", zorder=3)
    ax1.plot(x, s_p90_tot, marker="^", markersize=6.5, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Total P90", zorder=2)

    for i in range(len(x)):
        offset_y2 = 10 if s_p90_g2[i] >= s_p90_g3[i] else -15
        offset_y3 = 10 if s_p90_g3[i] > s_p90_g2[i] else -15
        ax1.annotate(f"{s_p90_g2[i]:.0f}ms", (x[i], s_p90_g2[i]), textcoords="offset points", xytext=(-10, offset_y2),
                     fontsize=8.0, fontweight="bold", color="#1d4ed8", ha="center")
        ax1.annotate(f"{s_p90_g3[i]:.0f}ms", (x[i], s_p90_g3[i]), textcoords="offset points", xytext=(10, offset_y3),
                     fontsize=8.0, fontweight="bold", color="#c2410c", ha="center")

    # Annotate Crossover
    ax1.annotate("50:50 Crossover Point\n(Safe Knee ~2,640 ms)", xy=(1, s_p90_tot[1]), xytext=(0.35, 3800),
                 arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef08a", edgecolor="#ca8a04", lw=1),
                 fontsize=7.8, fontweight="bold", color="#854d0e")

    ax1.set_ylabel("P90 Response Time (ms)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(1000, 4800)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel B: Round-Robin Routing (Flattened Compute)
    # -------------------------------------------------------------------------
    ax2.set_title("Panel B: Kubernetes Round-Robin\n(Flattens Compute Latency)", fontsize=11.2, fontweight="bold", color="#0f172a", pad=10)
    ax2.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, label="Target SLO (3,000 ms)", zorder=1)

    ax2.plot(x, r_p90_g2, marker="o", markersize=7.5, linewidth=2.3, color="#2563eb", label="gNB-2 Origin UEs", zorder=3)
    ax2.plot(x, r_p90_g3, marker="s", markersize=7.5, linewidth=2.3, color="#ea580c", label="gNB-3 Origin UEs", zorder=3)
    ax2.plot(x, r_p90_tot, marker="^", markersize=6.5, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Total P90", zorder=2)

    for i in range(len(x)):
        ax2.annotate(f"{r_p90_tot[i]:.0f}ms", (x[i], r_p90_tot[i]), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=8.0, fontweight="bold", color="#334155")

    ax2.set_ylabel("P90 Response Time (ms)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(1000, 4800)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel C: SLO Violations Line Plot (The Direct Contrast)
    # -------------------------------------------------------------------------
    ax3.set_title("Panel C: SLO Violation Rate (% > 3,000 ms)\n(Line Comparison Across Mobility Splits)",
                  fontsize=11.2, fontweight="bold", color="#0f172a", pad=10)

    l_sciss = ax3.plot(x, s_slo_viol, marker="D", markersize=8.0, linewidth=2.5, color="#dc2626",
                       label="Cell-Local (Scissor Spike at t4)", zorder=4)
    l_rr = ax3.plot(x, r_slo_viol, marker="o", markersize=8.0, linewidth=2.5, color="#059669",
                    label="Round-Robin (Consistently Low ~0%)", zorder=4)

    # Shaded band for Round-Robin low zone
    ax3.axhspan(0, 10, color="#ecfdf5", alpha=0.6, zorder=1)

    for i in range(len(x)):
        ax3.annotate(f"{s_slo_viol[i]:.1f}%", (x[i], s_slo_viol[i]), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=8.2, fontweight="bold", color="#dc2626")
        offset_rr = -15 if r_slo_viol[i] > 2 else 8
        ax3.annotate(f"{r_slo_viol[i]:.1f}%", (x[i], r_slo_viol[i]), textcoords="offset points", xytext=(0, offset_rr),
                     ha="center", fontsize=8.2, fontweight="bold", color="#059669")

    # Annotate Round-Robin behavior
    ax3.annotate("Round-Robin remains flat & low (~0-1%)\nregardless of UE mobility ratio!",
                 xy=(2.5, 3.0), xytext=(1.0, 32.0),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#d1fae5", edgecolor="#6ee7b7", lw=1),
                 fontsize=8.0, fontweight="bold", color="#065f46")

    # Annotate Scissor Spike
    ax3.annotate("Scissor hotspot causes\n74.1% SLO collapse at t4!",
                 xy=(3, s_slo_viol[3]), xytext=(1.8, 62.0),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fee2e2", edgecolor="#fca5a5", lw=1),
                 fontsize=8.0, fontweight="bold", color="#991b1b")

    ax3.set_ylabel("SLO Violations (%)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax3.set_xticks(x)
    ax3.set_xticklabels(phase_names, fontsize=8.8, fontweight="bold")
    ax3.set_ylim(-5, 95)
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # Bottom Takeaway Banner
    takeaway = (
        "CORE ARCHITECTURAL TAKEAWAY: When pod placement is static, Kubernetes Round-Robin appears to 'solve' the Scissor Effect by "
        "distributing requests 50:50, keeping SLO violations flat near 0% across all phases. However, this is purely an offloading/routing trick "
        "that forces 50% of mobile traffic across the backhaul and destroys LLM KV-cache continuity. "
        "The Proposed Two-Tier Controller solves the root cause by dynamically placing/migrating pods to hotspot cells without sacrificing cell locality."
    )
    bbox_props = dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2)
    fig.text(0.5, 0.05, takeaway, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#334155", bbox=bbox_props, wrap=True)

    plt.subplots_adjust(left=0.05, right=0.97, top=0.86, bottom=0.18, wspace=0.22)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved Updated 3-Panel Chart to: {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Scissor Effect vs Round-Robin Comparison")
    parser.add_argument("--scissor-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_scissor_cell_local/unified_benchmark_summary.csv"))
    parser.add_argument("--rr-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_round_robin_cluster/unified_benchmark_summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/scissor_vs_round_robin_comparison.png"))
    args = parser.parse_args()

    generate_comparison_plot(args.scissor_csv, args.rr_csv, args.output)


if __name__ == "__main__":
    main()
