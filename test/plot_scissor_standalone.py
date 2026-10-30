#!/usr/bin/env python3
"""
Plot Standalone Scissor Effect (Cell-Local Routing)
===================================================
Generates publication-grade 16:9 widescreen chart highlighting:
1. True X-shaped Scissor crossover at 50:50.
2. Perfect t1 <-> t3 symmetry.
3. Queue backlog explosion at t4.
"""

from __future__ import annotations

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


CSV_PATH = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_scissor_cell_local/unified_benchmark_summary.csv")
OUT_PATH = Path("/home/member/5g-placement-controller/test/results/unified_benchmark/run_scissor_cell_local/scissor_effect_standalone.png")


def main() -> None:
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    phases = [r["split_str"] for r in rows]
    phase_labels = [f"{r['phase'].upper()}\n({r['split_str']})" for r in rows]
    x = np.arange(len(phases))

    gnb2_p90 = [float(r["gnb2_rtt_p90_ms"]) for r in rows]
    gnb3_p90 = [float(r["gnb3_rtt_p90_ms"]) for r in rows]
    overall_p90 = [float(r["rtt_p90_ms"]) for r in rows]

    gnb2_q = [float(r["gnb2_queue_waiting_avg"]) for r in rows]
    gnb3_q = [float(r["gnb3_queue_waiting_avg"]) for r in rows]

    slo_viol = [float(r["slo_violation_pct"]) for r in rows]
    throughput = [float(r["rate_rps"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.5, 9.0), dpi=300, sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.2]}
    )
    fig.patch.set_facecolor("#ffffff")

    fig.suptitle(
        "5G MEC Cell-Local Inference: Empirical Validation of the Scissor Effect (X)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.97,
    )
    plt.figtext(
        0.5,
        0.932,
        "14 UEs Workload | max-num-seqs = 6 per Pod | 1 Pod on gNB-2 & 1 Pod on gNB-3 | Target SLO = 3,000 ms",
        ha="center",
        fontsize=10.0,
        fontstyle="italic",
        color="#475569",
    )

    # -------------------------------------------------------------------------
    # Panel 1: P90 Response Time Scissor Curves
    # -------------------------------------------------------------------------
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="Target SLO (3,000 ms)", zorder=1)
    ax1.axhspan(3000, 5000, color="#fef2f2", alpha=0.6, zorder=0)

    l1 = ax1.plot(x, gnb2_p90, marker="o", markersize=8.5, linewidth=2.5, color="#2563eb", label="gNB-2 Pod (West Edge Cell)", zorder=3)
    l2 = ax1.plot(x, gnb3_p90, marker="s", markersize=8.5, linewidth=2.5, color="#ea580c", label="gNB-3 Pod (East Edge Cell)", zorder=3)
    l3 = ax1.plot(x, overall_p90, marker="^", markersize=7.0, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Aggregate P90", zorder=2)

    # Annotations on Points
    for i in range(len(x)):
        offset_y2 = 12 if gnb2_p90[i] >= gnb3_p90[i] else -16
        offset_y3 = 12 if gnb3_p90[i] > gnb2_p90[i] else -16
        ax1.annotate(f"{gnb2_p90[i]:.0f} ms", (x[i], gnb2_p90[i]), textcoords="offset points", xytext=(-10, offset_y2),
                     fontsize=8.5, fontweight="bold", color="#1d4ed8", ha="center")
        ax1.annotate(f"{gnb3_p90[i]:.0f} ms", (x[i], gnb3_p90[i]), textcoords="offset points", xytext=(10, offset_y3),
                     fontsize=8.5, fontweight="bold", color="#c2410c", ha="center")

    # Annotate Crossover
    ax1.annotate(
        f"Equilibrium Crossover Point\n(Both Pods at Safe Knee: P90 ~ 2,640 ms\nQueue: 0.88 / 0.88 | Violations: 0.28%)",
        xy=(1, overall_p90[1]),
        xytext=(0.6, 3800),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fef08a", edgecolor="#ca8a04", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color="#854d0e",
        ha="center",
    )

    # Annotate Symmetry between t1 and t3
    ax1.annotate(
        "Symmetric Hotspot (t1 ≈ t3)\nWest Hotspot: gnb-2 @ 3,028 ms\nThroughput: 5.94 req/s",
        xy=(0, gnb2_p90[0]),
        xytext=(0.2, 2200),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#93c5fd", lw=1.0),
        fontsize=7.8,
        fontweight="bold",
        color="#1e40af",
    )
    ax1.annotate(
        "Symmetric Hotspot (t3 ≈ t1)\nEast Hotspot: gnb-3 @ 2,991 ms\nThroughput: 5.95 req/s",
        xy=(2, gnb3_p90[2]),
        xytext=(1.5, 3600),
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74", lw=1.0),
        fontsize=7.8,
        fontweight="bold",
        color="#9a3412",
    )

    ax1.set_ylabel("P90 Response Time (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_ylim(1000, 4800)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.8, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel 2: Waiting Queue Length & SLO Violations
    # -------------------------------------------------------------------------
    bw = 0.32
    b1 = ax2.bar(x - bw/2, gnb2_q, bw, label="gNB-2 Waiting Queue (L_q)", color="#3b82f6", alpha=0.85, edgecolor="#1d4ed8")
    b2 = ax2.bar(x + bw/2, gnb3_q, bw, label="gNB-3 Waiting Queue (L_q)", color="#f97316", alpha=0.85, edgecolor="#c2410c")

    for b in b1:
        h = b.get_height()
        if h > 0:
            ax2.text(b.get_x() + b.get_width()/2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    for b in b2:
        h = b.get_height()
        if h > 0:
            ax2.text(b.get_x() + b.get_width()/2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#7c2d12")

    # Secondary Axis for SLO Violation Rate %
    ax2_r = ax2.twinx()
    l_viol = ax2_r.plot(x, slo_viol, marker="D", markersize=6.5, linewidth=2.0, color="#dc2626", label="SLO Violation Rate (%)", zorder=5)
    for i in range(len(x)):
        ax2_r.annotate(f"{slo_viol[i]:.1f}%", (x[i], slo_viol[i]), textcoords="offset points", xytext=(0, 7),
                       fontsize=8.0, fontweight="bold", color="#dc2626", ha="center")

    ax2.set_ylabel("Avg Waiting Queue (reqs)", fontsize=10.0, fontweight="bold", color="#1e293b")
    ax2.set_ylim(0, 8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=9.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45, axis="y")

    ax2_r.set_ylabel("SLO Violations (%)", fontsize=10.0, fontweight="bold", color="#dc2626")
    ax2_r.set_ylim(0, 105)

    # Combined legend for Panel 2
    handles2 = [b1, b2, l_viol[0]]
    labels2 = ["gNB-2 Waiting Queue", "gNB-3 Waiting Queue", "SLO Violation Rate (%)"]
    ax2.legend(handles2, labels2, loc="upper left", fontsize=8.2, framealpha=0.95)

    # Bottom Takeaway Banner
    takeaway = (
        "EMPIRICAL PROOF OF SCISSOR EFFECT (X): At 50:50 equilibrium (t2), both pods operate safely at the knee (P90 ~ 2,640 ms, violations: 0.28%). "
        "Under 80:20 (t1) and 20:80 (t3), the system exhibits near-perfect mirror symmetry (hotspot pod ~ 3,000 ms, idle pod ~ 1,440 ms, throughput 5.95 rps). "
        "At 10:90 (t4), extreme hotspot overload at gNB-3 causes queue backlog explosion (L_q = 6.38) and 74.1% SLO collapse, proving the necessity of adaptive relocation."
    )
    bbox_props = dict(boxstyle="round,pad=0.55", facecolor="#f0fdf4", edgecolor="#86efac", linewidth=1.3)
    fig.text(0.5, 0.045, takeaway, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#166534", bbox=bbox_props, wrap=True)

    plt.subplots_adjust(left=0.08, right=0.92, top=0.89, bottom=0.15, hspace=0.15)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved Standalone Scissor Effect Chart to: {OUT_PATH}")


if __name__ == "__main__":
    main()

