#!/usr/bin/env python3
"""
Generate Comprehensive Academic Figure: Why Traffic Ratio Matters
==================================================================
Decomposes P90 Latency, Server Queue vs Service Time, and Cell-Level SLO Inversion
across mobility splits t1 (80:20) -> t4 (10:90).
"""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_dual_pod_scissor/hypothesis_summary.csv"
OUT_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_dual_pod_scissor/comprehensive_mobility_analysis.png"

with open(CSV_PATH, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

phase_labels = [
    "t1 (80:20)\n16 UEs @ gNB-2\n4 UEs @ gNB-3",
    "t2 (50:50)\n10 UEs @ gNB-2\n10 UEs @ gNB-3",
    "t3 (20:80)\n4 UEs @ gNB-2\n16 UEs @ gNB-3",
    "t4 (10:90)\n2 UEs @ gNB-2\n18 UEs @ gNB-3",
]
x = np.arange(len(phase_labels))

gnb2_p90 = [float(r['gnb2_rtt_p90']) for r in rows]
gnb3_p90 = [float(r['gnb3_rtt_p90']) for r in rows]
overall_p90 = [float(r['rtt_p90']) for r in rows]

gnb2_ttft_p50 = [float(r['gnb2_ttft_p50']) for r in rows]
gnb3_ttft_p50 = [float(r['gnb3_ttft_p50']) for r in rows]

gnb2_gen_p50 = [float(r['gnb2_rtt_p50']) - float(r['gnb2_ttft_p50']) for r in rows]
gnb3_gen_p50 = [float(r['gnb3_rtt_p50']) - float(r['gnb3_ttft_p50']) for r in rows]

gnb2_slo = [float(r['gnb2_slo_violation_pct']) for r in rows]
gnb3_slo = [float(r['gnb3_slo_violation_pct']) for r in rows]

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 11), dpi=300, sharex=True, gridspec_kw={'height_ratios': [2, 1.8, 1.2]})

# -------------------------------------------------------------
# Panel 1: End-to-End P90 Response Time Scissor Effect
# -------------------------------------------------------------
ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="Target SLO Threshold (3,000 ms)", zorder=2)
ax1.plot(x, gnb2_p90, marker="o", markersize=9, linewidth=2.6, color="#1d4ed8", label="Cell gNB-2 Edge Pod (10.34.211.196)", zorder=4)
ax1.plot(x, gnb3_p90, marker="s", markersize=9, linewidth=2.6, color="#ea580c", label="Cell gNB-3 Edge Pod (10.34.210.3)", zorder=4)
ax1.plot(x, overall_p90, marker="^", markersize=7, linewidth=1.8, linestyle=":", color="#64748b", label="Cluster Overall P90 (Weighted Aggregated)", zorder=3)

# Annotations
for i in range(len(x)):
    ax1.annotate(f"{gnb2_p90[i]:.0f} ms", (x[i], gnb2_p90[i]), textcoords="offset points", xytext=(-16, 10 if gnb2_p90[i] >= gnb3_p90[i] else -18),
                 fontsize=9, fontweight="bold", color="#1d4ed8", ha="center")
    ax1.annotate(f"{gnb3_p90[i]:.0f} ms", (x[i], gnb3_p90[i]), textcoords="offset points", xytext=(16, 10 if gnb3_p90[i] > gnb2_p90[i] else -18),
                 fontsize=9, fontweight="bold", color="#c2410c", ha="center")

ax1.annotate("Equilibrium Point (50:50)\nLoad Shared Evenly Across Both Edge Nodes\nQueue Delay Dips to Minimum (~1.0s)",
             xy=(1, 3600), xytext=(1.35, 4700),
             arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#fef08a", edgecolor="#ca8a04", lw=1.2),
             fontsize=8.5, fontweight="bold", color="#854d0e")

ax1.set_title("5G MEC Empirical Evaluation: Cell-Level Hotspot Inversion & Queueing Dynamics\n(Workload: 20 UEs | --max-num-seqs 6 per node | 128 Tokens Output)", fontsize=12.5, fontweight="bold", pad=10)
ax1.set_ylabel("P90 Latency (ms)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(1000, 7500)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=9.2, framealpha=0.95)

# -------------------------------------------------------------
# Panel 2: Latency Decomposition (Queue Waiting TTFT vs GPU Generation)
# -------------------------------------------------------------
bw = 0.35
# gNB-2 Stacked Bar
ax2.bar(x - bw/2, gnb2_ttft_p50, bw, label="gNB-2: Queue Delay (TTFT P50)", color="#93c5fd", edgecolor="#1d4ed8", alpha=0.9)
ax2.bar(x - bw/2, gnb2_gen_p50, bw, bottom=gnb2_ttft_p50, label="gNB-2: Decode Execution Time", color="#1d4ed8", edgecolor="#1e3a8a", alpha=0.9)

# gNB-3 Stacked Bar
ax2.bar(x + bw/2, gnb3_ttft_p50, bw, label="gNB-3: Queue Delay (TTFT P50)", color="#fdba74", edgecolor="#ea580c", alpha=0.9)
ax2.bar(x + bw/2, gnb3_gen_p50, bw, bottom=gnb3_ttft_p50, label="gNB-3: Decode Execution Time", color="#ea580c", edgecolor="#9a3412", alpha=0.9)

# Value annotations on bars
for i in range(len(x)):
    total_2 = gnb2_ttft_p50[i] + gnb2_gen_p50[i]
    total_3 = gnb3_ttft_p50[i] + gnb3_gen_p50[i]
    ax2.text(x[i] - bw/2, total_2 + 70, f"g2: {total_2:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1d4ed8")
    ax2.text(x[i] + bw/2, total_3 + 70, f"g3: {total_3:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#ea580c")

ax2.set_ylabel("P50 Breakdown (ms)", fontsize=10.5, fontweight="bold")
ax2.set_ylim(0, 6800)
ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
ax2.legend(loc="upper right", ncol=2, fontsize=8.8, framealpha=0.95)

# -------------------------------------------------------------
# Panel 3: SLO Violation Rate Inversion (%)
# -------------------------------------------------------------
bars2 = ax3.bar(x - bw/2, gnb2_slo, bw, label="gNB-2 SLO Violation %", color="#3b82f6", edgecolor="#1d4ed8", alpha=0.85)
bars3 = ax3.bar(x + bw/2, gnb3_slo, bw, label="gNB-3 SLO Violation %", color="#f97316", edgecolor="#c2410c", alpha=0.85)

for b in bars2:
    h = b.get_height()
    if h > 0:
        ax3.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e3a8a")
for b in bars3:
    h = b.get_height()
    if h > 0:
        ax3.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#7c2d12")

ax3.set_ylabel("SLO Breach (%)", fontsize=10.5, fontweight="bold")
ax3.set_xticks(x)
ax3.set_xticklabels(phase_labels, fontsize=9.2, fontweight="bold")
ax3.set_ylim(0, 125)
ax3.grid(True, linestyle="--", alpha=0.5, axis="y")
ax3.legend(loc="upper right", fontsize=8.8, framealpha=0.95)

plt.tight_layout()
plt.savefig(OUT_PATH)
print(f"[✓] Successfully generated Comprehensive Mobility Analysis figure: {OUT_PATH}")
