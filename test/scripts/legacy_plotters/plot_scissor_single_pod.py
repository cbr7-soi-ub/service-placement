#!/usr/bin/env python3
"""
Plot Per-gNodeB Latency & SLO for Single Pod Experiment (run_20_hotspot_smoke)
=============================================================================
Shows whether a Scissor Effect exists under a Single Edge Replica setup.
"""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_hotspot_smoke/hypothesis_summary.csv"
OUT_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_hotspot_smoke/scissor_effect_per_gnb.png"

with open(CSV_PATH, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

phases = [f"{r['phase']}\n({r['split_str']})" for r in rows]
x = np.arange(len(phases))

gnb2_p90 = [float(r['gnb2_rtt_p90']) for r in rows]
gnb3_p90 = [float(r['gnb3_rtt_p90']) for r in rows]
overall_p90 = [float(r['rtt_p90']) for r in rows]

gnb2_slo = [float(r['gnb2_slo_violation_pct']) for r in rows]
gnb3_slo = [float(r['gnb3_slo_violation_pct']) for r in rows]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5), dpi=300, sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})

# Top Panel: P90 Response Time Curves
ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="Target SLO (3,000 ms)", zorder=1)

ax1.plot(x, gnb2_p90, marker="o", markersize=9, linewidth=2.5, color="#2563eb", label="gNB-2 UEs -> Single Pod @ gNB-2", zorder=3)
ax1.plot(x, gnb3_p90, marker="s", markersize=9, linewidth=2.5, color="#ea580c", label="gNB-3 UEs -> Single Pod @ gNB-2 (Cross-Cell)", zorder=3)
ax1.plot(x, overall_p90, marker="^", markersize=7, linewidth=1.8, linestyle=":", color="#64748b", label="Overall Aggregated P90", zorder=2)

for i in range(len(x)):
    ax1.annotate(f"{gnb2_p90[i]:.0f} ms", (x[i], gnb2_p90[i]), textcoords="offset points", xytext=(-12, 12 if gnb2_p90[i] >= gnb3_p90[i] else -20),
                 fontsize=9, fontweight="bold", color="#1d4ed8", ha="center")
    ax1.annotate(f"{gnb3_p90[i]:.0f} ms", (x[i], gnb3_p90[i]), textcoords="offset points", xytext=(12, 12 if gnb3_p90[i] > gnb2_p90[i] else -20),
                 fontsize=9, fontweight="bold", color="#c2410c", ha="center")

ax1.set_title("Single Replica Evaluation (run_20_hotspot_smoke): Absence of Scissor Effect\n(20 UEs | Single Pod pinned to gNB-2 | Resource Limited: 4 vCPU, 16Gi, max-num-seqs 6)", fontsize=12, fontweight="bold", pad=12)
ax1.set_ylabel("P90 Response Time (ms)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(1000, 8500)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="lower left", fontsize=9.5, framealpha=0.95)

# Annotation explaining absence of scissor effect
ax1.annotate("NO Scissor Effect (No Crossover!)\nBoth gNBs suffer severe queueing (~3.5-4.0s)\nbecause all 20 UEs overwhelm the single replica.",
             xy=(1.5, 7400), xytext=(0.8, 4200),
             arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=2),
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#fee2e2", edgecolor="#ef4444", lw=1.5),
             fontsize=9.5, fontweight="bold", color="#991b1b")

# Bottom Panel: SLO Violation Rates
bw = 0.35
bars2 = ax2.bar(x - bw/2, gnb2_slo, bw, label="gNB-2 SLO Violation %", color="#3b82f6", edgecolor="#1d4ed8", alpha=0.85)
bars3 = ax2.bar(x + bw/2, gnb3_slo, bw, label="gNB-3 SLO Violation %", color="#f97316", edgecolor="#c2410c", alpha=0.85)

for b in bars2:
    h = b.get_height()
    if h > 0:
        ax2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e3a8a")
for b in bars3:
    h = b.get_height()
    if h > 0:
        ax2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#7c2d12")

ax2.set_ylabel("SLO Violation (%)", fontsize=10.5, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(phases, fontsize=9.5, fontweight="bold")
ax2.set_ylim(0, 125)
ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
ax2.legend(loc="upper right", fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.savefig(OUT_PATH)
print(f"[✓] Saved Single Pod Scissor Analysis to: {OUT_PATH}")
