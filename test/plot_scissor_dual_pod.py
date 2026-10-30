#!/usr/bin/env python3
"""
Plot Per-gNodeB Scissor Effect for Dual Pod Experiment
======================================================
Plots gNB-2 vs gNB-3 P90 Response Time and SLO Violations across mobility phases.
"""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_dual_pod_scissor/hypothesis_summary.csv"
OUT_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_dual_pod_scissor/scissor_effect_per_gnb.png"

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

ax1.plot(x, gnb2_p90, marker="o", markersize=9, linewidth=2.5, color="#2563eb", label="gNB-2 Edge Pod (10.34.211.196)", zorder=3)
ax1.plot(x, gnb3_p90, marker="s", markersize=9, linewidth=2.5, color="#ea580c", label="gNB-3 Edge Pod (10.34.210.3)", zorder=3)
ax1.plot(x, overall_p90, marker="^", markersize=7, linewidth=1.8, linestyle=":", color="#64748b", label="Overall Aggregated P90", zorder=2)

for i in range(len(x)):
    ax1.annotate(f"{gnb2_p90[i]:.0f} ms", (x[i], gnb2_p90[i]), textcoords="offset points", xytext=(-10, 10 if gnb2_p90[i] >= gnb3_p90[i] else -18),
                 fontsize=9, fontweight="bold", color="#1d4ed8", ha="center")
    ax1.annotate(f"{gnb3_p90[i]:.0f} ms", (x[i], gnb3_p90[i]), textcoords="offset points", xytext=(10, 10 if gnb3_p90[i] > gnb2_p90[i] else -18),
                 fontsize=9, fontweight="bold", color="#c2410c", ha="center")

ax1.set_title("5G MEC Dual-Pod Mobility Evaluation: True Cell-Level Scissor Effect\n(20 UEs | --max-num-seqs 6 | 1 Pod on gNB-2, 1 Pod on gNB-3)", fontsize=12, fontweight="bold", pad=12)
ax1.set_ylabel("P90 Response Time (ms)", fontsize=10.5, fontweight="bold")
ax1.set_ylim(1000, 7500)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=9.5, framealpha=0.95)

# Annotation for crossover
ax1.annotate("Equal Load Crossover\n(50:50 Traffic Balance)", xy=(1, 3600), xytext=(1.25, 4800),
             arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef08a", edgecolor="#ca8a04", lw=1),
             fontsize=8.5, fontweight="bold", color="#854d0e")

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
ax2.set_ylim(0, 120)
ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
ax2.legend(loc="upper right", fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.savefig(OUT_PATH)
print(f"[✓] Saved Scissor Effect Chart to: {OUT_PATH}")
