#!/usr/bin/env python3
"""
Side-by-Side Comparison: Single Replica vs Dual Replica Scissor Effect
======================================================================
Left: Single Replica (run_20_hotspot_smoke) - Flat bottleneck, No Scissor Effect
Right: Dual Replica (run_20_dual_pod_scissor) - True Scissor Effect (X-Crossover)
"""

import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_SINGLE = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_hotspot_smoke/hypothesis_summary.csv"
CSV_DUAL = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/run_20_dual_pod_scissor/hypothesis_summary.csv"
OUT_PATH = "/home/member/5g-placement-controller/test/results/mobility_hypothesis/scissor_single_vs_dual_comparison.png"

with open(CSV_SINGLE, "r", encoding="utf-8") as f:
    rows_single = list(csv.DictReader(f))

with open(CSV_DUAL, "r", encoding="utf-8") as f:
    rows_dual = list(csv.DictReader(f))

phases = [f"{r['phase']}\n({r['split_str']})" for r in rows_single]
x = np.arange(len(phases))

# Single Pod metrics
s_gnb2_p90 = [float(r['gnb2_rtt_p90']) for r in rows_single]
s_gnb3_p90 = [float(r['gnb3_rtt_p90']) for r in rows_single]
s_gnb2_slo = [float(r['gnb2_slo_violation_pct']) for r in rows_single]
s_gnb3_slo = [float(r['gnb3_slo_violation_pct']) for r in rows_single]

# Dual Pod metrics
d_gnb2_p90 = [float(r['gnb2_rtt_p90']) for r in rows_dual]
d_gnb3_p90 = [float(r['gnb3_rtt_p90']) for r in rows_dual]
d_gnb2_slo = [float(r['gnb2_slo_violation_pct']) for r in rows_dual]
d_gnb3_slo = [float(r['gnb3_slo_violation_pct']) for r in rows_dual]

fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300, sharex=True,
                         gridspec_kw={'height_ratios': [2, 1.2], 'wspace': 0.18, 'hspace': 0.15})

((ax_s1, ax_d1), (ax_s2, ax_d2)) = axes

# --- TOP LEFT: Single Replica Latency ---
ax_s1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="SLO Threshold (3,000 ms)", zorder=2)
ax_s1.plot(x, s_gnb2_p90, marker="o", markersize=8, linewidth=2.4, color="#2563eb", label="gNB-2 UEs (Local)", zorder=3)
ax_s1.plot(x, s_gnb3_p90, marker="s", markersize=8, linewidth=2.4, color="#ea580c", label="gNB-3 UEs (Cross-gNB)", zorder=3)
for i in range(len(x)):
    ax_s1.annotate(f"{s_gnb2_p90[i]:.0f} ms", (x[i], s_gnb2_p90[i]), textcoords="offset points", xytext=(-10, 10),
                   fontsize=8.5, fontweight="bold", color="#1d4ed8", ha="center")
    ax_s1.annotate(f"{s_gnb3_p90[i]:.0f} ms", (x[i], s_gnb3_p90[i]), textcoords="offset points", xytext=(10, -18),
                   fontsize=8.5, fontweight="bold", color="#c2410c", ha="center")

ax_s1.set_title("[A] Single Replica (run_20_hotspot_smoke)\nNO Scissor Effect — Saturation Ceiling Everywhere", fontsize=11.5, fontweight="bold", color="#991b1b")
ax_s1.set_ylabel("P90 Latency (ms)", fontsize=10, fontweight="bold")
ax_s1.set_ylim(1000, 8500)
ax_s1.grid(True, linestyle="--", alpha=0.5)
ax_s1.legend(loc="lower left", fontsize=9, framealpha=0.95)
ax_s1.text(0.5, 0.45, "Bottleneck: Single Pod @ gNB-2\nQueue delay ~3.5 - 4.0s for all UEs\nBoth cells pegged at ~7.3s P90",
           transform=ax_s1.transAxes, ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.5", facecolor="#fee2e2", edgecolor="#ef4444", lw=1.2),
           fontsize=9, fontweight="bold", color="#7f1d1d")

# --- TOP RIGHT: Dual Replica Latency ---
ax_d1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="SLO Threshold (3,000 ms)", zorder=2)
ax_d1.plot(x, d_gnb2_p90, marker="o", markersize=8, linewidth=2.4, color="#2563eb", label="gNB-2 Pod (Local)", zorder=3)
ax_d1.plot(x, d_gnb3_p90, marker="s", markersize=8, linewidth=2.4, color="#ea580c", label="gNB-3 Pod (Local)", zorder=3)
for i in range(len(x)):
    ax_d1.annotate(f"{d_gnb2_p90[i]:.0f} ms", (x[i], d_gnb2_p90[i]), textcoords="offset points",
                   xytext=(-12, 10 if d_gnb2_p90[i] >= d_gnb3_p90[i] else -16),
                   fontsize=8.5, fontweight="bold", color="#1d4ed8", ha="center")
    ax_d1.annotate(f"{d_gnb3_p90[i]:.0f} ms", (x[i], d_gnb3_p90[i]), textcoords="offset points",
                   xytext=(12, 10 if d_gnb3_p90[i] > d_gnb2_p90[i] else -16),
                   fontsize=8.5, fontweight="bold", color="#c2410c", ha="center")

ax_d1.set_title("[B] Dual Replica (run_20_dual_pod_scissor)\nTrue Cell Scissor Effect (50:50 Crossover)", fontsize=11.5, fontweight="bold", color="#1e3a8a")
ax_d1.set_ylim(1000, 8500)
ax_d1.grid(True, linestyle="--", alpha=0.5)
ax_d1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=9, framealpha=0.95)
ax_d1.annotate("Equal Load Crossover\n(50:50 Traffic Balance)", xy=(1, 3600), xytext=(1.2, 5300),
               arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef08a", edgecolor="#ca8a04", lw=1),
               fontsize=8.5, fontweight="bold", color="#854d0e")

# --- BOTTOM LEFT: Single Replica SLO Violation ---
bw = 0.35
b_s2 = ax_s2.bar(x - bw/2, s_gnb2_slo, bw, label="gNB-2 SLO Violation %", color="#3b82f6", edgecolor="#1d4ed8", alpha=0.85)
b_s3 = ax_s2.bar(x + bw/2, s_gnb3_slo, bw, label="gNB-3 SLO Violation %", color="#f97316", edgecolor="#c2410c", alpha=0.85)
for b in b_s2:
    h = b.get_height()
    if h > 0: ax_s2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e3a8a")
for b in b_s3:
    h = b.get_height()
    if h > 0: ax_s2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#7c2d12")
ax_s2.set_ylabel("SLO Violation (%)", fontsize=10, fontweight="bold")
ax_s2.set_xticks(x)
ax_s2.set_xticklabels(phases, fontsize=9, fontweight="bold")
ax_s2.set_ylim(0, 125)
ax_s2.grid(True, linestyle="--", alpha=0.5, axis="y")
ax_s2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

# --- BOTTOM RIGHT: Dual Replica SLO Violation ---
b_d2 = ax_d2.bar(x - bw/2, d_gnb2_slo, bw, label="gNB-2 SLO Violation %", color="#3b82f6", edgecolor="#1d4ed8", alpha=0.85)
b_d3 = ax_d2.bar(x + bw/2, d_gnb3_slo, bw, label="gNB-3 SLO Violation %", color="#f97316", edgecolor="#c2410c", alpha=0.85)
for b in b_d2:
    h = b.get_height()
    if h > 0: ax_d2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e3a8a")
for b in b_d3:
    h = b.get_height()
    if h > 0: ax_d2.text(b.get_x() + b.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#7c2d12")
ax_d2.set_xticks(x)
ax_d2.set_xticklabels(phases, fontsize=9, fontweight="bold")
ax_d2.set_ylim(0, 125)
ax_d2.grid(True, linestyle="--", alpha=0.5, axis="y")
ax_d2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

plt.suptitle("5G Edge LLM Serving: Single Replica vs Dual Replica Mobility Analysis\n(Workload: 20 UEs | Limits: 4 vCPU, 16Gi RAM, --max-num-seqs 6 | Qwen3-4B-AWQ)",
             fontsize=13, fontweight="bold", y=0.99)
plt.savefig(OUT_PATH, bbox_inches='tight')
print(f"[✓] Saved Comparison Chart to: {OUT_PATH}")
