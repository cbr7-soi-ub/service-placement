#!/usr/bin/env python3
"""
Generate 4 Presentation-Ready Figures for Consultation 2
========================================================
Visualizes external Wi-Fi benchmarks, mirror placement tests,
workload scaling (10 vs 20 UEs), and token length sensitivity.

Figures generated in: test/results/mobility_hypothesis/consultation_2/
  1. 01_incluster_lan_vs_external_wifi_breakdown.png
  2. 02_mirror_test_gnb2_vs_gnb3_colocation.png
  3. 03_workload_scaling_10_vs_20_ue.png
  4. 04_token_length_impact_32_vs_128.png

Outputs are 16:9 widescreen, 300 DPI, styled for slide presentations.
"""

import os
import sys
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle


# Base directory paths
BASE_DIR = Path("/home/member/5g-placement-controller/test/results/mobility_hypothesis")
OUT_DIR = BASE_DIR / "consultation_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(run_name: str) -> list[dict]:
    csv_path = BASE_DIR / run_name / "hypothesis_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add_takeaway_banner(fig, text, bg_color="#eff6ff", border_color="#93c5fd", text_color="#1e3a8a", y=0.038):
    """Render a clean slide takeaway banner across the bottom of the figure."""
    bbox_props = dict(
        boxstyle="round,pad=0.55",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.3,
        alpha=0.98,
    )
    fig.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="normal",
        color=text_color,
        bbox=bbox_props,
        wrap=True,
    )


# ==============================================================================
# FIGURE 1: In-Cluster Direct LAN vs. External Wi-Fi Breakdown
# ==============================================================================
def generate_figure_1():
    lan3 = load_csv("run_20_3_lan")
    lan4 = load_csv("run_20_4_lan")
    fixed128 = load_csv("run_20_5_fixed128")
    short32 = load_csv("run_20_short_32tokens")

    # In-Cluster LAN averaged (Run 3 & Run 4)
    lan_rtt = np.mean([float(r["rtt_mean"]) for r in lan3 + lan4])
    lan_srv_e2e = np.mean([float(r["server_e2e_mean_ms"]) for r in lan3 + lan4])
    lan_queue = np.mean([float(r["server_queue_mean_ms"]) for r in lan3 + lan4])
    lan_net_gap = lan_rtt - lan_srv_e2e
    lan_probe_gnb2 = np.mean([float(r["gnb2_probe_p50_ms"]) for r in lan3 + lan4])
    lan_probe_gnb3 = np.mean([float(r["gnb3_probe_p50_ms"]) for r in lan3 + lan4])

    # External Wi-Fi 128 tokens
    w128_rtt = np.mean([float(r["rtt_mean"]) for r in fixed128])
    w128_srv_e2e = np.mean([float(r["server_e2e_mean_ms"]) for r in fixed128])
    w128_queue = np.mean([float(r["server_queue_mean_ms"]) for r in fixed128])
    w128_net_gap = w128_rtt - w128_srv_e2e
    w128_probe_gnb2 = np.mean([float(r["gnb2_probe_p50_ms"]) for r in fixed128])
    w128_probe_gnb3 = np.mean([float(r["gnb3_probe_p50_ms"]) for r in fixed128])

    # External Wi-Fi 32 tokens
    w32_rtt = np.mean([float(r["rtt_mean"]) for r in short32])
    w32_srv_e2e = np.mean([float(r["server_e2e_mean_ms"]) for r in short32])
    w32_queue = np.mean([float(r["server_queue_mean_ms"]) for r in short32])
    w32_net_gap = w32_rtt - w32_srv_e2e
    w32_probe_gnb2 = np.mean([float(r["gnb2_probe_p50_ms"]) for r in short32])
    w32_probe_gnb3 = np.mean([float(r["gnb3_probe_p50_ms"]) for r in short32])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300)
    fig.suptitle(
        "Network Access Link Impact: In-Cluster Direct LAN vs. External Wi-Fi Subnet",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    plt.figtext(
        0.5,
        0.925,
        "Comparison of Direct In-Cluster Gigabit Ethernet vs. Laptop on External Wi-Fi Access Link (20 UEs, 5G MEC)",
        ha="center",
        fontsize=10.2,
        fontstyle="italic",
        color="#475569",
    )

    # Panel A: Stacked Latency Budget
    categories = [
        "In-Cluster Direct LAN\n(Run 3 & 4: ~96 tok)",
        "External Wi-Fi Subnet\n(Fixed 128 tok)",
        "External Wi-Fi Subnet\n(Short 32 tok)",
    ]
    x = np.arange(len(categories))
    width = 0.52

    gpu_decode_prefill = [
        lan_srv_e2e - lan_queue,
        w128_srv_e2e - w128_queue,
        w32_srv_e2e - w32_queue,
    ]
    queue_times = [lan_queue, w128_queue, w32_queue]
    net_gaps = [lan_net_gap, w128_net_gap, w32_net_gap]
    totals = [lan_rtt, w128_rtt, w32_rtt]

    c_decode = "#1e3a8a"   # Dark blue
    c_queue = "#0284c7"    # Sky blue
    c_wifi = "#ea580c"     # Orange for Wi-Fi transit
    c_lan = "#10b981"      # Emerald green for direct LAN

    # Bars
    b1 = ax1.bar(x, gpu_decode_prefill, width, label="GPU Compute (Prefill + Decode)", color=c_decode, edgecolor="white", linewidth=1.2)
    b2 = ax1.bar(x, queue_times, width, bottom=gpu_decode_prefill, label="vLLM Queue Wait", color=c_queue, edgecolor="white", linewidth=1.2)
    b3 = ax1.bar(x, net_gaps, width, bottom=np.array(gpu_decode_prefill) + np.array(queue_times),
                 label="Network Transit Gap (Laptop-to-Cluster)", color=[c_lan, c_wifi, c_wifi], edgecolor="white", linewidth=1.2)

    # Annotate segments with exact ms and %
    for i in range(len(x)):
        tot = totals[i]
        gpu_pct = (gpu_decode_prefill[i] + queue_times[i]) / tot * 100
        net_pct = net_gaps[i] / tot * 100

        # GPU compute label
        y_mid_gpu = gpu_decode_prefill[i] / 2
        ax1.text(x[i], y_mid_gpu, f"{gpu_decode_prefill[i]:.0f} ms\n({gpu_decode_prefill[i]/tot*100:.1f}%)",
                 ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")

        # Total on top of bar
        if i == 1:
            # Place Total RTT inside the top of the bar in white to avoid colliding with Target SLO line and legend
            ax1.text(x[i], tot - 45, f"Total RTT: {tot:.0f} ms", ha="center", va="top",
                     fontsize=9.0, fontweight="bold", color="white")
        else:
            ax1.text(x[i], tot + 45, f"Total RTT: {tot:.0f} ms", ha="center", va="bottom",
                     fontsize=9.2, fontweight="bold", color="#0f172a")

        # Network gap label
        y_mid_net = gpu_decode_prefill[i] + queue_times[i] + (net_gaps[i] / 2)
        if net_gaps[i] > 100:
            ax1.text(x[i], y_mid_net, f"+{net_gaps[i]:.0f} ms\n({net_pct:.1f}%)",
                     ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
        else:
            # Pointer annotation in the open middle space between Bar 0 and Bar 1
            ax1.annotate(
                f"LAN Transit: +{net_gaps[i]:.1f} ms ({net_pct:.2f}%)",
                xy=(x[i] + width/2, tot - 5),
                xytext=(0.48, 1350),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2, connectionstyle="arc3,rad=-0.15"),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#a7f3d0", linewidth=0.8),
                fontsize=8.0,
                fontweight="bold",
                color="#047857",
            )

    ax1.set_title("Panel A: End-to-End Latency Budget Decomposition", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Duration (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9.2, fontweight="bold", color="#1e293b")
    ax1.set_ylim(0, 3600)
    ax1.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.95, edgecolor="#cbd5e1")

    # Target SLO line
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85)
    ax1.text(2.42, 3040, "Target SLO (3,000 ms)", color="#dc2626", fontsize=8.2, fontweight="bold", ha="right")

    # Panel B: Network Probes & Hop-by-Hop Breakdown
    categories_probe = ["In-Cluster LAN\n(Direct Ethernet)", "External Wi-Fi\n(Fixed 128 tok)", "External Wi-Fi\n(Short 32 tok)"]
    x_p = np.arange(len(categories_probe))
    w_p = 0.32

    gnb2_probes = [lan_probe_gnb2, w128_probe_gnb2, w32_probe_gnb2]
    gnb3_probes = [lan_probe_gnb3, w128_probe_gnb3, w32_probe_gnb3]

    p1 = ax2.bar(x_p - w_p/2, gnb2_probes, w_p, label="gnb-2 Probe (Local Node)", color="#0284c7", edgecolor="white")
    p2 = ax2.bar(x_p + w_p/2, gnb3_probes, w_p, label="gnb-3 Probe (Cross-Node)", color="#8b5cf6", edgecolor="white")

    for i in range(len(x_p)):
        ax2.text(x_p[i] - w_p/2, gnb2_probes[i] + 25, f"{gnb2_probes[i]:.1f} ms", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#0284c7")
        ax2.text(x_p[i] + w_p/2, gnb3_probes[i] + 25, f"{gnb3_probes[i]:.1f} ms", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#8b5cf6")
        delta = abs(gnb3_probes[i] - gnb2_probes[i])
        ax2.text(x_p[i], max(gnb2_probes[i], gnb3_probes[i]) + 95, f"Switch Δ = {delta:.2f} ms",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8))

    ax2.set_title("Panel B: Access Link vs. Internal In-Cluster Switch Hop", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel("Probe Round-Trip Time (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(categories_probe, fontsize=9.2, fontweight="bold", color="#1e293b")
    ax2.set_ylim(0, 1500)
    ax2.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), fontsize=8.0, framealpha=0.95, edgecolor="#cbd5e1")

    # Add topology text box in upper left area with compact formatting
    topo_text = (
        "5G Data Plane Path (Single vLLM Replica):\n"
        "• gnb-2 UEs -> gnb-2 UPF -> Local vLLM (0 ms hop)\n"
        "• gnb-3 UEs -> gnb-3 UPF -> Switch (<3 ms) -> gnb-2 vLLM\n"
        "• Wi-Fi (~1,000 ms) is on UE-to-gNB access link!"
    )
    ax2.text(0.02, 0.98, topo_text, transform=ax2.transAxes, ha="left", va="top",
             fontsize=7.8, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.1, alpha=0.96))

    takeaway = (
        "Key Finding: External Wi-Fi introduces ~900–1,000 ms on the external access link (affecting gnb-2 and gnb-3 identically). "
        "In-cluster VLAN switching delta remains < 3 ms. Under short 32-token output, external network transit (54.5%) surpasses "
        "GPU compute duration (45.5%) as the primary bottleneck."
    )
    add_takeaway_banner(fig, takeaway, bg_color="#fef3c7", border_color="#f59e0b", text_color="#92400e", y=0.038)

    plt.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.14, wspace=0.22)
    out_file = OUT_DIR / "01_incluster_lan_vs_external_wifi_breakdown.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Figure 1 saved to: {out_file}")


# ==============================================================================
# FIGURE 2: Mirror Test: gnb-2 vs. gnb-3 Co-location Contention Effect
# ==============================================================================
def generate_figure_2():
    f128 = {r["phase"]: r for r in load_csv("run_20_5_fixed128")}
    mgnb3 = {r["phase"]: r for r in load_csv("run_20_mirror_gnb3")}

    phases = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "t1 (80:20)\n80% L : 20% X",
        "t2 (50:50)\n50% L : 50% X",
        "t3 (20:80)\n20% L : 80% X",
        "t4 (10:90)\n10% L : 90% X",
    ]
    x = np.arange(len(phases))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300, sharey=True)
    fig.suptitle(
        "Mirror Placement Test: UPF GTP-U Co-location Contention Hypothesis Validation",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    plt.figtext(
        0.5,
        0.925,
        "Fixed 128 Tokens: Moving vLLM from gnb-2 to gnb-3 inverts the latency curve across mobility splits (20 UEs)",
        ha="center",
        fontsize=10.2,
        fontstyle="italic",
        color="#475569",
    )

    # Panel A: vLLM on gnb-2
    p90_128 = [float(f128[p]["rtt_p90"]) for p in phases]
    p50_128 = [float(f128[p]["rtt_p50"]) for p in phases]
    srv_128 = [float(f128[p]["server_e2e_mean_ms"]) for p in phases]

    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85, label="Target SLO (3,000 ms)")
    ax1.fill_between(x, p50_128, p90_128, color="#bfdbfe", alpha=0.45, label="P50–P90 Client RTT Spread")
    ax1.plot(x, p90_128, marker="o", markersize=7.5, linewidth=2.2, color="#dc2626", label="Client RTT P90")
    ax1.plot(x, p50_128, marker="s", markersize=7.0, linewidth=2.0, color="#1e3a8a", label="Client RTT Median (P50)")
    ax1.plot(x, srv_128, marker="D", markersize=6.5, linewidth=2.0, linestyle="-.", color="#16a34a", label="Server vLLM E2E Mean")

    for i in range(len(x)):
        ax1.text(x[i], p90_128[i] + 45, f"{p90_128[i]:.0f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#dc2626")
        ax1.text(x[i], p50_128[i] - 50, f"{p50_128[i]:.0f} ms", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#1e3a8a")
        ax1.text(x[i], srv_128[i] + 45, f"{srv_128[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#16a34a")

    ax1.set_title("Panel A: vLLM Hosted on gnb-2 (run_20_5_fixed128)\n[Local Contention in t1 (1,894 ms) -> Offloaded in t4 (1,870 ms)]",
                  fontsize=10.5, fontweight="bold", color="#0f172a", pad=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax1.set_xlabel("Mobility Split Phase", fontsize=9.5, fontweight="bold", color="#334155")
    ax1.set_ylabel("Duration / Latency (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_ylim(1600, 3450)
    ax1.set_xlim(-0.45, 3.45)
    ax1.grid(True, linestyle="--", alpha=0.45)

    # Panel B: vLLM on gnb-3 (Mirror Test)
    p90_m = [float(mgnb3[p]["rtt_p90"]) for p in phases]
    p50_m = [float(mgnb3[p]["rtt_p50"]) for p in phases]
    srv_m = [float(mgnb3[p]["server_e2e_mean_ms"]) for p in phases]

    ax2.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85, label="Target SLO (3,000 ms)")
    ax2.fill_between(x, p50_m, p90_m, color="#fed7aa", alpha=0.45, label="P50–P90 Client RTT Spread")
    ax2.plot(x, p90_m, marker="o", markersize=7.5, linewidth=2.2, color="#c2410c", label="Client RTT P90")
    ax2.plot(x, p50_m, marker="s", markersize=7.0, linewidth=2.0, color="#9a3412", label="Client RTT Median (P50)")
    ax2.plot(x, srv_m, marker="D", markersize=6.5, linewidth=2.0, linestyle="-.", color="#16a34a", label="Server vLLM E2E Mean")

    for i in range(len(x)):
        ax2.text(x[i], p90_m[i] + 45, f"{p90_m[i]:.0f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#c2410c")
        # Place P50 label inside shaded spread (+40) so it does not touch the 3,000 ms Target SLO dashed line
        ax2.text(x[i], p50_m[i] + 40, f"{p50_m[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9a3412")
        ax2.text(x[i], srv_m[i] + 45, f"{srv_m[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#16a34a")

    ax2.set_title("Panel B: vLLM Hosted on gnb-3 (run_20_mirror_gnb3)\n[Trend Inverts! Offloaded in t1 (2,024 ms) -> Co-located in t4 (2,100 ms)]",
                  fontsize=10.5, fontweight="bold", color="#0f172a", pad=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax2.set_xlabel("Mobility Split Phase", fontsize=9.5, fontweight="bold", color="#334155")
    ax2.set_xlim(-0.45, 3.45)
    ax2.grid(True, linestyle="--", alpha=0.45)

    # Figure-level clean unified legend at the top
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.88),
               ncol=5, fontsize=8.2, framealpha=0.95, edgecolor="#cbd5e1")

    takeaway = (
        "Key Finding: The Mirror Test confirms the UPF Co-location Contention Hypothesis. Whichever node hosts vLLM suffers CPU softirq contention "
        "when mobile UEs concentrate GTP-U decapsulation on that same node. Offloading UPF traffic to the sibling gNodeB improves Server E2E by 76 ms to 267 ms."
    )
    add_takeaway_banner(fig, takeaway, bg_color="#f0fdf4", border_color="#86efac", text_color="#166534", y=0.035)

    plt.subplots_adjust(left=0.07, right=0.96, top=0.78, bottom=0.15, wspace=0.16)
    out_file = OUT_DIR / "02_mirror_test_gnb2_vs_gnb3_colocation.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Figure 2 saved to: {out_file}")


# ==============================================================================
# FIGURE 3: Workload Scaling: 10 UEs vs. 20 UEs
# ==============================================================================
def generate_figure_3():
    rows = load_csv("run_10_20")
    r10 = {r["phase"]: r for r in rows if r["workload_ue"] == "10"}
    r20 = {r["phase"]: r for r in rows if r["workload_ue"] == "20"}

    phases = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "t1 (80:20)\n80% L : 20% X",
        "t2 (50:50)\n50% L : 50% X",
        "t3 (20:80)\n20% L : 80% X",
        "t4 (10:90)\n10% L : 90% X",
    ]
    x = np.arange(len(phases))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300)
    fig.suptitle(
        "Workload Scaling Impact: 10 UEs vs. 20 UEs (run_10_20)",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    plt.figtext(
        0.5,
        0.925,
        "Continuous Batching Saturation, Response Times, and Server Resource Dynamics Across Mobility Splits",
        ha="center",
        fontsize=10.2,
        fontstyle="italic",
        color="#475569",
    )

    # Panel A: Client RTT Comparison (10 UE vs 20 UE)
    p90_10 = [float(r10[p]["rtt_p90"]) for p in phases]
    p50_10 = [float(r10[p]["rtt_p50"]) for p in phases]
    p90_20 = [float(r20[p]["rtt_p90"]) for p in phases]
    p50_20 = [float(r20[p]["rtt_p50"]) for p in phases]

    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85, label="Target SLO (3,000 ms)")

    # 10 UEs curves (Teal/Cyan)
    ax1.plot(x, p90_10, marker="o", markersize=7.5, linewidth=2.2, color="#0d9488", label="10 UEs: Client RTT P90")
    ax1.plot(x, p50_10, marker="s", markersize=7.0, linewidth=2.0, linestyle="--", color="#047857", label="10 UEs: Client RTT P50")

    # 20 UEs curves (Red/Blue)
    ax1.plot(x, p90_20, marker="^", markersize=7.5, linewidth=2.2, color="#dc2626", label="20 UEs: Client RTT P90")
    ax1.plot(x, p50_20, marker="D", markersize=7.0, linewidth=2.0, linestyle="--", color="#1e3a8a", label="20 UEs: Client RTT P50")

    for i in range(len(x)):
        # Stagger 10 UEs to the left (-0.14) and 20 UEs to the right (+0.14) to prevent overlap at crossover points
        ax1.text(x[i] - 0.14, p90_10[i] + 45, f"{p90_10[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0d9488")
        ax1.text(x[i] - 0.14, p50_10[i] - 55, f"{p50_10[i]:.0f} ms", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#047857")

        ax1.text(x[i] + 0.14, p90_20[i] + 45, f"{p90_20[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#dc2626")
        ax1.text(x[i] + 0.14, p50_20[i] - 55, f"{p50_20[i]:.0f} ms", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1e3a8a")

    ax1.set_title("Panel A: Client Response Times (10 UEs vs. 20 UEs)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Duration / Latency (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax1.set_xlabel("Mobility Split Phase", fontsize=9.5, fontweight="bold", color="#334155")
    ax1.set_ylim(2400, 3650)
    ax1.set_xlim(-0.45, 3.45)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), fontsize=7.8, framealpha=0.95, edgecolor="#cbd5e1")

    # Panel B: Server vLLM Performance & Continuous Batching
    w = 0.35
    tok_10 = [float(r10[p]["rate_tok_per_sec"]) for p in phases]
    tok_20 = [float(r20[p]["rate_tok_per_sec"]) for p in phases]
    srv_10 = [float(r10[p]["server_e2e_mean_ms"]) for p in phases]
    srv_20 = [float(r20[p]["server_e2e_mean_ms"]) for p in phases]

    b1 = ax2.bar(x - w/2, tok_10, w, label="10 UEs: Throughput (tok/s)", color="#0d9488", edgecolor="white", alpha=0.88)
    b2 = ax2.bar(x + w/2, tok_20, w, label="20 UEs: Throughput (tok/s)", color="#3b82f6", edgecolor="white", alpha=0.88)

    for i in range(len(x)):
        ax2.text(x[i] - w/2, tok_10[i] + 15, f"{tok_10[i]:.0f} t/s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0d9488")
        ax2.text(x[i] + w/2, tok_20[i] + 15, f"{tok_20[i]:.0f} t/s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2563eb")

    ax2.set_title("Panel B: Server Throughput (+84.6% Throughput for +15.7% Latency)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel("Throughput (Tokens / Second)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax2.set_xlabel("Mobility Split Phase", fontsize=9.5, fontweight="bold", color="#334155")
    ax2.set_ylim(0, 1150)
    ax2.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8.0, framealpha=0.95, edgecolor="#cbd5e1")

    # Inset callout table summarizing metrics in top-right clear space
    avg_tok_10 = np.mean(tok_10)
    avg_tok_20 = np.mean(tok_20)
    avg_srv_10 = np.mean(srv_10)
    avg_srv_20 = np.mean(srv_20)
    batching_gain = (avg_tok_20 - avg_tok_10) / avg_tok_10 * 100
    latency_increase = (avg_srv_20 - avg_srv_10) / avg_srv_10 * 100

    metrics_text = (
        f"Continuous Batching Scaling Dynamics:\n"
        f"• Throughput: {avg_tok_10:.1f} -> {avg_tok_20:.1f} tok/s (+{batching_gain:.1f}%)\n"
        f"• Server E2E: {avg_srv_10:.1f} -> {avg_srv_20:.1f} ms (+{latency_increase:.1f}%)\n"
        f"• Co-location Contention: Server E2E drops ~267 ms from t1 to t4"
    )
    ax2.text(0.98, 0.96, metrics_text, transform=ax2.transAxes, ha="right", va="top",
             fontsize=8.0, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, alpha=0.96))

    takeaway = (
        "Key Finding: vLLM continuous batching achieves +84.6% throughput scaling from 10 to 20 UEs with only a +15.7% increase in GPU latency. "
        "Furthermore, both workloads confirm co-location contention: as traffic shifts from t1 to t4, Server E2E drops by 275.6 ms (10 UEs) and 267.3 ms (20 UEs)."
    )
    add_takeaway_banner(fig, takeaway, bg_color="#eff6ff", border_color="#93c5fd", text_color="#1e3a8a", y=0.038)

    plt.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.15, wspace=0.20)
    out_file = OUT_DIR / "03_workload_scaling_10_vs_20_ue.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Figure 3 saved to: {out_file}")


# ==============================================================================
# FIGURE 4: Token Length Impact: 32 vs. 128 Tokens
# ==============================================================================
def generate_figure_4():
    f128 = {r["phase"]: r for r in load_csv("run_20_5_fixed128")}
    s32 = {r["phase"]: r for r in load_csv("run_20_short_32tokens")}

    phases = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "t1 (80:20)\n80% L : 20% X",
        "t2 (50:50)\n50% L : 50% X",
        "t3 (20:80)\n20% L : 80% X",
        "t4 (10:90)\n10% L : 90% X",
    ]
    x = np.arange(len(phases))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300)
    fig.suptitle(
        "Token Length Sensitivity: 32 Tokens vs. 128 Tokens Across Mobility Splits",
        fontsize=15.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )
    plt.figtext(
        0.5,
        0.925,
        "Transition from Compute-Bound (128 tok) to Network-Dominated (32 tok) Latency Regime (20 UEs, External Wi-Fi)",
        ha="center",
        fontsize=10.2,
        fontstyle="italic",
        color="#475569",
    )

    # Panel A: Client RTT across phases
    p90_32 = [float(s32[p]["rtt_p90"]) for p in phases]
    p50_32 = [float(s32[p]["rtt_p50"]) for p in phases]
    p90_128 = [float(f128[p]["rtt_p90"]) for p in phases]
    p50_128 = [float(f128[p]["rtt_p50"]) for p in phases]

    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.85, label="Target SLO (3,000 ms)")

    # 32 tokens curves (Emerald Green)
    ax1.plot(x, p90_32, marker="o", markersize=7.5, linewidth=2.2, color="#059669", label="32 Tokens: Client RTT P90 (0% SLO Violations)")
    ax1.plot(x, p50_32, marker="s", markersize=7.0, linewidth=2.0, linestyle="--", color="#10b981", label="32 Tokens: Client RTT P50")

    # 128 tokens curves (Red / Blue)
    ax1.plot(x, p90_128, marker="^", markersize=7.5, linewidth=2.2, color="#dc2626", label="128 Tokens: Client RTT P90 (17–42% Violations)")
    ax1.plot(x, p50_128, marker="D", markersize=7.0, linewidth=2.0, linestyle="--", color="#1e3a8a", label="128 Tokens: Client RTT P50")

    for i in range(len(x)):
        # 32 tokens labels
        ax1.text(x[i], p90_32[i] + 45, f"{p90_32[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#059669")
        ax1.text(x[i], p50_32[i] - 55, f"{p50_32[i]:.0f} ms", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#10b981")

        # 128 tokens labels - stagger horizontally to avoid crowding near 3,000 ms line
        ax1.text(x[i] - 0.10, p90_128[i] + 45, f"{p90_128[i]:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#dc2626")
        ax1.text(x[i] + 0.10, p50_128[i] - 55, f"{p50_128[i]:.0f} ms", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1e3a8a")

    ax1.set_title("Panel A: Client Response Times against 3,000 ms SLO Target", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Duration / Latency (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax1.set_xlabel("Mobility Split Phase", fontsize=9.5, fontweight="bold", color="#334155")
    ax1.set_ylim(1400, 3450)
    ax1.set_xlim(-0.45, 3.45)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.50), fontsize=8.0, framealpha=0.95, edgecolor="#cbd5e1")

    # Panel B: Latency Share Shift Breakdown
    categories = ["Fixed 128 Tokens\n(run_20_5_fixed128)", "Short 32 Tokens\n(run_20_short_32tokens)"]
    x_b = np.arange(len(categories))
    w_b = 0.44

    avg_srv_128 = np.mean([float(f128[p]["server_e2e_mean_ms"]) for p in phases])
    avg_rtt_128 = np.mean([float(f128[p]["rtt_mean"]) for p in phases])
    avg_net_128 = avg_rtt_128 - avg_srv_128

    avg_srv_32 = np.mean([float(s32[p]["server_e2e_mean_ms"]) for p in phases])
    avg_rtt_32 = np.mean([float(s32[p]["rtt_mean"]) for p in phases])
    avg_net_32 = avg_rtt_32 - avg_srv_32

    srv_vals = [avg_srv_128, avg_srv_32]
    net_vals = [avg_net_128, avg_net_32]
    total_vals = [avg_rtt_128, avg_rtt_32]

    b_srv = ax2.bar(x_b, srv_vals, w_b, label="Server GPU Compute (vLLM)", color="#1e3a8a", edgecolor="white", linewidth=1.2)
    b_net = ax2.bar(x_b, net_vals, w_b, bottom=srv_vals, label="External Wi-Fi Transit Gap (~1,000 ms Access Link)",
                    color="#ea580c", edgecolor="white", linewidth=1.2)

    for i in range(len(x_b)):
        tot = total_vals[i]
        srv_pct = srv_vals[i] / tot * 100
        net_pct = net_vals[i] / tot * 100

        # Server compute label
        ax2.text(x_b[i], srv_vals[i] / 2, f"{srv_vals[i]:.0f} ms\n({srv_pct:.1f}%)",
                 ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")

        # Network transit label
        ax2.text(x_b[i], srv_vals[i] + (net_vals[i] / 2), f"{net_vals[i]:.0f} ms\n({net_pct:.1f}%)",
                 ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")

        # Total label
        ax2.text(x_b[i], tot + 60, f"Total RTT: {tot:.0f} ms", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color="#0f172a")

    ax2.set_title("Panel B: Latency Share Shift (Compute-Bound vs. Network-Dominated)", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel("Duration (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(categories, fontsize=9.2, fontweight="bold", color="#1e293b")
    ax2.set_ylim(0, 3900)
    ax2.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8.0, framealpha=0.95, edgecolor="#cbd5e1")

    # Shift annotation callout in top-right clear space above the 32 tokens bar
    shift_text = (
        "Regime Shift Insight:\n"
        "• 128 -> 32 tokens cuts GPU time by -60.8% (1,898 ms -> 745 ms).\n"
        "• Because external Wi-Fi transit remains fixed at ~894–957 ms,\n"
        "  network transit shifts from secondary (33.5%) to\n"
        "  the DOMINANT BOTTLENECK (54.5%)!\n"
        "• Under 32 tokens: 0.0% SLO violations."
    )
    ax2.text(0.97, 0.70, shift_text, transform=ax2.transAxes, ha="right", va="top",
             fontsize=8.0, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, alpha=0.96))

    takeaway = (
        "Key Finding: Token length dictates the latency bottleneck regime. At 128 tokens, GPU compute dominates (66.5% of RTT). "
        "At 32 tokens, GPU execution drops to 745 ms, making the external Wi-Fi access link (894 ms) account for 54.5% of total response time. "
        "Short-token prompts achieve 0.0% SLO violations."
    )
    add_takeaway_banner(fig, takeaway, bg_color="#fef2f2", border_color="#f87171", text_color="#991b1b", y=0.038)

    plt.subplots_adjust(left=0.07, right=0.96, top=0.86, bottom=0.15, wspace=0.20)
    out_file = OUT_DIR / "04_token_length_impact_32_vs_128.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Figure 4 saved to: {out_file}")


def main():
    print(f"Generating Consultation 2 figures in: {OUT_DIR}")
    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
    generate_figure_4()
    print("[✓] All 4 Consultation 2 figures generated successfully!")


if __name__ == "__main__":
    main()
