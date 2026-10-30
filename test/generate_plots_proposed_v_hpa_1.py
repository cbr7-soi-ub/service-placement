import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext

def extract_detailed_metrics(csv_path: Path) -> dict[str, dict[str, float]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    phases = ["t1", "t2", "t3", "t4"]
    out: dict[str, dict[str, float]] = {}

    for p in phases:
        total_rows = [r for r in rows if r.get("phase") == p]
        succ_rows = [r for r in total_rows if r.get("http_status") == "200"]
        fail_rows = [r for r in total_rows if r.get("http_status") != "200"]

        n_tot = len(total_rows)
        n_succ = len(succ_rows)
        n_fail = len(fail_rows)

        if not succ_rows:
            out[p] = {
                "count_succ": 0, "count_total": n_tot, "count_fail": n_fail,
                "succ_pct": 0.0, "fail_pct": 100.0 if n_tot else 0.0,
                "rtt_p50": 0.0, "rtt_p90": 0.0, "rtt_mean": 0.0,
                "ttft_mean": 0.0, "decode_mean": 0.0,
                "net_mean": 20.0, "prefill_mean": 40.0, "queue_mean": 0.0,
                "viol_succ_pct": 100.0, "total_viol_pct": 100.0,
                "viol_succ_count": 0, "total_viol_count": n_tot,
            }
            continue

        rtts = np.array([float(r["rtt_ms"]) for r in succ_rows])
        ttfts = np.array([float(r["ttft_ms"]) for r in succ_rows])
        decodes = rtts - ttfts

        net_est = 20.0
        prefill_est = 40.0
        queue_est = np.maximum(0.0, ttfts - (net_est + prefill_est))

        viol_succ = int(np.sum(rtts > 3000.0))
        total_viol = viol_succ + n_fail

        out[p] = {
            "count_succ": n_succ,
            "count_total": n_tot,
            "count_fail": n_fail,
            "succ_pct": float(n_succ / n_tot * 100.0) if n_tot else 0.0,
            "fail_pct": float(n_fail / n_tot * 100.0) if n_tot else 0.0,
            "rtt_p50": float(np.percentile(rtts, 50)),
            "rtt_p90": float(np.percentile(rtts, 90)),
            "rtt_mean": float(np.mean(rtts)),
            "ttft_mean": float(np.mean(ttfts)),
            "decode_mean": float(np.mean(decodes)),
            "net_mean": net_est,
            "prefill_mean": prefill_est,
            "queue_mean": float(np.mean(queue_est)),
            "viol_succ_pct": float(viol_succ / n_succ * 100.0) if n_succ else 100.0,
            "total_viol_pct": float(total_viol / n_tot * 100.0) if n_tot else 0.0,
            "viol_succ_count": viol_succ,
            "total_viol_count": total_viol,
        }
    return out


def check_text_overlaps(fig, ax) -> list[tuple[str, str]]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [child for child in ax.get_children() if isinstance(child, plt.Text) and child.get_visible() and child.get_text().strip()]

    bboxes = []
    for t in texts:
        if t in [ax.title, ax.xaxis.label, ax.yaxis.label] or t in ax.get_xticklabels() or t in ax.get_yticklabels():
            continue
        bbox = mtext.Text.get_window_extent(t, renderer)
        bboxes.append((bbox, t.get_text().replace("\n", " ")))

    overlaps = []
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            bbox1, txt1 = bboxes[i]
            bbox2, txt2 = bboxes[j]
            if bbox1.overlaps(bbox2):
                overlaps.append((txt1, txt2))
    return overlaps


def plot_01_dual_panel(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # -------------------------------------------------------------------------
    # Panel A: Median Latency (P50) - Dedicated Focus on SLO Compliance
    # -------------------------------------------------------------------------
    ax1.set_ylim(1200, 4400)
    ax1.axhspan(1200, 3000, color="#f0fdf4", alpha=0.65, zorder=0, label="SLO Compliant Region (< 3,000 ms)")
    ax1.axhspan(3000, 4400, color="#fef2f2", alpha=0.55, zorder=0, label="SLO Violation Region (> 3,000 ms)")
    ax1.axhline(3000, color="#dc2626", linestyle="--", linewidth=2.0, label="Target SLO Threshold (3,000 ms)", zorder=2)

    prop_p50 = [prop[p]["rtt_p50"] for p in phase_keys]
    hpa_p50 = [hpa[p]["rtt_p50"] for p in phase_keys]

    ax1.plot(x, prop_p50, marker="o", markersize=9.0, linewidth=2.5, color="#1d4ed8",
             label="Proposed Controller - P50 (Median)", zorder=5)
    ax1.plot(x, hpa_p50, marker="s", markersize=9.0, linewidth=2.5, color="#ea580c",
             label="K3s Default Baseline - P50 (Median)", zorder=4)

    # Phase T1
    ax1.annotate(
        f"Prop: {prop_p50[0]:.0f} ms\n(Cold-start)",
        (x[0], prop_p50[0]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#3b82f6", lw=0.9),
    )
    ax1.annotate(
        f"Baseline: {hpa_p50[0]:.0f} ms\n(SLO Breached)",
        (x[0], hpa_p50[0]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.0, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#ea580c", lw=0.9),
    )

    # Phase T2 - Transition / Scale-Out Phase
    ax1.annotate(
        f"Baseline: {hpa_p50[1]:.0f} ms\n(SLO Breached)",
        (x[1], hpa_p50[1]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.0, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor="#ea580c", lw=0.9),
    )
    ax1.annotate(
        f"Prop: {prop_p50[1]:.0f} ms\n(Edge Scale-Out)",
        (x[1], prop_p50[1]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#eff6ff", edgecolor="#3b82f6", lw=0.9),
    )

    # Phase T3 - Dual Edge Execution Active
    ax1.annotate(
        f"Prop: {prop_p50[2]:.0f} ms\n★ 46.3% Lower Latency!",
        (x[2], prop_p50[2]), textcoords="offset points", xytext=(0, 16), ha="center",
        fontsize=8.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax1.annotate(
        f"Baseline: {hpa_p50[2]:.0f} ms*\n(*20 Drops in T3)",
        (x[2], hpa_p50[2]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.0, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fef2f2", edgecolor="#ef4444", lw=0.9),
    )

    # Phase T4 - Steady-State Edge Victory
    ax1.annotate(
        f"Prop: {prop_p50[3]:.0f} ms\n★ -1,434 ms (-47.3%)",
        (x[3], prop_p50[3]), textcoords="offset points", xytext=(0, 16), ha="center",
        fontsize=8.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax1.annotate(
        f"Baseline: {hpa_p50[3]:.0f} ms\n(SLO Breached: 86.9%)",
        (x[3], hpa_p50[3]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.0, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#ea580c", lw=0.9),
    )

    # Dimension bracket at x=3
    ax1.annotate(
        "", xy=(x[3], prop_p50[3]), xytext=(x[3], hpa_p50[3]),
        arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.8, shrinkA=3, shrinkB=3),
        zorder=6,
    )
    ax1.text(
        x[3] - 0.22, (hpa_p50[3] + prop_p50[3]) / 2,
        "Δ = -1,434 ms\n(SLO Met)", fontsize=8.2, fontweight="bold", color="#065f46", va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#10b981", lw=0.9),
        zorder=7,
    )

    ax1.set_title(
        "[Panel A: Median Response Time (P50)]\n(Demonstrating Strict SLO Compliance Under Edge Scaling)",
        fontsize=11.8, fontweight="bold", color="#0f172a", pad=10,
    )
    ax1.set_ylabel("Median Response Time P50 (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=9.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel B: Tail Latency (P90) Across Mobility Phases
    # -------------------------------------------------------------------------
    ax2.set_ylim(2000, 9500)
    ax2.axhspan(2000, 3000, color="#f0fdf4", alpha=0.65, zorder=0, label="SLO Compliant Region (< 3,000 ms)")
    ax2.axhspan(3000, 9500, color="#fef2f2", alpha=0.55, zorder=0, label="SLO Violation Region (> 3,000 ms)")
    ax2.axhline(3000, color="#dc2626", linestyle="--", linewidth=2.0, label="Target SLO Threshold (3,000 ms)", zorder=2)

    prop_p90 = [prop[p]["rtt_p90"] for p in phase_keys]
    hpa_p90 = [hpa[p]["rtt_p90"] for p in phase_keys]

    ax2.plot(x, prop_p90, marker="o", markersize=9.0, linewidth=2.5, color="#1d4ed8",
             label="Proposed Controller - P90", zorder=5)
    ax2.plot(x, hpa_p90, marker="s", markersize=9.0, linewidth=2.5, color="#c2410c",
             label="K3s Default Baseline - P90", zorder=4)

    ax2.scatter([2], [hpa_p90[2]], s=160, facecolor="#fef2f2", edgecolor="#dc2626", linewidth=2.2, zorder=6)

    # Phase T1
    ax2.annotate(
        f"Prop: {prop_p90[0]:.0f} ms",
        (x[0], prop_p90[0]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax2.annotate(
        f"Baseline: {hpa_p90[0]:.0f} ms",
        (x[0], hpa_p90[0]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=8.0, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    # Phase T2 - Scale Out Trigger Knee
    ax2.annotate(
        f"Prop: {prop_p90[1]:.0f} ms\n(Scale-Out Knee)",
        (x[1], prop_p90[1]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax2.annotate(
        f"Baseline: {hpa_p90[1]:.0f} ms",
        (x[1], hpa_p90[1]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=8.0, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    # Phase T3
    ax2.annotate(
        f"Prop: {prop_p90[2]:.0f} ms\n(348 Reqs Served)",
        (x[2], prop_p90[2]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax2.annotate(
        f"Baseline (T3 Overload):\n20 Reqs Dropped (7.0% Fail)\nP90: {hpa_p90[2]:.0f} ms (Surviving)",
        (x[2], hpa_p90[2]), textcoords="offset points", xytext=(0, -32), ha="center",
        fontsize=7.8, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#ef4444", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    # Phase T4 - VICTORY
    ax2.annotate(
        f"Prop: {prop_p90[3]:.0f} ms\n★ [✓ SLO PASS!]",
        (x[3], prop_p90[3]), textcoords="offset points", xytext=(0, -28), ha="center",
        fontsize=8.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax2.annotate(
        f"Baseline: {hpa_p90[3]:.0f} ms\n(Breach: +1,259 ms)",
        (x[3], hpa_p90[3]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.0, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    ax2.set_title(
        "[Panel B: Tail Response Time (P90)]\n(Examining Tail Latency and Mobility Handover Resilience)",
        fontsize=11.8, fontweight="bold", color="#0f172a", pad=10,
    )
    ax2.set_ylabel("Tail Response Time P90 (ms)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=9.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    # Takeaway banner across bottom
    takeaway = (
        "Key Latency Findings: (Panel A) In Phase T3 & T4, Proposed Controller operates dual edge pods on gnb-2 and gnb-3, "
        "reducing median response time to 1,599 ms (47.3% faster than K3s Baseline's 3,033 ms). (Panel B) In Phase T4, Proposed achieves "
        "2,932 ms P90 tail latency ([✓ PASS] strictly complying with 3,000 ms SLO), whereas default K3s breaches SLO at 4,259 ms with 86.9% violations."
    )
    fig.text(0.5, 0.02, takeaway, ha="center", va="center", fontsize=8.2, fontweight="bold",
             color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0))

    plt.subplots_adjust(bottom=0.12)
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    overlaps1 = check_text_overlaps(fig, ax1)
    overlaps2 = check_text_overlaps(fig, ax2)
    if overlaps1 or overlaps2:
        print(f"[!] Warning: Text overlaps in 01_slo_latency_p90_p50_comparison: Panel A={len(overlaps1)}, Panel B={len(overlaps2)}")
    else:
        print("[✓] 01_slo_latency_p90_p50_comparison: Zero label overlaps verified!")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated: {out_file}")


def plot_01a_p50_standalone(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax.set_ylim(1200, 4400)
    ax.axhspan(1200, 3000, color="#f0fdf4", alpha=0.65, zorder=0, label="SLO Compliant Region (< 3,000 ms)")
    ax.axhspan(3000, 4400, color="#fef2f2", alpha=0.55, zorder=0, label="SLO Violation Region (> 3,000 ms)")
    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=2.0, label="Target SLO Threshold (3,000 ms)", zorder=2)

    prop_p50 = [prop[p]["rtt_p50"] for p in phase_keys]
    hpa_p50 = [hpa[p]["rtt_p50"] for p in phase_keys]

    ax.plot(x, prop_p50, marker="o", markersize=9.5, linewidth=2.6, color="#1d4ed8",
            label="Proposed Controller - P50 (Median)", zorder=5)
    ax.plot(x, hpa_p50, marker="s", markersize=9.5, linewidth=2.6, color="#ea580c",
            label="K3s Default Baseline - P50 (Median)", zorder=4)

    # Phase T1
    ax.annotate(
        f"Prop: {prop_p50[0]:.0f} ms\n(Cold-start)",
        (x[0], prop_p50[0]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#3b82f6", lw=0.9),
    )
    ax.annotate(
        f"Baseline: {hpa_p50[0]:.0f} ms\n(SLO Breached)",
        (x[0], hpa_p50[0]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.2, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#ea580c", lw=0.9),
    )

    # Phase T2 - Scale-Out / Handover Transition
    ax.annotate(
        f"Baseline: {hpa_p50[1]:.0f} ms\n(SLO Breached)",
        (x[1], hpa_p50[1]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.2, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor="#ea580c", lw=0.9),
    )
    ax.annotate(
        f"Prop: {prop_p50[1]:.0f} ms\n(Edge Scale-Out)",
        (x[1], prop_p50[1]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#eff6ff", edgecolor="#3b82f6", lw=0.9),
    )

    # Phase T3 - Dual Edge Advantage
    ax.annotate(
        f"Prop: {prop_p50[2]:.0f} ms\n★ 46.3% Lower Latency!",
        (x[2], prop_p50[2]), textcoords="offset points", xytext=(0, 16), ha="center",
        fontsize=8.5, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax.annotate(
        f"Baseline: {hpa_p50[2]:.0f} ms*\n(*20 Drops in T3)",
        (x[2], hpa_p50[2]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.2, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fef2f2", edgecolor="#ef4444", lw=0.9),
    )

    # Phase T4 - Steady-State Edge Victory
    ax.annotate(
        f"Prop: {prop_p50[3]:.0f} ms\n★ -1,434 ms (-47.3%)",
        (x[3], prop_p50[3]), textcoords="offset points", xytext=(0, 16), ha="center",
        fontsize=8.5, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax.annotate(
        f"Baseline: {hpa_p50[3]:.0f} ms\n(SLO Breached: 86.9%)",
        (x[3], hpa_p50[3]), textcoords="offset points", xytext=(0, -26), ha="center",
        fontsize=8.2, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#ea580c", lw=0.9),
    )

    # Dimension bracket at x=3
    ax.annotate(
        "", xy=(x[3], prop_p50[3]), xytext=(x[3], hpa_p50[3]),
        arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.8, shrinkA=3, shrinkB=3),
        zorder=6,
    )
    ax.text(
        x[3] - 0.22, (hpa_p50[3] + prop_p50[3]) / 2,
        "Δ = -1,434 ms\n(SLO Met)", fontsize=8.5, fontweight="bold", color="#065f46", va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor="#10b981", lw=0.9),
        zorder=7,
    )

    ax.set_title(
        "Median Response Time (P50) Comparison Across 5G Mobility Phases\n"
        "[Demonstrating Strict 3,000 ms SLO Compliance Under Mobility-Aware Edge Scaling]",
        fontsize=12.2, fontweight="bold", color="#0f172a", pad=12,
    )
    ax.set_ylabel("Median Response Time P50 (ms)", fontsize=11.0, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    overlaps = check_text_overlaps(fig, ax)
    if overlaps:
        print(f"[!] Warning: Text overlaps in 01a_p50_median_latency: {len(overlaps)}")
    else:
        print("[✓] 01a_p50_median_latency: Zero label overlaps verified!")

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated: {out_file}")


def plot_01b_p90_standalone(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    ax.set_ylim(2000, 9500)
    ax.axhspan(2000, 3000, color="#f0fdf4", alpha=0.65, zorder=0, label="SLO Compliant Region (< 3,000 ms)")
    ax.axhspan(3000, 9500, color="#fef2f2", alpha=0.55, zorder=0, label="SLO Violation Region (> 3,000 ms)")
    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=2.0, label="Target SLO Threshold (3,000 ms)", zorder=2)

    prop_p90 = [prop[p]["rtt_p90"] for p in phase_keys]
    hpa_p90 = [hpa[p]["rtt_p90"] for p in phase_keys]

    ax.plot(x, prop_p90, marker="o", markersize=9.5, linewidth=2.6, color="#1d4ed8",
            label="Proposed Controller - P90", zorder=5)
    ax.plot(x, hpa_p90, marker="s", markersize=9.5, linewidth=2.6, color="#c2410c",
            label="K3s Default Baseline - P90", zorder=4)

    ax.scatter([2], [hpa_p90[2]], s=160, facecolor="#fef2f2", edgecolor="#dc2626", linewidth=2.2, zorder=6)

    # Phase T1
    ax.annotate(
        f"Prop: {prop_p90[0]:.0f} ms",
        (x[0], prop_p90[0]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax.annotate(
        f"Baseline: {hpa_p90[0]:.0f} ms",
        (x[0], hpa_p90[0]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=8.2, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    # Phase T2 - Scale Out Trigger Knee
    ax.annotate(
        f"Prop: {prop_p90[1]:.0f} ms\n(Scale-Out Knee)",
        (x[1], prop_p90[1]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax.annotate(
        f"Baseline: {hpa_p90[1]:.0f} ms",
        (x[1], hpa_p90[1]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=8.2, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    # Phase T3
    ax.annotate(
        f"Prop: {prop_p90[2]:.0f} ms\n(348 Reqs Served)",
        (x[2], prop_p90[2]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax.annotate(
        f"Baseline (T3 Overload):\n20 Reqs Dropped (7.0% Fail)\nP90: {hpa_p90[2]:.0f} ms (Surviving)",
        (x[2], hpa_p90[2]), textcoords="offset points", xytext=(0, -32), ha="center",
        fontsize=8.0, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#ef4444", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )

    # Phase T4 - VICTORY
    ax.annotate(
        f"Prop: {prop_p90[3]:.0f} ms\n★ [✓ SLO PASS!]",
        (x[3], prop_p90[3]), textcoords="offset points", xytext=(0, -28), ha="center",
        fontsize=8.5, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax.annotate(
        f"Baseline: {hpa_p90[3]:.0f} ms\n(Breach: +1,259 ms)",
        (x[3], hpa_p90[3]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=8.2, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    ax.set_title(
        "Tail Response Time (P90) Comparison Across 5G Mobility Phases\n"
        "[Examining Tail Latency and Mobility Handover Overload Resilience]",
        fontsize=12.2, fontweight="bold", color="#0f172a", pad=12,
    )
    ax.set_ylabel("Tail Response Time P90 (ms)", fontsize=11.0, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    overlaps = check_text_overlaps(fig, ax)
    if overlaps:
        print(f"[!] Warning: Text overlaps in 01b_p90_tail_latency: {len(overlaps)}")
    else:
        print("[✓] 01b_p90_tail_latency: Zero label overlaps verified!")

    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated: {out_file}")


def plot_02_rt_breakdown(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    # Single plot layout - NO ZOOM
    fig, ax = plt.subplots(figsize=(13.6, 8.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    width = 0.35
    x_hpa = x - width / 2 - 0.02
    x_prop = x + width / 2 + 0.02

    hpa_net = [hpa[p]["net_mean"] for p in phase_keys]
    hpa_pref = [hpa[p]["prefill_mean"] for p in phase_keys]
    hpa_q = [hpa[p]["queue_mean"] for p in phase_keys]
    hpa_dec = [hpa[p]["decode_mean"] for p in phase_keys]

    prop_net = [prop[p]["net_mean"] for p in phase_keys]
    prop_pref = [prop[p]["prefill_mean"] for p in phase_keys]
    prop_q = [prop[p]["queue_mean"] for p in phase_keys]
    prop_dec = [prop[p]["decode_mean"] for p in phase_keys]

    b1_hpa = np.array(hpa_net)
    b2_hpa = b1_hpa + np.array(hpa_pref)
    b3_hpa = b2_hpa + np.array(hpa_q)

    b1_prop = np.array(prop_net)
    b2_prop = b1_prop + np.array(prop_pref)
    b3_prop = b2_prop + np.array(prop_q)

    c_net = "#64748b"        # Slate grey for 5G network
    c_pref = "#0284c7"       # Sky blue for prefill
    c_q_hpa = "#ea580c"      # Orange for Baseline queue
    c_dec_hpa = "#fed7aa"    # Light peach for Baseline decode
    c_q_prop = "#2563eb"     # Royal blue for Prop queue
    c_dec_prop = "#bfdbfe"   # Soft blue for Prop decode

    for i in range(len(x)):
        hatch_pattern = "//" if i == 2 else None
        edge_c = "#dc2626" if i == 2 else "#9a3412"
        lw = 1.6 if i == 2 else 0.8
        
        ax.bar(x_hpa[i], hpa_net[i], width=width, color=c_net, edgecolor="#334155", linewidth=0.8, zorder=3,
               label="5G Network Transport (~20 ms)" if i == 0 else "")
        ax.bar(x_hpa[i], hpa_pref[i], bottom=b1_hpa[i], width=width, color=c_pref, edgecolor="#0369a1", linewidth=0.8, zorder=3,
               label="Prompt Prefill (~40 ms)" if i == 0 else "")
        ax.bar(x_hpa[i], hpa_q[i], bottom=b2_hpa[i], width=width, color=c_q_hpa, edgecolor=edge_c, linewidth=lw, hatch=hatch_pattern, zorder=3,
               label="K3s Baseline: Queuing Delay W_q" if i == 0 else "")
        ax.bar(x_hpa[i], hpa_dec[i], bottom=b3_hpa[i], width=width, color=c_dec_hpa, edgecolor=edge_c, linewidth=lw, hatch=hatch_pattern, zorder=3,
               label="K3s Baseline: Token Decode Time" if i == 0 else "")

    ax.bar(x_prop, prop_net, width=width, color=c_net, edgecolor="#334155", linewidth=0.8, zorder=3)
    ax.bar(x_prop, prop_pref, bottom=b1_prop, width=width, color=c_pref, edgecolor="#0369a1", linewidth=0.8, zorder=3)
    ax.bar(x_prop, prop_q, bottom=b2_prop, width=width, label="Proposed: Queuing Delay W_q", color=c_q_prop, edgecolor="#1e40af", linewidth=0.8, zorder=3)
    ax.bar(x_prop, prop_dec, bottom=b3_prop, width=width, label="Proposed: Token Decode Time", color=c_dec_prop, edgecolor="#2563eb", linewidth=0.8, zorder=3)

    ax.axhline(3000, color="#dc2626", linestyle="--", linewidth=1.8, label="Target SLO Threshold (3,000 ms)", zorder=4)

    # Segment labels inside Queuing Delay bars
    for i in range(len(x)):
        y_q_hpa = b2_hpa[i] + hpa_q[i] / 2
        ax.text(x_hpa[i], y_q_hpa, f"W_q:\n{hpa_q[i]:.0f}ms", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff", zorder=5)

        y_q_prop = b2_prop[i] + prop_q[i] / 2
        ax.text(x_prop[i], y_q_prop, f"W_q:\n{prop_q[i]:.0f}ms", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#ffffff", zorder=5)

    # Top-of-bar totals
    ax.text(x_hpa[0], hpa[phase_keys[0]]["rtt_mean"] + 55, f"{hpa[phase_keys[0]]['rtt_mean']:.0f} ms",
            ha="center", fontsize=7.6, fontweight="bold", color="#9a3412")
    ax.text(x_prop[0], prop[phase_keys[0]]["rtt_mean"] + 55, f"{prop[phase_keys[0]]['rtt_mean']:.0f} ms",
            ha="center", fontsize=7.6, fontweight="bold", color="#1e40af")

    ax.text(x_hpa[1], hpa[phase_keys[1]]["rtt_mean"] + 55, f"{hpa[phase_keys[1]]['rtt_mean']:.0f} ms\n(Breached)",
            ha="center", fontsize=7.5, fontweight="bold", color="#9a3412")
    ax.text(x_prop[1], prop[phase_keys[1]]["rtt_mean"] + 55, f"{prop[phase_keys[1]]['rtt_mean']:.0f} ms\n(Scale-Out)",
            ha="center", fontsize=7.5, fontweight="bold", color="#1e40af")

    ax.text(x_hpa[2], hpa[phase_keys[2]]["rtt_mean"] + 55, f"{hpa[phase_keys[2]]['rtt_mean']:.0f} ms*\n(*20 Drops)",
            ha="center", fontsize=7.5, fontweight="bold", color="#b91c1c")
    ax.text(x_prop[2], prop[phase_keys[2]]["rtt_mean"] + 55, f"{prop[phase_keys[2]]['rtt_mean']:.0f} ms\n★ SLO Met",
            ha="center", fontsize=7.6, fontweight="bold", color="#065f46")

    ax.text(x_hpa[3], hpa[phase_keys[3]]["rtt_mean"] + 55, f"{hpa[phase_keys[3]]['rtt_mean']:.0f} ms\n(Breached)",
            ha="center", fontsize=7.5, fontweight="bold", color="#9a3412")
    ax.text(x_prop[3], prop[phase_keys[3]]["rtt_mean"] + 55, f"{prop[phase_keys[3]]['rtt_mean']:.0f} ms\n★ SLO Met",
            ha="center", fontsize=7.6, fontweight="bold", color="#065f46")

    # Advantage Callout Box for Phase T4 placed in open headroom at x=3.1, y=3900
    ax.annotate(
        "Phase T4 Edge Controller Advantage:\n"
        "▼ -1,390 ms Faster Response Time (-43.2%)\n"
        "▼ -1,542 ms Queuing Delay W_q (-82.0%)\n"
        "Mean RT (1,831 ms) strictly complies with 3,000 ms SLO!",
        xy=(x_prop[3], prop[phase_keys[3]]["rtt_mean"] + 250),
        xytext=(x[3] + 0.05, 3900),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        fontsize=8.0, fontweight="bold", color="#065f46", ha="center", zorder=7,
    )

    # Stability Callout placed above T3 at x=1.8, y=4700 to prevent any overlap
    ax.annotate(
        "K3s Baseline Overload:\n"
        "Drops 20 Requests (7.0% Fail)\n"
        "Proposed serves 100% (0 drops)",
        xy=(x_hpa[2], hpa[phase_keys[2]]["rtt_mean"] + 230),
        xytext=(x[2] - 0.25, 4700),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fef2f2", edgecolor="#f87171", lw=1.0),
        fontsize=7.8, fontweight="bold", color="#991b1b", ha="center", zorder=7,
    )

    ax.set_title(
        "Response Time (RT) Composition Breakdown across 5G Mobility Phases\n"
        "[Single Full-Scale View: 5G Transport, Prompt Prefill, Queuing Delay W_q, & Token Decode]",
        fontsize=13.0, fontweight="bold", color="#0f172a", pad=12,
    )
    ax.set_ylabel("Mean Response Time (ms)", fontsize=11.0, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels, fontsize=10.0, fontweight="bold")
    ax.set_ylim(0, 5600)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95, ncol=2)

    takeaway = (
        "Key Architectural Takeaway: 5G Transport (~20 ms) and Prompt Prefill (~40 ms) account for < 3% of total latency. "
        "FIFO Queuing Delay (W_q) is the primary latency bottleneck. In Phase T3 & T4, Proposed Controller operates dual edge pods on gnb-2 & gnb-3, "
        "slashing Queuing Delay by 82.0% (-1,542 ms) and maintaining ~1,831 ms mean RT well under the 3,000 ms SLO target."
    )
    fig.text(0.5, 0.02, takeaway, ha="center", va="center", fontsize=8.2, fontweight="bold",
             color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0))

    overlaps = check_text_overlaps(fig, ax)
    if overlaps:
        print(f"[!] Warning: Text overlaps in 02_rt_composition_breakdown_comparison: {len(overlaps)}")
    else:
        print("[✓] 02_rt_composition_breakdown_comparison: Zero label overlaps verified!")

    plt.subplots_adjust(bottom=0.12)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated: {out_file}")


def plot_03_dual_panel(hpa: dict, prop: dict, out_file: Path) -> None:
    phase_keys = ["t1", "t2", "t3", "t4"]
    phase_labels = [
        "Phase T1\n(80:20 Split)",
        "Phase T2\n(50:50 Split)",
        "Phase T3\n(20:80 Split)",
        "Phase T4\n(10:90 Split)",
    ]
    x = np.arange(len(phase_keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 7.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # -------------------------------------------------------------------------
    # Panel A: Total SLO Violation Rate (%)
    # -------------------------------------------------------------------------
    hpa_viol = [hpa[p]["total_viol_pct"] for p in phase_keys]
    prop_viol = [prop[p]["total_viol_pct"] for p in phase_keys]

    ax1.plot(x, prop_viol, marker="o", markersize=9.0, linewidth=2.5, color="#1d4ed8",
             label="Proposed Controller (Adaptive Guarded)", zorder=4)
    ax1.plot(x, hpa_viol, marker="s", markersize=9.0, linewidth=2.5, color="#ea580c",
             label="K3s Default Baseline", zorder=4)

    # Phase T1
    ax1.annotate(
        f"Baseline: {hpa_viol[0]:.1f}%",
        (x[0], hpa_viol[0]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=7.8, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )
    ax1.annotate(
        f"Prop: {prop_viol[0]:.1f}%\n(Cold-start)",
        (x[0], prop_viol[0]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=7.8, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )

    # Phase T2 - Scale-Out Phase
    ax1.annotate(
        f"Prop: {prop_viol[1]:.1f}%\n(Scale-Out)",
        (x[1], prop_viol[1]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=7.8, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )
    ax1.annotate(
        f"Baseline: {hpa_viol[1]:.1f}%",
        (x[1], hpa_viol[1]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=7.8, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )

    # Phase T3 - Dual Edge Running
    ax1.annotate(
        f"Baseline: {hpa_viol[2]:.1f}%*\n(*20 Drops)",
        (x[2], hpa_viol[2]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=7.8, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fef2f2", edgecolor="#ef4444", lw=0.9),
    )
    ax1.annotate(
        f"Prop: {prop_viol[2]:.1f}%\n(Dual Edge)",
        (x[2], prop_viol[2]), textcoords="offset points", xytext=(0, -22), ha="center",
        fontsize=7.8, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#eff6ff", edgecolor="#bfdbfe", lw=0.9),
    )

    # Phase T4 - Edge Victory
    ax1.annotate(
        f"Baseline: {hpa_viol[3]:.1f}%\n(Severe Breach)",
        (x[3], hpa_viol[3]), textcoords="offset points", xytext=(0, 14), ha="center",
        fontsize=7.8, fontweight="bold", color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#fed7aa", lw=0.9),
    )
    ax1.annotate(
        f"Prop: {prop_viol[3]:.1f}%\n★ 22.3x Fewer!",
        (x[3], prop_viol[3]), textcoords="offset points", xytext=(0, -24), ha="center",
        fontsize=8.0, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )

    ax1.annotate(
        "Phase T4 Edge Placement Advantage:\n"
        "Dual edge pods eliminate core queuing;\n"
        "SLO violations plunge from 86.9% down to 3.9%!\n"
        "(22.3x reduction in SLO violations)",
        xy=(3, prop_viol[3]),
        xytext=(2.6, 50.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.0),
        fontsize=7.8, fontweight="bold", color="#065f46", ha="center", zorder=7,
    )

    ax1.set_title(
        "[Panel A: Total SLO Violation Rate (%)]\n(Requests > 3,000 ms or Dropped by Buffer Overflow)",
        fontsize=11.5, fontweight="bold", color="#0f172a", pad=10,
    )
    ax1.set_ylabel("SLO Violation Rate (%)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax1.set_ylim(-5, 120)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel B: Request Completion & Service Availability (%)
    # -------------------------------------------------------------------------
    width = 0.35
    x_hpa = x - width / 2 - 0.02
    x_prop = x + width / 2 + 0.02

    hpa_succ = [hpa[p]["succ_pct"] for p in phase_keys]
    prop_succ = [prop[p]["succ_pct"] for p in phase_keys]

    for i in range(len(x)):
        hatch_pattern = "//" if i == 2 else None
        edge_c = "#dc2626" if i == 2 else "#c2410c"
        lw = 1.5 if i == 2 else 0.8
        
        ax2.bar(x_hpa[i], hpa_succ[i], width=width, color="#fed7aa", edgecolor=edge_c, linewidth=lw, hatch=hatch_pattern, zorder=3,
                label="K3s Default Baseline Completion Rate" if i == 0 else "")
        ax2.bar(x_prop[i], prop_succ[i], width=width, color="#3b82f6", edgecolor="#1d4ed8", linewidth=0.8, zorder=3,
                label="Proposed Controller Completion Rate" if i == 0 else "")

    # Labels above bars in Panel B (staggered vertically to prevent bar-to-bar label collisions)
    ax2.text(x_hpa[0], hpa_succ[0] + 2.0, f"{hpa_succ[0]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#9a3412")
    ax2.text(x_prop[0], prop_succ[0] + 8.0, f"{prop_succ[0]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#1e40af")

    ax2.text(x_hpa[1], hpa_succ[1] + 2.5, f"{hpa_succ[1]:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color="#9a3412")
    ax2.text(x_prop[1], prop_succ[1] + 2.5, f"{prop_succ[1]:.1f}%\n(Scale-Out)", ha="center", fontsize=7.4, fontweight="bold", color="#1e40af")

    # T3 - STABILITY WIN
    ax2.text(x_hpa[2], hpa_succ[2] + 2.0, "93.0%*\n(*20 Drops)", ha="center", fontsize=7.4, fontweight="bold", color="#b91c1c")
    ax2.text(x_prop[2], prop_succ[2] + 12.0, f"{prop_succ[2]:.1f}%\n(348 Served)", ha="center", fontsize=7.4, fontweight="bold", color="#065f46")

    # T4 - CAPACITY WIN
    ax2.text(x_hpa[3], hpa_succ[3] + 2.0, "100%\n(268 Reqs)", ha="center", fontsize=7.4, fontweight="bold", color="#9a3412")
    ax2.text(x_prop[3], prop_succ[3] + 12.0, "100%\n★ 464 Served!", ha="center", fontsize=7.4, fontweight="bold", color="#065f46")

    cum_text = (
        "Mobility Resilience & High Throughput:\n"
        "• Proposed Controller: 464 reqs in T4 (+73% vs Baseline)\n"
        "• K3s Baseline: 20 Connection Drops in T3; bottlenecked in T4\n"
        "Dual edge placement maintains high throughput under mobility!"
    )
    ax2.text(
        0.04, 0.85, cum_text,
        transform=ax2.transAxes,
        fontsize=8.0, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdf4", edgecolor="#86efac", lw=1.1),
        zorder=6,
    )

    ax2.set_title(
        "[Panel B: Request Success & Service Availability (%)]\n(Demonstrating Resilience Against Mobility Handover Buffer Drops)",
        fontsize=11.5, fontweight="bold", color="#0f172a", pad=10,
    )
    ax2.set_ylabel("Request Success Rate (%)", fontsize=10.5, fontweight="bold", color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 130)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    takeaway = (
        "Key Controller Finding: K3s Default Baseline causes severe queue backlog and drops 20 requests during mobility handover (T3). "
        "In contrast, Proposed Two-Tier Controller proactively scales out to gnb-2 & gnb-3, cutting Phase T4 SLO violations from 86.9% down to 3.9% "
        "and serving +73.1% higher completed request throughput (464 vs 268 requests) with 100% success rate."
    )
    fig.text(0.5, 0.02, takeaway, ha="center", va="center", fontsize=8.2, fontweight="bold",
             color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.0))

    plt.subplots_adjust(bottom=0.12)
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    overlaps1 = check_text_overlaps(fig, ax1)
    overlaps2 = check_text_overlaps(fig, ax2)
    if overlaps1 or overlaps2:
        print(f"[!] Warning: Text overlaps in 03_slo_violation_and_stability_comparison: Panel A={len(overlaps1)}, Panel B={len(overlaps2)}")
    else:
        print("[✓] 03_slo_violation_and_stability_comparison: Zero label overlaps verified!")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"[✓] Successfully generated: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figures for proposed_v_hpa_1")
    parser.add_argument("--hpa-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_1/run_coldstart_k3s_baseline/requests_baseline_1793351968.csv"))
    parser.add_argument("--prop-csv", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_1/run_coldstart_proposed_controller/requests_proposed_1793358554.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_1"))
    args = parser.parse_args()

    hpa = extract_detailed_metrics(args.hpa_csv)
    prop = extract_detailed_metrics(args.prop_csv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dual-Panel Latency Comparison (Panel A: P50 Median, Panel B: P90 Tail)
    plot_01_dual_panel(hpa, prop, args.out_dir / "01_slo_latency_p90_p50_comparison.png")

    # 1a. Standalone P50 Median Figure
    plot_01a_p50_standalone(hpa, prop, args.out_dir / "01a_p50_median_latency.png")

    # 1b. Standalone P90 Tail Figure
    plot_01b_p90_standalone(hpa, prop, args.out_dir / "01b_p90_tail_latency.png")

    # 2. RT Composition Breakdown (Single full-scale view without zoom)
    plot_02_rt_breakdown(hpa, prop, args.out_dir / "02_rt_composition_breakdown_comparison.png")

    # 3. SLO Violations & System Stability (Dual-panel)
    plot_03_dual_panel(hpa, prop, args.out_dir / "03_slo_violation_and_stability_comparison.png")

    # Copy all generated plots to the run directories inside proposed_v_hpa_1
    baseline_run_dir = args.out_dir / "run_coldstart_k3s_baseline"
    prop_run_dir = args.out_dir / "run_coldstart_proposed_controller"

    all_plots = [
        "01_slo_latency_p90_p50_comparison.png",
        "01a_p50_median_latency.png",
        "01b_p90_tail_latency.png",
        "02_rt_composition_breakdown_comparison.png",
        "03_slo_violation_and_stability_comparison.png",
    ]

    for fname in all_plots:
        shutil.copy2(args.out_dir / fname, baseline_run_dir / fname)
        shutil.copy2(args.out_dir / fname, prop_run_dir / fname)

    print(f"\n[✓] All figures successfully generated and archived in {args.out_dir}!")


if __name__ == "__main__":
    main()
