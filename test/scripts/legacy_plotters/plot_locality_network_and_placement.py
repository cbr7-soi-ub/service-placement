#!/usr/bin/env python3
"""
Publication-Quality Visualizer for 5G MEC Envoy Locality:
  1. 15_network_latency_continuous_phase.png : Continuous 16-phase cell-site & backhaul response timeline.
  2. 16_pod_placement_by_tier_and_phase.png  : Stacked bar chart of pod placement by node across all tiers & phases.
"""

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("plot-locality")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13.0,
})


def load_phase_times(csv_path: Path) -> dict[tuple[int, str, str], tuple[float, float]]:
    """Extract start and end timestamps per (ue, phase, split) from request CSV."""
    times = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("is_warmup", "").lower() in ("true", "1"):
                continue
            k = (int(r["workload_ue"]), r["phase"].lower(), r["split_str"])
            t = float(r["start_time"])
            if k not in times:
                times[k] = [t, t]
            else:
                times[k][0] = min(times[k][0], t)
                times[k][1] = max(times[k][1], t)
    return {k: (v[0], v[1]) for k, v in times.items()}


def load_telemetry(telem_path: Path) -> list[dict[str, Any]]:
    """Load JSONL telemetry records."""
    records = []
    if not telem_path.exists():
        logger.warning("Telemetry file not found: %s", telem_path)
        return records
    with open(telem_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def get_pod_distribution_per_phase(
    phase_times: dict[tuple[int, str, str], tuple[float, float]],
    telems: list[dict[str, Any]],
) -> dict[tuple[int, str, str], dict[str, float]]:
    """Determine pod counts per node for each phase."""
    result = {}
    for k, (t_start, t_end) in sorted(phase_times.items()):
        in_phase = [rec for rec in telems if t_start <= rec.get("timestamp", 0) <= t_end]
        if not in_phase and telems:
            mid = (t_start + t_end) / 2.0
            in_phase = [min(telems, key=lambda r: abs(r.get("timestamp", 0) - mid))]

        counts = Counter()
        for rec in in_phase:
            for node in rec.get("actual_pod_nodes", []):
                counts[node] += 1

        n_samples = max(1, len(in_phase))
        result[k] = {node: count / n_samples for node, count in counts.items()}
    return result


def plot_15_network_latency_continuous(base_json: Path, prop_json: Path, out_file: Path) -> None:
    """Figure 15: Continuous timeline comparing gNB-2 vs gNB-3 latency & backhaul behavior."""
    with open(base_json, "r", encoding="utf-8") as f:
        b_data = json.load(f).get("phases", [])
    with open(prop_json, "r", encoding="utf-8") as f:
        p_data = json.load(f).get("phases", [])

    n_phases = min(len(b_data), len(p_data))
    if n_phases == 0:
        logger.error("No phases found for Figure 15")
        return

    x = np.arange(n_phases)
    base_split_labels = ["T1\n(80:20)", "T2\n(50:50)", "T3\n(20:80)", "T4\n(10:90)"]
    phase_labels = [base_split_labels[i % 4] for i in range(n_phases)]

    tiers = sorted(list(set(int(p["workload_ue"]) for p in b_data if p.get("workload_ue"))))
    if not tiers:
        tiers = [7, 14, 21, 28]

    bg_tier_colors = ["#f8fafc", "#eff6ff", "#fef2f2", "#fff7ed"]
    tier_colors = ["#475569", "#1e40af", "#991b1b", "#c2410c"]
    tier_borders = ["#94a3b8", "#3b82f6", "#ef4444", "#f97316"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(17.0, 1.25 * n_phases), 11.0), sharex=True, dpi=300)
    fig.patch.set_facecolor("#ffffff")

    for ax in (ax1, ax2):
        for k in range(len(tiers)):
            bg = bg_tier_colors[k % len(bg_tier_colors)]
            ax.axvspan(k * 4 - 0.5, (k + 1) * 4 - 0.5, color=bg, alpha=0.65, zorder=0)
            if k > 0:
                ax.axvline(k * 4 - 0.5, color="#94a3b8", linestyle="--", linewidth=1.5, zorder=2)

    # Panel 1: gNB-2 Cell Site UEs (TTFT P50: Baseline vs Proposed)
    b_g2_ttft = [p.get("gnb2_ttft_p50_ms", 0) for p in b_data[:n_phases]]
    p_g2_ttft = [p.get("gnb2_ttft_p50_ms", 0) for p in p_data[:n_phases]]

    ax1.plot(x, b_g2_ttft, marker="s", markersize=8.0, color="#ea580c", linewidth=2.4,
             label="Baseline: UEs at gNB-2 (Subject to core-5g backhaul & queuing)", zorder=5)
    ax1.plot(x, p_g2_ttft, marker="o", markersize=8.0, color="#2563eb", linewidth=2.4,
             label="Proposed: UEs at gNB-2 (Served by local edge GPU on gNB-2)", zorder=6)

    ax1.axhline(500, color="#059669", linestyle=":", linewidth=1.5, label="Interactive Perception Target (500 ms)", zorder=3)
    ax1.axhline(1000, color="#dc2626", linestyle="--", linewidth=1.6, label="Target TTFT SLO Threshold (1,000 ms)", zorder=4)

    max_p1 = max(b_g2_ttft + p_g2_ttft) if (b_g2_ttft + p_g2_ttft) else 4000.0
    for i in range(n_phases):
        if b_g2_ttft[i] == 0:
            ax1.scatter([x[i]], [0.0], marker="X", s=90, color="#dc2626", zorder=7)
            ax1.annotate("×Outage", (x[i], 0.0), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.0, fontweight="bold", color="#dc2626")
        else:
            ax1.annotate(f"{b_g2_ttft[i]:.0f}", (x[i], b_g2_ttft[i]), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.5, fontweight="bold", color="#9a3412")

        if p_g2_ttft[i] == 0:
            ax1.scatter([x[i]], [0.0], marker="X", s=90, color="#dc2626", zorder=7)
            ax1.annotate("×Outage", (x[i], 0.0), textcoords="offset points", xytext=(0, -17 if b_g2_ttft[i] == 0 else 9),
                         ha="center", fontsize=7.0, fontweight="bold", color="#dc2626")
        else:
            y_off = -17 if p_g2_ttft[i] < (max_p1 * 0.85) else 10
            ax1.annotate(f"{p_g2_ttft[i]:.0f}", (x[i], p_g2_ttft[i]), textcoords="offset points", xytext=(0, y_off),
                         ha="center", fontsize=7.5, fontweight="bold", color="#1e3a8a")
    ax1.set_ylabel("gNB-2 TTFT P50 (ms)", fontweight="bold")
    ax1.set_title("[Panel A: Cell Site 1 (gNodeB-2) Interactive TTFT Progression (GPU Queue Wait W_q + Edge Network)]",
                  fontweight="bold", fontsize=11.5)
    ax1.set_ylim(0, max(5200.0, max_p1 * 1.15))
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: gNB-3 Cell Site UEs (TTFT P50: Baseline vs Proposed)
    b_g3_ttft = [p.get("gnb3_ttft_p50_ms", 0) for p in b_data[:n_phases]]
    p_g3_ttft = [p.get("gnb3_ttft_p50_ms", 0) for p in p_data[:n_phases]]

    ax2.plot(x, b_g3_ttft, marker="s", markersize=8.0, color="#ea580c", linewidth=2.4,
             label="Baseline: UEs at gNB-3 (No local pod; 100% remote core queue)", zorder=5)
    ax2.plot(x, p_g3_ttft, marker="^", markersize=8.0, color="#7c3aed", linewidth=2.4,
             label="Proposed: UEs at gNB-3 (Dynamic spatial placement on gNB-3)", zorder=6)

    ax2.axhline(500, color="#059669", linestyle=":", linewidth=1.5, label="Interactive Perception Target (500 ms)", zorder=3)
    ax2.axhline(1000, color="#dc2626", linestyle="--", linewidth=1.6, label="Target TTFT SLO Threshold (1,000 ms)", zorder=4)

    max_p2 = max(b_g3_ttft + p_g3_ttft) if (b_g3_ttft + p_g3_ttft) else 4000.0
    for i in range(n_phases):
        if b_g3_ttft[i] == 0:
            ax2.scatter([x[i]], [0.0], marker="X", s=90, color="#dc2626", zorder=7)
            ax2.annotate("×Outage", (x[i], 0.0), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.0, fontweight="bold", color="#dc2626")
        else:
            ax2.annotate(f"{b_g3_ttft[i]:.0f}", (x[i], b_g3_ttft[i]), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.5, fontweight="bold", color="#9a3412")

        if p_g3_ttft[i] == 0:
            ax2.scatter([x[i]], [0.0], marker="X", s=90, color="#dc2626", zorder=7)
            ax2.annotate("×Outage", (x[i], 0.0), textcoords="offset points", xytext=(0, -17 if b_g3_ttft[i] == 0 else 9),
                         ha="center", fontsize=7.0, fontweight="bold", color="#dc2626")
        else:
            y_off = -17 if p_g3_ttft[i] < (max_p2 * 0.85) else 10
            ax2.annotate(f"{p_g3_ttft[i]:.0f}", (x[i], p_g3_ttft[i]), textcoords="offset points", xytext=(0, y_off),
                         ha="center", fontsize=7.5, fontweight="bold", color="#6d28d9")
    ax2.set_ylabel("gNB-3 TTFT P50 (ms)", fontweight="bold")
    ax2.set_title("[Panel B: Cell Site 2 (gNodeB-3) Interactive TTFT Progression (GPU Queue Wait W_q + Edge Network)]",
                  fontweight="bold", fontsize=11.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontweight="bold")
    ax2.set_ylim(0, max(5200.0, max_p2 * 1.15))
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.5)

    # Tier banners
    y1_banner = max(4800.0, max_p1 * 1.08)
    y2_banner = max(4800.0, max_p2 * 1.08)
    for ax, y_pos in [(ax1, y1_banner), (ax2, y2_banner)]:
        for k, tier in enumerate(tiers):
            c_idx = k % len(tier_colors)
            ax.text(k * 4 + 1.5, y_pos, f"Tier {k+1}: {tier} UEs", ha="center", va="center", fontsize=9.0, fontweight="bold", color=tier_colors[c_idx],
                    bbox=dict(facecolor=bg_tier_colors[c_idx], edgecolor=tier_borders[c_idx], boxstyle="round,pad=0.25", alpha=0.9))

    fig.suptitle("Figure 15: Cell-Site Interactive TTFT Progression (GPU Queuing Delay W_q + Edge Network Transport)",
                 fontsize=12.5, fontweight="bold", y=0.98, color="#0f172a")
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info("[✓] Saved Figure 15: %s", out_file)


def plot_16_pod_placement_stacked_bars(
    base_dist: dict[tuple[int, str, str], dict[str, float]],
    prop_dist: dict[tuple[int, str, str], dict[str, float]],
    out_file: Path,
) -> None:
    """Figure 16: Stacked bar chart showing where pods were deployed by node across tiers & phases."""
    all_keys = sorted(list(base_dist.keys() | prop_dist.keys()))
    if not all_keys:
        logger.error("No phase data for pod placement chart")
        return

    n_phases = len(all_keys)
    x = np.arange(n_phases)

    base_split_labels = ["T1\n(80:20)", "T2\n(50:50)", "T3\n(20:80)", "T4\n(10:90)"]
    phase_labels = [base_split_labels[i % 4] for i in range(n_phases)]

    tiers = sorted(list(set(k[0] for k in all_keys)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(17.0, 1.25 * n_phases), 10.5), sharex=True, dpi=300)
    fig.patch.set_facecolor("#ffffff")

    bg_tier_colors = ["#f8fafc", "#eff6ff", "#fef2f2", "#fff7ed"]
    tier_colors = ["#475569", "#1e40af", "#991b1b", "#c2410c"]
    tier_borders = ["#94a3b8", "#3b82f6", "#ef4444", "#f97316"]

    for ax in (ax1, ax2):
        for k in range(len(tiers)):
            bg = bg_tier_colors[k % len(bg_tier_colors)]
            ax.axvspan(k * 4 - 0.5, (k + 1) * 4 - 0.5, color=bg, alpha=0.65, zorder=0)
            if k > 0:
                ax.axvline(k * 4 - 0.5, color="#94a3b8", linestyle="--", linewidth=1.5, zorder=2)

    # Node palette
    node_palette = {
        "core-5g": ("#94a3b8", "#475569", "core-5g (Central Master Node)"),
        "gnb-2":   ("#60a5fa", "#1d4ed8", "gnb-2 (Edge Site 1 Cell Tower)"),
        "gnb-3":   ("#c084fc", "#7e22ce", "gnb-3 (Edge Site 2 Cell Tower)"),
    }

    nodes = ["core-5g", "gnb-2", "gnb-3"]

    # Panel 1: Baseline Pod Placement (K3s Default HPA)
    w = 0.55
    b_bottom = np.zeros(n_phases)
    for node in nodes:
        fc, ec, label = node_palette[node]
        vals = np.array([round(base_dist.get(k, {}).get(node, 0.0), 1) for k in all_keys])
        ax1.bar(x, vals, bottom=b_bottom, width=w, color=fc, edgecolor=ec, linewidth=1.2, label=label, zorder=4)
        for i in range(n_phases):
            if vals[i] > 0.3:
                ax1.text(x[i], b_bottom[i] + vals[i] / 2.0, f"{vals[i]:.0f}", ha="center", va="center",
                         fontsize=8.5, fontweight="bold", color="#ffffff")
        b_bottom += vals

    for i in range(n_phases):
        ax1.text(x[i], b_bottom[i] + 0.12, f"Total: {b_bottom[i]:.0f}", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#1e293b")

    ax1.set_ylabel("Active Pod Replicas", fontweight="bold")
    ax1.set_title("[Panel A: Baseline Placement (Kubernetes GPU HPA)]",
                  fontweight="bold", fontsize=11.5)
    ax1.set_ylim(0, 4.2)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Proposed Controller Pod Placement
    p_bottom = np.zeros(n_phases)
    for node in nodes:
        fc, ec, label = node_palette[node]
        vals = np.array([round(prop_dist.get(k, {}).get(node, 0.0), 1) for k in all_keys])
        ax2.bar(x, vals, bottom=p_bottom, width=w, color=fc, edgecolor=ec, linewidth=1.2, label=label, zorder=4)
        for i in range(n_phases):
            if vals[i] > 0.3:
                ax2.text(x[i], p_bottom[i] + vals[i] / 2.0, f"{vals[i]:.0f}", ha="center", va="center",
                         fontsize=8.5, fontweight="bold", color="#ffffff")
        p_bottom += vals

    for i in range(n_phases):
        ax2.text(x[i], p_bottom[i] + 0.12, f"Total: {p_bottom[i]:.0f}", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#1e293b")

    ax2.set_ylabel("Active Pod Replicas", fontweight="bold")
    ax2.set_title("[Panel B: Proposed 5G Placement Controller - Dynamic Scaling & Spatial Edge Placement]",
                  fontweight="bold", fontsize=11.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(phase_labels, fontweight="bold")
    ax2.set_ylim(0, 4.2)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Tier banners
    for ax in (ax1, ax2):
        for k, tier in enumerate(tiers):
            c_idx = k % len(tier_colors)
            ax.text(k * 4 + 1.5, 3.85, f"Tier {k+1}: {tier} UEs", ha="center", va="center", fontsize=9.0, fontweight="bold", color=tier_colors[c_idx],
                    bbox=dict(facecolor=bg_tier_colors[c_idx], edgecolor=tier_borders[c_idx], boxstyle="round,pad=0.25", alpha=0.9))

    fig.suptitle("Figure 16: Pod Placement & Scale Progression by Physical Node Across Mobility Phases",
                 fontsize=13.0, fontweight="bold", y=0.98, color="#0f172a")
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info("[✓] Saved Figure 16: %s", out_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Network Latency Timeline and Pod Placement Charts")
    parser.add_argument("--results-dir", type=Path, default=Path("/home/member/5g-placement-controller/test/results/unified_benchmark/envoy_local"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = args.results_dir / "run_baseline"
    prop_dir = args.results_dir / "run_proposed"

    base_json = base_dir / "unified_benchmark_summary.json"
    prop_json = prop_dir / "unified_benchmark_summary.json"

    # CSV candidates
    base_csvs = list(base_dir.glob("requests_baseline_*.csv"))
    prop_csvs = list(prop_dir.glob("requests_proposed_*.csv"))

    if not base_csvs or not prop_csvs:
        logger.error("Missing CSV files in %s", args.results_dir)
        return

    base_csv = max(base_csvs, key=lambda p: p.stat().st_mtime)
    prop_csv = max(prop_csvs, key=lambda p: p.stat().st_mtime)

    base_telem_f = base_dir / "telemetry_baseline.jsonl"
    prop_telem_f = prop_dir / "telemetry_proposed.jsonl"

    # Figure 15: Network Latency Timeline
    plot_15_network_latency_continuous(base_json, prop_json, out_dir / "15_network_latency_continuous_phase.png")

    # Figure 16: Pod Placement Stacked Bars
    base_times = load_phase_times(base_csv)
    prop_times = load_phase_times(prop_csv)
    base_telems = load_telemetry(base_telem_f)
    prop_telems = load_telemetry(prop_telem_f)

    base_dist = get_pod_distribution_per_phase(base_times, base_telems)
    prop_dist = get_pod_distribution_per_phase(prop_times, prop_telems)

    plot_16_pod_placement_stacked_bars(base_dist, prop_dist, out_dir / "16_pod_placement_by_tier_and_phase.png")
    logger.info("[✓] Generated Figures 15 and 16 successfully in %s", out_dir)


if __name__ == "__main__":
    main()

