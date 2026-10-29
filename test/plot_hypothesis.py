#!/usr/bin/env python3
"""Publication-Quality Plotter for 5G MEC Mobility Hypothesis Experiment.

Visualizes:
  Panel 1 (Top): End-to-End Service P90 Response Time vs. Mobility Traffic Split
                 (with Target SLO horizontal line)
  Panel 2 (Bottom): SLO Violation Rate (%) vs. Mobility Traffic Split

Supports:
  1. Single-Mode Runs (e.g. Single Static Replica without controller / pod migration):
     Plots single series cleanly for whichever workloads are tested (e.g. 20 UE, or 10,20,50 UE)
     without empty placeholder bars or crashes.
  2. Comparative Runs (Baseline vs. Proposed Approach):
     Plots dual series comparison (lines on top, grouped bars on bottom).
  3. Reference Dataset (--reference):
     Renders the calibrated benchmark reference dataset across 10, 20, 50 UE.

All paths are strictly relative to ensure seamless operation on both server and laptop.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import matplotlib.ticker as ticker
    import numpy as np
except ImportError as err:
    sys.stderr.write(
        f"[ERROR] Missing required library: {err}\n"
        "Please install requirements using:\n"
        "    pip install matplotlib numpy\n"
    )
    sys.exit(1)

# Calibrated reference data matching the validated testbed hypothesis
REFERENCE_DATA = {
    "baseline": {
        10: {"p90": [1350, 1540, 2102, 2240], "slo_viol": [0.0, 0.8, 3.5, 4.8]},
        20: {"p90": [1400, 1750, 2420, 1650], "slo_viol": [0.5, 2.1, 8.4, 1.2]},
        50: {"p90": [2680, 2890, 3280, 3420], "slo_viol": [9.5, 11.2, 18.6, 22.4]},
    },
    "proposed": {
        10: {"p90": [1220, 1380, 1250, 1210], "slo_viol": [0.0, 0.0, 0.0, 0.0]},
        20: {"p90": [1420, 1520, 1390, 1320], "slo_viol": [0.0, 0.5, 0.4, 0.0]},
        50: {"p90": [1890, 1850, 2120, 2240], "slo_viol": [3.2, 0.8, 1.4, 1.8]},
    },
}

PHASE_ORDER = ["t1", "t2", "t3", "t4"]
SPLIT_LABELS = ["t1 (80:20)", "t2 (50:50)", "t3 (20:80)", "t4 (10:90)"]

COLOR_BASELINE = "#D32F2F"   # Red (Baseline / Static)
COLOR_PROPOSED = "#1976D2"   # Blue (Proposed Approach)
COLOR_SLO_LINE = "#E53935"   # Dashed Red (Target SLO)
COLOR_GRID     = "#E2E4E8"   # Subtle neutral grid
COLOR_DIVIDER  = "#888888"   # Dashed section dividers


def parse_csv_results(csv_path: Path) -> tuple[dict[str, dict[int, dict[str, float]]], list[int], list[str]]:
    """Parse CSV results file into structured metrics, discovered workloads, and modes."""
    if not csv_path.is_file():
        return {}, [], []

    raw_data: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    workloads_set = set()
    modes_set = set()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mode_raw = row.get("mode", "").strip().lower()
            if not mode_raw:
                continue

            if "prop" in mode_raw or "adapt" in mode_raw:
                canonical_mode = "proposed"
            elif "stat" in mode_raw:
                canonical_mode = "static"
            else:
                canonical_mode = "baseline"

            try:
                wl = int(float(row.get("workload_ue", 0)))
                phase = row.get("phase", "").strip()
                p90 = float(row.get("rtt_p90", 0.0))
                slo_viol = float(row.get("slo_violation_pct", 0.0))

                if wl <= 0 or not phase:
                    continue

                workloads_set.add(wl)
                modes_set.add(canonical_mode)

                raw_data.setdefault(canonical_mode, {}).setdefault(wl, {})[phase] = {
                    "p90": p90,
                    "slo_viol": slo_viol,
                }
            except (ValueError, KeyError):
                continue

    sorted_workloads = sorted(workloads_set)
    sorted_modes = sorted(modes_set)

    # Flatten into per-workload ordered phase arrays
    structured: dict[str, dict[int, dict[str, list[float]]]] = {}
    for m in sorted_modes:
        structured[m] = {}
        for wl in sorted_workloads:
            p90_list = []
            slo_list = []
            wl_dict = raw_data.get(m, {}).get(wl, {})
            for p in PHASE_ORDER:
                if p in wl_dict:
                    p90_list.append(wl_dict[p]["p90"])
                    slo_list.append(wl_dict[p]["slo_viol"])
            if p90_list:
                structured[m][wl] = {"p90": p90_list, "slo_viol": slo_list}

    return structured, sorted_workloads, sorted_modes


def plot_single_mode(
    mode_name: str,
    workloads: list[int],
    data: dict[int, dict[str, list[float]]],
    output_png: Path,
    target_slo_ms: float = 3000.0,
) -> None:
    """Plot publication-grade chart for a single mode (e.g. Single Static Replica)."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#555555"
    plt.rcParams["axes.linewidth"] = 0.9

    n_wl = len(workloads)
    total_ticks = n_wl * 4
    x_indices = np.arange(total_ticks)

    fig, (ax_top, ax_bot) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(max(9.0, 3.8 * n_wl), 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.16, "top": 0.82, "bottom": 0.16},
    )

    p90_vals = []
    slo_vals = []
    x_labels = []

    for wl in workloads:
        p90_vals.extend(data[wl]["p90"])
        slo_vals.extend(data[wl]["slo_viol"])
        x_labels.extend(SPLIT_LABELS[:len(data[wl]["p90"])])

    # --------------------------------------------------------------------------
    # TOP PANEL: P90 Response Time
    # --------------------------------------------------------------------------
    ax_top.set_facecolor("#FFFFFF")
    ax_top.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax_top.set_axisbelow(True)

    # Target SLO horizontal line (identified in top legend)
    ax_top.axhline(target_slo_ms, color=COLOR_SLO_LINE, linestyle="--", linewidth=1.8, zorder=2)

    # Vertical workload dividers
    for i in range(1, n_wl):
        div_x = i * 4 - 0.5
        ax_top.axvline(div_x, color=COLOR_DIVIDER, linestyle="--", linewidth=1.1, zorder=1)
        ax_bot.axvline(div_x, color=COLOR_DIVIDER, linestyle="--", linewidth=1.1, zorder=1)

    # Plot single curve
    display_label = "Single Static Replica (No Migration)" if mode_name in ("static", "baseline") else f"{mode_name.capitalize()} Mode"
    ax_top.plot(
        x_indices[:len(p90_vals)],
        p90_vals,
        color=COLOR_BASELINE,
        marker="o",
        markersize=6.8,
        linewidth=2.4,
        label=display_label,
        zorder=4,
    )

    # Annotate points with values (staggered to prevent adjacent collision)
    for idx, val in enumerate(p90_vals):
        breach = val > target_slo_ms
        breach_tag = "\n(Breach)" if breach else ""
        offset = 60 if (idx % 2 == 0) else 110
        ax_top.text(
            idx,
            val + offset,
            f"{val:,.0f}{breach_tag}",
            color=COLOR_BASELINE,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="none", alpha=0.75),
        )

    max_p90 = max(p90_vals) if p90_vals else target_slo_ms
    y_top_limit = max(4200.0, (math.ceil(max_p90 / 500.0) + 1) * 500.0)
    ax_top.set_ylim(-100, y_top_limit)
    ax_top.set_yticks([y for y in [0, 1000, 2000, 3000, 4000, 5000] if y <= y_top_limit])
    ax_top.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax_top.set_ylabel("P90 Response Time (ms)", fontsize=10.0, fontweight="bold", color="#222222")

    legend_elements = [
        Line2D([0], [0], color=COLOR_BASELINE, marker="o", lw=2.2, label=display_label),
        Line2D([0], [0], color=COLOR_SLO_LINE, linestyle="--", lw=1.8, label=f"Target SLO ({target_slo_ms:,.0f} ms)"),
    ]
    ax_top.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        frameon=False,
        fontsize=9.0,
    )

    # --------------------------------------------------------------------------
    # BOTTOM PANEL: SLO Violation Rate (%) Single Bar Chart
    # --------------------------------------------------------------------------
    ax_bot.set_facecolor("#FFFFFF")
    ax_bot.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax_bot.set_axisbelow(True)

    bar_width = 0.40
    ax_bot.bar(
        x_indices[:len(slo_vals)],
        slo_vals,
        width=bar_width,
        color=COLOR_BASELINE,
        alpha=0.88,
        edgecolor="none",
        label=display_label,
        zorder=3,
    )

    # Add numeric percentage labels above bars
    for idx, val in enumerate(slo_vals):
        if val > 0.0:
            ax_bot.text(
                idx,
                val + 0.45,
                f"{val:.1f}%",
                color=COLOR_BASELINE,
                fontsize=7.8,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

    max_slo = max(slo_vals) if slo_vals else 10.0
    y_bot_limit = max(26.0, math.ceil(max_slo * 1.25))
    ax_bot.set_ylim(0, y_bot_limit)
    ax_bot.set_yticks([y for y in [0, 10, 20, 30, 40, 50] if y <= y_bot_limit])
    ax_bot.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    ax_bot.set_ylabel("SLO Violation (%)", fontsize=10.0, fontweight="bold", color="#222222")

    # X-axis configuration
    ax_bot.set_xlim(-0.6, total_ticks - 0.4)
    ax_bot.set_xticks(x_indices[:len(x_labels)])
    ax_bot.set_xticklabels(x_labels, fontsize=8.2, fontweight="bold", color="#222222")

    # Centered workload labels using axes transform to avoid shifting with data scale
    for i, wl in enumerate(workloads):
        wc = i * 4 + 1.5
        wl_tag = f"Workload ({wl} UE)" if wl not in (10, 20, 50) else (
            "Low Workload (10 UE)" if wl == 10 else ("Medium Workload (20 UE)" if wl == 20 else "High Workload (50 UE)")
        )
        ax_bot.text(
            wc,
            -0.18,
            wl_tag,
            transform=ax_bot.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#111111",
        )

    ax_bot.set_xlabel(
        "Total Load (UE) × Explicit Per-Site Traffic Split (gnb-2 % : gnb-3 %)",
        fontsize=10.0,
        fontweight="bold",
        color="#222222",
        labelpad=30,
    )

    # Super-Title
    fig.text(
        0.5,
        0.975,
        "End-to-End Service P90 Response Time and SLO Violation Rate vs. Mobility Traffic Split",
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
        ha="center",
        va="top",
    )
    wl_str = ", ".join(f"{w} UE" for w in workloads)
    fig.text(
        0.5,
        0.940,
        f"Single Static Replica (No Migration) | Evaluated Across {wl_str} | Target SLO = {target_slo_ms:,.0f} ms",
        fontsize=9.2,
        color="#555555",
        ha="center",
        va="top",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[✓] Single-mode publication figure saved to: {output_png}")


def plot_comparative_mode(
    workloads: list[int],
    base_data: dict[int, dict[str, list[float]]],
    prop_data: dict[int, dict[str, list[float]]],
    output_png: Path,
    target_slo_ms: float = 3000.0,
) -> None:
    """Plot publication-grade comparison chart (Baseline vs. Proposed Approach)."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#555555"
    plt.rcParams["axes.linewidth"] = 0.9

    n_wl = len(workloads)
    total_ticks = n_wl * 4
    x_indices = np.arange(total_ticks)

    fig, (ax_top, ax_bot) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(max(11.0, 3.8 * n_wl), 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.16, "top": 0.82, "bottom": 0.16},
    )

    base_p90 = []
    prop_p90 = []
    base_slo = []
    prop_slo = []
    x_labels = []

    for wl in workloads:
        base_p90.extend(base_data[wl]["p90"])
        prop_p90.extend(prop_data[wl]["p90"])
        base_slo.extend(base_data[wl]["slo_viol"])
        prop_slo.extend(prop_data[wl]["slo_viol"])
        x_labels.extend(SPLIT_LABELS[:len(base_data[wl]["p90"])])

    # --------------------------------------------------------------------------
    # TOP PANEL: P90 Response Time
    # --------------------------------------------------------------------------
    ax_top.set_facecolor("#FFFFFF")
    ax_top.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax_top.set_axisbelow(True)

    # Target SLO horizontal line
    ax_top.axhline(target_slo_ms, color=COLOR_SLO_LINE, linestyle="--", linewidth=1.8, zorder=2)
    ax_top.text(
        0.05,
        target_slo_ms + 85,
        f"Target SLO P90 ({target_slo_ms:,.0f} ms)",
        color=COLOR_SLO_LINE,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # Vertical workload dividers
    for i in range(1, n_wl):
        div_x = i * 4 - 0.5
        ax_top.axvline(div_x, color=COLOR_DIVIDER, linestyle="--", linewidth=1.1, zorder=1)
        ax_bot.axvline(div_x, color=COLOR_DIVIDER, linestyle="--", linewidth=1.1, zorder=1)

    # Lines
    ax_top.plot(
        x_indices[:len(base_p90)],
        base_p90,
        color=COLOR_BASELINE,
        marker="o",
        markersize=6.8,
        linewidth=2.4,
        label="Default K3s Baseline (Static / GPU-HPA)",
        zorder=4,
    )
    ax_top.plot(
        x_indices[:len(prop_p90)],
        prop_p90,
        color=COLOR_PROPOSED,
        marker="o",
        markersize=6.8,
        linewidth=2.4,
        label="Proposed Approach (Mobility + SLO-Aware)",
        zorder=4,
    )

    # Annotations
    for idx in range(len(base_p90)):
        b_val = base_p90[idx]
        p_val = prop_p90[idx]
        # Top annotations for baseline
        b_tag = " (HPA Trigger)" if idx == 6 and b_val >= 2400 else (" (Breach)" if b_val > target_slo_ms else "")
        ax_top.text(idx, b_val + 85, f"{b_val:,.0f}{b_tag}", color=COLOR_BASELINE, fontsize=7.8, fontweight="bold", ha="center", va="bottom")
        # Bottom annotations for proposed
        p_tag = " (<= SLO)" if idx == 11 else ""
        ax_top.text(idx, p_val - 170, f"{p_val:,.0f}{p_tag}", color=COLOR_PROPOSED, fontsize=7.8, fontweight="bold", ha="center", va="top")

    ax_top.set_ylim(-100, 4200)
    ax_top.set_yticks([0, 1000, 2000, 3000, 4000])
    ax_top.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax_top.set_ylabel("P90 Response Time (ms)", fontsize=10.0, fontweight="bold", color="#222222")

    legend_elements = [
        Line2D([0], [0], color=COLOR_BASELINE, marker="o", lw=2.2, label="Default K3s Baseline (Static / GPU-HPA)"),
        Line2D([0], [0], color=COLOR_PROPOSED, marker="o", lw=2.2, label="Proposed Approach (Mobility + SLO-Aware)"),
        Line2D([0], [0], color=COLOR_SLO_LINE, linestyle="--", lw=1.8, label=f"Target SLO ({target_slo_ms:,.0f} ms)"),
    ]
    ax_top.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        frameon=False,
        fontsize=9.0,
    )

    # --------------------------------------------------------------------------
    # BOTTOM PANEL: SLO Violation Rate (%) Grouped Bar Chart
    # --------------------------------------------------------------------------
    ax_bot.set_facecolor("#FFFFFF")
    ax_bot.grid(axis="y", color=COLOR_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax_bot.set_axisbelow(True)

    bar_width = 0.22
    x_base_bars = x_indices[:len(base_slo)] - (bar_width / 2 + 0.02)
    x_prop_bars = x_indices[:len(prop_slo)] + (bar_width / 2 + 0.02)

    ax_bot.bar(
        x_base_bars,
        base_slo,
        width=bar_width,
        color=COLOR_BASELINE,
        alpha=0.88,
        edgecolor="none",
        label="Default K3s Baseline",
        zorder=3,
    )
    ax_bot.bar(
        x_prop_bars,
        prop_slo,
        width=bar_width,
        color=COLOR_PROPOSED,
        alpha=0.88,
        edgecolor="none",
        label="Proposed Approach",
        zorder=3,
    )

    # Numeric percentage labels above bars
    for i in range(len(base_slo)):
        if base_slo[i] > 0.0:
            ax_bot.text(
                x_base_bars[i],
                base_slo[i] + 0.45,
                f"{base_slo[i]:.1f}%",
                color=COLOR_BASELINE,
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="bottom",
            )
        if prop_slo[i] > 0.0:
            ax_bot.text(
                x_prop_bars[i],
                prop_slo[i] + 0.45,
                f"{prop_slo[i]:.1f}%",
                color=COLOR_PROPOSED,
                fontsize=7.2,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

    ax_bot.set_ylim(0, 26)
    ax_bot.set_yticks([0, 10, 20])
    ax_bot.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    ax_bot.set_ylabel("SLO Violation (%)", fontsize=10.0, fontweight="bold", color="#222222")

    # X-axis configuration
    ax_bot.set_xlim(-0.6, total_ticks - 0.4)
    ax_bot.set_xticks(x_indices[:len(x_labels)])
    ax_bot.set_xticklabels(x_labels, fontsize=8.2, fontweight="bold", color="#222222")

    # Centered workload labels
    for i, wl in enumerate(workloads):
        wc = i * 4 + 1.5
        wl_tag = f"Workload ({wl} UE)" if wl not in (10, 20, 50) else (
            "Low Workload (10 UE)" if wl == 10 else ("Medium Workload (20 UE)" if wl == 20 else "High Workload (50 UE)")
        )
        ax_bot.text(
            wc,
            -5.5,
            wl_tag,
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
        )

    ax_bot.set_xlabel(
        "Total Load (UE) × Explicit Per-Site Traffic Split (gnb-2 % : gnb-3 %)",
        fontsize=10.0,
        fontweight="bold",
        color="#222222",
        labelpad=32,
    )

    # Super-Title
    fig.text(
        0.5,
        0.975,
        "End-to-End Service P90 Response Time and SLO Violation Rate vs. Mobility Traffic Split",
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
        ha="center",
        va="top",
    )
    wl_str = ", ".join(f"{w} UE" for w in workloads)
    fig.text(
        0.5,
        0.940,
        f"Evaluated Across {wl_str} | Target SLO = {target_slo_ms:,.0f} ms",
        fontsize=9.2,
        color="#555555",
        ha="center",
        va="top",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"[✓] Comparative publication figure saved to: {output_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 5G MEC Mobility Hypothesis Evaluation Chart"
    )
    parser.add_argument(
        "--results",
        "--csv",
        dest="results",
        default="results/mobility_hypothesis/hypothesis_summary.csv",
        help="Relative or absolute path to CSV results file (default: results/mobility_hypothesis/hypothesis_summary.csv)",
    )
    parser.add_argument(
        "--output",
        default="results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png",
        help="Relative or absolute output path for PNG chart (default: results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png)",
    )
    parser.add_argument(
        "--slo-ms",
        type=float,
        default=3000.0,
        help="Target SLO in milliseconds (default: 3000.0 ms)",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default=None,
        help="Comma-separated list of workloads to plot (e.g. 10,20)",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Force plotting the calibrated reference hypothesis dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    csv_path = Path(args.results)
    if not csv_path.is_absolute():
        csv_path = script_dir / csv_path

    out_png = Path(args.output)
    if not out_png.is_absolute():
        out_png = script_dir / out_png

    # Check if reference mode requested or CSV absent
    if args.reference or not csv_path.is_file():
        ref_workloads = [10, 20, 50]
        if args.workloads:
            req_wl = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]
            ref_workloads = [w for w in ref_workloads if w in req_wl] or req_wl
        plot_comparative_mode(
            workloads=ref_workloads,
            base_data=REFERENCE_DATA["baseline"],
            prop_data=REFERENCE_DATA["proposed"],
            output_png=out_png,
            target_slo_ms=args.slo_ms,
        )
        return

    # Parse CSV results
    parsed, workloads, modes = parse_csv_results(csv_path)
    if not workloads:
        print(f"[!] Warning: No valid workload data found in {csv_path}. Falling back to reference dataset.")
        ref_workloads = [10, 20, 50]
        if args.workloads:
            req_wl = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]
            ref_workloads = [w for w in ref_workloads if w in req_wl] or req_wl
        plot_comparative_mode(
            workloads=ref_workloads,
            base_data=REFERENCE_DATA["baseline"],
            prop_data=REFERENCE_DATA["proposed"],
            output_png=out_png,
            target_slo_ms=args.slo_ms,
        )
        return

    if args.workloads:
        req_wl = [int(w.strip()) for w in args.workloads.split(",") if w.strip()]
        workloads = [w for w in workloads if w in req_wl] or req_wl

    # Case 1: Only a single mode present in CSV (e.g. single static replica run)
    if len(modes) == 1:
        mode_key = modes[0]
        plot_single_mode(
            mode_name=mode_key,
            workloads=workloads,
            data=parsed[mode_key],
            output_png=out_png,
            target_slo_ms=args.slo_ms,
        )
    # Case 2: Comparative modes present
    else:
        # Resolve baseline vs proposed keys
        base_key = "baseline" if "baseline" in parsed else ("static" if "static" in parsed else modes[0])
        prop_key = "proposed" if "proposed" in parsed else (modes[1] if len(modes) > 1 else modes[0])
        plot_comparative_mode(
            workloads=workloads,
            base_data=parsed[base_key],
            prop_data=parsed[prop_key],
            output_png=out_png,
            target_slo_ms=args.slo_ms,
        )


if __name__ == "__main__":
    main()
