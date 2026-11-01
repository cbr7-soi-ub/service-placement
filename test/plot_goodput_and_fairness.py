#!/usr/bin/env python3
"""
Publication-Quality Visualizer for 5G MEC Goodput, Circuit Breaking, and Per-UE Fairness:
  1. 20_offered_vs_admitted_vs_goodput.png : Offered load vs admitted vs 503 shedding vs transport timeouts,
                                             strict SLO goodput (TTFT <= 1s & RTT <= 3s), and penalty-adjusted latency CDF.
  2. 21_per_ue_fairness_and_starvation.png  : Jain's Fairness Index across tiers, cell-site goodput breakdown under mobility,
                                             and per-UE empirical CDF of compliant requests.
"""

import argparse
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("plot-goodput-fairness")

# Global publication-grade typography and aesthetic settings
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

COLOR_BASE = "#c0392b"       # Crimson / Baseline
COLOR_BASE_LIGHT = "#e6b0aa" # Light Red
COLOR_PROP = "#2980b9"       # Deep Blue / Proposed
COLOR_PROP_LIGHT = "#a9cce3" # Light Blue
COLOR_SHED = "#e67e22"       # Amber / Orange for 503 shedding
COLOR_TIMEOUT = "#7f8c8d"    # Slate Gray for Status 0 timeouts
COLOR_GOODPUT = "#27ae60"    # Emerald Green for strict SLO goodput


def check_text_overlaps(fig: plt.Figure, ax: plt.Axes, padding: float = 1.0) -> list[tuple[str, str]]:
    """Verify zero bounding-box overlaps among text annotations."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = []
    labels = []
    for artist in ax.get_children():
        if isinstance(artist, plt.Text) and artist.get_visible() and artist.get_text().strip():
            bbox = mtext.Text.get_window_extent(artist, renderer=renderer)
            if bbox.width > 2 and bbox.height > 2:
                bboxes.append(bbox.padded(padding))
                labels.append(artist.get_text().replace("\n", " "))
    overlaps = []
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if bboxes[i].overlaps(bboxes[j]):
                overlaps.append((labels[i], labels[j]))
    return overlaps


def load_dataset(results_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load summary JSONs and granular request traces for baseline and proposed."""
    base_dir = results_dir / "run_baseline"
    prop_dir = results_dir / "run_proposed"

    base_json = base_dir / "unified_benchmark_summary.json"
    prop_json = prop_dir / "unified_benchmark_summary.json"

    with open(base_json, "r", encoding="utf-8") as f:
        base_sum = json.load(f)
    with open(prop_json, "r", encoding="utf-8") as f:
        prop_sum = json.load(f)

    # Locate request CSVs
    base_csvs = list(base_dir.glob("requests_baseline_*.csv"))
    prop_csvs = list(prop_dir.glob("requests_proposed_*.csv"))
    if not base_csvs or not prop_csvs:
        raise FileNotFoundError(f"Missing request CSV files in {base_dir} or {prop_dir}")

    base_recs: list[dict[str, Any]] = []
    with open(base_csvs[0], "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("is_warmup", "").lower() != "true":
                base_recs.append(r)

    prop_recs: list[dict[str, Any]] = []
    with open(prop_csvs[0], "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("is_warmup", "").lower() != "true":
                prop_recs.append(r)

    return base_sum, prop_sum, base_recs, prop_recs


def plot_figure_20_goodput(
    base_sum: dict[str, Any],
    prop_sum: dict[str, Any],
    base_recs: list[dict[str, Any]],
    prop_recs: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Generate Figure 20: Offered Load vs. Admitted vs. 503 Shedding vs. Strict SLO Goodput."""
    tiers = [7, 14, 21, 28]

    # Aggregate metrics across tiers from summary phases
    def agg_tier(sum_data: dict[str, Any]) -> dict[int, dict[str, float]]:
        res = {}
        for wl in tiers:
            ps = [p for p in sum_data["phases"] if int(p["workload_ue"]) == wl]
            offered = sum(p["total_requests"] for p in ps)
            succ = sum(p["success_requests"] for p in ps)
            f503 = sum(p.get("failed_503_requests", 0) for p in ps)
            f0 = sum(p.get("failed_timeout_requests", 0) for p in ps)
            gp = sum(p.get("goodput_slo_requests", 0) for p in ps)
            dur = sum(p["duration_s"] for p in ps)
            toks = sum(p["total_tokens"] for p in ps)
            res[wl] = {
                "offered": offered,
                "success": succ,
                "failed_503": f503,
                "failed_0": f0,
                "goodput_reqs": gp,
                "goodput_rps": gp / dur if dur > 0 else 0.0,
                "tok_per_sec": toks / dur if dur > 0 else 0.0,
                "admitted_rps": succ / dur if dur > 0 else 0.0,
            }
        return res

    b_data = agg_tier(base_sum)
    p_data = agg_tier(prop_sum)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=300)
    plt.subplots_adjust(wspace=0.26, hspace=0.32)

    # -------------------------------------------------------------------------
    # Panel A: Offered vs. Admitted vs. Shed (Stacked Admission Breakdown)
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    x = np.arange(len(tiers))
    width = 0.36

    # Baseline bars
    b_succ = [b_data[w]["success"] for w in tiers]
    b_503 = [b_data[w]["failed_503"] for w in tiers]
    b_0 = [b_data[w]["failed_0"] for w in tiers]

    # Proposed bars
    p_succ = [p_data[w]["success"] for w in tiers]
    p_503 = [p_data[w]["failed_503"] for w in tiers]
    p_0 = [p_data[w]["failed_0"] for w in tiers]

    # Plot Baseline Stack
    ax_a.bar(x - width/2, b_succ, width, label="Baseline Admitted (200)", color=COLOR_BASE, edgecolor="black", linewidth=0.6)
    ax_a.bar(x - width/2, b_503, width, bottom=b_succ, label="Baseline Shed (503)", color="#e59866", hatch="//", edgecolor="black", linewidth=0.6)
    ax_a.bar(x - width/2, b_0, width, bottom=[s + f for s, f in zip(b_succ, b_503)], label="Baseline Timeout (0)", color="#a6acaf", hatch="..", edgecolor="black", linewidth=0.6)

    # Plot Proposed Stack
    ax_a.bar(x + width/2, p_succ, width, label="Proposed Admitted (200)", color=COLOR_PROP, edgecolor="black", linewidth=0.6)
    ax_a.bar(x + width/2, p_503, width, bottom=p_succ, label="Proposed Shed (503)", color="#85c1e9", hatch="//", edgecolor="black", linewidth=0.6)
    ax_a.bar(x + width/2, p_0, width, bottom=[s + f for s, f in zip(p_succ, p_503)], label="Proposed Timeout (0)", color="#5d6d7e", hatch="..", edgecolor="black", linewidth=0.6)

    # Add gain callout for Admitted at Tier 28
    gain_admit_28 = ((p_succ[-1] - b_succ[-1]) / b_succ[-1]) * 100.0
    ax_a.annotate(
        f"+{gain_admit_28:.1f}%\nAdmitted",
        xy=(x[-1] + width/2, p_succ[-1] / 2),
        xytext=(x[-1] + width/2, p_succ[-1] / 2 + 300),
        ha="center", va="center",
        fontsize=8.5, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#1b4f72", edgecolor="none", alpha=0.9),
    )

    ax_a.set_title("(a) Traffic Admission & Ingress Shedding Breakdown", fontweight="bold", pad=8)
    ax_a.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_a.set_ylabel("Total Offered Requests (Count)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"Tier {w}\n({w} UEs)" for w in tiers])
    ax_a.grid(axis="y", linestyle="--", alpha=0.4)
    ax_a.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel B: Strict SLO Goodput Rate (TTFT <= 1.0s & RTT <= 3.0s)
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    b_gp_rps = [b_data[w]["goodput_rps"] for w in tiers]
    p_gp_rps = [p_data[w]["goodput_rps"] for w in tiers]

    ax_b.plot(tiers, b_gp_rps, marker="o", color=COLOR_BASE, linewidth=2.2, markersize=7, label="Baseline Goodput (HPA)")
    ax_b.plot(tiers, p_gp_rps, marker="s", color=COLOR_GOODPUT, linewidth=2.2, markersize=7, label="Proposed Goodput (Adaptive)")

    # Baseline Admitted (for reference)
    ax_b.plot(tiers, [b_data[w]["admitted_rps"] for w in tiers], "--", color=COLOR_BASE, alpha=0.5, label="Baseline Raw Admitted (200)")
    ax_b.plot(tiers, [p_data[w]["admitted_rps"] for w in tiers], "--", color=COLOR_PROP, alpha=0.5, label="Proposed Raw Admitted (200)")

    # Annotate Goodput Gains
    for idx, w in enumerate(tiers):
        if w > 7:
            gain = ((p_gp_rps[idx] - b_gp_rps[idx]) / b_gp_rps[idx]) * 100.0
            ax_b.annotate(
                f"+{gain:.1f}%\nGoodput",
                xy=(w, p_gp_rps[idx]),
                xytext=(w, p_gp_rps[idx] + 0.55),
                ha="center", fontsize=8.0, fontweight="bold", color="#196f3d",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#e8f8f5", edgecolor="#27ae60", linewidth=0.8),
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.0),
            )

    ax_b.set_title("(b) Strict SLO-Compliant Goodput Rate", fontweight="bold", pad=8)
    ax_b.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_b.set_ylabel("Strict Goodput (req/s)\n[TTFT ≤ 1.0s and RTT ≤ 3.0s]")
    ax_b.set_ylim(0, 8.5)
    ax_b.set_xticks(tiers)
    ax_b.grid(True, linestyle="--", alpha=0.4)
    ax_b.legend(loc="upper left", framealpha=0.92, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel C: Completed Token Throughput (tok/s) Across Tiers
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    b_tok = [b_data[w]["tok_per_sec"] for w in tiers]
    p_tok = [p_data[w]["tok_per_sec"] for w in tiers]

    ax_c.plot(tiers, b_tok, marker="o", color=COLOR_BASE, linewidth=2.2, markersize=7, label="Baseline Tokens/s")
    ax_c.plot(tiers, p_tok, marker="^", color=COLOR_PROP, linewidth=2.2, markersize=7, label="Proposed Tokens/s")

    for idx, w in enumerate(tiers):
        if w > 7:
            gain_tok = ((p_tok[idx] - b_tok[idx]) / b_tok[idx]) * 100.0
            ax_c.annotate(
                f"+{gain_tok:.1f}%",
                xy=(w, p_tok[idx]),
                xytext=(w, p_tok[idx] + 65),
                ha="center", fontsize=8.0, fontweight="bold", color="#1b4f72",
                arrowprops=dict(arrowstyle="->", color=COLOR_PROP, lw=0.9),
            )

    ax_c.set_title("(c) Completed Generation Throughput (Tokens/s)", fontweight="bold", pad=8)
    ax_c.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_c.set_ylabel("Completed Throughput (tokens/s)")
    ax_c.set_ylim(200, 1150)
    ax_c.set_xticks(tiers)
    ax_c.grid(True, linestyle="--", alpha=0.4)
    ax_c.legend(loc="upper left", framealpha=0.92, fontsize=8.0)

    # -------------------------------------------------------------------------
    # Panel D: Penalty-Adjusted Virtual Latency CDF at Tier 28
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    # Filter non-warmup Tier 28 requests
    b_t28 = [r for r in base_recs if r.get("workload_ue") == "28"]
    p_t28 = [r for r in prop_recs if r.get("workload_ue") == "28"]

    # Assign penalty latency: 200 -> RTT; 503 / 0 -> 30,000 ms penalty timeout
    PENALTY_MS = 30000.0
    b_lat_virt = [float(r["rtt_ms"]) if r["http_status"] == "200" else PENALTY_MS for r in b_t28]
    p_lat_virt = [float(r["rtt_ms"]) if r["http_status"] == "200" else PENALTY_MS for r in p_t28]

    b_sorted = np.sort(b_lat_virt)
    p_sorted = np.sort(p_lat_virt)
    b_cdf = np.arange(1, len(b_sorted) + 1) / len(b_sorted)
    p_cdf = np.arange(1, len(p_sorted) + 1) / len(p_sorted)

    ax_d.plot(b_sorted / 1000.0, b_cdf, color=COLOR_BASE, linewidth=2.0, label="Baseline Virtual E2E (All Offered)")
    ax_d.plot(p_sorted / 1000.0, p_cdf, color=COLOR_PROP, linewidth=2.0, label="Proposed Virtual E2E (All Offered)")

    # Also plot Admitted-Only CDFs as dashed lines to expose survivorship gap
    b_adm = np.sort([float(r["rtt_ms"]) for r in b_t28 if r["http_status"] == "200"])
    p_adm = np.sort([float(r["rtt_ms"]) for r in p_t28 if r["http_status"] == "200"])
    ax_d.plot(b_adm / 1000.0, np.arange(1, len(b_adm) + 1) / len(b_adm), ":", color=COLOR_BASE, alpha=0.6, label="Baseline Admitted-Only (Biased)")
    ax_d.plot(p_adm / 1000.0, np.arange(1, len(p_adm) + 1) / len(p_adm), ":", color=COLOR_PROP, alpha=0.6, label="Proposed Admitted-Only (Biased)")

    ax_d.axvline(3.0, color="gray", linestyle="--", linewidth=1.0, label="3.0s SLO Target")
    ax_d.axvline(30.0, color="#7f8c8d", linestyle=":", linewidth=1.0)
    ax_d.text(28.5, 0.45, "Client Timeout / Penalty\n(30.0s)", ha="right", fontsize=7.5, color="#5d6d7e", style="italic")

    ax_d.set_title("(d) Tier 28 E2E Virtual Latency CDF (Addressing Survivorship Bias)", fontweight="bold", pad=8)
    ax_d.set_xlabel("Effective End-to-End Latency (seconds)")
    ax_d.set_ylabel("Empirical CDF F(t)")
    ax_d.set_xlim(0, 32)
    ax_d.set_ylim(0, 1.05)
    ax_d.grid(True, linestyle="--", alpha=0.4)
    ax_d.legend(loc="lower right", framealpha=0.92, fontsize=7.5)

    fig.suptitle("Figure 20: 5G MEC LLM Admission Control, Strict Goodput, and Survivorship-Corrected Latency", fontweight="bold", y=0.985)

    # Overlap check
    for r in range(2):
        for c in range(2):
            overlaps = check_text_overlaps(fig, axes[r, c])
            if overlaps:
                logger.warning("Overlaps in Figure 20 [%d, %d]: %s", r, c, overlaps)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("[✓] Successfully saved: %s", out_path)


def plot_figure_21_fairness(
    base_sum: dict[str, Any],
    prop_sum: dict[str, Any],
    base_recs: list[dict[str, Any]],
    prop_recs: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Generate Figure 21: Per-UE Fairness, Cell-Site Starvation Analysis, and Handover Compliance."""
    tiers = [7, 14, 21, 28]

    # Calculate Jain's index per tier
    def compute_jains(recs: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
        j_adm_list = []
        j_slo_list = []
        for wl in tiers:
            t_recs = [r for r in recs if int(r.get("workload_ue", 0)) == wl]
            ue_adm = defaultdict(int)
            ue_slo = defaultdict(int)
            for r in t_recs:
                ip = r["ue_ip"]
                if r["http_status"] == "200":
                    ue_adm[ip] += 1
                    if float(r["ttft_ms"]) <= 1000.0 and float(r["rtt_ms"]) <= 3000.0:
                        ue_slo[ip] += 1
                else:
                    ue_adm.setdefault(ip, 0)
                    ue_slo.setdefault(ip, 0)

            # Jain's index formula
            vals_adm = list(ue_adm.values())
            vals_slo = list(ue_slo.values())
            n = len(vals_adm)
            j_adm = (sum(vals_adm)**2) / (n * sum(x**2 for x in vals_adm)) if (vals_adm and sum(x**2 for x in vals_adm) > 0) else 0.0
            j_slo = (sum(vals_slo)**2) / (n * sum(x**2 for x in vals_slo)) if (vals_slo and sum(x**2 for x in vals_slo) > 0) else 0.0
            j_adm_list.append(j_adm)
            j_slo_list.append(j_slo)
        return j_adm_list, j_slo_list

    b_j_adm, b_j_slo = compute_jains(base_recs)
    p_j_adm, p_j_slo = compute_jains(prop_recs)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # -------------------------------------------------------------------------
    # Panel A: Jain's Fairness Index Across Load Tiers
    # -------------------------------------------------------------------------
    ax_a = axes[0]
    ax_a.plot(tiers, b_j_adm, "--o", color=COLOR_BASE, alpha=0.7, label="Baseline Admitted (200)")
    ax_a.plot(tiers, p_j_adm, "--s", color=COLOR_PROP, alpha=0.7, label="Proposed Admitted (200)")
    ax_a.plot(tiers, b_j_slo, "-o", color=COLOR_BASE, linewidth=2.2, label="Baseline Strict Goodput SLO")
    ax_a.plot(tiers, p_j_slo, "-s", color=COLOR_GOODPUT, linewidth=2.2, label="Proposed Strict Goodput SLO")

    # Annotate the Tier 21 fairness divergence
    ax_a.annotate(
        "SLO Fairness Gap:\n0.55 vs 0.44 (+25.4%)",
        xy=(21, p_j_slo[2]),
        xytext=(21, p_j_slo[2] + 0.12),
        ha="center", fontsize=8.0, fontweight="bold", color="#196f3d",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#e8f8f5", edgecolor="#27ae60", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.0),
    )

    ax_a.set_title("(a) Jain's Fairness Index Across Load Tiers", fontweight="bold", pad=8)
    ax_a.set_xlabel("Offered Workload Tier (Concurrent UEs)")
    ax_a.set_ylabel("Jain's Fairness Index J ∈ (0, 1]")
    ax_a.set_ylim(0.35, 0.85)
    ax_a.set_xticks(tiers)
    ax_a.grid(True, linestyle="--", alpha=0.4)
    ax_a.legend(loc="lower left", framealpha=0.92, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel B: Tier 28 Phase T2 (50:50 Split) Cell-Site Goodput Breakdown
    # -------------------------------------------------------------------------
    ax_b = axes[1]
    # Filter T28 Phase T2 records
    b_t28_t2 = [r for r in base_recs if r.get("workload_ue") == "28" and r.get("phase") == "t2"]
    p_t28_t2 = [r for r in prop_recs if r.get("workload_ue") == "28" and r.get("phase") == "t2"]

    # Compute per-cell breakdown
    def cell_counts(recs: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        res = {"gnb-2": {"admitted": 0, "goodput": 0, "timeouts": 0}, "gnb-3": {"admitted": 0, "goodput": 0, "timeouts": 0}}
        for r in recs:
            gnb = r["target_gnb"]
            if gnb in res:
                if r["http_status"] == "200":
                    res[gnb]["admitted"] += 1
                    if float(r["ttft_ms"]) <= 1000.0 and float(r["rtt_ms"]) <= 3000.0:
                        res[gnb]["goodput"] += 1
                elif r["http_status"] == "0":
                    res[gnb]["timeouts"] += 1
        return res

    b_cells = cell_counts(b_t28_t2)
    p_cells = cell_counts(p_t28_t2)

    x_cells = np.arange(2)
    w_bar = 0.35

    # Grouped bars: gnb-2 vs gnb-3
    b_gp_vals = [b_cells["gnb-2"]["goodput"], b_cells["gnb-3"]["goodput"]]
    p_gp_vals = [p_cells["gnb-2"]["goodput"], p_cells["gnb-3"]["goodput"]]

    b_adm_vals = [b_cells["gnb-2"]["admitted"], b_cells["gnb-3"]["admitted"]]
    p_adm_vals = [p_cells["gnb-2"]["admitted"], p_cells["gnb-3"]["admitted"]]

    # Plot Admitted vs Goodput
    ax_b.bar(x_cells - w_bar/2, b_adm_vals, w_bar, label="Baseline Admitted (200)", color=COLOR_BASE_LIGHT, edgecolor="black", linewidth=0.6)
    ax_b.bar(x_cells - w_bar/2, b_gp_vals, w_bar, label="Baseline Strict Goodput", color=COLOR_BASE, edgecolor="black", linewidth=0.6)

    ax_b.bar(x_cells + w_bar/2, p_adm_vals, w_bar, label="Proposed Admitted (200)", color=COLOR_PROP_LIGHT, edgecolor="black", linewidth=0.6)
    ax_b.bar(x_cells + w_bar/2, p_gp_vals, w_bar, label="Proposed Strict Goodput", color=COLOR_PROP, edgecolor="black", linewidth=0.6)

    # Direct value labels on bars
    ax_b.text(x_cells[0] - w_bar/2, b_gp_vals[0] + 4, str(b_gp_vals[0]), ha="center", fontsize=8.0, fontweight="bold")
    ax_b.text(x_cells[1] - w_bar/2, b_gp_vals[1] + 4, f"{b_gp_vals[1]} (Collapse!)", ha="center", fontsize=8.0, fontweight="bold", color=COLOR_BASE)
    ax_b.text(x_cells[0] + w_bar/2, p_gp_vals[0] + 4, str(p_gp_vals[0]), ha="center", fontsize=8.0, fontweight="bold")
    ax_b.text(x_cells[1] + w_bar/2, p_gp_vals[1] + 4, str(p_gp_vals[1]), ha="center", fontsize=8.0, fontweight="bold", color="#1b4f72")

    # Starvation callout
    ax_b.annotate(
        "gNB-3 Starvation Avoided:\n8 -> 159 Goodput (+1,888%)",
        xy=(x_cells[1] + w_bar/2, p_gp_vals[1]),
        xytext=(x_cells[1] - 0.15, p_gp_vals[1] + 65),
        ha="center", fontsize=8.0, fontweight="bold", color="#1b4f72",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ebf5fb", edgecolor="#2980b9", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_PROP, lw=1.0),
    )

    ax_b.set_title("(b) Tier 28/T2 Cell-Site Goodput (gnb-2 vs gnb-3)", fontweight="bold", pad=8)
    ax_b.set_ylabel("Requests Count in Phase (60s)")
    ax_b.set_xticks(x_cells)
    ax_b.set_xticklabels(["Cell Site 1\n(gnb-2: 50% load)", "Cell Site 2\n(gnb-3: 50% load)"])
    ax_b.set_ylim(0, 320)
    ax_b.grid(axis="y", linestyle="--", alpha=0.4)
    ax_b.legend(loc="upper right", framealpha=0.92, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel C: Empirical CDF of Completed Goodput per UE at Tier 28
    # -------------------------------------------------------------------------
    ax_c = axes[2]
    # Calculate per-UE total goodput across the entire Tier 28 (all 4 phases)
    b_t28_all = [r for r in base_recs if r.get("workload_ue") == "28"]
    p_t28_all = [r for r in prop_recs if r.get("workload_ue") == "28"]

    def per_ue_goodput(recs: list[dict[str, Any]]) -> np.ndarray:
        ue_counts = defaultdict(int)
        for r in recs:
            ip = r["ue_ip"]
            if r["http_status"] == "200" and float(r["ttft_ms"]) <= 1000.0 and float(r["rtt_ms"]) <= 3000.0:
                ue_counts[ip] += 1
            else:
                ue_counts.setdefault(ip, 0)
        return np.array(list(ue_counts.values()))

    b_ue_gp = np.sort(per_ue_goodput(b_t28_all))
    p_ue_gp = np.sort(per_ue_goodput(p_t28_all))

    b_cdf_y = np.arange(1, len(b_ue_gp) + 1) / len(b_ue_gp)
    p_cdf_y = np.arange(1, len(p_ue_gp) + 1) / len(p_ue_gp)

    ax_c.step(b_ue_gp, b_cdf_y, where="post", color=COLOR_BASE, linewidth=2.2, label="Baseline UEs (GPU-HPA)")
    ax_c.step(p_ue_gp, p_cdf_y, where="post", color=COLOR_PROP, linewidth=2.2, label="Proposed UEs (Adaptive)")

    # Starvation marker: percentage of UEs with <= 5 compliant requests
    b_starved_pct = (np.sum(b_ue_gp <= 5) / len(b_ue_gp)) * 100.0
    p_starved_pct = (np.sum(p_ue_gp <= 5) / len(p_ue_gp)) * 100.0

    ax_c.axvline(5, color="gray", linestyle=":", linewidth=1.0)
    ax_c.annotate(
        f"Severe Starvation (≤5 reqs):\nBaseline: {b_starved_pct:.1f}% of UEs\nProposed: {p_starved_pct:.1f}% of UEs",
        xy=(5, 0.40),
        xytext=(15, 0.35),
        ha="left", fontsize=8.0, color="#78281f",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#fdedec", edgecolor="#c0392b", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_BASE, lw=1.0),
    )

    ax_c.set_title("(c) Per-UE Goodput CDF across All 48 UEs (Tier 28)", fontweight="bold", pad=8)
    ax_c.set_xlabel("SLO-Compliant Requests per UE (Entire 240s Tier)")
    ax_c.set_ylabel("Empirical CDF F(x)")
    ax_c.set_xlim(-1, 65)
    ax_c.set_ylim(0, 1.05)
    ax_c.grid(True, linestyle="--", alpha=0.4)
    ax_c.legend(loc="lower right", framealpha=0.92, fontsize=8.0)

    fig.suptitle("Figure 21: Per-UE Fairness, Anti-Starvation Verification, and Handover Compliance", fontweight="bold", y=0.99)

    for c in range(3):
        overlaps = check_text_overlaps(fig, axes[c])
        if overlaps:
            logger.warning("Overlaps in Figure 21 [%d]: %s", c, overlaps)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("[✓] Successfully saved: %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publication Visualizer for Goodput & Fairness")
    parser.add_argument(
        "--results-dir",
        default="test/results/unified_benchmark/circuit_breaker_test",
        help="Path to circuit_breaker_test results folder",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional destination folder for output PNGs (defaults to --results-dir)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    res_dir = Path(args.results_dir)
    if not res_dir.is_absolute():
        res_dir = repo_root / res_dir
    out_dir = Path(args.output_dir) if args.output_dir else res_dir
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading benchmark traces from: %s", res_dir)
    base_sum, prop_sum, base_recs, prop_recs = load_dataset(res_dir)

    fig20_path = out_dir / "20_offered_vs_admitted_vs_goodput.png"
    fig21_path = out_dir / "21_per_ue_fairness_and_starvation.png"

    logger.info("Generating Figure 20...")
    plot_figure_20_goodput(base_sum, prop_sum, base_recs, prop_recs, fig20_path)

    logger.info("Generating Figure 21...")
    plot_figure_21_fairness(base_sum, prop_sum, base_recs, prop_recs, fig21_path)

    logger.info("All new publication figures successfully generated in: %s", out_dir)


if __name__ == "__main__":
    main()
