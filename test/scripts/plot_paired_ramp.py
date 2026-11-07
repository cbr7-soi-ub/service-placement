#!/usr/bin/env python3
"""Generate phase-aligned paired-ramp figures from canonical experiment artifacts.

All figures use Matplotlib to generate crisp standalone SVGs (and PNGs) with:
  - Each resource in its own dedicated panel
  - Baseline: dashed line (--), circle marker (#0072B2)
  - Proposed: solid line (-), square marker (#D55E00)
  - Unified legends outside data axes
  - Zero overlapping labels or text
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPU_NODES = {"core-5g", "gnb-2", "gnb-3"}
BASELINE, PROPOSED = "baseline", "proposed"
SOURCE = {BASELINE: "baseline", PROPOSED: "proposed"}
COLORS = {BASELINE: "#0072B2", PROPOSED: "#D55E00"}
MARKERS = {BASELINE: "o", PROPOSED: "s"}
LINESTYLES = {BASELINE: "--", PROPOSED: "-"}
LABEL = {BASELINE: "GPU-HPA Baseline", PROPOSED: "Concurrency Proposed (N-safe=14)"}


def jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary(root: Path, condition: str):
    with (root / condition / "runner" / "unified_benchmark_summary.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def bounds(root: Path, condition: str):
    files = list((root / SOURCE[condition] / "runner").glob("phases_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"{condition}: expected exactly one phase journal, found {len(files)}")
    rows = jsonl(files[0])
    starts = [r["timestamp"] for r in rows if r.get("event") == "phase_preflight"]
    ends = [r["timestamp"] for r in rows if r.get("event") == "phase_completed"]
    if len(starts) != 9 or len(ends) != 9:
        raise ValueError(f"{condition}: expected nine phase start/end records")
    return list(zip(starts, ends))


def by_phase(samples, windows):
    return [fmean([v for t, v in samples if start <= t <= end]) for start, end in windows]


def node_total(metrics, key, device=None):
    total = 0.0
    for item in metrics.get(key, []):
        labels = item.get("metric", {})
        if labels.get("node") not in GPU_NODES or (device is not None and labels.get("device") != device):
            continue
        total += float(item["value"][1])
    return total


def ratio(metrics, used, total):
    denominator = node_total(metrics, total)
    return 100 * node_total(metrics, used) / denominator if denominator else 0.0


def controller(root, condition, windows):
    rows = jsonl(root / SOURCE[condition] / "controller" / "telemetry.jsonl")
    return {
        "desired": by_phase([(r["timestamp"], float(r["desired_replicas"])) for r in rows], windows),
        "ready": by_phase([(r["timestamp"], float(r["ready_replicas"])) for r in rows], windows),
    }


def resources(root, condition, windows):
    rows = jsonl(root / SOURCE[condition] / "controller" / "observer.jsonl")
    raw = defaultdict(list)
    prior = None
    for row in rows:
        t, m = float(row["timestamp"]), row["metrics"]
        gpu = [float(i["value"][1]) for i in m.get("gpu_util", []) if i.get("metric", {}).get("node") in GPU_NODES]
        raw["gpu"].append((t, fmean(gpu) if gpu else 0.0))
        raw["vram"].append((t, ratio(m, "vram_gb_used", "vram_gb_total")))
        raw["cpu"].append((t, ratio(m, "cpu_cores_used", "cpu_cores_total")))
        raw["ram"].append((t, ratio(m, "ram_gb_used", "ram_gb_total")))
        counters = {name: node_total(m, metric, device=device) for name, metric, device in (
            ("disk read", "node_disk_read_bytes", "nvme0n1"),
            ("disk write", "node_disk_written_bytes", "nvme0n1"),
            ("net RX", "network_receive_bytes", "eth0"),
            ("net TX", "network_transmit_bytes", "eth0"),
        )}
        if prior:
            dt = t - prior[0]
            if dt > 0:
                for key, value in counters.items():
                    delta = value - prior[1][key]
                    if delta >= 0:
                        raw[key].append((t, delta / dt / 1_000_000))
        prior = (t, counters)
    return {key: by_phase(values, windows) for key, values in raw.items()}


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def policy(root: Path, data: dict, labels: list[str], output: Path) -> None:
    specs = [
        ("Joint SLO Attainment (RTT ≤3s & TTFT ≤1s)", "%", "all_attempt_joint_attainment_pct", 90, (0, 105)),
        ("SLO-Goodput (Full Phase Window)", "responses/s", "goodput_slo_rps", None, None),
        ("Response RTT P90 (Valid Responses)", "ms", "rtt_p90_ms", 3000, None),
        ("Failed Requests (Measured Window)", "requests", "failed_requests", None, None),
    ]

    n_phases = len(labels)
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")

    lines = {}
    for idx, (title, unit, field, threshold, ylim) in enumerate(specs):
        ax = axes.flat[idx]
        for cond in (BASELINE, PROPOSED):
            vals = [float(r[field]) for r in data[cond]]
            l, = ax.plot(range(n_phases), vals, linestyle=LINESTYLES[cond],
                         marker=MARKERS[cond], color=COLORS[cond],
                         linewidth=2.0, markersize=6.5, label=LABEL[cond])
            lines[cond] = l
        if threshold is not None:
            ax.axhline(threshold, color="#777777", linestyle=":", linewidth=1.4, label=f"SLO ({threshold:g})")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(unit, fontsize=10)
        ax.set_xlabel("Ramp Phase (Offered UEs)", fontsize=9.5)
        ax.set_xticks(range(n_phases))
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ylim:
            ax.set_ylim(ylim)
        else:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(bottom=min(ymin, 0) if field in ("goodput_slo_rps", "failed_requests") else ymin,
                        top=ymax + max(0.1, (ymax - ymin) * 0.15))

    fig.legend([lines[BASELINE], lines[PROPOSED]],
               [f"{LABEL[BASELINE]} — Dashed", f"{LABEL[PROPOSED]} — Solid"],
               loc="outside lower center", ncol=2,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, fontsize=11)

    fig.suptitle("GPU-HPA Baseline vs Concurrency Proposed — Matched Ramp Phases (2→50→2 UEs)\n120 s per phase | Baseline (Dashed) vs Proposed (Solid)",
                 fontsize=12)

    save_fig(fig, output, "policy-ramp")


def scaling(root: Path, data: dict, windows: dict, labels: list[str], output: Path) -> None:
    metrics = {c: controller(root, c, windows[c]) for c in (BASELINE, PROPOSED)}
    n_phases = len(labels)

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), layout="constrained")

    # Panel 1: Offered load & achieved request rate
    for cond in (BASELINE, PROPOSED):
        ls = LINESTYLES[cond]
        col = COLORS[cond]
        m_ue = "o" if cond == BASELINE else "s"
        m_rps = "^" if cond == BASELINE else "D"
        p_name = "Baseline" if cond == BASELINE else "Proposed"
        ax1.plot(range(n_phases), [float(r["workload_ue"]) for r in data[cond]],
                 linestyle=ls, marker=m_ue, color=col, linewidth=1.8, markersize=6,
                 label=f"{p_name}: Offered UEs")
        ax1.plot(range(n_phases), [float(r["rate_rps"]) for r in data[cond]],
                 linestyle=ls, marker=m_rps, color=col, linewidth=1.8, markersize=6, alpha=0.75,
                 label=f"{p_name}: Request rate (rps)")

    ax1.set_title("Offered Workload (UEs) and Achieved Request Rate (rps)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("UEs / responses/s", fontsize=10)
    ax1.set_xlabel("Ramp Phase (Offered UEs)", fontsize=9.5)
    ax1.set_xticks(range(n_phases))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="upper right", ncol=2, fontsize=9, framealpha=0.9)

    # Panel 2: Desired and Ready replicas
    for cond in (BASELINE, PROPOSED):
        ls = LINESTYLES[cond]
        col = COLORS[cond]
        p_name = "Baseline" if cond == BASELINE else "Proposed"
        ax2.plot(range(n_phases), metrics[cond]["desired"],
                 linestyle=ls, marker="o" if cond == BASELINE else "s", color=col, linewidth=1.8, markersize=6,
                 label=f"{p_name}: Desired Replicas")
        ax2.plot(range(n_phases), metrics[cond]["ready"],
                 linestyle=ls, marker="^" if cond == BASELINE else "D", color=col, linewidth=1.8, markersize=6, alpha=0.75,
                 label=f"{p_name}: Ready Replicas")

    ax2.set_title("Desired and Ready Replicas Sampled During Each Phase (Phase Means)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_ylabel("Replicas", fontsize=10)
    ax2.set_xlabel("Ramp Phase (Offered UEs)", fontsize=9.5)
    ax2.set_xticks(range(n_phases))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 3.5)
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="upper right", ncol=2, fontsize=9, framealpha=0.9)

    fig.suptitle("Scaling Comparison Across Matched Ramp Phases — Controller State\nConditions began at different wall times; phase index is the matched coordinate | Baseline (Dashed) vs Proposed (Solid)",
                 fontsize=12)

    save_fig(fig, output, "scaling-timeline")


def resource(root: Path, windows: dict, labels: list[str], output: Path) -> None:
    values = {c: resources(root, c, windows[c]) for c in (BASELINE, PROPOSED)}
    n_phases = len(labels)

    metrics_spec = [
        ("gpu", "GPU Utilization (Cluster Mean)", "%", (0, 105)),
        ("vram", "VRAM Allocation (Cluster Mean)", "%", (0, 50)),
        ("cpu", "CPU Utilization (Cluster Mean)", "%", (0, 15)),
        ("ram", "RAM Utilization (Cluster Mean)", "%", (0, 25)),
        ("disk write", "Disk Write Rate (nvme0n1)", "MB/s", None),
        ("disk read", "Disk Read Rate (nvme0n1)", "MB/s", (-0.05, 1.0)),
        ("net TX", "Network Transmit Rate (eth0)", "MB/s", None),
        ("net RX", "Network Receive Rate (eth0)", "MB/s", (-0.005, 0.1)),
    ]

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    fig, axes = plt.subplots(4, 2, figsize=(14, 13.5), layout="constrained")

    lines = {}
    for idx, (m_key, title, unit, ylim) in enumerate(metrics_spec):
        r, c = idx // 2, idx % 2
        ax = axes[r, c]
        for cond in (BASELINE, PROPOSED):
            vals = values[cond][m_key]
            l, = ax.plot(range(n_phases), vals, linestyle=LINESTYLES[cond],
                         marker=MARKERS[cond], color=COLORS[cond],
                         linewidth=2.0, markersize=6.5, label=LABEL[cond])
            lines[cond] = l
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(unit, fontsize=10)
        ax.set_xlabel("Ramp Phase (Offered UEs)", fontsize=9.5)
        ax.set_xticks(range(n_phases))
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ylim:
            ax.set_ylim(ylim)
        else:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(bottom=max(0, ymin - 0.1), top=max(ymax * 1.3, ymax + 0.2))

    fig.legend([lines[BASELINE], lines[PROPOSED]],
               [f"{LABEL[BASELINE]} — Dashed", f"{LABEL[PROPOSED]} — Solid"],
               loc="outside lower center", ncol=2,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, fontsize=11)

    fig.suptitle("Cluster Resource Usage Across 9-Phase Matched Ramp Progression\nMean across GPU-eligible nodes (core-5g, gnb-2, gnb-3) | Baseline (Dashed) vs Proposed (Solid)\nNode totals (GPU: DCGM, CPU/RAM: node-exporter, Disk: nvme0n1, Net: eth0); unavailable pod-attributed series are not plotted",
                 fontsize=11)

    save_fig(fig, output, "resource-summary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign.resolve()
    data = {c: summary(root, c) for c in (BASELINE, PROPOSED)}
    if any(len(rows) != 9 for rows in data.values()):
        raise ValueError("expected nine summary rows per condition")
    labels = [f"P{i} ({row['workload_ue']})" for i, row in enumerate(data[BASELINE])]
    windows = {c: bounds(root, c) for c in (BASELINE, PROPOSED)}
    output = root / "plots"
    output.mkdir(exist_ok=True)
    policy(root, data, labels, output)
    scaling(root, data, windows, labels, output)
    resource(root, windows, labels, output)
    print(f"Wrote three phase-aligned paired figures (SVG and PNG) to {output}")


if __name__ == "__main__":
    main()
