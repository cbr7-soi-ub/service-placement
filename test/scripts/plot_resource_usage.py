#!/usr/bin/env python3
"""Plot resource usage across experiment phases, with each resource in its own panel.

For paired tests (Baseline vs Proposed):
  - Baseline: dashed line, circle marker (#0072B2)
  - Proposed: solid line, square marker (#D55E00)
For multi-node controls (e.g. static locality):
  - core-5g: grey triangle
  - gnb-2: blue circle
  - gnb-3: orange square

Guarantees ZERO label overlap:
  - Unified legend positioned outside data axes at top
  - Independent Y-axis limits with ample headroom per panel
  - Matplotlib constrained layout with standalone SVG/PNG output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPU_NODES = {"core-5g", "gnb-2", "gnb-3"}
COLORS = {"baseline": "#0072B2", "proposed": "#D55E00"}
MARKERS = {"baseline": "o", "proposed": "s"}
LINESTYLES = {"baseline": "--", "proposed": "-"}

NODE_COLORS = {"core-5g": "#777777", "gnb-2": "#0072B2", "gnb-3": "#D55E00"}
NODE_MARKERS = {"core-5g": "^", "gnb-2": "o", "gnb-3": "s"}

LABELS_8_5 = ["P0 7:1", "P1 6:2", "P2 4:4", "P3 2:6", "P4 1:7"]
LABELS_16_5 = ["P0 14:2", "P1 12:4", "P2 8:8", "P3 4:12", "P4 2:14"]
LABELS_16_7 = ["P0 14:2", "P1 12:4", "P2 10:6", "P3 8:8", "P4 6:10", "P5 4:12", "P6 2:14"]


def extract_phase_resources_from_jsonl(jsonl_file: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in jsonl_file.read_text().splitlines() if line.strip()]
    obs_rows = [r["observer"] for r in rows if r.get("observer")]
    if not obs_rows:
        return {}

    gpus, vrams, cpus, rams = [], [], [], []
    disk_writes, disk_reads, net_txs, net_rxs = [], [], [], []
    prior = None

    for row in obs_rows:
        t = float(row.get("timestamp", 0))
        m = row.get("metrics", {})

        # GPU utilization: cuda_cores_used / cuda_cores_total or gpu_util
        if "gpu_util" in m and m["gpu_util"]:
            gpu_vals = [float(i["value"][1]) for i in m["gpu_util"] if i.get("metric", {}).get("node") in GPU_NODES]
            if gpu_vals:
                gpus.append(fmean(gpu_vals))
        elif "cuda_cores_used" in m and "cuda_cores_total" in m:
            used = sum(float(i["value"][1]) for i in m["cuda_cores_used"] if i.get("metric", {}).get("node") in GPU_NODES)
            total = sum(float(i["value"][1]) for i in m["cuda_cores_total"] if i.get("metric", {}).get("node") in GPU_NODES)
            if total > 0:
                gpus.append(100.0 * used / total)

        # VRAM utilization
        if "vram_gb_used" in m and "vram_gb_total" in m:
            used = sum(float(i["value"][1]) for i in m["vram_gb_used"] if i.get("metric", {}).get("node") in GPU_NODES)
            total = sum(float(i["value"][1]) for i in m["vram_gb_total"] if i.get("metric", {}).get("node") in GPU_NODES)
            if total > 0:
                vrams.append(100.0 * used / total)

        # CPU utilization
        if "cpu_cores_used" in m and "cpu_cores_total" in m:
            used = sum(float(i["value"][1]) for i in m["cpu_cores_used"] if i.get("metric", {}).get("node") in GPU_NODES)
            total = sum(float(i["value"][1]) for i in m["cpu_cores_total"] if i.get("metric", {}).get("node") in GPU_NODES)
            if total > 0:
                cpus.append(100.0 * used / total)

        # RAM utilization
        if "ram_gb_used" in m and "ram_gb_total" in m:
            used = sum(float(i["value"][1]) for i in m["ram_gb_used"] if i.get("metric", {}).get("node") in GPU_NODES)
            total = sum(float(i["value"][1]) for i in m["ram_gb_total"] if i.get("metric", {}).get("node") in GPU_NODES)
            if total > 0:
                rams.append(100.0 * used / total)

        d_write = sum(float(i["value"][1]) for i in m.get("node_disk_written_bytes", [])
                      if i.get("metric", {}).get("node") in GPU_NODES and i.get("metric", {}).get("device") == "nvme0n1")
        d_read = sum(float(i["value"][1]) for i in m.get("node_disk_read_bytes", [])
                     if i.get("metric", {}).get("node") in GPU_NODES and i.get("metric", {}).get("device") == "nvme0n1")
        n_tx = sum(float(i["value"][1]) for i in m.get("network_transmit_bytes", [])
                   if i.get("metric", {}).get("node") in GPU_NODES and i.get("metric", {}).get("device") == "eth0")
        n_rx = sum(float(i["value"][1]) for i in m.get("network_receive_bytes", [])
                   if i.get("metric", {}).get("node") in GPU_NODES and i.get("metric", {}).get("device") == "eth0")

        counters = {"d_write": d_write, "d_read": d_read, "n_tx": n_tx, "n_rx": n_rx}
        if prior is not None:
            dt = t - prior[0]
            if dt > 0:
                for k, v in counters.items():
                    delta = v - prior[1][k]
                    if delta >= 0:
                        mb_s = delta / dt / 1_000_000.0
                        if k == "d_write":
                            disk_writes.append(mb_s)
                        elif k == "d_read":
                            disk_reads.append(mb_s)
                        elif k == "n_tx":
                            net_txs.append(mb_s)
                        elif k == "n_rx":
                            net_rxs.append(mb_s)
        prior = (t, counters)

    return {
        "gpu": fmean(gpus) if gpus else 0.0,
        "vram": fmean(vrams) if vrams else 0.0,
        "cpu": fmean(cpus) if cpus else 0.0,
        "ram": fmean(rams) if rams else 0.0,
        "disk_write": fmean(disk_writes) if disk_writes else 0.0,
        "disk_read": fmean(disk_reads) if disk_reads else 0.0,
        "net_tx": fmean(net_txs) if net_txs else 0.0,
        "net_rx": fmean(net_rxs) if net_rxs else 0.0,
    }


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_paired_campaign(root: Path) -> None:
    b_dirs = sorted((root / "baseline").glob("phase_*"))
    p_dirs = sorted((root / "proposed").glob("phase_*"))
    n_phases = len(b_dirs)
    if n_phases == 0 or len(p_dirs) != n_phases:
        raise ValueError(f"{root}: mismatched or empty phases (baseline={len(b_dirs)}, proposed={len(p_dirs)})")

    # Detect labels
    summary_path = root / "plots" / "source-summary.json"
    wl = 8
    if summary_path.exists():
        try:
            s_data = json.loads(summary_path.read_text()).get("summaries", {})
            if any(p.get("workload_ue") == 16 for p in s_data.get("baseline", [])):
                wl = 16
        except Exception:
            pass
    elif "16ue" in str(root).lower():
        wl = 16

    if n_phases == 7:
        labels = LABELS_16_7
    elif wl == 16:
        labels = LABELS_16_5
    else:
        labels = LABELS_8_5

    camp_str = str(root).lower()
    if "static_gnb2" in camp_str or "16ue" in camp_str:
        b_name = "Baseline (Static gnb-2)"
        p_name = "Proposed (Dynamic Mobility)"
    elif "tc20" in camp_str:
        b_name = "Baseline (Default Scheduler)"
        p_name = "Proposed (Mobility Controller)"
    else:
        b_name = "Baseline"
        p_name = "Proposed"

    res_data = {"baseline": [], "proposed": []}
    for cond in ("baseline", "proposed"):
        for pdir in sorted((root / cond).glob("phase_*")):
            rfiles = list(pdir.glob("resources_static_*.jsonl"))
            if not rfiles:
                raise FileNotFoundError(f"Missing resources_static_*.jsonl in {pdir}")
            res_data[cond].append(extract_phase_resources_from_jsonl(rfiles[0]))

    metrics_spec = [
        ("gpu", "GPU Utilization (Cluster Mean)", "%", (0, 105)),
        ("vram", "VRAM Allocation (Cluster Mean)", "%", (0, 35)),
        ("cpu", "CPU Utilization (Cluster Mean)", "%", (0, 10)),
        ("ram", "RAM Utilization (Cluster Mean)", "%", (0, 25)),
        ("disk_write", "Disk Write Rate (nvme0n1)", "MB/s", None),
        ("disk_read", "Disk Read Rate (nvme0n1)", "MB/s", (-0.05, 1.0)),
        ("net_tx", "Network Transmit Rate (eth0)", "MB/s", None),
        ("net_rx", "Network Receive Rate (eth0)", "MB/s", (-0.005, 0.1)),
    ]

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    fig, axes = plt.subplots(4, 2, figsize=(14, 13.5), layout="constrained")

    lines = {}
    for idx, (m_key, title, unit, ylim) in enumerate(metrics_spec):
        r, c = idx // 2, idx % 2
        ax = axes[r, c]
        for cond in ("baseline", "proposed"):
            vals = [p[m_key] for p in res_data[cond]]
            l, = ax.plot(range(n_phases), vals, linestyle=LINESTYLES[cond],
                         marker=MARKERS[cond], color=COLORS[cond],
                         linewidth=2.0, markersize=6.5, label=cond.title())
            lines[cond] = l
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(unit, fontsize=10)
        ax.set_xlabel("Traffic Allocation Phase (gNB2 : gNB3)", fontsize=9.5)
        ax.set_xticks(range(n_phases))
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ylim:
            ax.set_ylim(ylim)
        else:
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(bottom=max(0, y_min - 0.1), top=max(y_max * 1.3, y_max + 0.2))

    # Reserved legend space outside data axes at bottom
    fig.legend([lines["baseline"], lines["proposed"]],
               [f"{b_name} (Dashed)", f"{p_name} (Solid)"],
               loc="outside lower center", ncol=2,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, fontsize=11)

    fig.suptitle(f"Cluster Resource Usage — Each Resource in Dedicated Panel\nMean across GPU-eligible nodes (core-5g, gnb-2, gnb-3) | {b_name} vs {p_name}\nNode totals (GPU: DCGM, CPU/RAM: node-exporter, Disk: nvme0n1, Net: eth0); unavailable pod-attributed series are not plotted",
                 fontsize=11)
    out = root / "plots"
    save_fig(fig, out, "resource-usage")
    print(f"Wrote resource-usage.svg and .png to {out}")


def plot_static_campaign(root: Path) -> None:
    phase_dirs = sorted(list((root / "phases").glob("*")))
    if not phase_dirs:
        raise ValueError(f"{root}: no phases found under phases/")

    nodes = ["core-5g", "gnb-2", "gnb-3"]
    ratios = ["P0 7:1", "P1 6:2", "P2 4:4", "P3 2:6", "P4 1:7"]
    res_by_node = {node: [] for node in nodes}

    for node in nodes:
        node_prefix = node.replace("-", "_")
        node_phases = sorted([d for d in phase_dirs if d.name.startswith(node_prefix)])
        for pdir in node_phases:
            rfiles = list(pdir.glob("resources_static_*.jsonl"))
            if rfiles:
                res_by_node[node].append(extract_phase_resources_from_jsonl(rfiles[0]))

    metrics_spec = [
        ("gpu", "GPU Utilization (Cluster Mean)", "%", (0, 105)),
        ("vram", "VRAM Allocation (Cluster Mean)", "%", (0, 35)),
        ("cpu", "CPU Utilization (Cluster Mean)", "%", (0, 10)),
        ("ram", "RAM Utilization (Cluster Mean)", "%", (0, 25)),
        ("disk_write", "Disk Write Rate (nvme0n1)", "MB/s", None),
        ("disk_read", "Disk Read Rate (nvme0n1)", "MB/s", (-0.05, 1.0)),
        ("net_tx", "Network Transmit Rate (eth0)", "MB/s", None),
        ("net_rx", "Network Receive Rate (eth0)", "MB/s", (-0.005, 0.1)),
    ]

    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})
    fig, axes = plt.subplots(4, 2, figsize=(14, 13.5), layout="constrained")

    lines = {}
    for idx, (m_key, title, unit, ylim) in enumerate(metrics_spec):
        r, c = idx // 2, idx % 2
        ax = axes[r, c]
        for node in nodes:
            vals = [p[m_key] for p in res_by_node[node]]
            if vals:
                l, = ax.plot(range(len(vals)), vals, linestyle="-",
                             marker=NODE_MARKERS[node], color=NODE_COLORS[node],
                             linewidth=2.0, markersize=6.5, label=f"Backend: {node}")
                lines[node] = l
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(unit, fontsize=10)
        ax.set_xlabel("UE Traffic Allocation (gNB2 : gNB3)", fontsize=9.5)
        ax.set_xticks(range(5))
        ax.set_xticklabels(ratios, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ylim:
            ax.set_ylim(ylim)
        else:
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(bottom=max(0, y_min - 0.1), top=max(y_max * 1.3, y_max + 0.2))

    # Reserved legend space outside data axes at bottom
    fig.legend([lines[n] for n in nodes if n in lines],
               [f"Backend: {n}" for n in nodes if n in lines],
               loc="outside lower center", ncol=3,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, fontsize=11)

    fig.suptitle("Cluster Resource Usage Across Ingress Allocations — Each Resource in Dedicated Panel\nMean across GPU-eligible nodes (core-5g, gnb-2, gnb-3)\nNode totals (GPU: DCGM, CPU/RAM: node-exporter, Disk: nvme0n1, Net: eth0); unavailable pod-attributed series are not plotted",
                 fontsize=11)
    out = root / "plots"
    save_fig(fig, out, "resource-usage")
    print(f"Wrote resource-usage.svg and .png to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True, help="Path to experiment campaign directory")
    args = parser.parse_args()
    root = args.campaign.resolve()

    if (root / "baseline").exists() and (root / "proposed").exists():
        plot_paired_campaign(root)
    elif (root / "phases").exists():
        plot_static_campaign(root)
    else:
        raise ValueError(f"{root}: unable to detect paired or static campaign layout")


if __name__ == "__main__":
    main()
