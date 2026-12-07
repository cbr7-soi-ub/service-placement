#!/usr/bin/env python3
"""Generate advisor-facing Baseline vs Proposed comparison plots for CBR campaigns.

Outputs into `<run-dir>/plots` (or `--out-dir`):
  - `01_ttft_p90_comparison.{png,svg}`
  - `02_slo_violation_comparison.{png,svg}`
  - `03_pods_distribution_comparison.{png,svg}`
  - `04_campaign_summary_dashboard.{png,svg}`
  - `summary_metrics.json` and `summary_table.md`
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import advisor_style as style  # noqa: E402

NODES = ("gnb-2", "gnb-3", "core-5g")


def _load_summary_csv(arm_dir: Path) -> list[dict[str, Any]]:
    csv_path = arm_dir / "unified_benchmark_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty summary CSV: {csv_path}")
    return rows


def _load_phase_windows(arm_dir: Path, rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Resolve (start_ts, end_ts) per phase from phases_*.jsonl or CSV fallback."""
    phase_files = sorted(arm_dir.glob("phases_*.jsonl"))
    windows: list[tuple[float, float]] = []
    if phase_files:
        events = [json.loads(line) for line in phase_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        starts: list[float] = []
        ends: list[float] = []
        for ev in events:
            if ev.get("event") == "phase_started" and "timestamp" in ev:
                starts.append(float(ev["timestamp"]))
            elif ev.get("event") == "phase_drained":
                ends.append(float(ev.get("generation_end_time") or ev.get("timestamp")))
        for s, e in zip(starts, ends):
            windows.append((s, max(s, e)))
    if len(windows) == len(rows):
        return windows

    windows = []
    for row in rows:
        s = float(row.get("measurement_start_time") or 0.0)
        e = float(row.get("measurement_end_time") or s)
        windows.append((s, max(s, e)))
    return windows


def _load_pod_samples(arm_dir: Path) -> list[dict[str, Any]]:
    """Load Ready pod counts per node from pod_distribution.jsonl or controller telemetry."""
    pod_path = arm_dir / "pod_distribution.jsonl"
    samples: list[dict[str, Any]] = []
    if pod_path.exists():
        for line in pod_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            nodes = rec.get("nodes") or {}
            samples.append({
                "timestamp": float(rec["timestamp"]),
                "nodes": {n: float(nodes.get(n, 0)) for n in NODES},
            })
        if samples:
            return samples

    ctrl_path = arm_dir / "controller_telemetry.jsonl"
    if ctrl_path.exists():
        for line in ctrl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            nodes = rec.get("pods_per_node") or {}
            samples.append({
                "timestamp": float(rec["timestamp"]),
                "nodes": {n: float(nodes.get(n, 0)) for n in NODES},
            })
    if not samples:
        raise FileNotFoundError(f"No pod_distribution.jsonl or controller_telemetry.jsonl found in {arm_dir}")
    return samples


def compute_phase_pod_means(
    arm_dir: Path,
    rows: list[dict[str, Any]],
) -> list[dict[str, float]]:
    """Compute mean Ready pods per node within each phase window."""
    windows = _load_phase_windows(arm_dir, rows)
    samples = _load_pod_samples(arm_dir)
    out: list[dict[str, float]] = []
    for start_ts, end_ts in windows:
        if end_ts > start_ts:
            matched = [s for s in samples if start_ts <= s["timestamp"] <= end_ts]
            if not matched:
                mid = 0.5 * (start_ts + end_ts)
                matched = [min(samples, key=lambda s: abs(s["timestamp"] - mid))]
        else:
            idx = len(out)
            chunk = max(1, len(samples) // max(1, len(windows)))
            matched = samples[idx * chunk : (idx + 1) * chunk] or [samples[-1]]
        means = {
            n: sum(s["nodes"][n] for s in matched) / len(matched)
            for n in NODES
        }
        means["total"] = sum(means.values())
        out.append(means)
    return out


def _weighted_slo_violation_pct(rows: list[dict[str, Any]]) -> float:
    total_attempts = 0
    total_viol = 0
    for r in rows:
        succ = int(float(r.get("success_requests") or 0))
        fail = int(float(r.get("failed_requests") or 0))
        viol = int(float(r.get("ttft_slo_violations") or 0))
        # Use same denominator basis (steady succeeded + non-200 failures counted if desired;
        # summary CSV computes ttft_slo_violation_pct over steady succeeded, track exact steady count here).
        if succ > 0:
            total_attempts += succ
            total_viol += viol
        elif fail > 0:
            total_attempts += fail
            total_viol += fail
    return round((total_viol / total_attempts) * 100.0, 2) if total_attempts else 0.0


def _phase_labels(rows: list[dict[str, Any]]) -> list[str]:
    labels = []
    for idx, r in enumerate(rows, start=1):
        wl = int(float(r["workload_ue"]))
        split = r["split_str"]
        labels.append(f"P{idx}\n{wl} UEs\n({split})")
    return labels


def _hotspot_bands(rows: list[dict[str, Any]]) -> list[tuple[int, int, str]]:
    """Infer contiguous gNB-2 vs gNB-3 dominant bands cleanly for shading."""
    dominants: list[str] = []
    for r in rows:
        parts = str(r["split_str"]).split(":")
        g2, g3 = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (1, 1)
        dominants.append("gNB-2 Hotspot" if g2 >= g3 else "gNB-3 Hotspot")
    bands: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(dominants) + 1):
        if i == len(dominants) or dominants[i] != dominants[start]:
            bands.append((start, i - 1, dominants[start]))
            start = i
    return bands


def _finish_png_and_svg(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    caption: str,
    legend_handles=None,
    legend_labels=None,
    ncol=None,
) -> None:
    """Apply advisor_style layout/legend/caption and export both PNG and SVG."""
    handles, labels = legend_handles, legend_labels
    if handles is None:
        handles, labels = [], []
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            for item, name in zip(h, l):
                if name not in labels:
                    handles.append(item)
                    labels.append(name)
    if handles:
        columns = ncol or min(len(labels), 6)
        rows = (len(labels) + columns - 1) // columns
        if fig.get_layout_engine() is not None and rows > 1:
            fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.73))
        y = (0.875 if rows > 1 else 0.865) if getattr(fig, "_advisor_has_subtitle", False) else 0.91
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, y),
            ncol=columns,
            frameon=False,
            handlelength=2.4,
            columnspacing=1.5,
        )
    fig.text(.012, .015, caption, ha="left", va="bottom", fontsize=10.5, color=style.MUTED)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png")
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)


def plot_ttft_p90(
    out_dir: Path,
    x: list[int],
    labels: list[str],
    bands: list[tuple[int, int, str]],
    base_p90: list[float],
    prop_p90: list[float],
    slo_ms: float,
) -> None:
    fig, ax = style.figure(
        "P90 Time-to-First-Token (TTFT): Baseline vs Proposed",
        subtitle=f"7-phase scaling & mobility sweep (tc = 10 ms one-way cross-node; TTFT SLO = {slo_ms:.0f} ms)",
        panels=1,
    )
    style.shade_bands(ax, bands)
    style.line_pair(ax, x, base_p90, prop_p90)
    ax.set_ylim(0, max([slo_ms * 1.15, *base_p90, *prop_p90]) * 1.08)
    style.reference_line(ax, slo_ms, f"TTFT SLO ({slo_ms:.0f} ms)")
    ax.set_xticks(x, labels)
    ax.set_ylabel("E2E TTFT P90 (ms)")
    ax.set_xlabel("Experiment Phase — Active UEs & (gNB-2 : gNB-3 Split)")
    _finish_png_and_svg(
        fig,
        out_dir,
        "01_ttft_p90_comparison",
        "Baseline: GPU-Util HPA (80%) + mobility-blind scheduler. Proposed: Adaptive Guarded TTFT + SMF mobility + queue guard.",
    )


def plot_slo_violations(
    out_dir: Path,
    x: list[int],
    labels: list[str],
    bands: list[tuple[int, int, str]],
    base_viol: list[float],
    prop_viol: list[float],
    base_overall: float,
    prop_overall: float,
    slo_ms: float,
) -> None:
    fig, ax = style.figure(
        f"TTFT SLO Violation Rate (>{slo_ms:.0f} ms): Baseline vs Proposed",
        subtitle=f"Overall request-weighted violation — Baseline: {base_overall:.1f}% | Proposed: {prop_overall:.1f}%",
        panels=1,
    )
    style.shade_bands(ax, bands)
    style.bar_pair(ax, x, base_viol, prop_viol)
    ymax = max([10.0, *base_viol, *prop_viol]) * 1.28
    ax.set_ylim(0, min(108.0, ymax))
    for i, (bv, pv) in enumerate(zip(base_viol, prop_viol)):
        ax.text(i - 0.19, bv + ymax * 0.015, f"{bv:.1f}%", ha="center", va="bottom", fontsize=9.5, color=style.POLICY[style.BASELINE]["color"])
        ax.text(i + 0.19, pv + ymax * 0.015, f"{pv:.1f}%", ha="center", va="bottom", fontsize=9.5, color=style.POLICY[style.PROPOSED]["color"])
    ax.set_xticks(x, labels)
    ax.set_ylabel("TTFT SLO Violations (%)")
    ax.set_xlabel("Experiment Phase — Active UEs & (gNB-2 : gNB-3 Split)")
    _finish_png_and_svg(
        fig,
        out_dir,
        "02_slo_violation_comparison",
        "Lower is better. Violation rate measures percentage of steady requests exceeding TTFT SLO threshold.",
    )


def plot_pods_distribution(
    out_dir: Path,
    x: list[int],
    labels: list[str],
    bands: list[tuple[int, int, str]],
    base_pods: list[dict[str, float]],
    prop_pods: list[dict[str, float]],
) -> None:
    fig, ax = style.figure(
        "Serving Pod Distribution Across Cluster Nodes",
        subtitle="Mean Ready vLLM replicas per phase stacked by node (Solid = Baseline, Hatched = Proposed)",
        panels=1,
    )
    style.shade_bands(ax, bands)
    base_stack = {n: [p[n] for p in base_pods] for n in NODES}
    prop_stack = {n: [p[n] for p in prop_pods] for n in NODES}
    style.stacked_pair(ax, x, base_stack, prop_stack, style.NODE_COLORS)
    max_pods = max([3.2, *(p["total"] for p in base_pods), *(p["total"] for p in prop_pods)])
    ax.set_ylim(0, max_pods * 1.15)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean Ready vLLM Pods")
    ax.set_xlabel("Experiment Phase — Active UEs & (gNB-2 : gNB-3 Split)")

    legend_handles = [
        Patch(facecolor=style.NODE_COLORS["gnb-2"], edgecolor="white", label="Node: gnb-2 (Edge A)"),
        Patch(facecolor=style.NODE_COLORS["gnb-3"], edgecolor="white", label="Node: gnb-3 (Edge B)"),
        Patch(facecolor=style.NODE_COLORS["core-5g"], edgecolor="white", label="Node: core-5g (Core)"),
        Patch(facecolor="#888888", edgecolor="#222222", label="Left bar: Baseline (Solid)"),
        Patch(facecolor="white", edgecolor="#222222", hatch="///", linewidth=1.5, label="Right bar: Proposed (Hatched)"),
    ]
    _finish_png_and_svg(
        fig,
        out_dir,
        "03_pods_distribution_comparison",
        "Shows replica scaling count and edge affinity shift from gNB-2 hotspot (P1-P4) toward gNB-3 hotspot (P5-P7).",
        legend_handles=legend_handles,
        legend_labels=[h.get_label() for h in legend_handles],
        ncol=3,
    )


def plot_dashboard(
    out_dir: Path,
    x: list[int],
    labels: list[str],
    bands: list[tuple[int, int, str]],
    base_p90: list[float],
    prop_p90: list[float],
    base_viol: list[float],
    prop_viol: list[float],
    base_pods: list[dict[str, float]],
    prop_pods: list[dict[str, float]],
    slo_ms: float,
    base_overall: float,
    prop_overall: float,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 12.2), sharex=True, constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.875), hspace=0.10)
    fig.suptitle(
        "CBR 5G LLM Placement & Autoscaling: Baseline vs Proposed",
        x=0.012,
        y=0.985,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.945,
        f"7 phases (60s/phase), up to 24 UEs, 10 ms one-way cross-node tc delay | Overall SLO Viol: Baseline {base_overall:.1f}% vs Proposed {prop_overall:.1f}%",
        ha="left",
        va="top",
        fontsize=11.5,
        color=style.MUTED,
    )

    # Panel 1: P90 TTFT
    ax1 = axes[0]
    style.shade_bands(ax1, bands)
    style.line_pair(ax1, x, base_p90, prop_p90)
    ax1.set_ylim(0, max([slo_ms * 1.15, *base_p90, *prop_p90]) * 1.12)
    style.reference_line(ax1, slo_ms, f"TTFT SLO ({slo_ms:.0f} ms)")
    ax1.set_ylabel("P90 TTFT (ms)")
    ax1.set_title("(a) End-to-End TTFT P90 Latency", loc="left", fontsize=12.5, fontweight="bold")
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=False, ncol=2)

    # Panel 2: SLO Violation %
    ax2 = axes[1]
    style.shade_bands(ax2, bands)
    style.bar_pair(ax2, x, base_viol, prop_viol)
    ymax2 = max([10.0, *base_viol, *prop_viol]) * 1.22
    ax2.set_ylim(0, min(105.0, ymax2))
    ax2.set_ylabel("SLO Violation (%)")
    ax2.set_title("(b) TTFT SLO Violation Rate", loc="left", fontsize=12.5, fontweight="bold")

    # Panel 3: Pods Distribution
    ax3 = axes[2]
    style.shade_bands(ax3, bands)
    base_stack = {n: [p[n] for p in base_pods] for n in NODES}
    prop_stack = {n: [p[n] for p in prop_pods] for n in NODES}
    style.stacked_pair(ax3, x, base_stack, prop_stack, style.NODE_COLORS)
    max_pods = max([3.2, *(p["total"] for p in base_pods), *(p["total"] for p in prop_pods)])
    ax3.set_ylim(0, max_pods * 1.22)
    ax3.set_ylabel("Mean Ready Pods")
    ax3.set_title("(c) Active Pod Distribution by Node (Left=Baseline Solid, Right=Proposed Hatched)", loc="left", fontsize=12.5, fontweight="bold")
    pod_legend = [
        Patch(facecolor=style.NODE_COLORS["gnb-2"], edgecolor="white", label="gnb-2"),
        Patch(facecolor=style.NODE_COLORS["gnb-3"], edgecolor="white", label="gnb-3"),
        Patch(facecolor=style.NODE_COLORS["core-5g"], edgecolor="white", label="core-5g"),
    ]
    ax3.legend(handles=pod_legend, loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=False, ncol=3)
    ax3.set_xticks(x, labels)
    ax3.set_xlabel("Experiment Phase — Active UEs & (gNB-2 : gNB-3 Split)")

    fig.text(
        0.012,
        0.01,
        "Telemetry source: UE Collector E2E TTFT + Open5GS SMF /pdu-info mobility mapping + Kubernetes pod observer.",
        ha="left",
        va="bottom",
        fontsize=10.5,
        color=style.MUTED,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "04_campaign_summary_dashboard.png")
    fig.savefig(out_dir / "04_campaign_summary_dashboard.svg")
    plt.close(fig)


def write_summary_tables(
    out_dir: Path,
    base_rows: list[dict[str, Any]],
    prop_rows: list[dict[str, Any]],
    base_pods: list[dict[str, float]],
    prop_pods: list[dict[str, float]],
    base_overall_viol: float,
    prop_overall_viol: float,
) -> None:
    phases_out = []
    md_lines = [
        "| Phase | UEs (gNB2:gNB3) | Base TTFT p90 (ms) | Prop TTFT p90 (ms) | Base SLO Viol (%) | Prop SLO Viol (%) | Base Pods (g2/g3/core) | Prop Pods (g2/g3/core) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for idx, (br, pr, bp, pp) in enumerate(zip(base_rows, prop_rows, base_pods, prop_pods), start=1):
        entry = {
            "phase": idx,
            "workload_ue": int(float(pr["workload_ue"])),
            "split": pr["split_str"],
            "baseline_ttft_p90_ms": float(br["ttft_p90_ms"]),
            "proposed_ttft_p90_ms": float(pr["ttft_p90_ms"]),
            "baseline_slo_violation_pct": float(br["ttft_slo_violation_pct"]),
            "proposed_slo_violation_pct": float(pr["ttft_slo_violation_pct"]),
            "baseline_pods": {n: round(bp[n], 2) for n in NODES},
            "proposed_pods": {n: round(pp[n], 2) for n in NODES},
        }
        phases_out.append(entry)
        md_lines.append(
            f"| P{idx} | {entry['workload_ue']} ({entry['split']}) | "
            f"{entry['baseline_ttft_p90_ms']:.1f} | {entry['proposed_ttft_p90_ms']:.1f} | "
            f"{entry['baseline_slo_violation_pct']:.2f}% | {entry['proposed_slo_violation_pct']:.2f}% | "
            f"{bp['gnb-2']:.1f}/{bp['gnb-3']:.1f}/{bp['core-5g']:.1f} | "
            f"{pp['gnb-2']:.1f}/{pp['gnb-3']:.1f}/{pp['core-5g']:.1f} |"
        )

    summary = {
        "overall": {
            "baseline_ttft_slo_violation_pct": base_overall_viol,
            "proposed_ttft_slo_violation_pct": prop_overall_viol,
            "baseline_mean_p90_ms": round(sum(float(r["ttft_p90_ms"]) for r in base_rows) / len(base_rows), 1),
            "proposed_mean_p90_ms": round(sum(float(r["ttft_p90_ms"]) for r in prop_rows) / len(prop_rows), 1),
        },
        "phases": phases_out,
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def generate_plots(
    *,
    baseline_dir: Path,
    proposed_dir: Path,
    out_dir: Path,
) -> Path:
    base_rows = _load_summary_csv(baseline_dir)
    prop_rows = _load_summary_csv(proposed_dir)
    if len(base_rows) != len(prop_rows):
        raise ValueError(f"Phase count mismatch: baseline={len(base_rows)} vs proposed={len(prop_rows)}")

    base_pods = compute_phase_pod_means(baseline_dir, base_rows)
    prop_pods = compute_phase_pod_means(proposed_dir, prop_rows)

    x = list(range(len(prop_rows)))
    labels = _phase_labels(prop_rows)
    bands = _hotspot_bands(prop_rows)
    slo_ms = float(prop_rows[0].get("ttft_slo_threshold_ms") or 1000.0)

    base_p90 = [float(r["ttft_p90_ms"]) for r in base_rows]
    prop_p90 = [float(r["ttft_p90_ms"]) for r in prop_rows]
    base_viol = [float(r["ttft_slo_violation_pct"]) for r in base_rows]
    prop_viol = [float(r["ttft_slo_violation_pct"]) for r in prop_rows]
    base_overall = _weighted_slo_violation_pct(base_rows)
    prop_overall = _weighted_slo_violation_pct(prop_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_ttft_p90(out_dir, x, labels, bands, base_p90, prop_p90, slo_ms)
    plot_slo_violations(out_dir, x, labels, bands, base_viol, prop_viol, base_overall, prop_overall, slo_ms)
    plot_pods_distribution(out_dir, x, labels, bands, base_pods, prop_pods)
    plot_dashboard(
        out_dir,
        x,
        labels,
        bands,
        base_p90,
        prop_p90,
        base_viol,
        prop_viol,
        base_pods,
        prop_pods,
        slo_ms,
        base_overall,
        prop_overall,
    )
    write_summary_tables(out_dir, base_rows, prop_rows, base_pods, prop_pods, base_overall, prop_overall)
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="Campaign run directory containing proposed/ and baseline/")
    p.add_argument("--baseline", type=Path, help="Explicit baseline arm directory")
    p.add_argument("--proposed", type=Path, help="Explicit proposed arm directory")
    p.add_argument("--out-dir", type=Path, help="Output directory for plots (default: <run-dir>/plots)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir:
        baseline_dir = args.baseline or (args.run_dir / "baseline")
        proposed_dir = args.proposed or (args.run_dir / "proposed")
        out_dir = args.out_dir or (args.run_dir / "plots")
    else:
        if not (args.baseline and args.proposed and args.out_dir):
            raise SystemExit("Provide --run-dir or all of --baseline, --proposed, --out-dir")
        baseline_dir = args.baseline
        proposed_dir = args.proposed
        out_dir = args.out_dir

    dest = generate_plots(baseline_dir=baseline_dir, proposed_dir=proposed_dir, out_dir=out_dir)
    print(f"Generated CBR campaign plots in: {dest}")


if __name__ == "__main__":
    main()
