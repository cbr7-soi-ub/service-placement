#!/usr/bin/env python3
"""Plot fixed-eight-UE, five-phase placement evidence without dropping failures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = ("baseline", "proposed")
LABELS_8_5 = ["P0 7:1", "P1 6:2", "P2 4:4", "P3 2:6", "P4 1:7"]
LABELS_16_5 = ["P0 14:2", "P1 12:4", "P2 8:8", "P3 4:12", "P4 2:14"]
LABELS_16_7 = ["P0 14:2", "P1 12:4", "P2 10:6", "P3 8:8", "P4 6:10", "P5 4:12", "P6 2:14"]
LABELS = LABELS_8_5
COLORS = {"baseline": "#0072B2", "proposed": "#D55E00"}
NODES = {"core-5g": 0, "gnb-2": 1, "gnb-3": 2}

def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def one(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"{directory}: expected one {pattern}, found {len(paths)}")
    return paths[0]


def percentile(values, fraction=0.9):
    if not values:
        return float("nan")
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)


def save(fig, output, name):
    for extension in ("svg", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def curve(ax, condition, values, label=None, color=None, marker=None):
    m = marker if marker is not None else ("o" if condition == "baseline" else "s")
    ax.plot(range(len(values)), values, color=color or COLORS[condition],
            linestyle="--" if condition == "baseline" else "-", marker=m,
            label=label or condition.title(), linewidth=1.8, markersize=5.5)
    ax.set_xticks(range(len(values)), LABELS)
    ax.grid(alpha=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    root = args.campaign
    output = root / "plots"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    summaries, requests, windows, diagnostics = {}, {}, {}, {}
    phase_dirs = sorted((root / "baseline").glob("phase_*"))
    n_phases = len(phase_dirs)
    for condition in CONDITIONS:
        summaries[condition], requests[condition], windows[condition], diagnostics[condition] = [], [], [], []
        for index in range(n_phases):
            directory = root / condition / f"phase_{index:02d}"
            summary = json.loads((directory / "unified_benchmark_summary.json").read_text())["phases"]
            if len(summary) != 1 or summary[0]["workload_ue"] not in (8, 16):
                raise ValueError(f"{directory}: expected one 8-or-16-UE phase")
            summaries[condition].append(summary[0])
            events = records(one(directory, "phases_*.jsonl"))
            start = next(r for r in events if r["event"] == "phase_started")
            drained = next(r for r in events if r["event"] == "phase_drained")
            wl = summary[0]["workload_ue"]
            if n_phases == 7:
                expected_alloc = ((14, 2), (12, 4), (10, 6), (8, 8), (6, 10), (4, 12), (2, 14))
            elif wl == 8:
                expected_alloc = ((7, 1), (6, 2), (4, 4), (2, 6), (1, 7))
            else:
                expected_alloc = ((14, 2), (12, 4), (8, 8), (4, 12), (2, 14))
            if (len(start["gnb2_tuns"]), len(start["gnb3_tuns"])) != expected_alloc[index]:
                raise ValueError(f"{directory}: unexpected actual UE allocation")
            windows[condition].append((start["timestamp"], drained["generation_end_time"]))
            measured = [r for r in records(one(directory, "requests_*.jsonl"))
                        if r.get("phase") == "single_split" and not r.get("is_warmup")]
            requests[condition].append(measured)
            ping = records(one(directory, "network_samples_*.jsonl"))
            per_site = {}
            for site, prefix in (("gnb-2", "10.63."), ("gnb-3", "10.64.")):
                valid = [r for r in measured if r.get("target_gnb") == site and r.get("success")]
                residual = [r["rtt_ms"] - r["server_ttft_ms"] - r["server_queue_ms"] - r["server_gen_ms"]
                            for r in valid if all(r.get(k, 0) > 0 for k in ("server_ttft_ms", "server_gen_ms"))]
                probes = [r["rtt_ms"] for r in ping if r.get("source_ip", "").startswith(prefix)
                          and not r.get("loss") and r.get("rtt_ms") is not None]
                per_site[site] = {"valid_requests": len(valid), "ttft_p90_ms": percentile([r["ttft_ms"] for r in valid]),
                                  "icmp_p90_ms": percentile(probes), "icmp_samples": len(probes),
                                  "residual_samples": len(residual), "outside_vllm_median_ms": median(residual) if residual else None}
            diagnostics[condition].append(per_site)
    global LABELS
    if n_phases == 7:
        LABELS = LABELS_16_7
    elif any(s[0]["workload_ue"] == 16 for s in summaries.values()):
        LABELS = LABELS_16_5
    else:
        LABELS = LABELS_8_5

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    for ax, field, title, unit in zip(axes.flat,
            ("all_attempt_joint_attainment_pct", "goodput_slo_rps", "rtt_p90_ms", "failed_requests"),
            ("Joint SLO attainment — all attempts", "SLO-goodput — full phase including drain", "Response p90 — valid responses only", "Failed measured requests"),
            ("%", "responses/s", "ms", "requests")):
        for condition in CONDITIONS:
            curve(ax, condition, [r[field] for r in summaries[condition]])
        ax.set(title=title, ylabel=unit)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=min(ymin, 0) if field in ("goodput_slo_rps", "failed_requests") else ymin,
                    top=ymax + max(0.1, (ymax - ymin) * 0.12))
    axes[0, 0].axhline(90, color="#777777", linestyle=":", label="90% target")
    axes[1, 0].axhline(3000, color="#777777", linestyle=":")
    camp_str = str(root).lower()
    if "static_gnb2" in camp_str or "16ue" in camp_str:
        b_lbl = "Baseline (Static gnb-2) — Dashed"
        p_lbl = "Proposed (Dynamic Mobility) — Solid"
    elif "tc20" in camp_str:
        b_lbl = "Baseline (Default Scheduler) — Dashed"
        p_lbl = "Proposed (Mobility Controller) — Solid"
    else:
        b_lbl = "Baseline — Dashed"
        p_lbl = "Proposed — Solid"
    leg_handles = [
        plt.Line2D([0], [0], color=COLORS["baseline"], linestyle="--", marker="o", linewidth=1.8, label=b_lbl),
        plt.Line2D([0], [0], color=COLORS["proposed"], linestyle="-", marker="s", linewidth=1.8, label=p_lbl),
    ]
    fig.legend(leg_handles, [b_lbl, p_lbl], loc="outside lower center", ncol=2,
               frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, fontsize=10.5)
    wl = summaries["baseline"][0]["workload_ue"]
    fig.suptitle(f"Single-replica mobility policy comparison | {wl} UEs | {n_phases} traffic phases",
                 fontsize=12)
    save(fig, output, "policy-comparison")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for ax, condition in zip(axes, CONDITIONS):
        telemetry = records(root / condition / "controller/telemetry.jsonl")
        origin = windows[condition][0][0]
        placement_times, placement_nodes = [], []
        for row in telemetry:
            if row["timestamp"] < origin:
                continue
            for node in row.get("actual_pod_nodes", []):
                if node in NODES:
                    placement_times.append(row["timestamp"] - origin)
                    placement_nodes.append(NODES[node])
                    ready = row.get("ready_replicas", 0) > 0 and row.get("pending_replicas", 0) == 0
                    ax.scatter((row["timestamp"] - origin), NODES[node], s=12,
                               facecolors=COLORS[condition] if ready else "none", edgecolors=COLORS[condition])
        ax.step(placement_times, placement_nodes, where="post", color=COLORS[condition],
                linestyle="--" if condition == "baseline" else "-", linewidth=1.2, zorder=0)
        for index, (start, end) in enumerate(windows[condition]):
            ax.axvspan(start - origin, end - origin, alpha=0.05, color=COLORS[condition])
            ax.text((start + end) / 2 - origin, 2.38, LABELS[index], ha="center", fontsize=9)
        ax.set(yticks=list(NODES.values()), yticklabels=list(NODES), ylim=(-0.35, 2.7),
               title=f"{condition.title()}: sampled actual pod placement (filled = Ready; hollow = starting)",
               xlabel="Seconds since this condition's first phase; gaps include UE reallocation and readiness")
        ax.grid(alpha=0.2)
    fig.suptitle("Placement over time — separate condition-relative axes, not paired wall clocks")
    save(fig, output, "placement-timeline")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), layout="constrained")
    for ax, field, title in zip(axes, ("ttft_p90_ms", "icmp_p90_ms", "outside_vllm_median_ms"),
            ("Client TTFT p90 by ingress gNB — valid requests", "UE-to-ingress ICMP p90 — not the backend path", "Median response time outside reported vLLM queue/prefill/decode — derived, not pure network latency")):
        for condition in CONDITIONS:
            for site, color, marker in (("gnb-2", "#0072B2", "o"), ("gnb-3", "#D55E00", "s")):
                curve(ax, condition, [d[site][field] for d in diagnostics[condition]],
                      label=f"{condition.title()}: {site}", color=color, marker=marker)
        ax.set(title=title, ylabel="ms")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=max(0, ymin - (ymax - ymin) * 0.05), top=ymax + (ymax - ymin) * 0.12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.suptitle("Network/timing diagnostics | color = ingress; dashed baseline, solid proposed",
                 fontsize=12, y=1.02)
    save(fig, output, "network-timing")
    (output / "source-summary.json").write_text(json.dumps({"summaries": summaries, "diagnostics": diagnostics}, indent=2) + "\n")
    print(f"Wrote three paired figures (SVG and PNG) and source-summary.json to {output}")


if __name__ == "__main__":
    main()
