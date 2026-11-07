#!/usr/bin/env python3
"""Plot P50 and P90 TTFT in a clean two-panel figure without annotations."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_static_locality import NODES, RATIOS, save

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True, help="Path to experiment campaign directory")
    a = p.parse_args()

    summary_file = a.campaign / 'plots' / 'source-summary.json'
    if not summary_file.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_file}")
    data = json.loads(summary_file.read_text())

    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 11})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.8), layout='constrained', sharey=True)

    colors = {'core-5g': '#777777', 'gnb-2': '#0072B2', 'gnb-3': '#D55E00'}
    markers = {'core-5g': '^', 'gnb-2': 'o', 'gnb-3': 's'}

    lines = []
    for node in NODES:
        p50 = [s['ttft_p50_ms'] for s in data[node]]
        p90 = [s['ttft_p90_ms'] for s in data[node]]

        l, = ax1.plot(range(5), p50, marker=markers[node], color=colors[node],
                      linewidth=2.0, markersize=7, label=f"Serving Node: {node}")
        ax2.plot(range(5), p90, marker=markers[node], color=colors[node],
                 linewidth=2.0, markersize=7, label=f"Serving Node: {node}")
        lines.append(l)

    ax1.set(title='Client TTFT P50 (Median)',
            ylabel='Client TTFT (ms)',
            xlabel='UE Traffic Allocation (gNB2 : gNB3)',
            xticks=range(5),
            xticklabels=RATIOS)
    ax1.grid(True, linestyle='--', alpha=0.25)

    ax2.set(title='Client TTFT P90 (Tail)',
            ylabel='Client TTFT (ms)',
            xlabel='UE Traffic Allocation (gNB2 : gNB3)',
            xticks=range(5),
            xticklabels=RATIOS)
    ax2.grid(True, linestyle='--', alpha=0.25)

    # Headroom to avoid crowding borders
    y_min, y_max = ax1.get_ylim()
    ax1.set_ylim(bottom=max(0, y_min - 8), top=y_max + 14)

    # Unified legend outside axes to avoid any overlap
    fig.legend(lines, [f"Backend: {n}" for n in NODES],
               loc='outside lower center', ncol=3,
               frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=10.5)

    fig.suptitle('Client Time-To-First-Token (TTFT) Across Ingress Allocations\n(+40ms Remote Cross-Node Delay | Non-Eager CUDA Graphs)',
                 fontsize=12)
    out = a.campaign / 'plots'
    save(fig, out, 'ttft-p50-p90-two-panel')
    print(f"Saved ttft-p50-p90-two-panel.svg and .png in {out}")

if __name__ == '__main__':
    main()
