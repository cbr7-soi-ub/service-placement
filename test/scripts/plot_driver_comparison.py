#!/usr/bin/env python3
"""Compare untreated static locality controls across driver versions (580 vs 595 on core)."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_static_locality import NODES, SITES, RATIOS, save

def ingress(root):
    with (root/'plots/request-analysis/per-ingress.csv').open() as f:
        return {(r['node'],int(r['phase']),r['ingress']):r for r in csv.DictReader(f)}

def summary(root):
    return json.loads((root/'plots/source-summary.json').read_text())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True, help="Driver 595 run path")
    p.add_argument('--reference', type=Path, required=True, help="Driver 580 baseline run path")
    a = p.parse_args()

    sources = [
        (a.reference, 'Core Driver 580 (initial untreated)', '--', '#777777', 'o'),
        (a.campaign, 'Core Driver 595 (aligned untreated)', '-', '#0072B2', 's'),
    ]

    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 10})
    out = a.campaign / 'plots'
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1: 3-column (core-5g, gnb-2, gnb-3) x 3-row (Decode Mean, RTT p90, TTFT p90)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), layout='constrained')
    for root, label, style, color, marker in sources:
        rows = ingress(root)
        data = summary(root)
        for c, node in enumerate(NODES):
            # Row 0: decode generation time (average of the two ingresses)
            decode_vals = [
                0.5 * (float(rows[node, i, SITES[0]]['decode_mean_ms']) + float(rows[node, i, SITES[1]]['decode_mean_ms']))
                for i in range(5)
            ]
            axes[0, c].plot(range(5), decode_vals, linestyle=style, marker=marker, color=color, label=label)

            # Row 1: Aggregate RTT p90
            rtt_vals = [s['rtt_p90_ms'] for s in data[node]]
            axes[1, c].plot(range(5), rtt_vals, linestyle=style, marker=marker, color=color, label=label)

            # Row 2: Aggregate TTFT p90
            ttft_vals = [s['ttft_p90_ms'] for s in data[node]]
            axes[2, c].plot(range(5), ttft_vals, linestyle=style, marker=marker, color=color, label=label)

    row_titles = [
        ('Reported Generation Time (Mean)', 'ms'),
        ('Aggregate Response RTT p90', 'ms'),
        ('Client TTFT p90 (valid responses)', 'ms'),
    ]
    for c, node in enumerate(NODES):
        for r, (title, unit) in enumerate(row_titles):
            ax = axes[r, c]
            ax.set(title=f'{node}\n{title}', ylabel=unit, xlabel='UE allocation gNB2:gNB3', xticks=range(5), xticklabels=RATIOS)
            ax.grid(alpha=0.2)
            if r == 0:
                ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.20))

    fig.suptitle('Driver Alignment Impact on Untreated Static Controls\nDashed: Core driver 580 | Solid: Core driver 595 (both edge nodes remained 595 throughout)\nSame 8 UEs, 120s per phase, identical candidate image and 256-token workload')
    save(fig, out, 'driver-alignment-comparison')

    # Figure 2: Locality contrast comparison (gnb-2 and gnb-3)
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for root, label, style, color, marker in sources:
        rows = ingress(root)
        for ax, node in zip(axes2, ('gnb-2', 'gnb-3')):
            remote = next(x for x in SITES if x != node)
            diffs = [float(rows[node, i, remote]['ttft_median_ms']) - float(rows[node, i, node]['ttft_median_ms']) for i in range(5)]
            ax.plot(range(5), diffs, linestyle=style, marker=marker, color=color, label=label)

    for ax, node in zip(axes2, ('gnb-2', 'gnb-3')):
        ax.axhline(0, color='#777777', linewidth=0.8, linestyle=':')
        ax.set(title=f'Backend {node}', ylabel='Remote minus local median client TTFT (ms)', xlabel='UE allocation gNB2:gNB3', xticks=range(5), xticklabels=RATIOS)
        ax.grid(alpha=0.2)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.28))

    fig2.suptitle('Untreated Within-Backend Locality Contrast by Driver Condition\nPositive favors local ingress; values hover near zero in both untreated runs (no artificial delay)')
    save(fig2, out, 'locality-contrast-driver-comparison')
    print('Wrote driver-alignment-comparison and locality-contrast-driver-comparison (SVG & PNG).')

if __name__ == '__main__':
    main()
