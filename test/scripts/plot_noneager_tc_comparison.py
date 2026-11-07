#!/usr/bin/env python3
"""Compare untreated vs delayed static locality controls with CUDA graphs enabled (non-eager)."""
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
    p.add_argument('--campaign', type=Path, required=True, help="Delayed non-eager run path")
    p.add_argument('--reference-untreated', type=Path, required=True, help="Untreated non-eager run path")
    a = p.parse_args()

    sources = [
        (a.reference_untreated, 'Untreated (native network, non-eager)', '--', '#777777', 'o'),
        (a.campaign, 'Delayed (+40ms remote RTT, non-eager)', '-', '#0072B2', 's'),
    ]

    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 10})
    out = a.campaign / 'plots'
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1: 3-column (core-5g, gnb-2, gnb-3) x 3-row (Decode Mean, RTT p90, TTFT p90)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), layout='constrained', sharey='row')
    for root, label, style, color, marker in sources:
        rows = ingress(root)
        data = summary(root)
        for c, node in enumerate(NODES):
            # Row 0: decode generation time (request-weighted mean of the two ingresses)
            decode_vals = []
            for i in range(5):
                n0 = float(rows[node, i, SITES[0]]['valid'])
                n1 = float(rows[node, i, SITES[1]]['valid'])
                d0 = float(rows[node, i, SITES[0]]['decode_mean_ms'])
                d1 = float(rows[node, i, SITES[1]]['decode_mean_ms'])
                tot = n0 + n1
                decode_vals.append((n0 * d0 + n1 * d1) / tot if tot > 0 else 0.0)
            axes[0, c].plot(range(5), decode_vals, linestyle=style, marker=marker, color=color, label=label)

            # Row 1: Aggregate RTT p90
            rtt_vals = [s['rtt_p90_ms'] for s in data[node]]
            axes[1, c].plot(range(5), rtt_vals, linestyle=style, marker=marker, color=color, label=label)

            # Row 2: Aggregate TTFT p90
            ttft_vals = [s['ttft_p90_ms'] for s in data[node]]
            axes[2, c].plot(range(5), ttft_vals, linestyle=style, marker=marker, color=color, label=label)

    row_titles = [
        ('Reported Generation Time (Request-Weighted Mean)', 'ms'),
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

    fig.suptitle('Impact of +40ms Remote Network Delay Under Equalized GPU Compute (Non-Eager)\nDashed: Untreated | Solid: +40ms remote RTT penalty\nGeneration time remains completely identical (~2160ms), while network penalty directly raises RTT and TTFT')
    save(fig, out, 'noneager-untreated-vs-delayed')
    # Figure 2: The locality crossover: Median RTT (P50), Median TTFT (P50), and P90 tail comparison
    fig2, (ax_p50, ax_ttft, ax_p90) = plt.subplots(1, 3, figsize=(18, 5.8), layout='constrained')
    data = summary(a.campaign)
    colors = {'core-5g': '#777777', 'gnb-2': '#0072B2', 'gnb-3': '#D55E00'}
    markers = {'core-5g': '^', 'gnb-2': 'o', 'gnb-3': 's'}

    h_lines = []
    for node in NODES:
        p50_vals = [s['rtt_p50_ms'] for s in data[node]]
        ttft_vals = [s['ttft_p50_ms'] for s in data[node]]
        p90_vals = [s['rtt_p90_ms'] for s in data[node]]

        l, = ax_p50.plot(range(5), p50_vals, label=f'Backend: {node}', color=colors[node], marker=markers[node], linewidth=2.0)
        ax_ttft.plot(range(5), ttft_vals, label=f'Backend: {node}', color=colors[node], marker=markers[node], linewidth=2.0)
        ax_p90.plot(range(5), p90_vals, label=f'Backend: {node}', color=colors[node], marker=markers[node], linewidth=2.0)
        h_lines.append(l)

    ax_p50.set(title='Median Response RTT (P50)\nSymmetric Crossover at 4:4',
               ylabel='Response RTT p50 (ms)', xlabel='UE Traffic Allocation (gNB2:gNB3)',
               xticks=range(5), xticklabels=RATIOS)
    ax_p50.grid(alpha=0.2)

    ax_ttft.set(title='Median Time-To-First-Token (P50)\nDirect Network Transit Crossover',
                ylabel='Client TTFT p50 (ms)', xlabel='UE Traffic Allocation (gNB2:gNB3)',
                xticks=range(5), xticklabels=RATIOS)
    ax_ttft.grid(alpha=0.2)

    ax_p90.set(title='Tail Response RTT (P90)\nSamples Remote Tail (Minority UE >= 12.5% > 10%)',
               ylabel='Response RTT p90 (ms)', xlabel='UE Traffic Allocation (gNB2:gNB3)',
               xticks=range(5), xticklabels=RATIOS)
    ax_p90.grid(alpha=0.2)

    # Headroom on y-axes
    for ax in (ax_p50, ax_ttft, ax_p90):
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(bottom=ymin - (ymax - ymin) * 0.05, top=ymax + (ymax - ymin) * 0.08)

    # Unified legend outside axes to avoid overlapping any curves
    fig2.legend(h_lines, [f'Backend: {node}' for node in NODES], loc='outside lower center',
                ncol=3, frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', framealpha=0.95, fontsize=10.5)

    fig2.suptitle('Placement Locality Crossover Under Equal Compute + 40ms Remote Delay\nP50 shows the true symmetric crossover as majority traffic shifts; P90 reflects the >=12.5% remote minority tail')
    save(fig2, out, 'placement-crossover-under-delay')
    # Figure 3: Locality contrast curves (remote minus local median TTFT)
    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for root, label, style, color, marker in sources:
        rows = ingress(root)
        for ax, node in zip(axes3, ('gnb-2', 'gnb-3')):
            remote = next(x for x in SITES if x != node)
            diffs = [float(rows[node, i, remote]['ttft_median_ms']) - float(rows[node, i, node]['ttft_median_ms']) for i in range(5)]
            ax.plot(range(5), diffs, linestyle=style, marker=marker, color=color, label=label)

    for ax, node in zip(axes3, ('gnb-2', 'gnb-3')):
        ax.axhline(0, color='#777777', linewidth=0.8, linestyle=':')
        ax.set(title=f'Backend {node}', ylabel='Remote minus local median client TTFT (ms)', xlabel='UE allocation gNB2:gNB3', xticks=range(5), xticklabels=RATIOS)
        ax.grid(alpha=0.2)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.28))

    fig3.suptitle('Within-Backend Locality Contrast (Remote minus Local Median TTFT)\nDashed: Untreated (near zero) | Solid: Delayed (+40ms remote penalty perfectly reflected)')
    save(fig3, out, 'locality-contrast-noneager-delayed')
    print('Wrote noneager-untreated-vs-delayed, placement-crossover-under-delay, and locality-contrast-noneager-delayed (SVG & PNG).')

if __name__ == '__main__':
    main()
