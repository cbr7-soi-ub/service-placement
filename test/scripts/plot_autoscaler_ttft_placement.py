#!/usr/bin/env python3
"""Plot matched TTFT percentiles and sampled Ready-pod placement by phase."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SEQUENCE = (2, 8, 16, 32, 50, 32, 16, 8, 2)
NODES = ('gnb-2', 'gnb-3', 'core-5g')
POLICIES = (('KEDA baseline', '--'), ('Adaptive guarded TTFT', '-'))


def load_summary(directory: Path):
    with (directory / 'unified_benchmark_summary.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if tuple(int(row['workload_ue']) for row in rows) != SEQUENCE:
        raise ValueError(f'{directory}: unexpected summary phase order')
    return rows


def load_placement(directory: Path):
    indexed = {}
    for path in directory.glob('resources_*.jsonl'):
        match = re.match(r'^resources_(?:baseline|proposed)_\d+_(\d+)_', path.name)
        if not match:
            raise ValueError(f'Unexpected resource filename: {path}')
        index = int(match.group(1))
        if index in indexed:
            raise ValueError(f'Duplicate phase index {index} in {directory}')
        indexed[index] = path
    if sorted(indexed) != list(range(len(SEQUENCE))):
        raise ValueError(f'{directory}: expected exactly nine indexed resource files')
    result = []
    for index in range(len(SEQUENCE)):
        path = indexed[index]
        with path.open(encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        samples = []
        for row in records:
            if int(row['phase']['workload_ue']) != SEQUENCE[index]:
                raise ValueError(f'{path}: workload does not match phase order')
            observer = row.get('observer', {})
            pods = observer.get('pods')
            if observer.get('errors', {}).get('pods') or not isinstance(pods, list) or not pods:
                continue
            counts = collections.Counter()
            for pod in pods:
                if pod.get('ready') and not pod.get('deleting') and pod.get('phase') == 'Running':
                    node = pod.get('node')
                    if node not in NODES:
                        raise ValueError(f'{path}: unexpected Ready-pod node {node!r}')
                    counts[node] += 1
            samples.append(counts)
        if len(samples) != len(records) or not samples:
            raise ValueError(f'{path}: missing or invalid pod inventory; refusing to infer zero')
        means = {node: sum(c[node] for c in samples) / len(samples) for node in NODES}
        means['total'] = sum(means.values())
        result.append({'phase': index + 1, 'ues': SEQUENCE[index], 'samples': len(samples), **means})
    return result


def save(fig, destination):
    fig.savefig(destination.with_suffix('.svg'), format='svg')
    fig.savefig(destination.with_suffix('.png'), dpi=180)
    plt.close(fig)


def format_phase_axis(ax):
    ax.set_xticks(range(1, 10), [str(n) for n in SEQUENCE])
    ax.set_xlabel('Concurrent UEs (ramp order)')
    ax.grid(alpha=0.25)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--proposed', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()
    summaries = [load_summary(args.baseline), load_summary(args.proposed)]
    placement = [load_placement(args.baseline), load_placement(args.proposed)]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    labels = ('KEDA baseline', 'Adaptive guarded TTFT')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True, sharex=True)
    for ax, (field, title) in zip(axes, (('ttft_p50_ms', 'TTFT P50'), ('ttft_p90_ms', 'TTFT P90'))):
        for rows, (name, style), color, marker in zip(summaries, POLICIES, ('#0072B2', '#D55E00'), ('o', 's')):
            ax.plot(range(1, 10), [float(r[field]) for r in rows], linestyle=style,
                    color=color, marker=marker, linewidth=2, label=name)
        ax.axhline(1000, color='#777777', linestyle=':', label='TTFT SLO: 1000 ms')
        ax.set_title(title)
        ax.set_ylabel('TTFT (ms)')
        ax.set_ylim(bottom=0)
        format_phase_axis(ax)
        ax.legend(fontsize=9)
    fig.suptitle('Matched autoscaling pilot: TTFT by ordered phase\nOne fixed-order pair; KEDA lacked an independent health observer')
    save(fig, args.out_dir / 'paired_ttft_p50_p90')

    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    colors = {'gnb-2': '#0072B2', 'gnb-3': '#D55E00', 'core-5g': '#009E73'}
    width = 0.35
    for rows, offset, hatch in zip(placement, (-width / 2, width / 2), ('///', None)):
        bottom = [0.0] * len(SEQUENCE)
        for node in NODES:
            values = [row[node] for row in rows]
            ax.bar([i + offset for i in range(1, 10)], values, width=width,
                   bottom=bottom, color=colors[node], edgecolor='#333333',
                   linewidth=0.5, hatch=hatch)
            bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_ylabel('Mean sampled Ready pods')
    ax.set_ylim(bottom=0)
    format_phase_axis(ax)
    handles = [Patch(facecolor=colors[node], edgecolor='#333333', label=node) for node in NODES]
    handles += [Patch(facecolor='white', edgecolor='#333333', hatch='///', label='KEDA baseline'),
                Patch(facecolor='white', edgecolor='#333333', label='Adaptive guarded TTFT')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.18),
              ncol=5, frameon=False)
    fig.suptitle('Ready-pod placement across the ordered UE ramp\n'
                 'Bars show the mean across phase inventory samples')
    save(fig, args.out_dir / 'paired_pod_placement')

    with (args.out_dir / 'placement_phase_samples.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=('policy', 'phase', 'ues', 'samples', 'total', *NODES))
        writer.writeheader()
        for policy, rows in zip(labels, placement):
            writer.writerows({'policy': policy, **row} for row in rows)
    for policy, rows in zip(labels, placement):
        print(f'{policy}: summary rows={len(rows)}, phase order={[r["ues"] for r in rows]}, '
              f'placement sample counts={[r["samples"] for r in rows]}')
    print(f'Wrote figures and placement data to {args.out_dir}')


if __name__ == '__main__':
    main()
