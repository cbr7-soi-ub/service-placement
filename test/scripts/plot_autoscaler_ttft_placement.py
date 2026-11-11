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

DEFAULT_SEQUENCE = (2, 8, 16, 32, 50, 32, 16, 8, 2)
NODES = ('gnb-2', 'gnb-3', 'core-5g')
POLICIES = (('KEDA baseline', '--'), ('Adaptive guarded TTFT', '-'))


def parse_sequence(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    return tuple(int(x.strip()) for x in raw.split(',') if x.strip())


def load_summary(directory: Path, expected_sequence=None):
    with (directory / 'unified_benchmark_summary.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if expected_sequence is not None and len(rows) >= len(expected_sequence):
        rows = rows[:len(expected_sequence)]
    observed = tuple(int(row['workload_ue']) for row in rows)
    if expected_sequence is not None and observed != tuple(expected_sequence):
        raise ValueError(f'{directory}: expected sequence {expected_sequence}, got {observed}')
    return rows, observed

def load_placement(directory: Path, sequence: tuple[int, ...]):
    indexed = {}
    for path in directory.glob('resources_*.jsonl'):
        match = re.match(r'^resources_(?:baseline|proposed)_\d+_(\d+)_', path.name)
        if not match:
            raise ValueError(f'Unexpected resource filename: {path}')
        index = int(match.group(1))
        if index in indexed:
            raise ValueError(f'Duplicate phase index {index} in {directory}')
        indexed[index] = path
    if not all(i in indexed for i in range(len(sequence))):
        raise ValueError(f'{directory}: expected resource files for indices 0..{len(sequence)-1}, found {sorted(indexed)}')
    result = []
    for index in range(len(sequence)):
        path = indexed[index]
        with path.open(encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        samples = []
        for row in records:
            if int(row['phase']['workload_ue']) != sequence[index]:
                raise ValueError(f'{path}: workload {row["phase"]["workload_ue"]} does not match phase order {sequence[index]}')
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
        result.append({'phase': index + 1, 'ues': sequence[index], 'samples': len(samples), **means})
    return result


def save(fig, destination):
    fig.savefig(destination.with_suffix('.svg'), format='svg')
    fig.savefig(destination.with_suffix('.png'), dpi=180)
    plt.close(fig)


def format_phase_axis(ax, sequence: tuple[int, ...]):
    ax.set_xticks(range(1, len(sequence) + 1), [str(n) for n in sequence])
    ax.set_xlabel('Concurrent UEs (ramp order)')
    ax.grid(alpha=0.25)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--proposed', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--sequence', default=None,
                   help='Expected comma-separated workload sequence (auto-detected if omitted)')
    args = p.parse_args()
    expected_seq = parse_sequence(args.sequence)
    base_rows, base_seq = load_summary(args.baseline, expected_seq)
    prop_rows, prop_seq = load_summary(args.proposed, expected_seq or base_seq)
    if base_seq != prop_seq:
        raise ValueError(f'Workload sequence mismatch: baseline {base_seq} vs proposed {prop_seq}')
    sequence = expected_seq or base_seq
    summaries = [base_rows, prop_rows]
    placement = [load_placement(args.baseline, sequence), load_placement(args.proposed, sequence)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    labels = ('KEDA baseline', 'Adaptive guarded TTFT')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True, sharex=True)
    for ax, (field, title) in zip(axes, (('ttft_p50_ms', 'TTFT P50'), ('ttft_p90_ms', 'TTFT P90'))):
        for rows, (name, style), color, marker in zip(summaries, POLICIES, ('#0072B2', '#D55E00'), ('o', 's')):
            ax.plot(range(1, len(sequence) + 1), [float(r[field]) for r in rows], linestyle=style,
                    color=color, marker=marker, linewidth=2, label=name)
        ax.axhline(1000, color='#777777', linestyle=':', label='TTFT SLO: 1000 ms')
        ax.set_title(title)
        ax.set_ylabel('TTFT (ms)')
        ax.set_ylim(bottom=0)
        format_phase_axis(ax, sequence)
        ax.legend(fontsize=9)
    fig.suptitle('Matched autoscaling pilot: TTFT by ordered phase\nOne fixed-order pair; both arms monitored by independent health observers')
    save(fig, args.out_dir / 'paired_ttft_p50_p90')

    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    colors = {'gnb-2': '#0072B2', 'gnb-3': '#D55E00', 'core-5g': '#009E73'}
    width = 0.35
    for rows, offset, hatch in zip(placement, (-width / 2, width / 2), ('///', None)):
        bottom = [0.0] * len(sequence)
        for node in NODES:
            values = [row[node] for row in rows]
            ax.bar([i + offset for i in range(1, len(sequence) + 1)], values, width=width,
                   bottom=bottom, color=colors[node], edgecolor='#333333',
                   linewidth=0.5, hatch=hatch)
            bottom = [a + b for a, b in zip(bottom, values)]
    ax.set_ylabel('Mean sampled Ready pods')
    ax.set_ylim(bottom=0)
    format_phase_axis(ax, sequence)
    handles = [Patch(facecolor=colors[node], edgecolor='#333333', label=node) for node in NODES]
    handles += [Patch(facecolor='white', edgecolor='#333333', hatch='///', label='KEDA baseline'),
                Patch(facecolor='white', edgecolor='#333333', label='Adaptive guarded TTFT')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.18),
              ncol=5, frameon=False)
    fig.suptitle('Ready-pod placement across the ordered UE ramp\n'
                 'Bars show the mean across phase inventory samples')
    save(fig, args.out_dir / 'paired_pod_placement')

    # Compute resource accounting metrics across phases
    resource_summary = []
    for policy_name, p_rows, s_rows in zip(labels, placement, summaries):
        tot_req = sum(int(r.get('total_requests', 0)) for r in s_rows)
        succ_req = sum(int(r.get('success_requests', 0)) for r in s_rows)
        fail_req = sum(int(r.get('failed_requests', 0)) for r in s_rows)
        goodput_req = sum(int(r.get('goodput_slo_requests', 0)) for r in s_rows)
        duration_s = sum(float(r.get('duration_s', 300.0)) for r in s_rows)
        rep_sec = sum(float(pr['total']) * float(sr.get('duration_s', 300.0)) for pr, sr in zip(p_rows, s_rows))
        rep_hours = rep_sec / 3600.0
        resource_summary.append({
            'policy': policy_name,
            'total_requests': tot_req,
            'success_requests': succ_req,
            'failed_requests': fail_req,
            'goodput_slo_requests': goodput_req,
            'slo_attainment_pct': round((goodput_req / succ_req * 100.0) if succ_req else 0.0, 2),
            'duration_seconds': round(duration_s, 2),
            'replica_seconds': round(rep_sec, 2),
            'replica_hours': round(rep_hours, 4),
            'mean_ready_replicas': round(rep_sec / duration_s, 3) if duration_s else 0.0,
            'requests_per_replica_hour': round(succ_req / rep_hours, 1) if rep_hours else 0.0,
            'goodput_per_replica_hour': round(goodput_req / rep_hours, 1) if rep_hours else 0.0,
        })

    # Plot Resource & SLO Efficiency figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax1, ax2 = axes
    for (name, style), p_rows, color, marker in zip(POLICIES, placement, ('#0072B2', '#D55E00'), ('o', 's')):
        ax1.plot(range(1, len(sequence) + 1), [float(r['total']) for r in p_rows], linestyle=style,
                 color=color, marker=marker, linewidth=2, label=f'{name}: Replicas')
    ax1.set_title('Sampled Ready Replicas by Phase')
    ax1.set_ylabel('Mean Ready Pods')
    ax1.set_ylim(0, 3.5)
    format_phase_axis(ax1, sequence)
    ax1.legend(loc='upper left', fontsize=9)

    for (name, style), p_rows, s_rows, color, marker in zip(POLICIES, placement, summaries, ('#0072B2', '#D55E00'), ('o', 's')):
        gp_per_rh = [
            int(sr.get('goodput_slo_requests', 0)) / (float(pr['total']) * float(sr.get('duration_s', 300.0)) / 3600.0)
            if float(pr['total']) > 0 else 0.0
            for pr, sr in zip(p_rows, s_rows)
        ]
        ax2.plot(range(1, len(sequence) + 1), gp_per_rh, linestyle=style,
                 color=color, marker=marker, linewidth=2, label=f'{name}: Goodput / Rep-Hr')
    ax2.set_title('SLO-Compliant Goodput per Allocated Replica-Hour')
    ax2.set_ylabel('Goodput Requests / Replica-Hour')
    ax2.set_ylim(bottom=0)
    format_phase_axis(ax2, sequence)
    ax2.legend(loc='upper left', fontsize=9)

    fig.suptitle(
        f"Resource Consumption & SLO Capacity Efficiency Across the Ramp\n"
        f"KEDA: {resource_summary[0]['replica_hours']:.3f} rep-hrs, {resource_summary[0]['goodput_per_replica_hour']:.0f} goodput/rep-hr | "
        f"Adaptive: {resource_summary[1]['replica_hours']:.3f} rep-hrs (+{(resource_summary[1]['replica_hours'] - resource_summary[0]['replica_hours'])/resource_summary[0]['replica_hours']*100:.1f}%), "
        f"{resource_summary[1]['goodput_per_replica_hour']:.0f} goodput/rep-hr (+{(resource_summary[1]['goodput_per_replica_hour'] - resource_summary[0]['goodput_per_replica_hour'])/resource_summary[0]['goodput_per_replica_hour']*100:.1f}%)"
    )
    save(fig, args.out_dir / 'paired_resource_efficiency')

    # Save placement phase samples with duration and replica-seconds
    with (args.out_dir / 'placement_phase_samples.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=('policy', 'phase', 'ues', 'samples', 'total', *NODES,
                        'duration_s', 'replica_seconds', 'goodput_slo_requests', 'ttft_p90_ms', 'ttft_slo_violation_pct')
        )
        writer.writeheader()
        for policy, p_rows, s_rows in zip(labels, placement, summaries):
            for pr, sr in zip(p_rows, s_rows):
                dur = float(sr.get('duration_s', 300.0))
                writer.writerow({
                    'policy': policy,
                    **pr,
                    'duration_s': dur,
                    'replica_seconds': round(float(pr['total']) * dur, 2),
                    'goodput_slo_requests': sr.get('goodput_slo_requests', 0),
                    'ttft_p90_ms': sr.get('ttft_p90_ms', 0),
                    'ttft_slo_violation_pct': sr.get('ttft_slo_violation_pct', 0),
                })

    # Save policy-level resource efficiency summary
    with (args.out_dir / 'resource_efficiency_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(resource_summary[0].keys()))
        writer.writeheader()
        writer.writerows(resource_summary)

    for summary in resource_summary:
        print(f"{summary['policy']}: replica_hours={summary['replica_hours']}, "
              f"goodput_reqs={summary['goodput_slo_requests']} ({summary['slo_attainment_pct']}%), "
              f"goodput/rep-hr={summary['goodput_per_replica_hour']}")
    print(f'Wrote figures and placement data to {args.out_dir}')

if __name__ == '__main__':
    main()
