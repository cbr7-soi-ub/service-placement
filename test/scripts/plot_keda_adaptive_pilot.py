#!/usr/bin/env python3
"""Plot two completed matched pilot summaries against ordered ramp phases."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DEFAULT_SEQUENCE = [2, 8, 16, 32, 50, 32, 16, 8, 2]
PANELS = [
    ('ttft_p90_ms', 'TTFT P90 (ms)', 1000),
    ('rtt_p90_ms', 'Response RTT P90 (ms)', 3000),
    ('all_attempt_joint_attainment_pct', 'Joint SLO attainment (% of attempts)', None),
    ('goodput_slo_rps', 'Joint SLO goodput (requests/s)', None),
    ('completed_rps', 'Completed throughput (requests/s)', None),
    ('failed_requests', 'Failed requests (count)', None),
]

def parse_sequence(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(',') if x.strip()]


def load(path, expected_sequence=None):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    observed = [int(row['workload_ue']) for row in rows]
    if expected_sequence is not None and observed != list(expected_sequence):
        raise ValueError(f'{path}: expected workload sequence {list(expected_sequence)}, got {observed}')
    return rows, observed

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--proposed', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sequence', default=None,
                        help='Comma-separated workload UE sequence (auto-detected if omitted)')
    args = parser.parse_args()
    expected_seq = parse_sequence(args.sequence)
    baseline, base_seq = load(args.baseline, expected_seq)
    proposed, prop_seq = load(args.proposed, expected_seq or base_seq)
    sequence = expected_seq or base_seq
    if base_seq != prop_seq:
        raise ValueError(f'Workload sequence mismatch: baseline {base_seq} vs proposed {prop_seq}')
    png = args.output.with_suffix('.png')
    if args.output.exists() or png.exists():
        raise FileExistsError(f'refusing to overwrite {args.output} or {png}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for ax, (field, label, threshold) in zip(axes.flat, PANELS):
        for rows, name, color, style, marker in (
            (baseline, 'KEDA baseline', '#0072B2', '--', 'o'),
            (proposed, 'Adaptive guarded TTFT', '#D55E00', '-', 's'),
        ):
            ax.plot(range(1, len(sequence) + 1), [float(row[field]) for row in rows],
                    label=name, color=color, linestyle=style, marker=marker, linewidth=1.8)
        if threshold is not None:
            ax.axhline(threshold, color='#777777', linestyle=':', label=f'SLO threshold: {threshold} ms')
        ax.set_title(label)
        ax.set_xlabel('Concurrent UEs (ramp order)')
        ax.set_xticks(range(1, len(sequence) + 1), [str(n) for n in sequence])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='best')
        if field == 'all_attempt_joint_attainment_pct':
            ax.set_ylim(0, 105)
        elif field in ('goodput_slo_rps', 'completed_rps', 'failed_requests'):
            ax.set_ylim(bottom=0)
    fig.suptitle('KEDA vs adaptive scaling: matched phase-indexed pilot\n'
                 'One fixed-order pair; both arms monitored by independent health observers', fontsize=12)
    fig.savefig(args.output, format='svg')
    fig.savefig(png, dpi=180)
    plt.close(fig)
    print(f'Baseline rows: {len(baseline)}; proposed rows: {len(proposed)}; phase order: {sequence}')
    print(f'Wrote {args.output} and {png}')


if __name__ == '__main__':
    main()
