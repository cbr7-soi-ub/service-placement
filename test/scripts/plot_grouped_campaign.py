#!/usr/bin/env python3
"""Group preserved campaign evidence and regenerate descriptive experiment graphs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def organize(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Grouped output must be separate from the original campaign')
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(source.iterdir()):
        if path.is_dir():
            group = ('autoscaler' if 'ramp_' in path.name else
                     'mobility' if 'mobility_' in path.name else
                     'calibration' if 'calibration' in path.name else 'setup_and_failures')
            target = output / group / 'raw' / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            target = output / 'shared_evidence' / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        entries.append({'source': str(path), 'destination': str(target), 'mode': 'preserved_copy'})
    (output / 'organization.json').write_text(json.dumps({
        'source_campaign': str(source), 'original_preserved': True, 'entries': entries}, indent=2))


def calibration(source: Path, output: Path) -> None:
    """One-replica calibration: the only data that varies the token cap at fixed UE count and 50:50 attachment."""
    from advisor_style import SERIES_COLORS, figure, finish, reference_line, zoom
    output.mkdir(parents=True, exist_ok=True)
    points = []
    for cap, name in [(128, 'run02_calibration_primary128'), (256, 'run02_calibration_tokens256')]:
        phases = json.loads((source / name / 'unified_benchmark_summary.json').read_text())['phases']
        for phase in phases:
            points.append({'output_cap': cap, 'ue': phase['workload_ue'], 'condition': name,
                           'ttft_p90_ms': phase['ttft_p90_ms'], 'response_p90_ms': phase['rtt_p90_ms'],
                           'joint_attainment_pct': phase['all_attempt_joint_attainment_pct'],
                           'attempts': phase['total_requests']})
    ues = sorted({p['ue'] for p in points})
    caps = sorted({p['output_cap'] for p in points})
    subtitle = 'One replica · balanced 50:50 attachment · 90 s per point · every request generated exactly its cap'
    plots = []
    for field, ylabel, title, threshold, label, filename in (
        ('ttft_p90_ms', 'TTFT P90 (ms)', 'Token profile: TTFT P90 vs output-token cap', 1000, 'SLO 1000 ms', 'token-cap-ttft.png'),
        ('response_p90_ms', 'Response P90 (ms)', 'Token profile: response P90 vs output-token cap', 3000, 'SLO 3000 ms', 'token-cap-response.png'),
    ):
        fig, ax = figure(title, subtitle)
        for color, ue in zip(SERIES_COLORS, ues):
            ys = [next(p[field] for p in points if p['ue'] == ue and p['output_cap'] == cap) for cap in caps]
            ax.plot(caps, ys, color=color, marker='o', label=f'{ue} UE')
        zoom(ax, [p[field] for p in points], pad=.1, floor=0)
        reference_line(ax, threshold, label)
        ax.set_xticks(caps, [f'{cap} tokens' for cap in caps])
        ax.set_xlim(caps[0] - 20, caps[-1] + 20)
        ax.set_xlabel('Configured output-token cap (only two caps were measured)')
        ax.set_ylabel(ylabel)
        low, high = ax.get_ylim()
        plots.append(finish(fig, output, filename, f'Y axis {low:.0f}–{high:.0f} ms. Two caps measured; lines connect the two measurements, not a fitted curve.'))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True,
                                      gridspec_kw={'height_ratios': [2, 1]})
    fig.get_layout_engine().set(rect=(0, .09, 1, .84))
    fig.suptitle('Capacity of one replica by load and token cap', x=.012, y=.985, ha='left', fontsize=17, fontweight='bold')
    for cap, color, style in zip(caps, ('#2B5F8E', '#D8602A'), ('-', (0, (5, 2.5)))):
        series = sorted((p for p in points if p['output_cap'] == cap), key=lambda p: p['ue'])
        kwargs = dict(color=color, ls=style, marker='o' if cap == caps[0] else 's', label=f'{cap}-token cap',
                      markerfacecolor=color if cap == caps[0] else 'white', markeredgewidth=2.2)
        top.plot(range(len(series)), [p['response_p90_ms'] for p in series], **kwargs)
        bottom.plot(range(len(series)), [p['joint_attainment_pct'] for p in series], **kwargs)
    top.axhline(3000, color='#B22222', lw=1.6, ls=':')
    top.text(len(ues) - 1, 3000, ' SLO 3000 ms', ha='right', va='bottom', color='#B22222')
    top.set_ylabel('Response P90 (ms)')
    bottom.axhline(90, color='#B22222', lw=1.6, ls=':')
    bottom.set_ylim(-3, 105)
    bottom.set_ylabel('Joint SLO\nattainment (%)')
    bottom.set_xticks(range(len(ues)), [f'{ue} UE' for ue in ues])
    bottom.set_xlabel('Concurrent UEs (balanced 50:50, closed-loop)')
    fig.legend(*top.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .925),
               ncol=2, frameon=False, handlelength=2.6)
    fig.text(.012, .015, '256-token responses spend ~2.6 s decoding, so response time crosses the 3 s SLO long before TTFT moves.',
             ha='left', va='bottom', fontsize=10.5, color='#666666')
    fig.savefig(output / 'capacity-by-load.png')
    plt.close(fig)
    plots.append('capacity-by-load.png')
    (output / 'token_cap_plot_data.json').write_text(json.dumps(
        {'plots': plots, 'caps_measured': caps, 'points': points,
         'note': 'Only caps 128 and 256 exist in the campaign; a finer token profile needs new runs.'}, indent=2))


def remove_previous_graphs(output: Path) -> None:
    """The three graphs/ folders are generator-owned; raw evidence lives elsewhere and is never touched."""
    for group in ('autoscaler', 'mobility', 'calibration'):
        for path in (output / group / 'graphs').glob('*.png'):
            path.unlink()


DESCRIPTIONS = {
    'autoscaler': [
        ('ramp-response-p90.png', 'Response P90 across the 9 load phases: the SLO that actually fails'),
        ('ramp-ttft-p90.png', 'TTFT P90 across the 9 load phases: stays far below its SLO'),
        ('ramp-slo-attainment.png', 'Joint SLO attainment per phase (all attempts)'),
        ('ramp-failed-requests.png', 'Failed requests per phase'),
        ('ramp-ready-placement.png', 'Actual Ready replicas by node, Baseline vs Proposed'),
        ('ramp-allocated-compute.png', 'Allocated GPU-pod-seconds per phase: the resource objective'),
        ('ramp-latency-breakdown.png', 'Where response time goes: vLLM first token, vLLM decode, outside vLLM'),
        ('ramp-resource-gpu.png', 'GPU utilization by node'),
        ('ramp-resource-vram.png', 'VRAM by node'),
        ('ramp-resource-cpu.png', 'CPU by node'),
        ('ramp-resource-ram.png', 'RAM by node'),
        ('appendix-exploratory-vs-primary.png', 'Appendix: post-hoc exploratory treatment, not validated'),
    ],
    'mobility': [
        ('mobility-failed-requests.png', 'Failed requests per attachment step: the relocation outages'),
        ('mobility-slo-attainment.png', 'Joint SLO attainment per attachment step'),
        ('mobility-response-p90.png', 'Response P90 with difference from Baseline'),
        ('mobility-ttft-p90.png', 'TTFT P90 with difference from Baseline'),
        ('mobility-ready-placement.png', 'Actual replica placement per step'),
        ('mobility-gpu-utilization.png', 'GPU utilization on gNB-2 and gNB-3'),
        ('mobility-latency-breakdown.png', 'Where response time goes per attachment step'),
    ],
    'calibration': [
        ('capacity-by-load.png', 'One-replica capacity vs load for 128 and 256 tokens'),
        ('token-cap-response.png', 'Token profile: response P90 vs token cap, one line per UE count'),
        ('token-cap-ttft.png', 'Token profile: TTFT P90 vs token cap, one line per UE count'),
    ],
}
TITLES = {'autoscaler': 'Autoscaling: load ramp 2 → 50 → 2 UE (50:50 attachment)',
          'mobility': 'Mobility: 10 UE, one replica maximum, attachment shifts gNB-2 → gNB-3 → gNB-2',
          'calibration': 'Calibration: one replica, balanced attachment'}


def graph_index(output: Path) -> None:
    lines = ['# Graph index', '',
             'Baseline is drawn solid, Proposed dashed/hatched. Zoomed axes are stated in each caption. '
             'Definitions and limitations: [README](README.md).', '']
    for group, entries in DESCRIPTIONS.items():
        lines.extend([f'## {TITLES[group]}', ''])
        for filename, text in entries:
            path = output / group / 'graphs' / filename
            if not path.exists():
                raise FileNotFoundError(f'Curated figure missing: {path}')
            lines.append(f'- [{text}]({group}/graphs/{filename})')
        lines.append('')
    expected = {(g, f) for g, entries in DESCRIPTIONS.items() for f, _ in entries}
    extra = [(g, p.name) for g in DESCRIPTIONS for p in (output / g / 'graphs').glob('*.png')
             if (g, p.name) not in expected]
    if extra:
        raise ValueError(f'Uncurated figures present: {extra}')
    (output / 'GRAPHS.md').write_text('\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    organize(args.source, args.output)
    remove_previous_graphs(args.output)
    calibration(args.source, args.output / 'calibration' / 'graphs')
    from plot_grouped_autoscaler import generate as autoscaler_graphs
    from plot_grouped_mobility import generate as mobility_graphs
    autoscaler_graphs(args.source, args.output / 'autoscaler' / 'graphs')
    mobility_graphs(args.source, args.output / 'mobility' / 'graphs')
    graph_index(args.output)
    reproduce = args.output / 'reproduce'
    reproduce.mkdir(parents=True, exist_ok=True)
    for name in ('plot_grouped_campaign.py', 'plot_grouped_autoscaler.py',
                 'plot_grouped_mobility.py', 'advisor_style.py', 'overnight_plot.py'):
        shutil.copy2(Path(__file__).resolve().parent / name, reproduce / name)
    print(f'Regenerated {sum(len(v) for v in DESCRIPTIONS.values())} curated figures in {args.output}')


if __name__ == '__main__':
    main()
