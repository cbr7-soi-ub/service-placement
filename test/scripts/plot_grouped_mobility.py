#!/usr/bin/env python3
"""Create advisor-facing plots for the completed fixed-demand mobility campaign."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overnight_plot import percentile, rows, valid
from advisor_style import (INK, MUTED, NODE_COLORS, POLICY, bar_pair, finish, figure,
                           line_pair, reference_line, shade_bands, stacked_pair, zoom)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

POLICIES = ('static', 'adaptive')
POLICY_LABELS = {'static': 'Baseline', 'adaptive': 'Proposed'}
CONDITION_RE = re.compile(r'run02_mobility_(static|adaptive)_(\d+)_g2_(\d+)_g3_(\d+)$')
CORE_NODES = ('core-5g', 'gnb-2', 'gnb-3')
LATENCY_COLORS = {'vLLM first token': '#4C78A8', 'vLLM decode': '#F58518',
                  'Outside vLLM (derived)': '#9D9D9D'}
PLOT_NAMES = [
    'mobility-failed-requests.png', 'mobility-slo-attainment.png',
    'mobility-response-p90.png', 'mobility-ttft-p90.png',
    'mobility-ready-placement.png', 'mobility-gpu-utilization.png',
    'mobility-latency-breakdown.png',
]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def stats(values):
    values = [value for value in values if finite(value)]
    return {'sample_count': len(values), 'mean': statistics.mean(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}


def phase_window(condition):
    phases = [event for path in sorted(condition.glob('phases_*.jsonl')) for event in rows(path)]
    drained = [event for event in phases if event.get('event') == 'phase_drained' and event.get('phase') == 'single_split']
    if len(drained) != 1:
        raise ValueError(f'{condition.name}: expected one explicit single_split drained phase')
    start, end = drained[0].get('generation_start_time'), drained[0].get('drain_end_time')
    if not finite(start) or not finite(end) or end <= start:
        raise ValueError(f'{condition.name}: missing complete phase window')
    return start, end


def usage_value(record):
    value = record.get('completion_tokens')
    if record.get('token_count_basis') == 'server_usage' and finite(value) and value > 0 and int(value) == value:
        return int(value)
    return None


def timing_breakdown(successes):
    timed = [record for record in successes
             if finite(record.get('server_ttft_ms')) and record['server_ttft_ms'] > 0
             and finite(record.get('server_gen_ms')) and record['server_gen_ms'] > 0]
    residual = [record['rtt_ms'] - record['server_ttft_ms'] - record['server_gen_ms'] for record in timed]
    mean = lambda values: statistics.mean(values) if values else None
    return {
        'timed_requests': len(timed), 'valid_requests': len(successes),
        'coverage': len(timed) / len(successes) if successes else 0.0,
        'vllm_first_token_mean_ms': mean([record['server_ttft_ms'] for record in timed]),
        'vllm_decode_mean_ms': mean([record['server_gen_ms'] for record in timed]),
        'outside_vllm_mean_ms': mean(residual), 'outside_vllm_min_ms': min(residual, default=None),
    }


def summarize_requests(records):
    successes = [record for record in records if valid(record)]
    failures = [record for record in records if not valid(record)]
    attained = sum(record['ttft_ms'] <= 1000 and record['rtt_ms'] <= 3000 for record in successes)
    return {
        'attempt_count': len(records), 'valid_request_count': len(successes),
        'failure_count': len(failures),
        'failure_types': dict(sorted(Counter(str(record.get('failure_type', 'missing')) for record in failures).items())),
        'all_attempt_joint_slo_count': attained,
        'all_attempt_joint_attainment_pct': 100 * attained / len(records) if records else None,
        'response_p90_ms': percentile([record['rtt_ms'] for record in successes], 90),
        'ttft_p90_ms': percentile([record['ttft_ms'] for record in successes], 90),
        'timing_breakdown': timing_breakdown(successes),
        'usage_unavailable_valid_request_count': sum(usage_value(record) is None for record in successes),
    }, successes


def placement_samples(observed, nodes):
    samples = []
    for observation in observed:
        if 'pods' not in observation:
            continue
        ready = [pod for pod in observation['pods'] if pod.get('ready', False) and not pod.get('deleting', False)]
        samples.append({'total_ready': len(ready),
                        'ready_per_node': {node: sum(pod.get('node') == node for pod in ready) for node in nodes}})
    return {
        'pod_sample_count': len(samples),
        'total_ready': stats([sample['total_ready'] for sample in samples]),
        'samples_not_exactly_one_ready': sum(sample['total_ready'] != 1 for sample in samples),
        'ready_per_node': {node: stats([sample['ready_per_node'][node] for sample in samples]) for node in nodes},
    }


def observer_gpu(observed, nodes):
    values = defaultdict(list)
    for observation in observed:
        per_node = defaultdict(list)
        for sample in observation.get('metrics', {}).get('gpu_util', []):
            try:
                value = float(sample['value'][1])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            node = sample.get('metric', {}).get('node')
            if node in nodes and math.isfinite(value):
                per_node[node].append(value)
        for node, devices in per_node.items():
            values[node].append(statistics.mean(devices))
    return {node: stats(values[node]) for node in nodes}


def ratio_axis(ax, steps):
    ax.set_xticks(range(len(steps)), [f"S{step['step']}\n{step['ratio']}" for step in steps])
    ax.set_xlim(-.6, len(steps) - .4)
    ax.set_xlabel('Acquisition step / gNB-2:gNB-3 attached UEs (10 UEs fixed)')
    ax.grid(axis='x', visible=False)
    shade_bands(ax, [(0, 6, 'Shift toward gNB-3'), (7, 12, 'Shift back toward gNB-2')])


def values(data, policy, field):
    return [step['policies'][policy]['requests'][field] for step in data['steps']]


def plot_latency(data, output, field, ylabel, filename, threshold):
    steps = data['steps']
    fig, (top, delta) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True,
                                     gridspec_kw={'height_ratios': [2.3, 1]})
    fig.get_layout_engine().set(rect=(0, .09, 1, .82))
    fig.suptitle(f'Mobility: {ylabel} by attachment step', x=.012, y=.985, ha='left', fontsize=17, fontweight='bold')
    fig._advisor_has_subtitle = False
    baseline, proposed = values(data, 'static', field), values(data, 'adaptive', field)
    line_pair(top, range(len(steps)), baseline, proposed)
    low, high = zoom(top, baseline, proposed, pad=.12, floor=0)
    reference_line(top, threshold, f'SLO {threshold} ms')
    top.set_ylabel(ylabel)
    ratio_axis(top, steps)
    top.set_xlabel('')
    paired_delta = [p - b if finite(p) and finite(b) else None for b, p in zip(baseline, proposed)]
    zeros = [0 if finite(value) else None for value in paired_delta]
    line_pair(delta, range(len(steps)), zeros, paired_delta, labels=('Baseline', 'Proposed'))
    finite_delta = [value for value in paired_delta if finite(value)]
    extent = max((abs(value) for value in finite_delta), default=1)
    delta.set_ylim(-extent * 1.18, extent * 1.18)
    delta.axhline(0, color=INK, lw=1, ls=':', zorder=1)
    delta.yaxis.set_major_formatter(StrMethodFormatter('{x:+.0f}'))
    delta.set_ylabel('Difference from\nBaseline (ms)')
    ratio_axis(delta, steps)
    caption = (f'Top y-axis zoomed to {low:.0f}–{high:.0f} ms. Bottom: Baseline is the zero reference; '
               'Proposed is Proposed − Baseline. Negative means Proposed faster.\n'
               'Successful-request P90; outage failures are shown separately and remain in attainment.')
    return finish(fig, output, filename, caption)


def plot_attainment(data, output):
    fig, ax = figure('Mobility: joint SLO attainment by attachment step')
    line_pair(ax, range(len(data['steps'])), values(data, 'static', 'all_attempt_joint_attainment_pct'),
              values(data, 'adaptive', 'all_attempt_joint_attainment_pct'))
    ax.set_ylim(0, 105)
    ax.set_ylabel('Attainment (% of all attempts)')
    ratio_axis(ax, data['steps'])
    reference_line(ax, 90, 'Target 90%')
    return finish(fig, output, 'mobility-slo-attainment.png',
                  'Valid request with TTFT ≤1000 ms and response ≤3000 ms / all nonwarmup attempts. Failures count as misses.')


def plot_failures(data, output):
    fig, ax = figure('Mobility: failed requests expose relocation outages')
    baseline, proposed = values(data, 'static', 'failure_count'), values(data, 'adaptive', 'failure_count')
    bars = bar_pair(ax, range(len(data['steps'])), baseline, proposed)
    ax.set_ylabel('Failed / invalid attempts (count)')
    ratio_axis(ax, data['steps'])
    for index, value in enumerate(proposed):
        if value >= 50:
            ax.text(index + .19, value, str(value), ha='center', va='bottom', color=POLICY['Proposed']['color'], fontweight='bold')
    return finish(fig, output, 'mobility-failed-requests.png',
                  'Paired counts per step. Proposed relocation uses break-before-make under the strict one-replica budget.')


def plot_placement(data, output):
    nodes = [node for node in CORE_NODES if node in data['nodes']]
    fig, ax = figure('Mobility: actual Ready replica placement')
    stacks = []
    for policy in POLICIES:
        stacks.append({node: [step['policies'][policy]['placement']['ready_per_node'][node]['mean']
                             for step in data['steps']] for node in nodes})
    stacked_pair(ax, range(len(data['steps'])), stacks[0], stacks[1], NODE_COLORS)
    ax.set_ylabel('Mean Ready replicas in step window')
    ratio_axis(ax, data['steps'])
    handles = [Patch(facecolor=NODE_COLORS[node], label=node) for node in nodes]
    handles += [Patch(facecolor='#BBBBBB', label='Baseline (left, solid)'),
                Patch(facecolor='white', edgecolor=INK, hatch=POLICY['Proposed']['hatch'], label='Proposed (right, hatched)')]
    return finish(fig, output, 'mobility-ready-placement.png',
                  'Observer snapshots of actual Ready, non-deleting pods. Fractional bars are window means; missing samples are not zero.',
                  handles, [handle.get_label() for handle in handles], ncol=5)


def plot_gpu(data, output):
    nodes = [node for node in ('gnb-2', 'gnb-3') if node in data['nodes']]
    fig, axes = figure('Mobility: GPU utilization by serving node', panels=len(nodes), share_y=True)
    if len(nodes) == 1:
        axes = [axes]
    for ax, node in zip(axes, nodes):
        baseline = [step['policies']['static']['observer_gpu_util_pct'][node]['mean'] for step in data['steps']]
        proposed = [step['policies']['adaptive']['observer_gpu_util_pct'][node]['mean'] for step in data['steps']]
        bar_pair(ax, range(len(data['steps'])), baseline, proposed)
        ax.set_title(node, color=NODE_COLORS[node], fontweight='bold')
        ratio_axis(ax, data['steps'])
    axes[0].set_ylabel('GPU utilization (%)')
    return finish(fig, output, 'mobility-gpu-utilization.png',
                  'Both policies use the same observer/DCGM source; snapshot/device means within each step. Node-wide, not request-attributed.')


def plot_breakdown(data, output):
    fig, ax = figure('Mobility: mean response-time decomposition')
    keys = ('vllm_first_token_mean_ms', 'vllm_decode_mean_ms', 'outside_vllm_mean_ms')
    stacks = []
    for policy in POLICIES:
        stacks.append({label: [step['policies'][policy]['requests']['timing_breakdown'][key]
                               for step in data['steps']]
                       for label, key in zip(LATENCY_COLORS, keys)})
    stacked_pair(ax, range(len(data['steps'])), stacks[0], stacks[1], LATENCY_COLORS)
    ax.set_ylabel('Mean valid-request latency (ms)')
    ratio_axis(ax, data['steps'])
    handles = [Patch(facecolor=color, label=label) for label, color in LATENCY_COLORS.items()]
    handles += [Patch(facecolor='#BBBBBB', label='Baseline (left, solid)'),
                Patch(facecolor='white', edgecolor=INK, hatch=POLICY['Proposed']['hatch'], label='Proposed (right, hatched)')]
    coverage = {policy: min(step['policies'][policy]['requests']['timing_breakdown']['coverage'] for step in data['steps'])
                for policy in POLICIES}
    return finish(fig, output, 'mobility-latency-breakdown.png',
                  'vLLM first-token and decode timings are server fields; outside vLLM = response − both (network + proxy + client residual).\n'
                  f'Minimum timing coverage per step: Baseline {coverage["static"]:.0%}, Proposed {coverage["adaptive"]:.0%}.',
                  handles, [handle.get_label() for handle in handles], ncol=3)


def make_plots(data, output):
    return [
        plot_failures(data, output), plot_attainment(data, output),
        plot_latency(data, output, 'response_p90_ms', 'Response P90 (ms)', 'mobility-response-p90.png', 3000),
        plot_latency(data, output, 'ttft_p90_ms', 'TTFT P90 (ms)', 'mobility-ttft-p90.png', 1000),
        plot_placement(data, output), plot_gpu(data, output), plot_breakdown(data, output),
    ]


def generate(source: Path, output: Path):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Output must be outside the immutable source campaign')
    observer = rows(source / 'observer.jsonl')
    conditions = {}
    for path in source.iterdir():
        match = CONDITION_RE.fullmatch(path.name)
        if path.is_dir() and match:
            policy, step, g2, g3 = match.groups()
            conditions[(int(step), policy)] = (path, int(g2), int(g3))
    order = sorted({step for step, _ in conditions})
    if order != list(range(13)) or any((step, policy) not in conditions for step in order for policy in POLICIES):
        raise ValueError('Expected complete paired 13-step mobility sequence')
    nodes = sorted({pod['node'] for row in observer for pod in row.get('pods', []) if pod.get('node')})
    data = {
        'source': str(source), 'experiment': 'fixed-demand mobility', 'nodes': nodes,
        'policy_labels': POLICY_LABELS, 'steps': [], 'pooled_usage': {}, 'plots': PLOT_NAMES,
        'definitions': {
            'attainment': 'valid AND TTFT<=1000ms AND response<=3000ms / all nonwarmup attempts',
            'placement': 'Actual observer Ready and non-deleting pods, grouped by actual node.',
            'latency_delta': 'Top plots compare both policies. Bottom plots draw Baseline at zero (solid) and Proposed minus Baseline (dashed).',
            'latency_breakdown': 'Per valid request: server_ttft_ms + server_gen_ms + (rtt_ms - both); means are additive.',
            'tokens': '128-token cap fixed for mobility; actual server token counts retained below, not presented as token sensitivity.',
        },
        'limitations': [
            'One paired run only; no repeated trials or confidence intervals.',
            'Ten UEs are fixed. Attachment ratios follow 10:0,9:1,8:2,5:5,2:8,1:9,0:10 and reverse in acquisition order.',
            'P90 latency is conditional on valid requests; failed requests remain in all-attempt attainment and failure counts.',
            'Static controller CPU/RAM/VRAM telemetry was not recorded. Advisor figures omit unpaired resource metrics rather than showing Proposed alone.',
            'Only observer GPU is available for both policies and is therefore the sole paired mobility resource figure.',
            'The campaign fixed the output cap at 128 tokens; token-cap sensitivity comes from the separate balanced one-replica calibration.',
            'Outside-vLLM residual combines network, Envoy, and client overhead; it is not exact network attribution.',
        ],
    }
    pooled = defaultdict(list)
    for step in order:
        _, g2, g3 = conditions[(step, 'static')]
        if g2 + g3 != 10 or conditions[(step, 'adaptive')][1:] != (g2, g3):
            raise ValueError(f'Unpaired fixed-10 attachment ratio at step {step}')
        entry = {'step': step, 'ratio': f'{g2}:{g3}', 'gnb2_ues': g2, 'gnb3_ues': g3,
                 'requested_ue_count': 10, 'policies': {}}
        for policy in POLICIES:
            condition = conditions[(step, policy)][0]
            start, end = phase_window(condition)
            requests = [record for path in sorted(condition.glob('requests_*.jsonl'))
                        for record in rows(path) if not record.get('is_warmup')]
            summary, successes = summarize_requests(requests)
            pooled[policy].extend(successes)
            observed = [row for row in observer if start <= row['timestamp'] <= end]
            entry['policies'][policy] = {
                'condition': condition.name, 'window_start_time': start, 'window_end_time': end,
                'requests': summary, 'placement': placement_samples(observed, nodes),
                'observer_gpu_util_pct': observer_gpu(observed, nodes),
            }
        data['steps'].append(entry)
    for policy in POLICIES:
        counts = Counter(usage_value(record) for record in pooled[policy] if usage_value(record) is not None)
        data['pooled_usage'][policy] = {
            'valid_request_count': len(pooled[policy]),
            'usage_unavailable_valid_request_count': sum(usage_value(record) is None for record in pooled[policy]),
            'integer_distribution': [{'completion_tokens': token, 'request_count': count}
                                     for token, count in sorted(counts.items())],
        }
    output.mkdir(parents=True, exist_ok=True)
    generated = make_plots(data, output)
    if generated != PLOT_NAMES:
        raise ValueError(f'Unexpected plot set: {generated}')
    (output / 'plot-data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)


if __name__ == '__main__':
    main()
