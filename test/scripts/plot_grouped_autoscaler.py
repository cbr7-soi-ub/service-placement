#!/usr/bin/env python3
"""Plot completed autoscaler ramps without changing their immutable source data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overnight_plot import percentile, resource_accounting, rows, valid

from matplotlib.patches import Patch

from advisor_style import (INK, NODE_COLORS, POLICY, bar_pair, figure, finish, line_pair, reference_line,
                           shade_bands, stacked_pair, zoom)


CONDITIONS = (
    ('run02_ramp_gpu_hpa', 'Primary baseline (GPU HPA)', '#2878b5', '-'),
    ('run02_ramp_adaptive', 'Primary adaptive', '#26834a', '-'),
    ('run02_ramp_adaptive_calibrated', 'Post-hoc exploratory (not validated calibration)', '#d87816', '--'),
)
METRICS = (
    ('cpu_cores_used', 'CPU used (cores)'),
    ('ram_used_gb', 'RAM used (GB; telemetry units)'),
    ('gpu_util_pct', 'GPU utilization (%)'),
    ('vram_used_gb', 'VRAM used (GB; telemetry units)'),
)
TOKEN_BINS = ((1, 32), (33, 64), (65, 128), (129, 192), (193, 255), (256, 256))
UE_SEQUENCE = (2, 8, 16, 32, 50, 32, 16, 8, 2)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_json(path):
    return json.loads(path.read_text())


def successful(records):
    return [record for record in records if valid(record)]


def latency_breakdown(successes):
    timed = [r for r in successes if finite(r.get('server_ttft_ms')) and r['server_ttft_ms'] > 0
             and finite(r.get('server_gen_ms')) and r['server_gen_ms'] > 0]
    first = [r['server_ttft_ms'] for r in timed]
    decode = [r['server_gen_ms'] for r in timed]
    outside = [r['rtt_ms'] - r['server_ttft_ms'] - r['server_gen_ms'] for r in timed]
    mean = lambda values: statistics.mean(values) if values else None
    return {
        'timed_requests': len(timed), 'valid_successes': len(successes),
        'coverage': len(timed) / len(successes) if successes else 0.0,
        'vllm_first_token_mean_ms': mean(first), 'vllm_decode_mean_ms': mean(decode),
        'outside_vllm_mean_ms': mean(outside),
        'outside_vllm_min_ms': min(outside, default=None),
    }


def latency_summary(records, ttft_limit, response_limit):
    successes = successful(records)
    passed = sum(r['ttft_ms'] <= ttft_limit and r['rtt_ms'] <= response_limit for r in successes)
    failures = Counter(
        r.get('failure_type') if r.get('failure_type') not in (None, 'none', '')
        else ('http_' + str(r.get('http_status')) if r.get('http_status') != 200 else 'invalid_stream_or_ttft')
        for r in records if not valid(r)
    )
    return {
        'attempts': len(records), 'valid_successes': len(successes),
        'failed_attempts': len(records) - len(successes), 'failure_types': dict(failures),
        'joint_pass_attempts': passed,
        'joint_attainment_pct': 100 * passed / len(records) if records else None,
        'failure_pct': 100 * (len(records) - len(successes)) / len(records) if records else None,
        'ttft_p90_ms': percentile([r['ttft_ms'] for r in successes], 90),
        'response_p90_ms': percentile([r['rtt_ms'] for r in successes], 90),
        'after_first_content_p90_ms': percentile([r['rtt_ms'] - r['ttft_ms'] for r in successes], 90),
        'latency_breakdown': latency_breakdown(successes),
    }


def token_summary(records):
    successes = successful(records)
    known = [r for r in successes if r.get('token_count_basis') == 'server_usage'
             and finite(r.get('completion_tokens')) and r['completion_tokens'] > 0
             and int(r['completion_tokens']) == r['completion_tokens']]
    frequencies = Counter(int(r['completion_tokens']) for r in known)
    bins = []
    for lower, upper in TOKEN_BINS:
        selected = [r for r in known if lower <= r['completion_tokens'] <= upper]
        bins.append({
            'lower_inclusive': lower, 'upper_inclusive': upper, 'requests': len(selected),
            'actual_completion_tokens_mean': statistics.mean(r['completion_tokens'] for r in selected) if selected else None,
            'actual_completion_tokens_min': min((r['completion_tokens'] for r in selected), default=None),
            'actual_completion_tokens_max': max((r['completion_tokens'] for r in selected), default=None),
            'ttft_p90_ms': percentile([r['ttft_ms'] for r in selected], 90),
            'response_p90_ms': percentile([r['rtt_ms'] for r in selected], 90),
        })
    return {
        'valid_successes': len(successes), 'server_usage_known_requests': len(known),
        'usage_unavailable_requests': len(successes) - len(known),
        'outside_plotted_bins_requests': sum(not any(lo <= r['completion_tokens'] <= hi for lo, hi in TOKEN_BINS) for r in known),
        'integer_frequencies': [
            {'completion_tokens': tokens, 'requests': count,
             'percentage_of_known_requests': 100 * count / len(known)}
            for tokens, count in sorted(frequencies.items())
        ],
        'bins': bins,
    }


def placement_summary(observer, start, end, nodes):
    integrals = dict.fromkeys(nodes, 0.0)
    covered = 0.0
    observations = sum(start <= row['timestamp'] < end and 'pods' in row for row in observer)
    for left, right in zip(observer, observer[1:]):
        dt = min(end, right['timestamp']) - max(start, left['timestamp'])
        if dt <= 0 or right['timestamp'] - left['timestamp'] > 20 or 'pods' not in left:
            continue
        covered += dt
        counts = Counter(p['node'] for p in left['pods']
                         if p.get('node') and p.get('ready', False) and not p.get('deleting', False))
        for node in nodes:
            integrals[node] += dt * counts[node]
    return {
        'observer_samples_in_window': observations, 'covered_seconds': covered,
        'uncovered_seconds': max(0.0, end - start - covered),
        'coverage_fraction': covered / (end - start),
        'mean_ready_pods_by_node': {node: value / covered if covered else None for node, value in integrals.items()},
    }


def telemetry_summary(telemetry, start, end, nodes):
    samples = [row for row in telemetry if start <= row['timestamp'] < end]
    result = {}
    for node in nodes:
        result[node] = {}
        for metric, _ in METRICS:
            measured = [(row['timestamp'], row.get('nodes', {}).get(node, {}).get(metric)) for row in samples]
            measured = [(time, value) for time, value in measured if finite(value)]
            result[node][metric] = {
                'mean': statistics.mean(value for _, value in measured) if measured else None,
                'sample_count': len(measured),
                'first_sample_time': measured[0][0] if measured else None,
                'last_sample_time': measured[-1][0] if measured else None,
                'max_sample_gap_s': max((right[0] - left[0] for left, right in zip(measured, measured[1:])), default=None),
            }
    return result


def collect(source):
    observer = sorted(rows(source / 'observer.jsonl'), key=lambda row: row['timestamp'])
    resource_path = source / 'phase-resource-summary.json'
    resources = read_json(resource_path) if resource_path.exists() else []
    conditions = []
    for name, label, color, style in CONDITIONS:
        directory = source / name
        summary = read_json(directory / 'unified_benchmark_summary.json')
        config = summary['config']
        phases = sorted(summary['phases'], key=lambda phase: phase['measurement_start_time'])
        peak_index = max(range(len(phases)), key=lambda index: phases[index]['workload_ue'])
        traces = [r for path in sorted(directory.glob('requests_*.jsonl')) for r in rows(path) if not r.get('is_warmup')]
        telemetry = sorted(rows(source / (name + '_controller') / 'telemetry.jsonl'), key=lambda row: row['timestamp'])
        nodes = sorted({node for row in telemetry for node in row.get('nodes', {})}
                       | {pod['node'] for row in observer for pod in row.get('pods', []) if pod.get('node')})
        condition = {
            'condition': name, 'label': label, 'color': color, 'linestyle': style,
            'classification': 'post-hoc exploratory, not validated calibration' if 'calibrated' in name else 'primary',
            'controller_telemetry_source': str(Path(name + '_controller') / 'telemetry.jsonl'),
            'nodes': nodes, 'configured_max_tokens': config['max_tokens'], 'configured_split': config['split'],
            'ttft_slo_ms': config['ttft_slo_threshold_ms'], 'response_slo_ms': config['slo_threshold_ms'],
            'phases': [],
        }
        retained = []
        for index, phase in enumerate(phases):
            start, end = phase['measurement_start_time'], phase['measurement_end_time']
            if not finite(start) or not finite(end) or end <= start:
                raise ValueError(f'{name} phase {index}: invalid durable measurement window')
            attempts = [r for r in traces if start <= r['start_time'] < end
                        and r.get('workload_ue') == phase['workload_ue'] and r.get('split_str') == phase['split_str']]
            retained.extend(attempts)
            matches = [r for r in resources if r.get('condition') == name
                       and r.get('measurement_start_time') == start and r.get('measurement_end_time') == end]
            accounting = matches[0] if len(matches) == 1 else resource_accounting(observer, start, end)
            resource_fields = ('allocated_gpu_pod_seconds', 'ready_gpu_pod_seconds', 'resource_covered_seconds',
                               'resource_uncovered_seconds', 'resource_observation_coverage', 'resource_missing_intervals')
            point = {
                'phase_index': index, 'direction': 'ascending' if index <= peak_index else 'descending',
                'ue': phase['workload_ue'], 'split': phase['split_str'],
                'measurement_start_time': start, 'measurement_end_time': end,
                'measurement_window_basis': phase.get('measurement_window_basis'),
                'duration_s': end - start, 'durable_total_requests': phase['total_requests'],
                **latency_summary(attempts, condition['ttft_slo_ms'], condition['response_slo_ms']),
                'completion_tokens': token_summary(attempts),
                'placement': placement_summary(observer, start, end, nodes),
                'telemetry': telemetry_summary(telemetry, start, end, nodes),
                'resources': {key: accounting.get(key) for key in resource_fields},
                'resource_source': 'phase-resource-summary.json exact window match' if len(matches) == 1 else 'overnight_plot.resource_accounting on durable phase window',
            }
            condition['phases'].append(point)
        condition['nonwarmup_attempts_outside_durable_cohorts'] = len(traces) - len(retained)
        condition['completion_tokens'] = token_summary(retained)
        conditions.append(condition)
    return conditions


PRIMARY = {'Baseline': 'run02_ramp_gpu_hpa', 'Proposed': 'run02_ramp_adaptive'}
EXPLORATORY = 'run02_ramp_adaptive_calibrated'
EXPLORATORY_COLOR = '#8E44AD'
CORE_NODES = ('core-5g', 'gnb-2', 'gnb-3')
LATENCY_COLORS = {'vLLM first token': '#4C78A8', 'vLLM decode': '#F58518',
                  'Outside vLLM (network, proxy, client; derived)': '#9D9D9D'}
SOURCE_NOTE = 'One run per policy; valid nonwarmup requests; p90 of each phase window.'


def phase_axis(ax, base):
    ues = [p['ue'] for p in base['phases']]
    ax.set_xticks(range(len(ues)), [f'P{i}\n{ue} UE' for i, ue in enumerate(ues)])
    ax.set_xlim(-.6, len(ues) - .4)
    ax.grid(axis='x', visible=False)
    peak = ues.index(max(ues))
    shade_bands(ax, [(0, peak, 'Load up'), (peak + 1, len(ues) - 1, 'Load down')])


def series(condition, getter):
    """Values by phase ORDER index (phases sorted by measurement_start_time), never by UE value."""
    return [getter(p) for p in condition['phases']]


def policies(conditions):
    by_name = {c['condition']: c for c in conditions}
    return by_name[PRIMARY['Baseline']], by_name[PRIMARY['Proposed']], by_name[EXPLORATORY]


def line_figure(output, filename, title, ylabel, base, prop, field, caption, zoomed=True, reference=None, ylim=None):
    fig, ax = figure(title, panels=1)
    x = range(len(base['phases']))
    b, p = series(base, lambda q: q[field]), series(prop, lambda q: q[field])
    line_pair(ax, x, b, p)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    elif zoomed:
        zoom(ax, b, p)
    phase_axis(ax, base)
    note = caption
    if reference:
        value, label = reference
        if not ylim and not reference_line(ax, value, label):
            low, high = ax.get_ylim()
            if value > high and value <= high * 1.3:
                ax.set_ylim(low, value * 1.05)
                reference_line(ax, value, label)
            else:
                note += f' Max plotted {max(b + p):.0f} ms; {label} is far above.'
        elif ylim:
            reference_line(ax, value, label)
    low, high = ax.get_ylim()
    return finish(fig, output, filename, f'{note}\ny-axis zoomed to {low:.0f}–{high:.0f}. {SOURCE_NOTE}' if zoomed and not ylim
                  else f'{note}\n{SOURCE_NOTE}')


def paired_bar_figure(output, filename, title, ylabel, base, prop, getter, caption):
    fig, ax = figure(title, panels=1)
    x = list(range(len(base['phases'])))
    bar_pair(ax, x, series(base, getter), series(prop, getter))
    ax.set_ylabel(ylabel)
    phase_axis(ax, base)
    return finish(fig, output, filename, caption)


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def plot_placement(base, prop, output):
    used = [n for n in (*CORE_NODES, 'gnb1')
            if any((p['placement']['mean_ready_pods_by_node'].get(n) or 0) > 0
                   for c in (base, prop) for p in c['phases'])]
    nodes = [n for n in CORE_NODES if n in used or n in base['nodes']] + (['gnb1'] if 'gnb1' in used else [])
    fig, ax = figure('Ready inference pods by node', panels=1)
    x = list(range(len(base['phases'])))
    stacks = [{n: series(c, lambda q, n=n: q['placement']['mean_ready_pods_by_node'].get(n) or 0) for n in nodes}
              for c in (base, prop)]
    stacked_pair(ax, x, stacks[0], stacks[1], NODE_COLORS)
    ax.set_ylabel('Mean Ready pods in phase window')
    phase_axis(ax, base)
    handles = [Patch(facecolor=NODE_COLORS[n], label=n) for n in nodes]
    handles += [Patch(facecolor='#BBBBBB', label='Baseline (left bar, solid)'),
                Patch(facecolor='white', edgecolor=INK, hatch=POLICY['Proposed']['hatch'], label='Proposed (right bar, hatched)')]
    return finish(fig, output, 'ramp-ready-placement.png',
                  'Time-weighted actual Ready, non-deleting pods per node (gaps >20 s excluded).\n' + SOURCE_NOTE,
                  handles, [h.get_label() for h in handles], ncol=5)


def plot_resource(base, prop, output, metric, ylabel, filename, title):
    nodes = [n for n in CORE_NODES if n in base['nodes']]
    fig, axes = figure(title, panels=len(nodes), share_y=True)
    x = list(range(len(base['phases'])))
    for ax, node in zip(axes, nodes):
        getter = lambda q, node=node: q['telemetry'][node][metric]['mean']
        bar_pair(ax, x, series(base, getter), series(prop, getter))
        ax.set_title(node, fontsize=13, color=NODE_COLORS[node], fontweight='bold')
        phase_axis(ax, base)
    axes[0].set_ylabel(ylabel)
    return finish(fig, output, filename, 'Mean of controller telemetry samples inside each phase window; node-wide, may include other workloads.\n'
                  'Shared y-axis from zero. ' + SOURCE_NOTE.split(';')[0] + '.')


def plot_latency_breakdown(base, prop, output):
    fig, ax = figure('Mean request latency decomposition', panels=1)
    x = list(range(len(base['phases'])))
    stacks = [{name: series(c, lambda q, key=key: q['latency_breakdown'][key])
               for name, key in zip(LATENCY_COLORS, ('vllm_first_token_mean_ms', 'vllm_decode_mean_ms', 'outside_vllm_mean_ms'))}
              for c in (base, prop)]
    stacked_pair(ax, x, stacks[0], stacks[1], LATENCY_COLORS)
    ax.set_ylabel('Mean latency per request (ms)')
    phase_axis(ax, base)
    handles = [Patch(facecolor=color, label=name) for name, color in LATENCY_COLORS.items()]
    handles += [Patch(facecolor='#BBBBBB', label='Baseline (left, solid)'),
                Patch(facecolor='white', edgecolor=INK, hatch=POLICY['Proposed']['hatch'], label='Proposed (right, hatched)')]
    coverage = {label: min(p['latency_breakdown']['coverage'] for p in c['phases'])
                for label, c in (('Baseline', base), ('Proposed', prop))}
    return finish(fig, output, 'ramp-latency-breakdown.png',
                  'vLLM server time from request timing fields; outside-vLLM = response − first token − decode (derived).\n'
                  f'Requests with server timing, min per phase: Baseline {coverage["Baseline"]:.0%}, Proposed {coverage["Proposed"]:.0%}.',
                  handles, [h.get_label() for h in handles], ncol=3)


def allocated(q):
    return q['resources']['allocated_gpu_pod_seconds']


def total_allocated(condition):
    return sum(v for v in series(condition, allocated) if v is not None)


def plot_allocated_compute(base, prop, output):
    return paired_bar_figure(
        output, 'ramp-allocated-compute.png', 'Allocated GPU-pod-seconds per phase', 'GPU-pod-seconds in phase window',
        base, prop, allocated,
        f'Total allocated: Baseline {total_allocated(base):.0f} vs Proposed {total_allocated(prop):.0f} GPU-pod-seconds.\n'
        'Observed pod allocation, not measured GPU work. ' + SOURCE_NOTE.split(';')[0] + '.')


def plot_appendix(base, prop, explore, output):
    fig, ax = figure('Appendix: post-hoc exploratory run vs primary policies', panels=1)
    x = list(range(len(base['phases'])))
    width = .27
    ax.bar([i - width for i in x], series(base, allocated), width, color=POLICY['Baseline']['color'],
           edgecolor=POLICY['Baseline']['color'], label='Baseline', zorder=3)
    ax.bar(x, series(prop, allocated), width, color='white', edgecolor=POLICY['Proposed']['color'],
           hatch=POLICY['Proposed']['hatch'], linewidth=1.8, linestyle='--', label='Proposed', zorder=3)
    ax.bar([i + width for i in x], series(explore, allocated), width, color='white', edgecolor=EXPLORATORY_COLOR,
           hatch='....', linewidth=1.8, linestyle=':', label='Exploratory (post-hoc)', zorder=3)
    ax.set_ylabel('Allocated GPU-pod-seconds in phase window')
    ax.set_ylim(bottom=0)
    phase_axis(ax, base)
    return finish(fig, output, 'appendix-exploratory-vs-primary.png',
                  'Post-hoc n_safe=10, knee=12, initial_mu=10, saturation 24: not a validated calibration; single run.\n'
                  f'Totals: Baseline {total_allocated(base):.0f}, Proposed {total_allocated(prop):.0f}, '
                  f'Exploratory {total_allocated(explore):.0f} GPU-pod-seconds.')


def make_plots(conditions, output):
    base, prop, explore = policies(conditions)
    plots = [
        line_figure(output, 'ramp-ttft-p90.png', 'TTFT p90 by load phase', 'TTFT p90 (ms)', base, prop,
                    'ttft_p90_ms', 'Successful requests.', reference=(1000, 'SLO 1000 ms')),
        line_figure(output, 'ramp-response-p90.png', 'Response time p90 by load phase', 'Response p90 (ms)', base, prop,
                    'response_p90_ms', 'Successful requests.', reference=(3000, 'SLO 3000 ms')),
        line_figure(output, 'ramp-slo-attainment.png', 'Joint SLO attainment by load phase', 'Attainment (% of all attempts)',
                    base, prop, 'joint_attainment_pct',
                    'Pass = valid, TTFT ≤1000 ms and response ≤3000 ms; failures count as misses.',
                    zoomed=False, reference=(90, '90%'), ylim=(0, 105)),
        paired_bar_figure(output, 'ramp-failed-requests.png', 'Failed requests per phase', 'Failed attempts (count)',
                          base, prop, lambda q: q['failed_attempts'], 'Nonwarmup attempts that were not valid successes.\n' + SOURCE_NOTE.split(';')[0] + '.'),
        plot_placement(base, prop, output),
        plot_allocated_compute(base, prop, output),
    ]
    for metric, label in METRICS:
        short = {'cpu_cores_used': 'cpu', 'ram_used_gb': 'ram', 'gpu_util_pct': 'gpu', 'vram_used_gb': 'vram'}[metric]
        plots.append(plot_resource(base, prop, output, metric, label, f'ramp-resource-{short}.png', f'Node {label.split(" (")[0]} by load phase'))
    plots.append(plot_latency_breakdown(base, prop, output))
    plots.append(plot_appendix(base, prop, explore, output))
    return plots


def generate(source: Path, output: Path):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Output must be outside the immutable source campaign')
    output.mkdir(parents=True, exist_ok=True)
    conditions = collect(source)
    primary = [condition for condition in conditions if condition['classification'] == 'primary']
    plots = make_plots(conditions, output)
    limitations = [
        'Each treatment is one sequential campaign run, not randomized or replicated; no confidence intervals or causal claim.',
        'Historical adaptive_calibrated identifier is retained only as provenance: post-hoc exploratory, not validated calibration.',
        'Autoscaler split is fixed 50:50 in all phases; ratio-axis sweep and latency-vs-ratio breakdown are unavailable.',
        'Output-token cap is fixed at 256; no token-cap sensitivity experiment. Token distributions remain in JSON only.',
        'Latency decomposition uses vLLM server timing: first token = server_ttft_ms, decode = server_gen_ms, outside vLLM = rtt_ms - both (derived residual: network, Envoy proxy, client). This is vLLM server time, not exact GPU time. Heuristic network_latency_ms/network_transport_ms/proxy_queue_ms fields and server_queue_ms (not additive with first token) are unused. Coverage per phase is in latency_breakdown.',
        'Scaling-signal caveat: both controllers log active_metric ttft, but TTFT p90 stayed about 95-230 ms against the 1000 ms target. Actual scale-ups were triggered by in-flight concurrency per replica exceeding the Little-law knee (Proposed, n_safe=6, knee=7) and GPU utilization above 80% plus 10% tolerance (Baseline), while the failing SLO was response time (decode about 2.5-3.3 s at 256 tokens).',
        'Successful-only p90 can conceal failures; always read the all-attempt attainment/failures plot and request counts alongside it.',
        'Phase windows include warmup and drain as recorded, but latency/attainment cohorts exclude warmup.',
        'Node telemetry is node-wide and may include other workloads; reported zeros are not proof a sensor was available.',
        'Resource accounting and Ready placement exclude unbracketed observations and gaps over 20 seconds; missing coverage is not zero.',
        'TTFT includes queueing, prefill, and transport; post-first-content time includes generation and transport. Marginal p90 components are not additive.',
        'Actual Ready placement may vary despite fixed gNB2:gNB3 UE attachment 50:50; changing attachment ratios belong to the separate mobility experiment.',
    ]
    for condition in conditions:
        observed = [phase['ue'] for phase in condition['phases']]
        if observed != list(UE_SEQUENCE):
            raise ValueError(f"{condition['condition']}: phase UE order {observed} differs from {list(UE_SEQUENCE)}")
    data = {
        'source': str(source), 'experiment': 'autoscaler', 'conditions': conditions,
        'definitions': {
            'valid_success': 'overnight_plot.valid: HTTP200, stream_valid, failure_type none, ttft_ms > 0; warmup excluded before grouping.',
            'percentile': 'overnight_plot.percentile: linearly interpolated empirical percentile, p90.',
            'phase_cohort': 'Nonwarmup request start_time in [measurement_start_time, measurement_end_time), matching phase workload_ue and split_str.',
            'windows_source': 'Each condition unified_benchmark_summary.json phases, sorted by measurement_start_time; no request-span inferred windows.',
            'direction': 'Ascending through first maximum UE phase inclusive; subsequent phases descending. Figures index phases by execution order P0-P8 (sorted by measurement_start_time), never by UE value, since UE values repeat.',
            'joint_attainment': 'Valid successes meeting both configured TTFT ≤1000ms and response ≤3000ms divided by all phase attempts.',
            'actual_usage_bins': 'Legacy descriptive bins retained in JSON: server usage positive integer completion_tokens only; inclusive bins 1–32,33–64,65–128,129–192,193–255,256. No chunk/token estimates.',
            'actual_usage_frequency': 'Exact positive integer completion_tokens frequencies from server_usage on valid successes. Percentages use known-usage requests as denominator; counts and unavailable-usage counts retained for every condition and phase.',
            'placement': 'Time-weighted actual per-node Ready non-deleting observer pods; left snapshot held to next sample only for gaps ≤20s, clipped to phase; divide by covered seconds.',
            'telemetry': 'Arithmetic sample mean of each node metric from corresponding controller telemetry.jsonl inside phase window; native telemetry GB units.',
            'resource': 'Exact-window phase-resource-summary reuse where available, otherwise overnight_plot.resource_accounting. Node-assigned allocated pods include deleting pods; Ready excludes deleting pods. Observed GPU-pod seconds, not device seconds or measured GPU work.',
            'timing': 'after_first_content_p90_ms (p90 of rtt_ms-ttft_ms) retained in data only.',
            'latency_breakdown': 'Mean per phase over valid nonwarmup requests with server_ttft_ms>0 and server_gen_ms>0: A=server_ttft_ms, B=server_gen_ms, C=rtt_ms-A-B (derived, never negative in this campaign). Coverage = timed/valid requests.',
            'legend_labels': 'Baseline = primary GPU HPA; Proposed = primary adaptive; Exploratory = post-hoc treatment, not validated calibration. Full provenance labels remain in conditions.',
            'categorical_phases': 'Nine equally spaced phases in execution order: UE 2,8,16,32,50,32,16,8,2; never a numeric UE axis.',
            'latency_points': 'Each marker is a phase empirical p90 from one run, not a repeated-trial mean or uncertainty interval; lines connect consecutive phases in execution order.',
            'paired_bars': 'Baseline left (solid), Proposed right (hatched, dashed outline) per phase. Bars start at zero; stacked bars use consistent colors.',
        },
        'limitations': limitations,
        'primary_conditions': [condition['condition'] for condition in primary],
        'acquisition_ue_sequence': list(UE_SEQUENCE),
        'plot_exclusions': [
            {
                'condition': condition['condition'],
                'reason': 'Post-hoc exploratory treatment, not validated calibration; omitted from default primary comparison figures.',
                'data_retained': 'Full condition, phase summaries, token distributions, placement, telemetry and resource data remain in conditions; immutable raw source is unchanged.',
            }
            for condition in conditions if condition['classification'] != 'primary'
        ],
        'token_cap_sensitivity': {
            'available': False, 'configured_cap': 256,
            'reason': 'Fixed cap 256; no independent token-cap sensitivity measured. Token-vs-latency plots omitted; actual integer frequencies shown instead.',
        },
        'ratio_breakdown': {'available': False, 'observed_splits': sorted({p['split'] for c in conditions for p in c['phases']}),
                            'reason': 'Fixed 50:50 attachment split; no ratio sweep in autoscaler experiment.'},
        'latency_breakdown_coverage': {
            condition['condition']: [phase['latency_breakdown']['coverage'] for phase in condition['phases']]
            for condition in conditions
        },
        'plots': plots,
    }
    (output / 'plot-data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Immutable completed campaign directory')
    parser.add_argument('--output', type=Path, required=True, help='Autoscaler experiment output directory outside source')
    args = parser.parse_args()
    generate(args.source, args.output)


if __name__ == '__main__':
    main()
