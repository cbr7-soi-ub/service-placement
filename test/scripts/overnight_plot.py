#!/usr/bin/env python3
"""Rebuild every attempted experiment's plots from durable raw artifacts.

Resource summaries distinguish measured phase windows from full worker lifetimes
(worker.json started through ended, excluding post-exit UE cleanup). Integrals
hold each observer pod snapshot until the next sample only when the gap is at
most 20 seconds; missing intervals are never extrapolated or treated as zero.
Allocated means node-assigned observed pods, including deleting pods; Ready
excludes deleting pods. These are GPU-pod proxies, not GPU-device measurements.
Worker windows can overlap (especially controllers and clients): do not add them.
The historically named adaptive_calibrated attempt is post-hoc exploratory
(N_safe=10, N_knee=12, initial_mu=10, saturation=24), not an independently
validated calibration. Historical condition identifiers and failed attempts stay.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(path: Path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # An active writer may have a final partial line; never invent it.
    return result


def percentile(values, percent):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * percent / 100
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (pos - low)


def valid(record):
    return record.get('http_status') == 200 and record.get('stream_valid', False) and record.get('failure_type', 'none') == 'none' and record.get('ttft_ms', 0) > 0


def metric_total(observation, name):
    samples = observation.get('metrics', {}).get(name, [])
    values = []
    for sample in samples:
        try:
            value = float(sample['value'][1])
            if math.isfinite(value):
                values.append(value)
        except (ValueError, KeyError, IndexError):
            continue
    return sum(values) if values else None


def resource_accounting(observer, start, end):
    """Integrate only bracketed observations within the exact [start, end] window."""
    allocated_seconds = ready_seconds = covered_seconds = 0.0
    util_integral = util_covered = 0.0
    missing = []
    cursor = start

    def missing_interval(left, right, reason):
        if missing and missing[-1]['end_time'] == left and missing[-1]['reason'] == reason:
            missing[-1]['end_time'] = right
        else:
            missing.append({'start_time': left, 'end_time': right, 'reason': reason})

    for left, right in zip(observer, observer[1:]):
        interval_start = max(start, left['timestamp'])
        interval_end = min(end, right['timestamp'])
        if interval_end <= interval_start:
            continue
        if interval_start > cursor:
            missing_interval(cursor, interval_start, 'no_bracketing_observer_samples')
        dt = interval_end - interval_start
        if right['timestamp'] - left['timestamp'] > 20:
            missing_interval(interval_start, interval_end, 'observer_gap_exceeds_20_seconds')
        elif 'pods' not in left:
            missing_interval(interval_start, interval_end, 'pod_observation_missing')
        else:
            covered_seconds += dt
            allocated_seconds += dt * sum(bool(p.get('node')) for p in left['pods'])
            ready_seconds += dt * sum(p.get('ready', False) and not p.get('deleting', False) for p in left['pods'])
            active_nodes = {p['node'] for p in left['pods'] if p.get('node')}
            utilization = [float(sample['value'][1]) for sample in left.get('metrics', {}).get('gpu_util', [])
                           if sample.get('metric', {}).get('node') in active_nodes and math.isfinite(float(sample['value'][1]))]
            if active_nodes and len(utilization) == len(active_nodes):
                util_integral += dt * sum(utilization) / len(utilization)
                util_covered += dt
        cursor = interval_end
    if cursor < end:
        missing_interval(cursor, end, 'no_bracketing_observer_samples')
    duration = end - start
    return {
        'window_start_time': start, 'window_end_time': end, 'window_duration_s': duration,
        'allocated_gpu_pod_seconds': allocated_seconds if covered_seconds else None,
        'ready_gpu_pod_seconds': ready_seconds if covered_seconds else None,
        'resource_covered_seconds': covered_seconds,
        'resource_uncovered_seconds': max(0.0, duration - covered_seconds),
        'resource_observation_coverage': covered_seconds / duration,
        'resource_missing_intervals': missing,
        'resource_accounting_scope': 'Observed intervals only; missing coverage is not zero usage.',
        'resource_integration_method': 'Left-snapshot hold to next sample; gaps >20s excluded; no extrapolation.',
        'allocation_definition': 'Node-assigned observed vLLM pods, including deleting pods (GPU-pod proxy).',
        'ready_definition': 'Ready observed vLLM pods excluding deleting pods (GPU-pod proxy).',
        'mean_active_gpu_util_pct': util_integral / util_covered if util_covered else None,
        'gpu_util_covered_seconds': util_covered,
        'gpu_util_observation_coverage': util_covered / duration,
    }


def condition_label(name):
    if 'ramp_adaptive_calibrated' in name:
        return name + ' — post-hoc exploratory, not validated calibration'
    return name


def plot_campaign(root: Path):
    observer = sorted(rows(root / 'observer.jsonl'), key=lambda sample: sample['timestamp'])
    summaries = []
    full_run_reports = []
    for condition in sorted(p for p in root.iterdir() if p.is_dir() and p.name != 'snapshots'):
        files = list(condition.glob('requests_*.jsonl'))
        traces = [r for file in files for r in rows(file) if not r.get('is_warmup')]
        if not traces and not any((condition / name).exists() for name in ['worker.json', 'status.json', 'launch.json']):
            continue
        state = {}
        worker = {}
        for name in ['worker.json', 'status.json']:
            try:
                record = json.loads((condition / name).read_text())
                state.update(record)
                if name == 'worker.json':
                    worker = record
            except (FileNotFoundError, json.JSONDecodeError):
                pass
        full_run = {
            'condition': condition.name, 'state': state.get('state', 'recorded'),
            'role': worker.get('role'), 'window_source': 'worker.json started/ended',
            'window_scope': 'Worker lifetime; includes setup, warmup, transitions and drain, but excludes post-exit UE cleanup. Overlapping worker windows are not additive.',
        }
        worker_start, worker_end = worker.get('started'), worker.get('ended')
        if isinstance(worker_start, (int, float)) and isinstance(worker_end, (int, float)) and math.isfinite(worker_start) and math.isfinite(worker_end) and worker_end > worker_start:
            full_run.update(resource_accounting(observer, worker_start, worker_end), accounting_status='available')
        else:
            full_run.update(accounting_status='unavailable', window_start_time=worker_start,
                            window_end_time=worker_end, allocated_gpu_pod_seconds=None,
                            ready_gpu_pod_seconds=None, resource_observation_coverage=None,
                            missing_coverage_reason='No complete positive-duration worker started/ended interval; request spans are not a full-run substitute.')
        full_run_reports.append(full_run)
        summary = {'condition': condition.name, 'label': condition_label(condition.name),
                   'state': state.get('state', 'recorded'), 'points': [], 'plots': ['experiment.png'],
                   'full_run_resources': full_run,
                   'treatment': ({'classification': 'post-hoc exploratory; not validated calibration',
                                  'n_safe': 10, 'n_knee': 12, 'initial_mu_rps': 10, 'saturation_ues': 24}
                                 if 'ramp_adaptive_calibrated' in condition.name else None),
                   'note': 'Rates require explicit phase boundaries; request spans are not full-run resource windows.'}
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
        fig.suptitle(condition_label(condition.name) + ' — ' + state.get('state', 'recorded'), fontsize=10)
        if not traces:
            for axis in axes:
                axis.set_axis_off()
            detail = 'No measured request records available.\n' + str(state.get('error', state.get('state', 'starting')))
            axes[0].text(.03, .9, textwrap.fill(detail, width=95), va='top', transform=axes[0].transAxes)
            fig.savefig(condition / 'experiment.png', dpi=140)
            plt.close(fig)
            summary.update(first_request=None, last_completion=None,
                           note='No measured requests; attempted condition retained. See full_run_resources for worker-window accounting.')
            (condition / 'analysis.json').write_text(json.dumps(summary, indent=2))
            summaries.append(summary)
            continue
        start = min(r['start_time'] for r in traces)
        end = max(r['end_time'] for r in traces)
        buckets = defaultdict(list)
        for record in traces:
            buckets[int((record['start_time'] - start) // 10)].append(record)
        times, ttft, response, attainment = [], [], [], []
        for bucket, records in sorted(buckets.items()):
            times.append(bucket * 10)
            successes = [r for r in records if valid(r)]
            ttft.append(percentile([r['ttft_ms'] for r in successes], 90))
            response.append(percentile([r['rtt_ms'] for r in successes], 90))
            attainment.append(100 * sum(valid(r) and r['ttft_ms'] <= 1000 and r['rtt_ms'] <= 3000 for r in records) / len(records))
        axes[0].plot(times, ttft, label='Successful TTFT P90 (ms)')
        axes[0].plot(times, response, label='Successful response P90 (ms)')
        axes[0].axhline(1000, ls='--', color='gray', alpha=.6)
        axes[0].axhline(3000, ls=':', color='gray', alpha=.6)
        axes[0].set_ylabel('Latency (ms)')
        axes[0].legend(loc='upper left')
        axes[1].plot(times, attainment, label='All-attempt joint SLO attainment (%)')
        axes[1].set_ylim(-2, 102)
        axes[1].axhline(90, ls='--', color='gray')
        axes[1].set_ylabel('Attainment (%)')
        axes[1].legend(loc='lower left')
        measured = [o for o in observer if start <= o['timestamp'] <= end]
        if measured:
            obs_t = [o['timestamp'] - start for o in measured]
            ready = [sum(p['ready'] and not p['deleting'] for p in o.get('pods', [])) if 'pods' in o else None for o in measured]
            waiting = [metric_total(o, 'waiting') for o in measured]
            axes[2].step(obs_t, ready, where='post', label='Actual Ready GPU replicas')
            axes[2].plot(obs_t, waiting, label='Waiting requests')
        axes[2].set_ylabel('Count')
        axes[2].set_xlabel('Seconds since first measured attempt; transitions retained')
        if measured:
            axes[2].legend(loc='upper left')
        for axis in axes:
            axis.grid(alpha=.2)
        fig.savefig(condition / 'experiment.png', dpi=140)
        plt.close(fig)
        groups = defaultdict(list)
        for record in traces:
            groups[(record.get('workload_ue'), record.get('split_str'))].append(record)
        point_summaries = []
        for (ue, split), records in groups.items():
            good = sum(valid(r) and r['ttft_ms'] <= 1000 and r['rtt_ms'] <= 3000 for r in records)
            successes = [r for r in records if valid(r)]
            point_summaries.append({'ue': ue, 'split': split, 'attempts': len(records), 'completed': len(successes),
                'joint_pass': good, 'joint_pass_pct': 100 * good / len(records),
                'ttft_p90_ms': percentile([r['ttft_ms'] for r in successes], 90),
                'response_p90_ms': percentile([r['rtt_ms'] for r in successes], 90),
                'output_tokens_mean': statistics.mean(r.get('completion_tokens', r.get('tokens_produced', 0)) or 0 for r in successes) if successes else None,
                'failures': len(records) - len(successes)})
        summary.update(first_request=start, last_completion=end, points=point_summaries)
        (condition / 'analysis.json').write_text(json.dumps(summary, indent=2))
        summaries.append(summary)
    (root / 'analysis-index.json').write_text(json.dumps(summaries, indent=2))
    (root / 'full-run-resource-summary.json').write_text(json.dumps(full_run_reports, indent=2))
    phase_reports = []
    for condition in sorted(p for p in root.iterdir() if p.is_dir()):
        status_path = condition / 'status.json'
        if status_path.exists() and json.loads(status_path.read_text()).get('state') == 'invalid':
            continue
        phases = [event for file in condition.glob('phases_*.jsonl') for event in rows(file) if event.get('event') == 'phase_completed']
        for index, phase in enumerate(phases):
            start = phase['measurement_start_time']
            end = phase['measurement_end_time']
            report = dict(phase, condition=condition.name, phase_index=index,
                          window_scope='Measured phase only; excludes warmup and inter-phase intervals.',
                          **resource_accounting(observer, start, end))
            phase_reports.append(report)
    (root / 'phase-resource-summary.json').write_text(json.dumps(phase_reports, indent=2))
    calibration_groups = {}
    for phase in phase_reports:
        name = phase['condition']
        if name.endswith('calibration_primary128') or name.endswith('calibration_tokens256'):
            calibration_groups.setdefault(name, []).append(phase)
    if calibration_groups:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        fig.suptitle('One-replica calibration — default max-num-seqs, balanced attachment')
        for name, points in sorted(calibration_groups.items()):
            points.sort(key=lambda point: point['workload_ue'])
            xs = [p['workload_ue'] for p in points]
            label = '256 output-token cap' if name.endswith('tokens256') else '128 output-token cap'
            axes[0, 0].plot(xs, [p['ttft_p90_ms'] if p['success_requests'] else None for p in points], marker='o', label=label)
            axes[0, 1].plot(xs, [p['rtt_p90_ms'] if p['success_requests'] else None for p in points], marker='o', label=label)
            axes[1, 0].plot(xs, [p['all_attempt_joint_attainment_pct'] for p in points], marker='o', label=label)
            axes[1, 1].plot(xs, [p['mean_active_gpu_util_pct'] for p in points], marker='o', label=label)
        axes[0, 0].axhline(1000, ls='--', color='gray')
        axes[0, 1].axhline(3000, ls='--', color='gray')
        axes[1, 0].axhline(90, ls='--', color='gray')
        for axis, ylabel in zip(axes.flat, ['Successful TTFT P90 (ms)', 'Successful response P90 (ms)', 'All-attempt joint attainment (%)', 'Active-node GPU utilization (%)']):
            axis.set_xlabel('Requesting UEs (50:50 attachment)')
            axis.set_ylabel(ylabel)
            axis.grid(alpha=.2)
        axes[1, 0].set_ylim(-2, 102)
        axes[1, 1].set_ylim(-2, 102)
        axes[0, 0].legend()
        fig.savefig(root / 'calibration-curves.png', dpi=140)
        plt.close(fig)
    if phase_reports:
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
        for condition_name in sorted({p['condition'] for p in phase_reports}):
            points = [p for p in phase_reports if p['condition'] == condition_name]
            xs = [p['phase_index'] for p in points]
            axes[0].plot(xs, [p['all_attempt_joint_attainment_pct'] for p in points], marker='o', label=condition_label(condition_name))
            axes[1].plot(xs, [p['workload_ue'] for p in points], marker='o', label=condition_label(condition_name))
            axes[2].plot(xs, [p['allocated_gpu_pod_seconds'] / p['duration_s'] if p['resource_observation_coverage'] >= .9 else None for p in points], marker='o', label=condition_label(condition_name))
        axes[0].axhline(90, ls='--', color='gray')
        axes[0].set_ylabel('All-attempt joint attainment (%)')
        axes[0].set_ylim(-2, 102)
        axes[1].set_ylabel('Requesting UEs')
        axes[2].set_ylabel('Allocated pod·s / phase duration\n(≥90% observation coverage)')
        axes[2].set_xlabel('Measured phase index within each condition')
        for axis in axes:
            axis.grid(alpha=.2)
        axes[0].legend(fontsize=7, ncol=2)
        fig.savefig(root / 'condition-comparison.png', dpi=140)
        plt.close(fig)
    ramp_groups = {
        'GPU-HPA-like (80% target)': [p for p in phase_reports if p['condition'].endswith('ramp_gpu_hpa')],
        'Proposed Adaptive (primary, N_safe=6)': [p for p in phase_reports if p['condition'].endswith('ramp_adaptive')],
        'Adaptive (post-hoc exploratory N_safe=10; not validated calibration)': [p for p in phase_reports if p['condition'].endswith('ramp_adaptive_calibrated')],
    }
    if any(ramp_groups.values()):
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
        fig.suptitle('Experiment A — Balanced 50:50 Ramp (256-token cap)\nPrimary comparison plus separately labeled post-hoc exploratory attempt')
        for label, points in ramp_groups.items():
            if not points:
                continue
            points.sort(key=lambda p: p['phase_index'])
            xs = [p['phase_index'] for p in points]
            alloc_tot = sum(p['allocated_gpu_pod_seconds'] or 0 for p in points)
            ready_tot = sum(p['ready_gpu_pod_seconds'] or 0 for p in points)
            covered = sum(p['resource_covered_seconds'] for p in points)
            duration = sum(p['window_duration_s'] for p in points)
            resource_label = f'phase-window observed ready={ready_tot:.0f}, alloc={alloc_tot:.0f} pod·s; coverage={covered / duration:.1%}' if covered else 'phase-window resources unavailable'
            axes[0].plot(xs, [p['all_attempt_joint_attainment_pct'] for p in points], marker='o',
                         label=f'{label}\n({resource_label}; not full-run totals)')
            axes[1].plot(xs, [p['rtt_p90_ms'] for p in points], marker='o', label=f'{label} Response P90')
            axes[1].plot(xs, [p['ttft_p90_ms'] for p in points], marker='s', ls='--', label=f'{label} TTFT P90')
            axes[2].plot(xs, [p['ready_gpu_pod_seconds'] / p['duration_s'] if p['resource_observation_coverage'] >= .9 else None for p in points], marker='o',
                         label=f'{label} Ready pod·s / phase duration (≥90% coverage)')
            if 'Adaptive' in label:
                axes[2].set_xticks(xs, [f"P{p['phase_index']}\n({p['workload_ue']} UEs)" for p in points])
        axes[0].axhline(90, ls='--', color='gray')
        axes[0].set_ylabel('Joint SLO Attainment (%)')
        axes[0].set_ylim(-2, 102)
        axes[0].legend(loc='lower left')
        axes[1].axhline(3000, ls='--', color='gray', label='Response SLO (3000 ms)')
        axes[1].axhline(1000, ls=':', color='gray', label='TTFT SLO (1000 ms)')
        axes[1].set_ylabel('Latency P90 (ms)')
        axes[1].legend(loc='upper left', ncol=2, fontsize=8)
        axes[2].set_ylabel('Phase-window Ready replicas\n(partial integrals; ≥90% coverage)')
        axes[2].set_xlabel('Balanced 50:50 Ramp Plateau (300s each)')
        axes[2].legend(loc='upper left')
        for axis in axes:
            axis.grid(alpha=.2)
        fig.savefig(root / 'ramp-comparison.png', dpi=140)
        plt.close(fig)
    mob_groups = {
        'No-Rescheduling Baseline (Static)': [p for p in phase_reports if 'mobility_static_' in p['condition']],
        'Proposed Mobility-Aware (Adaptive R=1)': [p for p in phase_reports if 'mobility_adaptive_' in p['condition']],
    }
    if any(mob_groups.values()):
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
        fig.suptitle('Experiment B — Low-Load Attachment Mobility (10 UEs, max-replicas=1)')
        for label, points in mob_groups.items():
            if not points:
                continue
            points.sort(key=lambda p: p['condition'])
            xs = list(range(len(points)))
            axes[0].plot(xs, [p['all_attempt_joint_attainment_pct'] for p in points], marker='o', label=label)
            axes[1].plot(xs, [p['rtt_p90_ms'] if p['success_requests'] else None for p in points], marker='o', label=f'{label} Response P90')
            axes[1].plot(xs, [p['ttft_p90_ms'] if p['success_requests'] else None for p in points], marker='s', ls='--', label=f'{label} TTFT P90')
            gnb3_frac = []
            for p in points:
                s, e = p['measurement_start_time'], p['measurement_end_time']
                obs = [o for o in observer if s <= o['timestamp'] <= e and 'pods' in o]
                if obs:
                    g3 = sum(any(pod.get('node') == 'gnb-3' and pod.get('ready') for pod in o['pods']) for o in obs) / len(obs)
                else:
                    g3 = None
                gnb3_frac.append(g3)
            axes[2].plot(xs, gnb3_frac, marker='o', label=f'{label} Ready Fraction on gnb-3')
            if len(points) >= 13:
                axes[2].set_xticks(xs, [f"S{i}\n({p['split_str']})" for i, p in enumerate(points)], fontsize=8)
        axes[0].axhline(90, ls='--', color='gray')
        axes[0].set_ylabel('Joint SLO Attainment (%)')
        axes[0].set_ylim(-2, 102)
        axes[0].legend(loc='lower left')
        axes[1].axhline(3000, ls='--', color='gray')
        axes[1].axhline(1000, ls=':', color='gray')
        axes[1].set_ylabel('Latency P90 (ms)')
        axes[1].legend(loc='upper left', ncol=2, fontsize=8)
        axes[2].set_ylabel('Pod Fraction on gnb-3')
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].set_xlabel('Mobility Attachment Step (gNB-2:gNB-3 share, 10 UEs total)')
        axes[2].legend(loc='upper left')
        for axis in axes:
            axis.grid(alpha=.2)
        fig.savefig(root / 'mobility-comparison.png', dpi=140)
        plt.close(fig)
    return summaries


def live_figure(root: Path):
    observer = sorted(rows(root / 'observer.jsonl'), key=lambda sample: sample['timestamp'])
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    fig.suptitle(root.name + ' — recorded remote observations')
    if not observer:
        axes[0].text(.1, .5, 'No remote observations recorded', transform=axes[0].transAxes)
        return fig
    last_observation = datetime.fromtimestamp(observer[-1]['timestamp'], timezone.utc).isoformat(timespec='seconds')
    fig.suptitle(root.name + '\nHistorical observer viewport — final recorded sample: ' + last_observation, fontsize=11)
    start = observer[0]['timestamp']
    # Historical viewport only; full histories remain in per-experiment figures/raw files.
    cutoff = observer[-1]['timestamp'] - 1800
    observer = [sample for sample in observer if sample['timestamp'] >= cutoff]
    xs = [(o['timestamp'] - start) / 60 for o in observer]
    for node in ['core-5g', 'gnb-2', 'gnb-3']:
        ys = [sum(p['ready'] and not p['deleting'] and p['node'] == node for p in o.get('pods', [])) if 'pods' in o else None for o in observer]
        axes[0].step(xs, ys, where='post', label=node)
    axes[0].set_ylabel('Ready replicas')
    axes[0].legend(ncol=3)
    for metric in ['running', 'waiting']:
        axes[1].plot(xs, [metric_total(o, metric) for o in observer], label=metric)
    axes[1].set_ylabel('Requests')
    axes[1].legend()
    for node in ['core-5g', 'gnb-2', 'gnb-3']:
        values = []
        for observation in observer:
            samples = observation.get('metrics', {}).get('ttft_p90_s', [])
            numbers = [float(s['value'][1]) * 1000 for s in samples if s.get('metric', {}).get('node') == node and math.isfinite(float(s['value'][1]))]
            values.append(max(numbers) if numbers else None)
        axes[3].plot(xs, values, label=node)
    axes[3].axhline(1000, ls='--', color='gray')
    axes[3].set_ylabel('Server TTFT P90 (ms)')
    axes[3].set_xlabel('Campaign observation time (minutes)')
    axes[3].legend(ncol=3)
    for node in ['core-5g', 'gnb-2', 'gnb-3']:
        values = []
        for observation in observer:
            values.append(next((float(s['value'][1]) for s in observation.get('metrics', {}).get('gpu_util', []) if s.get('metric', {}).get('node') == node), None))
        axes[2].plot(xs, values, label=node)
    axes[2].set_ylabel('GPU utilization (%)')
    axes[2].legend(ncol=3)
    axes[-1].set_xlim(max(0, xs[-1] - 30), max(.1, xs[-1] + .1))
    for axis in axes:
        axis.grid(alpha=.2)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', required=True)
    args = parser.parse_args()
    root = Path(args.results_dir)
    result = plot_campaign(root)
    fig = live_figure(root)
    fig.savefig(root / 'live.png', dpi=140)
    plt.close(fig)
    print(f'Plotted {len(result)} recorded conditions in {root}')
