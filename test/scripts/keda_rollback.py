#!/usr/bin/env python3
"""Stop the owned KEDA scaler, adopt replica-only drift, then restore the Deployment.

Run only after independently verified client and controller drain. A durable
one-shot handoff record prevents automatic retry after an uncertain delete.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import keda_ownership
import ramp_cross_host
import ramp_rollback

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'controller'))
from config.settings import KubernetesSettings
from orchestrator import deployment_journal


def execute(capture_path: Path, capture_hash: str, journal_path: Path,
            coordinator_path: Path, coordinator_hash: str, deadline: float,
            result_path: Path, keda_uid: str) -> dict:
    if (not isinstance(keda_uid, str) or not keda_uid
            or isinstance(deadline, bool) or not isinstance(deadline, (int, float))
            or not math.isfinite(deadline) or deadline <= time.time()
            or not all(path.is_absolute() for path in (capture_path, journal_path, coordinator_path, result_path))):
        raise ValueError('absolute paths, expected KEDA UID and future finite deadline are required')
    mono_deadline = time.monotonic() + (deadline - time.time())

    def remaining_time():
        remaining = min(deadline - time.time(), mono_deadline - time.monotonic())
        if remaining <= 0 or not math.isfinite(remaining):
            raise TimeoutError('handoff deadline expired')
        return remaining

    capture = ramp_rollback._read_pinned(capture_path, capture_hash)
    evidence = ramp_rollback._read_pinned(coordinator_path, coordinator_hash)
    if (not isinstance(capture, dict) or not isinstance(evidence, dict)
            or evidence.get('state') not in ('completed', 'failed')
            or evidence.get('drain_verified') is not True
            or not ramp_cross_host.drained(evidence.get('drain_snapshots', {}))):
        raise RuntimeError('capture or cross-host drain evidence is invalid')
    if (set(capture) != {'context', 'uid', 'snapshot_sha256', 'snapshot_path', 'pre_run_spec'}
            or not isinstance(capture.get('snapshot_path'), str)
            or not Path(capture['snapshot_path']).is_absolute()):
        raise ValueError('invalid pinned Deployment capture')
    snapshot = ramp_rollback._read_pinned(Path(capture['snapshot_path']), capture['snapshot_sha256'])
    if (not isinstance(snapshot, dict) or snapshot.get('kind') != 'Deployment'
            or snapshot.get('metadata', {}).get('name') != 'vllm-edge-inference'
            or snapshot.get('metadata', {}).get('namespace') != 'services'
            or snapshot.get('metadata', {}).get('uid') != capture.get('uid')
            or snapshot.get('spec') != capture.get('pre_run_spec')):
        raise RuntimeError('pinned Deployment snapshot does not match capture')
    for role, snapshot in evidence['drain_snapshots'].items():
        for key in ('monitor', 'worker'):
            item = snapshot.get(key, {})
            if (item.get('condition') != evidence.get('condition')
                    or item.get('role') != role or item.get('deadline') != evidence.get('deadline')):
                raise RuntimeError('drain evidence does not match coordinator intent')
    context = capture.get('context')
    if not isinstance(context, str) or not context:
        raise ValueError('capture lacks Kubernetes context')
    with deployment_journal._locked_journal(str(journal_path), initialize=False) as path:
        record = deployment_journal._read_record(path, 'services', 'vllm-edge-inference')
        if record['uid'] != capture.get('uid') or record['initial_spec'] != capture.get('pre_run_spec'):
            raise RuntimeError('journal does not match the captured Deployment')
    before = keda_ownership.status(context, 'services', 'vllm-edge-inference',
                                   'vllm-edge-queue-baseline', timeout=min(15, remaining_time()))
    scaler = before.get('scaled_object')
    if (before['issues'] or not scaler or scaler['uid'] != keda_uid
            or len(before['hpas']) != 1 or not before['hpas'][0]['owned_by_campaign']
            or not before['hpas'][0]['targets_deployment']):
        raise RuntimeError('KEDA owner differs from the authorized initial owner')
    handoff_path = result_path.with_name(result_path.name + '.handoff.json')
    ramp_rollback._reserve(handoff_path)
    ramp_rollback._reserve(capture_path.with_name(capture_path.name + '.keda-handoff-once'))
    stage = {'state': 'pending', 'keda_uid': keda_uid,
             'resource_version': scaler['resourceVersion'], 'started': time.time()}
    ramp_rollback._save(handoff_path, stage)
    try:
        handoff = keda_ownership.handoff(context, 'services', 'vllm-edge-inference',
                                         'vllm-edge-queue-baseline', keda_uid,
                                         scaler['resourceVersion'], timeout=remaining_time())
        stage.update(state='keda_stopped', handoff=handoff, stopped_at=time.time())
        ramp_rollback._save(handoff_path, stage)
        from kubernetes import client, config
        config.load_kube_config(config_file=KubernetesSettings().kubeconfig_path, context=context)

        class DeadlineApps:
            def __init__(self):
                self.api = client.AppsV1Api()

            def read_namespaced_deployment(self, **kwargs):
                return self.api.read_namespaced_deployment(
                    **kwargs, _request_timeout=min(15, remaining_time()))

        adopted = deployment_journal.adopt_replica_count(
            DeadlineApps(), str(journal_path), 'services', 'vllm-edge-inference')
        stage.update(state='replicas_adopted', adopted_resource_version=adopted['resource_version'],
                     adopted_at=time.time())
        ramp_rollback._save(handoff_path, stage)
        if not keda_ownership.status(
                context, 'services', 'vllm-edge-inference', 'vllm-edge-queue-baseline',
                timeout=min(15, remaining_time()))['python_safe']:
            raise RuntimeError('exclusive Python/rollback ownership is not verified')
        result = ramp_rollback.execute_from_journal(
            capture_path, capture_hash, journal_path, coordinator_path, coordinator_hash,
            min(deadline, time.time() + remaining_time()), result_path)
        stage.update(state='verified', completed_at=time.time())
        ramp_rollback._save(handoff_path, stage)
        return result
    except Exception as exc:
        stage.update(state='unverified', error=f'{type(exc).__name__}: {exc}', ended=time.time())
        ramp_rollback._save(handoff_path, stage)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--capture-sha256', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--coordinator', type=Path, required=True)
    parser.add_argument('--coordinator-sha256', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--keda-uid', required=True)
    args = parser.parse_args()
    try:
        execute(args.capture, args.capture_sha256, args.journal, args.coordinator,
                args.coordinator_sha256, args.deadline, args.result, args.keda_uid)
    except Exception as exc:
        print(f'KEDA rollback unverified: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
