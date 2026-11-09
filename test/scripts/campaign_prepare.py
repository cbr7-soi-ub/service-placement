#!/usr/bin/env python3
"""Bounded, one-shot preparation of the serving Deployment on the core host.

Capture creates exclusive snapshot and capture files and initializes the ownership
journal. Restart is one-shot: retain all files after any failure and investigate
before proceeding. The journal is not a cluster-wide lock. With --readiness-gate,
rollout is intentionally not awaited; the mobility gate must make pods ready.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import ramp_journal
import ramp_supervisor
from orchestrator import deployment_journal

NAMESPACE = 'services'
NAME = 'vllm-edge-inference'
ANNOTATION = 'kubectl.kubernetes.io/restartedAt'
GATE = 'services.5g-placement.io/tc-ready'


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('preparation deadline expired; preserve evidence and investigate')
    return remaining


def _exclusive_json(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _apps(context, deadline, expected=None):
    from kubernetes import client, config
    from config.settings import KubernetesSettings
    _remaining(deadline)
    config.load_kube_config(config_file=KubernetesSettings().kubeconfig_path, context=context)
    api = client.AppsV1Api()

    class DeadlineApps:
        def read_namespaced_deployment(self, **kwargs):
            response = api.read_namespaced_deployment(**kwargs, _request_timeout=_remaining(deadline))
            if expected is not None:
                uid, _, spec = deployment_journal._deployment(response, NAMESPACE, NAME)
                if uid != expected[0] or spec != expected[1]:
                    raise RuntimeError('Deployment differs from authorized pre-restart state')
            return response

        def patch_namespaced_deployment(self, **kwargs):
            return api.patch_namespaced_deployment(**kwargs, _request_timeout=_remaining(deadline))

    return DeadlineApps()


def capture(context, snapshot_path, capture_path, journal_path, deadline):
    result = ramp_supervisor.capture_deployment(context, _remaining(deadline), snapshot_path)
    _remaining(deadline)
    _exclusive_json(capture_path, result)
    digest = hashlib.sha256(capture_path.read_bytes()).hexdigest()
    initialized = ramp_journal.initialize(capture_path, digest, journal_path,
                                          apps=_apps(context, deadline))
    _remaining(deadline)
    return {**initialized, 'capture': str(capture_path), 'snapshot': str(snapshot_path),
            'snapshot_sha256': result['snapshot_sha256']}


def restart(context, capture_path, digest, journal_path, gate, deadline):
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('a lowercase capture SHA-256 is required')
    raw = capture_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError('capture digest changed')
    captured = json.loads(raw)
    if not isinstance(captured, dict) or captured.get('context') != context:
        raise RuntimeError('capture context mismatch')
    snapshot_path = Path(captured.get('snapshot_path', ''))
    if not snapshot_path.is_absolute():
        raise RuntimeError('invalid snapshot path')
    snapshot_raw = snapshot_path.read_bytes()
    if hashlib.sha256(snapshot_raw).hexdigest() != captured.get('snapshot_sha256'):
        raise RuntimeError('snapshot digest changed')
    snapshot = json.loads(snapshot_raw)
    meta = snapshot.get('metadata', {})
    if (snapshot.get('kind') != 'Deployment' or meta.get('name') != NAME
            or meta.get('namespace') != NAMESPACE or meta.get('uid') != captured.get('uid')
            or snapshot.get('spec') != captured.get('pre_run_spec')):
        raise RuntimeError('snapshot does not match capture')
    with deployment_journal._locked_journal(str(journal_path), initialize=False) as path:
        record = deployment_journal._read_record(path, NAMESPACE, NAME)
        if (record['uid'] != captured.get('uid') or record['initial_spec'] != captured.get('pre_run_spec')
                or record['spec'] != record['initial_spec']):
            raise RuntimeError('journal does not match the captured baseline')
    before = record['spec']
    after = copy.deepcopy(before)
    template = after.get('template')
    if not isinstance(template, dict) or not isinstance(template.get('metadata'), dict) or not isinstance(template.get('spec'), dict):
        raise RuntimeError('invalid Deployment pod template')
    existing_gates = template['spec'].get('readinessGates', [])
    if not isinstance(existing_gates, list) or any(not isinstance(item, dict) for item in existing_gates):
        raise RuntimeError('invalid readiness gates')
    if not gate and any(item.get('conditionType') == GATE for item in existing_gates):
        raise RuntimeError('existing tc readiness gate prevents ungated rollout verification')
    annotations = template['metadata'].setdefault('annotations', {})
    if not isinstance(annotations, dict):
        raise RuntimeError('invalid template annotations')
    now = time.time_ns()
    value = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(now // 1_000_000_000)) + f'.{now % 1_000_000_000:09d}Z'
    if annotations.get(ANNOTATION) == value:
        raise RuntimeError('restart annotation is unchanged')
    annotations[ANNOTATION] = value
    body = {'spec': {'template': {'metadata': {'annotations': {ANNOTATION: value}}}}}
    if gate:
        gates = template['spec'].setdefault('readinessGates', [])
        if not isinstance(gates, list) or any(not isinstance(item, dict) for item in gates):
            raise RuntimeError('invalid readiness gates')
        if not any(item.get('conditionType') == GATE for item in gates):
            gates.append({'conditionType': GATE})
            body['spec']['template']['spec'] = {'readinessGates': gates}
    apps = _apps(context, deadline, (record['uid'], before))
    _remaining(deadline)
    intent_path = Path(str(journal_path) + '.serving-restart-intent')
    _exclusive_json(intent_path, {'context': context, 'capture_sha256': digest, 'uid': record['uid'],
                                  'before_spec': before, 'expected_spec': after, 'request': body,
                                  'state': 'pending', 'started_at': time.time()})
    response = deployment_journal.patch_deployment(apps, str(journal_path), NAMESPACE, NAME, body)
    uid, _, actual = deployment_journal._deployment(response, NAMESPACE, NAME)
    if uid != record['uid'] or actual != after:
        raise RuntimeError('patch response differs from intended UID/spec; investigate')
    if not gate:
        # Use an unguarded reader: the expected spec is now the patched one.
        reader = _apps(context, deadline)
        while True:
            obj = json.loads(reader.read_namespaced_deployment(name=NAME, namespace=NAMESPACE,
                                                               _preload_content=False).data)
            metadata, status = obj.get('metadata', {}), obj.get('status', {})
            if metadata.get('uid') != uid or obj.get('spec') != after:
                raise RuntimeError('Deployment changed while waiting for rollout')
            generation = metadata.get('generation')
            replicas = after.get('replicas', 1)
            if (type(generation) is int and type(replicas) is int and replicas >= 0
                    and type(status.get('observedGeneration')) is int
                    and status['observedGeneration'] >= generation
                    and all(status.get(key, 0) == replicas for key in
                            ('replicas', 'updatedReplicas', 'readyReplicas', 'availableReplicas'))
                    and status.get('unavailableReplicas', 0) == 0):
                break
            time.sleep(min(1, _remaining(deadline)))
    _remaining(deadline)
    result = {'state': 'restarted' if not gate else 'restart_submitted', 'uid': uid,
              'journal': str(journal_path), 'intent': str(intent_path), 'readiness_gate': gate}
    _exclusive_json(Path(str(journal_path) + '.serving-restart-result'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('capture', 'restart'):
        p = sub.add_parser(name)
        p.add_argument('--context', required=True)
        p.add_argument('--deadline', required=True, type=float, help='per-command seconds')
        p.add_argument('--capture', required=True, type=Path)
        p.add_argument('--journal', required=True, type=Path)
        if name == 'capture':
            p.add_argument('--snapshot', required=True, type=Path)
        else:
            p.add_argument('--capture-sha256', required=True)
            p.add_argument('--readiness-gate', action='store_true')
    args = parser.parse_args()
    try:
        if (not args.context.strip() or args.context.startswith('-') or
                not math.isfinite(args.deadline) or args.deadline <= 0):
            raise ValueError('explicit context and positive finite deadline required')
        paths = [args.capture, args.journal] + ([args.snapshot] if args.command == 'capture' else [])
        if any(not p.is_absolute() or not p.parent.is_dir() for p in paths) or len(set(paths)) != len(paths):
            raise ValueError('distinct absolute paths in existing directories required')
        deadline = time.monotonic() + args.deadline
        def expired(_signum, _frame):
            raise TimeoutError('preparation deadline expired; preserve evidence and investigate')
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, args.deadline)
        try:
            if args.command == 'capture':
                result = capture(args.context, args.snapshot, args.capture, args.journal, deadline)
            else:
                result = restart(args.context, args.capture, args.capture_sha256, args.journal,
                                 args.readiness_gate, deadline)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
