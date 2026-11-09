#!/usr/bin/env python3
"""One-shot rollback of the approved services Deployment, not a campaign launcher.

The input capture must be produced by ramp_supervisor.capture_deployment before
any mutation. The owned spec must be the exact last spec written by the campaign,
not one obtained from a fresh read. Hashes are passed separately by the caller.
Only this Deployment's spec (including its placement) is in scope. No Open5GS,
Envoy, controller, remote process, UE or network state is changed or verified.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

TARGET = 'deployment/vllm-edge-inference'
NAMESPACE = 'services'


def _read_pinned(path: Path, digest: str) -> object:
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('expected a lowercase SHA-256 digest')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(f'pinned input changed: {path}')
    return json.loads(raw)


def _save(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _reserve(path: Path) -> None:
    # No second invocation may use this result, including after a crash or timeout.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write('{"state":"starting"}\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _kubectl(context: str, args: list[str], timeout: float) -> str:
    result = subprocess.run(['kubectl', '--context', context, '--request-timeout',
                             f'{timeout}s', '-n', NAMESPACE, *args],
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'kubectl failed ({result.returncode}): {result.stderr[-2000:]}')
    return result.stdout


def execute(capture_path: Path, capture_sha256: str, owned_path: Path,
            owned_sha256: str, deadline: float, result_path: Path) -> dict:
    """Attempt exactly once; unresolved mutation outcomes require investigation."""
    if not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError('a future finite rollback deadline is required')
    monotonic_deadline = time.monotonic() + (deadline - time.time())

    def remaining(*, rollout=False) -> float:
        value = min(deadline - time.time(), monotonic_deadline - time.monotonic())
        if not math.isfinite(value) or value <= 0:
            raise TimeoutError('rollback deadline expired')
        return value if rollout else min(value, 60.0)

    # Reserve the journal before any external operation. Never overwrite it on a
    # subsequent invocation: a patch may still be in flight after this process dies.
    _reserve(result_path)
    state = {'state': 'running', 'scope': 'services Deployment spec only',
             'capture_sha256': capture_sha256, 'owned_spec_sha256': owned_sha256,
             'deadline': deadline, 'mutation': 'not_started', 'started': time.time()}
    try:
        # A different result filename must not permit a second attempt after an
        # indeterminate patch. This reservation is intentionally never removed.
        _reserve(capture_path.with_name(capture_path.name + '.rollback-once'))
        _save(result_path, state)
        capture = _read_pinned(capture_path, capture_sha256)
        owned = _read_pinned(owned_path, owned_sha256)
        if (not isinstance(capture, dict)
                or set(capture) != {'context', 'uid', 'snapshot_sha256', 'snapshot_path', 'pre_run_spec'}
                or not isinstance(capture['context'], str) or not capture['context']
                or not isinstance(capture['uid'], str) or not capture['uid']
                or not isinstance(capture['snapshot_path'], str)
                or not Path(capture['snapshot_path']).is_absolute()
                or not isinstance(capture['pre_run_spec'], dict) or not isinstance(owned, dict)):
            raise ValueError('invalid pinned capture or owned Deployment spec')
        snapshot = _read_pinned(Path(capture['snapshot_path']), capture['snapshot_sha256'])
        if (not isinstance(snapshot, dict) or snapshot.get('kind') != 'Deployment'
                or not isinstance(snapshot.get('metadata'), dict)
                or snapshot['metadata'].get('name') != 'vllm-edge-inference'
                or snapshot['metadata'].get('namespace') != NAMESPACE
                or snapshot.get('metadata', {}).get('uid') != capture['uid']
                or snapshot.get('spec') != capture['pre_run_spec']):
            raise RuntimeError('pinned snapshot identity or pre-run spec mismatch')
        context, uid, before = capture['context'], capture['uid'], capture['pre_run_spec']
        current = json.loads(_kubectl(context, ['get', TARGET, '-o', 'json'], remaining()))
        if current['metadata']['uid'] != uid:
            raise RuntimeError('Deployment identity changed')
        if current['spec'] != before:
            if current['spec'] != owned:
                raise RuntimeError('Deployment differs from last owned spec; refusing to overwrite')
            patch = [
                {'op': 'test', 'path': '/metadata/uid', 'value': uid},
                {'op': 'test', 'path': '/metadata/resourceVersion', 'value': current['metadata']['resourceVersion']},
                {'op': 'test', 'path': '/spec', 'value': owned},
                {'op': 'replace', 'path': '/spec', 'value': before},
            ]
            # The operation may succeed even if kubectl times out or exits abnormally.
            # Persist the ambiguity before issuing it; never issue a second patch.
            state['mutation'] = 'outcome_unknown'
            _save(result_path, state)
            _kubectl(context, ['patch', TARGET, '--type=json', '-p', json.dumps(patch)], remaining())
            state['mutation'] = 'accepted'
            _save(result_path, state)
        else:
            state['mutation'] = 'not_needed'
            _save(result_path, state)
        timeout = remaining(rollout=True)
        _kubectl(context, ['rollout', 'status', TARGET, f'--timeout={max(1, int(timeout))}s'], timeout)
        restored = json.loads(_kubectl(context, ['get', TARGET, '-o', 'json'], remaining()))
        if restored['metadata']['uid'] != uid or restored['spec'] != before:
            raise RuntimeError('Deployment restoration verification failed')
        remaining()
        state.update(state='verified', finished=time.time())
        _save(result_path, state)
        return state
    except Exception as exc:
        state.update(state='failed', error=f'{type(exc).__name__}: {exc}', finished=time.time())
        _save(result_path, state)
        raise

def execute_from_journal(capture_path: Path, capture_sha256: str, journal_path: Path,
                         coordinator_path: Path, coordinator_sha256: str,
                         deadline: float, result_path: Path) -> dict:
    """Rollback only after both owned hosts are drained and the journal is stable.

    Coordinator evidence is pinned independently by the caller. A pending or
    missing controller journal is not evidence of ownership. Hold the same lock
    as the controller through verification and the one-shot rollback.
    """
    import ramp_cross_host

    evidence = _read_pinned(coordinator_path, coordinator_sha256)
    if (not isinstance(evidence, dict) or evidence.get('state') not in ('completed', 'failed')
            or evidence.get('drain_verified') is not True
            or not isinstance(evidence.get('drain_snapshots'), dict)
            or not ramp_cross_host.drained(evidence['drain_snapshots'])):
        raise RuntimeError('cross-host drain is not verified')
    for role, snapshot in evidence['drain_snapshots'].items():
        monitor, worker = snapshot.get('monitor'), snapshot.get('worker')
        if (not isinstance(monitor, dict) or not isinstance(worker, dict)
                or monitor.get('condition') != evidence.get('condition')
                or worker.get('condition') != evidence.get('condition')
                or monitor.get('role') != role or worker.get('role') != role
                or monitor.get('deadline') != evidence.get('deadline')
                or worker.get('deadline') != evidence.get('deadline')):
            raise RuntimeError('cross-host evidence does not match coordinator intent')
    capture = _read_pinned(capture_path, capture_sha256)
    if not isinstance(capture, dict):
        raise ValueError('invalid capture')
    lock_path = Path(str(journal_path) + '.lock')
    fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal_fd = os.open(journal_path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(journal_fd) as stream:
            journal = json.load(stream)
        if (not isinstance(journal, dict) or journal.get('version') != 1
                or journal.get('state') != 'committed'
                or journal.get('namespace') != NAMESPACE
                or journal.get('name') != 'vllm-edge-inference'
                or not isinstance(journal.get('uid'), str) or not journal['uid']
                or journal['uid'] != capture.get('uid')
                or not isinstance(journal.get('resource_version'), str)
                or not journal['resource_version']
                or not isinstance(journal.get('initial_resource_version'), str)
                or not journal['initial_resource_version']
                or not isinstance(journal.get('spec'), dict)
                or journal.get('initial_spec') != capture.get('pre_run_spec')):
            raise RuntimeError('controller journal is incomplete, pending or does not match the capture')
        owned_path = result_path.with_name(result_path.name + '.owned-spec.json')
        raw = (json.dumps(journal['spec'], sort_keys=True, indent=2) + '\n').encode()
        owned_fd = os.open(owned_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(owned_fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(owned_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return execute(capture_path, capture_sha256, owned_path, hashlib.sha256(raw).hexdigest(),
                       deadline, result_path)
    finally:
        os.close(fd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--capture-sha256', required=True)
    parser.add_argument('--journal', type=Path, required=True, help='controller ownership journal')
    parser.add_argument('--coordinator', type=Path, required=True, help='terminal cross-host coordinator evidence')
    parser.add_argument('--coordinator-sha256', required=True)
    parser.add_argument('--deadline', type=float, required=True, help='absolute Unix timestamp')
    parser.add_argument('--result', type=Path, required=True, help='new one-shot journal path')
    args = parser.parse_args()
    try:
        execute_from_journal(args.capture, args.capture_sha256, args.journal, args.coordinator,
                             args.coordinator_sha256, args.deadline, args.result)
    except Exception as exc:
        print(f'rollback failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
