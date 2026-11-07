#!/usr/bin/env python3
"""Detached, read-only campaign prerequisite assessment; never starts workers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import ramp_supervisor as supervisor


def validate(plan: dict) -> None:
    if not isinstance(plan, dict) or not {'context', 'deadline'} <= set(plan) or set(plan) - {'context', 'deadline', 'max_clock_bound_ms'}:
        raise ValueError('expected context, deadline and optional max_clock_bound_ms')
    if not isinstance(plan['context'], str) or not plan['context'].strip():
        raise ValueError('explicit Kubernetes context is required')
    for key in ('deadline', *(['max_clock_bound_ms'] if 'max_clock_bound_ms' in plan else [])):
        value = plan[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
    if ('max_clock_bound_ms' in plan and plan['max_clock_bound_ms'] <= 0) or not 0 < plan['deadline'] - time.time() <= 3600:
        raise ValueError('clock bound must be positive and deadline within one hour')


def launch(directory: Path, plan: dict) -> dict:
    """Reserve a new assessment before detaching; never retry an uncertain launch."""
    validate(plan)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    supervisor.durable_json(directory / 'intent.json', plan)
    digest = hashlib.sha256((directory / 'intent.json').read_bytes()).hexdigest()
    with (directory / 'preflight.log').open('a') as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'assess',
                                  str(directory), digest], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        identity = supervisor.process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    result = {'pid': child.pid, 'identity': identity, 'intent_sha256': digest, 'created': time.time()}
    supervisor.durable_json(directory / 'launch-process.json', result)
    return result


def assess(directory: Path, expected_digest: str) -> int:
    """Gather bounded read-only evidence; unsupported ownership is a hard blocker."""
    raw = (directory / 'intent.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise RuntimeError('frozen preflight intent changed')
    plan = json.loads(raw)
    validate(plan)
    # Reserve once before any external operation. A crash is not permission to retry.
    fd = os.open(directory / 'assessment.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump({'state': 'running', 'intent_sha256': expected_digest, 'started': time.time()}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    end = time.monotonic() + max(0, plan['deadline'] - time.time())
    status = {'state': 'blocked', 'intent_sha256': expected_digest,
              'blockers': ['controller ownership journal is not yet bound to an end-to-end campaign and verified recovery path'],
              'started': time.time()}

    def remaining() -> float:
        value = min(plan['deadline'] - time.time(), end - time.monotonic())
        if value <= 0:
            raise TimeoutError('preflight deadline expired')
        return value

    try:
        capture = supervisor.capture_deployment(
            plan['context'], min(remaining(), 60.0), directory.resolve() / 'deployment-snapshot.json')
        supervisor.durable_json(directory / 'deployment-capture.json', capture)
        remaining()
    except Exception as exc:
        status['blockers'].append(f'preflight failed: {type(exc).__name__}: {exc}')
    if 'max_clock_bound_ms' in plan:
        try:
            cmd = [sys.executable, str(Path(supervisor.__file__).resolve()), 'network-preflight',
                   str(directory / 'network.json'), '--max-clock-bound-ms', str(plan['max_clock_bound_ms'])]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=remaining())
            status['network_diagnostic'] = {'returncode': result.returncode}
        except Exception as exc:
            status['network_diagnostic'] = {'error': f'{type(exc).__name__}: {exc}'}
        if time.monotonic() >= end or time.time() >= plan['deadline']:
            status['blockers'].append('preflight deadline expired')
    status['finished'] = time.time()
    supervisor.durable_json(directory / 'assessment.json', status)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    start = sub.add_parser('launch')
    start.add_argument('--run', required=True)
    start.add_argument('--plan', required=True)
    child = sub.add_parser('assess', help=argparse.SUPPRESS)
    child.add_argument('run')
    child.add_argument('intent_sha256')
    args = parser.parse_args()
    if args.action == 'launch':
        print(json.dumps(launch(Path(args.run), json.loads(Path(args.plan).read_text()))))
        return 0
    return assess(Path(args.run), args.intent_sha256)


if __name__ == '__main__':
    sys.exit(main())
