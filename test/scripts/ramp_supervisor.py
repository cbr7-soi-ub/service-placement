#!/usr/bin/env python3
"""Detached ramp safety rehearsal and host-local worker supervision.

Campaign launch remains blocked: cross-host drain, autonomous rollback and all
experiment gates have not been integrated. Host-local monitoring never launches
an experiment or mutates Kubernetes; a stop request is not proof of cleanup.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[2]
DEPLOYMENT = 'deployment/vllm-edge-inference'
NAMESPACE = 'services'


def durable_json(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def event(path: Path, kind: str, **fields: object) -> None:
    with path.open('a') as stream:
        stream.write(json.dumps({'event': kind, 'timestamp': time.time(), **fields}, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def process_identity(pid: int) -> dict:
    # comm in /proc/<pid>/stat can contain spaces and parentheses.
    stat = Path(f'/proc/{pid}/stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    return {'pid': pid, 'start_ticks': int(fields[19]), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def matches_identity(identity: dict) -> bool:
    try:
        if process_identity(identity['pid']) != identity:
            return False
        stat = Path(f"/proc/{identity['pid']}/stat").read_text()
        return stat[stat.rfind(')') + 2:].split()[0] not in ('Z', 'X')
    except (FileNotFoundError, ProcessLookupError):
        return False


def _kubectl(context: str, args: list[str], timeout: float) -> str:
    if not context or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('a fixed Kubernetes context and positive finite timeout are required')
    result = subprocess.run(['kubectl', '--context', context, '--request-timeout', f'{timeout}s',
                             '-n', NAMESPACE, *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'kubectl failed ({result.returncode}): {result.stderr[-2000:]}')
    return result.stdout


def capture_deployment(context: str, timeout: float, snapshot_path: Path) -> dict:
    """Capture the exact live Deployment as a hash-pinned, read-only rollback base."""
    snapshot_path = Path(snapshot_path)
    if not context or not snapshot_path.is_absolute() or not snapshot_path.parent.is_dir():
        raise ValueError('explicit context and absolute snapshot path in an existing directory are required')
    snapshot_path = snapshot_path.resolve()
    current = json.loads(_kubectl(context, ['get', DEPLOYMENT, '-o', 'json'], timeout))
    metadata = current.get('metadata', {})
    spec = current.get('spec')
    if (current.get('kind') != 'Deployment'
            or metadata.get('name') != 'vllm-edge-inference'
            or metadata.get('namespace') != NAMESPACE
            or not isinstance(metadata.get('uid'), str) or not metadata['uid']
            or not isinstance(spec, dict)):
        raise ValueError('unexpected live Deployment identity or spec')
    fd = os.open(snapshot_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(current, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(snapshot_path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    raw = snapshot_path.read_bytes()
    return {'context': context, 'uid': metadata['uid'],
            'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
            'snapshot_path': str(snapshot_path), 'pre_run_spec': spec}


def restore_deployment(capture: dict, expected_spec: dict, deadline: float) -> None:
    """Restore only the allowed Deployment, with atomic identity/spec preconditions.

    expected_spec must be the exact last campaign-owned spec, not a fresh read of
    unknown live state. A concurrent change fails the JSON patch test. This does
    not restore Envoy, controller or any Open5GS resources.
    """
    def remaining() -> float:
        value = deadline - time.time()
        if not math.isfinite(value) or value <= 0:
            raise TimeoutError('rollback deadline expired')
        return min(value, 180.0)

    snapshot_path = Path(capture.get('snapshot_path', ''))
    if not snapshot_path.is_absolute():
        raise ValueError('capture must pin an absolute snapshot path')
    raw = snapshot_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != capture['snapshot_sha256']:
        raise RuntimeError('pinned Deployment snapshot changed after preflight')
    snapshot = json.loads(raw)
    if snapshot.get('spec') != capture['pre_run_spec']:
        raise RuntimeError('snapshot no longer matches pre-run state')
    current = json.loads(_kubectl(capture['context'], ['get', DEPLOYMENT, '-o', 'json'], remaining()))
    if current['metadata']['uid'] != capture['uid']:
        raise RuntimeError('Deployment identity changed')
    if current['spec'] != capture['pre_run_spec']:
        if current['spec'] != expected_spec:
            raise RuntimeError('Deployment differs from last owned spec; refusing to overwrite')
        patch = [
            {'op': 'test', 'path': '/metadata/uid', 'value': capture['uid']},
            {'op': 'test', 'path': '/metadata/resourceVersion', 'value': current['metadata']['resourceVersion']},
            {'op': 'test', 'path': '/spec', 'value': expected_spec},
            {'op': 'replace', 'path': '/spec', 'value': snapshot['spec']},
        ]
        # A timeout has an unknown outcome. Never retry this mutation blindly.
        _kubectl(capture['context'], ['patch', DEPLOYMENT, '--type=json', '-p', json.dumps(patch)], remaining())
        restored = json.loads(_kubectl(capture['context'], ['get', DEPLOYMENT, '-o', 'json'], remaining()))
        if restored['metadata']['uid'] != capture['uid'] or restored['spec'] != capture['pre_run_spec']:
            raise RuntimeError('Deployment restoration verification failed')
    _kubectl(capture['context'], ['rollout', 'status', DEPLOYMENT, f'--timeout={max(1, int(remaining()))}s'], remaining())


def _validate_plan(plan: dict) -> None:
    if set(plan) != {'deadline_seconds', 'rollback_margin_seconds', 'conditions'}:
        raise ValueError('unexpected rehearsal plan fields')
    duration, margin = plan['deadline_seconds'], plan['rollback_margin_seconds']
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in (duration, margin)) or margin >= duration:
        raise ValueError('finite positive deadline and smaller rollback margin required')
    if not isinstance(plan['conditions'], list) or not plan['conditions']:
        raise ValueError('at least one rehearsal condition required')
    names = set()
    for condition in plan['conditions']:
        if set(condition) != {'id', 'seconds', 'deadline_seconds', 'exit_code', 'gate_pass'}:
            raise ValueError('unexpected condition fields')
        name = condition['id']
        if not isinstance(name, str) or not name or name in names or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('invalid or duplicate condition id')
        names.add(name)
        for key in ('seconds', 'deadline_seconds'):
            value = condition[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('worker duration and deadline must be finite and positive')
        if type(condition['exit_code']) is not int or not 0 <= condition['exit_code'] <= 125 or type(condition['gate_pass']) is not bool:
            raise ValueError('invalid fixture outcome')


def _stop_worker(child: subprocess.Popen, identity: dict | None, grace: float) -> None:
    # Fixture workers have no descendants. Real workers need owned lifecycle and
    # explicit post-cleanup evidence; this function is not a real-worker stop API.
    if child.poll() is not None:
        return
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('pidfd support is required for identity-safe termination')
    fd = os.pidfd_open(child.pid)
    try:
        # An unreaped direct child cannot have its PID reused, even if identity
        # capture failed immediately after spawn. The pidfd pins that child.
        if identity is not None and not matches_identity(identity):
            raise RuntimeError('worker identity changed; refusing to signal')
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            child.wait(timeout=grace)
    finally:
        os.close(fd)


def _fixture_rollback(run: Path) -> None:
    path = run / 'fixture-state.json'
    value = json.loads(path.read_text())
    if value == {'value': 'before'}:
        return
    if value != {'value': 'treatment'}:
        raise RuntimeError('fixture state changed by another actor; refusing rollback')
    durable_json(path, {'value': 'before'})
    if json.loads(path.read_text()) != {'value': 'before'}:
        raise RuntimeError('fixture rollback verification failed')


def supervise(run: Path) -> int:
    plan = json.loads((run / 'plan.json').read_text())
    _validate_plan(plan)
    lock = (run / 'supervisor.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / 'supervisor.json').exists():
        raise RuntimeError('supervisor already started; never relaunch an uncertain attempt')
    started = time.time()
    # Deadlines are frozen by the launcher, not reset by reconnection or startup.
    # Stored separately to keep the user plan strictly validated.
    deadline = json.loads((run / 'launch.json').read_text())['deadline']
    work_deadline = deadline - plan['rollback_margin_seconds']
    monotonic_deadline = time.monotonic() + max(0.0, deadline - time.time())
    index = {'mode': 'nonproduction_rehearsal', 'conditions': {c['id']: 'planned' for c in plan['conditions']}}
    state = {'state': 'running', 'identity': process_identity(os.getpid()), 'started': started, 'deadline': deadline}
    durable_json(run / 'supervisor.json', state)
    durable_json(run / 'campaign-index.json', index)
    interrupted = None
    child = None
    child_identity = None
    out = None
    worker_deadline = None
    reason = None
    rollback = 'failed'

    def stop(signum: int, frame: object) -> None:
        nonlocal interrupted
        interrupted = signum

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if time.time() >= work_deadline:
            raise TimeoutError('work deadline expired before start')
        durable_json(run / 'fixture-state.json', {'value': 'treatment'})
        for condition in plan['conditions']:
            name = condition['id']
            if interrupted or time.time() >= work_deadline or time.monotonic() >= monotonic_deadline - plan['rollback_margin_seconds']:
                reason = 'signal' if interrupted else 'deadline'
                break
            out = run / name
            out.mkdir()
            index['conditions'][name] = 'running'
            durable_json(run / 'campaign-index.json', index)
            event(out / 'events.jsonl', 'phase_started', condition=name)
            argv = [sys.executable, str(Path(__file__).resolve()), 'fixture-worker', str(condition['seconds']), str(condition['exit_code'])]
            worker_deadline = min(time.time() + condition['deadline_seconds'], work_deadline)
            worker_mono = time.monotonic() + max(0, worker_deadline - time.time())
            with (out / 'worker.log').open('a') as log:
                child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                child_identity = process_identity(child.pid)
                durable_json(out / 'worker.json', {'state': 'running', 'identity': child_identity, 'deadline': worker_deadline, 'started': time.time()})
                while child.poll() is None:
                    if interrupted or time.time() >= worker_deadline or time.monotonic() >= worker_mono:
                        reason = 'signal' if interrupted else 'worker_deadline'
                        # Preserve the configured rollback margin; never block indefinitely.
                        grace = max(0.1, min(2.0, deadline - time.time()))
                        _stop_worker(child, child_identity, grace)
                        break
                    time.sleep(0.05)
                rc = child.wait()
            terminal = reason or ('natural_exit' if rc == 0 else 'worker_failure')
            durable_json(out / 'worker.json', {'state': 'completed' if terminal == 'natural_exit' else 'failed', 'identity': child_identity,
                                                'deadline': worker_deadline, 'ended': time.time(), 'returncode': rc, 'terminal_reason': terminal})
            child = None
            event(out / 'events.jsonl', 'phase_checkpoint', returncode=rc)
            event(out / 'events.jsonl', 'phase_drained', returncode=rc)
            if terminal != 'natural_exit' or not condition['gate_pass']:
                reason = terminal if terminal != 'natural_exit' else 'fixture_gate_failed'
                index['conditions'][name] = 'failed' if terminal != 'natural_exit' else 'invalid'
                event(out / 'events.jsonl', 'terminal', state=index['conditions'][name], reason=reason)
                durable_json(run / 'campaign-index.json', index)
                break
            index['conditions'][name] = 'completed'
            event(out / 'events.jsonl', 'terminal', state='completed', reason='fixture_gates_passed')
            durable_json(run / 'campaign-index.json', index)
    except Exception as exc:
        reason = f'{type(exc).__name__}: {exc}'
    finally:
        if child is not None and child.poll() is None:
            try:
                _stop_worker(child, child_identity, max(0.1, min(2.0, deadline - time.time())))
            except Exception as exc:
                reason = f'{reason}; worker stop failed: {exc}'
        if out is not None and index['conditions'].get(name) == 'running':
            durable_json(out / 'worker.json', {'state': 'interrupted', 'identity': child_identity,
                                                'deadline': worker_deadline, 'ended': time.time(),
                                                'returncode': child.poll() if child is not None else None,
                                                'terminal_reason': reason})
            event(out / 'events.jsonl', 'terminal', state='interrupted', reason=reason)
        try:
            _fixture_rollback(run)
            rollback = 'verified'
        except Exception as exc:
            reason = f'{reason}; rollback failed: {exc}'
        if time.time() >= deadline or time.monotonic() >= monotonic_deadline:
            reason = f'{reason}; rollback deadline exceeded' if reason else 'rollback deadline exceeded'
        for name, status in index['conditions'].items():
            if status == 'planned':
                index['conditions'][name] = 'not_run'
            elif status == 'running':
                index['conditions'][name] = 'interrupted'
        durable_json(run / 'campaign-index.json', index)
        state.update(state='completed' if reason is None and rollback == 'verified' else 'failed',
                     terminal_reason=reason or 'normal_completion', rollback=rollback, ended=time.time(), signal=interrupted)
        durable_json(run / 'supervisor.json', state)
        event(run / 'events.jsonl', 'terminal', state=state['state'], reason=state['terminal_reason'], rollback=rollback)
        lock.close()
    return 0 if state['state'] == 'completed' else 1


def launch_rehearsal(run: Path, plan: dict) -> dict:
    _validate_plan(plan)
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('pidfd support is required for rehearsal')
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    deadline = time.time() + plan['deadline_seconds']
    durable_json(run / 'plan.json', plan)
    durable_json(run / 'fixture-state.json', {'value': 'before'})
    # Intent precedes the spawn. If launch is interrupted, inspect this unique
    # directory; do not repeat a launch with an unknown outcome.
    durable_json(run / 'launch.json', {'state': 'launching', 'deadline': deadline, 'created': time.time()})
    with (run / 'supervisor.log').open('a') as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'supervise', str(run)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    # Keep launch intent immutable. A vanished process has an unknown identity;
    # supervisor.json, if present, supplies the independently recorded identity.
    try:
        identity = process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    durable_json(run / 'launch-process.json', {'pid': child.pid, 'identity': identity, 'recorded': time.time()})
    return {'run': str(run), 'pid': child.pid, 'deadline': deadline}


def _worker_path(run: Path, condition: str) -> Path:
    if not condition or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in condition):
        raise ValueError('invalid condition ID')
    root = run.resolve(strict=True)
    out = root / condition
    if out.is_symlink() or not out.is_dir():
        raise ValueError('condition directory must be an existing, non-symlink directory')
    return out


def _read_owned_worker(out: Path, condition: str, role: str, deadline: float) -> dict:
    state = json.loads((out / 'worker.json').read_text())
    if (state.get('condition') != condition or state.get('role') != role
            or state.get('deadline') != deadline):
        raise RuntimeError('worker condition, role or deadline does not match frozen intent')
    for key in ('identity', 'child_identity'):
        identity = state.get(key)
        if (not isinstance(identity, dict) or set(identity) != {'pid', 'start_ticks', 'boot_id'}
                or type(identity['pid']) is not int or identity['pid'] <= 0
                or type(identity['start_ticks']) is not int or identity['start_ticks'] < 0
                or not isinstance(identity['boot_id'], str) or not identity['boot_id']):
            raise RuntimeError(f'worker {key} is unavailable or invalid')
    launch = json.loads((out / 'launch-process.json').read_text())
    if (launch.get('identity') != state['identity'] or launch.get('pid') != state['identity']['pid']
            or state.get('pid') != state['identity']['pid']
            or state.get('child_pid') != state['child_identity']['pid']):
        raise RuntimeError('worker does not match durable launch identity')
    return state


def request_owned_stop(out: Path, state: dict) -> bool:
    """Request graceful stop only from the exact live worker; never signal a PID."""
    if state.get('state') != 'running' or not matches_identity(state['identity']):
        return False
    path = out / 'stop.request'
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        if path.is_symlink() or not path.is_file():
            raise RuntimeError('unsafe stop request path')
        existing = json.loads(path.read_text())
        if existing.get('identity') != state['identity']:
            raise RuntimeError('stop request belongs to another worker')
        return True
    with os.fdopen(fd, 'w') as stream:
        json.dump({'identity': state['identity'], 'timestamp': time.time()}, stream)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def _stop_identity(identity: dict, grace: float, deadline: float | None = None) -> None:
    """Stop only the process pinned by a pidfd and the durable identity."""
    if deadline is None:
        deadline = time.monotonic() + grace + 5

    def remaining():
        value = deadline - time.monotonic()
        if not math.isfinite(value) or value <= 0:
            raise TimeoutError('owned worker drain deadline expired')
        return value

    remaining()
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('pidfd support is required for safe orphan recovery')
    try:
        fd = os.pidfd_open(identity['pid'])
    except ProcessLookupError:
        return
    try:
        if not matches_identity(identity):
            return
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            return
        try:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        except ProcessLookupError:
            return
        if not poll.poll(int(min(grace, remaining()) * 1000)):
            remaining()
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                return
            if not poll.poll(int(min(5, remaining()) * 1000)):
                raise RuntimeError('owned process did not exit after SIGKILL')
    finally:
        os.close(fd)


def drain_owned_worker(out: Path, state: dict, timeout: float = 190.0) -> dict:
    """Drain an exact worker; recover journalled UEs if its wrapper died.

    Never infer successful execution from recovery. This may need root and pidfd
    support. An incomplete journal or surviving owned resource fails closed.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('invalid drain timeout')
    end = time.monotonic() + timeout

    def remaining():
        value = end - time.monotonic()
        if not math.isfinite(value) or value <= 0:
            raise TimeoutError('owned worker drain deadline expired')
        return value

    requested = request_owned_stop(out, state)
    # Reserve time for forced termination and UE recovery/verification.
    graceful_end = end - min(70.0, timeout / 2)
    while matches_identity(state['identity']) and time.monotonic() < graceful_end:
        time.sleep(min(1.0, max(0.0, graceful_end - time.monotonic())))
    if matches_identity(state['identity']):
        _stop_identity(state['identity'], min(5.0, remaining() / 4), end)
    if matches_identity(state['identity']):
        raise RuntimeError('owned worker remains alive')
    # The worker wrapper normally reaps its child. If it crashed, stop only
    # the separately pinned runner, never an unverified PID or process group.
    if matches_identity(state['child_identity']):
        _stop_identity(state['child_identity'], min(5.0, remaining() / 4), end)
    if matches_identity(state['child_identity']):
        raise RuntimeError('owned child remains alive')
    remaining()
    result = {'state': 'verified', 'stop_requested': requested, 'timestamp': time.time()}
    if state['role'] == 'client':
        # Re-read after wrapper exit; its final write may include clean shutdown.
        current = _read_owned_worker(out, state['condition'], state['role'], state['deadline'])
        if (current['identity'] != state['identity']
                or current['child_identity'] != state['child_identity']):
            raise RuntimeError('worker identities changed during drain')
        sys.path.insert(0, str(REPO / 'test'))
        sys.path.insert(0, str(REPO / 'test/scripts'))
        from overnight_remote import recover_owned_ues, verify_ue_cleanup
        cleanup = current.get('ue_cleanup')
        if not isinstance(cleanup, dict) or cleanup.get('state') != 'verified':
            recover_owned_ues(out, end)
            result['recovered'] = True
        # A stale worker assertion alone is not evidence that the journals and
        # kernel still show no owned UE processes, routes, rules or addresses.
        cleanup = verify_ue_cleanup(out, end)
        if not isinstance(cleanup, dict) or cleanup.get('state') != 'verified':
            raise RuntimeError('owned UE cleanup is unverified')
        result['ue_cleanup'] = cleanup
    remaining()
    return result


def monitor_owned_worker(run: Path, condition: str, role: str, deadline: float,
                         heartbeat_timeout: float = 30.0, prearmed: bool = False) -> int:
    """Monitor an identity-bound worker and drain its owned resources.

    In prearmed mode publish readiness before worker creation and wait for the
    launch and child identities. The worker must not release its child until
    this monitor has acknowledged both identities.
    """
    if (role not in ('client', 'controller') or not math.isfinite(deadline)
            or not math.isfinite(heartbeat_timeout) or heartbeat_timeout <= 2):
        raise ValueError('invalid monitor parameters')
    out = _worker_path(run, condition)
    lock = (out / 'ramp-monitor.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = out / 'ramp-monitor.json'
    if status_path.exists():
        raise RuntimeError('monitor already started; inspect existing attempt')
    status = {'state': 'running', 'condition': condition, 'role': role, 'deadline': deadline,
              'identity': process_identity(os.getpid()), 'started': time.time()}
    durable_json(status_path, status)
    interrupted = None

    def stop(signum: int, frame: object) -> None:
        nonlocal interrupted
        interrupted = signum

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    reason = None
    last_worker = None
    # Wall clock changes cannot extend the frozen deadline.
    mono_deadline = time.monotonic() + max(0, deadline - time.time())
    try:
        while True:
            now = time.time()
            if prearmed and last_worker is None:
                try:
                    initial = json.loads((out / 'worker.json').read_text())
                except FileNotFoundError:
                    initial = None
                if initial is not None and initial.get('state') == 'starting':
                    if any(initial.get(key) != value for key, value in
                           (('condition', condition), ('role', role), ('deadline', deadline))):
                        raise RuntimeError('starting worker does not match intent')
                    initial = None
                if initial is None:
                    if interrupted or now >= deadline or time.monotonic() >= mono_deadline:
                        reason = 'startup_interrupted' if interrupted else 'startup_deadline'
                        break
                    status['heartbeat'] = now
                    durable_json(status_path, status)
                    time.sleep(0.1)
                    continue
            if prearmed and last_worker is None:
                # Absence during startup is expected. An incomplete or malformed
                # record is never treated as permission to start a workload.
                try:
                    state = _read_owned_worker(out, condition, role, deadline)
                except FileNotFoundError:
                    if interrupted or now >= deadline or time.monotonic() >= mono_deadline:
                        reason = 'startup_interrupted' if interrupted else 'startup_deadline'
                        break
                    status['heartbeat'] = now
                    durable_json(status_path, status)
                    time.sleep(0.1)
                    continue
            else:
                state = _read_owned_worker(out, condition, role, deadline)
            if last_worker is not None and any(state[key] != last_worker[key]
                                               for key in ('identity', 'child_identity')):
                raise RuntimeError('worker identities changed during monitoring')
            status['worker_identity'] = state['identity']
            status['child_identity'] = state['child_identity']
            last_worker = state
            if state.get('state') in ('completed', 'failed', 'interrupted'):
                if (state['state'] != 'completed' or type(state.get('returncode')) is not int
                        or (state['returncode'] != 0 and not (
                            state.get('terminal_reason') == 'stop_request'
                            and state['returncode'] == -state.get('termination_signal', 0)))):
                    reason = 'worker_not_successful'
                elif role == 'client' and state.get('ue_cleanup', {}).get('state') != 'verified':
                    reason = 'ue_cleanup_unverified'
                break
            if state.get('state') != 'running' or not matches_identity(state['identity']):
                reason = 'worker_identity_unverified'
                break
            heartbeat = state.get('heartbeat', state.get('started'))
            if (isinstance(heartbeat, bool) or not isinstance(heartbeat, (int, float))
                    or not math.isfinite(heartbeat) or heartbeat > now + 5
                    or now - heartbeat > heartbeat_timeout):
                reason = 'heartbeat_invalid'
            elif interrupted:
                reason = 'signal'
            elif now >= deadline or time.monotonic() >= mono_deadline:
                reason = 'deadline'
            if reason:
                break
            status['heartbeat'] = now
            durable_json(status_path, status)
            time.sleep(1)
    except Exception as exc:
        reason = f'{type(exc).__name__}: {exc}'
    finally:
        if last_worker is not None:
            try:
                status['drain'] = {'state': 'running', 'started': time.time()}
                durable_json(status_path, status)
                status['drain'] = drain_owned_worker(out, last_worker)
                status['stop_requested'] = status['drain']['stop_requested']
            except Exception as exc:
                status['drain'] = {'state': 'unverified', 'error': f'{type(exc).__name__}: {exc}'}
                reason = (reason + '; ' if reason else '') + 'drain_unverified'
        else:
            status['drain'] = {'state': 'unverified', 'error': 'worker identity unavailable'}
            reason = reason or 'drain_unverified'
        status.update(state='completed' if reason is None else 'failed',
                      terminal_reason=reason or 'worker_completed', ended=time.time())
        durable_json(status_path, status)
        lock.close()
    return 0 if reason is None else 1


def launch_worker_monitor(run: Path, condition: str, role: str, deadline: float,
                          heartbeat_timeout: float = 30.0, prearmed: bool = False) -> dict:
    out = _worker_path(run, condition)
    if role not in ('client', 'controller') or not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError('valid role and future finite deadline required')
    if not math.isfinite(heartbeat_timeout) or heartbeat_timeout <= 2:
        raise ValueError('invalid heartbeat timeout')
    if not prearmed:
        _read_owned_worker(out, condition, role, deadline)
    intent = out / 'ramp-monitor-launch.json'
    fd = os.open(intent, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump({'condition': condition, 'role': role, 'deadline': deadline,
                   'heartbeat_timeout': heartbeat_timeout, 'prearmed': prearmed,
                   'created': time.time()}, stream)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    argv = [sys.executable, str(Path(__file__).resolve()), 'monitor-worker',
            str(run.resolve()), condition, role, str(deadline), str(heartbeat_timeout)]
    if prearmed:
        argv.append('--prearmed')
    with (out / 'ramp-monitor.log').open('a') as log:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    try:
        identity = process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    result = {'pid': child.pid, 'identity': identity, 'created': time.time()}
    durable_json(out / 'ramp-monitor-process.json', result)
    return result


def owned_status(run: Path, condition: str, role: str, deadline: float) -> dict:
    """Read identity-bound worker and monitor evidence on their own host."""
    out = _worker_path(run, condition)
    worker = _read_owned_worker(out, condition, role, deadline)
    launch = json.loads((out / 'ramp-monitor-launch.json').read_text())
    process = json.loads((out / 'ramp-monitor-process.json').read_text())
    monitor = json.loads((out / 'ramp-monitor.json').read_text())
    if (any(launch.get(key) != value or monitor.get(key) != value
            for key, value in (('condition', condition), ('role', role), ('deadline', deadline)))
            or not isinstance(process.get('identity'), dict)
            or process.get('pid') != process['identity'].get('pid')
            or monitor.get('identity') != process['identity']
            or monitor.get('worker_identity') != worker['identity']
            or monitor.get('child_identity') != worker['child_identity']):
        raise RuntimeError('monitor does not match durable launch identity')
    alive = matches_identity(process['identity'])
    if monitor.get('state') == 'running' and not alive:
        raise RuntimeError('monitor died without a terminal record')
    if monitor.get('state') not in ('running', 'completed', 'failed'):
        raise RuntimeError('invalid monitor state')
    if monitor.get('state') == 'completed' and monitor.get('drain', {}).get('state') != 'verified':
        raise RuntimeError('completed monitor lacks verified drain')
    if monitor.get('state') == 'completed' and worker.get('state') != 'completed':
        raise RuntimeError('completed monitor disagrees with worker terminal state')
    return {'worker': worker, 'worker_alive': matches_identity(worker['identity']),
            'child_alive': matches_identity(worker['child_identity']),
            'monitor': monitor, 'monitor_alive': alive}

def rescue_owned(run: Path, condition: str, role: str, deadline: float) -> dict:
    """One-shot recovery after the independently pinned host monitor dies."""
    out = _worker_path(run, condition)
    with (out / 'ramp-monitor.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = _read_owned_worker(out, condition, role, deadline)
        launch = json.loads((out / 'ramp-monitor-launch.json').read_text())
        process = json.loads((out / 'ramp-monitor-process.json').read_text())
        path = out / 'ramp-monitor.json'
        monitor = json.loads(path.read_text())
        if (any(launch.get(key) != value or monitor.get(key) != value
                for key, value in (('condition', condition), ('role', role), ('deadline', deadline)))
                or monitor.get('state') != 'running'
                or not isinstance(process.get('identity'), dict)
                or process.get('pid') != process['identity'].get('pid')
                or monitor.get('identity') != process['identity']
                or monitor.get('worker_identity') != worker['identity']
                or monitor.get('child_identity') != worker['child_identity']
                or matches_identity(process['identity'])):
            raise RuntimeError('dead monitor and acknowledged worker identities are not verified')
        intent = out / 'ramp-monitor-rescue.json'
        fd = os.open(intent, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump({'state': 'pending', 'monitor': monitor, 'started': time.time()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        try:
            drain = drain_owned_worker(out, worker)
            monitor.update(state='failed', terminal_reason='monitor_died_rescued',
                           drain=drain, ended=time.time())
            durable_json(path, monitor)
            result = {'state': 'verified', 'monitor': monitor}
            durable_json(intent, result)
            return result
        except Exception as exc:
            durable_json(intent, {'state': 'unverified', 'error': f'{type(exc).__name__}: {exc}',
                                  'monitor': monitor, 'ended': time.time()})
            raise


def artifact_manifest(out: Path, condition: str, role: str, deadline: float) -> dict:
    """Hash a stopped worker's artifacts; refuse links and uncertain writers."""
    state = _read_owned_worker(out, condition, role, deadline)
    if state.get('state') not in ('completed', 'failed', 'interrupted'):
        raise RuntimeError('worker is not terminal')
    if matches_identity(state['identity']) or matches_identity(state['child_identity']):
        raise RuntimeError('worker or child is still alive')
    monitor_path = out / 'ramp-monitor.json'
    if monitor_path.exists():
        monitor = json.loads(monitor_path.read_text())
        if monitor.get('state') == 'running' or matches_identity(monitor['identity']):
            raise RuntimeError('monitor is still active')
    return {'condition': condition, 'role': role, 'deadline': deadline, 'files': hash_artifacts(out)}


def hash_artifacts(out: Path) -> dict:
    if out.is_symlink() or not out.is_dir():
        raise RuntimeError('artifact directory is missing or a symlink')
    files = {}
    for path in sorted(out.rglob('*')):
        if path.is_symlink():
            raise RuntimeError(f'symlink in artifact tree: {path}')
        if path.is_dir():
            continue
        if not path.is_file():
            raise RuntimeError(f'non-regular artifact: {path}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        files[path.relative_to(out).as_posix()] = digest.hexdigest()
    return files


def verify_collection(remote_before: dict, remote_after: dict, local_dir: Path) -> None:
    if (not isinstance(remote_before, dict) or remote_before != remote_after
            or set(remote_before) != {'condition', 'role', 'deadline', 'files'}
            or not isinstance(remote_before['files'], dict)
            or 'worker.json' not in remote_before['files']
            or remote_after['files'] != hash_artifacts(local_dir)):
        raise RuntimeError('collection hashes or remote snapshots differ')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    rehearsal = sub.add_parser('rehearse', help='launch a detached harmless local rehearsal in a new directory')
    rehearsal.add_argument('--run', required=True)
    rehearsal.add_argument('--plan', required=True, help='JSON rehearsal fixture plan')
    cross = sub.add_parser('launch-cross-host', help='coordinate already-running monitored workers')
    cross.add_argument('--run', required=True, help='new local coordinator directory')
    cross.add_argument('--plan', required=True, help='immutable cross-host worker intent JSON')
    supervise_parser = sub.add_parser('supervise', help=argparse.SUPPRESS)
    supervise_parser.add_argument('run')
    fixture = sub.add_parser('fixture-worker', help=argparse.SUPPRESS)
    fixture.add_argument('seconds', type=float)
    fixture.add_argument('exit_code', type=int)
    for action in ('launch-monitor', 'monitor-worker', 'artifact-manifest', 'owned-status', 'stop-owned', 'rescue-owned'):
        command = sub.add_parser(action)
        command.add_argument('run')
        command.add_argument('condition')
        command.add_argument('role', choices=('client', 'controller'))
        command.add_argument('deadline', type=float)
        if action in ('launch-monitor', 'monitor-worker'):
            command.add_argument('heartbeat_timeout', type=float, nargs='?', default=30.0)
        if action == 'monitor-worker':
            command.add_argument('--prearmed', action='store_true', help=argparse.SUPPRESS)
    collection = sub.add_parser('verify-collection')
    collection.add_argument('before')
    collection.add_argument('after')
    collection.add_argument('local_dir')
    network = sub.add_parser('network-preflight', help='collect read-only network and clock evidence')
    network.add_argument('output')
    network.add_argument('--max-clock-bound-ms', required=True, type=float)
    sub.add_parser('campaign', help='production launch is intentionally blocked')
    args = parser.parse_args()
    if args.action == 'campaign':
        parser.error('production launch blocked: real worker ownership, telemetry, family gates and complete rollback are not integrated')
    if args.action == 'rehearse':
        print(json.dumps(launch_rehearsal(Path(args.run), json.loads(Path(args.plan).read_text()))))
        return 0
    if args.action == 'launch-cross-host':
        from ramp_cross_host import launch
        print(json.dumps(launch(Path(args.run), json.loads(Path(args.plan).read_text()))))
        return 0
    if args.action == 'supervise':
        return supervise(Path(args.run).resolve())
    if args.action == 'launch-monitor':
        print(json.dumps(launch_worker_monitor(Path(args.run), args.condition, args.role,
                                               args.deadline, args.heartbeat_timeout)))
        return 0
    if args.action == 'monitor-worker':
        return monitor_owned_worker(Path(args.run), args.condition, args.role,
                                    args.deadline, args.heartbeat_timeout, args.prearmed)
    if args.action == 'owned-status':
        print(json.dumps(owned_status(Path(args.run), args.condition, args.role, args.deadline), sort_keys=True))
        return 0
    if args.action == 'stop-owned':
        out = _worker_path(Path(args.run), args.condition)
        state = _read_owned_worker(out, args.condition, args.role, args.deadline)
        print(json.dumps({'stop_requested': request_owned_stop(out, state)}))
        return 0
    if args.action == 'rescue-owned':
        print(json.dumps(rescue_owned(Path(args.run), args.condition, args.role, args.deadline), sort_keys=True))
        return 0
    if args.action == 'artifact-manifest':
        print(json.dumps(artifact_manifest(_worker_path(Path(args.run), args.condition),
                                           args.condition, args.role, args.deadline), sort_keys=True))
        return 0
    if args.action == 'verify-collection':
        verify_collection(json.loads(Path(args.before).read_text()),
                          json.loads(Path(args.after).read_text()), Path(args.local_dir))
        return 0
    if args.action == 'network-preflight':
        sys.path.insert(0, str(REPO / 'test'))
        from network_gate import collect_network_gate
        result = collect_network_gate(Path(args.output), max_clock_bound_ms=args.max_clock_bound_ms)
        print(json.dumps({'ready': result['ready'], 'blockers': result['blockers']}))
        return 0 if result['ready'] else 1
    time.sleep(args.seconds)
    return args.exit_code


if __name__ == '__main__':
    sys.exit(main())
