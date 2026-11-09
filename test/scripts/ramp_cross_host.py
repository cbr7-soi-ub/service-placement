#!/usr/bin/env python3
"""Coordinate host-local ramp monitors and optionally restore the approved Deployment."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

import ramp_supervisor as local


def validate(plan: dict) -> None:
    if not isinstance(plan, dict) or set(plan) not in (
            {'condition', 'deadline', 'drain_grace_seconds', 'hosts'},
            {'condition', 'deadline', 'drain_grace_seconds', 'hosts', 'rollback'}):
        raise ValueError('invalid cross-host intent')
    condition, deadline, grace, hosts = (plan[k] for k in ('condition', 'deadline', 'drain_grace_seconds', 'hosts'))
    if (not isinstance(condition, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', condition)
            or isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline)
            or isinstance(grace, bool) or not isinstance(grace, (int, float)) or not math.isfinite(grace)
            or not 0 < grace <= 600 or not isinstance(hosts, list) or len(hosts) != 2):
        raise ValueError('invalid cross-host condition, deadline, grace or hosts')
    roles = set()
    for host in hosts:
        required = {'host', 'role', 'run', 'script'}
        optional = {'sudo', 'local', 'guard_path'}
        if (not isinstance(host, dict) or not required <= set(host)
                or set(host) - required - optional
                or any(key in host and type(host[key]) is not bool for key in ('sudo', 'local'))
                or (host.get('sudo', False) and host.get('role') != 'client')):
            raise ValueError('invalid host intent')
        if (not isinstance(host['host'], str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', host['host'])
                or host['role'] not in ('client', 'controller')
                or not all(isinstance(host[k], str) and os.path.isabs(host[k]) and '\n' not in host[k]
                           and '\x00' not in host[k] for k in ('run', 'script'))):
            raise ValueError('invalid SSH host, role or absolute remote paths')
        if ('guard_path' in host and
                (host['role'] != 'client' or host.get('local', False)
                 or not isinstance(host['guard_path'], str) or not os.path.isabs(host['guard_path'])
                 or '\n' in host['guard_path'] or '\x00' in host['guard_path'])):
            raise ValueError('remote client guard_path must be an absolute path')
        roles.add(host['role'])
    if roles != {'client', 'controller'}:
        raise ValueError('exactly one client and controller are required')
    if 'rollback' in plan:
        rollback = plan['rollback']
        required = {'capture', 'capture_sha256', 'journal', 'deadline'}
        remote_keys = {'remote_host', 'remote_script', 'remote_coordinator', 'remote_result'}
        if (not isinstance(rollback, dict)
                or (set(rollback) != required and not (
                    required | remote_keys <= set(rollback)
                    and set(rollback) <= required | remote_keys | {
                        'remote_python', 'keda_uid', 'restart_script', 'restart_journal', 'restart_context',
                        'keda_restore_script', 'keda_capture', 'keda_capture_sha256'}))
                or not all(isinstance(rollback[k], str) and os.path.isabs(rollback[k])
                           and '\x00' not in rollback[k] for k in ('capture', 'journal'))
                or not isinstance(rollback['capture_sha256'], str)
                or not re.fullmatch(r'[0-9a-f]{64}', rollback['capture_sha256'])
                or isinstance(rollback['deadline'], bool)
                or not isinstance(rollback['deadline'], (int, float))
                or not math.isfinite(rollback['deadline'])
                or rollback['deadline'] <= deadline + grace):
            raise ValueError('invalid rollback intent or insufficient rollback deadline')
        if remote_keys <= set(rollback):
            controller = next(host for host in hosts if host['role'] == 'controller')
            if (controller.get('local', False) or rollback['remote_host'] != controller['host']
                    or not all(isinstance(rollback[k], str) and os.path.isabs(rollback[k])
                               and '\n' not in rollback[k] and '\x00' not in rollback[k]
                               for k in ('remote_script', 'remote_coordinator', 'remote_result'))):
                raise ValueError('invalid remote rollback location or host')
            if ('remote_python' in rollback and
                    (not isinstance(rollback['remote_python'], str)
                     or not os.path.isabs(rollback['remote_python'])
                     or '\n' in rollback['remote_python'] or '\x00' in rollback['remote_python'])):
                raise ValueError('invalid remote Python path')
            if ('keda_uid' in rollback and
                    (not isinstance(rollback['keda_uid'], str) or not rollback['keda_uid'])):
                raise ValueError('invalid expected KEDA UID')
            restart_keys = {'restart_script', 'restart_journal', 'restart_context'}
            present = restart_keys & set(rollback)
            if present and present != restart_keys:
                raise ValueError('coordinator restore requires script, journal and context')
            if present and (not all(isinstance(rollback[k], str) and os.path.isabs(rollback[k])
                                    and '\n' not in rollback[k] and '\x00' not in rollback[k]
                                    for k in ('restart_script', 'restart_journal'))
                            or not isinstance(rollback['restart_context'], str)
                            or not rollback['restart_context'].strip()):
                raise ValueError('invalid coordinator restore intent')
            keda_keys = {'keda_restore_script', 'keda_capture', 'keda_capture_sha256'}
            present = keda_keys & set(rollback)
            if present and (present != keda_keys or
                            not all(isinstance(rollback[k], str) and os.path.isabs(rollback[k])
                                    and '\n' not in rollback[k] and '\x00' not in rollback[k]
                                    for k in ('keda_restore_script', 'keda_capture')) or
                            not isinstance(rollback['keda_capture_sha256'], str) or
                            not re.fullmatch(r'[0-9a-f]{64}', rollback['keda_capture_sha256'])):
                raise ValueError('KEDA restoration requires absolute script and capture with pinned hash')


def remote(host: dict, action: str, condition: str, deadline: float, timeout: float) -> dict:
    argv = ['python3', host['script'], action, host['run'], condition, host['role'], str(deadline)]
    if host.get('sudo', False):
        argv = ['sudo', '-n', *argv]
    if host.get('local', False):
        command = argv
    else:
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                   host['host'], shlex.join(argv)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{host['host']}: SSH {action} failed: {result.stderr.strip()}")
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise RuntimeError('remote response is not an object')
    return value


def drained(snapshots: dict) -> bool:
    return set(snapshots) == {'client', 'controller'} and all(
        item.get('monitor', {}).get('state') in ('completed', 'failed')
        and item.get('monitor', {}).get('drain', {}).get('state') == 'verified'
        and all(item.get(key) is False for key in ('monitor_alive', 'worker_alive', 'child_alive'))
        for item in snapshots.values())

def claim_rollback(directory: Path, owner: str) -> None:
    """Permanently claim the single rollback attempt before any remote work."""
    path = directory / 'rollback-attempt.json'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump({'owner': owner, 'identity': local.process_identity(os.getpid()),
                   'started': time.time()}, stream, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def guard_alive(directory: Path, condition: str, deadline: float) -> bool:
    try:
        guard = json.loads((directory / 'guard.json').read_text())
        identity = guard['identity']
        if (guard.get('state') not in ('starting', 'armed')
                or guard.get('condition') != condition or guard.get('deadline') != deadline
                or not local.matches_identity(identity)):
            return False
        stat = Path(f"/proc/{identity['pid']}/stat").read_text()
        process_state = stat[stat.rfind(')') + 2:].split()[0]
        return process_state not in ('Z', 'X', 'x') and local.matches_identity(identity)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def remote_rollback(rollback: dict, evidence_path: Path, digest: str) -> None:
    """Pin drain evidence on the journal host, then invoke its one-shot rollback."""
    if not drained(json.loads(evidence_path.read_text()).get('drain_snapshots', {})):
        raise RuntimeError('cross-host drain is not verified')
    end = time.monotonic() + max(0, rollback['deadline'] - time.time())

    def remaining_time():
        remaining = min(rollback['deadline'] - time.time(), end - time.monotonic())
        if remaining <= 0:
            raise TimeoutError('remote rollback deadline expired')
        return remaining
    evidence = evidence_path.read_bytes()
    if hashlib.sha256(evidence).hexdigest() != digest:
        raise RuntimeError('coordinator evidence changed before transfer')
    # Create new evidence exclusively. An uncertain transfer is never retried.
    upload = (
        "import hashlib,os,sys; data=sys.stdin.buffer.read(); "
        "assert hashlib.sha256(data).hexdigest()==sys.argv[2]; "
        "fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600); "
        "f=os.fdopen(fd,'wb'); f.write(data); f.flush(); os.fsync(f.fileno()); f.close(); "
        "d=os.open(os.path.dirname(sys.argv[1]),os.O_RDONLY|os.O_DIRECTORY); "
        "os.fsync(d); os.close(d)"
    )
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', rollback['remote_host']]
    upload_command = shlex.join(['python3', '-c', upload, rollback['remote_coordinator'], digest])
    copied = subprocess.run([*ssh, upload_command], input=evidence, capture_output=True,
                            timeout=min(15.0, remaining_time()))
    if copied.returncode:
        raise RuntimeError(f"remote evidence transfer failed: {copied.stderr.decode(errors='replace')}")
    argv = [rollback.get('remote_python', 'python3'), rollback['remote_script'],
            '--capture', rollback['capture'],
            '--capture-sha256', rollback['capture_sha256'], '--journal', rollback['journal'],
            '--coordinator', rollback['remote_coordinator'], '--coordinator-sha256', digest,
            '--deadline', str(min(rollback['deadline'], time.time() + remaining_time())),
            '--result', rollback['remote_result']]
    if 'keda_uid' in rollback:
        argv.extend(['--keda-uid', rollback['keda_uid']])
    try:
        result = subprocess.run([*ssh, shlex.join(argv)], capture_output=True, text=True, timeout=remaining_time())
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            f"remote rollback outcome unknown; inspect {rollback['remote_result']} before any retry: {exc}"
        ) from exc
    if result.returncode:
        raise RuntimeError(
            f"remote rollback unverified; inspect {rollback['remote_result']} before any retry: "
            f"{result.stderr.strip()}"
        )
    if 'restart_script' in rollback:
        remaining = remaining_time()
        argv = [rollback.get('remote_python', 'python3'), rollback['restart_script'], 'restore',
                '--context', rollback['restart_context'], '--journal', rollback['restart_journal'],
                '--deadline', str(remaining)]
        try:
            restored = subprocess.run([*ssh, shlex.join(argv)], capture_output=True, text=True, timeout=remaining)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                f"coordinator restore outcome unknown; inspect {rollback['restart_journal']}: {exc}"
            ) from exc
        if restored.returncode:
            raise RuntimeError(
                f"coordinator restore unverified; inspect {rollback['restart_journal']}: "
                f"{restored.stderr.strip()}"
            )
    if 'keda_restore_script' in rollback:
        remaining = remaining_time()
        argv = [rollback.get('remote_python', 'python3'), rollback['keda_restore_script'], 'restore',
                '--capture-path', rollback['keda_capture'], '--capture-sha256', rollback['keda_capture_sha256'],
                '--deployment-capture-path', rollback['capture'],
                '--deployment-capture-sha256', rollback['capture_sha256'],
                '--coordinator-path', rollback['remote_coordinator'], '--coordinator-sha256', digest,
                '--journal-path', rollback['journal'], '--timeout', str(remaining)]
        try:
            restored = subprocess.run([*ssh, shlex.join(argv)], capture_output=True, text=True, timeout=remaining)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'KEDA restore outcome unknown; inspect capture restore intent: {exc}') from exc
        if restored.returncode:
            raise RuntimeError(f'KEDA restore unverified; inspect capture restore intent: {restored.stderr.strip()}')


def supervise(directory: Path, guarded: bool = False) -> int:
    plan = json.loads((directory / 'intent.json').read_text())
    validate(plan)
    lock = (directory / 'coordinator.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = directory / 'coordinator.json'
    if path.exists():
        raise RuntimeError('coordinator already started; inspect existing evidence')
    condition, deadline = plan['condition'], plan['deadline']
    end = time.monotonic() + deadline - time.time()
    drain_end = end + plan['drain_grace_seconds']
    rollback_end = (time.monotonic() + plan['rollback']['deadline'] - time.time()
                    if 'rollback' in plan else None)
    status = {'state': 'running', 'condition': condition, 'deadline': deadline,
              'identity': local.process_identity(os.getpid()), 'started': time.time(),
              'hosts': {h['role']: {'host': h['host'], 'stop_attempted': False} for h in plan['hosts']}}
    local.durable_json(path, status)
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    failure = None
    stopping = False
    backoff = 1.0
    snapshots = {}

    def stop(host):
        nonlocal failure
        record = status['hosts'][host['role']]
        if record['stop_attempted']:
            return
        # Persist intent before the remote mutation; an uncertain result is never retried.
        record['stop_attempted'] = True
        local.durable_json(path, status)
        local.event(directory / 'events.jsonl', 'stop_attempted', role=host['role'], host=host['host'])
        try:
            response = remote(host, 'stop-owned', condition, deadline,
                              max(0.1, min(6.0, drain_end - time.monotonic())))
            record['stop_response'] = response
        except Exception as exc:
            record['stop_error'] = f'{type(exc).__name__}: {exc}'
            failure = failure or 'stop_outcome_unknown'
        local.event(directory / 'events.jsonl', 'stop_result', role=host['role'],
                    response=record.get('stop_response'), error=record.get('stop_error'))
        local.durable_json(path, status)

    try:
        while time.monotonic() < drain_end:
            if interrupted:
                failure = failure or 'signal'
            if guarded and not guard_alive(directory, condition, deadline):
                failure = failure or 'guard_lost'
            if time.time() >= deadline or time.monotonic() >= end:
                failure = failure or 'deadline'
            snapshots = {}
            errors = False
            for host in plan['hosts']:
                role = host['role']
                try:
                    snapshot = remote(host, 'owned-status', condition, deadline,
                                      max(0.1, min(6.0, drain_end - time.monotonic())))
                    snapshots[role] = snapshot
                    status['hosts'][role]['last_status'] = snapshot
                    status['hosts'][role].pop('last_error', None)
                    if snapshot['monitor']['state'] == 'failed':
                        failure = failure or f'{role}_monitor_failed'
                    local.event(directory / 'events.jsonl', 'status_read', role=role, host=host['host'])
                except Exception as exc:
                    status['hosts'][role]['last_error'] = f'{type(exc).__name__}: {exc}'
                    local.event(directory / 'events.jsonl', 'status_error', role=role, host=host['host'],
                                error=status['hosts'][role]['last_error'])
                    errors = True
            local.durable_json(path, status)
            client = snapshots.get('client', {})
            controller = snapshots.get('controller', {})
            client_done = client.get('monitor', {}).get('state') == 'completed'
            controller_done = controller.get('monitor', {}).get('state') == 'completed'
            if controller_done and not client_done and not stopping:
                failure = failure or 'controller_exited_early'
            if failure:
                stopping = True
                for host in plan['hosts']:
                    stop(host)
            elif client_done and not stopping:
                stopping = True
                if not controller_done:
                    stop(next(host for host in plan['hosts'] if host['role'] == 'controller'))
            if drained(snapshots):
                if not client_done or not controller_done:
                    failure = failure or 'worker_failed'
                break
            remaining = drain_end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(backoff, remaining))
            backoff = min(30.0, backoff * 2) if errors else 1.0
        else:
            failure = failure or 'drain_deadline'
        # Exhaustion or an unknown host never establishes a clean drain.
        if not drained(snapshots):
            failure = failure or 'drain_unverified'
            for host in plan['hosts']:
                stop(host)
    except Exception as exc:
        failure = failure or f'{type(exc).__name__}: {exc}'
        for host in plan['hosts']:
            stop(host)
    finally:
        status.update(state='failed' if failure else 'completed', terminal_reason=failure or 'workers_drained',
                      drain_verified=drained(snapshots), drain_snapshots=snapshots, ended=time.time())
        local.durable_json(path, status)
        if 'rollback' in plan:
            rollback = dict(plan['rollback'])
            try:
                remaining = rollback_end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('rollback deadline expired')
                rollback['deadline'] = min(rollback['deadline'], time.time() + remaining)
                # Pin the final drain evidence before one-shot restoration.
                claim_rollback(directory, 'coordinator')
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if 'remote_host' in rollback:
                    remote_rollback(rollback, path, digest)
                else:
                    import ramp_rollback
                    ramp_rollback.execute_from_journal(
                        Path(rollback['capture']), rollback['capture_sha256'],
                        Path(rollback['journal']), path, digest, rollback['deadline'],
                        directory / 'rollback.json')
            except Exception as exc:
                # Keep coordinator.json immutable: it is the pinned drain
                # evidence, not the terminal status of the complete workflow.
                local.durable_json(directory / 'workflow.json', {
                    'state': 'failed', 'coordinator_state': status['state'],
                    'rollback': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                    'ended': time.time()})
                failure = failure or 'rollback_failed'
            else:
                local.durable_json(directory / 'workflow.json', {
                    'state': 'failed' if failure else 'completed',
                    'coordinator_state': status['state'], 'rollback': 'verified',
                    'ended': time.time()})
        lock.close()
    return 1 if failure else 0


def launch(directory: Path, plan: dict) -> dict:
    validate(plan)
    if plan['deadline'] <= time.time():
        raise ValueError('future deadline required')
    directory.mkdir(parents=True, exist_ok=False)
    parent = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    local.durable_json(directory / 'intent.json', plan)
    with (directory / 'coordinator.log').open('a') as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'supervise', str(directory.resolve())],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        identity = local.process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    result = {'pid': child.pid, 'identity': identity, 'created': time.time()}
    local.durable_json(directory / 'launch-process.json', result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    start = sub.add_parser('launch')
    start.add_argument('directory')
    start.add_argument('plan')
    worker = sub.add_parser('supervise')
    worker.add_argument('directory')
    worker.add_argument('--guarded', action='store_true')
    args = parser.parse_args()
    if args.action == 'launch':
        print(json.dumps(launch(Path(args.directory), json.loads(Path(args.plan).read_text()))))
        return 0
    return supervise(Path(args.directory), args.guarded)


if __name__ == '__main__':
    sys.exit(main())
