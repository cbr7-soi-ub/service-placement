#!/usr/bin/env python3
"""Launch a coordinator under an independent, one-shot cross-host guard.

`launch DIRECTORY PLAN` creates a new private attempt and starts the guard;
the guard launches the coordinator.  Wait for DIRECTORY/guard.json to say
`armed`, with fresh heartbeat and live matching guard/coordinator identities,
before permitting clients to start.  Neither absence nor stale or terminal
status is authorization.  `supervise` is an internal one-shot entry point.

The guard and coordinator share an exclusive rollback-attempt.json claim.
After coordinator death the guard requests identity-bound host stops, attempts
at most one host rescue on a monitor/status failure, and requires fresh verified
drain snapshots from both hosts. It claims rollback only if the coordinator
lock is available and no prior claim or workflow exists. A refusal, timeout,
unverified drain, or possibly in-flight rollback is `unknown`, never a retry.
This is not a replacement for host monitors or protection against loss of the
guard host. The plan must use a local sudo client, remote controller and remote
rollback; all identities and paths must refer to exclusive, frozen run records.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import ramp_cross_host as cross
import ramp_supervisor as local


def launch(directory: Path, plan: dict) -> dict:
    cross.validate(plan)
    client = next(h for h in plan['hosts'] if h['role'] == 'client')
    controller = next(h for h in plan['hosts'] if h['role'] == 'controller')
    if (not client.get('local') or not client.get('sudo') or controller.get('local')
            or 'rollback' not in plan or 'remote_host' not in plan['rollback']):
        raise ValueError('guard requires local sudo client, remote controller and remote rollback')
    if plan['deadline'] <= time.time():
        raise ValueError('future deadline required')
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    local.durable_json(directory / 'intent.json', plan)
    with (directory / 'guard.log').open('a') as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'supervise',
                                  str(directory.resolve())], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        identity = local.process_identity(child.pid)
    except (FileNotFoundError, ProcessLookupError):
        identity = None
    result = {'pid': child.pid, 'identity': identity, 'guard_status': str((directory / 'guard.json').resolve()),
              'created': time.time()}
    local.durable_json(directory / 'guard-process.json', result)
    return result


def supervise(directory: Path) -> int:
    plan = json.loads((directory / 'intent.json').read_text())
    cross.validate(plan)
    lock = (directory / 'guard.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = directory / 'guard.json'
    if path.exists():
        raise RuntimeError('guard already started; inspect existing evidence')
    condition, deadline = plan['condition'], plan['deadline']
    wall_start, mono_start = time.time(), time.monotonic()
    work_end = mono_start + max(0, deadline - wall_start)
    drain_end = mono_start + max(0, deadline + plan['drain_grace_seconds'] - wall_start)
    final_end = mono_start + max(0, plan['rollback']['deadline'] - wall_start)
    state = {'state': 'starting', 'condition': condition, 'deadline': deadline,
             'identity': local.process_identity(os.getpid()), 'started': wall_start,
             'heartbeat': wall_start}
    local.durable_json(path, state)
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    child = None
    try:
        with (directory / 'coordinator.log').open('a') as log:
            child = subprocess.Popen([sys.executable, str(Path(cross.__file__).resolve()),
                                      'supervise', str(directory), '--guarded'],
                                     stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        identity = local.process_identity(child.pid)
        local.durable_json(directory / 'launch-process.json',
                           {'pid': child.pid, 'identity': identity, 'created': time.time()})
        state['coordinator_identity'] = identity
        while child.poll() is None and not interrupted and time.monotonic() < final_end:
            try:
                coordinator = json.loads((directory / 'coordinator.json').read_text())
            except FileNotFoundError:
                coordinator = None
            if coordinator is not None:
                if (coordinator.get('identity') != identity or coordinator.get('condition') != condition
                        or coordinator.get('deadline') != deadline):
                    raise RuntimeError('coordinator identity or intent mismatch')
                if (coordinator.get('state') == 'running' and time.monotonic() < work_end
                        and time.time() < deadline):
                    state.update(state='armed', heartbeat=time.time())
                else:
                    state.update(state='finishing', heartbeat=time.time())
            else:
                state['heartbeat'] = time.time()
            local.durable_json(path, state)
            time.sleep(0.5)
        if child.poll() is None:
            state.update(state='stopping', heartbeat=time.time(), reason='signal' if interrupted else 'deadline')
            local.durable_json(path, state)
            # Pin the exact child with a pidfd before signalling; never signal a reused PID.
            local._stop_identity(identity, 2.0, time.monotonic() + 7.0)
            child.wait(timeout=1)
        state.update(state='draining', heartbeat=time.time(), coordinator_returncode=child.returncode)
        local.durable_json(path, state)

        # A dead process may leave another holder or a remote operation in flight.
        # The coordinator persists the rollback claim before launching any rollback.
        coordinator_lock = (directory / 'coordinator.lock').open('a+')
        try:
            fcntl.flock(coordinator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('coordinator lock still held; outcome unknown') from exc
        try:
            workflow_path = directory / 'workflow.json'
            if workflow_path.exists():
                workflow = json.loads(workflow_path.read_text())
                final = json.loads((directory / 'coordinator.json').read_text())
                if (workflow.get('rollback') == 'verified' and cross.drained(final.get('drain_snapshots', {}))
                        and final.get('identity') == identity and final.get('condition') == condition
                        and final.get('deadline') == deadline):
                    state.update(state='completed' if workflow.get('state') == 'completed' else 'failed',
                                 rollback='verified', drain_verified=True, ended=time.time())
                    local.durable_json(path, state)
                    return 0 if state['state'] == 'completed' else 1
                # A terminal failure is not proof that no remote mutation happened.
            snapshots = {}
            attempts = {}
            for host in plan['hosts']:
                role = host['role']
                attempts[role] = {'attempted': True, 'started': time.time()}
                state['stop_attempts'] = attempts
                local.durable_json(path, state)
                remaining = min(drain_end - time.monotonic(), deadline + plan['drain_grace_seconds'] - time.time())
                if remaining <= 0:
                    attempts[role]['error'] = 'drain deadline expired'
                    continue
                try:
                    attempts[role]['response'] = cross.remote(host, 'stop-owned', condition, deadline,
                                                              min(6.0, remaining))
                except Exception as exc:
                    attempts[role]['error'] = f'{type(exc).__name__}: {exc}'
                local.durable_json(path, state)
            while time.monotonic() < drain_end and time.time() < deadline + plan['drain_grace_seconds']:
                current = {}
                rescue_failed = False
                for host in plan['hosts']:
                    remaining = min(drain_end - time.monotonic(), deadline + plan['drain_grace_seconds'] - time.time())
                    if remaining <= 0:
                        break
                    role = host['role']
                    needs_rescue = False
                    try:
                        current[role] = cross.remote(host, 'owned-status', condition, deadline,
                                                     min(6.0, remaining))
                        monitor = current[role].get('monitor', {})
                        needs_rescue = (monitor.get('state') == 'failed'
                                        and monitor.get('drain', {}).get('state') != 'verified')
                    except Exception as exc:
                        attempts[role]['status_error'] = f'{type(exc).__name__}: {exc}'
                        needs_rescue = True
                    if needs_rescue and 'rescue_attempted' not in attempts[role]:
                        attempts[role]['rescue_attempted'] = time.time()
                        local.durable_json(path, state)
                        remaining = min(drain_end - time.monotonic(),
                                        deadline + plan['drain_grace_seconds'] - time.time())
                        try:
                            if remaining <= 0:
                                raise TimeoutError('drain deadline expired before rescue')
                            response = cross.remote(host, 'rescue-owned', condition, deadline,
                                                    min(200.0, remaining))
                            attempts[role]['rescue_response'] = response
                            monitor = response.get('monitor', {})
                            if (response.get('state') != 'verified' or monitor.get('state') != 'failed'
                                    or monitor.get('drain', {}).get('state') != 'verified'):
                                raise RuntimeError('rescue response does not prove a verified drain')
                        except Exception as exc:
                            attempts[role]['rescue_error'] = f'{type(exc).__name__}: {exc}'
                            rescue_failed = True
                        local.durable_json(path, state)
                snapshots = current
                state.update(heartbeat=time.time(), stop_attempts=attempts, drain_snapshots=snapshots)
                if rescue_failed:
                    raise RuntimeError('host rescue refused or outcome unknown; inspect one-shot evidence')
                local.durable_json(path, state)
                if cross.drained(snapshots):
                    break
                time.sleep(min(1.0, max(0, drain_end - time.monotonic())))
            if not cross.drained(snapshots):
                raise RuntimeError('both identity-bound drains not verified')
            evidence = directory / 'guard-drain.json'
            local.durable_json(evidence, {'state': 'failed', 'condition': condition, 'deadline': deadline,
                                          'coordinator_identity': identity, 'drain_snapshots': snapshots,
                                          'drain_verified': True, 'ended': time.time()})
            if workflow_path.exists() or (directory / 'rollback-attempt.json').exists():
                raise RuntimeError('rollback previously attempted or workflow exists; outcome unknown')
            if time.monotonic() >= final_end or time.time() >= plan['rollback']['deadline']:
                raise RuntimeError('rollback deadline expired')
            cross.claim_rollback(directory, 'guard')
            digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
            rollback = dict(plan['rollback'])
            rollback['deadline'] = min(rollback['deadline'], time.time() + max(0, final_end - time.monotonic()))
            cross.remote_rollback(rollback, evidence, digest)
            state.update(state='failed', reason='coordinator_died', drain_verified=True,
                         rollback='verified', ended=time.time())
            local.durable_json(path, state)
            return 1
        finally:
            coordinator_lock.close()
    except Exception as exc:
        # A launch failure may have left a coordinator running.  Fail closed and
        # ask it to drain; its own guarded check also notices this status.
        state.update(state='unknown', error=f'{type(exc).__name__}: {exc}', ended=time.time())
        local.durable_json(path, state)
        if child is not None and child.poll() is None and 'coordinator_identity' in state:
            try:
                local._stop_identity(state['coordinator_identity'], 2.0, time.monotonic() + 7.0)
            except Exception:
                pass
        attempts = state.setdefault('stop_attempts', {})
        for host in plan['hosts']:
            role = host['role']
            if role in attempts:
                continue
            remaining = min(drain_end - time.monotonic(), deadline + plan['drain_grace_seconds'] - time.time())
            if remaining <= 0:
                break
            attempts[role] = {'attempted': True, 'started': time.time()}
            local.durable_json(path, state)
            try:
                attempts[role]['response'] = cross.remote(host, 'stop-owned', condition, deadline,
                                                          min(6.0, remaining))
            except Exception as stop_exc:
                attempts[role]['error'] = f'{type(stop_exc).__name__}: {stop_exc}'
            local.durable_json(path, state)
        return 1
    finally:
        lock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='action', required=True)
    start = sub.add_parser('launch', help='create a new attempt and launch guard and coordinator')
    start.add_argument('directory')
    start.add_argument('plan')
    worker = sub.add_parser('supervise', help=argparse.SUPPRESS)
    worker.add_argument('directory')
    args = parser.parse_args()
    if args.action == 'launch':
        print(json.dumps(launch(Path(args.directory), json.loads(Path(args.plan).read_text()))))
        return 0
    return supervise(Path(args.directory).resolve())


if __name__ == '__main__':
    sys.exit(main())
