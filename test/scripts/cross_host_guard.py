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
guard host. The client may be local or use an SSH-fed, host-local lease relay;
the controller and rollback are remote. Paths refer to exclusive run records.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import select
import shlex
import subprocess
import sys
import time

import ramp_cross_host as cross
import ramp_supervisor as local


def launch(directory: Path, plan: dict) -> dict:
    cross.validate(plan)
    client = next(h for h in plan['hosts'] if h['role'] == 'client')
    controller = next(h for h in plan['hosts'] if h['role'] == 'controller')
    if (not client.get('sudo') or controller.get('local')
            or (not client.get('local') and 'guard_path' not in client)
            or 'rollback' not in plan or 'remote_host' not in plan['rollback']):
        raise ValueError('guard requires sudo client, remote controller and remote rollback; remote client requires guard_path')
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

def relay(path: Path, condition: str, deadline: float) -> int:
    """Receive short-lived leases over one SSH stdin; never reconnect or replay."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    except OSError:
        pass
    identity = local.process_identity(os.getpid())
    state = {'state': 'starting', 'relay_identity': identity, 'condition': condition,
             'deadline': deadline, 'transport': 'ssh-lease-v1'}
    local.durable_json(path, state)
    pinned = None
    buffer = b''
    try:
        while time.time() < deadline:
            ready, _, _ = select.select([sys.stdin.fileno()], [], [], 30.0)
            if not ready:
                raise TimeoutError('guard lease timed out')
            data = os.read(sys.stdin.fileno(), 4096)
            if not data:
                raise EOFError('guard lease transport closed')
            buffer += data
            if len(buffer) > 8192:
                raise ValueError('guard lease exceeds limit')
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                source = json.loads(line)
                now = time.time()
                pair = (source.get('identity'), source.get('coordinator_identity'))
                if (source.get('state') != 'armed' or source.get('condition') != condition
                        or source.get('deadline') != deadline
                        or type(source.get('heartbeat')) not in (int, float)
                        or not -10 <= now - source['heartbeat'] <= 30
                        or any(not isinstance(item, dict) or set(item) != {'pid', 'start_ticks', 'boot_id'}
                               or type(item['pid']) is not int or item['pid'] <= 0
                               or type(item['start_ticks']) is not int or item['start_ticks'] <= 0
                               or not isinstance(item['boot_id'], str) or not item['boot_id']
                               for item in pair)
                        or pair[0] == pair[1] or (pinned is not None and pair != pinned)):
                    raise ValueError('invalid or changed guard lease')
                pinned = pair
                state.update(state='armed', identity=pair[0], coordinator_identity=pair[1],
                             heartbeat=now, monotonic_heartbeat=time.monotonic(),
                             source_heartbeat=source['heartbeat'])
                local.durable_json(path, state)
    except Exception as exc:
        state.update(state='disconnected', error=f'{type(exc).__name__}: {exc}')
        local.durable_json(path, state)
        return 1
    state['state'] = 'expired'
    local.durable_json(path, state)
    return 0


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
    relay_process = None
    relay_closed = False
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
            client = next(h for h in plan['hosts'] if h['role'] == 'client')
            if not client.get('local'):
                if state['state'] == 'armed':
                    if relay_closed:
                        raise RuntimeError('guard lease already closed')
                    if child.poll() is not None or not local.matches_identity(identity):
                        raise RuntimeError('coordinator identity no longer live')
                    if relay_process is not None and relay_process.poll() is not None:
                        try:
                            relay_process.stdin.close()
                        except Exception:
                            pass
                        relay_process = None
                    if relay_process is None:
                        remote_script = str(Path(client['script']).with_name('cross_host_guard.py'))
                        argv = ['sudo', '-n', 'python3', remote_script, 'relay',
                                client['guard_path'], condition, str(deadline)]
                        relay_process = subprocess.Popen(
                            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                             '-o', 'ServerAliveInterval=1', '-o', 'ServerAliveCountMax=5',
                             '-o', 'TCPKeepAlive=yes',
                             client['host'], shlex.join(argv)], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)
                        os.set_blocking(relay_process.stdin.fileno(), False)
                    data = (json.dumps(state, separators=(',', ':')) + '\n').encode()
                    try:
                        written = os.write(relay_process.stdin.fileno(), data)
                    except (BlockingIOError, BrokenPipeError, OSError):
                        written = 0
                        try:
                            relay_process.kill()
                        except Exception:
                            pass
                        relay_process = None
                    if written not in (0, len(data)):
                        raise RuntimeError('partial guard lease write')
                elif relay_process is not None and not relay_closed:
                    relay_process.stdin.close()
                    relay_closed = True
            time.sleep(0.5)
        if relay_process is not None and not relay_closed:
            relay_process.stdin.close()
            relay_closed = True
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
        if relay_process is not None and not relay_closed:
            relay_process.stdin.close()
            relay_closed = True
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
        if relay_process is not None and not relay_closed:
            relay_process.stdin.close()
        lock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='action', required=True)
    start = sub.add_parser('launch', help='create a new attempt and launch guard and coordinator')
    start.add_argument('directory')
    start.add_argument('plan')
    worker = sub.add_parser('supervise', help=argparse.SUPPRESS)
    worker.add_argument('directory')
    receiver = sub.add_parser('relay', help=argparse.SUPPRESS)
    receiver.add_argument('path')
    receiver.add_argument('condition')
    receiver.add_argument('deadline', type=float)
    args = parser.parse_args()
    if args.action == 'launch':
        print(json.dumps(launch(Path(args.directory), json.loads(Path(args.plan).read_text()))))
        return 0
    if args.action == 'relay':
        return relay(Path(args.path), args.condition, args.deadline)
    return supervise(Path(args.directory).resolve())


if __name__ == '__main__':
    sys.exit(main())
