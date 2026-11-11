#!/usr/bin/env python3
"""Finite remote workers for the overnight placement experiment.

Launched directly from the workstation on each host. No host initiates SSH to
another host; credentials never enter this file or its logs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# The worker is executed by path, so Python otherwise searches scripts/ rather
# than the sibling lifecycle module in test/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def command(argv: list[str], timeout: float = 120) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{argv[:5]}: {result.returncode}: {result.stderr[-2000:]}')
    return result.stdout

def process_identity(pid: int) -> dict | None:
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return {'pid': pid, 'start_ticks': int(stat[stat.rfind(')') + 2:].split()[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (FileNotFoundError, ProcessLookupError):
        return None

def stop_requested(path: Path, identity: dict | None) -> bool:
    if identity is None:
        return False
    try:
        marker = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    actual = marker.get('identity') if isinstance(marker, dict) else None
    return (isinstance(actual, dict) and actual == identity
            and all(type(actual[key]) is type(value) for key, value in identity.items()))


def recover_owned_ues(out: Path, deadline: float | None = None) -> None:
    from owned_ue_lifecycle import recover_owned_ues as recover
    recover(out, deadline)



def validate_policy_args(args: argparse.Namespace) -> None:
    value = getattr(args, 'concurrency_n_safe', None)
    if args.role == 'controller' and getattr(args, 'policy', 'gpu_hpa') == 'concurrency':
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError('concurrency policy requires a calibrated positive --concurrency-n-safe')
    elif value is not None:
        raise ValueError('--concurrency-n-safe is valid only with controller --policy concurrency')
    if getattr(args, 'scaling_only', False) and (
            args.role != 'controller' or getattr(args, 'policy', None) != 'adaptive'):
        raise ValueError('--scaling-only requires the adaptive controller worker')
    if getattr(args, 'phase_schedule', None) and args.role != 'client':
        raise ValueError('--phase-schedule is valid only for client workers')
    if getattr(args, 'policy', None) == 'keda_observer' and (
            args.role != 'controller' or not getattr(args, 'armed', False)
            or not getattr(args, 'kube_context', None)
            or getattr(args, 'deployment_journal', None)):
        raise ValueError('keda_observer requires an armed controller worker with context and no journal')
    if getattr(args, 'health_owner', None) and (
            args.role != 'controller' or getattr(args, 'policy', None) == 'keda_observer'
            or not getattr(args, 'armed', False) or not getattr(args, 'kube_context', None)):
        raise ValueError('--health-owner requires an armed, journaled Python controller worker')
    guard = getattr(args, 'cross_host_guard', None)
    if guard is not None and (args.role != 'client' or not getattr(args, 'armed', False)
                              or not os.path.isabs(guard)):
        raise ValueError('--cross-host-guard requires an armed client and an absolute path')
    inventory_file = getattr(args, 'resource_inventory_file', None)
    inventory_id = getattr(args, 'resource_inventory_id', None)
    if bool(inventory_file) != bool(inventory_id):
        raise ValueError('--resource-inventory-file and --resource-inventory-id must be supplied together')
    if inventory_file and getattr(args, 'resource_kubectl_host', None):
        raise ValueError('resource inventory file and SSH inventory are mutually exclusive')
    if inventory_file and args.role != 'client':
        raise ValueError('resource inventory is valid only for client workers')

def verify_ue_cleanup(out: Path, deadline: float | None = None) -> dict:
    """Inspect this attempt's journal and the local kernel; never mutate either."""
    if deadline is None:
        deadline = time.monotonic() + 30

    def remaining() -> float:
        value = deadline - time.monotonic()
        if not math.isfinite(value) or value <= 0:
            raise TimeoutError('owned UE cleanup verification deadline expired')
        return min(10, value)

    journals = sorted(out.glob('owned_ues_*/lifecycle.jsonl'))
    if not journals:
        raise RuntimeError('owned UE lifecycle journal is missing')
    rules = json.loads(command(['ip', '-j', '-N', 'rule', 'show'], timeout=remaining()))
    routes = json.loads(command(['ip', '-j', '-N', 'route', 'show', 'table', 'all'], timeout=remaining()))
    links = json.loads(command(['ip', '-j', 'addr', 'show'], timeout=remaining()))
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for journal in journals:
        remaining()
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        if not records or records[0].get('event') != 'created':
            raise RuntimeError(f'invalid lifecycle journal: {journal}')
        if records[-1].get('event') != 'stopped' or records[-1].get('errors') != []:
            raise RuntimeError(f'owned UE cleanup did not finish cleanly: {journal}')
        if any(r.get('event') == 'stopped' and r.get('errors') != [] for r in records):
            raise RuntimeError(f'owned UE cleanup reported an error: {journal}')
        for record in records:
            if record.get('event') == 'process_started':
                pid = record['pid']
                if type(pid) is not int or pid <= 0:
                    raise RuntimeError('invalid owned process identity')
                try:
                    stat = Path(f'/proc/{pid}/stat').read_text()
                except FileNotFoundError:
                    continue
                ticks = int(stat[stat.rfind(')') + 2:].split()[19])
                if boot_id == record['boot_id'] and ticks == record['start_ticks']:
                    raise RuntimeError(f'owned UE process {pid} remains')
            elif record.get('event') == 'route_intent':
                table, ip = str(record['table']), record['ip']
                if any(str(rule.get('table')) == table for rule in rules):
                    raise RuntimeError(f'owned UE rule table {table} remains')
                if any(str(route.get('table')) == table for route in routes):
                    raise RuntimeError(f'owned UE route table {table} remains')
                if any(a.get('local') == ip for link in links for a in link.get('addr_info', [])):
                    raise RuntimeError(f'owned UE address {ip} remains')
    remaining()
    return {'state': 'verified', 'journals': [str(path) for path in journals], 'timestamp': time.time()}




def restore(run: Path) -> None:
    raise RuntimeError('legacy restore is disabled: it modifies Open5GS and cannot verify ownership')


def run_guard(args: argparse.Namespace) -> None:
    raise RuntimeError('legacy guard is disabled: its rollback modifies Open5GS')


def _armed_monitor(out: Path, condition: str, role: str, deadline: float,
                   worker_identity: dict | None = None, child_identity: dict | None = None) -> bool:
    """Check the durable monitor identity and its current acknowledgement."""
    try:
        launch = json.loads((out / 'ramp-monitor-launch.json').read_text())
        process = json.loads((out / 'ramp-monitor-process.json').read_text())
        status = json.loads((out / 'ramp-monitor.json').read_text())
        identity = process['identity']
        now = time.time()
        if (launch.get('prearmed') is not True or not isinstance(identity, dict)
                or process['pid'] != identity.get('pid')
                or process_identity(identity['pid']) != identity
                or status.get('identity') != identity or status.get('state') != 'running'
                or any(launch.get(k) != v or status.get(k) != v for k, v in
                       (('condition', condition), ('role', role), ('deadline', deadline)))
                or not isinstance(status.get('heartbeat'), (int, float))
                or not 0 <= now - status['heartbeat'] <= 10):
            return False
        if worker_identity is not None and status.get('worker_identity') != worker_identity:
            return False
        if child_identity is not None and status.get('child_identity') != child_identity:
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
def _cross_host_guard(path: Path, condition: str, deadline: float) -> bool:
    """Require the independently pinned coordinator and its live crash guard."""
    try:
        status = json.loads(path.read_text())
        now = time.time()
        if (status.get('state') != 'armed' or status.get('condition') != condition
                or status.get('deadline') != deadline
                or not isinstance(status.get('heartbeat'), (int, float))
                or not 0 <= now - status['heartbeat'] <= 10):
            return False
        if status.get('transport') == 'ssh-lease-v1':
            relay = status.get('relay_identity')
            monotonic_heartbeat = status.get('monotonic_heartbeat')
            if (not isinstance(relay, dict) or process_identity(relay['pid']) != relay
                    or type(monotonic_heartbeat) not in (int, float)
                    or not 0 <= time.monotonic() - monotonic_heartbeat <= 30
                    or now >= deadline):
                return False
            stat = Path(f"/proc/{relay['pid']}/stat").read_text()
            if stat[stat.rfind(')') + 2:].split()[0] in ('Z', 'X', 'x'):
                return False
            origin = (status.get('identity'), status.get('coordinator_identity'))
            return (all(isinstance(item, dict) and set(item) == {'pid', 'start_ticks', 'boot_id'}
                        and type(item['pid']) is int and item['pid'] > 0
                        and type(item['start_ticks']) is int and item['start_ticks'] > 0
                        and isinstance(item['boot_id'], str) and bool(item['boot_id'])
                        for item in origin) and origin[0] != origin[1])
        if status.get('identity') == status.get('coordinator_identity'):
            return False
        for key in ('identity', 'coordinator_identity'):
            identity = status[key]
            if not isinstance(identity, dict) or process_identity(identity['pid']) != identity:
                return False
            stat = Path(f"/proc/{identity['pid']}/stat").read_text()
            if stat[stat.rfind(')') + 2:].split()[0] in ('Z', 'X'):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def _await_cross_host_guard(path: Path, args: argparse.Namespace, monotonic_deadline: float) -> None:
    end = min(monotonic_deadline, time.monotonic() + 30)
    while time.time() < args.deadline and time.monotonic() < end:
        if _cross_host_guard(path, args.condition, args.deadline):
            return
        time.sleep(0.1)
    raise RuntimeError('cross-host guard and coordinator did not arm before startup deadline')




def _await_armed(out: Path, args: argparse.Namespace, monotonic_deadline: float,
                 worker_identity: dict | None = None, child_identity: dict | None = None) -> None:
    end = min(monotonic_deadline, time.monotonic() + 30)
    while time.time() < args.deadline and time.monotonic() < end:
        if _armed_monitor(out, args.condition, args.role, args.deadline, worker_identity, child_identity):
            return
        time.sleep(0.1)
    raise RuntimeError('independent monitor did not arm and acknowledge the worker before startup deadline')


def run_worker(args: argparse.Namespace) -> None:
    validate_policy_args(args)
    run = Path(args.run)
    out = run / args.condition
    monotonic_deadline = getattr(args, 'monotonic_deadline', None)
    boot_id = getattr(args, 'deadline_boot_id', None)
    if monotonic_deadline is None:
        # Direct callers still get a monotonic bound; spawned workers carry the
        # original deadline calculated before detaching.
        monotonic_deadline = time.monotonic() + max(0, args.deadline - time.time())
    elif (not math.isfinite(monotonic_deadline)
          or boot_id != Path('/proc/sys/kernel/random/boot_id').read_text().strip()):
        raise RuntimeError('worker monotonic deadline is invalid or from another boot')
    if time.time() >= args.deadline or time.monotonic() >= monotonic_deadline:
        raise TimeoutError('worker deadline expired before launch')
    out.mkdir(parents=True, exist_ok=True)
    state = {'state': 'starting', 'timestamp': time.time(), 'condition': args.condition,
             'role': args.role, 'deadline': args.deadline}
    save(out / 'worker.json', state)
    repo = Path(args.repo)
    python = str(repo / '.venv/bin/python3')
    if args.role == 'client':
        argv = [python, str(repo / 'test/unified_benchmark_runner.py'),
                '--mode', args.mode, '--use-envoy', '--auto-switch-ues', '--resource-coverage',
                '--workloads', args.workloads, '--split', args.split,
                '--phase-duration', str(args.duration), '--ramp-up-wait', '5',
                '--cooldown', '0', '--wait-ready-sec', '180', '--warmup', '1',
                '--start-jitter-ms', '1500', '--max-tokens', str(args.tokens),
                '--temperature', '0', '--slo-threshold-ms', '3000',
                '--ttft-slo-threshold-ms', '1000', '--output-dir', str(run),
                '--run-name', args.condition]
        if getattr(args, 'phase_schedule', None):
            argv += ['--phase-schedule', args.phase_schedule]
        if getattr(args, 'network_sources', None):
            argv += ['--network-sources', args.network_sources]
        if getattr(args, 'max_clock_bound_ms', None) is not None:
            argv += ['--max-clock-bound-ms', str(args.max_clock_bound_ms)]
        if getattr(args, 'resource_kubectl_host', None):
            argv += ['--resource-kubectl-host', args.resource_kubectl_host]
        if getattr(args, 'resource_inventory_file', None):
            argv += ['--resource-inventory-file', args.resource_inventory_file,
                     '--resource-inventory-id', args.resource_inventory_id]
    elif args.policy == 'keda_observer':
        argv = [python, str(repo / 'test/scripts/campaign_health.py'),
                '--context', args.kube_context, '--container', 'vllm-serve',
                '--owner', 'keda', '--worker-state', str(out / 'worker.json'),
                '--condition', args.condition, '--role', 'controller',
                '--deadline', str(args.deadline)]
    else:
        argv = [python, str(repo / 'controller/main.py'), '--policy', args.policy,
                '--gpu-target-util', str(args.gpu_target), '--max-replicas', str(args.max_replicas),
                '--use-ttft', '--slo-ms', str(getattr(args, 'slo_ms', 1000)),
                '--startup-lag', str(args.startup),
                '--cooldown-down', str(getattr(args, 'cooldown_down', 180)),
                '--poll-interval', '5',
                '--initial-mu-rps', str(args.initial_mu_rps), '--n-knee', str(args.n_knee),
                '--n-safe', str(args.n_safe), '--loop', '--telemetry-file', str(out / 'telemetry.jsonl')]
        if args.policy == 'concurrency':
            argv += ['--concurrency-n-safe', str(args.concurrency_n_safe)]
        if getattr(args, 'scaling_only', False):
            argv.append('--scaling-only')
        if not getattr(args, 'enable_lmcache', False):
            argv.append('--disable-lmcache')
    env = None
    journal = getattr(args, 'deployment_journal', None)
    context = getattr(args, 'kube_context', None)
    if getattr(args, 'policy', None) == 'keda_observer':
        pass  # The observer receives its context as an argument and never mutates Kubernetes.
    elif journal is not None or context is not None:
        if (args.role != 'controller' or not journal or not os.path.isabs(journal)
                or not isinstance(context, str) or not context.strip()):
            raise ValueError('controller journal requires an absolute path and explicit Kubernetes context')
        env = os.environ.copy()
        env['CONTROLLER_DEPLOYMENT_JOURNAL'] = journal
        env['CONTROLLER_KUBE_CONTEXT'] = context
    state['argv'] = argv
    log = (out / f'{args.role}.log').open('a', buffering=1)
    gate_write = None
    if getattr(args, 'armed', False):
        _await_armed(out, args, monotonic_deadline)
        gate_read, gate_write = os.pipe()
        # EOF means the wrapper died: no workload is executed. exec preserves
        # the child's pinned PID and start time.
        gate_code = (
            "import os,sys\n"
            "fd=int(sys.argv[1]); token=os.read(fd,1); os.close(fd)\n"
            "if token != b'G': sys.exit(125)\n"
            "if sys.argv[3]:\n"
            " sys.path.insert(0,os.path.dirname(sys.argv[2]))\n"
            " from pathlib import Path\n"
            " from overnight_remote import _cross_host_guard\n"
            " if not _cross_host_guard(Path(sys.argv[3]),sys.argv[4],float(sys.argv[5])): sys.exit(125)\n"
            "os.execvpe(sys.argv[6],sys.argv[6:],os.environ)\n"
        )
        try:
            child = subprocess.Popen([sys.executable, '-c', gate_code, str(gate_read),
                                      str(Path(__file__).resolve()), getattr(args, 'cross_host_guard', None) or '',
                                      args.condition, str(args.deadline), *argv],
                                     cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(gate_read,),
                                     **({'env': env} if env is not None else {}))
        finally:
            os.close(gate_read)
    else:
        child = subprocess.Popen(argv, cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, **({'env': env} if env is not None else {}))
    state.update(state='running', pid=os.getpid(), child_pid=child.pid, started=time.time(),
                 identity=process_identity(os.getpid()), child_identity=process_identity(child.pid))
    save(out / 'worker.json', state)
    interrupted_signal = None
    stop_reason = None
    termination_signal = None
    health = None
    health_log = None

    def request_stop(signum: int, frame: object) -> None:
        nonlocal interrupted_signal
        interrupted_signal = signum

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        if gate_write is not None:
            try:
                _await_armed(out, args, monotonic_deadline, state['identity'], state['child_identity'])
                if getattr(args, 'cross_host_guard', None):
                    _await_cross_host_guard(Path(args.cross_host_guard), args, monotonic_deadline)
                if getattr(args, 'health_owner', None) == 'python':
                    from keda_ownership import status as keda_status
                    remaining = min(args.deadline - time.time(), monotonic_deadline - time.monotonic())
                    if remaining <= 0 or not keda_status(
                            args.kube_context, 'services', 'vllm-edge-inference',
                            'vllm-edge-queue-baseline', timeout=min(10, remaining))['python_safe']:
                        raise RuntimeError('Python replica ownership is not verified before controller release')
                if stop_requested(out / 'stop.request', state['identity']) or interrupted_signal:
                    raise RuntimeError('startup interrupted before workload release')
                os.write(gate_write, b'G')
            except BaseException:
                os.close(gate_write)
                gate_write = None
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                state.update(state='failed', terminal_reason='monitor_startup_failed',
                             returncode=child.returncode, ended=time.time())
                raise
            finally:
                if gate_write is not None:
                    os.close(gate_write)
                gate_write = None
        if getattr(args, 'health_owner', None):
            health_log = (out / 'health.log').open('a', buffering=1)
            health_args = [python, str(repo / 'test/scripts/campaign_health.py'),
                           '--context', args.kube_context, '--container', 'vllm-serve',
                           '--owner', args.health_owner, '--worker-state', str(out / 'worker.json'),
                           '--condition', args.condition, '--role', 'controller',
                           '--deadline', str(args.deadline)]
            try:
                health = subprocess.Popen(health_args, cwd=repo, stdout=health_log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            except Exception:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=45)
                state.update(state='failed', terminal_reason='health_monitor_start_failed',
                             returncode=child.returncode, ended=time.time())
                raise
        while child.poll() is None:
            state['heartbeat'] = time.time()
            save(out / 'worker.json', state)
            reason = None
            if interrupted_signal is not None:
                reason = 'signal'
            elif time.time() >= args.deadline or time.monotonic() >= monotonic_deadline:
                reason = 'deadline'
            elif stop_requested(out / 'stop.request', state['identity']):
                reason = 'stop_request'
            elif getattr(args, 'armed', False) and not _armed_monitor(out, args.condition, args.role, args.deadline,
                                                   state['identity'], state['child_identity']):
                reason = 'monitor_unavailable'
            elif getattr(args, 'cross_host_guard', None) and not _cross_host_guard(
                    Path(args.cross_host_guard), args.condition, args.deadline):
                reason = 'cross_host_guard_unavailable'
            elif health is not None and health.poll() is not None:
                reason = 'health_monitor_failed'
            elif (run / 'restore.request').exists():
                reason = 'restore_request'
            if reason is not None:
                # A marker is not evidence that we stopped a live child. Reap an
                # exit observed before signalling without converting it to success.
                if child.poll() is not None:
                    break
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    child.wait()
                    break
                stop_reason = reason
                termination_signal = signal.SIGTERM
                try:
                    child.wait(timeout=180 if args.role == 'client' else 45)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    termination_signal = signal.SIGKILL
                    child.wait()
                break
            time.sleep(2)
        returncode = child.returncode
        terminal_reason = stop_reason or ('child_signal' if returncode < 0 else 'natural_exit')
        expected_exit = returncode == 0 or (
            stop_reason is not None and returncode in (-signal.SIGTERM, -termination_signal)
        )
        terminal_state = 'failed'
        if expected_exit and stop_reason not in ('monitor_unavailable', 'health_monitor_failed',
                                                 'cross_host_guard_unavailable'):
            terminal_state = 'interrupted' if stop_reason in ('signal', 'deadline', 'restore_request') else 'completed'
        state.update(state=terminal_state, returncode=returncode, ended=time.time(),
                     terminal_reason=terminal_reason, worker_signal=interrupted_signal,
                     termination_signal=termination_signal)
    finally:
        if health is not None:
            if health.poll() is None:
                health.terminate()
                try:
                    health.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    health.kill()
                    health.wait()
            if health_log is not None:
                health_log.close()
        if args.role == 'client':
            cleanup_deadline = time.monotonic() + 60
            try:
                # Recovery takes the subscriber lock and only acts on
                # journalled, identity-checked resources after the child exits.
                if child.poll() is None:
                    raise RuntimeError('runner still alive; refusing UE recovery')
                if child.returncode != 0:
                    state['state'] = 'failed'
                    recover_owned_ues(out, cleanup_deadline)
                state['ue_cleanup'] = verify_ue_cleanup(out, cleanup_deadline)
            except Exception as exc:
                state['ue_cleanup'] = {'state': 'unverified', 'error': str(exc)}
                state['state'] = 'failed'
        save(out / 'worker.json', state)
        log.close()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ('owned-status', 'stop-owned', 'rescue-owned', 'artifact-manifest'):
        import ramp_supervisor
        sys.exit(ramp_supervisor.main())
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['spawn', 'worker', 'guard', 'restore'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--deadline', type=float, default=0)
    parser.add_argument('--condition', default='condition')
    parser.add_argument('--role', choices=['client', 'controller'], default='client')
    parser.add_argument('--mode', default='baseline')
    parser.add_argument('--policy', default='gpu_hpa')
    parser.add_argument('--gpu-target', type=float, default=80)
    parser.add_argument('--max-replicas', type=int, default=3)
    parser.add_argument('--startup', type=float, default=60)
    parser.add_argument('--slo-ms', type=float, default=1000)
    parser.add_argument('--cooldown-down', type=float, default=180)
    parser.add_argument('--initial-mu-rps', type=float, default=3.8)
    parser.add_argument('--n-knee', type=float, default=7.0)
    parser.add_argument('--n-safe', type=float, default=6.0)
    parser.add_argument('--concurrency-n-safe', type=float, default=None,
                        help='Calibrated safe outstanding requests per ready replica')
    parser.add_argument('--workloads', default='2')
    parser.add_argument('--split', default='50:50')
    parser.add_argument('--phase-schedule',
                        help='Exact ordered UE allocations total:gnb2:gnb3 for client worker')
    parser.add_argument('--duration', type=float, default=90)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--network-sources', help='Read-only network source JSON on the client host')
    parser.add_argument('--max-clock-bound-ms', type=float,
                        help='Predeclared maximum pairwise clock offset bound for phase evidence')
    parser.add_argument('--resource-kubectl-host',
                        help='SSH destination for core-side read-only pod inventory')
    parser.add_argument('--resource-inventory-file',
                        help='Local workstation-fed resource inventory snapshot')
    parser.add_argument('--resource-inventory-id',
                        help='Expected unique inventory attempt identifier')
    parser.add_argument('--armed', action='store_true',
                        help='Arm an independent host monitor before starting the worker')
    parser.add_argument('--cross-host-guard',
                        help='Absolute local guard.json required throughout an armed client run')
    parser.add_argument('--enable-lmcache', action='store_true',
                        help='Enable proactive LMCache KV migration in controller')
    parser.add_argument('--scaling-only', action='store_true',
                        help='Run adaptive controller with replica-only actuation')
    parser.add_argument('--health-owner', choices=['python'],
                        help='Monitor deployment and exclusive Python autoscaler ownership')
    parser.add_argument('--deployment-journal', help='Absolute preinitialized controller journal path')
    parser.add_argument('--kube-context', help='Explicit Kubernetes context for a journaled controller')
    parser.add_argument('--monotonic-deadline', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--deadline-boot-id', help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = Path(args.run)
    if args.action == 'spawn':
        if (not args.condition or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.condition)
                or not math.isfinite(args.deadline) or args.deadline <= time.time()):
            raise ValueError('condition ID and future finite deadline are required')
        validate_policy_args(args)
        if args.monotonic_deadline is not None or args.deadline_boot_id is not None:
            raise ValueError('spawn calculates its own monotonic deadline')
        if args.policy != 'keda_observer' and (args.deployment_journal is not None or args.kube_context is not None) and (
                args.role != 'controller' or not args.deployment_journal
                or not os.path.isabs(args.deployment_journal)
                or not args.kube_context or not args.kube_context.strip()):
            raise ValueError('controller journal requires an absolute path and explicit Kubernetes context')
        monotonic_deadline = time.monotonic() + max(0, args.deadline - time.time())
        boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        out = run / args.condition
        out.mkdir(parents=True, exist_ok=True)
        launch = out / 'launch.json'
        # Write immutable intent exclusively before starting a possibly detached
        # child. An interrupted launch is unknown and must never be repeated.
        argv = [sys.executable, str(Path(__file__).resolve()), 'worker', *sys.argv[2:],
                '--monotonic-deadline', str(monotonic_deadline), '--deadline-boot-id', boot_id]
        fd = os.open(launch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump({'state': 'launching', 'argv': argv, 'timestamp': time.time(),
                       'deadline': args.deadline, 'monotonic_deadline': monotonic_deadline,
                       'deadline_boot_id': boot_id}, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if args.armed:
            from ramp_supervisor import launch_worker_monitor
            launch_worker_monitor(run, args.condition, args.role, args.deadline, prearmed=True)
            _await_armed(out, args, monotonic_deadline)
        with (out / 'supervisor.log').open('a') as log:
            child = subprocess.Popen(argv, cwd=args.repo, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(out / 'launch-process.json', {'pid': child.pid, 'identity': process_identity(child.pid),
                                           'timestamp': time.time()})
        print(json.dumps({'pid': child.pid, 'condition': args.condition}))
    elif args.action == 'guard':
        run_guard(args)
    elif args.action == 'restore':
        restore(run)
    else:
        if args.monotonic_deadline is None or args.deadline_boot_id is None:
            raise ValueError('worker must be launched with the original monotonic deadline')
        run_worker(args)


if __name__ == '__main__':
    main()
