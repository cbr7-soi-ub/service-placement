#!/usr/bin/env python3
"""Workstation-only orchestration of durable core and NUC experiment workers.

No core-to-NUC SSH. Password is read once with getpass and retained only in memory.
The core-side independent guard restores the snapshot at the campaign deadline.
"""
from __future__ import annotations
import argparse
import getpass
import hashlib
import json
import math
import re
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

CORE = 'member@10.34.211.140'
NUC = 'yogarn@10.34.210.67'
CORE_REPO = '/home/member/5g-placement-controller'
NUC_REPO = '/home/yogarn/5g-placement-controller'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3']

def load_frozen_selection(path: Path) -> dict:
    selection = json.loads(path.read_text())
    if not isinstance(selection, dict):
        raise ValueError('frozen selection must be a JSON object')
    ramp = selection.get('ramp')
    if (not isinstance(ramp, list) or len(ramp) < 3
            or any(type(value) is not int or not 2 <= value <= 50 for value in ramp)):
        raise ValueError('frozen ramp must contain at least three integer UE points in [2, 50]')
    peak = max(ramp)
    peak_index = ramp.index(peak)
    if (peak_index == 0 or peak_index == len(ramp) - 1
            or ramp[0] != ramp[-1]
            or any(a >= b for a, b in zip(ramp[:peak_index], ramp[1:peak_index + 1]))
            or any(a <= b for a, b in zip(ramp[peak_index:], ramp[peak_index + 1:]))):
        raise ValueError('frozen ramp must rise to one peak and descend to its starting UE point')
    tokens = selection.get('ramp_tokens')
    target = selection.get('gpu_hpa_target')
    max_num_seqs = selection.get('max_num_seqs')
    n_safe = selection.get('concurrency_n_safe')
    if type(tokens) is not int or tokens <= 0:
        raise ValueError('frozen ramp_tokens must be a positive integer')
    if type(target) not in (int, float) or not math.isfinite(target) or not 0 < target <= 100:
        raise ValueError('frozen gpu_hpa_target must be finite and in (0, 100]')
    if type(max_num_seqs) is not int or max_num_seqs not in (7, 16, 25):
        raise ValueError('frozen max_num_seqs must be one calibrated candidate: 7, 16 or 25')
    if (type(n_safe) not in (int, float) or not math.isfinite(n_safe) or n_safe <= 0):
        raise ValueError('frozen concurrency_n_safe must be a finite positive calibrated value')
    for key in ('deployment_uid', 'vllm_image', 'model', 'calibration_node'):
        if not isinstance(selection.get(key), str) or not selection[key].strip():
            raise ValueError(f'frozen {key} is required')
    return selection


class Campaign:
    def __init__(self, root: Path, password: str, plot_python: str, smoke_condition: str, prefix: str):
        self.root = root.resolve()
        self.password = password
        self.plot_python = plot_python
        self.manifest = json.loads((root / 'campaign.json').read_text())
        self.deadline = self.manifest['deadline_epoch']
        self.smoke_condition = smoke_condition
        self.prefix = prefix
        self.core_run = f'{CORE_REPO}/test/results/{root.name}'
        self.nuc_run = f'{NUC_REPO}/test/results/{root.name}'
        index_path = self.root / 'campaign-index.json'
        self.index = json.loads(index_path.read_text()) if index_path.exists() else []

    def log(self, message):
        print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), message, flush=True)
        with (self.root / 'orchestrator-events.jsonl').open('a') as output:
            output.write(json.dumps({'timestamp': time.time(), 'message': message}) + '\n')

    def remote(self, host, command, password=None, timeout=40):
        result = subprocess.run([*SSH, host, command], input=password + '\n' if password else None,
                                capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'{host}: exit {result.returncode}: {result.stderr[-1800:]}')
        return result.stdout

    def fetch_json(self, host, path):
        # One finite remote read; never restart an experiment because this fails.
        code = 'import pathlib; print(pathlib.Path(' + repr(path) + ').read_text())'
        return json.loads(self.remote(host, 'python3 -c ' + shlex.quote(code)))

    def put_json(self, host, path, data):
        # Structured stdin transfer, not a password or a shell interpolation payload.
        code = 'import pathlib,sys; p=pathlib.Path(' + repr(path) + '); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.stdin.read())'
        result = subprocess.run([*SSH, host, 'python3 -c ' + shlex.quote(code)], input=json.dumps(data, indent=2), capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr)


    def sync_nuc_results_to_core(self):
        """Copy NUC results through this workstation after every worker is terminal."""
        if not self.index:
            raise RuntimeError('refusing NUC result sync without launched campaign workers')
        terminal = {'completed', 'failed', 'interrupted'}
        for entry in self.index:
            role = entry['role']
            if role not in ('client', 'controller'):
                raise RuntimeError(f"refusing result sync for unknown worker role: {role}")
            host, run = (CORE, self.core_run) if role == 'controller' else (NUC, self.nuc_run)
            state = self.fetch_json(host, run + '/' + entry['condition'] + '/worker.json')
            if state.get('state') not in terminal:
                raise RuntimeError(f"refusing NUC result sync while {entry['condition']} is {state.get('state')}")
            if role == 'client' and state.get('ue_cleanup', {}).get('state') != 'verified':
                raise RuntimeError(f"refusing NUC result sync before UE cleanup verifies for {entry['condition']}")
        nuc_user = NUC.split('@', 1)[0]
        self.remote(NUC, 'sudo -S -p "" chown -R -- ' + shlex.quote(nuc_user) +
                    ' ' + shlex.quote(self.nuc_run), self.password)

        remote_source = NUC + ':' + self.nuc_run + '/'
        remote_destination = CORE + ':' + self.core_run + '/nuc-results/'
        common = ['rsync', '-az', '--checksum', '--partial', '--timeout=20',
                  '-e', shlex.join(SSH)]
        with tempfile.TemporaryDirectory(prefix='overnight-nuc-results-') as temporary:
            staging = Path(temporary) / 'nuc-results'
            staging.mkdir()
            local = str(staging) + '/'
            pull = [*common, remote_source, local]
            result = subprocess.run(pull, capture_output=True, text=True, timeout=120)
            if result.returncode:
                raise RuntimeError('NUC result download failed: ' + result.stderr[-1800:])
            pull_verify = ['rsync', '-azn', '--checksum', '--itemize-changes',
                           '--out-format=%i%n', '--timeout=20', '-e', shlex.join(SSH),
                           remote_source, local]
            checked = subprocess.run(pull_verify, capture_output=True, text=True, timeout=120)
            if checked.returncode or checked.stdout.strip():
                raise RuntimeError('NUC result download verification failed: ' +
                                   (checked.stderr + checked.stdout)[-1800:])
            push = [*common, local, remote_destination]
            result = subprocess.run(push, capture_output=True, text=True, timeout=120)
            if result.returncode:
                raise RuntimeError('core result upload failed: ' + result.stderr[-1800:])
            push_verify = ['rsync', '-azn', '--checksum', '--itemize-changes',
                           '--out-format=%i%n', '--timeout=20', '-e', shlex.join(SSH),
                           local, remote_destination]
            checked = subprocess.run(push_verify, capture_output=True, text=True, timeout=120)
            if checked.returncode or checked.stdout.strip():
                raise RuntimeError('core result upload verification failed: ' +
                                   (checked.stderr + checked.stdout)[-1800:])
        self.log('NUC results copied through workstation and checksum-verified on core; NUC originals retained')
    def collect(self):
        for host, path in [(CORE, self.core_run), (NUC, self.nuc_run)]:
            result = subprocess.run(['rsync', '-az', '--partial', '--timeout=20', '-e', shlex.join(SSH), host + ':' + path + '/', str(self.root) + '/'], capture_output=True, text=True, timeout=60)
            if result.returncode:
                self.log(f'Collection delayed from {host}: exit {result.returncode}; remote artifacts retained')
        result = subprocess.run([self.plot_python, str(Path(__file__).with_name('overnight_plot.py')), '--results-dir', str(self.root)], capture_output=True, text=True, timeout=90)
        if result.returncode:
            self.log('Plotting failed: ' + result.stderr[-1800:])

    def wait_worker(self, host, path):
        last_state = None
        while time.time() < self.deadline - 60:
            try:
                state = self.fetch_json(host, path + '/worker.json')
                if state['state'] != last_state:
                    self.log(path.rsplit('/', 1)[-1] + ': ' + state['state'])
                    last_state = state['state']
                if state['state'] in ('completed', 'failed', 'interrupted'):
                    self.collect()
                    return state
            except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                self.log('Observer disconnected or worker starting; do not duplicate: ' + str(exc)[:200])
            self.collect()
            time.sleep(15)
        raise TimeoutError('Campaign collection reserve reached')

    def launch(self, condition, role='client', policy='gpu_hpa', workloads='2', split='50:50', duration=90, tokens=128, maximum=3, gpu_target=80, concurrency_n_safe=None, limit=None):
        condition = self.prefix + condition
        if time.time() > self.deadline - 600:
            raise TimeoutError('Less than ten minutes remain; refusing new condition')
        if (role == 'controller' and policy == 'concurrency'
                and (isinstance(concurrency_n_safe, bool)
                     or not isinstance(concurrency_n_safe, (int, float))
                     or not math.isfinite(concurrency_n_safe) or concurrency_n_safe <= 0)):
            raise ValueError('concurrency controller requires a calibrated positive concurrency_n_safe')
        if concurrency_n_safe is not None and (role != 'controller' or policy != 'concurrency'):
            raise ValueError('concurrency_n_safe is valid only for a concurrency controller')
        host, repo, run = (NUC, NUC_REPO, self.nuc_run) if role == 'client' else (CORE, CORE_REPO, self.core_run)
        args = ['python3', repo + '/test/scripts/overnight_remote.py', 'spawn', '--run', run, '--repo', repo,
                '--condition', condition, '--role', role, '--deadline', str(min(self.deadline - 120, limit or self.deadline - 180)),
                '--mode', 'proposed' if policy in ('adaptive', 'concurrency') else 'baseline', '--policy', policy,
                '--gpu-target', str(gpu_target), '--max-replicas', str(maximum), '--workloads', workloads,
                '--split', split, '--duration', str(duration), '--tokens', str(tokens)]
        if concurrency_n_safe is not None:
            args += ['--concurrency-n-safe', str(concurrency_n_safe)]
        if role == 'client':
            args += ['--resource-kubectl-host', CORE]
        entry = {'condition': condition, 'role': role, 'policy': policy, 'workloads': workloads,
                 'split': split, 'duration': duration, 'tokens': tokens, 'max_replicas': maximum,
                 'gpu_target': gpu_target, 'concurrency_n_safe': concurrency_n_safe,
                 'timestamp': time.time(), 'state': 'launching'}
        self.index.append(entry)
        self.save_index()
        self.log('Launching ' + condition)
        try:
            output = self.remote(host, ("sudo -S -p '' " if role == 'client' else '') + shlex.join(args), self.password if role == 'client' else None)
            entry.update(state='launched', launch=json.loads(output))
        except Exception:
            # SSH may have failed after launch. Resolve identity before proceeding.
            entry['state'] = 'launch_unconfirmed'
            self.save_index()
            self.log('Launch acknowledgement unavailable; inspecting existing identity, never relaunching')
            for _ in range(12):
                try:
                    entry.update(state='launched', launch=self.fetch_json(host, run + '/' + condition + '/launch.json'))
                    break
                except Exception:
                    time.sleep(10)
            else:
                raise RuntimeError('Cannot establish whether remote launch succeeded')
        self.save_index()
        return host, run + '/' + condition

    def save_index(self):
        (self.root / 'campaign-index.json').write_text(json.dumps(self.index, indent=2))

    def run_client(self, condition, **kwargs):
        actual = self.prefix + condition
        local_state = self.root / actual / 'worker.json'
        if local_state.exists():
            state = self.fetch_json(NUC, self.nuc_run + '/' + actual + '/worker.json')
            argv = state['argv']
            expected = {'--workloads': str(kwargs.get('workloads', '2')), '--split': kwargs.get('split', '50:50'),
                        '--max-tokens': str(kwargs.get('tokens', 128))}
            if any(argv[argv.index(flag) + 1] != value for flag, value in expected.items()):
                raise RuntimeError(actual + ': existing workload differs; refusing reuse or overwrite')
            if float(argv[argv.index('--phase-duration') + 1]) != float(kwargs.get('duration', 90)):
                raise RuntimeError(actual + ': existing duration differs')
            if state['state'] == 'completed':
                self.log('Reusing completed evidence, not rerunning: ' + actual)
                summary = self.fetch_json(NUC, self.nuc_run + '/' + actual + '/unified_benchmark_summary.json')
                return summary
            if state['state'] in ('failed', 'interrupted'):
                raise RuntimeError(actual + ': prior attempt failed; requires a new explicit attempt ID')
            host, path = NUC, self.nuc_run + '/' + actual
            self.log('Reattaching to existing worker, not duplicating: ' + actual)
        else:
            host, path = self.launch(condition, **kwargs)
        state = self.wait_worker(host, path)
        for entry in self.index:
            if entry['condition'] == actual:
                entry.update(state=state['state'], returncode=state.get('returncode'))
        self.save_index()
        if state['state'] != 'completed':
            raise RuntimeError(condition + ' failed; retaining evidence and stopping confirmation')
        return json.loads((self.root / Path(path).name / 'unified_benchmark_summary.json').read_text())

    def stop_controller(self, condition):
        condition = self.prefix + condition
        path = self.core_run + '/' + condition
        state = self.fetch_json(CORE, path + '/worker.json')
        if state.get('state') in ('completed', 'failed', 'interrupted'):
            return state
        identity = state.get('identity')
        if not isinstance(identity, dict):
            raise RuntimeError(condition + ': worker identity unavailable; refusing stop request')
        self.put_json(CORE, path + '/stop.request', {'identity': identity, 'timestamp': time.time()})
        return self.wait_worker(CORE, path)

    def verify_live_selection(self, selection: dict) -> None:
        deployment = json.loads(self.remote(
            CORE, 'kubectl -n services get deployment vllm-edge-inference -o json'))
        metadata = deployment.get('metadata', {})
        template = deployment.get('spec', {}).get('template', {}).get('spec', {})
        if metadata.get('uid') != selection['deployment_uid']:
            raise RuntimeError('live Deployment UID differs from frozen calibration')
        if deployment.get('spec', {}).get('replicas') != 1:
            raise RuntimeError('calibration requires exactly one desired Deployment replica')
        matches = [container for container in template.get('containers', [])
                   if container.get('name') == 'vllm-serve']
        if len(matches) != 1 or matches[0].get('image') != selection['vllm_image']:
            raise RuntimeError('live vLLM container image differs from frozen calibration')
        command = ' '.join(matches[0].get('command', []) + matches[0].get('args', []))
        if selection['model'] not in command:
            raise RuntimeError('live model differs from frozen calibration')
        max_sequences = re.findall(r'--max-num-seqs\s+(\d+)', command)
        if len(max_sequences) != 1 or int(max_sequences[0]) != selection['max_num_seqs']:
            raise RuntimeError('live max-num-seqs does not match the frozen calibrated value')
        pods = json.loads(self.remote(
            CORE, "kubectl -n services get pods -l app=vllm-edge-inference -o json"))
        ready = []
        for pod in pods.get('items', []):
            statuses = pod.get('status', {}).get('containerStatuses', [])
            if (not pod.get('metadata', {}).get('deletionTimestamp')
                    and statuses and all(container.get('ready') for container in statuses)):
                ready.append(pod)
        if len(ready) != 1 or ready[0].get('spec', {}).get('nodeName') != selection['calibration_node']:
            raise RuntimeError('live ready replica/node differs from frozen calibration')

    def execute(self):
        selection_path = self.root / 'frozen-selection.json'
        selection_bytes = selection_path.read_bytes()
        selection = load_frozen_selection(selection_path)
        selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
        self.verify_live_selection(selection)
        ramp = ','.join(map(str, selection['ramp']))
        ramp_tokens = selection['ramp_tokens']
        gpu_target = selection['gpu_hpa_target']
        concurrency_n_safe = selection['concurrency_n_safe']
        max_num_seqs = selection['max_num_seqs']
        self.log(f'Using frozen selection sha256={selection_sha256}; max-num-seqs={max_num_seqs}, concurrency_n_safe={concurrency_n_safe}; no recalibration or Deployment reset')

        smoke = self.wait_worker(NUC, self.nuc_run + '/' + self.smoke_condition)
        if smoke['state'] != 'completed':
            raise RuntimeError('Real UE smoke failed')
        evidence = json.loads((self.root / self.smoke_condition / 'unified_benchmark_summary.json').read_text())['phases'][0]
        if evidence['gnb2_success'] < 1 or evidence['gnb3_success'] < 1 or evidence['usage_missing_requests'] or evidence['availability_pct'] < 95:
            raise RuntimeError('UE-bound smoke lacks valid per-cell inference/token evidence; lifecycle exit status alone is insufficient')
        for policy in ['gpu_hpa', 'concurrency']:
            controller = 'ramp_' + policy + '_controller'
            self.launch(controller, role='controller', policy=policy, maximum=3, gpu_target=gpu_target,
                        concurrency_n_safe=concurrency_n_safe if policy == 'concurrency' else None)
            try:
                time.sleep(10)
                self.run_client('ramp_' + policy, policy=policy, workloads=ramp,
                                duration=300, tokens=ramp_tokens, gpu_target=gpu_target,
                                limit=time.time() + len(selection['ramp']) * 430 + 240)
            finally:
                self.stop_controller(controller)
        self.log('Ramp measurement schedule finished')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--plot-python', default='/tmp/5g-overnight-analysis/bin/python')
    parser.add_argument('--smoke-condition', default='smoke_ue2_attempt02')
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    root = Path(args.results_dir)
    try:
        load_frozen_selection(root / 'frozen-selection.json')
    except (OSError, ValueError) as exc:
        parser.error(f'campaign requires a valid frozen-selection.json: {exc}')
    print('ORCHESTRATOR_READY', flush=True)
    password = getpass.getpass('NUC sudo credential (memory only): ')
    campaign = Campaign(root, password, args.plot_python, args.smoke_condition, args.prefix)
    try:
        campaign.execute()
        status = {'state': 'measurements_completed', 'timestamp': time.time()}
    except Exception as exc:
        campaign.log('Campaign stopped safely: ' + str(exc))
        status = {'state': 'failed_or_blocked', 'error': str(exc), 'timestamp': time.time()}
    finally:
        (campaign.root / 'terminal-status.json').write_text(json.dumps(locals().get('status', {'state': 'interrupted'}), indent=2))
        if campaign.index:
            for host, run in [(CORE, campaign.core_run), (NUC, campaign.nuc_run)]:
                try:
                    campaign.put_json(host, run + '/restore.request', {'timestamp': time.time()})
                except Exception as exc:
                    campaign.log('Immediate cleanup request unreachable; finite remote deadline remains armed: ' + str(exc)[:200])
            try:
                campaign.sync_nuc_results_to_core()
            except Exception as exc:
                campaign.log('NUC-to-core result sync deferred; NUC artifacts retained: ' + str(exc)[:200])
            try:
                campaign.collect()
            except Exception as exc:
                campaign.log('Final collection delayed; remote artifacts retained: ' + str(exc)[:200])
        else:
            campaign.log('No remote worker launch recorded; skipping remote cleanup and collection')
    campaign.log('Terminal status: ' + status['state'])


if __name__ == '__main__':
    main()
