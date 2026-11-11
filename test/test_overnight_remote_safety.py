import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


spec = importlib.util.spec_from_file_location('overnight_remote_safety', Path(__file__).parent / 'scripts/overnight_remote.py')
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


class RemoteSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.journal = self.out / 'owned_ues_test/lifecycle.jsonl'
        self.journal.parent.mkdir()
        self.records = [
            {'event': 'created'},
            {'event': 'route_intent', 'ip': '10.63.1.101', 'iface': 'uesimtun0', 'table': 20001},
            {'event': 'stopped', 'errors': []},
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, rules=(), routes=(), links=()):
        self.journal.write_text(''.join(json.dumps(r) + '\n' for r in self.records))
        with patch.object(remote, 'command', side_effect=map(json.dumps, [rules, routes, links])):
            return remote.verify_ue_cleanup(self.out)

    def test_clean_owned_lifecycle(self):
        self.assertEqual(self.verify()['state'], 'verified')

    def test_missing_and_unclean_journals_fail_closed(self):
        self.journal.parent.rmdir()
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            remote.verify_ue_cleanup(self.out)
        self.journal.parent.mkdir()
        self.records[-1]['errors'] = ['failed cleanup']
        with self.assertRaisesRegex(RuntimeError, 'cleanup'):
            self.verify()

    def test_lingering_rule_route_and_address_fail_closed(self):
        for evidence in (
            {'rules': [{'table': 20001}]},
            {'routes': [{'table': 20001}]},
            {'links': [{'addr_info': [{'local': '10.63.1.101'}]}]},
        ):
            with self.subTest(evidence=evidence), self.assertRaises(RuntimeError):
                self.verify(**evidence)

    def test_owned_live_process_fails_closed(self):
        stat = Path(f'/proc/{os.getpid()}/stat').read_text()
        self.records.insert(1, {'event': 'process_started', 'pid': os.getpid(),
                                'start_ticks': int(stat[stat.rfind(')') + 2:].split()[19]),
                                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()})
        with self.assertRaisesRegex(RuntimeError, 'process'):
            self.verify()

    def test_cleanup_verification_shares_one_deadline_across_reads(self):
        self.journal.write_text(''.join(json.dumps(r) + '\n' for r in self.records))
        clock = [100.0]

        def command(argv, timeout):
            self.assertLessEqual(timeout, 105.0 - clock[0])
            clock[0] += 3
            return '[]'

        with patch.object(remote.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(remote, 'command', side_effect=command) as execute:
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                remote.verify_ue_cleanup(self.out, 105.0)
        self.assertEqual(execute.call_count, 2)

    def test_legacy_open5gs_rollback_is_disabled(self):
        with patch.object(remote, 'command') as execute:
            with self.assertRaisesRegex(RuntimeError, 'disabled'):
                remote.restore(self.out)
            execute.assert_not_called()

    def test_unknown_spawn_outcome_is_never_relaunched(self):
        argv = ['overnight_remote.py', 'spawn', '--run', str(self.out), '--repo', str(self.out),
                '--condition', 'attempt', '--deadline', str(remote.time.time() + 60)]
        with patch.object(sys, 'argv', argv), \
                patch.object(remote.subprocess, 'Popen', side_effect=OSError('unknown launch')) as spawn:
            with self.assertRaisesRegex(OSError, 'unknown launch'):
                remote.main()
            with self.assertRaises(FileExistsError):
                remote.main()
            self.assertEqual(spawn.call_count, 1)
        intent = json.loads((self.out / 'attempt/launch.json').read_text())
        self.assertEqual(intent['state'], 'launching')

    def test_spawn_persists_original_monotonic_deadline(self):
        argv = ['overnight_remote.py', 'spawn', '--run', str(self.out), '--repo', str(self.out),
                '--condition', 'attempt', '--deadline', '160']
        child = Mock(pid=12345)
        with patch.object(sys, 'argv', argv), \
                patch.object(remote.time, 'time', return_value=100), \
                patch.object(remote.time, 'monotonic', return_value=50), \
                patch.object(remote.subprocess, 'Popen', return_value=child) as spawn:
            remote.main()
        intent = json.loads((self.out / 'attempt/launch.json').read_text())
        self.assertEqual(intent['monotonic_deadline'], 110)
        self.assertEqual(intent['deadline_boot_id'], Path('/proc/sys/kernel/random/boot_id').read_text().strip())
        self.assertEqual(spawn.call_args.args[0], intent['argv'])

    def test_worker_rejects_expired_or_other_boot_deadline_before_spawn(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='controller',
                                  repo=str(self.out), deadline=1000, monotonic_deadline=10,
                                  deadline_boot_id='wrong-boot')
        with patch.object(remote.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'another boot'):
                remote.run_worker(args)
            args.deadline_boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            with patch.object(remote.time, 'time', return_value=100), \
                    patch.object(remote.time, 'monotonic', return_value=11):
                with self.assertRaises(TimeoutError):
                    remote.run_worker(args)
            launch.assert_not_called()

    def test_armed_worker_never_starts_child_if_monitor_is_unavailable(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='controller',
                                  repo=str(self.out), deadline=remote.time.time() + 60, armed=True,
                                  policy='gpu_hpa', gpu_target=80, max_replicas=3,
                                  startup=60, initial_mu_rps=3.8, n_knee=7, n_safe=6)
        with patch.object(remote, '_await_armed', side_effect=RuntimeError('monitor unavailable')), \
                patch.object(remote.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'monitor unavailable'):
                remote.run_worker(args)
            launch.assert_not_called()

    def test_armed_monitor_requires_live_identity_and_matching_acknowledgement(self):
        out = self.out / 'attempt'
        out.mkdir()
        deadline = remote.time.time() + 60
        monitor = {'pid': 123, 'start_ticks': 456, 'boot_id': 'boot'}
        worker = {'pid': 321, 'start_ticks': 654, 'boot_id': 'boot'}
        child = {'pid': 322, 'start_ticks': 655, 'boot_id': 'boot'}
        intent = {'condition': 'attempt', 'role': 'client', 'deadline': deadline, 'prearmed': True}
        (out / 'ramp-monitor-launch.json').write_text(json.dumps(intent))
        (out / 'ramp-monitor-process.json').write_text(json.dumps({'pid': 123, 'identity': monitor}))
        status = {**intent, 'identity': monitor, 'state': 'running', 'heartbeat': remote.time.time(),
                  'worker_identity': worker, 'child_identity': child}
        (out / 'ramp-monitor.json').write_text(json.dumps(status))
        with patch.object(remote, 'process_identity', return_value=monitor):
            self.assertTrue(remote._armed_monitor(out, 'attempt', 'client', deadline, worker, child))
            self.assertFalse(remote._armed_monitor(out, 'attempt', 'client', deadline, worker, {}))
            status['heartbeat'] -= 20
            (out / 'ramp-monitor.json').write_text(json.dumps(status))
            self.assertFalse(remote._armed_monitor(out, 'attempt', 'client', deadline, worker, child))
        with patch.object(remote, 'process_identity', return_value=None):
            self.assertFalse(remote._armed_monitor(out, 'attempt', 'client', deadline))

    def test_client_guard_rejects_dead_or_stale_coordinator(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            deadline = remote.time.time() + 60
            status = {'state': 'armed', 'condition': 'attempt', 'deadline': deadline,
                      'heartbeat': remote.time.time(),
                      'identity': remote.process_identity(os.getpid()),
                      'coordinator_identity': remote.process_identity(child.pid)}
            path = self.out / 'guard.json'
            path.write_text(json.dumps(status))
            self.assertTrue(remote._cross_host_guard(path, 'attempt', deadline))
            self.assertFalse(remote._cross_host_guard(path, 'other', deadline))
            status['heartbeat'] -= 20
            path.write_text(json.dumps(status))
            self.assertFalse(remote._cross_host_guard(path, 'attempt', deadline))
            status['heartbeat'] = remote.time.time()
            path.write_text(json.dumps(status))
            child.terminate()
            child.wait(timeout=5)
            self.assertFalse(remote._cross_host_guard(path, 'attempt', deadline))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_remote_guard_requires_live_local_relay_and_fresh_monotonic_lease(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            deadline = remote.time.time() + 60
            origin = {'pid': 123, 'start_ticks': 456, 'boot_id': 'workstation'}
            coordinator = {'pid': 124, 'start_ticks': 457, 'boot_id': 'workstation'}
            status = {'transport': 'ssh-lease-v1', 'state': 'armed', 'condition': 'attempt',
                      'deadline': deadline, 'heartbeat': remote.time.time(),
                      'monotonic_heartbeat': remote.time.monotonic(),
                      'relay_identity': remote.process_identity(child.pid),
                      'identity': origin, 'coordinator_identity': coordinator}
            path = self.out / 'lease.json'
            path.write_text(json.dumps(status))
            self.assertTrue(remote._cross_host_guard(path, 'attempt', deadline))
            self.assertFalse(remote._cross_host_guard(path, 'other', deadline))
            status['monotonic_heartbeat'] -= 35
            path.write_text(json.dumps(status))
            self.assertFalse(remote._cross_host_guard(path, 'attempt', deadline))
            status['monotonic_heartbeat'] = remote.time.monotonic()
            path.write_text(json.dumps(status))
            child.terminate()
            child.wait(timeout=5)
            self.assertFalse(remote._cross_host_guard(path, 'attempt', deadline))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_worker_stops_at_monotonic_deadline_after_wall_clock_recedes(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='controller',
                                  repo=str(self.out), deadline=1000, monotonic_deadline=10,
                                  deadline_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                                  policy='gpu_hpa', gpu_target=80, max_replicas=3,
                                  startup=60, initial_mu_rps=3.8, n_knee=7, n_safe=6)
        child = Mock(pid=12345, returncode=-15)
        child.poll.return_value = None
        with patch.object(remote.time, 'time', return_value=100), \
                patch.object(remote.time, 'monotonic', side_effect=[5, 11]), \
                patch.object(remote.subprocess, 'Popen', return_value=child), \
                patch.object(remote.signal, 'signal'), \
                patch.object(remote.os, 'killpg') as kill:
            remote.run_worker(args)
        kill.assert_called_once_with(child.pid, remote.signal.SIGTERM)
        state = json.loads((self.out / 'attempt/worker.json').read_text())
        self.assertEqual(state['terminal_reason'], 'deadline')
        self.assertEqual(state['state'], 'interrupted')

    def test_controller_journal_path_is_passed_to_controller(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='controller',
                                  repo=str(self.out), deadline=remote.time.time() + 60,
                                  policy='gpu_hpa', gpu_target=80, max_replicas=3,
                                  startup=60, initial_mu_rps=3.8, n_knee=7, n_safe=6,
                                  deployment_journal='/private/campaign-journal.json', kube_context='test-context')
        child = Mock(pid=12345, returncode=0)
        child.poll.return_value = 0
        with patch.object(remote.subprocess, 'Popen', return_value=child) as launch, \
                patch.object(remote.signal, 'signal'):
            remote.run_worker(args)
        self.assertEqual(launch.call_args.kwargs['env']['CONTROLLER_DEPLOYMENT_JOURNAL'],
                         '/private/campaign-journal.json')
        self.assertEqual(launch.call_args.kwargs['env']['CONTROLLER_KUBE_CONTEXT'], 'test-context')

    def test_concurrency_controller_requires_and_passes_calibrated_threshold(self):
        args = argparse.Namespace(
            run=str(self.out), condition='concurrency', role='controller',
            repo=str(self.out), deadline=remote.time.time() + 60,
            policy='concurrency', concurrency_n_safe=4.5,
            gpu_target=80, max_replicas=3, startup=60, initial_mu_rps=3.8,
            n_knee=7, n_safe=6,
        )
        child = Mock(pid=12345, returncode=0)
        child.poll.return_value = 0
        with patch.object(remote.subprocess, 'Popen', return_value=child) as launch, \
                patch.object(remote.signal, 'signal'):
            remote.run_worker(args)

        argv = launch.call_args.args[0]
        self.assertEqual(argv[argv.index('--policy') + 1], 'concurrency')
        self.assertEqual(argv[argv.index('--concurrency-n-safe') + 1], '4.5')

    def test_concurrency_policy_rejects_missing_or_nonpositive_threshold(self):
        args = argparse.Namespace(role='controller', policy='concurrency')
        with self.assertRaisesRegex(ValueError, 'calibrated positive'):
            remote.validate_policy_args(args)
        args.concurrency_n_safe = 0
        with self.assertRaisesRegex(ValueError, 'calibrated positive'):
            remote.validate_policy_args(args)

    def test_stop_request_requires_exact_worker_identity(self):
        marker = self.out / 'stop.request'
        identity = remote.process_identity(os.getpid())
        self.assertFalse(remote.stop_requested(marker, identity))
        marker.write_text('not JSON')
        self.assertFalse(remote.stop_requested(marker, identity))
        marker.write_text(json.dumps({'identity': {**identity, 'start_ticks': identity['start_ticks'] + 1}}))
        self.assertFalse(remote.stop_requested(marker, identity))
        marker.write_text(json.dumps({'identity': identity}))
        self.assertFalse(remote.stop_requested(marker, None))
        self.assertTrue(remote.stop_requested(marker, identity))

    def test_abnormal_client_exit_recovers_but_remains_failed(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='client',
                                  repo=str(self.out), deadline=remote.time.time() + 60,
                                  mode='baseline', workloads='2', split='50:50', duration=1,
                                  tokens=32, network_sources='sources.json', max_clock_bound_ms=40,
                                  resource_kubectl_host='member@10.34.211.140')
        child = Mock(pid=12345, returncode=1)
        child.poll.return_value = 1
        with patch.object(remote.subprocess, 'Popen', return_value=child) as launch, \
                patch.object(remote.signal, 'signal'), \
                patch.object(remote, 'recover_owned_ues') as recover, \
                patch.object(remote, 'verify_ue_cleanup', return_value={'state': 'verified'}) as verify:
            remote.run_worker(args)
        argv = launch.call_args.args[0]
        self.assertIn('--resource-coverage', argv)
        self.assertEqual(argv[argv.index('--resource-kubectl-host') + 1], 'member@10.34.211.140')
        self.assertEqual(argv[argv.index('--network-sources') + 1], 'sources.json')
        self.assertEqual(argv[argv.index('--max-clock-bound-ms') + 1], '40')
        out = self.out / 'attempt'
        self.assertEqual(recover.call_args.args[0], out)
        self.assertEqual(recover.call_args.args, verify.call_args.args)
        state = json.loads((out / 'worker.json').read_text())
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(state['ue_cleanup']['state'], 'verified')

    def test_recovery_failure_blocks_client_success(self):
        args = argparse.Namespace(run=str(self.out), condition='attempt', role='client',
                                  repo=str(self.out), deadline=remote.time.time() + 60,
                                  mode='baseline', workloads='2', split='50:50', duration=1,
                                  tokens=32, network_sources=None)
        child = Mock(pid=12345, returncode=1)
        child.poll.return_value = 1
        with patch.object(remote.subprocess, 'Popen', return_value=child), \
                patch.object(remote.signal, 'signal'), \
                patch.object(remote, 'recover_owned_ues', side_effect=RuntimeError('ambiguous')), \
                patch.object(remote, 'verify_ue_cleanup') as verify:
            remote.run_worker(args)
        verify.assert_not_called()
        state = json.loads((self.out / 'attempt/worker.json').read_text())
        self.assertEqual(state['state'], 'failed')
        self.assertEqual(state['ue_cleanup']['state'], 'unverified')
        self.assertIn('ambiguous', state['ue_cleanup']['error'])


if __name__ == '__main__':
    unittest.main()
