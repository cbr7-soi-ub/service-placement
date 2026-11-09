"""Offline tests for the nonproduction supervisor and restricted rollback."""
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parent / 'scripts' / 'ramp_supervisor.py'
spec = importlib.util.spec_from_file_location('ramp_supervisor', SCRIPT)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


def plan(*conditions):
    return {'deadline_seconds': 8, 'rollback_margin_seconds': 2, 'conditions': list(conditions)}


def condition(name, seconds=0.05, deadline=2, exit_code=0, gate_pass=True):
    return {'id': name, 'seconds': seconds, 'deadline_seconds': deadline,
            'exit_code': exit_code, 'gate_pass': gate_pass}


def wait_for(path, predicate, timeout=6):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = json.loads(path.read_text())
            if predicate(value):
                return value
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(0.02)
    raise AssertionError(f'timed out waiting for {path}')


@unittest.skipUnless(hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'), 'Linux pidfds required')
class RehearsalTests(unittest.TestCase):
    def test_detached_completion_and_duplicate_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            launched = supervisor.launch_rehearsal(run, plan(condition('first'), condition('second')))
            state = wait_for(run / 'supervisor.json', lambda s: s['state'] != 'running')
            self.assertEqual(state['state'], 'completed')
            self.assertEqual(state['rollback'], 'verified')
            self.assertEqual(state['identity']['pid'], launched['pid'])
            self.assertEqual(json.loads((run / 'fixture-state.json').read_text()), {'value': 'before'})
            self.assertEqual(json.loads((run / 'campaign-index.json').read_text())['conditions'],
                             {'first': 'completed', 'second': 'completed'})
            events = [json.loads(line)['event'] for line in (run / 'first/events.jsonl').read_text().splitlines()]
            self.assertEqual(events, ['phase_started', 'phase_checkpoint', 'phase_drained', 'terminal'])
            with self.assertRaises(FileExistsError):
                supervisor.launch_rehearsal(run, plan(condition('first')))

    def test_worker_failure_or_invalid_gate_blocks_next(self):
        for failed in (condition('bad', exit_code=1), condition('bad', gate_pass=False)):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp) / 'run'
                supervisor.launch_rehearsal(run, plan(failed, condition('next')))
                state = wait_for(run / 'supervisor.json', lambda s: s['state'] != 'running')
                index = json.loads((run / 'campaign-index.json').read_text())['conditions']
                self.assertEqual(state['state'], 'failed')
                self.assertEqual(state['rollback'], 'verified')
                self.assertIn(index['bad'], ('failed', 'invalid'))
                self.assertEqual(index['next'], 'not_run')
                self.assertFalse((run / 'next').exists())

    def test_worker_deadline_kills_owned_fixture_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            supervisor.launch_rehearsal(run, plan(condition('slow', seconds=5, deadline=0.2), condition('next')))
            state = wait_for(run / 'supervisor.json', lambda s: s['state'] != 'running')
            worker = json.loads((run / 'slow/worker.json').read_text())
            self.assertEqual(state['terminal_reason'], 'worker_deadline')
            self.assertEqual(state['rollback'], 'verified')
            self.assertEqual(worker['terminal_reason'], 'worker_deadline')
            self.assertFalse(supervisor.matches_identity(worker['identity']))
            self.assertEqual(json.loads((run / 'campaign-index.json').read_text())['conditions']['next'], 'not_run')

    def test_global_work_deadline_preserves_rollback_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            config = plan(condition('slow', seconds=4, deadline=5), condition('next'))
            config.update(deadline_seconds=2, rollback_margin_seconds=1)
            supervisor.launch_rehearsal(run, config)
            state = wait_for(run / 'supervisor.json', lambda s: s['state'] != 'running')
            self.assertEqual(state['terminal_reason'], 'worker_deadline')
            self.assertEqual(state['rollback'], 'verified')
            self.assertEqual(json.loads((run / 'campaign-index.json').read_text())['conditions']['next'], 'not_run')

    def test_mismatched_identity_is_not_signalled(self):
        class Child:
            pid = 123

            def poll(self):
                return None

        with patch.object(supervisor.os, 'pidfd_open', return_value=456), \
             patch.object(supervisor.os, 'close'), \
             patch.object(supervisor, 'matches_identity', return_value=False), \
             patch.object(supervisor.signal, 'pidfd_send_signal') as send:
            with self.assertRaisesRegex(RuntimeError, 'identity changed'):
                supervisor._stop_worker(Child(), {'pid': 123}, 1)
            send.assert_not_called()

    def test_termination_and_independent_launcher_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            run, config = base / 'run', base / 'plan.json'
            config.write_text(json.dumps(plan(condition('slow', seconds=4))))
            launcher = subprocess.run([sys.executable, str(SCRIPT), 'rehearse', '--run', str(run), '--plan', str(config)],
                                      capture_output=True, text=True, timeout=4, check=True)
            launched = json.loads(launcher.stdout)
            worker = wait_for(run / 'slow/worker.json', lambda s: s['state'] == 'running')
            identity = wait_for(run / 'supervisor.json', lambda s: s['state'] == 'running')['identity']
            self.assertEqual(identity['pid'], launched['pid'])
            self.assertTrue(supervisor.matches_identity(identity))
            os.kill(identity['pid'], signal.SIGTERM)
            state = wait_for(run / 'supervisor.json', lambda s: s['state'] != 'running')
            self.assertEqual(state['terminal_reason'], 'signal')
            self.assertEqual(state['rollback'], 'verified')
            self.assertFalse(supervisor.matches_identity(worker['identity']))

    def test_fixture_rollback_refuses_foreign_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'fixture-state.json').write_text('{"value":"foreign"}')
            with self.assertRaisesRegex(RuntimeError, 'refusing rollback'):
                supervisor._fixture_rollback(run)
            self.assertEqual(json.loads((run / 'fixture-state.json').read_text()), {'value': 'foreign'})


class RollbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.snapshot = Path(self.temp.name) / 'snapshot.json'
        self.before = {'apiVersion': 'apps/v1', 'kind': 'Deployment',
                       'metadata': {'name': 'vllm-edge-inference', 'namespace': 'services',
                                    'uid': 'uid', 'resourceVersion': '1'},
                       'spec': {'replicas': 1}}
        self.treated = {'metadata': {'uid': 'uid', 'resourceVersion': '2'},
                        'spec': {'replicas': 2}}

    def capture(self):
        with patch.object(supervisor, '_kubectl', return_value=json.dumps(self.before)):
            return supervisor.capture_deployment('test-context', 2, self.snapshot)

    def test_capture_pins_the_current_live_deployment(self):
        captured = self.capture()
        self.assertEqual(captured['snapshot_path'], str(self.snapshot))
        snapshot = json.loads(self.snapshot.read_text())
        self.assertEqual(snapshot['spec'], self.before['spec'])
        self.assertEqual(captured['snapshot_sha256'],
                         hashlib.sha256(self.snapshot.read_bytes()).hexdigest())

    def test_capture_rejects_wrong_live_deployment_identity(self):
        with patch.object(supervisor, '_kubectl', return_value=json.dumps(self.treated)):
            with self.assertRaisesRegex(ValueError, 'unexpected live Deployment'):
                supervisor.capture_deployment('ctx', 2, self.snapshot)
        self.assertFalse(self.snapshot.exists())

    def test_restore_uses_fixed_target_and_atomic_tests(self):
        captured = self.capture()
        with patch.object(supervisor, '_kubectl', side_effect=[json.dumps(self.treated), '', json.dumps(self.before), '']) as kube:
            supervisor.restore_deployment(captured, self.treated['spec'], time.time() + 10)
        patch_args = kube.call_args_list[1].args[1]
        self.assertEqual(patch_args[:4], ['patch', 'deployment/vllm-edge-inference', '--type=json', '-p'])
        operations = json.loads(patch_args[4])
        self.assertEqual([op['path'] for op in operations], ['/metadata/uid', '/metadata/resourceVersion', '/spec', '/spec'])
        self.assertEqual(operations[-1]['value'], self.before['spec'])
        self.assertEqual(kube.call_args_list[-1].args[1][:3], ['rollout', 'status', 'deployment/vllm-edge-inference'])

    def test_foreign_spec_uid_and_modified_snapshot_refused_without_patch(self):
        captured = self.capture()
        for changed in ({'metadata': {'uid': 'uid', 'resourceVersion': '2'}, 'spec': {'replicas': 3}},
                        {'metadata': {'uid': 'other', 'resourceVersion': '2'}, 'spec': {'replicas': 2}}):
            with self.subTest(changed=changed), patch.object(supervisor, '_kubectl', return_value=json.dumps(changed)) as kube:
                with self.assertRaises(RuntimeError):
                    supervisor.restore_deployment(captured, self.treated['spec'], time.time() + 10)
                self.assertEqual(kube.call_count, 1)
        self.snapshot.write_text('{}')
        with patch.object(supervisor, '_kubectl') as kube:
            with self.assertRaisesRegex(RuntimeError, 'snapshot changed'):
                supervisor.restore_deployment(captured, self.treated['spec'], time.time() + 10)
            kube.assert_not_called()

    def test_timed_out_patch_not_repeated(self):
        captured = self.capture()
        with patch.object(supervisor, '_kubectl', side_effect=[json.dumps(self.treated), subprocess.TimeoutExpired('kubectl', 1)]) as kube:
            with self.assertRaises(subprocess.TimeoutExpired):
                supervisor.restore_deployment(captured, self.treated['spec'], time.time() + 10)
            self.assertEqual(kube.call_count, 2)

    def test_production_cli_is_fail_closed(self):
        result = subprocess.run([sys.executable, str(SCRIPT), 'campaign'], capture_output=True, text=True, timeout=3)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('production launch blocked', result.stderr)


class OwnedMonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.out = self.run / 'attempt'
        self.out.mkdir()
        self.deadline = time.time() + 60
        self.identity = {'pid': 43210, 'start_ticks': 10, 'boot_id': 'boot'}
        self.child_identity = {'pid': 43211, 'start_ticks': 11, 'boot_id': 'boot'}
        self.state = {'condition': 'attempt', 'role': 'client', 'deadline': self.deadline,
                      'state': 'running', 'identity': self.identity, 'child_identity': self.child_identity,
                      'started': time.time(), 'heartbeat': time.time()}
        self.state.update(pid=self.identity['pid'], child_pid=self.child_identity['pid'])
        (self.out / 'launch-process.json').write_text(json.dumps(
            {'pid': self.identity['pid'], 'identity': self.identity}))

    def save(self):
        (self.out / 'worker.json').write_text(json.dumps(self.state))

    def monitor(self):
        def drain(out, state):
            return {'state': 'verified', 'stop_requested': supervisor.request_owned_stop(out, state)}
        with patch.object(supervisor.signal, 'signal'), patch.object(supervisor, 'drain_owned_worker', side_effect=drain):
            return supervisor.monitor_owned_worker(self.run, 'attempt', 'client', self.deadline)

    def test_stale_heartbeat_requests_stop_without_claiming_drain(self):
        self.state['heartbeat'] -= 100
        self.save()
        with patch.object(supervisor, 'matches_identity', return_value=True):
            self.assertEqual(self.monitor(), 1)
        status = json.loads((self.out / 'ramp-monitor.json').read_text())
        self.assertEqual(status['terminal_reason'], 'heartbeat_invalid')
        self.assertTrue(status['stop_requested'])
        self.assertEqual(json.loads((self.out / 'stop.request').read_text())['identity'], self.identity)

    def test_wrong_identity_and_unverified_cleanup_fail_closed(self):
        self.save()
        with patch.object(supervisor, 'matches_identity', return_value=False):
            self.assertEqual(self.monitor(), 1)
        self.assertFalse((self.out / 'stop.request').exists())
        (self.out / 'ramp-monitor.json').unlink()
        self.state.update(state='completed', returncode=0, ue_cleanup={'state': 'unverified'})
        self.save()
        self.assertEqual(self.monitor(), 1)
        self.assertEqual(json.loads((self.out / 'ramp-monitor.json').read_text())['terminal_reason'],
                         'ue_cleanup_unverified')

    def test_mismatched_condition_refused_and_monitor_not_restarted(self):
        self.state['condition'] = 'other'
        self.save()
        self.assertEqual(self.monitor(), 1)
        with self.assertRaisesRegex(RuntimeError, 'already started'):
            self.monitor()
        self.assertFalse((self.out / 'stop.request').exists())

    def test_unknown_launch_or_foreign_stop_is_not_owned(self):
        self.save()
        (self.out / 'launch-process.json').write_text('{}')
        self.assertEqual(self.monitor(), 1)
        self.assertFalse((self.out / 'stop.request').exists())
        (self.out / 'stop.request').write_text(json.dumps({'identity': self.child_identity}))
        with patch.object(supervisor, 'matches_identity', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'another worker'):
                supervisor.request_owned_stop(self.out, self.state)

    def test_terminal_manifest_and_collection_require_stable_hashes(self):
        self.state.update(state='completed', returncode=0, ue_cleanup={'state': 'verified'})
        self.save()
        with patch.object(supervisor, 'matches_identity', return_value=False):
            manifest = supervisor.artifact_manifest(self.out, 'attempt', 'client', self.deadline)
        supervisor.verify_collection(manifest, manifest, self.out)
        (self.out / 'worker.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'hashes'):
            supervisor.verify_collection(manifest, manifest, self.out)
        with self.assertRaisesRegex(RuntimeError, 'hashes'):
            supervisor.verify_collection(manifest, {}, self.out)

    def test_manifest_refuses_live_workers_and_symlinks(self):
        self.state.update(state='completed', returncode=0)
        self.save()
        with patch.object(supervisor, 'matches_identity', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'still alive'):
                supervisor.artifact_manifest(self.out, 'attempt', 'client', self.deadline)
        (self.out / 'link').symlink_to(self.out / 'worker.json')
        with patch.object(supervisor, 'matches_identity', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'symlink'):
                supervisor.artifact_manifest(self.out, 'attempt', 'client', self.deadline)

    def test_crashed_worker_drains_exact_child_and_recovers_journal(self):
        self.save()
        alive = {self.identity['pid']: False, self.child_identity['pid']: True}
        recovery = Mock()
        recovery.verify_ue_cleanup.return_value = {'state': 'verified', 'journals': ['journal']}

        def stop(identity, grace, deadline):
            self.assertEqual(identity, self.child_identity)
            alive[identity['pid']] = False

        with patch.object(supervisor, 'matches_identity', side_effect=lambda ident: alive[ident['pid']]), \
                patch.object(supervisor, '_stop_identity', side_effect=stop) as stop_child, \
                patch.dict(sys.modules, {'overnight_remote': recovery}):
            result = supervisor.drain_owned_worker(self.out, self.state, timeout=10)
        stop_child.assert_called_once()
        self.assertEqual(recovery.recover_owned_ues.call_args.args[0], self.out)
        self.assertEqual(recovery.recover_owned_ues.call_args.args,
                         recovery.verify_ue_cleanup.call_args.args)
        self.assertEqual(stop_child.call_args.args[2], recovery.recover_owned_ues.call_args.args[1])
        self.assertEqual(result['state'], 'verified')
        self.assertTrue(result['recovered'])
        self.assertFalse(result['stop_requested'])

    def test_reused_pid_is_not_signalled(self):
        with patch.object(supervisor.os, 'pidfd_open', return_value=77), \
                patch.object(supervisor.os, 'close'), \
                patch.object(supervisor, 'matches_identity', return_value=False), \
                patch.object(supervisor.signal, 'pidfd_send_signal') as send:
            supervisor._stop_identity(self.child_identity, 0)
        send.assert_not_called()

    def test_orphan_cleanup_failure_is_not_verified(self):
        self.save()
        recovery = Mock()
        recovery.recover_owned_ues.side_effect = RuntimeError('journal missing')
        with patch.object(supervisor, 'matches_identity', return_value=False), \
                patch.dict(sys.modules, {'overnight_remote': recovery}):
            with self.assertRaisesRegex(RuntimeError, 'journal missing'):
                supervisor.drain_owned_worker(self.out, self.state, timeout=10)
        recovery.verify_ue_cleanup.assert_not_called()

    def test_worker_cleanup_assertion_cannot_replace_missing_journal(self):
        self.state.update(state='completed', returncode=0, ue_cleanup={'state': 'verified'})
        self.save()
        recovery = Mock()
        recovery.verify_ue_cleanup.side_effect = RuntimeError('journal missing')
        with patch.object(supervisor, 'matches_identity', return_value=False), \
                patch.dict(sys.modules, {'overnight_remote': recovery}):
            with self.assertRaisesRegex(RuntimeError, 'journal missing'):
                supervisor.drain_owned_worker(self.out, self.state, timeout=10)
        recovery.recover_owned_ues.assert_not_called()
        self.assertEqual(recovery.verify_ue_cleanup.call_args.args[0], self.out)

    def test_exhausted_drain_budget_never_starts_recovery_or_claims_success(self):
        self.save()
        recovery = Mock()
        with patch.object(supervisor, 'matches_identity', return_value=False), \
                patch.object(supervisor.time, 'monotonic', side_effect=[100.0, 111.0]), \
                patch.dict(sys.modules, {'overnight_remote': recovery}):
            with self.assertRaisesRegex(TimeoutError, 'drain deadline'):
                supervisor.drain_owned_worker(self.out, self.state, timeout=10)
        recovery.recover_owned_ues.assert_not_called()
        recovery.verify_ue_cleanup.assert_not_called()

    def test_missing_cleanup_never_completes_monitor(self):
        self.state.update(state='completed', returncode=0)
        self.save()
        with patch.object(supervisor.signal, 'signal'), \
                patch.object(supervisor, 'drain_owned_worker', side_effect=RuntimeError('journal missing')):
            self.assertEqual(supervisor.monitor_owned_worker(self.run, 'attempt', 'client', self.deadline), 1)
        status = json.loads((self.out / 'ramp-monitor.json').read_text())
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['drain']['state'], 'unverified')
        self.assertIn('journal missing', status['drain']['error'])

    def test_cross_host_status_requires_monitor_launch_identity_and_verified_drain(self):
        self.state.update(state='completed', returncode=0, ue_cleanup={'state': 'verified'})
        self.save()
        monitor_identity = {'pid': 43212, 'start_ticks': 12, 'boot_id': 'boot'}
        intent = {'condition': 'attempt', 'role': 'client', 'deadline': self.deadline}
        (self.out / 'ramp-monitor-launch.json').write_text(json.dumps(intent))
        (self.out / 'ramp-monitor-process.json').write_text(json.dumps(
            {'pid': monitor_identity['pid'], 'identity': monitor_identity}))
        monitor = {**intent, 'identity': monitor_identity, 'state': 'completed',
                   'worker_identity': self.identity, 'child_identity': self.child_identity}
        (self.out / 'ramp-monitor.json').write_text(json.dumps(monitor))
        with patch.object(supervisor, 'matches_identity', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'lacks verified drain'):
                supervisor.owned_status(self.run, 'attempt', 'client', self.deadline)
            monitor['drain'] = {'state': 'verified'}
            (self.out / 'ramp-monitor.json').write_text(json.dumps(monitor))
            result = supervisor.owned_status(self.run, 'attempt', 'client', self.deadline)
            self.assertEqual(result['monitor']['drain']['state'], 'verified')
            monitor['identity'] = self.identity
            (self.out / 'ramp-monitor.json').write_text(json.dumps(monitor))
            with self.assertRaisesRegex(RuntimeError, 'launch identity'):
                supervisor.owned_status(self.run, 'attempt', 'client', self.deadline)
    def test_monitor_rescue_requires_dead_acknowledged_monitor_and_is_one_shot(self):
        self.save()
        monitor_identity = {'pid': 43212, 'start_ticks': 12, 'boot_id': 'boot'}
        intent = {'condition': 'attempt', 'role': 'client', 'deadline': self.deadline}
        (self.out / 'ramp-monitor-launch.json').write_text(json.dumps(intent))
        (self.out / 'ramp-monitor-process.json').write_text(json.dumps(
            {'pid': monitor_identity['pid'], 'identity': monitor_identity}))
        monitor = {**intent, 'identity': monitor_identity, 'state': 'running',
                   'worker_identity': self.identity, 'child_identity': self.child_identity}
        (self.out / 'ramp-monitor.json').write_text(json.dumps(monitor))
        with patch.object(supervisor, 'matches_identity', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'dead monitor'):
                supervisor.rescue_owned(self.run, 'attempt', 'client', self.deadline)
        with patch.object(supervisor, 'matches_identity', return_value=False), \
                patch.object(supervisor, 'drain_owned_worker', return_value={'state': 'verified'}):
            result = supervisor.rescue_owned(self.run, 'attempt', 'client', self.deadline)
            self.assertEqual(result['monitor']['drain']['state'], 'verified')
            self.assertEqual(supervisor.owned_status(self.run, 'attempt', 'client', self.deadline)['monitor']['state'], 'failed')
            with self.assertRaisesRegex(RuntimeError, 'dead monitor'):
                supervisor.rescue_owned(self.run, 'attempt', 'client', self.deadline)



if __name__ == '__main__':
    unittest.main()
