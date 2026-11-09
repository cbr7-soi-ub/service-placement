"""Offline tests for the one-shot, fixed-target rollback executor."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / 'scripts'))
SCRIPT = Path(__file__).parent / 'scripts' / 'ramp_rollback.py'
spec = importlib.util.spec_from_file_location('ramp_rollback', SCRIPT)
rollback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rollback)


def write_json(path, value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RollbackExecutorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / 'snapshot.json'
        self.before = {'replicas': 1, 'template': {'spec': {'nodeSelector': {'node': 'one'}}}}
        self.owned = {'replicas': 2, 'template': {'spec': {'nodeSelector': {'node': 'two'}}}}
        write_json(self.snapshot, {'kind': 'Deployment', 'metadata': {
            'name': 'vllm-edge-inference', 'namespace': 'services', 'uid': 'uid'}, 'spec': self.before})
        self.capture = self.root / 'capture.json'
        self.capture_hash = write_json(self.capture, {
            'context': 'test-context', 'uid': 'uid',
            'snapshot_sha256': hashlib.sha256(self.snapshot.read_bytes()).hexdigest(),
            'snapshot_path': str(self.snapshot), 'pre_run_spec': self.before})
        self.owned_path = self.root / 'owned.json'
        self.owned_hash = write_json(self.owned_path, self.owned)
        self.result = self.root / 'result.json'

    def deploy(self, spec, uid='uid', version='2'):
        return json.dumps({'metadata': {'uid': uid, 'resourceVersion': version}, 'spec': spec})

    def run_rollback(self, result=None):
        return rollback.execute(self.capture, self.capture_hash, self.owned_path, self.owned_hash,
                                time.time() + 30, result or self.result)

    def test_owned_spec_is_atomically_restored_and_verified_after_rollout(self):
        calls = [self.deploy(self.owned), '', '', self.deploy(self.before)]
        with patch.object(rollback, '_kubectl', side_effect=calls) as kube:
            result = self.run_rollback()
        self.assertEqual(result['state'], 'verified')
        self.assertEqual(result['scope'], 'services Deployment spec only')
        commands = [call.args[1] for call in kube.call_args_list]
        self.assertEqual([cmd[0] for cmd in commands], ['get', 'patch', 'rollout', 'get'])
        self.assertTrue(all(cmd[1] in (rollback.TARGET, 'status') for cmd in commands))
        operations = json.loads(commands[1][-1])
        self.assertEqual(operations, [
            {'op': 'test', 'path': '/metadata/uid', 'value': 'uid'},
            {'op': 'test', 'path': '/metadata/resourceVersion', 'value': '2'},
            {'op': 'test', 'path': '/spec', 'value': self.owned},
            {'op': 'replace', 'path': '/spec', 'value': self.before},
        ])
        self.assertEqual(json.loads(self.result.read_text())['state'], 'verified')

    def test_already_restored_requires_rollout_and_final_verification(self):
        with patch.object(rollback, '_kubectl', side_effect=[self.deploy(self.before), '', self.deploy(self.before)]) as kube:
            result = self.run_rollback()
        self.assertEqual(result['mutation'], 'not_needed')
        self.assertEqual([c.args[1][0] for c in kube.call_args_list], ['get', 'rollout', 'get'])

    def test_long_rollout_can_use_remaining_recovery_deadline(self):
        def kubectl(_context, args, timeout):
            if args[0] == 'rollout':
                if timeout < 180:
                    raise RuntimeError('rollout needs more than 180 seconds')
                return ''
            if args[0] == 'patch':
                return ''
            return self.deploy(self.owned if not self.result.exists() else self.before)

        calls = [self.deploy(self.owned), '', kubectl, self.deploy(self.before)]
        def respond(context, args, timeout):
            response = calls.pop(0)
            return response(context, args, timeout) if callable(response) else response
        with patch.object(rollback, '_kubectl', side_effect=respond):
            result = rollback.execute(self.capture, self.capture_hash, self.owned_path, self.owned_hash,
                                      time.time() + 240, self.result)
        self.assertEqual(result['state'], 'verified')

    def test_foreign_spec_or_uid_refused(self):
        for current in (self.deploy({'replicas': 9}), self.deploy(self.owned, uid='foreign')):
            with self.subTest(current=current), tempfile.TemporaryDirectory() as directory:
                capture = Path(directory) / 'capture.json'
                capture.write_bytes(self.capture.read_bytes())
                result = Path(directory) / 'result.json'
                with patch.object(rollback, '_kubectl', return_value=current) as kube:
                    with self.assertRaises(RuntimeError):
                        rollback.execute(capture, self.capture_hash, self.owned_path, self.owned_hash,
                                         time.time() + 30, result)
                self.assertEqual(kube.call_count, 1)
                self.assertEqual(json.loads(result.read_text())['mutation'], 'not_started')

    def test_timeout_is_unknown_and_reexecution_cannot_patch(self):
        with patch.object(rollback, '_kubectl', side_effect=[self.deploy(self.owned), subprocess.TimeoutExpired('kubectl', 1)]) as kube:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_rollback()
        self.assertEqual(kube.call_count, 2)
        self.assertEqual(json.loads(self.result.read_text())['mutation'], 'outcome_unknown')
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaises(FileExistsError):
                self.run_rollback(self.root / 'different-result.json')
        kube.assert_not_called()

    def test_changed_snapshot_or_owned_file_fails_before_kubectl(self):
        self.snapshot.write_text('{}')
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaisesRegex(RuntimeError, 'pinned input changed'):
                self.run_rollback()
        kube.assert_not_called()
        self.assertEqual(json.loads(self.result.read_text())['state'], 'failed')

    def test_final_read_must_match_and_rollback_never_claims_full_state(self):
        with patch.object(rollback, '_kubectl', side_effect=[self.deploy(self.owned), '', '', self.deploy({'replicas': 3})]):
            with self.assertRaisesRegex(RuntimeError, 'verification failed'):
                self.run_rollback()
        result = json.loads(self.result.read_text())
        self.assertEqual(result['state'], 'failed')
        self.assertEqual(result['mutation'], 'accepted')

    def test_owned_spec_hash_mismatch_fails_before_kubectl(self):
        self.owned_path.write_text('{"replicas": 17}')
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaisesRegex(RuntimeError, 'pinned input changed'):
                self.run_rollback()
        kube.assert_not_called()

    def test_rollout_failure_is_not_verified(self):
        with patch.object(rollback, '_kubectl', side_effect=[
                self.deploy(self.before), RuntimeError('rollout failed')]):
            with self.assertRaisesRegex(RuntimeError, 'rollout failed'):
                self.run_rollback()
        result = json.loads(self.result.read_text())
        self.assertEqual(result['state'], 'failed')
        self.assertEqual(result['mutation'], 'not_needed')


    def test_expired_deadline_refuses_before_journal_or_kubectl(self):
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaises(ValueError):
                rollback.execute(self.capture, self.capture_hash, self.owned_path, self.owned_hash,
                                 time.time() - 1, self.result)
        kube.assert_not_called()
        self.assertFalse(self.result.exists())


class JournalRollbackTests(RollbackExecutorTests):
    def setUp(self):
        super().setUp()
        self.journal = self.root / 'journal.json'
        self.record = {'version': 1, 'state': 'committed', 'namespace': 'services',
                       'name': 'vllm-edge-inference', 'uid': 'uid', 'resource_version': '2',
                       'initial_resource_version': '1', 'initial_spec': self.before, 'spec': self.owned}
        write_json(self.journal, self.record)
        Path(str(self.journal) + '.lock').touch()
        self.coordinator = self.root / 'coordinator.json'
        snapshots = {}
        for role in ('client', 'controller'):
            intent = {'condition': 'condition', 'role': role, 'deadline': 123}
            snapshots[role] = {
                'monitor': dict(intent, state='completed', drain={'state': 'verified'}),
                'worker': dict(intent), 'monitor_alive': False,
                'worker_alive': False, 'child_alive': False}
        self.evidence = {'state': 'completed', 'drain_verified': True,
                         'condition': 'condition', 'deadline': 123, 'drain_snapshots': snapshots}
        self.coordinator_hash = write_json(self.coordinator, self.evidence)

    def run_journal(self):
        return rollback.execute_from_journal(self.capture, self.capture_hash, self.journal,
                                             self.coordinator, self.coordinator_hash,
                                             time.time() + 30, self.result)

    def test_committed_journal_spec_drives_rollback(self):
        with patch.object(rollback, '_kubectl', side_effect=[
                self.deploy(self.owned), '', '', self.deploy(self.before)]) as kube:
            self.assertEqual(self.run_journal()['state'], 'verified')
        self.assertEqual(json.loads(kube.call_args_list[1].args[1][-1])[2]['value'], self.owned)

    def test_pending_or_mismatched_journal_never_calls_kubectl(self):
        for key, value in [('state', 'pending'), ('uid', 'other'), ('initial_spec', {}),
                           ('resource_version', '')]:
            with self.subTest(key=key):
                write_json(self.journal, dict(self.record, **{key: value}))
                with patch.object(rollback, '_kubectl') as kube:
                    with self.assertRaises(RuntimeError):
                        self.run_journal()
                    kube.assert_not_called()

    def test_missing_journal_and_unverified_drain_never_call_kubectl(self):
        self.journal.unlink()
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaises(FileNotFoundError):
                self.run_journal()
            kube.assert_not_called()
        write_json(self.journal, self.record)
        self.evidence['drain_verified'] = False
        self.coordinator_hash = write_json(self.coordinator, self.evidence)
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaises(RuntimeError):
                self.run_journal()
            kube.assert_not_called()

    def test_tampered_coordinator_never_calls_kubectl(self):
        self.coordinator.write_text('{}')
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaisesRegex(RuntimeError, 'pinned input changed'):
                self.run_journal()
            kube.assert_not_called()

    def test_locked_journal_or_different_intent_never_calls_kubectl(self):
        with Path(str(self.journal) + '.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(rollback, '_kubectl') as kube:
                with self.assertRaises(BlockingIOError):
                    self.run_journal()
                kube.assert_not_called()
        self.evidence['drain_snapshots']['client']['worker']['condition'] = 'other'
        self.coordinator_hash = write_json(self.coordinator, self.evidence)
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaisesRegex(RuntimeError, 'does not match coordinator intent'):
                self.run_journal()
            kube.assert_not_called()

    def test_missing_original_lock_is_not_recreated(self):
        lock = Path(str(self.journal) + '.lock')
        lock.unlink()
        with patch.object(rollback, '_kubectl') as kube:
            with self.assertRaises(FileNotFoundError):
                self.run_journal()
            kube.assert_not_called()
        self.assertFalse(lock.exists())
