"""Offline tests for serving capture and guarded restart preparation."""
import copy
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import campaign_prepare as prepare


class CampaignPrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.snapshot = self.root / 'snapshot.json'
        self.capture_path = self.root / 'capture.json'
        self.journal = self.root / 'journal.json'
        self.spec = {'replicas': 1, 'template': {'metadata': {'annotations': {}},
                                                'spec': {'containers': [{'name': 'vllm-serve'}]}}}
        self.captured = {'context': 'core', 'uid': 'deployment-uid',
                         'pre_run_spec': self.spec, 'snapshot_path': str(self.snapshot)}
        self.snapshot.write_text(json.dumps({'kind': 'Deployment', 'metadata': {
            'name': prepare.NAME, 'namespace': prepare.NAMESPACE, 'uid': 'deployment-uid'},
            'spec': self.spec}))
        self.captured['snapshot_sha256'] = hashlib.sha256(self.snapshot.read_bytes()).hexdigest()
        self.write_capture()
        self.record = {'uid': 'deployment-uid', 'initial_spec': copy.deepcopy(self.spec),
                       'spec': copy.deepcopy(self.spec)}

    def write_capture(self):
        self.capture_path.write_text(json.dumps(self.captured))
        self.digest = hashlib.sha256(self.capture_path.read_bytes()).hexdigest()

    @contextmanager
    def mocks(self, patch_result=None):
        @contextmanager
        def locked(*args, **kwargs):
            yield self.journal
        apps = Mock()
        with patch.object(prepare.deployment_journal, '_locked_journal', locked), \
             patch.object(prepare.deployment_journal, '_read_record', return_value=self.record), \
             patch.object(prepare, '_apps', return_value=apps) as get_apps, \
             patch.object(prepare, '_remaining', return_value=30), \
             patch.object(prepare.deployment_journal, 'patch_deployment', side_effect=patch_result) as mutation, \
             patch.object(prepare.deployment_journal, '_deployment', side_effect=lambda obj, *_: obj), \
             patch.object(prepare.time, 'time_ns', return_value=1_700_000_000_000_000_001):
            yield apps, get_apps, mutation

    def test_capture_writes_digest_bound_record_and_initializes_journal(self):
        self.capture_path.unlink()
        apps = Mock()
        with patch.object(prepare.ramp_supervisor, 'capture_deployment', return_value=self.captured) as capture, \
             patch.object(prepare.ramp_journal, 'initialize', return_value={'uid': 'deployment-uid'}) as initialize, \
             patch.object(prepare, '_apps', return_value=apps), \
             patch.object(prepare, '_remaining', return_value=30):
            result = prepare.capture('core', self.snapshot, self.capture_path, self.journal, 100)
        digest = hashlib.sha256(self.capture_path.read_bytes()).hexdigest()
        capture.assert_called_once_with('core', 30, self.snapshot)
        initialize.assert_called_once_with(self.capture_path, digest, self.journal, apps=apps)
        self.assertEqual(json.loads(self.capture_path.read_bytes()), self.captured)
        self.assertEqual(result['snapshot_sha256'], self.captured['snapshot_sha256'])

    def test_gated_restart_records_pending_before_patch_and_does_not_wait_for_rollout(self):
        intent = Path(str(self.journal) + '.serving-restart-intent')
        def mutate(apps, journal, namespace, name, body):
            pending = json.loads(intent.read_text())
            self.assertEqual(pending['state'], 'pending')
            self.assertEqual(pending['request'], body)
            self.assertEqual(pending['before_spec'], self.spec)
            return ('deployment-uid', 'rv', pending['expected_spec'])
        with self.mocks(mutate) as (apps, get_apps, mutation):
            result = prepare.restart('core', self.capture_path, self.digest, self.journal, True, 100)
        self.assertEqual(result['state'], 'restart_submitted')
        self.assertTrue(result['readiness_gate'])
        mutation.assert_called_once()
        get_apps.assert_called_once_with('core', 100, ('deployment-uid', self.spec))
        apps.read_namespaced_deployment.assert_not_called()
        requested = mutation.call_args.args[4]['spec']['template']
        self.assertEqual(requested['spec']['readinessGates'], [{'conditionType': prepare.GATE}])
        self.assertIn(prepare.ANNOTATION, requested['metadata']['annotations'])
        self.assertEqual(json.loads(Path(str(self.journal) + '.serving-restart-result').read_text()), result)

    def test_ungated_restart_waits_for_owned_rollout(self):
        intent = Path(str(self.journal) + '.serving-restart-intent')
        def mutate(apps, journal, namespace, name, body):
            expected = json.loads(intent.read_text())['expected_spec']
            deployment = {'metadata': {'uid': 'deployment-uid', 'generation': 2},
                          'spec': expected,
                          'status': {'observedGeneration': 2, 'replicas': 1,
                                     'updatedReplicas': 1, 'readyReplicas': 1,
                                     'availableReplicas': 1}}
            apps.read_namespaced_deployment.return_value.data = json.dumps(deployment)
            return ('deployment-uid', 'rv', expected)
        with self.mocks(mutate) as (apps, get_apps, mutation):
            result = prepare.restart('core', self.capture_path, self.digest, self.journal, False, 100)
        self.assertEqual(result['state'], 'restarted')
        self.assertEqual(get_apps.call_count, 2)
        apps.read_namespaced_deployment.assert_called_once()
        self.assertNotIn('spec', mutation.call_args.args[4]['spec']['template'])

    def test_capture_or_journal_mismatch_rejected_before_mutation(self):
        cases = ('digest', 'context', 'snapshot', 'uid', 'spec')
        for case in cases:
            with self.subTest(case=case):
                original_capture = copy.deepcopy(self.captured)
                original_record = copy.deepcopy(self.record)
                digest = self.digest
                if case == 'digest':
                    digest = '0' * 64
                elif case == 'context':
                    self.captured['context'] = 'other'; self.write_capture(); digest = self.digest
                elif case == 'snapshot':
                    self.captured['snapshot_sha256'] = '0' * 64; self.write_capture(); digest = self.digest
                elif case == 'uid':
                    self.record['uid'] = 'replacement'
                else:
                    self.record['spec']['replicas'] = 2
                with self.mocks() as (_, _, mutation):
                    with self.assertRaises(RuntimeError):
                        prepare.restart('core', self.capture_path, digest, self.journal, True, 100)
                    mutation.assert_not_called()
                self.captured, self.record = original_capture, original_record
                self.write_capture()

    def test_existing_pending_intent_prevents_second_patch(self):
        intent = Path(str(self.journal) + '.serving-restart-intent')
        intent.write_text('{"state":"pending"}')
        with self.mocks() as (_, _, mutation):
            with self.assertRaises(FileExistsError):
                prepare.restart('core', self.capture_path, self.digest, self.journal, True, 100)
            mutation.assert_not_called()
        self.assertEqual(json.loads(intent.read_text()), {'state': 'pending'})

    def test_ungated_restart_rejects_existing_gate(self):
        gates = [{'conditionType': prepare.GATE}]
        self.spec['template']['spec']['readinessGates'] = gates
        self.captured['pre_run_spec'] = self.spec
        self.snapshot.write_text(json.dumps({'kind': 'Deployment', 'metadata': {
            'name': prepare.NAME, 'namespace': prepare.NAMESPACE, 'uid': 'deployment-uid'}, 'spec': self.spec}))
        self.captured['snapshot_sha256'] = hashlib.sha256(self.snapshot.read_bytes()).hexdigest()
        self.write_capture()
        self.record['initial_spec'] = copy.deepcopy(self.spec)
        self.record['spec'] = copy.deepcopy(self.spec)
        with self.mocks() as (_, _, mutation):
            with self.assertRaisesRegex(RuntimeError, 'existing tc readiness gate'):
                prepare.restart('core', self.capture_path, self.digest, self.journal, False, 100)
            mutation.assert_not_called()


if __name__ == '__main__':
    unittest.main()
