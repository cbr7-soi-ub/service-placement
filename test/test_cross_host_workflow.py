"""Nonproduction exercise of the detached coordinator's restoration path."""
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import ramp_cross_host
import ramp_rollback


class WorkflowExercise(unittest.TestCase):
    def test_verified_drain_restores_only_owned_fixture_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before, owned = {'replicas': 1}, {'replicas': 2}
            snapshot = root / 'snapshot.json'
            snapshot.write_text(json.dumps({'kind': 'Deployment', 'metadata': {
                'name': 'vllm-edge-inference', 'namespace': 'services'}, 'spec': before}))
            capture = root / 'capture.json'
            capture.write_text(json.dumps({'context': 'fixture', 'uid': 'fixture-uid',
                'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                'pre_run_spec': before}))
            journal = root / 'journal.json'
            journal.write_text(json.dumps({'version': 1, 'state': 'committed',
                'namespace': 'services', 'name': 'vllm-edge-inference', 'uid': 'fixture-uid',
                'resource_version': '2', 'initial_resource_version': '1',
                'initial_spec': before, 'spec': owned}))
            Path(str(journal) + '.lock').touch()
            deadline = time.time() + 20
            hosts = [{'host': role, 'role': role, 'run': '/fixture', 'script': '/fixture/script'}
                     for role in ('client', 'controller')]
            plan = {'condition': 'fixture', 'deadline': deadline, 'drain_grace_seconds': 1,
                    'hosts': hosts, 'rollback': {'capture': str(capture),
                    'capture_sha256': hashlib.sha256(capture.read_bytes()).hexdigest(),
                    'journal': str(journal), 'deadline': deadline + 10}}
            (root / 'intent.json').write_text(json.dumps(plan))
            current = {'metadata': {'uid': 'fixture-uid', 'resourceVersion': '2'}, 'spec': owned}
            calls = []

            def remote(host, action, condition, limit, timeout):
                self.assertEqual(action, 'owned-status')
                identity = {'condition': condition, 'role': host['role'], 'deadline': limit}
                return {'worker': identity, 'monitor': {**identity, 'state': 'completed',
                        'drain': {'state': 'verified'}}, 'worker_alive': False,
                        'child_alive': False, 'monitor_alive': False}

            def kubectl(context, args, timeout):
                self.assertEqual(context, 'fixture')
                calls.append(args)
                if args[0] == 'get':
                    return json.dumps(current)
                if args[0] == 'patch':
                    patch = json.loads(args[-1])
                    self.assertEqual(patch[-1]['value'], before)
                    current['spec'] = before
                return ''

            with mock.patch.object(ramp_cross_host, 'remote', side_effect=remote), \
                 mock.patch.object(ramp_rollback, 'SNAPSHOT', snapshot), \
                 mock.patch.object(ramp_rollback, '_kubectl', side_effect=kubectl):
                self.assertEqual(ramp_cross_host.supervise(root), 0)
            self.assertEqual(json.loads((root / 'workflow.json').read_text())['rollback'], 'verified')
            self.assertEqual(current['spec'], before)
            self.assertEqual([call[0] for call in calls], ['get', 'patch', 'rollout', 'get'])
            self.assertTrue(all('open5gs' not in ' '.join(call).lower() for call in calls))

    def test_unverified_drain_never_attempts_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deadline = time.time() - 1
            plan = {'condition': 'fixture', 'deadline': deadline, 'drain_grace_seconds': 0.01,
                    'hosts': [{'host': role, 'role': role, 'run': '/fixture', 'script': '/fixture/script'}
                              for role in ('client', 'controller')],
                    'rollback': {'capture': str(root / 'capture'), 'capture_sha256': '0' * 64,
                                 'journal': str(root / 'journal'), 'deadline': time.time() + 5}}
            (root / 'intent.json').write_text(json.dumps(plan))
            with mock.patch.object(ramp_cross_host, 'remote', side_effect=RuntimeError('offline')), \
                 mock.patch.object(ramp_rollback, '_kubectl') as kubectl:
                self.assertEqual(ramp_cross_host.supervise(root), 1)
                kubectl.assert_not_called()
            self.assertEqual(json.loads((root / 'workflow.json').read_text())['rollback'], 'failed')


if __name__ == '__main__':
    unittest.main()
