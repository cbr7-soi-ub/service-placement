"""Worker exit transitions must not conceal failure or cause false alarms."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import campaign_health
import ramp_supervisor


class WorkerTransitionTest(unittest.TestCase):
    def test_child_exit_grace_accepts_completion_but_reports_stale_running_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / 'worker.json'
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.2)'])
            self.addCleanup(lambda: child.poll() is None and child.kill())
            state = {'condition': 'arm', 'role': 'controller', 'state': 'running',
                     'identity': ramp_supervisor.process_identity(os.getpid()),
                     'child_identity': ramp_supervisor.process_identity(child.pid)}
            state_path.write_text(json.dumps(state))
            args = argparse.Namespace(deadline=time.time() + 30, worker_state=state_path,
                                      condition='arm', role='controller', interval=1)
            monitor = campaign_health.Monitor(args)
            self.assertFalse(monitor.check_worker())
            child.wait(timeout=5)
            with patch.object(campaign_health.time, 'monotonic', side_effect=[10.0, 16.0]):
                self.assertFalse(monitor.check_worker())
                with self.assertRaisesRegex(RuntimeError, 'child died'):
                    monitor.check_worker()
            state.update(state='completed', returncode=0)
            state_path.write_text(json.dumps(state))
            self.assertTrue(monitor.check_worker())


class OwnershipDiffTest(unittest.TestCase):
    def test_object_signature_ignores_last_applied_configuration(self):
        obj1 = {'metadata': {'name': 'so1', 'uid': 'u1', 'annotations': {'a': 'b', 'kubectl.kubernetes.io/last-applied-configuration': '{"foo":1}'}}, 'spec': {'x': 1}}
        obj2 = {'metadata': {'name': 'so1', 'uid': 'u1', 'annotations': {'a': 'b', 'kubectl.kubernetes.io/last-applied-configuration': '{"foo":2}'}}, 'spec': {'x': 1}}
        self.assertEqual(campaign_health.object_signature(obj1), campaign_health.object_signature(obj2))

    def test_describe_ownership_diff_detects_all_changes(self):
        old = {
            'scaledobjects': [{'uid': 'so1', 'name': 'so-name', 'spec': {'triggers': []}, 'labels': {}, 'annotations': {}, 'ownerReferences': []}],
            'hpas': [{'uid': 'hpa1', 'name': 'hpa-name', 'spec': {'minReplicas': 1}, 'labels': {}, 'annotations': {}, 'ownerReferences': []}],
            'deployment_owners': [],
            'deployment_keda_labels': {},
            'deployment_keda_annotations': {}
        }
        new = {
            'scaledobjects': [{'uid': 'so1', 'name': 'so-name', 'spec': {'triggers': [{'type': 'cpu'}]}, 'labels': {}, 'annotations': {}, 'ownerReferences': []}],
            'hpas': [
                {'uid': 'hpa1', 'name': 'hpa-name', 'spec': {'minReplicas': 2}, 'labels': {}, 'annotations': {}, 'ownerReferences': []},
                {'uid': 'hpa2', 'name': 'foreign-hpa', 'spec': {}, 'labels': {}, 'annotations': {}, 'ownerReferences': []}
            ],
            'deployment_owners': [{'name': 'foreign-controller'}],
            'deployment_keda_labels': {'keda.sh/extra': 'true'},
            'deployment_keda_annotations': {}
        }
        diffs = campaign_health.describe_ownership_diff(old, new)
        self.assertTrue(any('so-name' in d and 'spec changed' in d for d in diffs))
        self.assertTrue(any('hpa-name' in d and 'spec changed' in d for d in diffs))
        self.assertTrue(any('foreign-hpa' in d and 'unexpected HPA added' in d for d in diffs))
        self.assertTrue(any('foreign-controller' in d and 'Deployment ownerReferences changed' in d for d in diffs))
        self.assertTrue(any('Deployment KEDA labels changed' in d for d in diffs))

if __name__ == '__main__':
    unittest.main()
