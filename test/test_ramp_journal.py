"""Offline tests for pinned journal initialization; no Kubernetes mutation."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import ramp_journal


class JournalBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = self.root / 'snapshot.json'
        self.spec = {'replicas': 1}
        self.snapshot.write_text(json.dumps({'kind': 'Deployment', 'metadata': {
            'namespace': 'services', 'name': 'vllm-edge-inference', 'uid': 'uid'}, 'spec': self.spec}))
        self.capture = self.root / 'capture.json'
        self.capture.write_text(json.dumps({'context': 'test-context', 'uid': 'uid',
            'snapshot_sha256': hashlib.sha256(self.snapshot.read_bytes()).hexdigest(),
            'snapshot_path': str(self.snapshot), 'pre_run_spec': self.spec}))
        self.digest = hashlib.sha256(self.capture.read_bytes()).hexdigest()
        self.journal = self.root / 'journal.json'
        self.apps = Mock()

    def test_initializes_against_exact_capture(self):
        with patch.object(ramp_journal, 'initialize_deployment', return_value={
                'uid': 'uid', 'initial_spec': self.spec}) as initialize:
            result = ramp_journal.initialize(self.capture, self.digest, self.journal, self.apps)
        initialize.assert_called_once_with(self.apps, str(self.journal), 'services', 'vllm-edge-inference')
        self.assertEqual(result['context'], 'test-context')
        self.assertEqual(result['capture_sha256'], self.digest)

    def test_bad_capture_or_snapshot_never_initializes(self):
        with patch.object(ramp_journal, 'initialize_deployment') as initialize:
            with self.assertRaisesRegex(RuntimeError, 'digest'):
                ramp_journal.initialize(self.capture, '0' * 64, self.journal, self.apps)
            self.snapshot.write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'snapshot changed'):
                ramp_journal.initialize(self.capture, self.digest, self.journal, self.apps)
            initialize.assert_not_called()

    def test_changed_live_deployment_refuses_launch(self):
        with patch.object(ramp_journal, 'initialize_deployment', return_value={
                'uid': 'other', 'initial_spec': self.spec}):
            with self.assertRaisesRegex(RuntimeError, 'does not match'):
                ramp_journal.initialize(self.capture, self.digest, self.journal, self.apps)


if __name__ == '__main__':
    unittest.main()
