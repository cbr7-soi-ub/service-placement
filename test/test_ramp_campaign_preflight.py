"""Offline checks for the detached read-only campaign prerequisite assessment."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import ramp_campaign_preflight as preflight


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = {'context': 'explicit', 'deadline': time.time() + 60, 'max_clock_bound_ms': 100}
        self.raw = json.dumps(self.plan).encode()
        (self.root / 'intent.json').write_bytes(self.raw)
        self.digest = hashlib.sha256(self.raw).hexdigest()

    def test_network_failure_is_diagnostic_and_captures_deployment(self):
        with patch.object(preflight.subprocess, 'run') as run, \
             patch.object(preflight.supervisor, 'capture_deployment', return_value={'uid': 'one'}) as capture:
            run.return_value.returncode = 1
            self.assertEqual(preflight.assess(self.root, self.digest), 1)
        state = json.loads((self.root / 'assessment.json').read_text())
        self.assertEqual(state['state'], 'blocked')
        self.assertEqual(state['network_diagnostic']['returncode'], 1)
        self.assertFalse(any('network' in reason for reason in state['blockers']))
        self.assertTrue(any('ownership journal' in reason for reason in state['blockers']))
        capture.assert_called_once()
        self.assertTrue((self.root / 'deployment-capture.json').exists())
        with self.assertRaises(FileExistsError):
            preflight.assess(self.root, self.digest)

    def test_even_passing_network_cannot_authorize_campaign_without_ownership(self):
        (self.root / 'network.json').write_text(json.dumps({'ready': True, 'blockers': []}))
        with patch.object(preflight.subprocess, 'run') as run, \
             patch.object(preflight.supervisor, 'capture_deployment', return_value={}):
            run.return_value.returncode = 0
            self.assertEqual(preflight.assess(self.root, self.digest), 1)
        self.assertEqual(json.loads((self.root / 'assessment.json').read_text())['state'], 'blocked')

    def test_tampered_intent_and_optional_diagnostic_error(self):
        with self.assertRaises(RuntimeError):
            preflight.assess(self.root, '0' * 64)
        self.assertFalse((self.root / 'assessment.json').exists())
        with patch.object(preflight.subprocess, 'run', side_effect=TimeoutError('gate timeout')), \
             patch.object(preflight.supervisor, 'capture_deployment', return_value={}) as capture:
            self.assertEqual(preflight.assess(self.root, self.digest), 1)
        capture.assert_called_once()
        state = json.loads((self.root / 'assessment.json').read_text())
        self.assertIn('gate timeout', state['network_diagnostic']['error'])
        self.assertFalse(any('gate timeout' in reason for reason in state['blockers']))

    def test_no_network_diagnostic_is_required(self):
        plan = {'context': 'explicit', 'deadline': time.time() + 60}
        raw = json.dumps(plan).encode()
        (self.root / 'intent.json').write_bytes(raw)
        with patch.object(preflight.subprocess, 'run') as run, \
             patch.object(preflight.supervisor, 'capture_deployment', return_value={}):
            self.assertEqual(preflight.assess(self.root, hashlib.sha256(raw).hexdigest()), 1)
        run.assert_not_called()
        state = json.loads((self.root / 'assessment.json').read_text())
        self.assertTrue(any('ownership journal' in reason for reason in state['blockers']))

    def test_launch_reserves_directory_before_detaching_and_will_not_repeat(self):
        directory = self.root / 'new'
        with patch.object(preflight.subprocess, 'Popen') as spawn, \
             patch.object(preflight.supervisor, 'process_identity', return_value={'pid': 42}):
            spawn.return_value.pid = 42
            preflight.launch(directory, self.plan)
            self.assertTrue((directory / 'intent.json').exists())
            with self.assertRaises(FileExistsError):
                preflight.launch(directory, self.plan)
            spawn.assert_called_once()

    def test_invalid_deadline_and_clock_bounds_rejected_before_reservation(self):
        for change in ({'deadline': float('inf')}, {'deadline': time.time() - 1},
                       {'max_clock_bound_ms': 0}, {'context': ''}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                preflight.launch(self.root / 'invalid', dict(self.plan, **change))
        self.assertFalse((self.root / 'invalid').exists())


if __name__ == '__main__':
    unittest.main()
