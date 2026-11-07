"""Offline tests for identity-bound cross-host coordination."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('ramp_cross_host', SCRIPTS / 'ramp_cross_host.py')
cross = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cross)


def plan():
    return {'condition': 'attempt', 'deadline': time.time() + 60, 'drain_grace_seconds': 20,
            'hosts': [{'host': 'nuc', 'role': 'client', 'run': '/run', 'script': '/repo/ramp.py'},
                      {'host': 'core', 'role': 'controller', 'run': '/run', 'script': '/repo/ramp.py'}]}


def snapshot(state, *, alive=False, drain='verified'):
    return {'monitor': {'state': state, 'drain': {'state': drain}},
            'monitor_alive': alive, 'worker_alive': alive, 'child_alive': alive}


class CrossHostTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.intent = plan()
        (self.directory / 'intent.json').write_text(json.dumps(self.intent))

    def run_coordinator(self, remote):
        with patch.object(cross, 'remote', side_effect=remote), patch.object(cross.time, 'sleep'), \
                patch.object(cross.signal, 'signal'):
            return cross.supervise(self.directory)

    def test_client_completion_stops_only_controller_and_requires_both_drains(self):
        stops = []
        counts = {'client': 0, 'controller': 0}

        def remote(host, action, condition, deadline, timeout):
            role = host['role']
            if action == 'stop-owned':
                stops.append(role)
                return {'stop_requested': True}
            counts[role] += 1
            if role == 'client' or counts[role] > 1:
                return snapshot('completed')
            return snapshot('running', alive=True)

        self.assertEqual(self.run_coordinator(remote), 0)
        self.assertEqual(stops, ['controller'])
        state = json.loads((self.directory / 'coordinator.json').read_text())
        self.assertEqual(state['state'], 'completed')
        self.assertEqual(state['terminal_reason'], 'workers_drained')
        self.assertTrue(state['drain_verified'])
        self.assertTrue(cross.drained(state['drain_snapshots']))

    def test_failed_monitor_stops_both_and_never_retries_uncertain_stop(self):
        stops = []
        counts = {'client': 0, 'controller': 0}

        def remote(host, action, condition, deadline, timeout):
            role = host['role']
            if action == 'stop-owned':
                stops.append(role)
                if role == 'client':
                    raise TimeoutError('unknown outcome')
                return {'stop_requested': True}
            counts[role] += 1
            if role == 'client':
                return snapshot('running', alive=True) if counts[role] == 1 else snapshot('failed')
            return snapshot('failed')

        self.assertEqual(self.run_coordinator(remote), 1)
        self.assertEqual(stops, ['client', 'controller'])
        state = json.loads((self.directory / 'coordinator.json').read_text())
        self.assertEqual(state['state'], 'failed')
        self.assertIn('unknown outcome', state['hosts']['client']['stop_error'])
        self.assertTrue(state['drain_verified'])

    def test_missing_liveness_or_cleanup_is_not_drained(self):
        good = snapshot('completed')
        self.assertTrue(cross.drained({'client': good, 'controller': good}))
        missing = dict(good)
        del missing['child_alive']
        self.assertFalse(cross.drained({'client': missing, 'controller': good}))
        self.assertFalse(cross.drained({'client': snapshot('completed', drain='unverified'), 'controller': good}))

    def test_ssh_arguments_quote_remote_paths_and_reject_unsafe_destination(self):
        host = dict(self.intent['hosts'][0], script='/repo/file with space.py')
        with patch.object(cross.subprocess, 'run') as run:
            run.return_value.returncode = 0
            run.return_value.stdout = '{}'
            cross.remote(host, 'owned-status', 'attempt', self.intent['deadline'], 1)
            command = run.call_args.args[0]
            self.assertIn("'/repo/file with space.py'", command[-1])
        self.intent['hosts'][0]['host'] = '-oProxyCommand=bad'
        with self.assertRaises(ValueError):
            cross.validate(self.intent)


if __name__ == '__main__':
    unittest.main()
