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


if __name__ == '__main__':
    unittest.main()
