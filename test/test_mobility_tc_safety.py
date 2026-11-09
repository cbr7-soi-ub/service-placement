"""Fail-closed traffic-shaping cleanup and pod identity checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import mobility_tc


class MobilityTcSafetyTest(unittest.TestCase):
    def test_cleanup_failure_preserves_journal_and_reports_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / 'tc.json'
            target = {'namespace': 'open5gs', 'pod': 'upf-1', 'container': 'upf',
                      'node': 'gnb-2', 'uid': 'uid-1', 'owned': True}
            journal.write_text(json.dumps({'upfs': [target], 'serving': []}))
            with patch.object(sys, 'argv', ['mobility_tc.py', 'remove', '--journal', str(journal)]), \
                 patch.object(mobility_tc, 'remove_shaping', side_effect=RuntimeError('exec failed')):
                with self.assertRaisesRegex(RuntimeError, 'cleanup unverified'):
                    mobility_tc.main()
            self.assertTrue(journal.exists())
            self.assertEqual(json.loads(journal.read_text())['upfs'][0]['uid'], 'uid-1')

    def test_preexisting_qdisc_is_not_replaced(self):
        target = {'pod': 'upf-1'}
        with patch.object(mobility_tc, 'tc', return_value='[{"kind":"prio","handle":"7a10:"}]') as tc:
            with self.assertRaisesRegex(RuntimeError, 'Refusing to replace existing qdisc'):
                mobility_tc.apply_shaping(target, [])
            self.assertEqual(tc.call_count, 1)

    def test_replaced_pod_is_not_modified(self):
        target = {'namespace': 'open5gs', 'pod': 'upf-1', 'container': 'upf', 'uid': 'old'}
        with patch.object(mobility_tc, 'kub', return_value='{"metadata":{"uid":"new"}}') as kub:
            with self.assertRaisesRegex(RuntimeError, 'Pod identity changed'):
                mobility_tc.remove_shaping(target)
            self.assertEqual(kub.call_count, 1)


if __name__ == '__main__':
    unittest.main()
