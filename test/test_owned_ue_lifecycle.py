import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import owned_ue_lifecycle as lifecycle
from owned_ue_lifecycle import OwnedUELifecycle, recover_owned_ues


class OwnedLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'owned'
        self.uid = patch('owned_ue_lifecycle.os.geteuid', return_value=0)
        self.uid.start()
        self.ue = OwnedUELifecycle(self.root)

    def tearDown(self):
        self.ue.close()
        self.uid.stop()
        self.tmp.cleanup()

    def test_existing_process_blocks_without_mutating_network(self):
        with patch.object(self.ue, '_other_ues', return_value=True), \
             patch.object(self.ue, '_run') as run, \
             patch('owned_ue_lifecycle.subprocess.Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, 'existing nr-ue'):
                self.ue.switch(2, '50:50')
            run.assert_not_called()
            popen.assert_not_called()

    def test_existing_subscriber_address_blocks_launch(self):
        links = [{'ifname': 'someone-else', 'addr_info': [{'local': '10.63.1.101'}]}]
        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_ip', return_value=json.dumps(links)), \
             patch('owned_ue_lifecycle.subprocess.Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, 'already present'):
                self.ue.switch(2, '50:50')
            popen.assert_not_called()

    def test_only_owned_routes_and_processes_are_removed(self):
        preexisting = [{'ifname': 'uesimtun9', 'addr_info': [{'local': '192.0.2.4'}]}]
        ready = preexisting + [
            {'ifname': 'uesimtun0', 'addr_info': [{'local': '10.63.1.101'}]},
            {'ifname': 'uesimtun1', 'addr_info': [{'local': '10.64.1.102'}]},
        ]
        procs = [MagicMock(pid=101), MagicMock(pid=102)]
        for proc in procs:
            proc.poll.return_value = None
        first = preexisting + [{'ifname': 'uesimtun0', 'addr_info': [{'local': '10.63.1.101'}]}]
        rules = [
            {'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'},
            {'priority': 32764, 'src': '10.64.1.102', 'table': 'rt_uesimtun1'},
        ]
        custom_rules = [
            {'priority': 1000, 'src': '10.63.1.101', 'table': 20001},
            {'priority': 1000, 'src': '10.64.1.102', 'table': 20002},
        ]
        custom_routes = [
            {'dst': 'default', 'dev': 'uesimtun0', 'table': 20001},
            {'dst': 'default', 'dev': 'uesimtun1', 'table': 20002},
        ]
        ip_data = [preexisting, first, ready, [{'table': 20000}], [],
                   custom_rules, custom_routes, [], [], rules, rules, [], []]
        ip_calls = [0]
        first_tun_ready = [False]
        launch_count = [0]

        def read_ip(*args, **kwargs):
            result = ip_data[ip_calls[0]]
            if ip_calls[0] == 1:
                first_tun_ready[0] = True
            ip_calls[0] += 1
            return json.dumps(result)

        def launch(*args, **kwargs):
            if launch_count[0]:
                self.assertTrue(first_tun_ready[0])
            proc = procs[launch_count[0]]
            launch_count[0] += 1
            return proc

        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_binary', return_value='/fake/nr-ue'), \
             patch.object(self.ue, '_identity', return_value=(123, 'boot-id')), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=read_ip), \
             patch.object(OwnedUELifecycle, '_run') as run, \
             patch('owned_ue_lifecycle.subprocess.Popen', side_effect=launch), \
             patch('owned_ue_lifecycle.time.sleep'):
            g2, g3 = self.ue.switch_counts(2, 1, 1)
            self.assertEqual(g2, [{'iface': 'uesimtun0', 'ip': '10.63.1.101'}])
            self.assertEqual(g3, [{'iface': 'uesimtun1', 'ip': '10.64.1.102'}])
            self.ue.stop()
            commands = [call.args for call in run.call_args_list]
            self.assertIn(('route', 'add', 'default', 'dev', 'uesimtun0', 'table', '20001'), commands)
            self.assertIn(('rule', 'del', 'from', '10.64.1.102/32', 'table', '20002', 'priority', '1000'), commands)
            self.assertIn(('rule', 'del', 'from', '10.63.1.101/32', 'table', 'rt_uesimtun0', 'priority', '32765'), commands)
            self.assertIn(('rule', 'del', 'from', '10.64.1.102/32', 'table', 'rt_uesimtun1', 'priority', '32764'), commands)
            self.assertFalse(any('flush' in c or 'uesimtun9' in c for c in commands))
            for proc in procs:
                proc.terminate.assert_called_once()
                proc.wait.assert_called_once()

    def test_linkdown_flag_in_owned_route_is_cleaned_without_ambiguous_error(self):
        links = [{'ifname': 'uesimtun0', 'addr_info': [{'local': '10.63.1.101'}]}]
        proc = MagicMock(pid=101)
        proc.poll.return_value = None
        custom_rules = [{'priority': 1000, 'src': '10.63.1.101', 'table': 20001}]
        custom_routes = [{'dst': 'default', 'dev': 'uesimtun0', 'table': 20001, 'flags': ['linkdown']}]
        rules = [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}]
        ip_data = [[], links, [{'table': 20000}], [], custom_rules, custom_routes, [], [], rules, rules, [], []]
        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_binary', return_value='/fake/nr-ue'), \
             patch.object(self.ue, '_identity', return_value=(123, 'boot-id')), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, ip_data)), \
             patch.object(OwnedUELifecycle, '_run') as run, \
             patch('owned_ue_lifecycle.subprocess.Popen', return_value=proc), \
             patch('owned_ue_lifecycle.time.sleep'):
            self.ue.switch_counts(1, 1, 0)
            self.ue.stop()
            commands = [call.args for call in run.call_args_list]
            self.assertIn(('route', 'del', 'default', 'dev', 'uesimtun0', 'table', '20001'), commands)

    def test_route_failure_cleans_only_successful_mutations(self):
        links = [{'ifname': 'uesimtun0', 'addr_info': [{'local': '10.63.1.101'}]}]
        proc = MagicMock(pid=101)
        proc.poll.return_value = None
        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_binary', return_value='/fake/nr-ue'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 [], links, [], [],
                 [], [{'dst': 'default', 'dev': 'uesimtun0', 'table': 20000}],
                 [], [],
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [], []])), \
             patch.object(OwnedUELifecycle, '_run', side_effect=[
                 None, RuntimeError('rule failure'), None, None]) as run, \
             patch('owned_ue_lifecycle.subprocess.Popen', return_value=proc), \
             patch.object(self.ue, '_identity', return_value=(123, 'boot-id')), \
             patch('owned_ue_lifecycle.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'rule failure'):
                self.ue.switch(1, '100:0')
            commands = [call.args for call in run.call_args_list]
            self.assertEqual(commands[-2], ('route', 'del', 'default', 'dev', 'uesimtun0', 'table', '20000'))
            self.assertEqual(commands[-1], ('rule', 'del', 'from', '10.63.1.101/32',
                                             'table', 'rt_uesimtun0', 'priority', '32765'))
            proc.terminate.assert_called_once()

    def test_stop_skips_absent_routes_after_interruption(self):
        self.ue.routes = [
            ('10.63.1.101', 'uesimtun0', 20000, True),
            ('10.64.1.102', 'uesimtun1', 20001, True),
        ]
        self.ue.owned_ips = ['10.63.1.101', '10.64.1.102']
        rules = [
            {'priority': 1000, 'src': '10.63.1.101', 'table': 20000},
            {'priority': 1000, 'src': '10.64.1.102', 'table': 20001},
        ]
        with patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                rules, [], [], [], [], []])), \
             patch.object(OwnedUELifecycle, '_run') as run:
            self.ue.stop()
        self.assertEqual([call.args for call in run.call_args_list], [
            ('rule', 'del', 'from', '10.64.1.102/32', 'table', '20001', 'priority', '1000'),
            ('rule', 'del', 'from', '10.63.1.101/32', 'table', '20000', 'priority', '1000'),
        ])
        stopped = json.loads((self.root / 'lifecycle.jsonl').read_text().splitlines()[-1])
        self.assertEqual(stopped['errors'], [])

    def test_stop_fails_if_owned_table_remains_after_delete(self):
        self.ue.routes = [('10.63.1.101', 'uesimtun0', 20000, False)]
        route = {'dst': 'default', 'dev': 'uesimtun0', 'table': 20000}
        with patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                [], [route], [], [route]])), \
             patch.object(OwnedUELifecycle, '_run'):
            with self.assertRaisesRegex(RuntimeError, 'owned UE table remains'):
                self.ue.stop()
        stopped = json.loads((self.root / 'lifecycle.jsonl').read_text().splitlines()[-1])
        self.assertTrue(stopped['errors'])

    def test_stop_does_not_ignore_delete_errors_even_if_table_becomes_empty(self):
        self.ue.routes = [('10.63.1.101', 'uesimtun0', 20000, False)]
        route = {'dst': 'default', 'dev': 'uesimtun0', 'table': 20000}
        error = subprocess.CalledProcessError(1, ['ip', 'route', 'del'], stderr='permission denied')
        with patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                [], [route], [], []])), \
             patch.object(OwnedUELifecycle, '_run', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'returned non-zero exit status'):
                self.ue.stop()
        stopped = json.loads((self.root / 'lifecycle.jsonl').read_text().splitlines()[-1])
        self.assertIn('permission denied', stopped['errors'][0])

    def test_registration_timeout_removes_owned_ueransim_rule(self):
        proc = MagicMock(pid=101)
        proc.poll.return_value = None
        rule = {'priority': 32765, 'src': '10.63.1.101',
                'table': 'rt_uesimtun0'}
        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_binary', return_value='/fake/nr-ue'), \
             patch.object(self.ue, '_identity', return_value=(123, 'boot-id')), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 [], [], [rule], [rule], [], []])), \
             patch.object(OwnedUELifecycle, '_run') as run, \
             patch('owned_ue_lifecycle.subprocess.Popen', return_value=proc), \
             patch('owned_ue_lifecycle.time.monotonic', side_effect=[0, 38]), \
             patch('owned_ue_lifecycle.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'registration timed out'):
                self.ue.switch(1, '100:0')
        commands = [call.args for call in run.call_args_list]
        self.assertIn(('rule', 'del', 'from', '10.63.1.101/32',
                       'table', 'rt_uesimtun0', 'priority', '32765'), commands)
        proc.terminate.assert_called_once()

    def test_launch_is_released_only_after_identity_is_journaled(self):
        links = [{'ifname': 'uesimtun0', 'addr_info': [{'local': '10.63.1.101'}]}]
        proc = MagicMock(pid=101)
        proc.poll.return_value = None

        def release(data):
            records = [json.loads(line) for line in (self.root / 'lifecycle.jsonl').read_text().splitlines()]
            self.assertEqual(data, b'1')
            self.assertEqual(records[-1]['event'], 'process_started')
            self.assertEqual(records[-1]['ip'], '10.63.1.101')

        proc.stdin.write.side_effect = release
        with patch.object(self.ue, '_other_ues', return_value=False), \
             patch.object(self.ue, '_binary', return_value='/fake/nr-ue'), \
             patch.object(self.ue, '_identity', return_value=(123, 'boot-id')), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 [], links, [], [],
                 [{'priority': 1000, 'src': '10.63.1.101', 'table': 20000}],
                 [{'dst': 'default', 'dev': 'uesimtun0', 'table': 20000}],
                 [], [],
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [], []])), \
             patch.object(OwnedUELifecycle, '_run'), \
             patch('owned_ue_lifecycle.subprocess.Popen', return_value=proc) as popen, \
             patch('owned_ue_lifecycle.time.sleep'):
            self.ue.switch(1, '100:0')
            self.assertIn('--exec-owned-ue', popen.call_args.args[0])
            self.assertEqual(popen.call_args.kwargs['stdin'], subprocess.PIPE)
            proc.stdin.write.assert_called_once_with(b'1')
            proc.stdin.close.assert_called_once()
            self.ue.stop()

    def test_launcher_does_not_exec_on_parent_pipe_eof(self):
        marker = Path(self.tmp.name) / 'executed'
        binary = Path(self.tmp.name) / 'nr-ue'
        binary.write_text(f'#!/bin/sh\nprintf executed > "{marker}"\n')
        binary.chmod(0o700)
        result = subprocess.run([sys.executable, lifecycle.__file__, '--exec-owned-ue',
                                 str(binary), 'unused'], input=b'', capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(marker.exists())
        result = subprocess.run([sys.executable, lifecycle.__file__, '--exec-owned-ue',
                                 str(binary), 'unused'], input=b'1', capture_output=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(marker.read_text(), 'executed')


class OwnedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.journal = self.out / 'owned_ues_test' / 'lifecycle.jsonl'
        self.journal.parent.mkdir()
        self.records = [
            {'event': 'created', 'launch_protocol': 'journal-before-exec-v1'},
            {'event': 'process_started', 'pid': 123, 'start_ticks': 456,
             'boot_id': 'boot', 'ip': '10.63.1.101'},
            {'event': 'route_intent', 'ip': '10.63.1.101',
             'iface': 'uesimtun0', 'table': 20000},
        ]
        self.uid = patch('owned_ue_lifecycle.os.geteuid', return_value=0)
        self.uid.start()

    def tearDown(self):
        self.uid.stop()
        self.tmp.cleanup()

    def write_journal(self):
        self.journal.write_text(''.join(json.dumps(r) + '\n' for r in self.records))

    def test_recovers_partial_route_intent_and_records_success(self):
        self.write_journal()
        rules = [{'priority': 1000, 'src': '10.63.1.101', 'table': 20000}]
        routes = [{'dst': 'default', 'dev': 'uesimtun0', 'table': 20000,
                   'protocol': 'boot', 'scope': 'link'}]
        with patch.object(lifecycle, '_stop_recovered_process') as stop, \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 rules, routes,
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [{'priority': 32765, 'src': '10.63.1.101', 'table': 'rt_uesimtun0'}],
                 [], [], [], [], []])), \
             patch.object(OwnedUELifecycle, '_run') as run:
            recover_owned_ues(self.out)
        self.assertEqual(stop.call_args.args[:3], (123, 456, 'boot'))
        self.assertEqual([c.args for c in run.call_args_list], [
            ('rule', 'del', 'from', '10.63.1.101/32', 'table', '20000', 'priority', '1000'),
            ('route', 'del', 'default', 'dev', 'uesimtun0', 'table', '20000'),
            ('rule', 'del', 'from', '10.63.1.101/32', 'table', 'rt_uesimtun0', 'priority', '32765')])
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['errors'], [])
        self.assertTrue(json.loads(self.journal.read_text().splitlines()[-1])['recovered'])

    def test_missing_entries_are_idempotent(self):
        self.write_journal()
        with patch.object(lifecycle, '_stop_recovered_process'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [[], [], [], [], [], [], []])), \
             patch.object(OwnedUELifecycle, '_run') as run:
            recover_owned_ues(self.out)
        run.assert_not_called()

    def test_table_still_present_after_delete_does_not_record_success(self):
        self.write_journal()
        rule = {'priority': 1000, 'src': '10.63.1.101', 'table': 20000}
        with patch.object(lifecycle, '_stop_recovered_process'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 [rule], [], [], [], [rule], [], []])), \
             patch.object(OwnedUELifecycle, '_run'):
            with self.assertRaisesRegex(RuntimeError, 'table remains'):
                recover_owned_ues(self.out)
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['event'], 'route_intent')

    def test_previously_stopped_phase_is_not_cleaned_again(self):
        self.records.append({'event': 'stopped', 'errors': []})
        self.records += [
            {'event': 'process_started', 'pid': 124, 'start_ticks': 457,
             'boot_id': 'boot', 'ip': '10.64.1.102'},
            {'event': 'route_intent', 'ip': '10.64.1.102',
             'iface': 'uesimtun1', 'table': 20001},
        ]
        self.write_journal()
        foreign = [{'priority': 200, 'src': '192.0.2.1', 'table': 20000}]
        with patch.object(lifecycle, '_stop_recovered_process') as stop, \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 foreign, [], foreign, [], foreign, [], []])), \
             patch.object(OwnedUELifecycle, '_run') as run:
            recover_owned_ues(self.out)
        self.assertEqual(stop.call_args.args[:3], (124, 457, 'boot'))
        run.assert_not_called()

    def test_overlapping_incomplete_journals_are_rejected_before_mutation(self):
        self.write_journal()
        other = self.out / 'owned_ues_other'
        other.mkdir()
        (other / 'lifecycle.jsonl').write_text(self.journal.read_text())
        with patch.object(lifecycle, '_stop_recovered_process') as stop, \
             patch.object(OwnedUELifecycle, '_run') as run:
            with self.assertRaisesRegex(RuntimeError, 'overlapping'):
                recover_owned_ues(self.out)
        stop.assert_not_called()
        run.assert_not_called()

    def test_foreign_entries_block_all_route_deletions(self):
        self.records.append({'event': 'process_started', 'pid': 124, 'start_ticks': 457,
                             'boot_id': 'boot', 'ip': '10.64.1.102'})
        self.records.append({'event': 'route_intent', 'ip': '10.64.1.102',
                             'iface': 'uesimtun1', 'table': 20001})
        self.write_journal()
        rules = [{'priority': 1000, 'src': '10.63.1.101', 'table': 20000},
                 {'priority': 200, 'src': '192.0.2.1', 'table': 20001}]
        with patch.object(lifecycle, '_stop_recovered_process'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [rules, []])), \
             patch.object(OwnedUELifecycle, '_run') as run:
            with self.assertRaisesRegex(RuntimeError, 'ambiguous rule'):
                recover_owned_ues(self.out)
        run.assert_not_called()
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['event'], 'route_intent')

    def test_remaining_registration_address_blocks_success_even_without_route(self):
        self.records.pop()
        self.write_journal()
        links = [{'ifname': 'foreign', 'addr_info': [{'local': '10.63.1.101'}]}]
        with patch.object(lifecycle, '_stop_recovered_process'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=map(json.dumps, [
                 [], [], [], [], [], [], links])):
            with self.assertRaisesRegex(RuntimeError, 'address remains'):
                recover_owned_ues(self.out)
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['event'], 'process_started')

    def test_legacy_truncated_and_failed_journals_are_rejected(self):
        for records, truncated in [
            ([{'event': 'created'}], False),
            (self.records, True),
            (self.records + [{'event': 'stopped', 'errors': ['failure']}], False),
        ]:
            with self.subTest(records=records, truncated=truncated):
                self.journal.write_text(''.join(json.dumps(r) + '\n' for r in records).rstrip('\n')
                                        if truncated else ''.join(json.dumps(r) + '\n' for r in records))
                with patch.object(lifecycle, '_stop_recovered_process') as stop:
                    with self.assertRaises(RuntimeError):
                        recover_owned_ues(self.out)
                    stop.assert_not_called()

    def test_reused_pid_is_never_signalled(self):
        with patch('owned_ue_lifecycle.os.pidfd_open', return_value=77), \
             patch('owned_ue_lifecycle.os.close') as close, \
             patch.object(OwnedUELifecycle, '_identity', return_value=(999, 'boot')), \
             patch('owned_ue_lifecycle.signal.pidfd_send_signal') as send:
            lifecycle._stop_recovered_process(123, 456, 'boot', time.monotonic() + 10)
        send.assert_not_called()
        close.assert_called_once_with(77)

    def test_matching_pid_uses_pidfd_and_escalates(self):
        poll = MagicMock()
        poll.poll.side_effect = [[], [], [(77, 1)]]
        with patch('owned_ue_lifecycle.os.pidfd_open', return_value=77), \
             patch('owned_ue_lifecycle.os.close'), \
             patch.object(OwnedUELifecycle, '_identity', return_value=(456, 'boot')), \
             patch('owned_ue_lifecycle.select.poll', return_value=poll), \
             patch('owned_ue_lifecycle.signal.pidfd_send_signal') as send:
            lifecycle._stop_recovered_process(123, 456, 'boot', time.monotonic() + 10)
        self.assertEqual([c.args for c in send.call_args_list],
                         [(77, lifecycle.signal.SIGTERM), (77, lifecycle.signal.SIGKILL)])

    def test_expired_process_budget_never_sends_late_kill(self):
        poll = MagicMock()
        poll.poll.side_effect = [[], []]
        with patch.object(lifecycle.time, 'monotonic', side_effect=[100.0, 100.0, 106.0]), \
             patch('owned_ue_lifecycle.os.pidfd_open', return_value=77), \
             patch('owned_ue_lifecycle.os.close'), \
             patch.object(OwnedUELifecycle, '_identity', return_value=(456, 'boot')), \
             patch('owned_ue_lifecycle.select.poll', return_value=poll), \
             patch('owned_ue_lifecycle.signal.pidfd_send_signal') as send:
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                lifecycle._stop_recovered_process(123, 456, 'boot', 105.0)
        send.assert_called_once_with(77, lifecycle.signal.SIGTERM)
        self.assertEqual(poll.poll.call_args.args, (5000,))

    def test_recovery_shares_deadline_across_processes_and_does_not_record_success(self):
        self.records.append({'event': 'process_started', 'pid': 124, 'start_ticks': 457,
                             'boot_id': 'boot', 'ip': '10.64.1.102'})
        self.write_journal()
        clock = [100.0]

        def stop(pid, ticks, boot, deadline):
            self.assertEqual(deadline, 110.0)
            clock[0] += 6

        with patch.object(lifecycle.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(lifecycle, '_stop_recovered_process', side_effect=stop), \
             patch.object(OwnedUELifecycle, '_ip') as ip:
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                recover_owned_ues(self.out, 110.0)
        ip.assert_not_called()
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['event'], 'process_started')

    def test_route_commands_receive_only_remaining_shared_budget(self):
        self.write_journal()
        clock = [100.0]
        rule = {'priority': 1000, 'src': '10.63.1.101', 'table': 20000}

        def ip(*args, timeout):
            self.assertLessEqual(timeout, 110.0 - clock[0])
            if args in (('-N', 'rule', 'show'),
                        ('-N', 'route', 'show', 'table', 'all')):
                clock[0] += 2
            return json.dumps([rule] if args == ('-N', 'rule', 'show') else [])

        with patch.object(lifecycle.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(lifecycle, '_stop_recovered_process'), \
             patch.object(OwnedUELifecycle, '_ip', side_effect=ip), \
             patch.object(OwnedUELifecycle, '_run') as run:
            with self.assertRaisesRegex(RuntimeError, 'table remains'):
                recover_owned_ues(self.out, 110.0)
        self.assertEqual(run.call_args.kwargs['timeout'], 6.0)
        self.assertEqual(json.loads(self.journal.read_text().splitlines()[-1])['event'], 'route_intent')

    def test_subscriber_lock_blocks_recovery(self):
        self.write_journal()
        with patch('owned_ue_lifecycle.fcntl.flock', side_effect=BlockingIOError), \
             patch.object(lifecycle, '_stop_recovered_process') as stop:
            with self.assertRaisesRegex(RuntimeError, 'subscriber lock'):
                recover_owned_ues(self.out)
        stop.assert_not_called()



if __name__ == '__main__':
    unittest.main()
