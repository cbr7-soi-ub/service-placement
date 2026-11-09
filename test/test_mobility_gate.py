"""Offline tests of shaping-before-admission and gate ownership checks."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
import mobility_gate as gate


def owner(kind, name, uid):
    return {'apiVersion': 'apps/v1', 'kind': kind, 'name': name,
            'uid': uid, 'controller': True}


class MobilityGateTests(unittest.TestCase):
    def setUp(self):
        self.node = next(iter(gate.mobility_tc.NODE_SUBNETS))
        self.pod = {'metadata': {'name': 'pod', 'uid': 'pod-uid', 'resourceVersion': '42',
                                 'ownerReferences': [owner('ReplicaSet', 'rs', 'rs-uid')]},
                    'spec': {'nodeName': self.node, 'readinessGates': [{'conditionType': gate.GATE}]},
                    'status': {'conditions': [{'type': 'ContainersReady', 'status': 'True'},
                                              {'type': gate.GATE, 'status': 'False'}]}}
        self.replica = {'metadata': {'uid': 'rs-uid', 'ownerReferences': [
            owner('Deployment', gate.DEPLOYMENT, 'deployment-uid')]}}
        self.deployment = {'metadata': {'uid': 'deployment-uid'}, 'spec': {'template': {'spec': {
            'readinessGates': [{'conditionType': gate.GATE}]}}}}
        self.shaping = {'serving': []}
        self.journal = {'pods': {}}
        self.events = []

    def shaped(self):
        return {'pod': 'pod', 'uid': 'pod-uid', 'node': self.node,
                'namespace': gate.NAMESPACE, 'container': 'vllm-serve', 'owned': True}

    def reconcile(self, refreshed=None, replica=None, deployment=None, apply=None, patch_api=None):
        objects = {'pod': refreshed if refreshed is not None else self.pod,
                   'replicaset': replica if replica is not None else self.replica,
                   'deployment': deployment if deployment is not None else self.deployment}
        def get_json(context, verb, kind, name):
            self.events.append(('get', kind))
            return copy.deepcopy(objects[kind])
        def shape(*args, **kwargs):
            self.events.append(('shape',))
            if apply is None:
                self.shaping['serving'].append(self.shaped())
            else:
                apply()
        def journal_write(path, value):
            self.events.append(('journal', copy.deepcopy(value)))
        def kubectl(*args):
            self.events.append(('patch', args))
            if patch_api:
                return patch_api()
        with patch.object(gate.mobility_tc, 'read_journal', side_effect=lambda _: self.shaping), \
             patch.object(gate.mobility_tc, 'apply_pod_shaping', side_effect=shape), \
             patch.object(gate, 'get_json', side_effect=get_json), \
             patch.object(gate, 'write_gate_journal', side_effect=journal_write), \
             patch.object(gate, 'kubectl', side_effect=kubectl):
            gate.reconcile_pod('core', self.pod, 'deployment-uid', {'rs-uid'},
                               Path('shaping.json'), Path('gate.json'), self.journal)

    def test_shaping_and_pending_journal_precede_conditional_status_patch(self):
        self.reconcile()
        self.assertEqual([event[0] for event in self.events],
                         ['shape', 'get', 'get', 'get', 'journal', 'patch', 'journal'])
        self.assertEqual(self.events[4][1]['pods']['pod-uid']['state'], 'pending')
        self.assertEqual(self.events[6][1]['pods']['pod-uid']['state'], 'complete')
        args = self.events[5][1]
        self.assertEqual(args[:7], ('core', 'patch', 'pod', 'pod', '--subresource=status', '--type=json', '-p'))
        operations = json.loads(args[7])
        self.assertEqual(operations[:2], [
            {'op': 'test', 'path': '/metadata/uid', 'value': 'pod-uid'},
            {'op': 'test', 'path': '/metadata/resourceVersion', 'value': '42'}])
        self.assertEqual(operations[2]['path'], '/status/conditions')
        conditions = operations[2]['value']
        self.assertEqual(next(c for c in conditions if c['type'] == gate.GATE)['status'], 'True')
        self.assertEqual(next(c for c in conditions if c['type'] == 'ContainersReady')['status'], 'True')

    def test_unready_pod_is_not_shaped_or_admitted(self):
        self.pod['status']['conditions'][0]['status'] = 'False'
        self.reconcile()
        self.assertEqual(self.events, [])

    def test_shaping_must_be_durably_owned_before_admission(self):
        for entry in (None, {'pod': 'pod', 'uid': 'wrong', 'node': self.node,
                             'namespace': gate.NAMESPACE, 'container': 'vllm-serve', 'owned': True},
                      {**self.shaped(), 'owned': False}):
            with self.subTest(entry=entry):
                self.events.clear()
                self.shaping['serving'] = [] if entry is None else [entry]
                with self.assertRaises(RuntimeError):
                    self.reconcile(apply=lambda: None)
                self.assertFalse(any(event[0] == 'patch' for event in self.events))

    def test_refreshed_identity_and_owner_chain_are_checked_before_patch(self):
        changes = ('pod_uid', 'pod_owner', 'replica_uid', 'replica_owner', 'deployment_uid', 'deployment_gate')
        for change in changes:
            with self.subTest(change=change):
                self.events.clear()
                self.shaping['serving'] = [self.shaped()]
                pod, replica, deployment = map(copy.deepcopy, (self.pod, self.replica, self.deployment))
                if change == 'pod_uid':
                    pod['metadata']['uid'] = 'replacement'
                elif change == 'pod_owner':
                    pod['metadata']['ownerReferences'][0]['uid'] = 'other'
                elif change == 'replica_uid':
                    replica['metadata']['uid'] = 'replacement'
                elif change == 'replica_owner':
                    replica['metadata']['ownerReferences'][0]['uid'] = 'other'
                elif change == 'deployment_uid':
                    deployment['metadata']['uid'] = 'replacement'
                else:
                    deployment['spec']['template']['spec']['readinessGates'] = []
                with self.assertRaises(RuntimeError):
                    self.reconcile(refreshed=pod, replica=replica, deployment=deployment)
                self.assertFalse(any(event[0] == 'patch' for event in self.events))

    def test_pending_gate_outcome_stops_without_retry(self):
        self.journal['pods']['pod-uid'] = {'name': 'pod', 'state': 'pending'}
        with self.assertRaisesRegex(RuntimeError, 'unknown prior gate outcome'):
            self.reconcile()
        self.assertEqual(self.events, [])

    def test_ambiguous_patch_failure_remains_pending_and_is_not_retried(self):
        def fail():
            raise TimeoutError('unknown patch outcome')
        with self.assertRaises(TimeoutError):
            self.reconcile(patch_api=fail)
        self.assertEqual(self.journal['pods']['pod-uid']['state'], 'pending')
        self.assertEqual([e[0] for e in self.events].count('patch'), 1)
        self.events.clear()
        with self.assertRaisesRegex(RuntimeError, 'unknown prior gate outcome'):
            self.reconcile()
        self.assertEqual(self.events, [])

    def test_admitted_pod_requires_complete_gate_and_matching_shaping_evidence(self):
        self.pod['status']['conditions'][1]['status'] = 'True'
        with self.assertRaisesRegex(RuntimeError, 'without verified'):
            self.reconcile()
        self.journal['pods']['pod-uid'] = {'name': 'pod', 'state': 'complete'}
        self.shaping['serving'] = [self.shaped()]
        self.reconcile()
        self.assertEqual(self.events, [])


if __name__ == '__main__':
    unittest.main()
