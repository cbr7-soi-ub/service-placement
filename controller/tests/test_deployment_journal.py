"""Tests for fail-closed Deployment ownership evidence."""
import json
from pathlib import Path
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from config.settings import KubernetesSettings
from orchestrator.deployment_journal import (
    DeploymentJournalError, adopt_replica_count, initialize_deployment,
    patch_deployment, restore_deployment,
)
from orchestrator.k8s_client import KubernetesPlacementClient


NAMESPACE = 'services'
NAME = 'vllm-edge-inference'


def deployment(spec=None, uid='uid-1', version='1'):
    return {'metadata': {'namespace': NAMESPACE, 'name': NAME, 'uid': uid,
                         'resourceVersion': version},
            'spec': spec if spec is not None else {'replicas': 1, 'futureField': {'x': 1}}}


def raw(obj):
    return SimpleNamespace(data=json.dumps(obj).encode())


class DeploymentJournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'deployment.json'
        self.apps = MagicMock()
        self.apps.read_namespaced_deployment.return_value = raw(deployment())
        self.apps.patch_namespaced_deployment.return_value = raw(
            deployment({'replicas': 2, 'futureField': {'x': 1}, 'admission': 'actual'}, version='2'))
        self.initial = self.initialize()
        self.apps.reset_mock()

    def initialize(self):
        return initialize_deployment(self.apps, str(self.path), NAMESPACE, NAME)

    def mutate(self, body=None):
        return patch_deployment(self.apps, str(self.path), NAMESPACE, NAME,
                                body or {'spec': {'replicas': 2}})

    def record(self):
        return json.loads(self.path.read_text())

    def test_initialization_records_baseline_without_a_mutation(self):
        record = self.record()
        self.assertEqual(self.initial, record)
        self.assertEqual(record['state'], 'committed')
        self.assertEqual(record['uid'], 'uid-1')
        self.assertEqual(record['initial_spec'], deployment()['spec'])
        self.assertEqual(record['spec'], deployment()['spec'])
        self.assertEqual(record['initial_resource_version'], '1')
        self.assertEqual(record['resource_version'], '1')
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_reservation_and_uninitialized_mutation_fail_closed(self):
        with self.assertRaisesRegex(DeploymentJournalError, 'already reserved'):
            self.initialize()
        self.path.unlink()
        Path(str(self.path) + '.lock').unlink()
        with self.assertRaisesRegex(DeploymentJournalError, 'not been initialized'):
            self.mutate()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_failed_initialization_preserves_reservation(self):
        self.path.unlink()
        Path(str(self.path) + '.lock').unlink()
        self.apps.read_namespaced_deployment.side_effect = TimeoutError('lost read')
        with self.assertRaises(TimeoutError):
            self.initialize()
        self.assertTrue(Path(str(self.path) + '.lock').exists())
        with self.assertRaisesRegex(DeploymentJournalError, 'already reserved'):
            self.initialize()
        with self.assertRaisesRegex(DeploymentJournalError, 'missing'):
            self.mutate()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_symlinked_lock_or_journal_cannot_be_used(self):
        lock = Path(str(self.path) + '.lock')
        other = Path(self.tmp.name) / 'other'
        self.path.rename(other)
        self.path.symlink_to(other)
        with self.assertRaises(DeploymentJournalError):
            self.mutate()
        self.path.unlink()
        other.rename(self.path)
        lock.rename(other)
        lock.symlink_to(other)
        with self.assertRaises(OSError):
            self.mutate()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_hardlinked_or_nonregular_journal_cannot_be_used(self):
        other = Path(self.tmp.name) / 'other'
        os.link(self.path, other)
        with self.assertRaises(DeploymentJournalError):
            self.mutate()
        other.unlink()
        self.path.unlink()
        os.mkfifo(self.path)
        with self.assertRaises(DeploymentJournalError):
            self.mutate()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_initialized_baseline_detects_drift_before_first_mutation(self):
        for changed in (deployment({'replicas': 9}, version='2'),
                        deployment(uid='replacement', version='2')):
            self.apps.read_namespaced_deployment.return_value = raw(changed)
            with self.assertRaises(DeploymentJournalError):
                self.mutate()
        self.assertEqual(self.record()['state'], 'committed')
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_server_response_is_owned_and_both_versions_and_baseline_preserved(self):
        self.mutate()
        record = self.record()
        self.assertEqual(record['state'], 'committed')
        self.assertEqual(record['initial_spec'], deployment()['spec'])
        self.assertEqual(record['initial_resource_version'], '1')
        self.assertEqual(record['resource_version'], '2')
        self.assertEqual(record['spec']['admission'], 'actual')
        self.assertEqual(record['spec']['futureField'], {'x': 1})
        self.apps.patch_namespaced_deployment.assert_called_once_with(
            name=NAME, namespace=NAMESPACE, _preload_content=False,
            body={'metadata': {'uid': 'uid-1', 'resourceVersion': '1'},
                  'spec': {'replicas': 2}})
        self.assertTrue(Path(str(self.path) + '.lock').exists())

    def test_replica_adoption_allows_only_replica_drift(self):
        self.apps.read_namespaced_deployment.return_value = raw(
            deployment({'replicas': 3, 'futureField': {'x': 1}}, version='4'))
        record = adopt_replica_count(self.apps, str(self.path), NAMESPACE, NAME)
        self.assertEqual(record['spec']['replicas'], 3)
        self.assertEqual(record['initial_spec'], deployment()['spec'])
        self.apps.read_namespaced_deployment.return_value = raw(
            deployment({'replicas': 3, 'futureField': {'x': 2}}, version='5'))
        with self.assertRaisesRegex(DeploymentJournalError, 'non-replica'):
            adopt_replica_count(self.apps, str(self.path), NAMESPACE, NAME)

    def test_restore_requires_exact_last_owned_spec_and_restores_baseline(self):
        self.mutate()
        current_spec = self.record()['spec']
        self.apps.read_namespaced_deployment.return_value = raw(
            deployment(current_spec, version='2'))
        self.apps.patch_namespaced_deployment.return_value = raw(
            deployment(deployment()['spec'], version='3'))
        restore_deployment(self.apps, str(self.path), NAMESPACE, NAME)
        self.assertEqual(self.record()['spec'], deployment()['spec'])
        self.assertEqual(self.record()['initial_spec'], deployment()['spec'])
        self.apps.patch_namespaced_deployment.assert_called_with(
            name=NAME, namespace=NAMESPACE, _preload_content=False,
            body=[{'op': 'test', 'path': '/metadata/uid', 'value': 'uid-1'},
                  {'op': 'test', 'path': '/metadata/resourceVersion', 'value': '2'},
                  {'op': 'test', 'path': '/spec', 'value': current_spec},
                  {'op': 'replace', 'path': '/spec', 'value': deployment()['spec']}])

    def test_restore_blocks_unowned_change_and_uid_replacement(self):
        self.mutate()
        owned = self.record()['spec']
        for current in (deployment({**owned, 'replicas': 3}, version='3'),
                        deployment(owned, uid='replacement', version='3')):
            self.apps.read_namespaced_deployment.return_value = raw(current)
            with self.assertRaisesRegex(DeploymentJournalError, 'no longer matches'):
                restore_deployment(self.apps, str(self.path), NAMESPACE, NAME)
        self.apps.patch_namespaced_deployment.assert_called_once()

    def test_sequential_mutations_keep_first_baseline(self):
        self.mutate()
        current = self.record()['spec']
        self.apps.read_namespaced_deployment.return_value = raw(deployment(current, version='7'))
        self.apps.patch_namespaced_deployment.return_value = raw(deployment({'replicas': 3}, version='8'))
        self.mutate({'spec': {'replicas': 3}})
        self.assertEqual(self.record()['initial_spec'], deployment()['spec'])
        self.assertEqual(self.record()['spec'], {'replicas': 3})
        self.assertEqual(self.record()['precondition_resource_version'], '7')

    def test_external_spec_or_uid_change_blocks_before_patch(self):
        self.mutate()
        for changed in (deployment({'replicas': 9}, version='3'),
                        deployment(self.record()['spec'], uid='other', version='3')):
            self.apps.read_namespaced_deployment.return_value = raw(changed)
            with self.assertRaises(DeploymentJournalError):
                self.mutate()
        self.assertEqual(self.apps.patch_namespaced_deployment.call_count, 1)
        self.assertEqual(self.record()['state'], 'committed')

    def test_unknown_patch_outcome_remains_pending_and_cannot_retry(self):
        self.apps.patch_namespaced_deployment.side_effect = TimeoutError('response lost')
        with self.assertRaises(TimeoutError):
            self.mutate()
        self.assertEqual(self.record()['state'], 'pending')
        with self.assertRaises(DeploymentJournalError):
            self.mutate()
        self.assertEqual(self.apps.patch_namespaced_deployment.call_count, 1)

    def test_invalid_or_wrong_uid_response_leaves_pending(self):
        for response in (raw(deployment(uid='replacement')), SimpleNamespace(data=b'not json')):
            with self.subTest(response=response):
                self.path.unlink(missing_ok=True)
                Path(str(self.path) + '.lock').unlink(missing_ok=True)
                self.initialize()
                self.apps.patch_namespaced_deployment.return_value = response
                with self.assertRaises(DeploymentJournalError):
                    self.mutate()
                self.assertEqual(self.record()['state'], 'pending')

    def test_journal_write_failure_before_mutation_blocks_patch(self):
        with patch('orchestrator.deployment_journal._write', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.mutate()
        self.apps.patch_namespaced_deployment.assert_not_called()
        self.assertEqual(self.record()['state'], 'committed')

    def test_commit_failure_leaves_pending(self):
        from orchestrator import deployment_journal
        real_write = deployment_journal._write
        def fail_commit(path, record):
            if record['state'] == 'committed':
                raise OSError('disk full')
            real_write(path, record)
        with patch.object(deployment_journal, '_write', side_effect=fail_commit):
            with self.assertRaises(OSError):
                self.mutate()
        self.assertEqual(self.record()['state'], 'pending')

    def test_malformed_existing_record_never_bootstraps(self):
        for value in ('{', '{}', '{"version":1,"state":"pending"}'):
            self.path.write_text(value)
            with self.assertRaises(DeploymentJournalError):
                self.mutate()
        self.apps.read_namespaced_deployment.assert_not_called()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_removed_journal_cannot_restart(self):
        self.mutate()
        self.path.unlink()
        with self.assertRaisesRegex(DeploymentJournalError, 'missing'):
            self.mutate()
        self.assertEqual(self.apps.patch_namespaced_deployment.call_count, 1)

    def test_existing_unreserved_journal_is_rejected(self):
        self.path.unlink()
        Path(str(self.path) + '.lock').unlink()
        self.path.write_text('{}')
        with self.assertRaisesRegex(DeploymentJournalError, 'original lock'):
            self.initialize()
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_concurrent_writers_are_serialized_and_second_detects_drift(self):
        entered, release = threading.Event(), threading.Event()
        def first_patch(**kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            return raw(deployment({'replicas': 2}, version='2'))
        self.apps.patch_namespaced_deployment.side_effect = first_patch
        errors = []
        def run():
            try:
                self.mutate()
            except Exception as exc:
                errors.append(exc)
        first = threading.Thread(target=run)
        second = threading.Thread(target=run)
        first.start()
        self.assertTrue(entered.wait(5))
        second.start()
        release.set()
        first.join(5)
        second.join(5)
        self.assertFalse(first.is_alive() or second.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], DeploymentJournalError)
        self.assertEqual(self.apps.patch_namespaced_deployment.call_count, 1)

    def test_client_routes_target_mutations_and_rejects_cold_creation(self):
        k8s = KubernetesPlacementClient(
            settings=KubernetesSettings(deployment_journal_path=str(self.path)),
            apps_v1=self.apps, core_v1=MagicMock())
        result = k8s.scale_deployment_replicas(NAME, 2, NAMESPACE)
        self.assertTrue(result.success)
        self.assertEqual(self.record()['state'], 'committed')
        result = k8s._create_deployment_from_manifest(NAME, NAMESPACE, 'node', {})
        self.assertFalse(result.success)
        self.apps.create_namespaced_deployment.assert_not_called()

    def test_client_refuses_mutation_without_initialized_journal(self):
        self.path.unlink()
        Path(str(self.path) + '.lock').unlink()
        k8s = KubernetesPlacementClient(
            settings=KubernetesSettings(deployment_journal_path=str(self.path)),
            apps_v1=self.apps, core_v1=MagicMock())
        result = k8s.scale_deployment_replicas(NAME, 2, NAMESPACE)
        self.assertFalse(result.success)
        self.apps.patch_namespaced_deployment.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_other_deployments_keep_normal_api_path(self):
        self.path.unlink()
        Path(str(self.path) + '.lock').unlink()
        k8s = KubernetesPlacementClient(
            settings=KubernetesSettings(deployment_journal_path=str(self.path)),
            apps_v1=self.apps, core_v1=MagicMock())
        result = k8s.scale_deployment_replicas('other', 2, NAMESPACE)
        self.assertTrue(result.success)
        self.assertFalse(self.path.exists())
        self.apps.patch_namespaced_deployment.assert_called_once_with(
            name='other', namespace=NAMESPACE, body={'spec': {'replicas': 2}})

    def test_placement_and_policy_use_the_journal(self):
        dep = MagicMock()
        dep.spec.replicas = 1
        dep.spec.template.spec.node_selector = {}
        dep.spec.template.spec.affinity = None
        self.apps.read_namespaced_deployment.return_value = dep
        k8s = KubernetesPlacementClient(
            settings=KubernetesSettings(deployment_journal_path=str(self.path)),
            apps_v1=self.apps, core_v1=MagicMock())
        workload = SimpleNamespace(name=NAME, namespace=NAMESPACE)
        with patch('orchestrator.k8s_client.patch_deployment') as journal:
            self.assertTrue(k8s.patch_deployment_node_selector(NAME, 'node', NAMESPACE).success)
            self.assertTrue(k8s.actuate_policy_decision(workload, 2, ['node'], 'UP').success)
        self.assertEqual(journal.call_count, 2)
        for call in journal.call_args_list:
            self.assertEqual(call.args[:4], (self.apps, str(self.path), NAMESPACE, NAME))

    def test_migration_cutover_and_reverts_use_the_journal(self):
        src, dst = MagicMock(), MagicMock()
        src.metadata.name, src.metadata.deletion_timestamp = 'src', None
        src.spec.node_name, src.status.phase, src.status.pod_ip = 'source', 'Running', None
        dst.metadata.name, dst.metadata.deletion_timestamp = 'dst', None
        dst.spec.node_name, dst.status.phase, dst.status.pod_ip = 'target', 'Running', '10.0.0.2'
        dst.status.conditions = [SimpleNamespace(type='Ready', status='True')]
        dep = MagicMock()
        dep.spec.template.spec.node_selector = {'site': 'source'}
        dep.spec.template.spec.readiness_gates = [
            SimpleNamespace(condition_type='services.5g-placement.io/tc-ready')
        ]
        self.apps.read_namespaced_deployment.return_value = dep
        for mode in ('cutover', 'timeout', 'failure'):
            with self.subTest(mode=mode):
                core = MagicMock()
                core.list_namespaced_pod.return_value.items = [src] if mode == 'timeout' else [src, dst]
                migrator = MagicMock()
                migrator._settings.registry_path = None
                migrator._settings.fallback_on_failure = False
                migrator.compute_responsive_timeouts.return_value = (1, 1)
                migrator.is_instance_registered.return_value = True
                migrator.migrate_sessions.return_value.status = 'failed' if mode == 'failure' else 'skipped'
                migrator.migrate_sessions.return_value.error = 'failed'
                k8s = KubernetesPlacementClient(
                    settings=KubernetesSettings(deployment_journal_path=str(self.path)),
                    apps_v1=self.apps, core_v1=core, kv_migrator=migrator)
                with patch('orchestrator.k8s_client.patch_deployment') as journal:
                    k8s.migrate_deployment_with_kv(NAME, 'source', 'target', NAMESPACE,
                                                   target_ready_timeout=0 if mode == 'timeout' else 1)
                self.assertEqual(journal.call_count, 2)
                self.assertEqual(journal.call_args_list[0].args[4]['spec']['minReadySeconds'], 1)
                gates = journal.call_args_list[0].args[4]['spec']['template']['spec']['readinessGates']
                self.assertEqual(gates, [
                    {'conditionType': 'services.5g-placement.io/tc-ready'},
                    {'conditionType': 'services.5g-placement.io/kv-ready'},
                ])
                if mode != 'cutover':
                    restored_gates = journal.call_args_list[1].args[4]['spec']['template']['spec']['readinessGates']
                    self.assertEqual(restored_gates, [{'conditionType': 'services.5g-placement.io/tc-ready'}])
                self.assertEqual(journal.call_args_list[1].args[4]['spec']['minReadySeconds'], 0)
