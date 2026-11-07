"""A journaled controller must address the explicitly captured cluster."""
import unittest
from unittest.mock import patch

from config.settings import KubernetesSettings
from orchestrator.k8s_client import KubernetesPlacementClient
from telemetry.slo_collector import SLOCollector


class CampaignKubeContextTests(unittest.TestCase):
    def test_explicit_context_is_used_for_controller_api_client(self):
        settings = KubernetesSettings(kubeconfig_path='/private/kubeconfig', kube_context='captured-context')
        with patch('orchestrator.k8s_client.config.load_kube_config') as load, \
                patch('orchestrator.k8s_client.client.AppsV1Api'), \
                patch('orchestrator.k8s_client.client.CoreV1Api'):
            KubernetesPlacementClient(settings=settings)
        load.assert_called_once_with(config_file='/private/kubeconfig', context='captured-context')

    def test_demand_discovery_uses_same_context_and_fails_closed(self):
        settings = KubernetesSettings(kubeconfig_path='/private/kubeconfig', kube_context='captured-context')
        collector = SLOCollector(collect_vllm_demand=True)
        with patch('telemetry.slo_collector.KubernetesSettings', return_value=settings), \
                patch('telemetry.slo_collector.k8s_config.load_kube_config',
                      side_effect=RuntimeError('missing context')) as load, \
                patch('telemetry.slo_collector.k8s_config.load_incluster_config') as incluster:
            collector._discover_ready_vllm_pod_endpoints()
        load.assert_called_once_with(config_file='/private/kubeconfig', context='captured-context')
        incluster.assert_not_called()
        self.assertFalse(collector._demand_discovery_verified)


if __name__ == '__main__':
    unittest.main()
