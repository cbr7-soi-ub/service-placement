"""Tests for active metrics-aware pod draining during gated KV relocation."""
from __future__ import annotations

import io
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

CONTROLLER_DIR = Path(__file__).resolve().parents[1]
if str(CONTROLLER_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROLLER_DIR))

from config.settings import KubernetesSettings, LMCacheSettings
from orchestrator.k8s_client import KubernetesPlacementClient
from orchestrator.kv_migrator import KVMigrationResult, LMCacheKVMigrator

class PodDrainUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = KubernetesSettings(default_namespace="services", dry_run=False)
        self.migrator = LMCacheKVMigrator(settings=LMCacheSettings(enabled=True))
        self.mock_apps_v1 = MagicMock()
        self.mock_core_v1 = MagicMock()
        self.client = KubernetesPlacementClient(
            settings=self.settings,
            apps_v1=self.mock_apps_v1,
            core_v1=self.mock_core_v1,
            kv_migrator=self.migrator,
        )
        self.client._connected = True

    def test_get_pod_active_requests_parses_metrics(self) -> None:
        metrics_payload = (
            "# HELP vllm:num_requests_running Number of requests running\n"
            "# TYPE vllm:num_requests_running gauge\n"
            'vllm:num_requests_running{model="qwen"} 3.0\n'
            "# HELP vllm:num_requests_waiting Number of requests waiting\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            'vllm:num_requests_waiting{model="qwen"} 1.0\n'
        )

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = metrics_payload.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            running, waiting = self.client.get_pod_active_requests("172.16.20.100")
            self.assertEqual(running, 3)
            self.assertEqual(waiting, 1)

    def test_get_pod_active_requests_unreachable_returns_none(self) -> None:
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            running, waiting = self.client.get_pod_active_requests("172.16.20.100")
            self.assertIsNone(running)
            self.assertIsNone(waiting)

    def test_drain_loop_waits_for_inflight_requests_before_deletion(self) -> None:
        src_pod = MagicMock()
        src_pod.metadata.name = "vllm-src"
        src_pod.metadata.deletion_timestamp = None
        src_pod.spec.node_name = "gnb-2"
        src_pod.status.phase = "Running"
        src_pod.status.pod_ip = "172.16.20.119"

        dst_pod = MagicMock()
        dst_pod.metadata.name = "vllm-dst"
        dst_pod.metadata.deletion_timestamp = None
        dst_pod.spec.node_name = "gnb-3"
        dst_pod.status.phase = "Running"
        dst_pod.status.pod_ip = "172.16.20.255"
        ready_cond = MagicMock()
        ready_cond.type = "Ready"
        ready_cond.status = "True"
        cr_cond = MagicMock()
        cr_cond.type = "ContainersReady"
        cr_cond.status = "True"
        dst_pod.status.conditions = [ready_cond, cr_cond]
        self.mock_core_v1.list_namespaced_pod.return_value.items = [src_pod, dst_pod]
        self.mock_core_v1.read_namespaced_pod_status.return_value = dst_pod

        self.migrator.warmup_pod_heartbeat = MagicMock(return_value=True)
        self.migrator.is_instance_registered = MagicMock(return_value=True)
        self.migrator.migrate_sessions = MagicMock(
            return_value=KVMigrationResult(
                migration_id="mig-1",
                status="cache_verified",
                source_pod="vllm-src",
                target_pod="vllm-dst",
                total_expected_chunks=2,
                total_verified_chunks=2,
                estimated_prefix_mib=10.0,
                migration_wall_ms=50.0,
                kv_ready_for_new_requests=True,
            )
        )

        # Mock health check for target pod and active metrics for source pod
        def mock_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else req
            mock_r = MagicMock()
            mock_r.status = 200
            mock_r.__enter__.return_value = mock_r
            if "/health" in url:
                mock_r.read.return_value = b'{"status": "ok"}'
                return mock_r
            return mock_r

        # Drain sequence: first check 2 running, then 3 consecutive checks of 0 running
        metric_responses = [
            (2, 0),
            (0, 0),
            (0, 0),
            (0, 0),
        ]
        with patch("urllib.request.urlopen", side_effect=mock_urlopen), \
             patch.object(self.client, "get_pod_active_requests", side_effect=metric_responses) as mock_get_reqs, \
             patch("time.sleep"):
            res = self.client.migrate_deployment_with_kv(
                deployment_name="vllm-edge-inference",
                source_node="gnb-2",
                target_node="gnb-3",
                namespace="services",
            )
            self.assertTrue(res.success)
            # Verify active requests polled 4 times before sustained quiescence deletion
            self.assertEqual(mock_get_reqs.call_count, 4)
            self.mock_core_v1.delete_namespaced_pod.assert_called_once_with(
                name="vllm-src", namespace="services"
            )


if __name__ == "__main__":
    unittest.main()
