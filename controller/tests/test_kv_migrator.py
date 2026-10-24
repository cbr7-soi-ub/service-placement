"""Unit and integration tests for LMCacheKVMigrator and K8s KV-migration orchestration."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from config.settings import KubernetesSettings, LMCacheSettings
from engine.models import ResourceVector, Workload
from orchestrator.k8s_client import KubernetesPlacementClient
from orchestrator.kv_migrator import (
    KVMigrationResult,
    KVSession,
    LMCacheKVMigrator,
    MigrationFailure,
)


class TestKVSession(unittest.TestCase):
    """Test suite for KVSession data model."""

    def test_session_expected_chunks_auto_computed(self) -> None:
        # 512 tokens with default chunk_size 256 -> 2 chunks
        tokens = list(range(512))
        s = KVSession(ue_id="UE-1", cache_model="qwen-test", tokens=tokens)
        self.assertEqual(s.expected_chunks, 2)
        self.assertEqual(s.chunk_size, 256)

        d = s.to_dict()
        self.assertEqual(d["ue_id"], "UE-1")
        self.assertEqual(d["expected_chunks"], 2)

    def test_session_from_dict_and_roundtrip(self) -> None:
        data = {
            "ue_id": "UE-2",
            "cache_model": "models--Qwen/snapshots/123",
            "tokens": [10, 20, 30, 40] * 64,  # 256 tokens
            "chunk_size": 256,
            "prompt": "Hello 5G MEC",
        }
        s = KVSession.from_dict(data)
        self.assertEqual(s.ue_id, "UE-2")
        self.assertEqual(s.expected_chunks, 1)
        self.assertEqual(s.prompt, "Hello 5G MEC")

    def test_session_empty_tokens_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KVSession.from_dict({"ue_id": "bad", "tokens": []})


class TestLMCacheKVMigrator(unittest.TestCase):
    """Test suite for LMCache Coordinator interactions and migration workflow."""

    def setUp(self) -> None:
        self.settings = LMCacheSettings(
            enabled=True,
            coordinator_url="http://mock-coordinator:9300",
            chunk_size=256,
            verify_timeout=5.0,
        )
        self.migrator = LMCacheKVMigrator(settings=self.settings)
        self.tokens = list(range(512))  # 2 chunks
        self.session = KVSession(
            ue_id="UE-TEST",
            cache_model="test-qwen-model",
            tokens=self.tokens,
            expected_chunks=2,
        )

    def test_preflight_succeeds_when_source_chunks_complete(self) -> None:
        # Mock Coordinator HTTP requests
        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path == "/instances":
                return {
                    "instances": [
                        {"instance_id": "pod-src", "ip": "10.0.0.1"},
                        {"instance_id": "pod-dst", "ip": "10.0.0.2"},
                    ]
                }
            if path == "/directory/lookup":
                return {
                    "results": [
                        {"placements": [{"instance_id": "pod-src", "tier": "l1"}]},
                        {"placements": [{"instance_id": "pod-src", "tier": "l1"}]},
                    ]
                }
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)

        ok, msg, reports = self.migrator.preflight(
            "pod-src", "pod-dst", [self.session]
        )
        self.assertTrue(ok)
        self.assertIn("successful", msg)
        self.assertEqual(reports[0]["source_before"], 2)
        self.assertEqual(reports[0]["target_before"], 0)

    def test_preflight_fails_when_source_cache_incomplete(self) -> None:
        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path == "/instances":
                return {
                    "instances": [
                        {"instance_id": "pod-src", "ip": "10.0.0.1"},
                        {"instance_id": "pod-dst", "ip": "10.0.0.2"},
                    ]
                }
            if path == "/directory/lookup":
                # Only 1 chunk in source instead of expected 2
                return {
                    "results": [
                        {"placements": [{"instance_id": "pod-src", "tier": "l1"}]},
                    ]
                }
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)

        ok, msg, reports = self.migrator.preflight(
            "pod-src", "pod-dst", [self.session]
        )
        self.assertFalse(ok)
        self.assertIn("source pod only has 1/2 chunks", msg)

    def test_preflight_fails_when_target_not_registered(self) -> None:
        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path == "/instances":
                return {"instances": [{"instance_id": "pod-src", "ip": "10.0.0.1"}]}
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)
        ok, msg, _ = self.migrator.preflight("pod-src", "pod-unregistered", [self.session])
        self.assertFalse(ok)
        self.assertIn("not registered in LMCache Coordinator", msg)

    def test_migrate_sessions_end_to_end_success(self) -> None:
        call_count = {"target_lookup": 0}

        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path == "/instances":
                return {
                    "instances": [
                        {"instance_id": "pod-src", "ip": "10.0.0.1"},
                        {"instance_id": "pod-dst", "ip": "10.0.0.2"},
                    ]
                }
            if path == "/directory/lookup":
                call_count["target_lookup"] += 1
                # Before transfer: source has 2, target has 0
                if call_count["target_lookup"] <= 2:
                    return {
                        "results": [
                            {"placements": [{"instance_id": "pod-src", "tier": "l1"}]},
                            {"placements": [{"instance_id": "pod-src", "tier": "l1"}]},
                        ]
                    }
                # After transfer: target has 2 chunks
                return {
                    "results": [
                        {
                            "placements": [
                                {"instance_id": "pod-src", "tier": "l1"},
                                {"instance_id": "pod-dst", "tier": "l1"},
                            ]
                        },
                        {
                            "placements": [
                                {"instance_id": "pod-src", "tier": "l1"},
                                {"instance_id": "pod-dst", "tier": "l1"},
                            ]
                        },
                    ]
                }
            if path == "/cache/prefetches":
                return {"status": "submitted", "request_id": "req-123"}
            if path == "/cache/prefetches/pod-dst/req-123":
                return {"status": "completed", "found_keys": 2, "total_keys": 2}
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)

        res = self.migrator.migrate_sessions(
            source_pod="pod-src",
            target_pod="pod-dst",
            sessions=[self.session],
            execute=True,
        )

        self.assertEqual(res.status, "cache_verified")
        self.assertEqual(res.total_verified_chunks, 2)
        self.assertTrue(res.kv_ready_for_new_requests)
        self.assertFalse(res.safe_to_cutover)  # Controller retains decision
        self.assertEqual(res.sessions[0]["action"], "prefetch")
        self.assertEqual(res.sessions[0]["target_after"], 2)

    def test_migrate_sessions_idempotent_skip(self) -> None:
        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path == "/instances":
                return {
                    "instances": [
                        {"instance_id": "pod-src", "ip": "10.0.0.1"},
                        {"instance_id": "pod-dst", "ip": "10.0.0.2"},
                    ]
                }
            if path == "/directory/lookup":
                # Both source and target already have all 2 chunks
                return {
                    "results": [
                        {
                            "placements": [
                                {"instance_id": "pod-src", "tier": "l1"},
                                {"instance_id": "pod-dst", "tier": "l1"},
                            ]
                        },
                        {
                            "placements": [
                                {"instance_id": "pod-src", "tier": "l1"},
                                {"instance_id": "pod-dst", "tier": "l1"},
                            ]
                        },
                    ]
                }
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)

        res = self.migrator.migrate_sessions(
            source_pod="pod-src",
            target_pod="pod-dst",
            sessions=[self.session],
            execute=True,
        )

        self.assertEqual(res.status, "cache_verified")
        self.assertEqual(res.sessions[0]["action"], "already_present")

    def test_load_sessions_from_file(self) -> None:
        with tempfile.NamedTemporaryFile("w+", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "version": 1,
                    "sessions": [
                        {
                            "ue_id": "UE-REG-1",
                            "cache_model": "qwen-4b",
                            "tokens": list(range(256)),
                            "chunk_size": 256,
                        }
                    ],
                },
                f,
            )
            f.flush()
            temp_path = f.name

        try:
            loaded = self.migrator.load_sessions(temp_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].ue_id, "UE-REG-1")
            self.assertEqual(loaded[0].expected_chunks, 1)
        finally:
            Path(temp_path).unlink(missing_ok=True)


class TestK8sKVOrchestration(unittest.TestCase):
    """Test suite for KubernetesPlacementClient KV migration orchestration."""

    def setUp(self) -> None:
        self.workload = Workload(
            name="vllm-edge-inference",
            namespace="services",
            requests=ResourceVector(cpu=2.0, ram=4.0, gpu=1.0, vram=4.0),
        )

    def test_default_lmcache_settings_enabled_is_true(self) -> None:
        default_settings = LMCacheSettings()
        self.assertTrue(default_settings.enabled)

    def test_dry_run_migrate_deployment_with_kv(self) -> None:
        settings = KubernetesSettings(default_namespace="services", dry_run=True)
        migrator = LMCacheKVMigrator(settings=LMCacheSettings(enabled=True))
        client = KubernetesPlacementClient(settings=settings, kv_migrator=migrator)

        result = client.migrate_deployment_with_kv(
            deployment_name="vllm-edge-inference",
            source_node="gnb-2",
            target_node="gnb-3",
        )

        self.assertTrue(result.success)
        self.assertTrue(result.dry_run)
        self.assertEqual(result.mechanism, "lmcache-kv-migration")
        self.assertIn("Migrated 'services/vllm-edge-inference'", result.message)

    def test_live_mode_migrate_deployment_with_kv_orchestration(self) -> None:
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        src_pod = MagicMock()
        src_pod.metadata.name = "vllm-pod-src"
        src_pod.metadata.deletion_timestamp = None
        src_pod.spec.node_name = "gnb-2"
        src_pod.status.phase = "Running"

        dst_pod = MagicMock()
        dst_pod.metadata.name = "vllm-pod-dst"
        dst_pod.metadata.deletion_timestamp = None
        dst_pod.spec.node_name = "gnb-3"
        dst_pod.status.phase = "Running"
        dst_pod.status.pod_ip = "172.16.10.99"
        ready_cond = MagicMock()
        ready_cond.type = "Ready"
        ready_cond.status = "True"
        dst_pod.status.conditions = [ready_cond]

        mock_core_v1.list_namespaced_pod.return_value.items = [src_pod, dst_pod]

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        migrator = LMCacheKVMigrator(settings=LMCacheSettings(enabled=True))
        migrator.warmup_pod_heartbeat = MagicMock(return_value=True)
        migrator.is_instance_registered = MagicMock(return_value=True)
        migrator.migrate_sessions = MagicMock(
            return_value=KVMigrationResult(
                migration_id="mig-test",
                status="cache_verified",
                source_pod="vllm-pod-src",
                target_pod="vllm-pod-dst",
                total_expected_chunks=4,
                total_verified_chunks=4,
                estimated_prefix_mib=18.0,
                migration_wall_ms=150.0,
                kv_ready_for_new_requests=True,
            )
        )

        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
            kv_migrator=migrator,
        )
        client._connected = True

        res = client.migrate_deployment_with_kv(
            deployment_name="vllm-edge-inference",
            source_node="gnb-2",
            target_node="gnb-3",
            namespace="services",
        )

        self.assertTrue(res.success)
        self.assertEqual(res.mechanism, "lmcache-kv-migration")
        self.assertIn("4 chunks verified", res.message)
        migrator.warmup_pod_heartbeat.assert_called_once_with("172.16.10.99")
        migrator.migrate_sessions.assert_called_once()
        mock_core_v1.delete_namespaced_pod.assert_called_once_with(
            name="vllm-pod-src", namespace="services"
        )

    def test_actuate_policy_decision_triggers_kv_migration_when_enabled(self) -> None:
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        current_dep = MagicMock()
        current_dep.spec.replicas = 1
        current_dep.spec.template.spec.node_selector = {"kubernetes.io/hostname": "gnb-2"}
        mock_apps_v1.read_namespaced_deployment.return_value = current_dep

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        migrator = LMCacheKVMigrator(settings=LMCacheSettings(enabled=True))

        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
            kv_migrator=migrator,
        )
        client._connected = True

        client.migrate_deployment_with_kv = MagicMock(
            return_value=KVMigrationResult(
                migration_id="mock-123",
                status="cache_verified",
                source_pod="pod-src",
                target_pod="pod-dst",
            )
        )
        from orchestrator.k8s_client import ActuationResult
        client.migrate_deployment_with_kv = MagicMock(
            return_value=ActuationResult(
                success=True,
                workload_name=self.workload.name,
                namespace="services",
                target_node="gnb-3",
                mechanism="lmcache-kv-migration",
                dry_run=False,
                message="Successfully migrated with LMCache",
            )
        )

        result = client.actuate_policy_decision(
            workload=self.workload,
            target_replicas=1,
            target_nodes=["gnb-3"],
            scale_direction="NONE",
        )

        self.assertTrue(result.success)
        self.assertEqual(result.mechanism, "lmcache-kv-migration")
        client.migrate_deployment_with_kv.assert_called_once_with(
            deployment_name="vllm-edge-inference",
            source_node="gnb-2",
            target_node="gnb-3",
            namespace="services",
        )


if __name__ == "__main__":
    unittest.main()
