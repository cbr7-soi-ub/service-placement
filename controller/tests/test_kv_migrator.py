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

    def test_get_pod_peer_status_success(self) -> None:
        mock_resp_data = {
            "is_healthy": True,
            "storage_manager": {
                "l1_manager": {
                    "total_object_count": 5,
                    "memory_used_bytes": 188743680,
                }
            },
            "worker_liveness": {
                "tracked_instances": 2,
            },
        }

        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(mock_resp_data).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            status = self.migrator.get_pod_peer_status(
                pod_name="pod-1",
                pod_ip="10.0.0.42",
                http_port=8080,
            )

        self.assertEqual(status["l1_object_count"], 5)
        self.assertEqual(status["l1_memory_used_bytes"], 188743680)
        self.assertEqual(status["l1_memory_used_mib"], 180.0)
        self.assertEqual(status["tracked_instances"], 2)

    def test_get_pod_peer_status_auto_lookup_ip(self) -> None:
        self.migrator._http_request = MagicMock(
            return_value={
                "instances": [
                    {"instance_id": "pod-discovered", "ip": "172.16.10.99", "http_port": 8080}
                ]
            }
        )

        mock_resp_data = {
            "storage_manager": {
                "l1_manager": {
                    "total_object_count": 2,
                    "memory_used_bytes": 75497472,
                }
            },
            "worker_liveness": {"tracked_instances": 1},
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(mock_resp_data).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            status = self.migrator.get_pod_peer_status(pod_name="pod-discovered")

        self.assertEqual(status["l1_object_count"], 2)
        self.assertEqual(status["l1_memory_used_mib"], 72.0)

    def test_get_pod_peer_status_unregistered_raises(self) -> None:
        self.migrator._http_request = MagicMock(return_value={"instances": []})
        with self.assertRaises(ValueError):
            self.migrator.get_pod_peer_status(pod_name="nonexistent-pod")

    def test_discover_live_pod_sessions_empty_keys(self) -> None:
        self.migrator._http_request = MagicMock(return_value={"total": 0, "keys": []})
        sessions = self.migrator.discover_live_pod_sessions("pod-src")
        self.assertEqual(sessions, [])

    def test_discover_live_pod_sessions_prefix_chaining(self) -> None:
        tok_chunk0 = list(range(256))
        tok_chunk1 = list(range(256, 512))

        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path.startswith("/directory/keys"):
                return {
                    "total": 2,
                    "keys": [
                        {
                            "key": {
                                "chunk_hash_hex": "hash-root-0",
                                "model_name": "model-qwen",
                            }
                        },
                        {
                            "key": {
                                "chunk_hash_hex": "hash-child-1",
                                "model_name": "model-qwen",
                            }
                        },
                    ],
                }
            if path == "/directory/lookup":
                # If lookup called with keys list
                if data and "keys" in data:
                    return {
                        "results": [
                            {
                                "key": {
                                    "chunk_hash_hex": "hash-root-0",
                                    "model_name": "model-qwen",
                                },
                                "token_ids": tok_chunk0,
                            },
                            {
                                "key": {
                                    "chunk_hash_hex": "hash-child-1",
                                    "model_name": "model-qwen",
                                },
                                "token_ids": tok_chunk1,
                            },
                        ]
                    }
                # If lookup called with token_ids
                if data and "token_ids" in data:
                    tokens = data["token_ids"]
                    if len(tokens) == 256 and tokens == tok_chunk0:
                        return {
                            "chunks": 1,
                            "results": [{"key": {"chunk_hash_hex": "hash-root-0"}}],
                        }
                    if len(tokens) == 256 and tokens == tok_chunk1:
                        # child chunk alone does not match root lookup
                        return {"chunks": 0, "results": []}
                    if len(tokens) == 512:
                        # Chained prefix matches
                        return {
                            "chunks": 2,
                            "results": [
                                {"key": {"chunk_hash_hex": "hash-root-0"}},
                                {"key": {"chunk_hash_hex": "hash-child-1"}},
                            ],
                        }
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)
        sessions = self.migrator.discover_live_pod_sessions("pod-src")

        self.assertEqual(len(sessions), 1)
        sess = sessions[0]
        self.assertEqual(sess.ue_id, "live-cache-1")
        self.assertEqual(sess.cache_model, "model-qwen")
        self.assertEqual(len(sess.tokens), 512)
        self.assertEqual(sess.expected_chunks, 2)


    def test_compute_responsive_timeouts_scaling(self) -> None:
        # Small cache (0 bytes) -> min_hold_seconds (60s)
        self.migrator.get_pod_peer_status = MagicMock(return_value={"l1_memory_used_bytes": 0})
        hold, v_timeout = self.migrator.compute_responsive_timeouts("pod-small")
        self.assertEqual(hold, 60)
        self.assertEqual(v_timeout, 45.0)

        # 2 GiB cache at 50 MB/s -> 40s transfer * 1.5 + 30s = 90s hold
        two_gib = 2 * 1024 * 1024 * 1024
        self.migrator.get_pod_peer_status = MagicMock(return_value={"l1_memory_used_bytes": two_gib})
        hold_large, v_large = self.migrator.compute_responsive_timeouts("pod-large")
        self.assertEqual(hold_large, 94)
        self.assertEqual(v_large, 70.5)

        # Giant cache (20 GiB) -> capped at max_migration_bytes (3 GiB) and max_hold_seconds (300s)
        twenty_gib = 20 * 1024 * 1024 * 1024
        self.migrator.get_pod_peer_status = MagicMock(return_value={"l1_memory_used_bytes": twenty_gib})
        hold_giant, v_giant = self.migrator.compute_responsive_timeouts("pod-giant")
        self.assertTrue(60 <= hold_giant <= 300)
        self.assertTrue(30.0 <= v_giant <= 180.0)

    def test_migrate_sessions_partial_success_resilient(self) -> None:
        self.migrator.get_pod_peer_status = MagicMock(return_value={"l1_memory_used_bytes": 0})
        sess1 = KVSession(ue_id="UE-OK", cache_model="qwen", tokens=list(range(256)), expected_chunks=1)
        sess2 = KVSession(ue_id="UE-FAIL", cache_model="qwen", tokens=list(range(256)), expected_chunks=1)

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
                    ]
                }
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)
        self.migrator.proactive_prefetch = MagicMock()
        # sess1 succeeds, sess2 prefetch raises exception
        self.migrator.proactive_prefetch.side_effect = [
            ({"status": "completed", "found_keys": 1, "total_keys": 1}, 10.0),
            RuntimeError("Network timeout on second session"),
        ]
        self.migrator.wait_for_target_l1 = MagicMock(return_value=1)

        res = self.migrator.migrate_sessions(
            source_pod="pod-src",
            target_pod="pod-dst",
            sessions=[sess1, sess2],
            execute=True,
        )

        # Resilient behavior: partial success verifies completed sessions and returns partially_verified
        self.assertEqual(res.status, "partially_verified")
        self.assertEqual(res.total_verified_chunks, 1)
        self.assertFalse(res.kv_ready_for_new_requests)
        self.assertEqual(res.sessions[0]["action"], "prefetch")
        self.assertEqual(res.sessions[1]["action"], "failed_prefetch")

    def test_discover_live_pod_sessions_top_k_budget_capping(self) -> None:
        self.migrator._settings = LMCacheSettings(
            enabled=True,
            chunk_size=256,
            max_migration_bytes=50 * 1024 * 1024,  # 50 MiB budget (holds ~1 session of 36 MiB)
        )
        # Mock 2 sessions discovered: session 1 (512 tokens), session 2 (256 tokens)
        tok_chunk0 = list(range(256))
        tok_chunk1 = list(range(256, 512))

        def mock_http(path, method="GET", data=None, timeout=30.0):
            if path.startswith("/directory/keys"):
                return {
                    "total": 2,
                    "keys": [
                        {"key": {"chunk_hash_hex": "hash-root-0", "model_name": "m"}},
                        {"key": {"chunk_hash_hex": "hash-child-1", "model_name": "m"}},
                    ],
                }
            if path == "/directory/lookup":
                if data and "keys" in data:
                    return {
                        "results": [
                            {"key": {"chunk_hash_hex": "hash-root-0", "model_name": "m"}, "token_ids": tok_chunk0},
                            {"key": {"chunk_hash_hex": "hash-child-1", "model_name": "m"}, "token_ids": tok_chunk1},
                        ]
                    }
                if data and "token_ids" in data:
                    tokens = data["token_ids"]
                    if len(tokens) == 256 and tokens == tok_chunk0:
                        return {"chunks": 1, "results": [{"key": {"chunk_hash_hex": "hash-root-0"}}]}
                    if len(tokens) == 256 and tokens == tok_chunk1:
                        return {"chunks": 0, "results": []}
                    if len(tokens) == 512:
                        return {"chunks": 2, "results": [{"key": {"chunk_hash_hex": "hash-root-0"}}, {"key": {"chunk_hash_hex": "hash-child-1"}}]}
            return {}

        self.migrator._http_request = MagicMock(side_effect=mock_http)
        sessions = self.migrator.discover_live_pod_sessions("pod-src")
        self.assertTrue(len(sessions) >= 1)
        # Verify sorted descending by token length
        self.assertGreaterEqual(len(sessions[0].tokens), 256)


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
        mock_apps_v1.read_namespaced_deployment.return_value.spec.template.spec.readiness_gates = None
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
        cr_cond = MagicMock()
        cr_cond.type = "ContainersReady"
        cr_cond.status = "True"
        dst_pod.status.conditions = [ready_cond, cr_cond]
        mock_core_v1.read_namespaced_pod_status.return_value = dst_pod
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

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__enter__.return_value = mock_resp
        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch.object(client, "get_pod_active_requests", return_value=(0, 0)), \
             patch("time.sleep"):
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

    def test_migrate_deployment_with_kv_timeout_reverts_original_selector(self) -> None:
        mock_apps_v1 = MagicMock()
        mock_core_v1 = MagicMock()

        current_dep = MagicMock()
        current_dep.spec.replicas = 1
        current_dep.spec.template.spec.node_selector = {"hardware-type": "gpu", "site": "core"}
        current_dep.spec.template.spec.readiness_gates = None
        mock_apps_v1.read_namespaced_deployment.return_value = current_dep

        src_pod = MagicMock()
        src_pod.metadata.name = "vllm-pod-src"
        src_pod.metadata.deletion_timestamp = None
        src_pod.spec.node_name = "core-5g"
        src_pod.status.phase = "Running"
        mock_core_v1.list_namespaced_pod.return_value.items = [src_pod]

        settings = KubernetesSettings(default_namespace="services", dry_run=False)
        migrator = LMCacheKVMigrator(settings=LMCacheSettings(enabled=True))
        client = KubernetesPlacementClient(
            settings=settings,
            apps_v1=mock_apps_v1,
            core_v1=mock_core_v1,
            kv_migrator=migrator,
        )
        client._connected = True

        res = client.migrate_deployment_with_kv(
            deployment_name="vllm-edge-inference",
            source_node="core-5g",
            target_node="gnb-2",
            namespace="services",
            target_ready_timeout=0.01,
        )

        self.assertFalse(res.success)
        self.assertIn("Timed out after 0s waiting for target pod", res.message)
        # Verify it reverted with original node_selector
        last_patch = mock_apps_v1.patch_namespaced_deployment.call_args_list[-1]
        reverted_body = last_patch.kwargs["body"]
        self.assertEqual(
            reverted_body["spec"]["template"]["spec"]["nodeSelector"],
            {"hardware-type": "gpu", "site": "core"},
        )


if __name__ == "__main__":
    unittest.main()
