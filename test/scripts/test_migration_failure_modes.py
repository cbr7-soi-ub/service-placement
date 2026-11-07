#!/usr/bin/env python3
"""Rigorous validation of stateful migration failure modes and replacement lifecycle.

Exercises:
1. Injected exception inside the REAL migrate_deployment_with_kv() method.
   Verifies: fail-closed rollback, target deletion, source survival, persisted
   failed annotations, and no auto-admission by a fresh client.
2. Controller crash mid-transfer: fresh client strictly refuses auto-admission
   of target pod while migration-status is in_progress.
3. Post-completion pod replacement: deleting a successfully migrated gated pod
   verifies that the replacement pod is automatically admitted upon ContainersReady.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("test-failure-modes")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "controller"))
os.environ.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")

from config.settings import ControllerSettings
from orchestrator.k8s_client import KubernetesPlacementClient
from orchestrator.kv_migrator import LMCacheKVMigrator

def get_active_pods(client, dep_name="vllm-edge-inference", ns="services"):
    return [
        p for p in client._core_v1.list_namespaced_pod(
            namespace=ns, label_selector=f"app={dep_name}"
        ).items
        if p.metadata.deletion_timestamp is None
    ]

def main():
    settings = ControllerSettings()
    migrator = LMCacheKVMigrator(settings=settings.lmcache)
    client = KubernetesPlacementClient(settings.kubernetes, kv_migrator=migrator)

    # Initial baseline check
    pods = get_active_pods(client)
    assert pods, "No active pod found"
    source_pod = pods[0].metadata.name
    source_node = pods[0].spec.node_name
    source_ip = pods[0].status.pod_ip
    logger.info("Baseline pod: '%s' (IP: %s) on node '%s'", source_pod, source_ip, source_node)

    # =========================================================================
    # TEST 1: Real Injected Exception inside migrate_deployment_with_kv()
    # =========================================================================
    logger.info("\n" + "="*80)
    logger.info("  TEST 1: Injected Exception inside migrate_deployment_with_kv()")
    logger.info("="*80)

    # Monkeypatch migrator to inject an exception during migrate_sessions
    faulty_migrator = LMCacheKVMigrator(settings=settings.lmcache)
    def mock_failing_migrate(*args, **kwargs):
        raise RuntimeError("INJECTED_P2P_NETWORK_FAILURE: connection reset by peer during chunk transfer")
    faulty_migrator.migrate_sessions = mock_failing_migrate

    target_node = "gnb-2" if source_node != "gnb-2" else "gnb-3"
    faulty_client = KubernetesPlacementClient(settings.kubernetes, kv_migrator=faulty_migrator)

    logger.info("Executing migrate_deployment_with_kv() with failing migrator: '%s' -> '%s'...", source_node, target_node)
    actuation = faulty_client.migrate_deployment_with_kv(
        deployment_name="vllm-edge-inference",
        source_node=source_node,
        target_node=target_node,
        namespace="services",
    )

    logger.info("Actuation outcome: success=%s, message=%s", actuation.success, actuation.message)
    assert not actuation.success, "Migration must fail closed on exception!"
    assert "INJECTED_P2P_NETWORK_FAILURE" in actuation.message, "Expected injected exception message in actuation result"

    # Verify persisted failed annotations in Kubernetes Deployment
    dep = client._apps_v1.read_namespaced_deployment(name="vllm-edge-inference", namespace="services")
    ann = dep.metadata.annotations or {}
    logger.info("Deployment annotations after failure: %s", json.dumps({k: v for k, v in ann.items() if "migration" in k}, indent=2))
    assert ann.get("services.5g-placement.io/migration-status") == "failed", f"Expected status='failed', got {ann.get('services.5g-placement.io/migration-status')}"
    assert ann.get("services.5g-placement.io/migration-target-node") == target_node, f"Expected target_node='{target_node}', got {ann.get('services.5g-placement.io/migration-target-node')}"

    # Verify target pod was deleted by rollback
    logger.info("Waiting for target pod on '%s' to finish terminating...", target_node)
    wait_dead = time.monotonic() + 30.0
    while time.monotonic() < wait_dead:
        current_pods = get_active_pods(client)
        if not any(p.spec.node_name == target_node for p in current_pods):
            break
        time.sleep(1.0)
    assert not any(p.spec.node_name == target_node for p in current_pods), f"Target pod on '{target_node}' must be deleted by rollback!"
    # Verify source pod survived and is still in Service Endpoints
    assert any(p.metadata.name == source_pod and p.spec.node_name == source_node for p in current_pods), "Source pod must survive failure!"
    ep = client._core_v1.read_namespaced_endpoints(name="vllm-service", namespace="services")
    addrs = [a.ip for s in ep.subsets or [] for a in s.addresses or []]
    assert source_ip in addrs, f"Source IP '{source_ip}' must remain in endpoints!"

    # Verify a fresh client refuses auto-admission
    fresh_client = KubernetesPlacementClient(settings.kubernetes)
    admitted = fresh_client.reconcile_readiness_gates("vllm-edge-inference", "services")
    assert not admitted, f"Fresh client must not auto-admit anything after failed migration, got: {admitted}"
    logger.info("✓ TEST 1 PASSED: Real exception handler failed closed, deleted target, preserved source, and persisted failed state.")

    # =========================================================================
    # TEST 2: Controller Crash / Restart Mid-Transfer
    # =========================================================================
    logger.info("\n" + "="*80)
    logger.info("  TEST 2: Controller Crash / Restart Mid-Transfer")
    logger.info("="*80)

    # Patch Deployment to simulate an in-progress rollout to target_node
    logger.info("Simulating active rollout to '%s' with migration-status='in_progress'...", target_node)
    client._patch_deployment(
        name="vllm-edge-inference",
        namespace="services",
        body={
            "metadata": {
                "annotations": {
                    "services.5g-placement.io/migration-status": "in_progress",
                    "services.5g-placement.io/migration-target-node": target_node,
                    "services.5g-placement.io/migration-source-node": source_node,
                }
            },
            "spec": {
                "replicas": 1,
                "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0}},
                "template": {
                    "spec": {
                        "nodeSelector": {"hardware-type": "gpu", "kubernetes.io/hostname": target_node},
                        "readinessGates": [{"conditionType": "services.5g-placement.io/kv-ready"}],
                    }
                }
            }
        }
    )

    # Wait for target pod to appear on target_node and reach ContainersReady
    logger.info("Waiting for target pod on '%s' to reach ContainersReady...", target_node)
    mid_target_pod = None
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        for p in get_active_pods(client):
            if p.spec.node_name == target_node and p.metadata.name != source_pod and p.metadata.deletion_timestamp is None:
                conditions = p.status.conditions or []
                if any(c.type == "ContainersReady" and c.status == "True" for c in conditions):
                    mid_target_pod = p.metadata.name
                    break
        if mid_target_pod:
            break
        time.sleep(1.0)

    assert mid_target_pod, f"Target pod on '{target_node}' failed reaching ContainersReady!"
    logger.info("Target pod '%s' reached ContainersReady=True. Readiness gate holds it unrouted (0/1).", mid_target_pod)

    # SIMULATE CONTROLLER RESTART: fresh client instance with clean memory
    logger.info("Simulating controller restart: creating fresh client instance...")
    crashed_client = KubernetesPlacementClient(settings.kubernetes)
    assert crashed_client._active_migration_target is None

    # Run reconciliation from crashed_client
    admitted = crashed_client.reconcile_readiness_gates("vllm-edge-inference", "services")
    logger.info("Reconciler output: %s", admitted)
    assert mid_target_pod not in admitted, f"CRITICAL: Unverified pod '{mid_target_pod}' was auto-admitted after restart!"

    # Verify target pod gate is still pending (Ready=False)
    p_check = crashed_client._core_v1.read_namespaced_pod(name=mid_target_pod, namespace="services")
    conditions = p_check.status.conditions or []
    assert not any(c.type == "Ready" and c.status == "True" for c in conditions), "Pod must not be Ready!"
    assert not any(c.type == "services.5g-placement.io/kv-ready" and c.status == "True" for c in conditions), "Gate must not be satisfied!"

    # Clean up simulation
    crashed_client._core_v1.delete_namespaced_pod(name=mid_target_pod, namespace="services")
    logger.info("Waiting for simulation pod '%s' to finish terminating...", mid_target_pod)
    wait_dead = time.monotonic() + 30.0
    while time.monotonic() < wait_dead:
        current_pods = get_active_pods(client)
        if not any(p.metadata.name == mid_target_pod for p in current_pods):
            break
        time.sleep(1.0)
    logger.info("✓ TEST 2 PASSED: Fresh controller refused auto-admission while migration-status='in_progress'.")

    # =========================================================================
    # TEST 3: Gated Replacement Pod Auto-Admission on Completed Rollout
    # =========================================================================
    logger.info("\n" + "="*80)
    logger.info("  TEST 3: Gated Replacement Pod Auto-Admission on Completed Rollout")
    logger.info("="*80)

    # Revert to clean baseline on source_node
    logger.info("Reverting deployment to baseline on '%s'...", source_node)
    client._patch_deployment(
        name="vllm-edge-inference",
        namespace="services",
        body={
            "metadata": {
                "annotations": {
                    "services.5g-placement.io/migration-status": "completed",
                    "services.5g-placement.io/migration-target-node": None,
                    "services.5g-placement.io/migration-source-node": None,
                }
            },
            "spec": {
                "replicas": 1,
                "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0}},
                "template": {
                    "spec": {
                        "nodeSelector": {"hardware-type": "gpu", "kubernetes.io/hostname": source_node},
                        "readinessGates": [{"conditionType": "services.5g-placement.io/kv-ready"}],
                    }
                }
            }
        }
    )

    # The running source pod needs auto-admission because template now has readinessGates
    time.sleep(2.0)
    admitted_base = client.reconcile_readiness_gates("vllm-edge-inference", "services")
    logger.info("Admitted baseline pod: %s", admitted_base)

    # Wait for source pod to be 1/1 Ready
    deadline = time.monotonic() + 60.0
    gated_pod_name = None
    while time.monotonic() < deadline:
        client.reconcile_readiness_gates("vllm-edge-inference", "services")
        for p in get_active_pods(client):
            if p.spec.node_name == source_node and p.metadata.deletion_timestamp is None:
                conditions = p.status.conditions or []
                if any(c.type == "Ready" and c.status == "True" for c in conditions):
                    gated_pod_name = p.metadata.name
                    break
        if gated_pod_name:
            break
        time.sleep(1.0)

    assert gated_pod_name, "Gated baseline pod failed reaching Ready!"
    logger.info("Verified active gated pod '%s' (Ready=True, 1/1 gates).", gated_pod_name)

    # NOW DELETE THIS GATED POD to simulate a crash/eviction of a completed rollout!
    logger.info("Deleting active gated pod '%s' to test replacement auto-admission...", gated_pod_name)
    client._core_v1.delete_namespaced_pod(name=gated_pod_name, namespace="services")

    # Monitor replacement pod: it MUST reach ContainersReady, get auto-admitted, and reach Ready=True
    replacement_name = None
    replacement_ready = False
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        # Controller reconciliation loop calls reconcile_readiness_gates()
        client.reconcile_readiness_gates("vllm-edge-inference", "services")
        for p in get_active_pods(client):
            if p.metadata.name != gated_pod_name and p.metadata.deletion_timestamp is None:
                replacement_name = p.metadata.name
                conditions = p.status.conditions or []
                c_ready = any(c.type == "ContainersReady" and c.status == "True" for c in conditions)
                gate_ok = any(c.type == "services.5g-placement.io/kv-ready" and c.status == "True" for c in conditions)
                is_ready = any(c.type == "Ready" and c.status == "True" for c in conditions)
                if is_ready:
                    replacement_ready = True
                    logger.info("Replacement pod '%s' reached Ready=True! (ContainersReady=%s, Gate=%s)",
                                replacement_name, c_ready, gate_ok)
                    break
        if replacement_ready:
            break
        time.sleep(1.0)

    assert replacement_ready, f"Replacement pod '{replacement_name}' failed reaching Ready=True!"
    logger.info("✓ TEST 3 PASSED: Replacement of a completed rollout was automatically admitted (Gate=True) without manual intervention!")

    print("\n" + "="*80)
    print("  ALL 3 VERIFICATION TESTS PASSED: STRICT VERIFICATION CANNOT BE BYPASSED")
    print("="*80)

if __name__ == "__main__":
    main()
