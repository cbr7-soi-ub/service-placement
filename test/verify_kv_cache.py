#!/usr/bin/env python3
"""Verify migrated L1 KV cache chunks on the active vLLM pod using relative repo paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "controller"))

from config.settings import KubernetesSettings, LMCacheSettings
from kubernetes import client, config
from orchestrator.kv_migrator import LMCacheKVMigrator


def main() -> None:
    default_lmcache = LMCacheSettings()
    parser = argparse.ArgumentParser(
        description="Verify L1 KV cache chunks on the currently running vLLM pod (no inference required)."
    )
    parser.add_argument("--namespace", default="services")
    parser.add_argument("--deployment", default="vllm-edge-inference")
    parser.add_argument("--target-pod", default=None, help="Pod name (auto-detected if omitted)")
    parser.add_argument(
        "--registry",
        default=default_lmcache.registry_path,
        help="Path to KV sessions JSON registry (default: controller/config/sessions.json)",
    )
    parser.add_argument(
        "--coordinator-url",
        default=default_lmcache.coordinator_url,
        help="LMCache Coordinator URL (default: http://172.16.10.28:9300)",
    )
    args = parser.parse_args()

    target_pod = args.target_pod
    target_node = "unknown"
    if not target_pod:
        k8s_settings = KubernetesSettings(default_namespace=args.namespace)
        config.load_kube_config(config_file=k8s_settings.kubeconfig_path)
        core_v1 = client.CoreV1Api()
        pods = core_v1.list_namespaced_pod(
            namespace=args.namespace, label_selector=f"app={args.deployment}"
        )
        for p in pods.items:
            if p.metadata.deletion_timestamp is None and p.status.phase == "Running":
                target_pod = p.metadata.name
                target_node = p.spec.node_name or "unknown"
                break

    if not target_pod:
        print("ERROR: No active vLLM pod found.", file=sys.stderr)
        sys.exit(1)

    migrator = LMCacheKVMigrator(
        settings=LMCacheSettings(
            enabled=True,
            coordinator_url=args.coordinator_url,
            registry_path=args.registry,
        )
    )
    sessions = migrator.load_sessions(args.registry)
    registered = migrator.is_instance_registered(target_pod)

    results = []
    all_ok = registered
    for s in sessions:
        chunks = migrator.count_pod_l1_chunks(
            pod_name=target_pod,
            cache_model=s.cache_model,
            tokens=s.tokens,
        )
        ok = chunks >= s.expected_chunks
        if not ok:
            all_ok = False
        results.append(
            {
                "ue_id": s.ue_id,
                "expected_chunks": s.expected_chunks,
                "target_l1_chunks": chunks,
                "verified": ok,
            }
        )

    summary = {
        "status": "cache_verified" if all_ok else "incomplete",
        "target_pod": target_pod,
        "node": target_node,
        "instance_registered": registered,
        "sessions": results,
    }
    print(json.dumps(summary, indent=2))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

