#!/usr/bin/env python3
"""Verify L1 KV cache metrics and Coordinator directory registration on running vLLM pods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "controller"))

from config.settings import KubernetesSettings, LMCacheSettings
from kubernetes import client, config
from orchestrator.kv_migrator import LMCacheKVMigrator


def main() -> None:
    default_lmcache = LMCacheSettings()
    parser = argparse.ArgumentParser(
        description="Inspect real L1 KV cache metrics across active vLLM edge inference pods."
    )
    parser.add_argument("--namespace", default="services", help="Kubernetes namespace (default: services)")
    parser.add_argument(
        "--deployment",
        default="vllm-edge-inference",
        help="Deployment name selector (default: vllm-edge-inference)",
    )
    parser.add_argument(
        "--coordinator-url",
        default=default_lmcache.coordinator_url,
        help=f"LMCache Coordinator URL (default: {default_lmcache.coordinator_url})",
    )
    args = parser.parse_args()

    k8s_settings = KubernetesSettings(default_namespace=args.namespace)
    try:
        if k8s_settings.in_cluster:
            config.load_incluster_config()
        elif k8s_settings.kubeconfig_path and Path(k8s_settings.kubeconfig_path).is_file():
            config.load_kube_config(config_file=k8s_settings.kubeconfig_path)
        else:
            config.load_kube_config()
    except Exception as k8s_err:
        print(f"ERROR: Could not load Kubernetes configuration: {k8s_err}", file=sys.stderr)
        sys.exit(1)

    core_v1 = client.CoreV1Api()
    try:
        pods = core_v1.list_namespaced_pod(
            namespace=args.namespace, label_selector=f"app={args.deployment}"
        )
    except Exception as list_err:
        print(f"ERROR: Failed listing pods in namespace '{args.namespace}': {list_err}", file=sys.stderr)
        sys.exit(1)

    migrator = LMCacheKVMigrator(
        settings=LMCacheSettings(enabled=True, coordinator_url=args.coordinator_url)
    )

    running_pods = [
        p
        for p in pods.items
        if p.metadata.deletion_timestamp is None
        and getattr(getattr(p, "status", None), "phase", None) == "Running"
    ]

    pod_reports = []
    for p in running_pods:
        pod_name = p.metadata.name
        pod_node = p.spec.node_name or "unknown"
        pod_ip = p.status.pod_ip or "unknown"

        # 1. Query pod peer server on port 8080
        l1_chunks = 0
        l1_memory_used_bytes = 0
        l1_memory_used_mib = 0.0
        tracked_instances = 0
        peer_reachable = False

        if pod_ip != "unknown":
            try:
                peer_status = migrator.get_pod_peer_status(pod_name=pod_name, pod_ip=pod_ip, http_port=8080)
                l1_chunks = peer_status.get("l1_object_count", 0)
                l1_memory_used_bytes = peer_status.get("l1_memory_used_bytes", 0)
                l1_memory_used_mib = peer_status.get("l1_memory_used_mib", 0.0)
                tracked_instances = peer_status.get("tracked_instances", 0)
                peer_reachable = True
            except Exception:
                pass

        # 2. Query Coordinator directory keys
        coordinator_chunks = 0
        coordinator_size_bytes = 0
        try:
            params = urllib.parse.urlencode({"instance_id": pod_name, "tier": "l1", "limit": 1000})
            coord_keys = migrator._http_request(f"/directory/keys?{params}", method="GET", timeout=5.0)
            coordinator_chunks = coord_keys.get("total", 0)
            for item in coord_keys.get("keys", []):
                for pl in item.get("placements", []):
                    if pl.get("instance_id") == pod_name and pl.get("tier") == "l1":
                        coordinator_size_bytes += int(pl.get("size_bytes", 0))
        except Exception:
            pass

        coord_size_mib = round(coordinator_size_bytes / 1048576.0, 3)
        effective_chunks = max(l1_chunks, coordinator_chunks)
        status_str = "cache_active" if effective_chunks > 0 else "cache_empty"

        pod_reports.append(
            {
                "pod_name": pod_name,
                "node": pod_node,
                "ip": pod_ip,
                "peer_reachable": peer_reachable,
                "l1_chunks": l1_chunks,
                "l1_memory_used_bytes": l1_memory_used_bytes,
                "l1_memory_used_mib": l1_memory_used_mib,
                "tracked_instances": tracked_instances,
                "coordinator_chunks": coordinator_chunks,
                "coordinator_size_bytes": coordinator_size_bytes,
                "coordinator_size_mib": coord_size_mib,
                "status": status_str,
            }
        )

    summary = {
        "status": "success" if pod_reports else "no_pods_found",
        "namespace": args.namespace,
        "coordinator_url": migrator.coordinator_url,
        "total_active_pods": len(pod_reports),
        "pods": pod_reports,
    }
    print(json.dumps(summary, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
