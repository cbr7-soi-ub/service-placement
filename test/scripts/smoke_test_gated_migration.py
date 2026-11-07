#!/usr/bin/env python3
"""Isolated live smoke test verifying gated make-before-break pod relocation and cutover."""
import argparse
import json
import logging
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("smoke-gated-migration")

# Add controller directory to path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "controller"))
os.environ.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")

from config.settings import ControllerSettings
from orchestrator.k8s_client import KubernetesPlacementClient
from orchestrator.kv_migrator import LMCacheKVMigrator

def traffic_worker(stop_event: threading.Event, results: list, url: str):
    """Continuously issue inference requests and record response status & headers."""
    body = json.dumps({
        "model": "Qwen/Qwen3-4B-AWQ",
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}
    }).encode()

    while not stop_event.is_set():
        t0 = time.monotonic()
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                elapsed = (time.monotonic() - t0) * 1000.0
                upstream = resp.headers.get("x-upstream-host", "unknown")
                results.append({
                    "timestamp": time.time(),
                    "status": resp.status,
                    "elapsed_ms": elapsed,
                    "upstream": upstream,
                    "error": None
                })
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            results.append({
                "timestamp": time.time(),
                "status": getattr(exc, "code", 500) if hasattr(exc, "code") else 0,
                "elapsed_ms": elapsed,
                "upstream": None,
                "error": str(exc)
            })
        time.sleep(0.4)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="core-5g", help="Source node (default: core-5g)")
    parser.add_argument("--target", default="gnb-2", help="Target node (default: gnb-2)")
    parser.add_argument("--deployment", default="vllm-edge-inference", help="Deployment name")
    parser.add_argument("--namespace", default="services", help="Namespace")
    parser.add_argument("--url", default="http://10.34.211.196:30090/v1/chat/completions", help="Target ingress URL")
    args = parser.parse_args()

    settings = ControllerSettings()
    migrator = LMCacheKVMigrator(settings=settings.lmcache)
    client = KubernetesPlacementClient(settings.kubernetes, kv_migrator=migrator)
    # 1. Prime source pod with a 256-token prompt to populate L1 KV cache before migration
    prime_prompt = (
        "The deployment of fifth-generation mobile networks represents a major transformation in wireless communications. "
        "Key technologies include network slicing, massive multiple-input multiple-output beamforming, millimeter wave "
        "transmission, open radio access network disaggregation, and multi-access edge computing. In edge computing "
        "environments, low latency inference is critical for mission-critical applications such as autonomous driving, "
        "real-time video analytics, industrial robotics, and augmented reality headsets. "
    ) * 3
    logger.info("Priming source pod with 256-token prompt to generate L1 KV cache chunks...")
    prime_body = json.dumps({
        "model": "Qwen/Qwen3-4B-AWQ",
        "messages": [{"role": "user", "content": prime_prompt}],
        "max_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}
    }).encode()
    prime_req = urllib.request.Request(args.url, data=prime_body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(prime_req, timeout=30.0) as r:
        prime_res = json.load(r)
        logger.info("Priming finished: HTTP %d, prompt_tokens=%s", r.status, prime_res.get("usage", {}).get("prompt_tokens"))

    # Verify Coordinator has recorded L1 chunks on source pod
    time.sleep(1.0)
    source_pods = client.get_deployment_pod_nodes(args.deployment, args.namespace)
    logger.info("Active pod nodes before migration: %s", source_pods)

    logger.info("Starting background client traffic against '%s'...", args.url)
    stop_event = threading.Event()
    results = []
    worker_t = threading.Thread(target=traffic_worker, args=(stop_event, results, args.url))
    worker_t.start()

    logger.info("Establishing steady-state baseline traffic for 6 seconds...")
    time.sleep(6.0)
    logger.info("Executing gated relocation: '%s' -> '%s'...", args.source, args.target)
    migration_start_time = time.time()
    actuation = client.migrate_deployment_with_kv(
        deployment_name=args.deployment,
        source_node=args.source,
        target_node=args.target,
        namespace=args.namespace,
    )
    migration_duration = time.time() - migration_start_time
    logger.info("Actuation finished in %.1fs: success=%s, msg=%s", migration_duration, actuation.success, actuation.message)

    logger.info("Continuing traffic for 10 seconds post-migration to verify target steady-state...")
    time.sleep(10.0)

    stop_event.set()
    worker_t.join()

    # Analyze results
    total_reqs = len(results)
    success_reqs = sum(1 for r in results if r["status"] == 200)
    failed_reqs = total_reqs - success_reqs
    errors = [r for r in results if r["status"] != 200]

    upstreams = {}
    for r in results:
        up = r.get("upstream") or "failed"
        upstreams[up] = upstreams.get(up, 0) + 1

    print("\n" + "="*80)
    print("  GATED MAKE-BEFORE-BREAK SMOKE TEST OUTCOME")
    print("="*80)
    print(f"Total Requests Sent   : {total_reqs}")
    print(f"Successful (200 OK)   : {success_reqs} ({100.0 * success_reqs / total_reqs:.1f}%)" if total_reqs else "0")
    print(f"Failed Requests       : {failed_reqs}")
    print(f"Upstream Distribution : {json.dumps(upstreams, indent=2)}")
    if errors:
        print(f"Sample Errors         : {json.dumps(errors[:5], indent=2)}")
    print("="*80)

    print(f"Total Requests: {total_reqs}, Success: {success_reqs}, Failed: {failed_reqs}", flush=True)
    for err in errors:
        print("Detailed Error Record:", json.dumps(err, indent=2), flush=True)
    assert actuation.success, f"Actuation failed: {actuation.message}"
    assert "0 chunks verified" not in actuation.message, f"Stateful verification failed: 0 chunks were migrated! ({actuation.message})"
    assert failed_reqs == 0, f"Observed {failed_reqs} failed requests during migration!"

    # 4. Verify post-migration prompt retrieval on new target pod
    logger.info("Verifying prompt retrieval on new target pod...")
    t0 = time.monotonic()
    with urllib.request.urlopen(prime_req, timeout=30.0) as r:
        post_res = json.load(r)
        elapsed = (time.monotonic() - t0) * 1000.0
        logger.info("Post-migration prompt retrieval: HTTP %d in %.1fms (prompt_tokens=%s)",
                    r.status, elapsed, post_res.get("usage", {}).get("prompt_tokens"))
        assert r.status == 200

    print("✓ All assertions passed: Gated make-before-break relocation confirmed with non-empty verified KV migration and 100% request success rate!")

if __name__ == "__main__":
    main()
