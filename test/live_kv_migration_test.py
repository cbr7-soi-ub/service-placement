#!/usr/bin/env python3
"""End-to-end helper to warm KV sessions and test live LMCache KV migration via the 5G MEC Controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "controller"))

from kubernetes import client, config
from orchestrator.kv_migrator import KVSession, LMCacheKVMigrator
from config.settings import KubernetesSettings, LMCacheSettings

DEFAULT_SESSIONS_FILE = REPO_ROOT / "controller" / "config" / "sessions.json"
DEFAULT_BULK_FILE = REPO_ROOT / "controller" / "config" / "sessions.json"


def http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 30.0,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_active_vllm_pod(core_v1: client.CoreV1Api, namespace: str, deployment: str):
    pods = core_v1.list_namespaced_pod(
        namespace=namespace, label_selector=f"app={deployment}"
    )
    for p in pods.items:
        if (
            p.metadata.deletion_timestamp is None
            and p.status.phase == "Running"
            and any(
                c.type == "Ready" and c.status == "True"
                for c in (p.status.conditions or [])
            )
        ):
            return p
    return None


def ensure_healthy_lmcache_worker(
    core_v1: client.CoreV1Api,
    namespace: str,
    deployment: str,
    timeout: float = 180.0,
):
    """Ensure the active vLLM pod has an active LMCache GPU worker context (restarts if reaped after >1h idle)."""
    pod = get_active_vllm_pod(core_v1, namespace, deployment)
    if pod is None:
        raise RuntimeError(f"No Ready pod found for deployment '{namespace}/{deployment}'.")

    pod_ip = pod.status.pod_ip
    pod_name = pod.metadata.name
    status = http_json(f"http://{pod_ip}:8080/status", timeout=5.0)
    tracked = status.get("worker_liveness", {}).get("tracked_instances", 0)
    if tracked > 0:
        return pod

    print(
        f"[!] Pod '{pod_name}' ({pod_ip}) has tracked_instances=0 (idle >1h worker reap). "
        "Restarting pod to re-register LMCache GPU worker..."
    )
    core_v1.delete_namespaced_pod(name=pod_name, namespace=namespace)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        new_pod = get_active_vllm_pod(core_v1, namespace, deployment)
        if new_pod is not None and new_pod.metadata.name != pod_name:
            print(
                f"[+] New source pod '{new_pod.metadata.name}' is Ready on node '{new_pod.spec.node_name}' ({new_pod.status.pod_ip})."
            )
            return new_pod
        time.sleep(2.0)
    raise TimeoutError("Timed out waiting for replacement vLLM pod to become Ready.")


def warm_and_register_sessions(
    pod_name: str,
    pod_ip: str,
    coordinator_url: str,
    sessions_out: Path,
    bulk_source: Path = DEFAULT_BULK_FILE,
) -> list[KVSession]:
    """Warm L1 KV cache on pod_ip for all UE sessions and write sessions.json."""
    raw = json.loads(bulk_source.read_text(encoding="utf-8"))
    source_sessions = raw.get("sessions", [])
    if not source_sessions:
        raise RuntimeError(f"No sessions found in {bulk_source}")

    models_resp = http_json(f"http://{pod_ip}:8000/v1/models")
    serving_model = models_resp["data"][0]["id"]
    migrator = LMCacheKVMigrator(
        settings=LMCacheSettings(enabled=True, coordinator_url=coordinator_url)
    )

    registered: list[dict] = []
    for item in source_sessions:
        ue_id = item["ue_id"]
        prompt = item.get("prompt")
        cache_model = item.get("cache_model") or serving_model
        chunk_size = int(item.get("chunk_size", 256))

        if not prompt:
            raise RuntimeError(f"Session {ue_id} in {bulk_source} is missing 'prompt'.")

        # 1. Warm vLLM + LMCache L1 cache on source pod
        http_json(
            f"http://{pod_ip}:8000/v1/completions",
            method="POST",
            payload={
                "model": serving_model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
            },
            timeout=60.0,
        )
        tokens = item.get("tokens")
        if not tokens:
            tok_resp = http_json(
                f"http://{pod_ip}:8000/tokenize",
                method="POST",
                payload={"model": serving_model, "prompt": prompt},
            )
            tokens = tok_resp["tokens"]

        expected_chunks = len(tokens) // chunk_size
        # Discover actual cache_model name registered in Coordinator
        pod_models = migrator.list_pod_models(pod_name)
        if pod_models and cache_model not in pod_models:
            cache_model = pod_models[0]

        l1_chunks = migrator.wait_for_target_l1(
            target_pod=pod_name,
            cache_model=cache_model,
            tokens=tokens,
            expected_chunks=expected_chunks,
            timeout=10.0,
        )
        print(
            f"  • Warmed {ue_id}: {len(tokens)} tokens -> {l1_chunks}/{expected_chunks} L1 chunks on '{pod_name}'"
        )
        registered.append(
            {
                "ue_id": ue_id,
                "cache_model": cache_model,
                "serving_model": serving_model,
                "chunk_size": chunk_size,
                "token_count": len(tokens),
                "expected_chunks": expected_chunks,
                "tokens": tokens,
                "prompt": prompt,
            }
        )

    out_payload = {
        "version": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_pod": pod_name,
        "session_count": len(registered),
        "sessions": registered,
    }
    sessions_out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[+] Wrote {len(registered)} warmed UE sessions to {sessions_out}")
    return [KVSession.from_dict(s) for s in registered]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Warm KV cache on source pod and run live LMCache KV migration test."
    )
    parser.add_argument("--namespace", default="services")
    parser.add_argument("--deployment", default="vllm-edge-inference")
    parser.add_argument(
        "--coordinator-url", default="http://172.16.10.28:9300"
    )
    parser.add_argument(
        "--sessions-file",
        type=Path,
        default=DEFAULT_SESSIONS_FILE,
    )
    parser.add_argument(
        "--target-node",
        default="gnb-3",
        help="Target GPU node to migrate to (e.g. 'gnb-3', 'gnb-2', 'core-5g')",
    )
    parser.add_argument(
        "--warm-only",
        action="store_true",
        help="Only warm the current source pod and update sessions.json without triggering migration",
    )
    args = parser.parse_args()

    k8s_settings = KubernetesSettings()
    config.load_kube_config(config_file=k8s_settings.kubeconfig_path)
    core_v1 = client.CoreV1Api()

    print("=== Step 1: Checking active vLLM pod & LMCache worker status ===")
    pod = ensure_healthy_lmcache_worker(core_v1, args.namespace, args.deployment)
    pod_name = pod.metadata.name
    pod_ip = pod.status.pod_ip
    source_node = pod.spec.node_name
    print(f"[+] Active source pod: {pod_name} on node '{source_node}' (IP: {pod_ip})")

    print("\n=== Step 2: Warming L1 KV cache on source pod & registering sessions ===")
    warm_and_register_sessions(
        pod_name=pod_name,
        pod_ip=pod_ip,
        coordinator_url=args.coordinator_url,
        sessions_out=args.sessions_file,
    )

    if args.warm_only:
        print(
            "\n[+] Warm-only complete! You can now trigger live migration via the controller:\n"
            f"    PYTHONPATH=controller .venv/bin/python3 controller/main.py --associated-gnb {args.target_node} --once"
        )
        return

    if source_node == args.target_node:
        alt_node = "gnb-2" if source_node != "gnb-2" else "gnb-3"
        print(
            f"[!] Source pod is already on '{source_node}'. Switching target-node to '{alt_node}'."
        )
        args.target_node = alt_node

    print(
        f"\n=== Step 3: Running 5G Placement Controller Live Migration ({source_node} -> {args.target_node}) ==="
    )
    cmd = [
        str(REPO_ROOT / ".venv" / "bin" / "python3"),
        str(REPO_ROOT / "controller" / "main.py"),
        "--associated-gnb",
        args.target_node,
        "--lmcache-registry",
        str(args.sessions_file),
        "--once",
    ]
    res = subprocess.run(cmd, env={"PYTHONPATH": str(REPO_ROOT / "controller")})
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()

