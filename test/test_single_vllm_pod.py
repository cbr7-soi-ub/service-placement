#!/usr/bin/env python3
"""Single-run latency tester for specified vLLM pods in 5G MEC testbed.

Measures precise client-side round-trip time (RTT), time-to-first-token (TTFT),
and parses internal vLLM execution metrics (queue time, generation time, tokens/s).

Usage examples:
  # 1. Auto-discover active vLLM pod and run single test
  python3 test/test_single_vllm_pod.py

  # 2. Target specific pod by name
  python3 test/test_single_vllm_pod.py --pod vllm-edge-inference-5558696898-mctqg

  # 3. Target pod on a specific node (e.g., gnb-2 or gnb-3)
  python3 test/test_single_vllm_pod.py --node gnb-2

  # 4. Target direct Pod IP or NodePort URL
  python3 test/test_single_vllm_pod.py --ip 172.16.20.79
  python3 test/test_single_vllm_pod.py --url http://10.34.211.196:30090/v1/chat/completions

  # 5. Streaming mode (exact client SSE TTFT)
  python3 test/test_single_vllm_pod.py --node gnb-2 --stream

  # 6. Raw metric output for bash integration / scripting
  RTT=$(python3 test/test_single_vllm_pod.py --node gnb-2 --raw)
  echo "Measured RTT: ${RTT} ms"

  # 7. JSON output format
  python3 test/test_single_vllm_pod.py --node gnb-2 --json
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_NAMESPACE = "services"
DEFAULT_POD_LABEL = "app=vllm-edge-inference"
DEFAULT_MODEL = "Qwen/Qwen3-4B-AWQ"
DEFAULT_PROMPT = "Explain in one concise sentence the role of a 5G User Plane Function at the network edge."
DEFAULT_PORT = 8000
NODEPORT_DEFAULT = 30090

# Static topology map of physical 5G testbed nodes (allows running from UE machines without kubectl)
DEFAULT_NODE_MAP = {
    "gnb-2": "10.34.211.196",
    "gnb2": "10.34.211.196",
    "gnb-3": "10.34.211.197",
    "gnb3": "10.34.211.197",
    "gnb1": "10.34.211.157",
    "gnb-1": "10.34.211.157",
    "core-5g": "10.34.211.194",
    "core": "10.34.211.194",
    "ueransim": "10.34.7.38",
}


def get_k8s_vllm_pods(
    namespace: str = DEFAULT_NAMESPACE,
    label: str = DEFAULT_POD_LABEL,
    kubeconfig: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Discover running vLLM pods using kubectl if available."""
    cmd = ["kubectl"]
    if kubeconfig:
        cmd.extend(["--kubeconfig", kubeconfig])
    cmd.extend([
        "get", "pods",
        "-n", namespace,
        "-l", label,
        "-o", "json",
    ])
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=True,
        )
        data = json.loads(proc.stdout)
        pods = []
        for item in data.get("items", []):
            pod_name = item["metadata"]["name"]
            pod_ip = item.get("status", {}).get("podIP")
            node_name = item.get("spec", {}).get("nodeName")
            phase = item.get("status", {}).get("phase")

            # Check readiness
            container_statuses = item.get("status", {}).get("containerStatuses", [])
            ready = all(c.get("ready", False) for c in container_statuses) if container_statuses else False

            pods.append({
                "name": pod_name,
                "ip": pod_ip,
                "node": node_name,
                "phase": phase,
                "ready": ready,
            })
        return pods
    except Exception:
        # Expected when running from a client/UE machine without cluster credentials
        return []


def resolve_node_ip(node_name: str, kubeconfig: Optional[str] = None) -> Optional[str]:
    """Resolve physical internal IP of a Kubernetes node via static map or kubectl."""
    normalized = node_name.strip().lower()
    if normalized in DEFAULT_NODE_MAP:
        return DEFAULT_NODE_MAP[normalized]

    cmd = ["kubectl"]
    if kubeconfig:
        cmd.extend(["--kubeconfig", kubeconfig])
    cmd.extend([
        "get", "node", node_name,
        "-o", "jsonpath={.status.addresses[?(@.type==\"InternalIP\")].address}",
    ])
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=True,
        )
        ip = proc.stdout.strip()
        return ip if ip else None
    except Exception:
        return None


def resolve_target(args: argparse.Namespace) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Resolve the target HTTP chat completions URL and associated metadata."""
    if args.url:
        return args.url, {"source": "direct_url", "url": args.url}

    if args.ip:
        # Default to NodePort 30090 if IP looks like a node IP, or port 8000 for pod IP
        default_port = NODEPORT_DEFAULT if args.ip in DEFAULT_NODE_MAP.values() or args.via_nodeport else DEFAULT_PORT
        port = args.port or default_port
        url = f"http://{args.ip}:{port}/v1/chat/completions"
        return url, {"source": "direct_ip", "ip": args.ip, "port": port}

    # Discover pods from cluster if kubectl is present
    pods = get_k8s_vllm_pods(args.namespace, kubeconfig=args.kubeconfig)

    if args.list_pods:
        if not pods:
            print(f"\n[!] Unable to query Kubernetes API directly (no pods returned).")
            print(f"Known testbed nodes accessible via NodePort (:{NODEPORT_DEFAULT}):")
            for node, ip in DEFAULT_NODE_MAP.items():
                print(f"  {node:<12} -> http://{ip}:{NODEPORT_DEFAULT}/v1/chat/completions")
            sys.exit(0)

        print(f"\nDiscovered vLLM pods in namespace '{args.namespace}':")
        print(f"{'NAME':<40} {'NODE':<12} {'POD IP':<16} {'READY':<8} {'PHASE'}")
        print("-" * 85)
        for p in pods:
            print(f"{p['name']:<40} {str(p['node']):<12} {str(p['ip']):<16} {str(p['ready']):<8} {p['phase']}")
        sys.exit(0)

    # 1. Target by Node (Primary mode for 5G UE testing via NodePort)
    if args.node:
        node_ip = resolve_node_ip(args.node, args.kubeconfig)
        if not node_ip:
            raise RuntimeError(
                f"Unknown node '{args.node}'. Known nodes are: {list(DEFAULT_NODE_MAP.keys())}. "
                f"Or pass --ip or --url directly."
            )

        # In 5G MEC, external UEs connect via NodePort on the node's physical IP
        port = args.port or NODEPORT_DEFAULT
        url = f"http://{node_ip}:{port}/v1/chat/completions"
        matched_pod = next((p["name"] for p in pods if p.get("node") == args.node and p.get("ready")), None)
        return url, {
            "source": "node_endpoint",
            "node": args.node,
            "node_ip": node_ip,
            "port": port,
            "pod": matched_pod,
            "mode": "nodeport",
        }

    # 2. Target by Pod Name
    if args.pod:
        target_pod = None
        for p in pods:
            if p["name"] == args.pod or args.pod in p["name"]:
                target_pod = p
                break

        if target_pod:
            # If running with --via-nodeport or if user requested node routing
            if args.via_nodeport and target_pod.get("node"):
                node_ip = resolve_node_ip(target_pod["node"], args.kubeconfig)
                if node_ip:
                    url = f"http://{node_ip}:{NODEPORT_DEFAULT}/v1/chat/completions"
                    return url, {"pod": target_pod["name"], "node": target_pod["node"], "ip": node_ip, "mode": "nodeport"}

            pod_ip = target_pod.get("ip")
            if pod_ip:
                port = args.port or DEFAULT_PORT
                url = f"http://{pod_ip}:{port}/v1/chat/completions"
                return url, {"pod": target_pod["name"], "node": target_pod.get("node"), "pod_ip": pod_ip, "port": port}

        # If kubectl wasn't available or couldn't find the pod
        if not pods:
            raise RuntimeError(
                f"Cannot query pod '{args.pod}' because 'kubectl' is not available on this UE host.\n"
                f"Hint: Target by edge node instead: --node gnb-2 (or --node gnb-3)\n"
                f"      Or provide direct URL: --url http://10.34.211.196:30090/v1/chat/completions"
            )
        raise RuntimeError(f"No pod matching '{args.pod}' found in namespace '{args.namespace}'.")

    # 3. Default auto-discovery
    if pods:
        ready_pods = [p for p in pods if p.get("ready")]
        target_pod = ready_pods[0] if ready_pods else pods[0]
        if args.via_nodeport and target_pod.get("node"):
            node_ip = resolve_node_ip(target_pod["node"], args.kubeconfig)
            if node_ip:
                url = f"http://{node_ip}:{NODEPORT_DEFAULT}/v1/chat/completions"
                return url, {"pod": target_pod["name"], "node": target_pod["node"], "ip": node_ip, "mode": "nodeport"}

        pod_ip = target_pod.get("ip")
        if pod_ip:
            port = args.port or DEFAULT_PORT
            url = f"http://{pod_ip}:{port}/v1/chat/completions"
            return url, {"pod": target_pod["name"], "node": target_pod.get("node"), "pod_ip": pod_ip, "port": port}

    # 4. Fallback for standalone UE machine: default to gnb-2 NodePort
    fallback_node = "gnb-2"
    fallback_ip = DEFAULT_NODE_MAP[fallback_node]
    url = f"http://{fallback_ip}:{NODEPORT_DEFAULT}/v1/chat/completions"
    return url, {
        "source": "fallback_edge_node",
        "node": fallback_node,
        "node_ip": fallback_ip,
        "port": NODEPORT_DEFAULT,
        "mode": "nodeport",
    }


def execute_non_streaming_run(
    url: str,
    payload: Dict[str, Any],
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Execute a single non-streaming HTTP POST request and record timing."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    port = parsed.port or 80
    path = parsed.path or "/v1/chat/completions"

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body_bytes)),
        "User-Agent": "5G-MEC-Latency-Probe/1.0",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
    
    t0_dispatch = time.perf_counter()
    conn.request("POST", path, body=body_bytes, headers=headers)
    
    # Wait for HTTP response headers
    response = conn.getresponse()
    t_first_byte = time.perf_counter()
    
    raw_resp_data = response.read()
    t_complete = time.perf_counter()
    conn.close()

    total_rtt_ms = (t_complete - t0_dispatch) * 1000.0
    ttfb_ms = (t_first_byte - t0_dispatch) * 1000.0

    status_code = response.status
    if status_code != 200:
        return {
            "status_code": status_code,
            "success": False,
            "client_rtt_ms": round(total_rtt_ms, 3),
            "client_ttfb_ms": round(ttfb_ms, 3),
            "error": f"HTTP {status_code}: {raw_resp_data.decode('utf-8', errors='replace')[:200]}",
        }

    try:
        resp_json = json.loads(raw_resp_data.decode("utf-8"))
    except Exception as exc:
        return {
            "status_code": status_code,
            "success": False,
            "client_rtt_ms": round(total_rtt_ms, 3),
            "error": f"JSON decode failed: {exc}",
        }

    # Extract metrics from vLLM per-request metrics
    vllm_metrics = resp_json.get("metrics") or {}
    usage = resp_json.get("usage") or {}

    choices = resp_json.get("choices", [])
    output_text = choices[0].get("message", {}).get("content", "") if choices else ""

    server_ttft_ms = vllm_metrics.get("time_to_first_token_ms")
    server_gen_ms = vllm_metrics.get("generation_time_ms")
    server_queue_ms = vllm_metrics.get("queue_time_ms")
    server_tps = vllm_metrics.get("tokens_per_second")

    # Estimate pure network transport overhead (difference between client RTT and server compute)
    net_overhead_ms = None
    if server_ttft_ms is not None and server_gen_ms is not None:
        server_total_compute_ms = server_ttft_ms + server_gen_ms
        net_overhead_ms = max(0.0, total_rtt_ms - server_total_compute_ms)

    completion_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)

    # Time per output token (TPOT)
    tpot_ms = (server_gen_ms / max(1, completion_tokens - 1)) if server_gen_ms and completion_tokens > 1 else None

    return {
        "status_code": status_code,
        "success": True,
        "mode": "non_streaming",
        "client_rtt_ms": round(total_rtt_ms, 3),
        "client_ttfb_ms": round(ttfb_ms, 3),
        "server_ttft_ms": round(server_ttft_ms, 3) if server_ttft_ms is not None else None,
        "server_gen_ms": round(server_gen_ms, 3) if server_gen_ms is not None else None,
        "server_queue_ms": round(server_queue_ms, 3) if server_queue_ms is not None else None,
        "server_tokens_per_sec": round(server_tps, 2) if server_tps is not None else None,
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "est_network_overhead_ms": round(net_overhead_ms, 3) if net_overhead_ms is not None else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "output_preview": output_text.strip().replace("\n", " ")[:120],
    }


def execute_streaming_run(
    url: str,
    payload: Dict[str, Any],
    timeout_sec: float = 60.0,
) -> Dict[str, Any]:
    """Execute a single streaming HTTP POST request to measure true client-side TTFT."""
    payload["stream"] = True

    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    port = parsed.port or 80
    path = parsed.path or "/v1/chat/completions"

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body_bytes)),
        "User-Agent": "5G-MEC-Latency-Probe/1.0",
    }

    conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
    
    t0_dispatch = time.perf_counter()
    conn.request("POST", path, body=body_bytes, headers=headers)
    
    response = conn.getresponse()
    if response.status != 200:
        err_msg = response.read().decode("utf-8", errors="replace")[:200]
        conn.close()
        return {
            "status_code": response.status,
            "success": False,
            "error": f"HTTP {response.status}: {err_msg}",
        }

    first_token_time: Optional[float] = None
    chunks_received = 0
    tokens_text = []

    # Stream chunks line by line
    while True:
        line = response.readline()
        if not line:
            break
        decoded = line.decode("utf-8").strip()
        if not decoded.startswith("data:"):
            continue
        data_str = decoded[len("data:"):].strip()
        if data_str == "[DONE]":
            break

        try:
            chunk = json.loads(data_str)
            choices = chunk.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    tokens_text.append(content)
                    chunks_received += 1
        except Exception:
            continue

    t_complete = time.perf_counter()
    conn.close()

    total_rtt_ms = (t_complete - t0_dispatch) * 1000.0
    client_ttft_ms = ((first_token_time - t0_dispatch) * 1000.0) if first_token_time else total_rtt_ms
    generation_window_ms = (t_complete - first_token_time) * 1000.0 if first_token_time else 0.0

    output_preview = "".join(tokens_text).strip().replace("\n", " ")[:120]

    return {
        "status_code": 200,
        "success": True,
        "mode": "streaming",
        "client_rtt_ms": round(total_rtt_ms, 3),
        "client_ttft_ms": round(client_ttft_ms, 3),
        "client_generation_ms": round(generation_window_ms, 3),
        "tokens_streamed": chunks_received,
        "tokens_per_sec": round((chunks_received / (generation_window_ms / 1000.0)), 2) if generation_window_ms > 0 else None,
        "output_preview": output_preview,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Execute a single test run on a specified vLLM pod and measure response time."
    )
    # Target selection
    target_group = parser.add_argument_group("Target Selection")
    target_group.add_argument("--pod", "-p", help="vLLM pod name or substring (e.g. vllm-edge-inference-...)")
    target_group.add_argument("--node", help="Target node name hosting the pod (e.g. gnb-2, gnb-3, core-5g)")
    target_group.add_argument("--ip", help="Direct IP of the target vLLM pod or host")
    target_group.add_argument("--port", type=int, help="Target port (default: 8000 for pod IP, 30090 for NodePort)")
    target_group.add_argument("--url", help="Direct full URL (e.g. http://172.16.20.79:8000/v1/chat/completions)")
    target_group.add_argument("--namespace", "-n", default=DEFAULT_NAMESPACE, help="K8s namespace (default: services)")
    target_group.add_argument("--kubeconfig", help="Path to kubeconfig file (optional, for remote cluster access)")
    target_group.add_argument("--via-nodeport", action="store_true", help="Access via NodePort (30090) instead of pod IP")
    target_group.add_argument("--list-pods", action="store_true", help="List discovered vLLM pods and exit")

    # Benchmark parameters
    bench_group = parser.add_argument_group("Benchmark Parameters")
    bench_group.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    bench_group.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt text to send")
    bench_group.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens (default: 32)")
    bench_group.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    bench_group.add_argument("--stream", action="store_true", help="Use streaming mode to capture exact client-side TTFT")
    bench_group.add_argument("--warmup", action="store_true", help="Perform 1 warm-up request prior to measured run")
    bench_group.add_argument("--timeout", type=float, default=60.0, help="Request timeout in seconds (default: 60)")

    # Output formatting
    out_group = parser.add_argument_group("Output Formatting")
    out_group.add_argument("--json", action="store_true", dest="json_output", help="Output results in JSON format")
    out_group.add_argument("--raw", action="store_true", help="Print only raw numerical value (ms) to stdout")
    out_group.add_argument(
        "--metric",
        choices=["rtt", "ttft", "gen", "queue", "network"],
        default="rtt",
        help="Specific metric to output when using --raw (default: rtt)",
    )

    args = parser.parse_args()

    # Resolve target URL and pod information
    try:
        url, meta = resolve_target(args)
    except Exception as exc:
        if args.raw:
            print("-1.0")
        elif args.json_output:
            print(json.dumps({"success": False, "error": str(exc)}))
        else:
            print(f"[ERROR] Could not resolve target: {exc}", file=sys.stderr)
        sys.exit(1)

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }

    # Optional warm-up
    warmup_res = None
    if args.warmup:
        if not args.raw and not args.json_output:
            print(f"[*] Executing warm-up request to {url} ...")
        warmup_payload = dict(payload)
        warmup_payload["max_tokens"] = 5
        warmup_res = execute_non_streaming_run(url, warmup_payload, timeout_sec=args.timeout)

    # Perform measured test run
    if args.stream:
        res = execute_streaming_run(url, payload, timeout_sec=args.timeout)
    else:
        res = execute_non_streaming_run(url, payload, timeout_sec=args.timeout)

    res["target_meta"] = meta
    res["target_url"] = url
    if warmup_res:
        res["warmup_rtt_ms"] = warmup_res.get("client_rtt_ms")

    # Format output
    if args.raw:
        if not res.get("success"):
            print("-1.0")
            sys.exit(1)
        val = -1.0
        if args.metric == "rtt":
            val = res.get("client_rtt_ms", -1.0)
        elif args.metric == "ttft":
            val = res.get("server_ttft_ms") or res.get("client_ttft_ms", -1.0)
        elif args.metric == "gen":
            val = res.get("server_gen_ms") or res.get("client_generation_ms", -1.0)
        elif args.metric == "queue":
            val = res.get("server_queue_ms", -1.0)
        elif args.metric == "network":
            val = res.get("est_network_overhead_ms", -1.0)
        print(f"{val:.3f}")
        return

    if args.json_output:
        print(json.dumps(res, indent=2))
        return

    # Human-readable formatted summary
    print("\n" + "=" * 70)
    print(f"{'5G MEC vLLM SINGLE-RUN LATENCY TEST':^70}")
    print("=" * 70)
    print(f"Target URL           : {url}")
    if meta.get("pod"):
        print(f"Target Pod           : {meta.get('pod')}")
    if meta.get("node"):
        print(f"Target Node          : {meta.get('node')}")
    if meta.get("pod_ip"):
        print(f"Pod IP               : {meta.get('pod_ip')}")
    print(f"Model                : {args.model}")
    print(f"Mode                 : {'Streaming (SSE)' if args.stream else 'Standard (JSON)'}")
    print(f"Prompt Tokens        : {res.get('prompt_tokens', 'N/A')}")
    print(f"Completion Tokens    : {res.get('completion_tokens', res.get('tokens_streamed', 'N/A'))}")
    print("-" * 70)

    if not res.get("success"):
        print(f"[FAIL] Request failed: {res.get('error')}")
        print("=" * 70 + "\n")
        sys.exit(1)

    print(f"Client End-to-End RTT: {res.get('client_rtt_ms'):>8.3f} ms  <-- TOTAL RESPONSE TIME")
    if args.stream:
        print(f"Client First-Token   : {res.get('client_ttft_ms'):>8.3f} ms  (TTFT)")
        print(f"Client Gen Window    : {res.get('client_generation_ms'):>8.3f} ms")
        if res.get("tokens_per_sec"):
            print(f"Streaming Throughput : {res.get('tokens_per_sec'):>8.2f} tokens/s")
    else:
        if res.get("server_ttft_ms") is not None:
            print(f"Server TTFT (vLLM)   : {res.get('server_ttft_ms'):>8.3f} ms")
        if res.get("server_queue_ms") is not None:
            print(f"Server Queue Time    : {res.get('server_queue_ms'):>8.3f} ms")
        if res.get("server_gen_ms") is not None:
            print(f"Server Generation    : {res.get('server_gen_ms'):>8.3f} ms")
        if res.get("tpot_ms") is not None:
            print(f"Time Per Output Token: {res.get('tpot_ms'):>8.3f} ms/token")
        if res.get("server_tokens_per_sec") is not None:
            print(f"Server Throughput    : {res.get('server_tokens_per_sec'):>8.2f} tokens/s")
        if res.get("est_network_overhead_ms") is not None:
            print(f"Est. Network Overhead: {res.get('est_network_overhead_ms'):>8.3f} ms  (RTT - Server Compute)")

    if warmup_res:
        print(f"Pre-warmup RTT       : {res.get('warmup_rtt_ms'):>8.3f} ms")

    print("-" * 70)
    print(f"Output Preview: \"{res.get('output_preview')}\"")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

