# Isolated Monitoring Stack for AI Workload Placement

This directory provides an independent monitoring stack designed specifically for **AI workload placement decision algorithms** in the 5G AI Edge testbed.

---
## Envoy round-robin routing

`configmaps/upf-envoy-mode-roundrobin.yaml` defines the `services/vllm-roundrobin-headless` Service and configures each UPF Envoy to discover the Ready `vllm-edge-inference` pod IPs through it. Envoy can then round-robin across individual pods rather than a single Kubernetes ClusterIP. Verify live Envoy cluster health and backend request counts after changing routing or replica count; a Ready Service alone does not prove request distribution. Switching UPF Envoy modes with `switch-envoy-mode.sh` restarts UPF pods and can interrupt 5G sessions.

---


## 1. Architectural Highlights

- **Complete Isolation**: Deployed in a dedicated namespace (`placement`). It runs separately from the existing Open5GS monitoring stack in `open5gs` to ensure zero service disruption.
- **Port Non-Collision**:
  | Service | Namespace | Container Port | NodePort | Notes |
  | :--- | :--- | :--- | :--- | :--- |
  | **Existing Prometheus** | `open5gs` | 9090 | `30909` | Open5GS 5G Core & UPF DNN stats |
  | **Existing Grafana** | `open5gs` | 3000 | `30030` | Core & Edge Traffic Dashboards |
  | **Placement Prometheus** | `placement` | 9090 | `30990` | Node Resource Monitoring for Placement |
  | **Placement Grafana** | `placement` | 3000 | `30031` | Placement Visualizer & Metrics |
  | **Node Exporter** | `placement` | 9100 | - | CPU, RAM, Disk, Host OS metrics |
  | **DCGM Exporter** | `placement` | 9400 | - | NVIDIA GPU & VRAM metrics |

---

## 2. Why Node Exporter + DCGM Exporter?

Standard Prometheus `node-exporter` collects host OS metrics (CPU cores, RAM usage, filesystem, network). However, **node-exporter does NOT natively export NVIDIA GPU or VRAM utilization**.

To solve this cleanly in a heterogeneous cluster where **some nodes have GPUs and some are CPU-only**:
1. **`node-exporter` (DaemonSet)**: Runs across **all** cluster nodes without restriction to collect CPU and Memory metrics.
2. **`dcgm-exporter` (DaemonSet)**: Uses node affinity to run **only** on nodes equipped with NVIDIA GPUs (nodes labeled `hardware-type=gpu` or `nvidia.com/gpu.present=true`). This prevents crashloops or driver errors on CPU-only nodes.

### Labeling GPU Nodes
Run the following command on your GPU-enabled nodes (e.g., edge or MEC node):
```bash
kubectl label nodes <your-gpu-node-name> hardware-type=gpu
```

---

## 3. Metrics & Calculations for Placement

The Prometheus ConfigMap (`03-prometheus.yaml`) comes pre-configured with **recording rules** that automatically calculate max capacities and estimated used quantities:

### CPU
- **Total Cores (Capacity)**:
  ```promql
  node:cpu_cores:total = count without(cpu, mode) (node_cpu_seconds_total{mode="idle"})
  ```
- **Instant Utilization (% - Change per 100ms)**:
  ```promql
  node:cpu_utilization:percent = (1 - avg without(cpu, mode) (irate(node_cpu_seconds_total{mode="idle"}[1s]))) * 100
  ```
- **Estimated Used Cores (Instant 100ms & 15s Avg)**:
  ```promql
  node:cpu_cores:used = (1 - avg without(cpu, mode) (irate(node_cpu_seconds_total{mode="idle"}[1s]))) * count without(cpu, mode) (node_cpu_seconds_total{mode="idle"})
  node:cpu_cores:used:avg15s = avg_over_time(node:cpu_cores:used[15s])
  node:cpu_utilization:percent:avg15s = avg_over_time(node:cpu_utilization:percent[15s])
  ```

### RAM (Memory)
- **Total Memory (GB)**:
  ```promql
  node:memory_gb:total = node_memory_MemTotal_bytes / (1024 * 1024 * 1024)
  ```
- **Memory Used (GB - Instant & 15s Avg)**:
  ```promql
  node:memory_gb:used = (node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / (1024 * 1024 * 1024)
  node:memory_gb:used:avg15s = avg_over_time(node:memory_gb:used[15s])
  ```
- **Memory Utilization (% - Instant & 15s Avg)**:
  ```promql
  node:memory_utilization:percent = ((node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / node_memory_MemTotal_bytes) * 100
  node:memory_utilization:percent:avg15s = avg_over_time(node:memory_utilization:percent[15s])
  ```

### GPU, CUDA & VRAM (from DCGM Exporter)
- **GPU Utilization (% - Instant & 15s Avg)**:
  ```promql
  node:gpu_utilization:percent = DCGM_FI_DEV_GPU_UTIL
  node:gpu_utilization:percent:avg15s = avg_over_time(DCGM_FI_DEV_GPU_UTIL[15s])
  ```
- **Total VRAM (GB)**:
  ```promql
  node:vram_gb:total = (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE) / 1024
  ```
- **Used VRAM (GB - Instant & 15s Avg)**:
  ```promql
  node:vram_gb:used = DCGM_FI_DEV_FB_USED / 1024
  node:vram_gb:used:avg15s = avg_over_time(node:vram_gb:used[15s])
  ```
- **VRAM Utilization (% - Instant & 15s Avg)**:
  ```promql
  node:vram_utilization:percent = (DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)) * 100
  node:vram_utilization:percent:avg15s = avg_over_time(node:vram_utilization:percent[15s])
  ```
- **Max CUDA Cores**:
  ```promql
  node:cuda_cores:total = count by (node, gpu, modelName) (DCGM_FI_DEV_GPU_UTIL) * 4608
  ```
- **Estimated Active CUDA Cores (Instant & 15s Avg)**:
  ```promql
  node:cuda_cores:used = (DCGM_FI_DEV_GPU_UTIL / 100) * 4608
  node:cuda_cores:used:avg15s = avg_over_time(node:cuda_cores:used[15s])
  ```
  *(For your detected RTX 5060 Ti nodes with 4,608 CUDA cores each).*

---

## 4. Manifest Files

```
placement/
├── 00-namespace.yaml      # Creates placement namespace
├── 01-node-exporter.yaml   # DaemonSet for CPU & RAM metrics across all nodes
├── 02-dcgm-exporter.yaml   # DaemonSet for GPU & VRAM metrics on GPU nodes
├── 03-prometheus.yaml      # Prometheus deployment, service, RBAC & recording rules
├── 04-grafana.yaml         # Grafana deployment, service, datasource & placement dashboard
└── README.md               # Architecture documentation and usage guide
```

---

## 5. Deployment Commands

Apply all manifests sequentially:

```bash
# 1. Create namespace
kubectl apply -f 00-namespace.yaml

# 2. Label any node that has an NVIDIA GPU
kubectl label nodes <edge-node-name> hardware-type=gpu

# 3. Deploy exporters
kubectl apply -f 01-node-exporter.yaml
kubectl apply -f 02-dcgm-exporter.yaml

# 4. Deploy Prometheus and Grafana
kubectl apply -f 03-prometheus.yaml
kubectl apply -f 04-grafana.yaml

# To reload updated configurations anytime:
kubectl apply -f 01-node-exporter.yaml
kubectl apply -f 02-dcgm-exporter.yaml
kubectl apply -f 03-prometheus.yaml
kubectl apply -f 04-grafana.yaml

kubectl rollout restart ds/node-exporter -n placement
kubectl rollout restart ds/dcgm-exporter -n placement
kubectl rollout restart deploy/placement-prometheus -n placement
kubectl rollout restart deploy/placement-grafana -n placement
```

Verify all 3 nodes are reporting:
```bash
# Check that 3 node-exporter pods and 2 dcgm-exporter pods are Running:
kubectl get pods -n placement -o wide

# Check Prometheus targets:
curl -s http://localhost:30990/api/v1/targets | grep -o '"node":"[^"]*"' | sort -u
```

Access Grafana dashboard at `http://<node-ip>:30031` (anonymous Admin access pre-configured).
Access Prometheus at `http://<node-ip>:30990`.

---

## 6. Querying from Placement Orchestrator (Python)

Your placement algorithm or AI orchestrator can query the Prometheus HTTP API directly:

```python
import requests

PROM_URL = "http://10.34.211.140:30990"  # Placement Prometheus NodePort

def get_node_metric(recording_rule):
    resp = requests.get(f"{PROM_URL}/api/v1/query", params={"query": recording_rule})
    results = resp.json()["data"]["result"]
    return {r["metric"].get("node", "unknown"): float(r["value"][1]) for r in results}

# Example usage in placement logic:
cpu_used = get_node_metric("node:cpu_cores:used")
cpu_total = get_node_metric("node:cpu_cores:total")
ram_used_gb = get_node_metric("node:memory_gb:used")
ram_total_gb = get_node_metric("node:memory_gb:total")
gpu_util = get_node_metric("node:gpu_utilization:percent")
vram_used_gb = get_node_metric("node:vram_gb:used")
vram_total_gb = get_node_metric("node:vram_gb:total")
```
