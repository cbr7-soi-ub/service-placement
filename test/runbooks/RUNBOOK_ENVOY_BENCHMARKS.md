> [!WARNING]
> **DEPRECATED / SUPERSEDED:** This runbook contains legacy parameters and direct NodePort/Envoy routing commands that have been superseded. Please use the canonical **`test/runbooks/RUNBOOK_UNIFIED_EXECUTION.md`** for the definitive 2×3 evaluation matrix.

# 5G MEC UPF Envoy Benchmark Runbook
**Two Unified Testing Paradigms: Cluster Round-Robin vs. Locality-Preferred Spillover**

---

## 1. Architectural Overview & Why Test Through Envoy (`:30090`)

When UEs target the direct Kubernetes NodePort `30088`, traffic bypasses the UPF sidecars (`:30090`). Consequently:
- Grafana's UPF Response Time panels (`upf:response_time_ms:p90`) remain empty.
- The controller's primary Prometheus collector receives zero values and must rely on internal pod fallback metrics.

By routing all traffic through **Envoy (`:30090`) across all three sites (`core-5g`, `gnb-2`, `gnb-3`)**:
1. **Full Observability:** Every request is tagged with `x-serving-gnb` and `x-upf-site`. Prometheus records real-time P90/P50/Mean latency for each gNB cell and Core, and Grafana graphs display per-cell latency in real-time.
2. **Unified Data Plane:** Both Baseline (GPU-HPA) and Proposed (Adaptive) controllers are evaluated through the exact same proxy architecture.
3. **Switchable Modes:** Two modular YAML configurations manage all three UPFs (`core-5g`, `gnb-2`, `gnb-3`), allowing toggling between:
   - **Mode 1 (`roundrobin`):** Cluster-wide round-robin across all active vLLM pods (with full Grafana visibility).
   - **Mode 2 (`spillover`):** Locality-preferred breakout (Priority 0) with graceful cluster spillover (Priority 1) across the 5G backhaul.

---

## 2. One-Command Envoy Mode Switcher

Use the helper script on `core-5g` to switch between modes:

```bash
cd /home/member/5g-placement-controller

# Check current active mode and health
./telemetry/switch-envoy-mode.sh status

# Switch to Mode 1 (Cluster Round-Robin via Envoy)
./telemetry/switch-envoy-mode.sh roundrobin

# Switch to Mode 2 (Locality + Cluster Spillover via Envoy)
./telemetry/switch-envoy-mode.sh spillover
```

---

## 3. Experiment Suite 1: Envoy Cluster Round-Robin (`envoy_roundrobin`)

In this suite, Envoy distributes all requests across all active pods in a uniform round-robin pool, while recording per-gNB response times for Grafana.

### Step 1: Set Envoy to Round-Robin
```bash
./telemetry/switch-envoy-mode.sh roundrobin
```

### Step 2: Baseline Run (`gpu_hpa`, Max 3 Replicas)
**On `core-5g`:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/envoy_roundrobin/run_baseline

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide

# Start Baseline Controller
./.venv/bin/python3 controller/main.py \
  --policy gpu_hpa \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/envoy_roundrobin/run_baseline/telemetry_baseline.jsonl
```

**On UE Laptop:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/envoy_roundrobin" \
  ./run_rampup_benchmark.sh baseline "7,14,21,28" 60 90 \
  --use-envoy
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the baseline controller.)*

---

### Step 3: Proposed Run (`adaptive`, Max 3 Replicas)
**On `core-5g`:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/envoy_roundrobin/run_proposed

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide

# Start Proposed Controller
./.venv/bin/python3 controller/main.py \
  --policy adaptive \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/envoy_roundrobin/run_proposed/telemetry_proposed.jsonl
```

**On UE Laptop:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/envoy_roundrobin" \
  ./run_rampup_benchmark.sh proposed "7,14,21,28" 60 90 \
  --use-envoy
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the proposed controller.)*

---

## 4. Experiment Suite 2: Locality-Preferred with Cluster Spillover (`envoy_spillover`)

In this suite, Envoy executes on the node-local GPU whenever a pod is available (Priority 0). When no local pod exists (such as Baseline on `gnb-3`) or when local capacity saturates, Envoy spills over across the 5G backhaul (Priority 1).

### Step 1: Set Envoy to Spillover Mode
```bash
./telemetry/switch-envoy-mode.sh spillover
```

### Step 2: Baseline Run (`gpu_hpa`, Max 3 Replicas)
**On `core-5g`:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/envoy_spillover/run_baseline

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide

# Start Baseline Controller
./.venv/bin/python3 controller/main.py \
  --policy gpu_hpa \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/envoy_spillover/run_baseline/telemetry_baseline.jsonl
```

**On UE Laptop:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/envoy_spillover" \
  ./run_rampup_benchmark.sh baseline "7,14,21,28" 60 90 \
  --use-envoy
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the baseline controller.)*

---

### Step 3: Proposed Run (`adaptive`, Max 3 Replicas)
**On `core-5g`:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/envoy_spillover/run_proposed

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide

# Start Proposed Controller
./.venv/bin/python3 controller/main.py \
  --policy adaptive \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/envoy_spillover/run_proposed/telemetry_proposed.jsonl
```

**On UE Laptop:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/envoy_spillover" \
  ./run_rampup_benchmark.sh proposed "7,14,21,28" 60 90 \
  --use-envoy
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the proposed controller.)*

---

## 5. What to Watch on Grafana During the Tests

Open Grafana in your browser:
- URL: `http://10.34.211.140:30030` (or `30032` for DNS Research Grafana)
- **Key Panels:**
  1. **UPF Response Time (P90 / Mean / Avg 15s):** Displays live response times for `gnb-2` and `gnb-3`.
  2. **Active Requests by Node:** Shows in-flight concurrency at each edge site.
  3. **In Spillover Mode:** As UEs move from `gnb-2` (Phase T1 80:20) to `gnb-3` (Phase T4 10:90), observe how Baseline's `gnb-3` curve rises due to backhaul spillover, whereas Proposed remains low because a pod is deployed on `gnb-3`.

---

## 6. Post-Test Plotting & Audit

To plot either dataset once files are copied to `core-5g`:
```bash
# For Envoy Round-Robin:
./.venv/bin/python3 test/plot_rampup_scalability.py --results-dir test/results/unified_benchmark/envoy_roundrobin
./.venv/bin/python3 test/plot_telemetry_resource_usage.py --results-dir test/results/unified_benchmark/envoy_roundrobin

# For Envoy Spillover:
./.venv/bin/python3 test/plot_rampup_scalability.py --results-dir test/results/unified_benchmark/envoy_spillover
./.venv/bin/python3 test/plot_telemetry_resource_usage.py --results-dir test/results/unified_benchmark/envoy_spillover
```

