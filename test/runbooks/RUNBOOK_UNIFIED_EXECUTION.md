# Unified 5G MEC Benchmark Operations Runbook

**Primary Architecture:** Two-Tier 5G Placement Controller vs. Native Kubernetes GPU-HPA  
**Target Workload:** `vllm-edge-inference` (Qwen/Qwen3-4B-AWQ, `--max-num-seqs 7`)  
**Target Cluster Nodes:** `core-5g` (`10.34.211.140`), `gnb-2` (`10.34.211.196`), `gnb-3` (`10.34.210.3`)  
**Dedicated UERANSIM Client (NUC):** `yogarn@10.34.210.67` at `/home/yogarn/5g-placement-controller/test` (sudo password: `icnnumberone!`)

---

## 1. System Calibration Freeze

| Parameter | Configuration | Engineering Rationale |
| :--- | :--- | :--- |
| **vLLM Concurrency** | `--max-num-seqs 7` | 1:1 alignment with 7-UE ramp-up tiers (Tier 7 = 1 pod, Tier 14 = 2 pods, Tier 21 = 3 pods, Tier 28 = cluster ceiling overload). |
| **GPU Memory Util** | `0.40` (6.2 GB VRAM) | Ample KV-cache capacity for multi-turn sessions without GPU out-of-memory. |
| **Target SLOs** | TTFT = `1,000 ms`, RTT = `3,000 ms` | Strict interactive serving criteria. |
| **Baseline HPA Target** | `--gpu-target-util 70.0` | Scaling trigger: $70\% \times 1.10 = 77.0\%$. Accommodates memory-bound decode utilization. |
| **Routing Mode** | **Spillover Offloading** | Priority 0 Local GPU breakout, Priority 1 Cluster backhaul fallback. |

---

## 2. Step-by-Step Benchmark Execution (Spillover Hero Suite)

### Step 0: Ensure Envoy is in Spillover Mode
On `core-5g`:
```bash
ssh member@10.34.211.140 "cd ~/5g-placement-controller && ./telemetry/switch-envoy-mode.sh spillover"
```

---

### Step 1: Run Baseline (`gpu_hpa`, Native Kubernetes HPA)

1. **Clean Reset Deployment to 1 pod on `core-5g`:**
   ```bash
   ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s"
   ```

2. **Launch Controller in Baseline Mode (On `core-5g`):**
   ```bash
   ssh member@10.34.211.140 "cd ~/5g-placement-controller && nohup ./.venv/bin/python3 controller/main.py \
     --policy gpu_hpa \
     --gpu-target-util 70.0 \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_spillover/run_baseline/telemetry_baseline.jsonl \
     > /tmp/controller_baseline.log 2>&1 & echo \$!"
   ```

3. **Launch UERANSIM Workload Generator (On NUC `10.34.210.67`):**
   ```bash
   ssh yogarn@10.34.210.67 "cd /home/yogarn/5g-placement-controller/test && ./run_bench_spillover.sh baseline"
   ```
   *(Or directly via `echo icnnumberone! | sudo -S RESULTS_DIR=/home/yogarn/5g-placement-controller/test/results/unified_benchmark/envoy_spillover ./run_rampup_benchmark.sh baseline '7,14,21,28' 60 60 --use-envoy`)*

4. **Stop Controller & Sync Data (On `core-5g`):**
   ```bash
   ssh member@10.34.211.140 "pkill -f 'controller/main.py' || true"
   # Sync results from NUC to core-5g:
   ssh yogarn@10.34.210.67 "rsync -avz /home/yogarn/5g-placement-controller/test/results/unified_benchmark/envoy_spillover/run_baseline/ member@10.34.211.140:~/5g-placement-controller/test/results/unified_benchmark/envoy_spillover/run_baseline/"
   ```

---

### Step 2: Run Proposed Controller (`adaptive`, Hero Architecture)

1. **Clean Reset Deployment to 1 pod on `core-5g`:**
   ```bash
   ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s"
   ```

2. **Launch Proposed Controller (On `core-5g`):**
   ```bash
   ssh member@10.34.211.140 "cd ~/5g-placement-controller && nohup ./.venv/bin/python3 controller/main.py \
     --policy adaptive \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_spillover/run_proposed/telemetry_proposed.jsonl \
     > /tmp/controller_proposed.log 2>&1 & echo \$!"
   ```

3. **Launch UERANSIM Workload Generator (On NUC `10.34.210.67`):**
   ```bash
   ssh yogarn@10.34.210.67 "cd /home/yogarn/5g-placement-controller/test && ./run_bench_spillover.sh proposed"
   ```

4. **Stop Controller & Sync Data (On `core-5g`):**
   ```bash
   ssh member@10.34.211.140 "pkill -f 'controller/main.py' || true"
   # Sync results from NUC to core-5g:
   ssh yogarn@10.34.210.67 "rsync -avz /home/yogarn/5g-placement-controller/test/results/unified_benchmark/envoy_spillover/run_proposed/ member@10.34.211.140:~/5g-placement-controller/test/results/unified_benchmark/envoy_spillover/run_proposed/"
   ```

---

### Step 3: Plotting & Results Analysis (On `core-5g`)

Execute the 4 plotting scripts:
```bash
ssh member@10.34.211.140 "cd ~/5g-placement-controller && \
  EXP_DIR='/home/member/5g-placement-controller/test/results/unified_benchmark/envoy_spillover' && \
  ./.venv/bin/python3 test/scripts/legacy_plotters/plot_rampup_scalability.py --results-dir \"\${EXP_DIR}\" && \
  ./.venv/bin/python3 test/scripts/legacy_plotters/plot_locality_network_and_placement.py --results-dir \"\${EXP_DIR}\" && \
  ./.venv/bin/python3 test/scripts/legacy_plotters/plot_goodput_and_fairness.py --results-dir \"\${EXP_DIR}\" && \
  ./.venv/bin/python3 test/scripts/legacy_plotters/plot_telemetry_resource_usage.py --results-dir \"\${EXP_DIR}\""
```
