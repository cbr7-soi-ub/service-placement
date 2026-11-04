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

## 2. Definitive 2×3 Evaluation Matrix Execution Protocol

The evaluation encompasses three suites executed sequentially:
1. **Locality-Preferred Spillover (`envoy_spillover`):** Default / Hero System.
2. **Cluster Round-Robin (`envoy_roundrobin`):** Ablation Control isolating spatial placement.
3. **Strict Locality (`envoy_local`):** Siloed Edge testing queue collapse when backhaul cross-routing is disabled.

### Step 0: Pre-Run Directory Check, Archival & Routing Mode Setup

1. **Check & Archive Existing Experiment Directories (On `core-5g`, NUC, and Local):**
   Before starting any suite (`SUITE=envoy_spillover`, `envoy_roundrobin`, or `envoy_local`), check if the target directory already exists. If it contains prior run artifacts, archive it with a timestamp and create a fresh directory so `--telemetry-file` and `rsync` never mix runs:
   ```bash
   SUITE="envoy_local"   # Change to: envoy_spillover | envoy_roundrobin | envoy_local
   TS="$(date +%Y%m%d_%H%M%S)"

   # 1a. Remote core-5g (10.34.211.140)
   ssh member@10.34.211.140 "cd ~/5g-placement-controller/test/results && \
     if [ -d \"unified_benchmark/${SUITE}\" ] && [ -n \"\$(ls -A \"unified_benchmark/${SUITE}\" 2>/dev/null)\" ]; then \
       mkdir -p archive && mv \"unified_benchmark/${SUITE}\" \"archive/${TS}_${SUITE}\" && \
       echo \"[core-5g] Archived existing ${SUITE} -> archive/${TS}_${SUITE}\"; \
     fi && \
     mkdir -p \"unified_benchmark/${SUITE}/run_baseline\" \"unified_benchmark/${SUITE}/run_proposed\""

   # 1b. Remote UERANSIM NUC (10.34.210.67)
   ssh yogarn@10.34.210.67 "cd /home/yogarn/5g-placement-controller/test/results && \
     if [ -d \"unified_benchmark/${SUITE}\" ] && [ -n \"\$(ls -A \"unified_benchmark/${SUITE}\" 2>/dev/null)\" ]; then \
       mkdir -p archive && mv \"unified_benchmark/${SUITE}\" \"archive/${TS}_${SUITE}\" && \
       echo \"[NUC] Archived existing ${SUITE} -> archive/${TS}_${SUITE}\"; \
     fi && \
     mkdir -p \"unified_benchmark/${SUITE}/run_baseline\" \"unified_benchmark/${SUITE}/run_proposed\""

   # 1c. Local workstation
   if [ -d "test/results/unified_benchmark/${SUITE}" ] && [ -n "$(ls -A "test/results/unified_benchmark/${SUITE}" 2>/dev/null)" ]; then
     mkdir -p test/results/archive
     mv "test/results/unified_benchmark/${SUITE}" "test/results/archive/${TS}_${SUITE}"
     echo "[Local] Archived existing ${SUITE} -> test/results/archive/${TS}_${SUITE}"
   fi
   mkdir -p "test/results/unified_benchmark/${SUITE}/run_baseline" "test/results/unified_benchmark/${SUITE}/run_proposed"
   ```

2. **Apply Envoy Routing Mode on `core-5g`:**
   ```bash
   ssh member@10.34.211.140 "cd ~/5g-placement-controller && ./telemetry/switch-envoy-mode.sh <spillover | roundrobin | strict_local>"
   ```

---

### Step 1: Run Baseline (`gpu_hpa`, Native Kubernetes HPA)

1. **Clean Reset Deployment to 1 Pod (Wait for Full Pod Termination First):**
   - **For `spillover` and `roundrobin` (initial pod on `core-5g`):**
     ```bash
     ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && \
       kubectl -n services wait --for=delete pod -l app=vllm-edge-inference --timeout=120s && \
       kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && \
       kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s && \
       kubectl -n services get pods -l app=vllm-edge-inference -o wide"
     ```
   - **For `strict_local` (`envoy_local`) — Initial Edge Placement on `gnb-2` (Required for Fairness):**
     In `strict_local` mode, UPFs only route to node-local pods (`vllm-local` on `gnb-2` and `gnb-3`) and no UEs attach to `core-5g`. Deploying the initial pod on `core-5g` makes it completely unreachable by UEs and traps `gpu_hpa` at `0%` GPU utilization (`100%` 503 outage). Both Baseline and Proposed in `strict_local` MUST start with the initial 1 pod on edge node `gnb-2` (with `gnb-3` as secondary preference for scale-up):
     ```bash
     ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && \
       kubectl -n services wait --for=delete pod -l app=vllm-edge-inference --timeout=120s && \
       kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && \
       kubectl -n services patch deployment vllm-edge-inference --type='json' -p='[
         {\"op\":\"replace\",\"path\":\"/spec/template/spec/affinity/nodeAffinity/preferredDuringSchedulingIgnoredDuringExecution\",\"value\":[
           {\"weight\":100,\"preference\":{\"matchExpressions\":[{\"key\":\"kubernetes.io/hostname\",\"operator\":\"In\",\"values\":[\"gnb-2\"]}]}},
           {\"weight\":80,\"preference\":{\"matchExpressions\":[{\"key\":\"kubernetes.io/hostname\",\"operator\":\"In\",\"values\":[\"gnb-3\"]}]}}
         ]}
       ]' && \
       kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s && \
       kubectl -n services get pods -l app=vllm-edge-inference -o wide"
     ```
2. **Launch Controller in Baseline Mode (On `core-5g`):**
   ```bash
   ssh -f member@10.34.211.140 "cd ~/5g-placement-controller && nohup ./.venv/bin/python3 controller/main.py \
     --policy gpu_hpa \
     --gpu-target-util 70.0 \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_spillover/run_baseline/telemetry_baseline.jsonl \
     > /tmp/controller_baseline.log 2>&1 < /dev/null"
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

1. **Clean Reset Deployment to 1 Pod (Same Initial Node as Step 1.1):**
   - **For `spillover` and `roundrobin` (initial pod on `core-5g`):**
     ```bash
     ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && \
       kubectl -n services wait --for=delete pod -l app=vllm-edge-inference --timeout=120s && \
       kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && \
       kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s && \
       kubectl -n services get pods -l app=vllm-edge-inference -o wide"
     ```
   - **For `strict_local` (`envoy_local`, initial pod on `gnb-2`):**
     ```bash
     ssh member@10.34.211.140 "kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true && \
       kubectl -n services wait --for=delete pod -l app=vllm-edge-inference --timeout=120s && \
       kubectl apply -f ~/5g-placement-controller/vllm/02-vllm-lmcache-pod.yaml && \
       kubectl -n services patch deployment vllm-edge-inference --type='json' -p='[
         {\"op\":\"replace\",\"path\":\"/spec/template/spec/affinity/nodeAffinity/preferredDuringSchedulingIgnoredDuringExecution\",\"value\":[
           {\"weight\":100,\"preference\":{\"matchExpressions\":[{\"key\":\"kubernetes.io/hostname\",\"operator\":\"In\",\"values\":[\"gnb-2\"]}]}},
           {\"weight\":80,\"preference\":{\"matchExpressions\":[{\"key\":\"kubernetes.io/hostname\",\"operator\":\"In\",\"values\":[\"gnb-3\"]}]}}
         ]}
       ]' && \
       kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s && \
       kubectl -n services get pods -l app=vllm-edge-inference -o wide"
     ```
2. **Launch Proposed Controller (On `core-5g`):**
   ```bash
   ssh -f member@10.34.211.140 "cd ~/5g-placement-controller && nohup ./.venv/bin/python3 controller/main.py \
     --policy adaptive \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_spillover/run_proposed/telemetry_proposed.jsonl \
     > /tmp/controller_proposed.log 2>&1 < /dev/null"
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
