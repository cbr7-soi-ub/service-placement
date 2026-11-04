> [!WARNING]
> **DEPRECATED / SUPERSEDED:** This interim calibrated runbook has been subsumed into the unified benchmark execution framework. Please refer to **`test/runbooks/RUNBOOK_UNIFIED_EXECUTION.md`**.

# Runbook: Option A Calibrated HPA Round-Robin Benchmark (Tier 7 Alignment & Scaled HPA)

**Context & Motivation:**
In the initial Option A run, the Baseline (`gpu_hpa`) stayed stuck at 1 replica because the autoregressive decode phase was memory-bandwidth bound and peak GPU utilization reached 81.3% (below the default 80% + 10% tolerance = 88.0% threshold).
This calibrated experiment enforces a completely fair multi-pod scaling evaluation by:
1. **Setting `--max-num-seqs 7`:** Aligns 1 vLLM replica exactly to the 7-UE tier increment ($N \times 7$ alignment: 7 UEs = 1 pod capacity, 14 UEs = 2 pods, 21 UEs = 3 pods, 28 UEs = cluster ceiling overload).
2. **Setting `--gpu-target-util 70.0` for Baseline:** Scale-up threshold triggers at $70.0 \times 1.10 = 77.0\%$. Since GPU utilization under 14+ UEs reaches $\sim 80\%$, the Baseline HPA will now scale up to 2 and 3 replicas based on GPU utilization.
3. **Dedicated Output Directory:** Results are preserved in `test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/` without overwriting the previous run.

---

## 1. Directory Structure
- Server: `/home/member/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/`
  - `run_baseline/`: `requests_baseline_*.csv`, `telemetry_baseline.jsonl`, `unified_benchmark_summary.csv`
  - `run_proposed/`: `requests_proposed_*.csv`, `telemetry_proposed.jsonl`, `unified_benchmark_summary.csv`
- Laptop: `/home/yogarn/projects/lab/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/`

---

## 2. Step-by-Step Execution Guide

### Step 1: Pre-flight Reset
1. Verify Envoy UPF is in Round-Robin mode:
   ```bash
   ./telemetry/switch-envoy-mode.sh roundrobin
   ```
2. Reset deployment to 1 replica on `core-5g`:
   ```bash
   kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
   kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
   kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s
   ```

---

### Step 2: Run 1 — Baseline (`gpu_hpa`, Target 70% Util)
1. **On `core-5g`:** Launch controller in continuous loop mode:
   ```bash
   cd /home/member/5g-placement-controller
   ./.venv/bin/python3 controller/main.py \
     --policy gpu_hpa \
     --gpu-target-util 70.0 \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_baseline/telemetry_baseline.jsonl
   ```

2. **On UE Laptop (`nalaa`):**
   ```bash
   cd /home/yogarn/projects/lab/5g-placement-controller/test
   echo silentjeshwritespoem | sudo -S RESULTS_DIR=/home/yogarn/projects/lab/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa \
     ./run_rampup_benchmark.sh baseline "7,14,21,28" 60 60 --use-envoy
   ```

3. **Post-Run 1 Cleanup & Sync:**
   - Terminate baseline controller on `core-5g`.
   - Sync laptop results to server:
     ```bash
     rsync -avz /home/yogarn/projects/lab/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_baseline/ \
       member@10.34.211.140:~/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_baseline/
     ```

---

### Step 3: Run 2 — Proposed Controller (`adaptive`)
1. **Clean Reset Deployment to 1 pod on `core-5g`:**
   ```bash
   kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
   kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
   kubectl -n services wait --for=condition=Available deployment/vllm-edge-inference --timeout=180s
   ```

2. **On `core-5g`:** Launch proposed controller:
   ```bash
   cd /home/member/5g-placement-controller
   ./.venv/bin/python3 controller/main.py \
     --policy adaptive \
     --max-replicas 3 \
     --use-ttft \
     --slo-ms 1000.0 \
     --loop \
     --poll-interval 5.0 \
     --telemetry-file test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_proposed/telemetry_proposed.jsonl
   ```

3. **On UE Laptop (`nalaa`):**
   ```bash
   cd /home/yogarn/projects/lab/5g-placement-controller/test
   echo silentjeshwritespoem | sudo -S RESULTS_DIR=/home/yogarn/projects/lab/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa \
     ./run_rampup_benchmark.sh proposed "7,14,21,28" 60 60 --use-envoy
   ```

4. **Post-Run 2 Cleanup & Sync:**
   - Terminate proposed controller on `core-5g`.
   - Sync laptop results to server:
     ```bash
     rsync -avz /home/yogarn/projects/lab/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_proposed/ \
       member@10.34.211.140:~/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa/run_proposed/
     ```

---

### Step 4: Plotting & Comparative Evaluation
On `core-5g`:
```bash
cd /home/member/5g-placement-controller
EXP_DIR="/home/member/5g-placement-controller/test/results/unified_benchmark/envoy_roundrobin_calibrated_hpa"

./.venv/bin/python3 test/scripts/legacy_plotters/plot_rampup_scalability.py --results-dir "${EXP_DIR}"
./.venv/bin/python3 test/scripts/legacy_plotters/plot_locality_network_and_placement.py --results-dir "${EXP_DIR}"
./.venv/bin/python3 test/scripts/legacy_plotters/plot_goodput_and_fairness.py --results-dir "${EXP_DIR}"
./.venv/bin/python3 test/scripts/legacy_plotters/plot_telemetry_resource_usage.py --results-dir "${EXP_DIR}"
```
