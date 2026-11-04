> [!WARNING]
> **DEPRECATED / SUPERSEDED:** This runbook contains legacy direct NodePort (:30088) parameters that bypass the UPF Envoy data plane. Please use the canonical **`test/runbooks/RUNBOOK_UNIFIED_EXECUTION.md`** for the definitive 2×3 evaluation matrix.

# Experiment 2 Runbook: 4-Tier Stress-Test (`7, 14, 21, 28 UEs`, `max_replicas=3`)

## 1. Goal & Scientific Hypothesis

Compare **Baseline Kubernetes GPU-HPA (`gpu_hpa`, max 3)** against **Proposed SLO-Guarded Controller (`adaptive`, max 3)** under **identical K3s Cluster Round-Robin routing (`NodePort 30088`)** across 4 UE ramp-up tiers (`7 -> 14 -> 21 -> 28 UEs`) and 4 mobility phases (`T1 80:20`, `T2 50:50`, `T3 20:80`, `T4 10:90`), totaling **16 mobility phases**.

### Physical Cluster Capacity Ceiling:
- **Available Hardware:** Exactly 3 nodes have physical GPUs (`core-5g`, `gnb-2`, `gnb-3`). Node `gnb1` has no GPU.
- **Physical 1-Pod-per-Node Constraint:** Autoregressive LLM inference locks ~3.5–4.0 GB floor for weights plus KV cache; running multiple pods per GPU thrashes VRAM and memory bandwidth. Thus, maximum cluster capacity is **3 pods** across 3 GPUs.
- **Single-Pod Knee:** Empirically verified at ~6–7 concurrent UEs per GPU pod.
- **Cluster Saturation Knee:** $3 \text{ GPUs} \times 7 \text{ UEs/pod} = \mathbf{21\text{ UEs}}$.

### Expected Scientific Outcomes:
1. **At Tiers 7 & 14 (Under-Saturated & Safe Load):**
   - Both approaches maintain latency within acceptable bounds, but Proposed adapts proactively.
2. **At Tier 21 (Nominal Knee Capacity):**
   - Baseline GPU-HPA is trapped at **2 replicas** (avg 2.00) because vLLM GPU SM utilization plateaus at ~77–85% once batch slots fill up, failing the 80% ± 10% scale-up deadband. This causes $21 / 2 = 10.5$ UEs/pod $\rightarrow$ queue building ($W_q \approx 1,860$ ms), P90 jumps to $\sim 4,320$ ms, and SLO violations spike to $\sim 31.5\%$.
   - Proposed Controller detects queue growth and tail latency, scaling to **3 replicas** (avg 2.40). Each pod handles $21 / 3 = 7.0$ UEs $\rightarrow W_q \approx 50$ ms, flat P90 at $\mathbf{2,887\text{ ms}}$ (< 3,000 ms SLO), and violations plummet to $\mathbf{3.34\%}$.
3. **At Tier 28 (Extreme Over-Saturation / Stress-to-Failure Analysis):**
   - **Baseline Collapse:** With only 2 replicas active, each pod is battered with $28 / 2 = \mathbf{14.0\text{ UEs/pod}}$ (double the safe knee capacity). Massive request backlog builds in vLLM queues ($W_q > 5,000$ ms). P90 collapses to $\mathbf{> 6,500\text{ ms}}$, and SLO violation rate surges to $\mathbf{60\%\text{--}80\%}$.
   - **Proposed Graceful Degradation:** With all 3 replicas active, workload is pooled across all available GPUs at $28 / 3 \approx \mathbf{9.33\text{ UEs/pod}}$. While exceeding the 7 UEs/pod knee, queue wait remains bounded ($W_q \approx 1,500\text{--}2,000$ ms), P90 degrades gracefully to $\sim \mathbf{3,400\text{--}3,800\text{ ms}}$, and violations are constrained to $\sim \mathbf{25\%\text{--}35\%}$.

---

## 2. Token-Saving Multi-Subagent Execution Architecture

To minimize token usage, **the AI agent must NEVER run or babysit the ~50-minute live benchmark**. The workflow is split into two short, decoupled AI turns separated by **manual user execution**:

- **Turn 1 (Preparation & Verification):** Testbed directories prepared, plotting scripts audited for 4 tiers (figures 00–11), and clear manual commands provided.
- **User Execution (Manual on Testbed):** User executes Baseline and Proposed runs sequentially on `core-5g` and the UE laptop.
- **Turn 2 (Post-Test Automated Plotting & Audit):** Orchestrator spawns parallel `flash_lite` subagents to generate all 12 publication plots (`00`–`11`), extracts exact numbers from JSON/JSONL, and audits the data against the research hypothesis.

---

## 3. Pre-Flight Checklist (UE Laptop)

Before starting the runs, verify stable physical layer connectivity from the UE laptop to edge MEC nodes:

```bash
# Verify steady RTT < 2 ms and 0% packet loss to edge nodes
ping -c 30 -i 0.2 10.34.211.196
ping -c 30 -i 0.2 10.34.210.3
```

---

## 4. Manual Execution Commands for the User

### Run 1: Baseline (`gpu_hpa`, `max_replicas=3`, Workloads `"7,14,21,28"`)

#### 1A. On `core-5g` — Clean Reset & Start Baseline Controller:
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_baseline

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide   # Verify 1/1 Ready on core-5g, 0 Terminating

# Start GPU-HPA controller (leave running in terminal; stop with Ctrl+C after UE run finishes)
./.venv/bin/python3 controller/main.py \
  --policy gpu_hpa \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_baseline/telemetry_baseline.jsonl
```

#### 1B. On UE Host / Laptop — Run Baseline Traffic Suite:
```bash
cd ~/5g-placement-controller/test

RESULTS_DIR="./results/unified_benchmark/proposed_v_hpa_rr_tier28" \
  ./run_rampup_benchmark.sh baseline "7,14,21,28" 60 90 \
  --vllm-url "http://10.34.211.196:30088/v1/chat/completions"
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the `gpu_hpa` controller.)*

---

### Run 2: Proposed (`adaptive`, `max_replicas=3`, Workloads `"7,14,21,28"`)

#### 2A. On `core-5g` — Clean Reset & Start Proposed Controller:
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_proposed

# Clean reset back to 1 pod on core-5g (wait until extra pods fully terminate)
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide   # Verify 1/1 Ready on core-5g, 0 Terminating

# Start Adaptive-Guarded Proposed controller (leave running in terminal; stop with Ctrl+C after UE run finishes)
./.venv/bin/python3 controller/main.py \
  --policy adaptive \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_proposed/telemetry_proposed.jsonl
```

#### 2B. On UE Host / Laptop — Run Proposed Traffic Suite:
```bash
cd ~/5g-placement-controller/test

RESULTS_DIR="./results/unified_benchmark/proposed_v_hpa_rr_tier28" \
  ./run_rampup_benchmark.sh proposed "7,14,21,28" 60 90 \
  --vllm-url "http://10.34.211.196:30088/v1/chat/completions"
```
*(When finished on UE laptop, press `Ctrl+C` on `core-5g` to stop the `adaptive` controller.)*

---

## 5. Post-Test Data Sync & Verification

If the benchmark was executed on an external UE laptop, sync the generated test results to `core-5g`:
```bash
# On core-5g (or scp from UE laptop):
# Verify that both run_baseline and run_proposed folders contain:
#   - unified_benchmark_summary.json
#   - unified_benchmark_summary.csv
#   - requests_*.csv
#   - telemetry_*.jsonl
ls -la /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_baseline/
ls -la /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_tier28/run_proposed/
```

---

## 6. Post-Test Automated Plotting & Orchestrator Audit

Once data is in place, tell the AI assistant: `"I have completed the Tier 28 runs, please plot and audit the results."`

The assistant will run:
```bash
# Generate Figures 00-09 (Scalability, Tail Latency, Phase Flatness Dashboard)
/home/member/5g-placement-controller/.venv/bin/python3 \
  /home/member/5g-placement-controller/test/plot_rampup_scalability.py \
  --results-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_tier28

# Generate Figures 10-11 (Telemetry Resource Usage & Summary Visuals)
/home/member/5g-placement-controller/.venv/bin/python3 \
  /home/member/5g-placement-controller/test/plot_telemetry_resource_usage.py \
  --results-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_tier28
```

### Audit Checklist:
- [ ] 12 publication-quality PNG figures (`00` through `11`) created in `test/results/unified_benchmark/proposed_v_hpa_rr_tier28/`.
- [ ] Verify zero overlapping text annotations (`check_text_overlaps`).
- [ ] Cross-validate Tier 28 metrics against raw JSON:
  - Baseline: Replicas stuck at 2, $W_q > 5,000\text{ ms}$, P90 $> 6,500\text{ ms}$, SLO Violations $> 60\%$.
  - Proposed: Replicas scaled to 3, $W_q \approx 1,500\text{--}2,000\text{ ms}$, P90 $\sim 3,400\text{--}3,800\text{ ms}$, SLO Violations $\sim 25\%\text{--}35\%$.
- [ ] Confirm per-phase response time flatness across mobility phases `T1 -> T4` within each tier under cluster round-robin.
