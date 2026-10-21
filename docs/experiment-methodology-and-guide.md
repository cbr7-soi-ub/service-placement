# 5G AI Edge: Experiment Methodology & Evaluation Guide

This guide details the redesigned measurement methodology, load generation harness, and switchable placement & scaling controller implemented in response to the architectural critique.

---

## 1. Resolution of Identified Measurement Flaws (Section 3)

| # | Critique Issue | Root Cause in Legacy Harness | Resolution in New Harness |
|---|---|---|---|
| **1** | **Impossible Latency Ordering** (`Client RTT < Envoy Latency`) | Legacy bash script executed uncoordinated background subshells with coarse non-monotonic timestamps and parsed asynchronous headers without connection binding. | Implemented streaming asynchronous client in Python (`test/sustained_load_test.py`) using `time.perf_counter()` monotonic timers bound to the single request lifecycle. Guarantees $TTFT \le RTT$ strictly for every request. |
| **2** | **Approximate / Inverted TTFT** ($P_{90} < P_{50}$) | Non-streaming `curl` was used, and JSON response bodies do not contain per-request TTFT; fallback values or histogram bucket scrape deltas caused inverted percentiles. | True client-side streaming (`"stream": true`): captures the exact millisecond arrival timestamp of the first SSE chunk (`data: {"choices": [{"delta": ...}]}`). |
| **3** | **Cold-Start / First-Stage Overhead** | Initial requests suffered from cold GPU memory allocation, CUDA kernel JIT, and ARP resolution. | Integrated automatic sequential warm-up phase (default: 5 requests) prior to Stage 1. Warm-up requests are recorded separately and excluded from steady-state statistics. |
| **4** | **Burst vs. Sustained Steady-State** | Bursts of 5–19s only measured static capacity because pods take $\sim 60\text{ s}$ ($T_{\text{startup}}$) to deploy. | Implemented sustained dwell times ($\ge 90\text{--}120\text{ s}$) with **steady-state tail isolation** (reporting metrics specifically over the final 40% of each stage). |
| **5** | **Arrival Process Mismatch** | Prior experiments fired all requests concurrently in one instant pulse. | Added dual-mode load generation: **Closed-Loop** ($N$ continuous concurrent workers) and **Open-Loop Poisson** ($\Delta t \sim \text{Exp}(\lambda)$), matching real-world 5G UE arrival models. |

---

## 2. Load Generator Harness (`test/sustained_load_test.py`)

### 2.1 Usage via UERANSIM (`nr-binder`)

Run via the provided helper script:
```bash
./ueransim/build/nr-binder <UE_IP> 5g-placement-controller/test/run-sustained-load.sh [OPTIONS]
```

### 2.2 Mode A: Closed-Loop Concurrency
Workers continuously issue requests; as soon as one completes, the next is issued:
```bash
# Evaluate concurrency ramp: 5 -> 10 -> 20 -> 50 -> 100 with 90s dwell per stage
./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/run-sustained-load.sh \
  --mode closed_loop \
  --stages "5 10 20 50 100" \
  --duration 90 \
  --warmup 5 \
  --slo-threshold-ms 3000.0 \
  --url http://10.34.211.196:30090/v1/chat/completions
```

### 2.3 Mode B: Open-Loop Poisson Process
Simulates independent UE arrivals where requests arrive at rate $\lambda$ (req/s):
```bash
# Evaluate arrival rates: lambda = 5, 10, 15, 20, 25, 30 req/s
./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/run-sustained-load.sh \
  --mode poisson \
  --stages "5 10 15 20 25 30" \
  --duration 90 \
  --warmup 5 \
  --slo-threshold-ms 3000.0 \
  --url http://10.34.211.196:30090/v1/chat/completions
```

### 2.4 Token-Class & Prompt Hypothesis Testing
To verify whether throughput in tokens/s is invariant across token lengths:
```bash
# 64 output tokens
--max-tokens 64 --min-tokens 60

# 128 output tokens (default baseline)
--max-tokens 128 --min-tokens 120

# 512 output tokens
--max-tokens 512 --min-tokens 480

# Long prompt test (~150 input tokens)
--prompt-type long
```

---

## 3. Placement & Scaling Controller (`controller/main.py`)

The controller features a **switchable policy interface** allowing identical workloads to be evaluated against five distinct strategies.

### 3.1 Policy 1: Default Kubernetes GPU-HPA Baseline (Standard K8s / PPTX Slides 17–22)
Simulates standard Kubernetes Horizontal Pod Autoscaler driven by GPU compute utilization (`DCGM_FI_DEV_GPU_UTIL > 80%`) paired with native `kube-scheduler` (blind to UE mobility and core backhaul latency):
$$\text{ratio} = \frac{\overline{\text{GPU\_util}}}{80\%},\quad K_{\text{target}} = \min\left(R_{\max}, \left\lceil (\text{Ready} + \text{Pending}) \times \text{ratio} \right\rceil\right)$$

```bash
PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py \
  --policy gpu_hpa \
  --gpu-target-util 80.0 \
  --max-replicas 3 \
  --prom-url http://10.34.211.194:30990 \
  --loop --poll-interval 10.0
```

### 3.2 Policy 2: Static-1 Baseline
Maintains a fixed single replica pinned to the best available edge node:
```bash
PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py \
  --policy static_1 \
  --prom-url http://10.34.211.194:30990 \
  --loop --poll-interval 10.0
```

### 3.3 Policy 3: Static-2 Baseline
Maintains two replicas load-balanced across the edge nodes (`gnb-3` and `gnb-2`):
```bash
PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py \
  --policy static_2 \
  --prom-url http://10.34.211.194:30990 \
  --loop --poll-interval 10.0
```

### 3.4 Policy 4: Pure Ratio-Reactive Scaling (Proposal Formula 3.1)
Scales replicas strictly based on latency violation ratio ($P_{90} / \text{SLO}$) without Little's Law queueing guards:
$$\text{ratio} = \frac{P_{90}(\text{observed})}{\text{SLO}},\quad K_{\text{target}} = \lceil (\text{Ready} + \text{Pending}) \times \text{ratio} \rceil$$

```bash
PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py \
  --policy pure_ratio \
  --slo-ms 3000.0 \
  --max-replicas 3 \
  --prom-url http://10.34.211.194:30990 \
  --loop --poll-interval 10.0
```

### 3.5 Policy 5: Adaptive Guarded Scaling & Placement (Proposed Approach)
Implements Sections 5.1–5.4:
1. **Online Capacity Estimator ($\hat{\mu}$)**: Dynamically computes completed req/s and tokens/s per replica during saturated windows via EMA ($\beta = 0.80$). No manual profiling required.
2. **Queueing Guard**: Suppresses scale-up if in-flight requests per ready replica $< 0.4 \times \hat{N}_{\text{sat}}$. High latency with low concurrency is treated as cold cache or network delay, preventing false scaling.
3. **Stabilization Cooldown**: Enforces a $T_{\text{startup}}$ cooldown (60s) post-scaling before subsequent scale-up actions.
4. **Placement Scoring**: Evaluates headroom $R_n = 1 - (\text{inflight}_n / \text{saturation}_n)$ as a feasibility filter and mobility $M_n = \lambda_n / \sum \lambda$ as a soft tie-breaker. Spreads multi-replica pods across distinct physical GPU nodes.

```bash
PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py \
  --policy adaptive \
  --slo-ms 3000.0 \
  --startup-lag 60.0 \
  --cooldown-down 90.0 \
  --max-replicas 2 \
  --prom-url http://10.34.211.194:30990 \
  --loop --poll-interval 10.0
```

---

## 4. Results Analysis & Statistical Reporting (`test/analyze_results.py`)

Test logs are automatically saved as JSONL and JSON in `5g-placement-controller/test/results/`. Run the analysis tool to generate 95% confidence intervals:

```bash
python3 5g-placement-controller/test/analyze_results.py 5g-placement-controller/test/results/
```

Example Output:
```text
=========================================================================================================
 FILE: requests_1729165000.jsonl | Total Requests: 1840 | Overall SLO Violations: 4.2%
=========================================================================================================
 Stage    | Steady N  | Rate (rps)  | Tokens/s   | RTT Mean ± 95% CI   | RTT P50   | RTT P90   | TTFT P90   | SLO Viol %
---------------------------------------------------------------------------------------------------------
 5        | 120       | 4.35        | 556.8      | 1120 [1105-1135]    | 1110.0    | 1145.0    | 65.0       | 0.0%
 10       | 240       | 8.31        | 1063.7     | 1195 [1180-1210]    | 1180.0    | 1230.0    | 72.0       | 0.0%
 20       | 480       | 16.80       | 2150.4     | 1340 [1315-1365]    | 1320.0    | 1410.0    | 88.0       | 0.0%
 50       | 800       | 25.10       | 3212.8     | 1780 [1750-1810]    | 1750.0    | 1890.0    | 145.0      | 1.8%
 100      | 1200      | 33.40       | 4275.2     | 2450 [2390-2510]    | 2410.0    | 2620.0    | 210.0      | 82.5%
=========================================================================================================
```

