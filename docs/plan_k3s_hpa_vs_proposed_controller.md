# Experimental & Architectural Plan: Kubernetes HPA vs. Proposed 5G MEC Placement Controller

> **Document Type**: Master's Thesis Experimental Masterplan  
> **Target Workload**: Containerized vLLM (`Qwen-2.5-0.5B-Instruct` / `Qwen-3-4B-AWQ`) with LMCache on Open5GS 5G SA Testbed  
> **Primary Objective**: Rigorous empirical comparison of standard Kubernetes HPA vs. Proposed Two-Tier Placement & Scaling Controller under dynamic 5G UE mobility.

---

## 1. Theoretical Audit: The "Almost Overloaded" 50:50 Knee

### 1.1 What Your Advisor Meant by *"1% vs 99% CPU is the same until overload"*
In queuing theory ($M/M/m$ and Kingman's formula for queuing approximations), total response time $W$ consists of:
$$W = W_q + S$$
where $W_q$ is queuing delay in the scheduler, and $S$ is GPU service duration (prompt prefill + auto-regressive decode).

```
Response Time (W)
      ▲
      │                                                OVERLOAD ZONE
      │                                             (Queue Time Explodes!)
      │                                                    /
      │                                                   /
  SLO ┼ - - - - - - - - - - - - - - - - - - - - - - - - -* 
      │                                                 /
      │                                                /  <-- Knee Point (Target 50:50)
      │                                              /
Raw S ┼─────────────────────────────────────────────'
      │  LINEAR ZONE: 1% CPU vs 90% CPU gives same S!
      └──────────────────────────────────────────────────────────►
     0%                                            85%   100%   Utilization (ρ)
```

1. **In the Linear/Unsaturated Zone ($\rho < 0.85$):**
   - GPUs execute continuous batching in parallel. Whether the GPU is at 10% or 80% compute utilization, token execution time per step ($S$) remains virtually constant (~12–14 ms/token).
   - Hence, as your advisor correctly pointed out: **there is zero observable difference in response time between light and medium loads**.
2. **At the Knee Point ($\rho \approx 0.85 - 0.90$):**
   - In-flight concurrency reaches the engine's batch saturation limit (`max-num-seqs`).
   - Requests begin waiting in the FIFO waiting queue ($W_q > 0$).
3. **In the Overload Zone ($\rho \ge 1.0$):**
   - Queue time $W_q$ scales asymptotically: $W_q \propto \frac{\rho}{1 - \rho}$.
   - Response time doubles or triples purely due to queuing wait time.

---

### 1.2 Mathematical Audit of `max-num-seqs = 6` vs UE Workload

To ensure the 50:50 ratio ($t_2$) sits **right at the knee (almost overloaded)** so that a 10:90 skew ($t_4$) triggers a dramatic hotspot, we calculate the equilibrium:

| Parameter | Current Testbed Setting | Recommended Calibrated Setting | Rationale |
|---|---|---|---|
| **GPU Concurrency Limit (`max-num-seqs`)** | `6` | `6` | Constrained by 12GB VRAM headroom on RTX 3060. |
| **Cluster Total Concurrency (2 Pods)** | $6 \times 2 = 12$ slots | $6 \times 2 = 12$ slots | Physical limit of two edge nodes (`gnb-2`, `gnb-3`). |
| **Target Total UEs ($N_{\text{total}}$)** | 20 UEs | **14 UEs** (or **16 UEs**) | **At 20 UEs**, even 50:50 has 10 UEs per node ($10 > 6 \to$ both nodes already overloaded by 66%).<br>**At 14 UEs**, 50:50 has **7 UEs per node** ($7 \approx 6 \to$ exactly at the knee with minimal queue!). |

#### Behavioral Projection with 14 UEs vs 20 UEs:

```
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│ MOBILITY SPLIT COMPARISON: 14 UEs (CALIBRATED KNEE)                                           │
├───────────────┬───────────────────────────────────┬───────────────────────────────────────────┤
│ Phase / Split │ Node gNB-2 (Capacity = 6)         │ Node gNB-3 (Capacity = 6)                 │
├───────────────┼───────────────────────────────────┼───────────────────────────────────────────┤
│ t1 (80:20)    │ 11 UEs (Overloaded, W_q ~ 1.5s)   │ 3 UEs (Idle, W_q = 0s)                    │
│ t2 (50:50)    │ 7 UEs (At Knee, W_q ~ 0.3s)       │ 7 UEs (At Knee, W_q ~ 0.3s) [TARGET SLO!] │
│ t3 (20:80)    │ 3 UEs (Idle, W_q = 0s)            │ 11 UEs (Overloaded, W_q ~ 1.5s)           │
│ t4 (10:90)    │ 1-2 UEs (Idle, W_q = 0s)          │ 12-13 UEs (HOTSPOT EXPLOSION, W_q ~ 2.5s) │
└───────────────┴───────────────────────────────────┴───────────────────────────────────────────┘
```

> [!TIP]
> **Action Item for Calibration**: In the first step of the fresh conversation, run a quick calibration sweep with $N \in \{12, 14, 16, 20\}$ at 50:50 to confirm which workload places $P_{90}$ at approximately 80–90% of the 3,000 ms SLO ($P_{90} \approx 2,400\text{--}2,700\text{ ms}$).

---

## 2. Head-to-Head Comparison Architecture

To conduct a scientifically rigorous and defensible comparison, the two systems are configured as follows:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. KUBERNETES DEFAULT BASELINE (HPA + KUBE-SCHEDULER)                                          │
├────────────────────────────────────────────────────────────────────────────────────────────────┤
│ • Workload Pod: IDENTICAL container image (vLLM + LMCache enabled).                            │
│ • Ingress / Traffic Routing: Cluster-Wide Round-Robin via standard K3s Service                │
│   (internalTrafficPolicy: Cluster, externalTrafficPolicy: Cluster). No Envoy cell-locality.    │
│ • Autoscaling Policy: Standard K8s GPU-HPA (DCGM_FI_DEV_GPU_UTIL > 75%, tolerance ±10%).      │
│ • Placement Engine: Native Kube-Scheduler (Resource LeastAllocated, blind to 5G UE mobility).  │
│ • Context Outcome: Round-Robin naturally causes cross-node KV cache misses on multi-turn chats │
│   because vanilla K8s has no mobility-aware routing or P2P KV migration coordination.          │
└────────────────────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│ 2. PROPOSED 5G MEC CONTROLLER (ADAPTIVE GUARDED + LOCALITY + LMCACHE)                          │
├────────────────────────────────────────────────────────────────────────────────────────────────┤
│ • Workload Pod: IDENTICAL container image (vLLM + LMCache enabled).                            │
│ • Ingress / Traffic Routing: 3GPP TS 23.548 Local Breakout via UPF Envoy Priority Routing      │
│   (Priority 0: Node-Local vllm-local, Priority 1: Cluster Fallback).                           │
│ • Autoscaling Policy: Adaptive Guarded Scaling (Little's Law saturation knee + SLO ratio).    │
│ • Placement Engine: 5G Traffic Locality Scorer (Score = 0.7*Headroom + 0.3*Mobility_Mn).       │
│ • Context Outcome: Controller maintains session locality to maximize local L1/L2 cache hits    │
│   AND coordinates P2P KV transfer via LMCache during handover or pod relocation.               │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Unified Measurement Harness Design (`test/unified_benchmark_runner.py`)

To eliminate scattered telemetry across UERANSIM, Open5GS, and Prometheus, we will create a single unified runner that coordinates load generation and scrapes Prometheus directly.

### 3.1 Metrics Collected per Phase ($t_1 \to t_4$) in a Single JSON / CSV:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ UNIFIED METRICS DATA SCHEMA                                                            │
├─────────────────────────┬───────────────────────────────┬──────────────────────────────┤
│ Category                │ Metric Name                   │ Source Telemetry             │
├─────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ 1. Latency & Quality    │ End-to-End RTT (P50, P90, P99)│ Streaming client timestamps  │
│                         │ TTFT (P50, P90)               │ First SSE chunk arrival      │
│                         │ ITL (Inter-Token Latency)     │ Per-token delta timestamps   │
│                         │ SLO Violation Rate (%)        │ RTT > 3,000 ms threshold     │
├─────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ 2. Queuing Telemetry    │ vLLM Waiting Queue Length     │ Prometheus: vllm:num_req_wait│
│                         │ Average Queue Duration (ms)   │ Prometheus: vllm:time_in_q   │
│                         │ Active Running Sequences      │ Prometheus: vllm:num_req_run │
├─────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ 3. Hardware Saturation  │ Per-Node GPU Utilization (%)  │ Prometheus: DCGM_FI_DEV_UTIL │
│                         │ GPU KV-Cache Usage (%)        │ Prometheus: vllm:gpu_cache   │
│                         │ Host CPU SoftIRQ (GTP-U load) │ Prometheus: node_cpu_softirq │
├─────────────────────────┼───────────────────────────────┼──────────────────────────────┤
│ 4. 5G Backhaul & State  │ Inter-gNB Backhaul Bytes (MB) │ Prometheus: node_network_tx  │
│                         │ LMCache KV Transfer Latency   │ Controller KV migrator logs  │
│                         │ Controller Actuation Lag (s)  │ Scaling event timestamp delta│
└─────────────────────────┴───────────────────────────────┴──────────────────────────────┘
```

---

## 4. Key Additions Recommended for Thesis Excellence

### Addition 1: Quantify Backhaul Bandwidth Savings (The 3GPP Argument)
Even if K3s round-robin claims lower latency in a 0.2 ms LAN switch by dumping traffic across nodes, it **floods the internal 5G backhaul**.
- **Metric to Track**: Total megabytes transferred between `gnb-2` and `gnb-3` across the switch during each phase.
- **Thesis Punchline**: *"While naive round-robin spreads requests across nodes, it generates $X\text{ MB}$ of redundant cross-haul backhaul traffic, directly violating 3GPP TS 23.548 Local Breakout mandates."*

### Addition 2: Multi-Turn Conversation (TTFT / KV-Cache Hit Rate Proof)
- To prove LMCache superiority over stateless K3s, include a 2-turn conversation test in the workload.
- **Turn 1**: System prompt (256 tokens) + Question (64 tokens).
- **Turn 2**: Follow-up question (32 tokens) on the same session.
- **Comparison**:
  - K3s round-robin will route Turn 2 to a different pod $\to$ **Cache Miss** $\to$ TTFT doubles.
  - Proposed Controller keeps locality $\to$ **Cache Hit** $\to$ TTFT $< 20\text{ ms}$.

### Addition 3: Controller Scaling & Migration Timeline (Actuation Trace)
- Export a timeline plot showing:
  - Top subplot: UE mobility arrival rates ($\lambda_{\text{gnb-2}}$ and $\lambda_{\text{gnb-3}}$).
  - Middle subplot: Pod replica count and node placement over time.
  - Bottom subplot: Live P90 latency showing rapid recovery after controller actuation.

---

## 5. Step-by-Step Playbook for the Fresh Conversation

```mermaid
flowchart TD
    Step1["Step 1: Calibration Sweep\n(Find N_UE that sits at the 50:50 knee)"] --> Step2["Step 2: Build Unified Telemetry Runner\n(test/unified_benchmark_runner.py)"]
    Step2 --> Step3["Step 3: Run K3s HPA Baseline\n(Cluster Round-Robin + gpu_hpa policy)"]
    Step3 --> Step4["Step 4: Run Proposed Controller\n(Envoy LBO + adaptive policy + LMCache)"]
    Step4 --> Step5["Step 5: Comparative Analysis & Plotting\n(Generate final thesis figures)"]
```

### Prompt to Start the Next Conversation:
> *"Halo! Kita mulai sesi baru untuk komparasi head-to-head: K3s HPA Baseline vs. Proposed Two-Tier 5G Controller sesuai plan di `docs/plan_k3s_hpa_vs_proposed_controller.md`. Mari mulai dari Step 1: Kalibrasi jumlah UE (12, 14, 16, 20) pada rasio 50:50 untuk menemukan titik 'almost overload' yang tepat."*

