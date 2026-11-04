> [!WARNING]
> **DEPRECATED / SUPERSEDED:** This runbook contains legacy direct NodePort (:30088) parameters that bypass the UPF Envoy data plane. Please use the canonical **`test/runbooks/RUNBOOK_UNIFIED_EXECUTION.md`** for the definitive 2×3 evaluation matrix.

# Experiment 1 Runbook: Apples-to-Apples Cluster Round-Robin (`max_replicas=3`)

## 1. Goal & Scientific Hypothesis

Compare **Baseline Kubernetes GPU-HPA (`gpu_hpa`, max 3)** against **Proposed SLO-Guarded Controller (`adaptive`, max 3)** under **identical K3s Cluster Round-Robin routing (`NodePort 30088`)** across UE ramp-up tiers (`7 -> 14 -> 21 UEs`) and 4 mobility phases (`T1 80:20`, `T2 50:50`, `T3 20:80`, `T4 10:90`).

### Expected Scientific Outcomes
1. **Superior SLO Maintenance & Scaling over GPU-HPA:**
   - vLLM GPU SM utilization plateaus around ~77%–85% once `max-num-seqs=6` is full, causing GPU-HPA (`target=80%`, `±10%` tolerance) to stall at **2 replicas** even when queues build up at 21 UEs.
   - Proposed (`adaptive`) tracks real SLO latency and active in-flight queue depth, unlocking the **3rd GPU replica** (`7 + 7 + 7 = 21 UEs`, matching each GPU's ~7-UE knee) and preventing the ~4.3s tail-latency cliff.
2. **Flat Per-Phase Response Time (`T1 -> T4` Load Invariance):**
   - Because each physical edge node hosts at most **1 vLLM pod** (1 GPU per node) and LLM compute/queuing delay (~1,450–3,000 ms) dominates network propagation delta (~15–25 ms), cluster-wide round-robin produces a **flat, mobility-invariant response time across phases T1–T4**, eliminating the 91.5% single-cell queuing cliff seen under strict 100%-local routing (`proposed_v_hpa_max3`).

---

## 2. Token-Saving Multi-Subagent Execution Architecture

To minimize token usage, **the AI agent must NEVER run or babysit the 40-minute live benchmark**. The workflow is split into two short, decoupled AI turns separated by **manual user execution**:

### Turn 1 — Pre-Test Code Prep (`Phase A`)
- **Orchestrator (`flash`):** Delegates the `SLOCollector` pod-IP scraping fix + unit test run to **Subagent A (`flash_lite`)**, audits the git diff and `pytest` output, creates the empty target directories, prints the manual user commands from Section 4, and **STOPS immediately**.

### User Manual Execution (Zero AI Tokens Used)
- The user runs the controller on `core-5g` and `run_rampup_benchmark.sh` on the UE laptop using the exact commands in Section 4, then places the resulting CSV/JSON files into `test/results/unified_benchmark/proposed_v_hpa_rr_max3/`.

### Turn 2 — Post-Test Parallel Plotting & Audit (`Phase B`)
- Once the user confirms the data is in `proposed_v_hpa_rr_max3`, the **Orchestrator (`flash`)** spawns **two lower-effort subagents in parallel**:
  1. **Subagent B1 (`flash_lite` — Scalability Plotter):** Runs `test/plot_rampup_scalability.py` on `proposed_v_hpa_rr_max3` (generating figures `00`–`09`), verifies zero text-overlap warnings, and extracts per-tier (`7, 14, 21 UEs`) and per-phase (`T1..T4`) latency/SLO metrics.
  2. **Subagent B2 (`flash_lite` — Telemetry Resource Plotter):** Runs `test/plot_telemetry_resource_usage.py` on `proposed_v_hpa_rr_max3` (generating figures `10`–`11`), verifies zero text-overlap warnings, and extracts replica scaling events (`1 -> 2 -> 3`), GPU/VRAM utilization, and churn statistics.
- **Orchestrator Audit:** Verifies all 12 PNG files exist on disk (`00`–`11`), cross-checks reported metrics directly against `unified_benchmark_summary.json` and `telemetry_*.jsonl` (preventing subagent hallucination), compares against `proposed_v_hpa_max3`, and outputs the final report.

---

## 3. Phase A Specification: Fix NodePort Triple-Counting in `SLOCollector`

### Problem
When UEs hit `http://10.34.211.196:30088/v1/chat/completions`, traffic bypasses UPF Envoy (`:30090`), so `SLOCollector` (`controller/telemetry/slo_collector.py`) falls back to `_scrape_vllm_direct_telemetry()`.
Currently, `_scrape_vllm_direct_telemetry()` scrapes three `externalTrafficPolicy: Cluster` NodePorts (`10.34.211.196:30090`, `10.34.210.3:30090`, `10.34.211.140:30088`). K3s routes all 3 scrapes to random active pods and **triple-counts `inflight`** (reporting `18` inflight during 7-UE light load).

### Exact Patch Specification for Subagent A (`flash_lite`)
1. Edit `/home/member/5g-placement-controller/controller/telemetry/slo_collector.py`:
   - Add `_discover_ready_vllm_pod_endpoints(self) -> list[tuple[str, str]]` using `kubernetes.config` (`load_incluster_config()` falling back to `load_kube_config()`) and `kubernetes.client.CoreV1Api().list_namespaced_pod(namespace="services", label_selector="app=vllm-edge-inference", _request_timeout=1.5)`.
   - Include only pods where `pod.status.phase == "Running"`, `pod.metadata.deletion_timestamp is None`, `pod.status.pod_ip` is non-empty, and all `pod.status.container_statuses` have `ready is True`.
   - Map each Ready pod to `(pod.spec.node_name or pod.metadata.name, f"http://{pod.status.pod_ip}:8000/metrics")`.
   - If K8s lookup fails or returns empty, fall back to a **single** endpoint `[("cluster", "http://10.34.211.140:30088/metrics")]` (never 3 NodePorts simultaneously).
   - Call `endpoints = self._discover_ready_vllm_pod_endpoints()` inside `_scrape_vllm_direct_telemetry()`.
2. Run unit tests:
   ```bash
   /home/member/5g-placement-controller/.venv/bin/pytest /home/member/5g-placement-controller/controller/tests/
   ```
3. Prepare result directories:
   ```bash
   mkdir -p /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_baseline
   mkdir -p /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_proposed
   ```

---

## 4. Manual Execution Commands for the User (Run Without AI)

### Pre-Flight on UE Laptop (Wired LAN or Directly Under 5 GHz AP)
```bash
# Confirm < 2 ms steady RTT and 0% packet loss
ping -c 30 -i 0.2 10.34.211.196
ping -c 30 -i 0.2 10.34.210.3
```

---

### Run 1: Baseline (`gpu_hpa`, `max_replicas=3`, Round-Robin `:30088`)

**1A. On `core-5g` — Cold-Start Reset & Start Baseline Controller:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_baseline

# Clean reset to 1 pod on core-5g
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide   # Verify 1/1 Ready on core-5g, 0 Terminating

# Start GPU-HPA controller (leave running in terminal; press Ctrl+C after UE run finishes)
./.venv/bin/python3 controller/main.py \
  --policy gpu_hpa \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_baseline/telemetry_baseline.jsonl
```

**1B. On UE Host / Laptop — Run Baseline Traffic on `:30088`:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/proposed_v_hpa_rr_max3" \
  ./run_rampup_benchmark.sh baseline "7,14,21" 60 90 \
  --vllm-url "http://10.34.211.196:30088/v1/chat/completions"
```
*(When finished, press `Ctrl+C` on `core-5g` to stop the `gpu_hpa` controller.)*

---

### Run 2: Proposed (`adaptive`, `max_replicas=3`, Round-Robin `:30088`)

**2A. On `core-5g` — Cold-Start Reset & Start Proposed Controller:**
```bash
cd /home/member/5g-placement-controller
mkdir -p test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_proposed

# Clean reset back to 1 pod on core-5g (wait until gnb-2 / gnb-3 pods fully terminate)
kubectl -n services delete deployment vllm-edge-inference --ignore-not-found=true
sleep 15
kubectl apply -f vllm/02-vllm-lmcache-pod.yaml
kubectl -n services rollout status deployment/vllm-edge-inference --timeout=180s
kubectl -n services get pods -o wide   # Verify 1/1 Ready on core-5g, 0 Terminating

# Start Adaptive-Guarded Proposed controller (press Ctrl+C after UE run finishes)
./.venv/bin/python3 controller/main.py \
  --policy adaptive \
  --max-replicas 3 \
  --slo-ms 3000.0 \
  --loop \
  --poll-interval 5.0 \
  --telemetry-file test/results/unified_benchmark/proposed_v_hpa_rr_max3/run_proposed/telemetry_proposed.jsonl
```

**2B. On UE Host / Laptop — Run Proposed Traffic Forced to `:30088`:**
```bash
cd ~/5g-placement-controller/test
RESULTS_DIR="./results/unified_benchmark/proposed_v_hpa_rr_max3" \
  ./run_rampup_benchmark.sh proposed "7,14,21" 60 90 \
  --vllm-url "http://10.34.211.196:30088/v1/chat/completions"
```
*(When finished, press `Ctrl+C` on `core-5g` to stop the `adaptive` controller, and copy `run_baseline/` + `run_proposed/` CSV/JSON files from the UE laptop into `/home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3/` on `core-5g`.)*

---

## 5. Phase B Specification: Parallel Subagent Plotting & Orchestrator Audit

Once `run_baseline/` and `run_proposed/` contain `requests_*.csv`, `unified_benchmark_summary.json`, and `telemetry_*.jsonl`:

### Subagent B1 (`flash_lite` — Scalability & Phase Flatness Plotter)
Execute:
```bash
/home/member/5g-placement-controller/.venv/bin/python3 \
  /home/member/5g-placement-controller/test/plot_rampup_scalability.py \
  --results-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3 \
  --out-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3
```
- Verify figures `00` through `09` are created with zero text-overlap warnings.
- Return exact per-tier (`7, 14, 21 UEs`) and per-phase (`T1..T4`) P50, P90, queuing delay, and SLO violation % from `unified_benchmark_summary.json`.

### Subagent B2 (`flash_lite` — Telemetry & Resource Plotter)
Execute:
```bash
/home/member/5g-placement-controller/.venv/bin/python3 \
  /home/member/5g-placement-controller/test/plot_telemetry_resource_usage.py \
  --results-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3 \
  --out-dir /home/member/5g-placement-controller/test/results/unified_benchmark/proposed_v_hpa_rr_max3
```
- Verify figures `10` and `11` are created with zero text-overlap warnings.
- Return exact scale-up timestamps, max/avg replicas, per-node avg/peak GPU util & VRAM, and flap count from `telemetry_*.jsonl`.

### Mandatory Orchestrator Audit Checklist
Before replying to the user, the Orchestrator (`flash`) MUST independently verify:
1. All 12 PNG files (`00`–`11`) exist and are non-empty in `proposed_v_hpa_rr_max3/`.
2. Reported numbers in the subagent summaries match `unified_benchmark_summary.json` and `telemetry_*.jsonl` (no hallucinated or stale figures).
3. Final report explicitly highlights:
   - **SLO maintenance win:** `adaptive` (3 replicas) vs. `gpu_hpa` (2-replica plateau) at 14 and 21 UEs.
   - **Per-phase (`T1 -> T4`) response-time flatness:** Contrasted against the single-cell Scissor cliff in `proposed_v_hpa_max3`.
