# 5G MEC: Mobility Traffic Ratio & SLO Evaluation Guide

## Directory Structure

```text
test/
├── run_rampup_benchmark.sh                 # Primary multi-tier UE ramp-up benchmark runner
├── run-multi-ue.sh                         # UERANSIM UE process lifecycle & policy routing manager
├── unified_benchmark_runner.py             # Core benchmark workload engine & client telemetry collector
├── plot_rampup_scalability.py              # Primary publication plotter: Scalability & Tail Latency (00-09b)
├── plot_telemetry_resource_usage.py        # Primary publication plotter: Infrastructure & Replicas (10-11)
├── plot_locality_network_and_placement.py  # Primary publication plotter: Network & Locality Proof (15-16)
├── plot_goodput_and_fairness.py            # Primary publication plotter: Goodput & Fairness (20-21)
├── plot_response_time_composition_breakdown.py # Compute vs propagation breakdown visualizer
├── runbooks/                               # Step-by-step benchmark execution runbooks
│   ├── RUNBOOK_ENVOY_BENCHMARKS.md         # Active: Unified Envoy Round-Robin & Spillover
│   ├── RUNBOOK_EXP1_ROUND_ROBIN_MAX3.md    # Reference: 3-Tier Round-Robin (7, 14, 21 UEs)
│   ├── RUNBOOK_EXP2_ROUND_ROBIN_TIER28.md  # Reference: 4-Tier Stress Test (7, 14, 21, 28 UEs)
│   ├── 26_11_01_ACTION_PLAN.md             # Action Plan: Nov 1 benchmark stabilization
│   └── 26_11_02_ACTION_PLAN.md             # Action Plan: Nov 2 final repetition & pilot
├── scripts/                                # Organized helper and archived scripts
│   ├── legacy_plotters/                    # Historical one-off and consultation plotters (19 scripts)
│   └── legacy_tests/                       # Historical load tests, calibration & single-pod scripts (14 scripts)
└── results/                                # Benchmark output directories
```

---

This test suite evaluates how user mobility traffic shifts ($t_1 \to t_2 \to t_3 \to t_4$) across 5G cell sites (**gnb-2** vs **gnb-3**) impact End-to-End P90 Response Time and SLO Violation Rates (SLO target = 3,000 ms) against a **single static vLLM replica** running exclusively on **`gnb-2`** with **no controller** and **no pod migration**.

---

## 1. Experimental Architecture & Traffic Flow

The testbed cluster topology:
- **`gnb-2`** (Edge Site 1, Node IP: `10.34.211.196`): **Host of the single vLLM pod**. UPF UE subnet: `10.63.1.0/24`.
- **`gnb-3`** (Edge Site 2, Node IP: `10.34.210.3`): Remote Edge Cell (no local vLLM pod). UPF UE subnet: `10.64.1.0/24`.
- **`core-5g`** (5G Core & Kubernetes Master, IP: `10.34.211.140`): Open5GS Control Plane (AMF, SMF, UDR, NRF).

The vLLM inference engine is exposed via a **Kubernetes NodePort service on port `30090`**:
- Target URL for **ALL UEs** by default:
  `http://10.34.211.196:30090/v1/chat/completions`

### End-to-End Path Differences:
1. **Traffic from gnb-2 UEs** (IP `10.63.1.x` on `uesimtun*` connected to gnb-2):
   - Ingresses through `gnb-2`'s UPF locally on node `gnb-2`.
   - Reaches the local vLLM container on `gnb-2` directly.
   - Zero cross-edge WAN traversal; minimal latency (~1,200–1,500 ms).
2. **Traffic from gnb-3 UEs** (IP `10.64.1.x` on `uesimtun*` connected to gnb-3):
   - Ingresses through `gnb-3`'s UPF on node `gnb-3`.
   - Must traverse the edge-to-edge routed network (`gnb-3` $\to$ `gnb-2`) to reach `10.34.211.196:30090`.
   - Incurs network serialization delay, cross-edge hops, and packet queueing.
   - As traffic shifts to `gnb-3` ($t_3 = 80\%$ on gnb-3, $t_4 = 90\%$ on gnb-3), cross-edge congestion elevates P90 latency and triggers SLO breaches (> 3,000 ms).

```text
  Phase t1 (80% gnb-2 : 20% gnb-3)  ===> 80% Local (Fast),  20% Remote Cross-Edge
  Phase t2 (50% gnb-2 : 50% gnb-3)  ===> 50% Local,         50% Remote Cross-Edge
  Phase t3 (20% gnb-2 : 80% gnb-3)  ===> 20% Local,         80% Remote Cross-Edge (Latency Rises)
  Phase t4 (10% gnb-2 : 90% gnb-3)  ===> 10% Local,         90% Remote Cross-Edge (SLO Violations!)
```

---

## 2. Deploying the Single Static Replica on `gnb-2`

A single pinned manifest is provided in the repository:
```bash
kubectl apply -f /home/member/5g-placement-controller/manifests/vllm-single-replica-gnb2.yaml
```

Verify that the vLLM pod is running on `gnb-2`:
```bash
kubectl get pods -n services -l app=vllm-edge-inference -o wide
```
*Expected Output:*
```text
NAME                                   READY   STATUS    IP              NODE    
vllm-edge-inference-5bb58bbf75-76knm   2/2     Running   172.16.20.117   gnb-2   
```

Verify the endpoint accepts completions:
```bash
curl -s http://10.34.211.196:30090/v1/models
```

---

## 3. Running UERANSIM Multi-UE on the Laptop

Use the dedicated script `test/run-multi-ue.sh` to spawn and manage real multi-UE 5G connections on your laptop.

### Fixed IMSI & Static IP Reservation Scheme (50 UEs)
All 50 subscribers are provisioned directly in Open5GS with reserved static IPs:
- **IMSI Range**: `imsi-001015000000001` to `imsi-001015000000050`
- **Key / OPC / AMF**: `465B5CE8B199B49FAA5F0A2EE238A6BC` / `E8ED289DEBA952E4283B54E88E6183CA` / `8000`
- **IP Formula**: `IP = 100 + UE_INDEX`
  - When attached to **`gnb-2`** (`embb.gnb2.testbed`): Static IP `10.63.1.<100+i>` (`10.63.1.101`–`10.63.1.150`)
  - When attached to **`gnb-3`** (`embb.gnb3.testbed`): Static IP `10.64.1.<100+i>` (`10.64.1.101`–`10.64.1.150`)
  - When attached to **`core`** (`embb.testbed`): Static IP `172.16.45.<100+i>` (`172.16.45.101`–`172.16.45.150`)

To re-provision or verify the database at any time from `core-5g`:
```bash
python3 test/provision_open5gs_ues.py
```

### Prerequisites on Laptop:
- Linux OS with root/sudo access (required for TUN device creation).
- UERANSIM compiled (`build/nr-ue`).
- Laptop IP has network connectivity to `10.34.211.196` and `10.34.210.3`.

### Commands:

#### A. Start Multi-UE with a Specific Split:
```bash
# Launch 20 UEs with an 80:20 split (16 UEs on gnb-2, 4 UEs on gnb-3):
sudo ./run-multi-ue.sh start 20 --split 80:20

# Launch explicit counts per site (e.g. 16 on gnb-2 and 4 on gnb-3):
sudo ./run-multi-ue.sh start --gnb2 16 --gnb3 4
```

#### B. Configure Linux Policy Routing (Required for Data Plane & nr-binder):
To ensure that traffic from each UE's static IP (`10.63.1.x` and `10.64.1.x`) is directed into its corresponding `uesimtun*` interface instead of the laptop's default Wi-Fi interface (`wlp1s0`), policy routing must be active:
```bash
# Automatically sets up dedicated routing tables & ip rules for all active uesimtun devices:
sudo ./run-multi-ue.sh setup-routes
```
*(Note: `run-multi-ue.sh start` automatically executes `setup-routes` upon launching UEs).*

#### C. Verify 5G Data Plane & nr-binder Connectivity:
Use the dedicated connectivity verification tool to verify that all spawned UEs can reach the vLLM server:
```bash
./test_ue_connectivity.sh
```
*Sample Output:*
```text
Discovered 20 active uesimtun interface(s):
  INTERFACE   UE IP           SITE     POLICY ROUTE   PING GW      HTTP STATUS    
  ----------- --------------- -------- -------------- ------------ ---------------
  uesimtun0   10.63.1.101     gnb-2    YES            PASS         200 OK ✓       
  uesimtun1   10.63.1.102     gnb-2    YES            PASS         200 OK ✓       
  ...
  uesimtun16  10.64.1.117     gnb-3    YES            PASS         200 OK ✓       
  ...
  uesimtun19  10.64.1.120     gnb-3    YES            PASS         200 OK ✓       
```

#### D. Check Active UEs & TUN Interfaces:
```bash
sudo ./run-multi-ue.sh status
```
*Sample Output:*
```text
=================================================================
   UERANSIM MULTI-UE STATUS                                      
=================================================================
Tracked UE Instances:
  PID      IMSI               SITE     APN                  STATE    CONFIG                   
  12345    imsi-001015000000001 gnb-2    embb.gnb2.testbed    RUNNING  ue-1-001015000000001-gnb2.yaml
  12346    imsi-001015000000017 gnb-3    embb.gnb3.testbed    RUNNING  ue-17-001015000000017-gnb3.yaml

Active 'uesimtun*' Network Interfaces:
  - uesimtun0: 10.63.1.101/24  [gnb-2 (Edge Site 1 - Local vLLM)]
  - uesimtun1: 10.64.1.117/24  [gnb-3 (Edge Site 2 - Cross-Edge)]
=================================================================
```

#### C. Run the Automated 4-Phase Mobility Lifecycle:
```bash
# Automatically steps through t1 (80:20) -> t2 (50:50) -> t3 (20:80) -> t4 (10:90):
sudo ./run-multi-ue.sh mobility 20 60
```

#### D. Stop All UEs:
```bash
sudo ./run-multi-ue.sh stop
```

---

## 4. Running the Mobility Load Test (Using All 20 Spawned UEs)

### Understanding `nr-binder` vs. Multi-UE Concurrent Testing
- In UERANSIM, `nr-binder <UE_IP> <cmd>` uses `LD_PRELOAD=libdevbnd.so` to intercept `socket()` and `connect()` calls, binding the **entire process** to a single `<UE_IP>`. It is ideal for single-UE tools (such as `curl`, `iperf3`, or a single client).
- In multi-UE load testing (`mobility_load_test.py`), we have **20 simultaneous UEs** across `gnb-2` and `gnb-3`. Wrapping Python with `nr-binder <UE_IP>` would force all 20 workers to share that single UE IP!
- Instead, `mobility_load_test.py` implements **native per-worker socket binding**:
  - Each worker $i$ gets its own `aiohttp.ClientSession` and `TCPConnector`.
  - The connector binds each socket directly to that specific UE's static IP (`local_addr=(ue_ip, 0)`) and interface (`SO_BINDTODEVICE(uesimtunX)`).
  - Combined with the policy routes configured by `run-multi-ue.sh setup-routes`, **all 20 `uesimtun0`..`uesimtun19` interfaces and 5G PDU sessions are exercised simultaneously and independently**.

---

### Execution Options:

#### Approach 1: Fully Automated Phase Switching (Recommended)
Before each mobility split phase ($t_1 \to t_4$), this automatically calls `run-multi-ue.sh start 20 --split <ratio>` so the physical UERANSIM UEs re-attach to match each phase's exact ratio (80:20 $\to$ 50:50 $\to$ 20:80 $\to$ 10:90):
```bash
sudo ./run-hypothesis-test.sh static "20" 60 --auto-switch-ues
```

#### Approach 2: Pre-Spawned Max Pool (Zero Downtime Between Phases)
Spawn 20 UEs on `gnb-2` and 20 UEs on `gnb-3` upfront. The load generator will dynamically activate the required number of workers per site in each phase without needing any UERANSIM restarts:
```bash
# 1. Spawn 20 UEs on gnb-2 and 20 UEs on gnb-3:
sudo ./run-multi-ue.sh start --gnb2 20 --gnb3 20

# 2. Run the load test:
./run-hypothesis-test.sh static "20" 60
```

#### Approach 3: Immediate Run with Currently Active UEs
If you already spawned 20 UEs with `start 20 --split 80:20` (16 on gnb-2, 4 on gnb-3), you can run Phase $t_1$ directly:
```bash
# Verify policy routes first:
sudo ./run-multi-ue.sh setup-routes

# Run the test:
./run-hypothesis-test.sh static "20" 60
```

#### Direct Python Invocation:
```bash
python3 mobility_load_test.py \
  --mode static \
  --workloads 20 \
  --phase-duration 60 \
  --slo-threshold-ms 3000.0 \
  --auto-switch-ues
```

---

## 5. Advanced Configuration & Load Harness Capabilities

The load generator (`mobility_load_test.py`) includes advanced traffic shaping, health monitoring, path latency probing, and metric telemetry:

### 1. Breaking Lockstep & Realistic Traffic Shaping
- `--think-time-dist {none,exp,uniform}`: Think-time distribution between consecutive requests per worker. Default is `none` (maintaining 10 ms gap for backward compatibility). `exp` samples exponentially with the given mean; `uniform` samples in `[0, 2 * mean]`.
- `--think-time-mean-ms <float>`: Mean think time in milliseconds (default: `0.0`).
- `--start-jitter-ms <float>`: Maximum random start delay in milliseconds uniformly distributed across workers to prevent synthetic synchronized burst arrivals at $t=0$ (default: `0.0`).
- `--output-len-range MIN:MAX`: Dynamically sample completion token output lengths uniformly in `[MIN, MAX]` for each request (sets `max_tokens = min_tokens = sampled_tokens`). Prevents identical inference completion times across workers.

### 2. TTFT (Time-to-First-Token) SLO Evaluation
- `--ttft-slo-ms <float>`: Target Time-to-First-Token threshold in milliseconds. When specified, reports overall `ttft_slo_violation_pct` as well as per-origin violations (`gnb2_ttft_slo_violation_pct` and `gnb3_ttft_slo_violation_pct`).

### 3. Pre-Phase UE Health Checking, Auto-Recovery & Prewarm
- `--health-check` (default: ON) / `--no-health-check`: Issues `GET <base>/v1/models` across each candidate UE TUN before starting phase load generation.
- `--health-retries <int>`: Retries per TUN before declaring a UE unreachable (default: `5`, with 2.0 s backoff and 3.0 s timeout).
- `--restart-on-unreachable` (default: ON) / `--no-restart-on-unreachable`: If any dead TUN interface is detected during the health check, automatically triggers a clean restart of the UERANSIM UEs via `run-multi-ue.sh` to recover the stalled TUN interface before continuing.
- `--max-ue-restarts <int>`: Maximum automatic restart recovery attempts per phase (default: `2`).
- `--fail-on-unreachable`: If specified and all recovery retries fail, halts the benchmark. By default, any remaining unreachable TUNs are logged in a warning table, dropped from the active pool, and worker concurrency is balanced across remaining healthy interfaces.
- `--prewarm` (default: ON) / `--no-prewarm`: Issues one non-recorded 1-token completion request across every active worker TUN before the phase timer starts, ensuring TCP connections and vLLM KV-caches are primed.

### 4. Network-Path Latency Probes
- `--probe-count <int>`: Number of sequential lightweight `GET /v1/models` probe requests sent per TUN before phase load generation (default: `10`, `0` disables).
- Probe samples are logged to `probes_<mode>_<ts>.jsonl` in the output directory.
- Aggregated phase metrics include `gnb2_probe_p50_ms`, `gnb2_probe_p90_ms`, `gnb3_probe_p50_ms`, and `gnb3_probe_p90_ms`.

### 5. Server-Side vLLM Prometheus Telemetry
- `--vllm-metrics-url <url>`: Target Prometheus metrics endpoint (e.g., `http://10.34.211.196:30090/metrics`).
- Scrapes metrics immediately before and after each phase load window. Computes rate deltas to decompose:
  - `server_ttft_mean_ms` (`vllm:time_to_first_token_seconds`)
  - `server_queue_mean_ms` (`vllm:request_queue_time_seconds`)
  - `server_e2e_mean_ms` (`vllm:e2e_request_latency_seconds`)
  - `server_itl_mean_ms` (`vllm:inter_token_latency_seconds` with fallback to `vllm:time_per_output_token_seconds`)

### 6. Run Labelling & Result Isolation
- `--network-label <str>`: Label identifying network medium (e.g., `lan`, `wifi`, `5g-direct`; default: `unknown`).
- `--run-name <str>`: Experiment run identifier (e.g. `run_20_lan_01`). When set, all outputs (CSV, JSON, JSONL traces, probes, plots) are saved inside `<output-dir>/<run-name>/` with a fresh CSV generated for that specific run.

Example LAN Run Command:
```bash
./run-hypothesis-test.sh static "20" 60 \
  --auto-switch-ues \
  --network-label lan \
  --run-name run_20_3 \
  --think-time-dist exp \
  --think-time-mean-ms 500 \
  --output-len-range 64:128 \
  --ttft-slo-ms 500
```

---

## 6. Output Schemas & Artifacts

### A. Probes Trace Schema (`probes_<mode>_<ts>.jsonl`)
Each line represents an individual HTTP probe sent through a specific UE interface:

| Field | Type | Description |
|---|---|---|
| `phase` | string | Mobility phase (`t1`, `t2`, `t3`, `t4`) |
| `split_str` | string | Traffic ratio split (e.g., `80:20`, `50:50`, `20:80`, `10:90`) |
| `workload_ue` | integer | Total configured concurrent UE workload |
| `target_gnb` | string | Target cell origin (`gnb-2` or `gnb-3`) |
| `ue_ip` | string | Bound source IP address of the UE interface |
| `iface` | string | Local network interface name (e.g. `uesimtun0`) |
| `probe_idx` | integer | Sequential probe sequence index (0 to N-1) |
| `ok` | boolean | Probe outcome (`true` on HTTP 200, `false` otherwise) |
| `latency_ms` | float | Round-trip request latency in milliseconds |
| `error_msg` | string | Error description if `ok` is `false`, otherwise empty |
| `timestamp` | float | Unix epoch timestamp of probe completion |

### B. Raw Request Trace Schema (`requests_<mode>_<ts>.jsonl`)
Per-request SSE streaming records contain the following fields:
- `req_id`, `workload_ue`, `phase`, `split_str`, `mode`, `target_gnb`, `ue_ip`
- `start_time`, `end_time`, `http_status`, `ttft_ms`, `rtt_ms`, `envoy_upstream_ms`
- `tokens_produced`, `tokens_per_sec`, `backend_server`, `upf_site`, `is_warmup`, `slo_violated`, `error_msg`
- `think_time_ms`: Sleep duration in milliseconds applied before/after this request
- `max_tokens_req`: Max output tokens requested for this completion
- `origin_iface`: Local TUN interface name used to route the request

### C. Phase Summary CSV Schema (`hypothesis_summary.csv`)
The CSV summary retains all 19 standard columns for compatibility and appends new metrics:
1. Standard Columns: `mode`, `workload_ue`, `phase`, `split_str`, `total_count`, `success_count`, `failed_count`, `duration_s`, `rate_rps`, `rate_tok_per_sec`, `rtt_mean`, `rtt_p50`, `rtt_p90`, `rtt_p99`, `ttft_p90`, `slo_violations`, `slo_violation_pct`, `gnb2_requests`, `gnb3_requests`
2. Origin Breakdowns: `gnb2_success`, `gnb2_failed`, `gnb2_rtt_p50`, `gnb2_rtt_p90`, `gnb2_rtt_p99`, `gnb2_ttft_p50`, `gnb2_ttft_p90`, `gnb2_slo_violation_pct`, `gnb2_unique_ues`, `gnb3_success`, `gnb3_failed`, `gnb3_rtt_p50`, `gnb3_rtt_p90`, `gnb3_rtt_p99`, `gnb3_ttft_p50`, `gnb3_ttft_p90`, `gnb3_slo_violation_pct`, `gnb3_unique_ues`
3. TTFT SLO Violations: `ttft_slo_violation_pct`, `gnb2_ttft_slo_violation_pct`, `gnb3_ttft_slo_violation_pct`
4. Health Checking: `gnb2_unreachable_ues`, `gnb3_unreachable_ues`, `unreachable_ue_ips` (semicolon-separated)
5. Probes: `gnb2_probe_p50_ms`, `gnb2_probe_p90_ms`, `gnb3_probe_p50_ms`, `gnb3_probe_p90_ms`
6. Server Metrics: `server_ttft_mean_ms`, `server_queue_mean_ms`, `server_e2e_mean_ms`, `server_itl_mean_ms`
7. Metadata: `network_label`, `run_name`

---

## 7. Visualizing & Plotting the Hypothesis

`run-hypothesis-test.sh` automatically runs the plotter upon test completion. You can also re-plot at any time:

```bash
python3 plot_hypothesis.py \
  --results results/mobility_hypothesis/hypothesis_summary.csv \
  --output results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png
```

If `--run-name` was specified during the test, point directly to the run folder:
```bash
python3 plot_hypothesis.py \
  --results results/mobility_hypothesis/run_20_3/hypothesis_summary.csv \
  --output results/mobility_hypothesis/run_20_3/end_to_end_p90_slo_mobility_split.png
```

### Chart Layout:
- **Top Panel**: End-to-End P90 Response Time (ms) curve plotted against the red dashed **Target SLO threshold (3,000 ms)**.
- **Bottom Panel**: SLO Violation Rate (%) bar chart showing violation rates climbing from 0% at $t_1$ up to 25–40% at $t_4$ under high workload.
- The high-resolution (300 DPI) publication figure is saved to:
  `test/results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png` (or inside the run subfolder).

### Compute vs. Propagation Delay Breakdown (`plot_run3_run4_compute_vs_propagation.py`)

To analyze LAN runs (Run 3 and Run 4) and demonstrate how GPU computation overwhelms network propagation delay:

```bash
python3 plot_run3_run4_compute_vs_propagation.py
```

This generates 3 focused, publication-ready figures in `results/mobility_hypothesis/consultation_1/`:
1. `01_overall_response_time.png` (Overall RTT across `t1`–`t4` for Run 3 & Run 4)
2. `02_per_gnb_response_time.png` (Per-gNB RTT across `t1`–`t4` in a 2x2 grid)
3. `03_response_time_breakdown.png` (Latency budget: 99.45% GPU compute vs. 0.55% network transit)
