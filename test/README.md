# 5G MEC: Mobility Traffic Ratio & SLO Evaluation Guide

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

## 5. Visualizing & Plotting the Hypothesis

`run-hypothesis-test.sh` automatically runs the plotter upon test completion. You can also re-plot at any time:

```bash
python3 plot_hypothesis.py \
  --results results/mobility_hypothesis/hypothesis_summary.csv \
  --output results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png
```

### Chart Layout:
- **Top Panel**: End-to-End P90 Response Time (ms) curve plotted against the red dashed **Target SLO threshold (3,000 ms)**.
- **Bottom Panel**: SLO Violation Rate (%) bar chart showing violation rates climbing from 0% at $t_1$ up to 25–40% at $t_4$ under high workload.
- The high-resolution (300 DPI) publication figure is saved to:
  `test/results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png`
