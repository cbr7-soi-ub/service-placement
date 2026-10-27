# 5G MEC Placement Controller: Mobility Hypothesis Test Suite

This test suite evaluates the core hypothesis illustrated in the paper / presentation:
> **"End-to-End Service P90 Response Time and SLO Violation Rate vs. Mobility Traffic Split"**
> Evaluated across Low (10 UE), Medium (20 UE), and High (50 UE) workloads against a **Target SLO of 3,000 ms**, comparing:
> 1. **Default K3s Baseline (Static / GPU-HPA)**
> 2. **Proposed Approach (Mobility + SLO-Aware)**

Across each workload, traffic shifts across 4 mobility phases ($t_1 \to t_2 \to t_3 \to t_4$):
- **$t_1$ (80:20)**: 80% gnb-2, 20% gnb-3 (Initial pod on gnb-2)
- **$t_2$ (50:50)**: 50% gnb-2, 50% gnb-3 (Sticky affinity prevents flapping)
- **$t_3$ (20:80)**: 20% gnb-2, 80% gnb-3 (Migration trigger point: Proposed moves to gnb-3, Baseline stays on gnb-2 or triggers HPA scale-out)
- **$t_4$ (10:90)**: 10% gnb-2, 90% gnb-3 (Steady state under high mobility)

All scripts use **strictly relative paths** and standard Python 3 (`aiohttp`, `numpy`, `matplotlib`) so they run seamlessly on a **remote laptop** without path or environment modifications.

---

## 1. Directory Structure

```text
5g-placement-controller/test/
├── mobility_load_test.py             # Asynchronous multi-UE streaming load generator (10/20/50 UEs, t1..t4)
├── plot_hypothesis.py                # Publication-grade two-panel plotter matching the hypothesis diagram
├── run-hypothesis-test.sh            # Automated end-to-end hypothesis evaluation runner
├── simulate_ueransim_mobility.sh     # UERANSIM & virtual multi-UE attachment simulator
├── 01-telemetry.py                   # Prometheus telemetry diagnostic tool
├── analyze_results.py                # 95% confidence interval statistics calculator
├── benchmark_propagation_delay.py    # N=30 cross-site propagation delay benchmark
├── live_kv_migration_test.py         # Live LMCache P2P migration test
├── test_single_vllm_pod.py           # Single pod sanity testing tool
├── verify_kv_cache.py                # LMCache verification utility
├── visualize_results.py              # General benchmark dashboard visualizer
└── results/
    └── mobility_hypothesis/          # Relative output directory for CSV, JSON, JSONL, and PNG charts
        ├── hypothesis_summary.csv    # Live evaluated metrics table
        ├── hypothesis_summary.json   # Full structured run JSON
        ├── hypothesis_reference_summary.csv  # Calibrated baseline reference dataset
        └── end_to_end_p90_slo_mobility_split.png # Generated publication chart
```

---

## 2. Step-by-Step Workflow & Exact Commands

### A. Copying Files Between Core Server and Laptop (`scp`)

#### From your Laptop: Pull the test suite from Server to Laptop
```bash
# Copy the entire 5g-placement-controller repository to your laptop:
scp -r member@10.34.211.140:/home/member/5g-placement-controller ~/5g-placement-controller

# OR copy only the test directory and requirements:
mkdir -p ~/5g-placement-test
scp -r member@10.34.211.140:/home/member/5g-placement-controller/test ~/5g-placement-test/
scp member@10.34.211.140:/home/member/5g-placement-controller/requirements.txt ~/5g-placement-test/
```

#### On your Laptop: Install lightweight dependencies
```bash
cd ~/5g-placement-controller
# (Optional) create local virtualenv:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

#### From your Laptop: Push test results back to Server (optional)
```bash
scp -r ~/5g-placement-controller/test/results/mobility_hypothesis \
  member@10.34.211.140:/home/member/5g-placement-controller/test/results/
```

---

### B. Running Multi-UE / UERANSIM Mobility Simulator

To simulate UEs moving across cells from gnb-2 to gnb-3 across phases $t_1 \to t_4$:

#### On the Server / Edge Machine:
```bash
# Automatic mode (spawns real UERANSIM UEs if run with sudo, or virtual UEs otherwise):
cd /home/member/5g-placement-controller/test
./simulate_ueransim_mobility.sh 20 60
```
- Argument 1: Total UEs (`10`, `20`, or `50`).
- Argument 2: Dwell seconds per phase (e.g. `60`s).

---

### C. Running Placement Controller

Run the controller in the background or in a separate terminal on the **core server** (`10.34.211.140`):

#### Mode 1: Default K3s Baseline (GPU-HPA)
Simulates standard Kubernetes HPA driven by GPU utilization (`DCGM_FI_DEV_GPU_UTIL > 80%`), blind to UE mobility:
```bash
cd /home/member/5g-placement-controller
PYTHONPATH=controller .venv/bin/python3 controller/main.py \
  --policy gpu_hpa \
  --gpu-target-util 80.0 \
  --max-replicas 3 \
  --prom-url http://10.34.211.140:30990 \
  --loop --poll-interval 10.0
```

#### Mode 2: Proposed Approach (Mobility + SLO-Aware)
Continuously monitors serving gNodeB request arrival rates ($\lambda_n$), respects Little's Law queueing guards, and performs proactive migration when mobility shifts:
```bash
cd /home/member/5g-placement-controller
PYTHONPATH=controller .venv/bin/python3 controller/main.py \
  --policy adaptive \
  --slo-ms 3000.0 \
  --startup-lag 60.0 \
  --cooldown-down 90.0 \
  --max-replicas 2 \
  --prom-url http://10.34.211.140:30990 \
  --loop --poll-interval 10.0
```

---

### D. Running Automated Hypothesis Test Suite from Laptop

You can run the entire experiment with a single command from your laptop:

```bash
cd ~/5g-placement-controller/test

# 1. Run Proposed Approach across 10, 20, and 50 UE workloads:
./run-hypothesis-test.sh proposed "10,20,50" 60

# 2. Run Default K3s Baseline across 10, 20, and 50 UE workloads:
./run-hypothesis-test.sh baseline "10,20,50" 60

# 3. Or run both sequentially with cooldown:
./run-hypothesis-test.sh all "10,20,50" 60
```

#### Direct Python Execution:
```bash
python3 mobility_load_test.py \
  --mode proposed \
  --workloads 10,20,50 \
  --phase-duration 60 \
  --gnb2-url http://10.34.211.196:30090/v1/chat/completions \
  --gnb3-url http://10.34.210.3:30090/v1/chat/completions \
  --slo-threshold-ms 3000.0
```

---

### E. Visualizing and Plotting Results

Generate the two-panel chart from the evaluated CSV results:
```bash
cd ~/5g-placement-controller/test

# Plot from live evaluated results:
python3 plot_hypothesis.py \
  --results results/mobility_hypothesis/hypothesis_summary.csv \
  --output results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png

# Plot reference benchmark dataset directly:
python3 plot_hypothesis.py --reference
```

The output image is saved in:
`results/mobility_hypothesis/end_to_end_p90_slo_mobility_split.png`
