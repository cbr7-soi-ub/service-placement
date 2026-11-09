# Unified vLLM Autoscaling Experiment Runbook

## Scope and current cluster setup

Compare the vLLM waiting-queue baseline (KEDA) with the guarded TTFT/capacity policy (Python controller) under the same offered workload, routing, placement constraints, vLLM image/settings, replica bounds, and measurement window. A third concurrency-only arm is optional when the experiment plan calls for it; it is not a substitute for the guarded TTFT policy.

The cluster has KEDA v2.21.0 installed in namespace `keda`. Its operator, metrics API server, and admission webhook are pinned to `core-5g`, not the GPU experiment nodes. The queue ScaledObject `manifests/keda-vllm-queue-scaledobject.yaml` targets `services/vllm-edge-inference`; it is currently applied. The Prometheus query aggregates `vllm:num_requests_waiting` by the vLLM pod-name prefix; threshold 6 waiting requests per replica, min/max 1/3, HPA downscale stabilization 180 s. HPA metric refresh follows the cluster controller configuration; the ScaledObject does not configure scale-to-zero polling or cooldown. Do not start the Python controller until this ScaledObject and its generated HPA are removed.

## Planned scaling and placement comparisons

This is an experiment design, not authorization to run a workload. Apply the
safety gates below and obtain approval for the exact campaign before execution.

| Arm | Autoscaler | Placement | Purpose |
|---|---|---|---|
| A | KEDA waiting queue | Preselected common eligible-node set; Kubernetes scheduler | Scaling control |
| B | Adaptive guarded TTFT with `--scaling-only` | Same eligible-node set and scheduler constraints as A | Isolate autoscaling against A |
| C | KEDA waiting queue | Default Kubernetes scheduler across all eligible GPU nodes | Observe unconstrained default placement behavior |
| D | Adaptive guarded TTFT | Proposed mobility-aware placement and relocation | Evaluate the integrated proposal |

Compare A vs B for the scaling effect, C vs D for the end-to-end system, and
B vs D to examine the placement contribution with adaptive scaling. C vs D
changes both scaling and placement, so it cannot attribute a difference to
either alone. Record actual scheduled nodes in all arms.
Arm A/B's preselected eligible-node set must support the full replica range;
avoid a single-host pin if it would prevent scale-out. Arm C uses the default
scheduler over the full eligible GPU-node set, without the A/B restriction.

Arm B's `--scaling-only` mode actuates only Deployment `spec.replicas`; new pods
are placed by Kubernetes under the Deployment's existing node selectors,
affinity, anti-affinity, and scheduler constraints. It does not pin nodes,
relocate existing pods, strip template constraints, or call the custom
descheduler. Use identical eligible-node constraints for A/B, and ensure those
constraints permit the desired replica count. This mode does not coordinate
with KEDA: never run it while the ScaledObject/HPA exists.

Keep workload, routes, vLLM image/settings, initial state, replica bounds and
observation windows matched. Freeze thresholds using separate calibration data.
KEDA's target of six counts waiting requests; adaptive `n-safe` refers to
in-flight requests. Numerically equal thresholds do not represent equal
capacity. Repeat independent runs, randomize or counterbalance arm order, and
retain failed runs and missing telemetry. Include a load ramp and the seven-phase
mobility schedule below.
Do not run KEDA and the Python controller concurrently: their Deployment writes
are not coordinated.

## Overnight four-arm campaign

**Overnight authorization:** An explicit user request approving this complete
campaign authorizes the four arms, service and LMCache restarts, replica
ownership handoffs, and bounded practical fixes. Network delay is authorized
only when explicitly approved. Capture state and verify safe restoration
before mutation. This document is an execution procedure, not a verified
unattended supervisor: the executing agent must manage and verify every
handoff, failure, cleanup and restoration; never assume a command succeeded.
If a step fails, inspect its evidence, apply a practical fix, and test the
affected path before continuing. Stop if the effects or ownership cannot be
controlled safely; do not treat a checklist item as a substitute for diagnosis.
Honor any retry limit stated in the current user request.

### Execution notes for an operator or assistant

The two scenarios contain **eight arm executions**, not four total: run
`ramp-A`, `ramp-B`, `ramp-C`, `ramp-D`, then `mobility-A`, `mobility-B`,
`mobility-C`, `mobility-D`. Each is a separate attempt with its own output
directory and recorded start/end times. Do not rerun a failed attempt under
the same name or discard its evidence.

Run UERANSIM and the benchmark client on the NUC; manage Kubernetes and the
adaptive controller from core. Read `.agents/operator-memory.md` locally for
host access and operator preferences; never copy its credentials into logs or
result artifacts. The controller and KEDA are alternative replica writers:
stopping the client alone does not stop either writer.

Useful **read-only** checks on core, before deciding what must change:

```bash
kubectl -n services get deployment vllm-edge-inference lmcache-coordinator -o wide
kubectl -n services get scaledobject,hpa
kubectl -n services get pods -l app=vllm-edge-inference -o wide
kubectl get nodes -o wide
nvidia-smi
```

The `nvidia-smi` command reports only the machine on which it runs; inspect
each eligible GPU node separately. Deployment desired replicas, Ready pods,
available GPU memory, and the existence of an HPA are distinct facts. A
ScaledObject's removal does **not** reset replicas, and a successful command
does not by itself prove that the generated HPA disappeared.

The benchmark accepts exact `total:gnb2:gnb3` phase allocations:

```text
ramp:     2:1:1,8:4:4,16:8:8,32:16:16,50:25:25,32:16:16,16:8:8,8:4:4,2:1:1
mobility: 16:14:2,16:12:4,16:10:6,16:8:8,16:6:10,16:4:12,16:2:14
```

Pass the chosen string as `--phase-schedule` to
`test/unified_benchmark_runner.py` or the client worker. The runner starts
neither KEDA nor the Python controller. `--use-envoy` selects per-cell
endpoints; verify the actual UPF interception and Envoy configuration rather
than assuming a NodePort health check proves the UE traffic path.

The scripts in `test/scripts/` are individual tools, not a complete verified
eight-arm launcher. `keda_ownership.py` inspects and hands off KEDA ownership;
`campaign_prepare.py` and `coordinator_restart.py` capture and restart the
two Deployments; `overnight_remote.py` starts workers; and
`ramp_cross_host.py` / `cross_host_guard.py` coordinate worker drain and
rollback. Read each tool's `--help` and verify its inputs and outcome.
`mobility_tc.py` and `mobility_gate.py` implement shaping and pod admission,
but their presence alone does not prove dynamic-pod coverage or cleanup.
If integration is missing, fix and smoke-test the relevant path; report
fixture results separately from actual cluster behavior.

### Frozen pilot workload and policy settings

Run the same closed-loop, single-turn workload through verified Envoy
cluster round-robin routing for each arm: temperature 0, thinking disabled,
256-token cap and one warmup per UE. For the ramp, use a 50:50 gNB allocation
and the ordered UE counts `2,8,16,32,50,32,16,8,2`, 120 seconds per phase, with 5 seconds
between phases. There are nine phases per arm; retain repeated tiers as
distinct phases. Four arms require 72 minutes of measured traffic plus
approximately 160 seconds of inter-phase waits, excluding setup, restarts,
drain, collection, and restoration. One four-arm sequence is a pilot, not
independent replication or proof of equivalence.

Use `--max-num-seqs 16` on every serving replica, one to three replicas,
TTFT SLO 1000 ms, RTT SLO 3000 ms, and a 180-second scale-down window.
KEDA uses the configured six waiting requests per replica. Arms B and D
use `--policy adaptive --use-ttft --slo-ms 1000 --n-knee 16 --n-safe 14
--startup-lag 60 --cooldown-down 180 --max-replicas 3 --poll-interval 5`;
add `--scaling-only` only for B. Knee 16 matches the configured
`--max-num-seqs 16` ceiling; safe 14 is the operator-selected pilot setpoint.
Neither value is calibrated evidence of SLO-safe capacity. Phase length is
shorter than the scale-down window; report any inconclusive downscale
observations.

### Ordered arms and controls

Run A, B, C, D in the table above, recording start/end time, actual
placement, and execution order. A/B use the same approved GPU-node set and
same scheduler constraints; C uses the default scheduler across eligible
GPU nodes. If A's set equals C's, A and C are the same treatment: retain
both as separate runs, not distinct algorithms. D enables proposed placement
and its configured relocation/cache behavior. Record actual events rather
than assuming mobility or migration occurred in the balanced ramp.

For a placement-sensitive second scenario, repeat the four arms with the
seven-phase schedule below, 16 UEs and 240 seconds per phase. Apply the same
verified delay, routing and UE assignment to every arm. The historical +40 ms
remote RTT is a proposed reproducibility condition, not an existing guarantee:
verify the delay and obtain explicit clearance before changing network rules.
This adds 112 minutes of measured traffic across four arms, excluding waits and
setup. Do not mix results from the ramp and mobility scenarios.
Traffic shaping requires a fresh journal, unchanged recorded pod UIDs and UPF
IPs, and an initially `noqueue` interface. Cleanup acts only on journaled
targets and preserves the journal on any unverified removal. It does not
automatically shape newly scaled or relocated serving pods: an independently
verified watcher must cover every new serving pod before it receives traffic.
Without that integration, the requested mobility treatment is not ready.

### Before each arm

1. Confirm there are no active clients or other replica writers. Capture
   Deployment UID, resourceVersion, complete spec, KEDA/HPA ownership,
   routing, serving image digest and configuration. Reserve fresh unique
   result directories on core and NUC; never overwrite results. Synchronize
   relevant code while preserving remote changes and verify hashes.
2. Verify all candidate GPU nodes, actual free VRAM with `nvidia-smi`, CPU and
   memory headroom, and scheduling constraints. Kubernetes GPU labels alone
   do not prove available GPU memory or capacity. Check Prometheus waiting
   metrics, per-pod scraping, SLO metrics, routes, and resource coverage.
3. Restart the LMCache coordinator and serving Deployment after confirming
   no clients; these actions interrupt serving and clear transient cache.
   Start the arm's autoscaler, restore the approved one-replica starting
   state without a hostname pin, and wait for a completed rollout, at least
   one Ready pod, fresh telemetry and working routing before launching UEs.
   Record actual initial node and warmup treatment. Use the initialized
   Deployment ownership journal for Python-controller mutations.
4. KEDA and Python must never concurrently own replicas. For A/C use only the
   KEDA ScaledObject/HPA. For B/D stop KEDA, delete the campaign ScaledObject,
   verify its HPA is absent, and verify no other writer before launching Python.
   Deletion does not reset replicas. Record the handoff and initial count.
5. Use a fresh run name and output directory with
   `test/unified_benchmark_runner.py`; the runner's mode labels results but
   does not install KEDA or establish ownership. Preserve all-attempt records,
   controller logs, Kubernetes events, metrics and rollout evidence.

### Stop, restore and report

Monitor phase boundaries; stop the affected arm on infrastructure, ownership,
telemetry or rollback safety failures. Record errors, timeouts, invalid streams
and vLLM restarts as outcomes; preserve logs and do not silently retry or tune
to improve results. The prior `_update_from_kv_xfer_finished` EngineCore
failure has recurred, including on gnb-3; stop the affected arm and preserve
evidence if it recurs. Drain owned UEs and requests, verify cleanup, stop the
active writer, and restore captured Deployment and routing through the
ownership-checked procedure. A recoverable failure may be skipped after
restoration; continue only when ownership, restoration and next-arm
preconditions are verified. Halt the campaign if ownership or rollback is
uncertain. Verify results transferred before removing any source.

Compare A vs B for scaling, C vs D for the integrated system, and B vs D
for placement under adaptive scaling. Treat placement differences,
warm-cache effects and unequal initial nodes as limitations. Report per-phase
all-attempt SLO attainment, SLO-goodput, errors/timeouts, replica-seconds,
GPU/VRAM/CPU/memory/network/disk coverage, scale and readiness timing,
placement, migration and cache-transfer outcomes. Explicitly label missing
metrics and do not infer causality from the combined C/D contrast.

### Seven-phase mobility schedule

The historical gradual-mobility campaign used 16 UEs, shifted two UEs per
phase, and held each phase for 240 seconds. Ratios below are UE allocations
`gnb-2:gnb-3`, not measured request shares:

| Phase | gnb-2 UEs | gnb-3 UEs | Ratio |
|---|---:|---:|---|
| 0 | 14 | 2 | 14:2 |
| 1 | 12 | 4 | 12:4 |
| 2 | 10 | 6 | 10:6 |
| 3 | 8 | 8 | 8:8 |
| 4 | 6 | 10 | 6:10 |
| 5 | 4 | 12 | 4:12 |
| 6 | 2 | 14 | 2:14 |

The prior campaign added approximately 40 ms remote cross-node RTT and used
non-eager serving; see the [seven-phase handoff](2026_11_06_EXPERIMENT_HANDOFF.md#7-phase-gradual-mobility-campaign-static-gnb-2-vs-dynamic-mobility-from-gnb-2-16-ues--2026-11-08).
Treat those as historical conditions, not authorization or evidence that a
new campaign has configured them. Freeze and verify network conditions and
actual per-site traffic shares for every arm.

Report per-phase all-attempt success, valid streams, TTFT/RTT SLO attainment,
SLO-goodput, failures and timeouts; time to Ready after demand increases,
scale-up overshoot, scale-down delay, replica/pod-seconds and GPU use; and
per-site latency, actual traffic shares, placement changes, migration time,
cache-transfer outcomes and cutover failures. Report missing data explicitly.

## Safety gates

1. Obtain fresh approval for the exact workload, routing, UE schedule, output path, and duration before launching a new experiment. Historical approval does not authorize another run.
2. Capture the Deployment UID/spec, vLLM image and arguments, routing state, Prometheus query result, node placement, and the unique result-directory intent. Preserve prior results; never overwrite or merge runs.
3. Confirm the Deployment and its vLLM metrics are healthy. Verify the Prometheus query returns exactly one vector result and matches the sum of per-pod waiting gauges. Missing metrics are an error, not zero.
4. Exactly one component may own replica count at a time. No Python controller, Deployment manifest reconciliation, second HPA, or manual replica patch while the KEDA ScaledObject exists. The Python orchestrator can change placement and perform pod operations; the `--scaling-only` mode is the documented exception for Arm B, but it still writes `spec.replicas` and must never run concurrently with KEDA.
5. Keep the user-approved rollout, load, resource-coverage, failure, and rollback gates. A successful HTTP status alone is not a valid streamed request; retain `success` and `stream_valid` outcomes.

## KEDA queue-baseline arm

Run from the controller host (`core-5g`) with the synchronized repository checkout:

```bash
kubectl -n services get deployment vllm-edge-inference
kubectl -n services get scaledobject,hpa
kubectl apply -f manifests/keda-vllm-queue-scaledobject.yaml
kubectl -n services wait --for=condition=Ready scaledobject/vllm-edge-queue-baseline --timeout=120s
kubectl -n services get scaledobject,hpa
kubectl -n services describe scaledobject vllm-edge-queue-baseline
```

Before applying, resolve any existing ScaledObject/HPA or replica writer; do not blindly overwrite another owner. Verify the generated HPA targets only `vllm-edge-inference` and KEDA reports the Prometheus trigger healthy. Keep the initial Deployment replica count identical to the other arms. The ScaledObject uses `AverageValue`: threshold 6 is a queue-per-replica target, not a universal safe-capacity calibration. It counts waiting requests, not requests already running in the model.

Launch the NUC workload only after the KEDA trigger and route checks pass and the experiment has explicit approval. Use `test/unified_benchmark_runner.py` with `--mode baseline` and the exact approved workload schedule; that mode labels/records the baseline but does not itself configure KEDA. For owned UE runs, use `--auto-switch-ues` from the authorized root worker, with `--use-envoy` when the approved route uses cell Envoy. Set a fresh `--run-name` and `--output-dir`. Do not copy credentials into commands, scripts, or runbooks.

At the end, stop the load worker cleanly and verify UE cleanup, final HPA/ScaledObject state, Deployment identity, replica count, and result completeness before marking the arm valid.

## Guarded TTFT/capacity arm

1. Stop all baseline workers. Delete only the experiment's ScaledObject and wait until its generated HPA is gone:

   ```bash
   kubectl -n services delete -f manifests/keda-vllm-queue-scaledobject.yaml
   kubectl -n services get scaledobject,hpa
   ```

2. Verify no other replica writer remains. Restore the approved starting Deployment state and wait for a healthy Ready pod. Do not infer that deleting the ScaledObject restored the original replica count; KEDA leaves the current count by default.
3. For Arm B's scaling-only comparison, use the experiment's initialized Deployment journal and explicit Kubernetes context. Start with `--policy adaptive --scaling-only --use-ttft`, the frozen TTFT SLO, independently calibrated `--n-knee` and `--n-safe`, fixed `--startup-lag`, `--cooldown-down`, and `--max-replicas`. Ensure Deployment scheduling constraints match Arm A and permit the full replica range. This mode patches only `spec.replicas`; it does not pin or migrate pods. Do not use defaults as calibration evidence.
4. Run the same workload schedule, routes, serving settings, initial placement, result capture, and cleanup gates as the KEDA arm. Stop the controller after the workload and preserve its telemetry and journal.

For an optional concurrency-only arm, use the controller's `--policy concurrency --concurrency-n-safe N` with an independently selected/frozen N; it does not use the TTFT policy.

## Analysis and restoration

Pair the same phase/workload identifiers across policies. Report all-attempt success and stream validity, TTFT/RTT SLO outcomes, throughput, queue metrics, allocated replica/pod-seconds, GPU resource use, scale timing/churn, failures, and missing telemetry. Keep calibration runs separate from evaluation runs; do not tune thresholds after viewing evaluation outcomes.

After every arm, stop writers, verify worker/UE drain, and restore the captured Deployment and routing state through the approved ownership-checked restore procedure. Preserve the KEDA ScaledObject only when the next planned arm is the KEDA baseline; otherwise verify both its deletion and generated HPA removal. Keep raw artifacts immutable and update the campaign index/checkpoint before proceeding.
