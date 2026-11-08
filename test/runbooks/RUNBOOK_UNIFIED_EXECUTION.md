# Unified vLLM Autoscaling Experiment Runbook

## Scope and current cluster setup

Compare the vLLM waiting-queue baseline (KEDA) with the guarded TTFT/capacity policy (Python controller) under the same offered workload, routing, placement constraints, vLLM image/settings, replica bounds, and measurement window. A third concurrency-only arm is optional when the experiment plan calls for it; it is not a substitute for the guarded TTFT policy.

The cluster has KEDA v2.21.0 installed in namespace `keda`. Its operator, metrics API server, and admission webhook are pinned to `core-5g`, not the GPU experiment nodes. The queue ScaledObject `manifests/keda-vllm-queue-scaledobject.yaml` targets `services/vllm-edge-inference`; it is currently applied. The Prometheus query aggregates `vllm:num_requests_waiting` by the vLLM pod-name prefix; threshold 5, min/max 1/3, HPA downscale stabilization 180 s. HPA metric refresh follows the cluster controller configuration; the ScaledObject does not configure scale-to-zero polling or cooldown. Do not start the Python controller until this ScaledObject and its generated HPA are removed.

## Safety gates

1. Obtain fresh approval for the exact workload, routing, UE schedule, output path, and duration before launching a new experiment. Historical approval does not authorize another run.
2. Capture the Deployment UID/spec, vLLM image and arguments, routing state, Prometheus query result, node placement, and the unique result-directory intent. Preserve prior results; never overwrite or merge runs.
3. Confirm the Deployment and its vLLM metrics are healthy. Verify the Prometheus query returns exactly one vector result and matches the sum of per-pod waiting gauges. Missing metrics are an error, not zero.
4. Exactly one component may own replica count at a time. No Python controller, Deployment manifest reconciliation, second HPA, or manual replica patch while the KEDA ScaledObject exists. The Python orchestrator also changes placement and performs pod operations; never run it concurrently with KEDA.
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

Before applying, resolve any existing ScaledObject/HPA or replica writer; do not blindly overwrite another owner. Verify the generated HPA targets only `vllm-edge-inference` and KEDA reports the Prometheus trigger healthy. Keep the initial Deployment replica count identical to the other arms. The ScaledObject uses `AverageValue`: threshold 5 is a queue-per-replica target, not a universal safe-capacity calibration.

Launch the NUC workload only after the KEDA trigger and route checks pass and the experiment has explicit approval. Use `test/unified_benchmark_runner.py` with `--mode baseline` and the exact approved workload schedule; that mode labels/records the baseline but does not itself configure KEDA. For owned UE runs, use `--auto-switch-ues` from the authorized root worker, with `--use-envoy` when the approved route uses cell Envoy. Set a fresh `--run-name` and `--output-dir`. Do not copy credentials into commands, scripts, or runbooks.

At the end, stop the load worker cleanly and verify UE cleanup, final HPA/ScaledObject state, Deployment identity, replica count, and result completeness before marking the arm valid.

## Guarded TTFT/capacity arm

1. Stop all baseline workers. Delete only the experiment's ScaledObject and wait until its generated HPA is gone:

   ```bash
   kubectl -n services delete -f manifests/keda-vllm-queue-scaledobject.yaml
   kubectl -n services get scaledobject,hpa
   ```

2. Verify no other replica writer remains. Restore the approved starting Deployment state and wait for a healthy Ready pod. Do not infer that deleting the ScaledObject restored the original replica count; KEDA leaves the current count by default.
3. Start the Python controller only with the experiment's initialized Deployment journal and explicit Kubernetes context. Use `--policy adaptive --use-ttft`, the frozen TTFT SLO, independently calibrated `--n-knee` and `--n-safe`, fixed `--startup-lag`, `--cooldown-down`, and `--max-replicas`. Do not use the controller's defaults as calibration evidence. Keep the controller's placement/migration behavior either enabled for both treatments or explicitly excluded from an autoscaling-only comparison.
4. Run the same workload schedule, routes, serving settings, initial placement, result capture, and cleanup gates as the KEDA arm. Stop the controller after the workload and preserve its telemetry and journal.

For an optional concurrency-only arm, use the controller's `--policy concurrency --concurrency-n-safe N` with an independently selected/frozen N; it does not use the TTFT policy.

## Analysis and restoration

Pair the same phase/workload identifiers across policies. Report all-attempt success and stream validity, TTFT/RTT SLO outcomes, throughput, queue metrics, allocated replica/pod-seconds, GPU resource use, scale timing/churn, failures, and missing telemetry. Keep calibration runs separate from evaluation runs; do not tune thresholds after viewing evaluation outcomes.

After every arm, stop writers, verify worker/UE drain, and restore the captured Deployment and routing state through the approved ownership-checked restore procedure. Preserve the KEDA ScaledObject only when the next planned arm is the KEDA baseline; otherwise verify both its deletion and generated HPA removal. Keep raw artifacts immutable and update the campaign index/checkpoint before proceeding.
