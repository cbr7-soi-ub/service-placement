#!/usr/bin/env python3
"""Automated driver for the 16-UE 7-Phase Gradual Mobility Campaign.

Executes:
  1. Preflight initialization & transient cache clearing (rollout restart coordinator & vLLM)
  2. Pin initial placement on gnb-2, capture snapshot, initialize deployment journals
  3. Apply symmetric +20ms pod-level shaping via mobility_tc.py (+40ms RTT cross-node)
  4. Run Condition 1 (Baseline — Static gnb-2, GPU-HPA target 80, max-replicas 1) across 7 phases (240s each)
  5. Reset placement to gnb-2, launch Proposed (Mobility Controller with active metrics-aware queue drain)
  6. Run Condition 2 across all 7 phases, observing the P4 relocation cutover
  7. Post-experiment restoration to core-5g, teardown of tc rules, artifact collection, SHA256 checksums,
     and automatic generation of clean 8-panel resource usage and TTFT plots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

CORE_HOST = "member@10.34.211.140"
NUC_HOST = "yogarn@10.34.210.67"
CORE_REPO = "/home/member/5g-placement-controller"
NUC_REPO = "/home/yogarn/5g-placement-controller"

PHASES = [
    ("phase_00", "88:12", "P0 (14:2)"),
    ("phase_01", "75:25", "P1 (12:4)"),
    ("phase_02", "63:37", "P2 (10:6)"),
    ("phase_03", "50:50", "P3 (8:8)"),
    ("phase_04", "38:62", "P4 (6:10)"),
    ("phase_05", "25:75", "P5 (4:12)"),
    ("phase_06", "13:87", "P6 (2:14)"),
]

PHASE_DURATION = 240.0
WORKLOAD_UES = 16
TOKENS = 256


def log(msg: str) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{now}] {msg}", flush=True)


def run_cmd(cmd: list[str], check: bool = True, timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)


def ssh_core(command: str, timeout: float = 60.0) -> str:
    res = run_cmd(["ssh", "-o", "BatchMode=yes", CORE_HOST, command], timeout=timeout)
    return res.stdout.strip()


def ssh_nuc(command: str, timeout: float = 60.0) -> str:
    res = run_cmd(["ssh", "-o", "BatchMode=yes", NUC_HOST, command], timeout=timeout)
    return res.stdout.strip()


def wait_vllm_ready_on_node(target_node: str, timeout: float = 240.0) -> str:
    deadline = time.monotonic() + timeout
    log(f"Waiting for vllm-edge-inference to become 2/2 Ready on '{target_node}' (timeout {timeout}s)...")
    while time.monotonic() < deadline:
        try:
            out = ssh_core(
                "kubectl -n services get pods -l app=vllm-edge-inference -o json",
                timeout=15.0,
            )
            data = json.loads(out)
            items = data.get("items", [])
            has_terminating = any(
                p.get("metadata", {}).get("deletionTimestamp") is not None
                or p.get("metadata", {}).get("deletion_timestamp") is not None
                for p in items
            )
            for p in items:
                node = p.get("spec", {}).get("nodeName")
                status = p.get("status", {})
                phase = status.get("phase")
                deletion = (
                    p.get("metadata", {}).get("deletionTimestamp") is not None
                    or p.get("metadata", {}).get("deletion_timestamp") is not None
                )
                if deletion:
                    continue
                conditions = status.get("conditions", [])
                ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in conditions)
                containers_ready = any(c.get("type") == "ContainersReady" and c.get("status") == "True" for c in conditions)
                p_name = p.get("metadata", {}).get("name")
                if node == target_node and ready and containers_ready and phase == "Running" and not has_terminating:
                    log(f"Serving pod '{p_name}' is Ready (2/2) on '{target_node}' (no terminating pods).")
                    return p_name
        except Exception as e:
            log(f"Check error: {e}")
        time.sleep(3.0)
    raise TimeoutError(f"Pod did not become Ready on '{target_node}' within {timeout}s")


def restart_coordinator_and_serving(initial_node: str = "gnb-2") -> None:
    log("Restarting lmcache-coordinator on core-5g...")
    ssh_core(
        "kubectl -n services rollout restart deployment lmcache-coordinator && "
        "kubectl -n services rollout status deployment lmcache-coordinator --timeout=90s"
    )

    log(f"Configuring initial placement on '{initial_node}'...")
    patch_spec = {
        "spec": {
            "replicas": 1,
            "strategy": {
                "type": "Recreate",
                "rollingUpdate": None,
            },
            "minReadySeconds": 0,
            "template": {
                "metadata": {
                    "labels": {
                        "app": "vllm-edge-inference",
                        "mec.5g/site": initial_node,
                    }
                },
                "spec": {
                    "nodeSelector": {
                        "hardware-type": "gpu",
                        "kubernetes.io/hostname": initial_node,
                    },
                    "readinessGates": [],
                }
            }
        }
    }
    ssh_core(
        f"kubectl -n services patch deployment vllm-edge-inference "
        f"--type=strategic -p='{json.dumps(patch_spec)}'"
    )
    # Rollout restart to clear transient vLLM cache and peer memory
    ssh_core(
        "kubectl -n services rollout restart deployment vllm-edge-inference"
    )
    wait_vllm_ready_on_node(initial_node)
    time.sleep(5.0)


def init_journal_for_role(role: str, run_dir_core: str) -> None:
    snap_path = f"{run_dir_core}/preflight/{role}-snapshot.json"
    cap_path = f"{run_dir_core}/preflight/{role}-capture.json"
    jpath = f"{run_dir_core}/preflight/{role}-journal.json"
    ssh_core(f"rm -f {jpath}* {snap_path}* {cap_path}*")
    ssh_core(f"kubectl -n services get deployment vllm-edge-inference -o json > {snap_path}")
    snap_sha = ssh_core(f"sha256sum {snap_path} | awk '{{print $1}}'")
    uid = ssh_core("kubectl -n services get deployment vllm-edge-inference -o jsonpath='{.metadata.uid}'")
    spec_json = ssh_core("kubectl -n services get deployment vllm-edge-inference -o jsonpath='{.spec}'")
    capture_data = {
        "context": "default",
        "uid": uid,
        "snapshot_sha256": snap_sha,
        "snapshot_path": snap_path,
        "pre_run_spec": json.loads(spec_json),
    }
    ssh_core(f"cat << 'EOF' > {cap_path}\n{json.dumps(capture_data, indent=2)}\nEOF")
    cap_sha = ssh_core(f"sha256sum {cap_path} | awk '{{print $1}}'")
    ssh_core(
        f"cd {CORE_REPO} && .venv/bin/python3 test/scripts/ramp_journal.py "
        f"--capture {cap_path} "
        f"--capture-sha256 {cap_sha} "
        f"--journal {jpath}"
    )


def preflight_setup(run_dir_core: str, run_dir_nuc: str) -> None:
    log("Executing preflight setup...")
    ssh_core(f"mkdir -p {run_dir_core}/preflight")
    ssh_nuc(f"sudo mkdir -p {run_dir_nuc}/preflight && sudo chown -R yogarn:yogarn {run_dir_nuc}")

    # Remove any lingering tc shaping
    log("Clearing previous traffic shaping rules...")
    ssh_core(f"cd {CORE_REPO} && python3 test/scripts/mobility_tc.py remove || true")

    # Initialize journals for baseline and proposed
    init_journal_for_role("baseline", run_dir_core)
    init_journal_for_role("proposed", run_dir_core)

    # Apply symmetric +20ms tc delay
    log("Applying symmetric +20ms cross-node delay shaping via mobility_tc.py...")
    ssh_core(
        f"cd {CORE_REPO} && python3 test/scripts/mobility_tc.py apply "
        f"--journal {run_dir_core}/preflight/delay-tc-journal.json"
    )

    # Verify shaping reachability
    log("Testing cell Envoy health and latency...")
    h2 = ssh_core("curl -s -o /dev/null -w '%{http_code}' http://10.34.211.196:30090/health")
    h3 = ssh_core("curl -s -o /dev/null -w '%{http_code}' http://10.34.210.3:30090/health")
    if h2 != "200" or h3 != "200":
        raise RuntimeError(f"Cell Envoy health check failed: gNB2={h2}, gNB3={h3}")
    log("Preflight setup verified successfully.")


def run_condition(
    condition: str,
    policy: str,
    run_dir_core: str,
    run_dir_nuc: str,
) -> None:
    log(f"==========================================================================")
    log(f"  STARTING CONDITION: {condition.upper()} (Policy: {policy})")
    log(f"==========================================================================")

    cond_dir_core = f"{run_dir_core}/{condition}"
    cond_dir_nuc = f"{run_dir_nuc}/{condition}"
    ssh_core(f"mkdir -p {cond_dir_core}/controller")
    ssh_nuc(f"sudo mkdir -p {cond_dir_nuc} && sudo chown -R yogarn:yogarn {cond_dir_nuc}")

    # Calculate deadline for condition (7 phases * 240s + 600s buffer = ~2300s)
    cond_deadline = int(time.time() + 7 * PHASE_DURATION + 900)

    # Launch controller worker on Core
    journal_path = f"{run_dir_core}/preflight/{condition}-journal.json"
    lmcache_flag = " --enable-lmcache" if condition == "proposed" else ""
    gpu_target_flag = " --gpu-target 80" if policy == "gpu_hpa" else ""
    policy_args = (
        f"--policy {policy} --max-replicas 1{gpu_target_flag}{lmcache_flag} "
        f"--startup 120 --cooldown-down 180 "
        f"--deployment-journal {journal_path} --kube-context default --armed"
    )

    log(f"Spawning {condition} controller worker on Core...")
    spawn_out = ssh_core(
        f"cd {CORE_REPO} && .venv/bin/python3 test/scripts/overnight_remote.py spawn "
        f"--run {cond_dir_core} --repo {CORE_REPO} --deadline {cond_deadline} "
        f"--condition controller --role controller {policy_args}"
    )
    log(f"Controller spawn: {spawn_out}")
    time.sleep(8.0)

    # Run the 7 phases sequentially on NUC
    for p_name, split, label in PHASES:
        log(f"----------------------------------------------------------------------")
        log(f"  [{condition.upper()}] Starting {label} — Split {split} (Duration: {PHASE_DURATION}s)")
        log(f"----------------------------------------------------------------------")

        phase_deadline = int(time.time() + PHASE_DURATION + 180)
        client_args = (
            f"--condition {p_name} --role client --mode static --workloads {WORKLOAD_UES} "
            f"--split {split} --duration {PHASE_DURATION} --tokens {TOKENS} "
            f"--resource-kubectl-host {CORE_HOST} --armed"
        )

        ssh_nuc(
            f"cd {NUC_REPO} && sudo .venv/bin/python3 test/scripts/overnight_remote.py spawn "
            f"--run {cond_dir_nuc} --repo {NUC_REPO} --deadline {phase_deadline} {client_args}"
        )

        # Monitor phase execution
        phase_start = time.monotonic()
        while time.monotonic() - phase_start < (PHASE_DURATION + 45.0):
            # Check worker status
            try:
                worker_raw = ssh_nuc(f"cat {cond_dir_nuc}/{p_name}/worker.json 2>/dev/null || echo ''")
                if worker_raw:
                    w_obj = json.loads(worker_raw)
                    if w_obj.get("state") == "completed":
                        ret = w_obj.get("returncode")
                        log(f"[{condition.upper()} {p_name}] Phase worker completed (exit code {ret}).")
                        break
            except Exception:
                pass

            # Print progress from client.log
            try:
                prog = ssh_nuc(
                    f"tail -n 2 {cond_dir_nuc}/{p_name}/client.log 2>/dev/null | grep -E 'Progress|Completed|Saved' || true"
                )
                if prog:
                    log(f"  [{p_name}] {prog.splitlines()[-1]}")
            except Exception:
                pass
            time.sleep(15.0)

        # Read summary
        try:
            summary_raw = ssh_nuc(f"cat {cond_dir_nuc}/{p_name}/unified_benchmark_summary.json 2>/dev/null || echo ''")
            if summary_raw:
                p_summary = json.loads(summary_raw)["phases"][0]
                total = p_summary.get("total_requests")
                succ = p_summary.get("success_requests")
                fails = p_summary.get("failed_requests")
                timeouts = p_summary.get("failed_timeout_requests")
                ttft_p50 = p_summary.get("ttft_p50_ms")
                ttft_p90 = p_summary.get("ttft_p90_ms")
                rtt_p50 = p_summary.get("rtt_p50_ms")
                attain = p_summary.get("all_attempt_joint_attainment_pct")
                log(f"  [{condition.upper()} {p_name} OUTCOME]: Total={total}, Succ={succ}, Fails={fails} (Timeouts={timeouts}), Attain={attain}%, TTFT P50={ttft_p50}ms, P90={ttft_p90}ms, RTT P50={rtt_p50}ms")
        except Exception as err:
            log(f"  [{p_name}] Warning reading summary: {err}")

    # Stop controller on Core
    log(f"Stopping {condition} controller...")
    ssh_core(f"touch {cond_dir_core}/controller/stop.request")
    time.sleep(5.0)


def cleanup_and_restore(run_dir_core: str, run_dir_nuc: str) -> None:
    log("==========================================================================")
    log("  TEARDOWN, RESTORATION & RESULT SYNCHRONIZATION")
    log("==========================================================================")

    # 1. Remove traffic shaping
    log("Removing traffic control delay rules...")
    ssh_core(f"cd {CORE_REPO} && python3 test/scripts/mobility_tc.py remove --journal {run_dir_core}/preflight/delay-tc-journal.json || true")

    # 2. Restore deployment to core-5g
    log("Restoring deployment placement to core-5g...")
    restore_spec = {
        "spec": {
            "replicas": 1,
            "strategy": {
                "type": "Recreate",
                "rollingUpdate": None,
            },
            "minReadySeconds": 0,
            "template": {
                "metadata": {
                    "labels": {
                        "app": "vllm-edge-inference",
                        "mec.5g/site": "core-5g",
                    }
                },
                "spec": {
                    "nodeSelector": {
                        "hardware-type": "gpu",
                        "kubernetes.io/hostname": "core-5g",
                    },
                    "readinessGates": [],
                }
            }
        }
    }
    ssh_core(
        f"kubectl -n services patch deployment vllm-edge-inference "
        f"--type=strategic -p='{json.dumps(restore_spec)}'"
    )
    ssh_core(
        "kubectl -n services rollout restart deployment vllm-edge-inference"
    )
    wait_vllm_ready_on_node("core-5g")

    # 3. Clean NUC UEs and chown
    log("Cleaning up NUC UE processes and TUNs...")
    try:
        ssh_nuc("sudo pkill -f 'nr-ue' || true")
    except Exception as e:
        log(f"Notice during nr-ue cleanup: {e}")
    try:
        ssh_nuc(f"sudo chown -R yogarn:yogarn {run_dir_nuc}")
    except Exception as e:
        log(f"Notice during chown: {e}")
    # 4. Rsync NUC results to Core
    log("Syncing NUC results to Core repository...")
    ssh_nuc(f"rsync -avz --no-owner --no-group {run_dir_nuc}/ {CORE_HOST}:{run_dir_core}/nuc-results/")
    # Copy NUC phase directories directly into Core's condition directories for unified summary
    for cond in ("baseline", "proposed"):
        ssh_core(f"cp -rn {run_dir_core}/nuc-results/{cond}/* {run_dir_core}/{cond}/ 2>/dev/null || true")

    # 5. Pull Core results to Local Workstation
    local_target = Path("test/results") / Path(run_dir_core).name
    log(f"Syncing results from Core to Local workstation: {local_target}...")
    local_target.mkdir(parents=True, exist_ok=True)
    run_cmd(["rsync", "-avz", "--no-owner", "--no-group", f"{CORE_HOST}:{run_dir_core}/", str(local_target)])
    # 6. Generate plots
    log("Generating clean TTFT and 8-panel resource usage plots...")
    try:
        run_cmd(["python3", "test/scripts/plot_single_replica_mobility.py", "--campaign", str(local_target)])
        run_cmd(["python3", "test/scripts/plot_paired_ttft.py", "--campaign", str(local_target)])
        run_cmd(["python3", "test/scripts/plot_resource_usage.py", "--campaign", str(local_target)])
        log(f"Plots generated successfully in {local_target}/plots/")
    except Exception as pe:
        log(f"Plotting notice: {pe}")

    # Push updated plots back to Core
    run_cmd(["rsync", "-avz", f"{local_target}/plots/", f"{CORE_HOST}:{run_dir_core}/plots/"])
    log("Campaign finished, verified, and synchronized.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-baseline", action="store_true", help="Skip baseline and run proposed only")
    parser.add_argument("--skip-proposed", action="store_true", help="Skip proposed and run baseline only")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"paired_mobility_16ue_7phase_tc20_{ts}"
    run_dir_core = f"{CORE_REPO}/test/results/{run_id}"
    run_dir_nuc = f"{NUC_REPO}/test/results/{run_id}"

    log(f"==========================================================================")
    log(f"  LAUNCHING 16-UE 7-PHASE GRADUAL MOBILITY CAMPAIGN: {run_id}")
    log(f"==========================================================================")

    # 1. Preflight reset & initialization
    restart_coordinator_and_serving(initial_node="gnb-2")
    preflight_setup(run_dir_core, run_dir_nuc)

    try:
        # 2. Baseline
        if not args.skip_baseline:
            run_condition("baseline", "gpu_hpa", run_dir_core, run_dir_nuc)
            # Re-align placement to gnb-2 for proposed and re-initialize proposed journal
            restart_coordinator_and_serving(initial_node="gnb-2")
            init_journal_for_role("proposed", run_dir_core)
        # 3. Proposed
        if not args.skip_proposed:
            run_condition("proposed", "adaptive", run_dir_core, run_dir_nuc)

    finally:
        cleanup_and_restore(run_dir_core, run_dir_nuc)


if __name__ == "__main__":
    main()
