#!/usr/bin/env python3
"""Automated 7-phase scaling + UE-mobility comparison campaign (Proposed vs Baseline).

Runs cleanly on `core` while driving 24 reserved UERANSIM subscribers on `core-icn`:
  1. Preflight safety checks on `core` and `core-icn` (zero disruption to thesis stack).
  2. Snapshots `services/vllm-edge-inference` and applies strictly-scoped port-8000
     `tc netem` delay (`--tc-ms`, default 10ms one-way / 20ms cross-node RTT).
  3. Runs each requested arm sequentially (`proposed`, then `baseline`):
     - Resets `vllm-edge-inference` to 1 clean cold replica on `core-5g`.
     - Waits for the 15s UE telemetry window to clear between arms.
     - Launches `PodObserver` (5s pod inventory sampling + dynamic `apply-pod` tc).
     - Launches `controller/main.py --loop` (`adaptive` TTFT+SMF vs `gpu_hpa`).
     - Executes 7-phase `unified_benchmark_runner.py --auto-switch-ues` on `core-icn`.
     - Collects UE benchmark artifacts back onto `core`.
  4. Always tears down journaled `tc` qdiscs and restores `vllm-edge-inference`.
  5. Generates comparison plots via `plot_cbr_campaign.py`.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request

DEFAULT_SCHEDULE = "4:3:1,10:8:2,18:15:3,24:20:4,18:6:12,10:2:8,4:1:3"
DEFAULT_UE_HOST = "member@10.34.211.6"
DEFAULT_UE_REPO = "/home/member/service-placement"
DEFAULT_PROM_URL = "http://10.34.211.140:30991"
DEFAULT_TELEMETRY_URL = "http://10.34.211.140:31670/observations"
DEFAULT_NR_UE_BIN = "/home/member/5g-ai-edge/ueransim/build/nr-ue"
NODES = ("core-5g", "gnb-2", "gnb-3")


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def run_cmd(
    cmd: list[str],
    *,
    check: bool = True,
    timeout: float = 60.0,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        capture_output=True,
        text=True,
        timeout=timeout,
        input=input_text,
    )


def kubectl_json(args: list[str], timeout: float = 20.0) -> dict[str, Any]:
    out = run_cmd(["kubectl", *args, "-o", "json"], timeout=timeout).stdout
    return json.loads(out)


def ssh_ue(
    ue_host: str,
    script: str,
    *,
    check: bool = True,
    timeout: float = 60.0,
    input_text: str | None = None,
    stream_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ue_host, script]
    if stream_output:
        return subprocess.run(cmd, check=check, text=True, timeout=timeout)
    return run_cmd(cmd, check=check, timeout=timeout, input_text=input_text)


def parse_schedule(raw: str) -> list[dict[str, int | str]]:
    """Validate `total:gnb2:gnb3` schedule entries."""
    phases: list[dict[str, int | str]] = []
    for idx, entry in enumerate(raw.split(","), start=1):
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) != 3 or any(not p.isdecimal() for p in parts):
            raise ValueError(f"Invalid schedule entry {entry!r}; expected total:gnb2:gnb3")
        total, gnb2, gnb3 = map(int, parts)
        if total < 1 or gnb2 + gnb3 != total:
            raise ValueError(f"Schedule entry {entry!r} counts must be >=0 and sum to {total}")
        if total > 50:
            raise ValueError(f"Schedule entry {entry!r} exceeds owned UE pool limit (50)")
        phases.append({
            "phase": f"phase_{idx:02d}",
            "total": total,
            "gnb2": gnb2,
            "gnb3": gnb3,
            "split": f"{gnb2}:{gnb3}",
        })
    if not phases:
        raise ValueError("Schedule must contain at least one phase")
    return phases


def http_status(url: str, timeout: float = 4.0) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(resp.status)
    except Exception:
        return 0


def read_ue_telemetry_token() -> str:
    raw = run_cmd(
        [
            "kubectl",
            "-n",
            "cbr-placement",
            "get",
            "secret",
            "ue-telemetry-token",
            "-o",
            "jsonpath={.data.token}",
        ],
        timeout=15.0,
    ).stdout.strip()
    token = base64.b64decode(raw).decode("utf-8").strip()
    if not token:
        raise RuntimeError("Decoded ue-telemetry-token secret is empty")
    return token


def _pod_qdisc_is_noqueue(namespace: str, pod: str, container: str) -> tuple[bool, str]:
    out = run_cmd(
        ["kubectl", "-n", namespace, "exec", pod, "-c", container, "--", "tc", "-j", "qdisc", "show", "dev", "eth0"],
        timeout=15.0,
    ).stdout
    qdiscs = json.loads(out)
    ok = len(qdiscs) == 1 and qdiscs[0].get("kind") == "noqueue"
    return ok, out.strip()


def preflight_checks(
    *,
    ue_host: str,
    ue_repo: str,
    prom_url: str,
    telemetry_url: str,
    schedule: list[dict[str, int | str]],
) -> None:
    """Verify cluster & UE host health before mutating any state."""
    max_ues = max(int(p["total"]) for p in schedule)
    if max_ues > 24:
        log(f"WARNING: max UEs ({max_ues}) > 24 reserved subscribers; check Open5GS UDM DB.")

    # 1. Endpoints on core
    base_collector = telemetry_url.rsplit("/", 1)[0]
    checks = [
        ("cbr-placement Prometheus", f"{prom_url.rstrip('/')}/-/ready"),
        ("cbr-placement UE Collector", f"{base_collector}/health"),
        ("gnb-2 Envoy/vLLM (:30090)", "http://10.34.211.196:30090/health"),
        ("gnb-3 Envoy/vLLM (:30090)", "http://10.34.210.3:30090/health"),
        ("core-5g Envoy/vLLM (:30090)", "http://10.34.211.140:30090/health"),
    ]
    for label, url in checks:
        code = http_status(url)
        if code != 200:
            raise RuntimeError(f"Preflight endpoint check failed for {label} ({url}): HTTP {code}")
    log("Endpoint health checks passed (Prometheus, UE Collector, core-5g/gnb-2/gnb-3 vLLM).")

    # 2. GPU nodes ready
    nodes_data = kubectl_json(["get", "nodes"])
    ready_gpu_nodes = set()
    for node in nodes_data.get("items", []):
        labels = node.get("metadata", {}).get("labels", {})
        if labels.get("hardware-type") != "gpu":
            continue
        conds = node.get("status", {}).get("conditions", [])
        if any(c.get("type") == "Ready" and c.get("status") == "True" for c in conds):
            ready_gpu_nodes.add(node["metadata"]["name"])
    missing_nodes = set(NODES) - ready_gpu_nodes
    if missing_nodes:
        raise RuntimeError(f"Preflight failed: GPU nodes not Ready: {sorted(missing_nodes)}")
    log(f"GPU nodes Ready: {sorted(ready_gpu_nodes)}")

    # 3. Clean noqueue tc state on UPFs & current vLLM pods
    for upf_pod in ("upf-gnb-2-0", "upf-gnb-3-0"):
        ok, raw = _pod_qdisc_is_noqueue("open5gs", upf_pod, "upf")
        if not ok:
            raise RuntimeError(f"Preflight failed: {upf_pod} eth0 has preexisting tc qdisc: {raw}")
    vllm_pods = kubectl_json(["-n", "services", "get", "pods", "-l", "app=vllm-edge-inference"])
    running_vllm = [p for p in vllm_pods.get("items", []) if p.get("status", {}).get("phase") == "Running"]
    if not running_vllm:
        raise RuntimeError("Preflight failed: no Running vllm-edge-inference pods in services namespace")
    for p in running_vllm:
        pname = p["metadata"]["name"]
        ok, raw = _pod_qdisc_is_noqueue("services", pname, "vllm-serve")
        if not ok:
            raise RuntimeError(f"Preflight failed: {pname} eth0 has preexisting tc qdisc: {raw}")
    log("Traffic-control preflight clean (`noqueue` on UPFs and serving pods).")

    # 4. UE Collector secret readable
    read_ue_telemetry_token()
    log("Secret cbr-placement/ue-telemetry-token readable.")

    # 5. Remote UE host (core-icn) checks
    remote_check = f"""set -euo pipefail
sudo -n true
test -d {shlex.quote(ue_repo)}
test -x {shlex.quote(ue_repo)}/.venv/bin/python3
test -x {shlex.quote(DEFAULT_NR_UE_BIN)}
{shlex.quote(ue_repo)}/.venv/bin/python3 -c "import aiohttp, numpy, requests, yaml"
if ps -eo comm | grep -qx nr-ue; then
  echo "ACTIVE_NR_UE" >&2
  exit 11
fi
if ip -o link show | grep -q uesimtun; then
  echo "ACTIVE_UESIMTUN" >&2
  exit 12
fi
echo "UE_HOST_OK"
"""
    res = ssh_ue(ue_host, remote_check, timeout=25.0)
    if "UE_HOST_OK" not in res.stdout:
        raise RuntimeError(f"Unexpected UE host preflight response: {res.stdout} {res.stderr}")
    log(f"UE host {ue_host} ready (sudo OK, repo+venv OK, no active nr-ue/uesimtun).")


def _pod_inventory() -> list[dict[str, Any]]:
    pods = kubectl_json(["-n", "services", "get", "pods", "-l", "app=vllm-edge-inference"]).get("items", [])
    items = []
    for p in pods:
        meta = p.get("metadata", {})
        status = p.get("status", {})
        conds = status.get("conditions", [])
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in conds)
        deleting = meta.get("deletionTimestamp") is not None or meta.get("deletion_timestamp") is not None
        items.append({
            "name": meta.get("name"),
            "uid": meta.get("uid"),
            "node": p.get("spec", {}).get("nodeName"),
            "phase": status.get("phase"),
            "ready": bool(ready and status.get("phase") == "Running" and not deleting),
            "deleting": deleting,
        })
    return items


class PodObserverAndTcSync:
    """Background 5s pod-placement sampler + dynamic tc applier for newly scaled pods."""

    def __init__(
        self,
        *,
        repo_root: Path,
        output_path: Path,
        tc_journal: Path,
        tc_ms: float,
        interval_sec: float = 5.0,
    ) -> None:
        self._repo_root = repo_root
        self._output_path = output_path
        self._tc_journal = tc_journal
        self._tc_ms = tc_ms
        self._interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._shaped_pods: set[str] = set()
        self._load_existing_shaped_pods()

    def _load_existing_shaped_pods(self) -> None:
        if self._tc_journal.exists():
            try:
                data = json.loads(self._tc_journal.read_text(encoding="utf-8"))
                for item in data.get("serving", []):
                    if item.get("pod") and item.get("owned"):
                        self._shaped_pods.add(item["pod"])
            except Exception:
                pass

    def start(self) -> None:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)

    def _ensure_pod_tc(self, pod_name: str, node_name: str) -> None:
        if pod_name in self._shaped_pods:
            return
        self._load_existing_shaped_pods()
        if pod_name in self._shaped_pods:
            return
        tc_script = self._repo_root / "test" / "scripts" / "mobility_tc.py"
        res = run_cmd(
            [
                sys.executable,
                str(tc_script),
                "apply-pod",
                "--pod",
                pod_name,
                "--node",
                node_name,
                "--journal",
                str(self._tc_journal),
                "--delay-ms",
                f"{self._tc_ms:g}",
            ],
            check=False,
            timeout=30.0,
        )
        if res.returncode == 0 or "already appears in shaping journal" in (res.stderr + res.stdout):
            self._shaped_pods.add(pod_name)
            log(f"[TC-SYNC] Applied {self._tc_ms:g}ms shaping to new serving pod {pod_name} on {node_name}")
        else:
            log(f"[TC-SYNC] WARNING: apply-pod failed for {pod_name}: {res.stderr.strip()}")

    def _sample_once(self) -> None:
        pods = _pod_inventory()
        ready_counts = {n: 0 for n in NODES}
        pending_counts = {n: 0 for n in NODES}
        pending_unscheduled = 0
        for pod in pods:
            node = pod.get("node")
            if pod["ready"] and node in ready_counts:
                ready_counts[node] += 1
                self._ensure_pod_tc(pod["name"], node)
            elif not pod["deleting"]:
                if node in pending_counts:
                    pending_counts[node] += 1
                else:
                    pending_unscheduled += 1
        rec = {
            "timestamp": time.time(),
            "ready_total": sum(ready_counts.values()),
            "pending_total": sum(pending_counts.values()) + pending_unscheduled,
            "nodes": ready_counts,
            "pending_nodes": pending_counts,
            "pending_unscheduled": pending_unscheduled,
            "pods": pods,
        }
        with self._output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._sample_once()
            except Exception as exc:
                log(f"[POD-OBSERVER] sample error: {exc}")
            sleep_s = max(0.2, self._interval_sec - (time.monotonic() - started))
            self._stop.wait(timeout=sleep_s)


def wait_single_ready_vllm(target_node: str | None = None, timeout: float = 240.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pods = _pod_inventory()
        terminating = [p for p in pods if p["deleting"]]
        ready = [p for p in pods if p["ready"]]
        if not terminating and len(pods) == 1 and len(ready) == 1:
            if target_node is None or ready[0]["node"] == target_node:
                return ready[0]
        time.sleep(3.0)
    raise TimeoutError(f"vllm-edge-inference did not settle to 1 Ready pod within {timeout}s")


def reset_vllm_for_arm(prerun_spec: dict[str, Any]) -> None:
    """Reset `vllm-edge-inference` cleanly to 1 cold replica matching pre-run affinity."""
    log("Resetting vllm-edge-inference to 1 clean replica on core-5g...")
    tpl_spec = prerun_spec.get("template", {}).get("spec", {})
    patch_body: dict[str, Any] = {
        "spec": {
            "replicas": 1,
            "strategy": prerun_spec.get("strategy", {"type": "Recreate"}),
            "template": {
                "metadata": {
                    "annotations": None,
                },
                "spec": {
                    "nodeSelector": {
                        "hardware-type": "gpu",
                        "kubernetes.io/hostname": None,
                        "site": None,
                    },
                    "affinity": tpl_spec.get("affinity"),
                    "readinessGates": None,
                },
            },
        }
    }
    run_cmd(
        [
            "kubectl",
            "-n",
            "services",
            "patch",
            "deployment",
            "vllm-edge-inference",
            "--type=merge",
            "-p",
            json.dumps(patch_body),
        ],
        timeout=30.0,
    )
    run_cmd(
        ["kubectl", "-n", "services", "rollout", "restart", "deployment", "vllm-edge-inference"],
        timeout=30.0,
    )
    pod = wait_single_ready_vllm(target_node="core-5g", timeout=240.0)
    # Restart LMCache coordinator to drop stale KV directory entries from prior arm
    run_cmd(
        ["kubectl", "-n", "services", "rollout", "restart", "deployment", "lmcache-coordinator"],
        timeout=30.0,
    )
    run_cmd(
        ["kubectl", "-n", "services", "rollout", "status", "deployment", "lmcache-coordinator", "--timeout=90s"],
        timeout=100.0,
    )
    log(f"vLLM reset complete: {pod['name']} Ready on {pod['node']}.")


def restore_vllm_deployment(prerun_spec: dict[str, Any]) -> None:
    """Restore `vllm-edge-inference` replicas/selectors to pre-run state."""
    log("Restoring vllm-edge-inference to pre-run Deployment configuration...")
    tpl_spec = prerun_spec.get("template", {}).get("spec", {})
    orig_replicas = int(prerun_spec.get("replicas", 1) or 1)
    orig_ns = dict(tpl_spec.get("nodeSelector") or {"hardware-type": "gpu"})
    # Ensure transient hostname pin is removed unless it existed originally
    if "kubernetes.io/hostname" not in orig_ns:
        orig_ns["kubernetes.io/hostname"] = None
    if "site" not in orig_ns:
        orig_ns["site"] = None

    patch_body: dict[str, Any] = {
        "spec": {
            "replicas": orig_replicas,
            "strategy": prerun_spec.get("strategy"),
            "template": {
                "metadata": {"annotations": None},
                "spec": {
                    "nodeSelector": orig_ns,
                    "affinity": tpl_spec.get("affinity"),
                    "readinessGates": tpl_spec.get("readinessGates") or None,
                },
            },
        }
    }
    run_cmd(
        [
            "kubectl",
            "-n",
            "services",
            "patch",
            "deployment",
            "vllm-edge-inference",
            "--type=merge",
            "-p",
            json.dumps(patch_body),
        ],
        timeout=30.0,
    )
    if orig_replicas == 1:
        pod = wait_single_ready_vllm(timeout=240.0)
        log(f"vLLM restored to 1 Ready pod ({pod['name']} on {pod['node']}).")


def build_controller_cmd(
    *,
    arm: str,
    args: argparse.Namespace,
    telemetry_path: Path,
) -> list[str]:
    base = [
        sys.executable,
        str(Path(__file__).resolve().parents[2] / "controller" / "main.py"),
        "--use-ttft",
        "--slo-ms",
        str(args.slo_ms),
        "--poll-interval",
        str(args.poll_interval),
        "--cooldown-down",
        str(args.cooldown_down),
        "--max-replicas",
        str(args.max_replicas),
        "--prom-url",
        args.prom_url,
        "--loop",
        "--telemetry-file",
        str(telemetry_path),
    ]
    if arm == "proposed":
        base.extend([
            "--policy",
            "adaptive",
            "--startup-lag",
            str(args.startup_lag),
        ])
    elif arm == "baseline":
        base.extend([
            "--policy",
            "gpu_hpa",
            "--gpu-target-util",
            "80",
            "--disable-lmcache",
        ])
    else:
        raise ValueError(f"Unsupported campaign arm: {arm!r}")
    return base


def run_arm(
    *,
    arm: str,
    args: argparse.Namespace,
    repo_root: Path,
    run_dir: Path,
    tc_journal: Path,
    prerun_spec: dict[str, Any],
    token: str,
) -> None:
    log("=" * 72)
    log(f"STARTING ARM: {arm.upper()} | Schedule={args.schedule} | Phase={args.phase_duration}s")
    log("=" * 72)

    arm_dir = run_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    reset_vllm_for_arm(prerun_spec)

    # Allow 15s UE Collector & Prometheus sliding window to empty completely between arms
    log("Waiting 18s for fresh telemetry window...")
    time.sleep(18.0)

    observer = PodObserverAndTcSync(
        repo_root=repo_root,
        output_path=arm_dir / "pod_distribution.jsonl",
        tc_journal=tc_journal,
        tc_ms=args.tc_ms,
        interval_sec=5.0,
    )
    observer.start()

    ctrl_log_fh = (arm_dir / "controller.log").open("w", encoding="utf-8")
    ctrl_cmd = build_controller_cmd(
        arm=arm,
        args=args,
        telemetry_path=arm_dir / "controller_telemetry.jsonl",
    )
    ctrl_proc = subprocess.Popen(
        ctrl_cmd,
        cwd=str(repo_root),
        stdout=ctrl_log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log(f"Controller started for {arm} (PID={ctrl_proc.pid})")
    time.sleep(5.0)
    if ctrl_proc.poll() is not None:
        ctrl_log_fh.close()
        observer.stop()
        raise RuntimeError(f"Controller exited early for {arm} (code={ctrl_proc.returncode}); check {arm_dir / 'controller.log'}")

    ue_out_dir = f"{args.ue_repo}/test/results/{args.run_id}/{arm}"
    ue_runner_log = arm_dir / "ue_runner.log"
    remote_token_file = f"/tmp/.ue_tok_{args.run_id}_{arm}"
    try:
        # Stage token safely into 0600 file over SSH stdin
        ssh_ue(
            args.ue_host,
            f"umask 077 && cat > {shlex.quote(remote_token_file)}",
            input_text=token,
            timeout=15.0,
        )

        # Verify vLLM endpoints are healthy from UE host right before launch
        ue_cmd_parts = [
            f"{args.ue_repo}/.venv/bin/python3",
            f"{args.ue_repo}/test/unified_benchmark_runner.py",
            "--mode",
            arm,
            "--use-cell-endpoints",
            "--auto-switch-ues",
            "--auto-detect-tuns",
            "--phase-schedule",
            args.schedule,
            "--phase-duration",
            str(args.phase_duration),
            "--max-tokens",
            str(args.max_tokens),
            "--ttft-slo-threshold-ms",
            str(args.slo_ms),
            "--slo-threshold-ms",
            "3000",
            "--warmup",
            "1",
            "--prom-url",
            args.prom_url,
            "--ue-telemetry-url",
            args.telemetry_url,
            "--output-dir",
            ue_out_dir,
        ]
        quoted_cmd = " ".join(shlex.quote(c) for c in ue_cmd_parts)
        remote_script = f"""set -euo pipefail
trap 'rm -f {shlex.quote(remote_token_file)}' EXIT
cd {shlex.quote(args.ue_repo)}
sudo -n sh -c 'export UE_TELEMETRY_TOKEN="$(cat "$1")"; shift; exec "$@"' _ {shlex.quote(remote_token_file)} {quoted_cmd}
sudo -n chown -R "$(id -un):$(id -gn)" {shlex.quote(ue_out_dir)}
"""
        log(f"Launching 7-phase UE workload on {args.ue_host} -> {ue_out_dir}...")
        phases_count = len(parse_schedule(args.schedule))
        ue_timeout = phases_count * (args.phase_duration + 60.0) + 300.0
        proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", args.ue_host, remote_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        with ue_runner_log.open("w", encoding="utf-8") as logf:
            assert proc.stdout is not None
            deadline = time.monotonic() + ue_timeout
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                if time.monotonic() > deadline:
                    proc.terminate()
                    raise TimeoutError(f"UE workload exceeded {ue_timeout:.0f}s")
            ret = proc.wait(timeout=30.0)
        if ret != 0:
            raise RuntimeError(f"UE runner exited with status {ret} for arm={arm}")
    finally:
        # Ensure remote token removed even on early error/interrupt
        try:
            ssh_ue(args.ue_host, f"rm -f {shlex.quote(remote_token_file)}", check=False, timeout=10.0)
        except Exception:
            pass
        if ctrl_proc.poll() is None:
            ctrl_proc.send_signal(signal.SIGTERM)
            try:
                ctrl_proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                ctrl_proc.kill()
                ctrl_proc.wait()
        ctrl_log_fh.close()
        observer.stop()

    log(f"Collecting UE benchmark results from {args.ue_host}:{ue_out_dir} -> {arm_dir}...")
    run_cmd(
        ["scp", "-q", "-r", f"{args.ue_host}:{ue_out_dir}/.", str(arm_dir)],
        timeout=120.0,
    )
    log(f"ARM {arm.upper()} completed and artifacts collected.")


def parse_args() -> argparse.Namespace:
    default_run_id = datetime.now().strftime("cbr_campaign_%Y%m%d_%H%M%S")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default=default_run_id, help="Campaign output folder name")
    p.add_argument("--schedule", default=DEFAULT_SCHEDULE, help=f"Comma-separated total:gnb2:gnb3 schedule (default: {DEFAULT_SCHEDULE})")
    p.add_argument("--phase-duration", type=float, default=60.0, help="Seconds per phase (default: 60)")
    p.add_argument("--tc-ms", type=float, default=10.0, help="One-way cross-node tc delay in ms (default: 10)")
    p.add_argument("--slo-ms", type=float, default=1000.0, help="TTFT SLO threshold in ms (default: 1000)")
    p.add_argument("--max-tokens", type=int, default=128, help="Max generation tokens per request (default: 128)")
    p.add_argument("--max-replicas", type=int, default=3, help="Max GPU replicas (default: 3)")
    p.add_argument("--poll-interval", type=float, default=15.0, help="Controller poll interval in seconds (default: 15)")
    p.add_argument("--startup-lag", type=float, default=60.0, help="Proposed startup guard lag in seconds (default: 60)")
    p.add_argument("--cooldown-down", type=float, default=60.0, help="Scale-down cooldown window in seconds (default: 60)")
    p.add_argument("--arms", default="proposed,baseline", help="Comma-separated arms order (default: proposed,baseline)")
    p.add_argument("--ue-host", default=DEFAULT_UE_HOST, help=f"UE host SSH target (default: {DEFAULT_UE_HOST})")
    p.add_argument("--ue-repo", default=DEFAULT_UE_REPO, help=f"Repo path on UE host (default: {DEFAULT_UE_REPO})")
    p.add_argument("--prom-url", default=DEFAULT_PROM_URL, help=f"Prometheus URL (default: {DEFAULT_PROM_URL})")
    p.add_argument("--telemetry-url", default=DEFAULT_TELEMETRY_URL, help=f"UE collector URL (default: {DEFAULT_TELEMETRY_URL})")
    p.add_argument("--preflight-only", action="store_true", help="Run read-only safety checks without mutating cluster or launching UEs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    schedule = parse_schedule(args.schedule)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ("proposed", "baseline"):
            raise ValueError(f"Unsupported arm {arm!r}; expected 'proposed' or 'baseline'")

    repo_root = Path(__file__).resolve().parents[2]
    run_dir = repo_root / "test" / "results" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log(f"Campaign Run ID : {args.run_id}")
    log(f"Schedule ({len(schedule)} phases x {args.phase_duration:g}s) : {args.schedule}")
    log(f"TC Delay        : {args.tc_ms:g}ms one-way cross-node ({2*args.tc_ms:g}ms RTT)")
    log(f"Arms            : {arms}")

    preflight_checks(
        ue_host=args.ue_host,
        ue_repo=args.ue_repo,
        prom_url=args.prom_url,
        telemetry_url=args.telemetry_url,
        schedule=schedule,
    )
    if args.preflight_only:
        log("Preflight-only mode succeeded with zero cluster mutations.")
        return

    prerun_dep = kubectl_json(["-n", "services", "get", "deployment", "vllm-edge-inference"])
    prerun_spec = prerun_dep["spec"]
    (run_dir / "prerun_vllm_deployment.json").write_text(json.dumps(prerun_dep, indent=2), encoding="utf-8")
    (run_dir / "campaign_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    token = read_ue_telemetry_token()
    tc_journal = run_dir / "tc-journal.json"
    tc_script = repo_root / "test" / "scripts" / "mobility_tc.py"

    try:
        log(f"Applying {args.tc_ms:g}ms tc shaping to UPFs and active serving pod...")
        run_cmd(
            [
                sys.executable,
                str(tc_script),
                "apply",
                "--journal",
                str(tc_journal),
                "--delay-ms",
                f"{args.tc_ms:g}",
            ],
            timeout=60.0,
        )
        for arm in arms:
            run_arm(
                arm=arm,
                args=args,
                repo_root=repo_root,
                run_dir=run_dir,
                tc_journal=tc_journal,
                prerun_spec=prerun_spec,
                token=token,
            )
    finally:
        if tc_journal.exists():
            log("Removing journaled tc shaping rules...")
            res = run_cmd(
                [sys.executable, str(tc_script), "remove", "--journal", str(tc_journal)],
                check=False,
                timeout=60.0,
            )
            if res.returncode != 0:
                log(f"WARNING: tc remove reported errors: {res.stderr.strip()}")
            else:
                log(res.stdout.strip())
        try:
            restore_vllm_deployment(prerun_spec)
        except Exception as exc:
            log(f"WARNING: failed restoring vllm-edge-inference: {exc}")

    if set(arms) >= {"proposed", "baseline"}:
        plot_script = repo_root / "test" / "scripts" / "plot_cbr_campaign.py"
        log(f"Generating comparison plots in {run_dir / 'plots'}...")
        run_cmd(
            [sys.executable, str(plot_script), "--run-dir", str(run_dir)],
            timeout=60.0,
        )
        log(f"Comparison plots ready under: {run_dir / 'plots'}")


if __name__ == "__main__":
    main()
