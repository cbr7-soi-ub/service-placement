"""Read-only routing inventory and bounded clock evidence for experiment review.

Reported scope limitations are not launch blockers unless the experiment contract
requires those measurements.
"""
from __future__ import annotations

import select
import shlex
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

_HOSTS = {
    "nuc": "yogarn@10.34.210.67",
    "core": "member@10.34.211.140",
    "gnb-2": "member@10.34.211.196",
    "gnb-3": "member@10.34.210.3",
}
_IPS = ("10.34.210.67", "10.34.211.140", "10.34.211.196", "10.34.210.3")
_SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5")


def _ssh_command(host: str, remote_command: str) -> list[str]:
    command = [*_SSH, host, remote_command]
    sudo_user = os.environ.get("SUDO_USER")
    if os.geteuid() == 0 and sudo_user:
        return ["sudo", "-n", "-u", sudo_user, "--", *command]
    return command


def _run(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"command": command, "returncode": None, "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}"}

def _clock(host: str) -> dict[str, Any]:
    # Establish SSH before timing so connection setup does not dominate bounds.
    # The timestamp is read between a local write and the corresponding read.
    script = ("import sys,time; print('READY',flush=True); "
              "sys.stdin.readline(); print(time.time_ns(),flush=True)")
    command = _ssh_command(host, shlex.join(["python3", "-u", "-c", script]))
    result: dict[str, Any] = {"command": command}
    proc = None
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1)
        assert proc.stdin is not None and proc.stdout is not None
        if not select.select([proc.stdout], [], [], 15)[0] or proc.stdout.readline().strip() != "READY":
            raise TimeoutError("remote clock handshake failed")
        mono_start = time.monotonic_ns()
        start = time.time_ns()
        proc.stdin.write("sample\n")
        proc.stdin.flush()
        if not select.select([proc.stdout], [], [], 10)[0]:
            raise TimeoutError("remote clock sample timed out")
        remote = int(proc.stdout.readline().strip())
        end = time.time_ns()
        mono_end = time.monotonic_ns()
        result.update({"local_start_ns": start, "local_end_ns": end,
                       "monotonic_elapsed_ns": mono_end - mono_start})
        if remote <= 0 or end < start or abs((end - start) - (mono_end - mono_start)) > 5_000_000:
            raise ValueError("invalid timestamp or local realtime discontinuity")
        result.update({"remote_timestamp_ns": remote, "offset_lower_ns": remote - end,
                       "offset_upper_ns": remote - start,
                       "assumption": "remote realtime does not step during the SSH exchange"})
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
    return result

def phase_gate(before: dict[str, Any], after: dict[str, Any], counter_issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine both boundary reports and counter health without upgrading their scope."""
    blockers = {"before": before["blockers"], "after": after["blockers"],
                "counters": counter_issues}
    return {"ready": before["ready"] is True and after["ready"] is True
                     and not any(blockers.values()), "blockers": blockers}


def collect_network_gate(output: Path, *, max_clock_bound_ms: float) -> dict[str, Any]:
    """Write a new immutable preflight artifact and return its report.

    max_clock_bound_ms bounds the worst pairwise clock offset among all hosts,
    including this workstation. Run again at each condition boundary. Samples
    are sequential and cannot prove clocks remain stable between boundaries.
    """
    if not math.isfinite(max_clock_bound_ms) or max_clock_bound_ms <= 0:
        raise ValueError("max_clock_bound_ms must be finite and positive")
    report: dict[str, Any] = {
        "schema": "ramp-network-gate-v1", "started_ns": time.time_ns(),
        "clock_bound_limit_ms": max_clock_bound_ms, "clocks": {}, "inventory": {},
        "blockers": [], "limitations": [
            "TCP retransmits are namespace-wide; interface attribution is not measured",
            "Host and route inventory does not identify each campaign UE's end-to-end packet path",
            "Boundary clock samples do not prove clock stability throughout a phase",
        ],
        "scope_note": "Read-only host/UPF inventory and bounded clock checks support routing and timeline review; no payload capture or per-interface TCP retransmit claim is made.",
    }
    intervals = [(0, 0)]
    for name, host in _HOSTS.items():
        clock = _clock(host)
        report["clocks"][name] = clock
        if "error" in clock:
            report["blockers"].append(f"clock read failed: {name}")
        else:
            intervals.append((clock["offset_lower_ns"], clock["offset_upper_ns"]))
        commands = {
            "hostname": "hostname",
            "addresses": "ip -br address",
            "routes": "ip route show table all",
            "route_lookups": " && ".join(f"ip route get {ip}" for ip in _IPS),
        }
        report["inventory"][name] = {
            key: _run(_ssh_command(host, command))
            for key, command in commands.items()
        }
        for key, result in report["inventory"][name].items():
            if result["returncode"] != 0:
                report["blockers"].append(f"inventory failed: {name}/{key}")
    core = _HOSTS["core"]
    report["inventory"]["pods"] = _run(_ssh_command(core, "kubectl get pods -A -o wide"))
    for pod in ("upf-gnb-2-0", "upf-gnb-3-0"):
        # Read only, with explicit container; capture addresses, routes, and identity.
        for label, command in (
            ("identity", f"kubectl -n open5gs get pod {pod} -o 'jsonpath={{.metadata.uid}}{{\" \"}}{{.spec.nodeName}}{{\" \"}}{{.status.podIP}}{{\" \"}}{{.status.containerStatuses[*].containerID}}'"),
            ("addresses", f"kubectl -n open5gs exec {pod} -c upf -- ip -br address"),
            ("routes", f"kubectl -n open5gs exec {pod} -c upf -- ip route show table all"),
            ("counters", f"kubectl -n open5gs exec {pod} -c upf -- cat /proc/net/dev"),
        ):
            key = f"{pod}/{label}"
            report["inventory"][key] = _run(_ssh_command(core, command))
            if report["inventory"][key]["returncode"] != 0:
                report["blockers"].append(f"inventory failed: {key}")
    if report["inventory"]["pods"]["returncode"] != 0:
        report["blockers"].append("inventory failed: pods")
    if len(intervals) == len(_HOSTS) + 1:
        # max difference between any two possible offsets, not just uncertainty.
        pairwise = max(upper - lower for i, (_, upper) in enumerate(intervals)
                       for j, (lower, _) in enumerate(intervals) if i != j)
        report["worst_pairwise_offset_bound_ms"] = pairwise / 1_000_000
        if pairwise > max_clock_bound_ms * 1_000_000:
            report["blockers"].append("clock pairwise offset bound exceeds limit")
    else:
        report["worst_pairwise_offset_bound_ms"] = None
    report["ready"] = not report["blockers"]
    report["finished_ns"] = time.time_ns()
    output = Path(output)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return report
