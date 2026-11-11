#!/usr/bin/env python3
"""Milestone-oriented watcher for an active armed arm.

Checks periodically at coarse intervals (e.g. 25s), logs phase transitions,
and exits when guard.json reaches terminal status.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-dir", required=True, type=Path)
    parser.add_argument("--nuc-dir", required=True)
    parser.add_argument("--interval", type=float, default=25.0)
    args = parser.parse_args()

    guard_json = args.guard_dir / "guard.json"
    last_phase_count = 0
    start_time = time.time()

    print(f"[{time.strftime('%X')}] Watching arm under {args.guard_dir}...", flush=True)
    while True:
        if guard_json.exists():
            try:
                g_data = json.loads(guard_json.read_text())
                state = g_data.get("state")
                if state in ("completed", "failed", "unknown"):
                    print(f"[{time.strftime('%X')}] Guard reached terminal state: {state}", flush=True)
                    print(f"  Rollback: {g_data.get('rollback')}, Drain verified: {g_data.get('drain_verified')}", flush=True)
                    if g_data.get("error"):
                        print(f"  Error: {g_data.get('error')}", flush=True)
                    break
            except Exception:
                pass

        # Check completed phases via unified_benchmark_summary.csv on NUC
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "yogarn@nuc",
            f"sudo -n cat {args.nuc_dir}/*/unified_benchmark_summary.csv 2>/dev/null"
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if res.returncode == 0 and res.stdout.strip():
                lines = [l for l in res.stdout.splitlines() if l.strip()]
                count = max(0, len(lines) - 1)
                if count > last_phase_count:
                    reader = list(csv.DictReader(lines))
                    for p_data in reader[last_phase_count:]:
                        p_name = p_data.get("phase")
                        ue = p_data.get("workload_ue")
                        p90 = float(p_data.get("ttft_p90_ms", 0))
                        succ = p_data.get("success_requests")
                        fail = p_data.get("failed_requests")
                        slo_viol = p_data.get("ttft_slo_violation_pct")
                        elapsed = time.time() - start_time
                        print(
                            f"[{time.strftime('%X')} | +{elapsed/60:.1f}m] Phase completed: {p_name} ({ue} UEs) "
                            f"| TTFT P90: {p90:.1f}ms | Viol: {slo_viol}% | Success: {succ}, Fail: {fail}",
                            flush=True
                        )
                    last_phase_count = count
        except Exception:
            pass

        time.sleep(args.interval)

    return 0

if __name__ == "__main__":
    sys.exit(main())
