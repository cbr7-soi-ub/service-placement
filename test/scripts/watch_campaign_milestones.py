#!/usr/bin/env python3
"""Coarse milestone-oriented campaign watcher for counterbalanced Arm A."""
import csv
import json
import subprocess
import sys
import time

CLIENT_HOST = "member@10.34.211.6"
GUARD_PATH = "/home/member/5g-placement-controller/test/results/ba_300s_20261111_counterbalanced/arm_a/guard/guard.json"
NUC_CSV_PATH = "/home/member/5g-placement-controller/test/results/ba_300s_20261111_counterbalanced/arm_a/arm_a/unified_benchmark_summary.csv"

def get_nuc_file(path: str) -> str:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", CLIENT_HOST, f"sudo -n cat {path} 2>/dev/null"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    return res.stdout if res.returncode == 0 else ""

def main():
    print(f"[{time.strftime('%X')}] Watching 11-phase Arm A progression...", flush=True)
    last_phase_count = 0
    start_time = time.time()

    while True:
        # Check guard status
        guard_raw = get_nuc_file(GUARD_PATH)
        if guard_raw.strip():
            try:
                g = json.loads(guard_raw)
                state = g.get("state")
                if state in ("completed", "failed", "unknown", "expired", "stopping"):
                    print(f"\n[{time.strftime('%X')}] Guard reached terminal state: {state}", flush=True)
                    print(f"  Rollback: {g.get('rollback')}, Drain: {g.get('drain_verified')}", flush=True)
                    if g.get("error"):
                        print(f"  Error: {g.get('error')}", flush=True)
                    if state == "completed":
                        break
                    elif state in ("failed", "unknown", "expired"):
                        sys.exit(1)
            except Exception:
                pass

        # Check completed phases
        csv_raw = get_nuc_file(NUC_CSV_PATH)
        if csv_raw.strip():
            try:
                lines = [l for l in csv_raw.splitlines() if l.strip()]
                reader = list(csv.DictReader(lines))
                count = len(reader)
                if count > last_phase_count:
                    for p in reader[last_phase_count:]:
                        elapsed_min = (time.time() - start_time) / 60
                        print(
                            f"[{time.strftime('%X')} | +{elapsed_min:.1f}m] Phase {p.get('phase')} ({p.get('workload_ue')} UEs) COMPLETED:\n"
                            f"    Success: {p.get('success_requests')}/{p.get('total_requests')} | Fail: {p.get('failed_requests')} | "
                            f"TTFT P50: {float(p.get('ttft_p50_ms', 0)):.1f}ms | TTFT P90: {float(p.get('ttft_p90_ms', 0)):.1f}ms | "
                            f"TTFT Viol: {float(p.get('ttft_slo_violation_pct', 0)):.2f}% | Goodput: {p.get('goodput_slo_requests')} reqs",
                            flush=True
                        )
                    last_phase_count = count
                    if count >= 11:
                        print(f"[{time.strftime('%X')}] All 11 phases recorded in summary CSV! Waiting for guard drain...", flush=True)
            except Exception:
                pass

        time.sleep(25)

if __name__ == "__main__":
    main()
