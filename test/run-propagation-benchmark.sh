#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Interleaved Propagation Delay & Telemetry Benchmark Runner
#
# Usage:
#   ./5g-placement-controller/test/run-propagation-benchmark.sh [OPTIONS]
#
# Usage via UERANSIM nr-binder (recommended):
#   ./ueransim/build/nr-binder <UE_IP> 5g-placement-controller/test/run-propagation-benchmark.sh [OPTIONS]
#
# Examples:
#   # Run 30 interleaved rounds across gnb-2 and gnb-3:
#   ./ueransim/build/nr-binder 10.63.1.5 test/run-propagation-benchmark.sh --targets gnb-2,gnb-3 --rounds 30
#
#   # Run 30 rounds on single target:
#   ./ueransim/build/nr-binder 10.63.1.5 test/run-propagation-benchmark.sh --node gnb-2 --rounds 30
#
#   # Run on Core UPF:
#   ./ueransim/build/nr-binder 172.16.45.2 test/run-propagation-benchmark.sh --node core --rounds 30
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/benchmark_propagation_delay.py"

if [[ -f "${SCRIPT_DIR}/../.venv/bin/python3" ]]; then
  PYTHON_BIN="${SCRIPT_DIR}/../.venv/bin/python3"
elif command -v python3 &>/dev/null; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

exec "${PYTHON_BIN}" "${PYTHON_SCRIPT}" "$@"

