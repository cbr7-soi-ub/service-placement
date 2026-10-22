#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Sustained Load Testing Runner (Closed-Loop & Poisson)
#
# Usage via nr-binder:
#   ./ueransim/build/nr-binder <UE_IP> 5g-placement-controller/test/run-sustained-load.sh [OPTIONS]
#
# Examples:
#   # Run closed-loop concurrency test across 1-, 2-, and 3-replica regimes:
#   ./ueransim/build/nr-binder 10.63.1.5 test/run-sustained-load.sh --mode closed_loop --stages "10 25 50 75 100 125 150" --duration 180
#
#   # Run open-loop Poisson arrival test:
#   ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/run-sustained-load.sh --mode poisson --stages "5 10 15 20 25 30"
# ==============================================================================
set -euo pipefail

ulimit -n 65535 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/sustained_load_test.py"

if [[ -f "${SCRIPT_DIR}/../.venv/bin/python3" ]]; then
  PYTHON_BIN="${SCRIPT_DIR}/../.venv/bin/python3"
elif command -v python3 &>/dev/null; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

"${PYTHON_BIN}" "${PYTHON_SCRIPT}" "$@"

