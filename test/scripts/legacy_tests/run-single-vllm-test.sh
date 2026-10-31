#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Single-Run vLLM Latency & Response Time Tester
#
# Usage:
#   ./5g-placement-controller/test/run-single-vllm-test.sh [OPTIONS]
#
# Usage via UERANSIM nr-binder (testing through 5G RAN & UPF data path):
#   ./ueransim/build/nr-binder <UE_IP> 5g-placement-controller/test/run-single-vllm-test.sh [OPTIONS]
#
# Examples:
#   # List all vLLM pods
#   ./test/run-single-vllm-test.sh --list-pods
#
#   # Single test on specific pod
#   ./test/run-single-vllm-test.sh --pod vllm-edge-inference-5558696898-mctqg
#
#   # Single test on pod located on gnb-2
#   ./test/run-single-vllm-test.sh --node gnb-2
#
#   # Capture only the raw RTT (ms) value into a bash variable
#   LATENCY=$(./test/run-single-vllm-test.sh --node gnb-2 --raw)
#   echo "Pod response time: ${LATENCY} ms"
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/test_single_vllm_pod.py"

if [[ -f "${SCRIPT_DIR}/../.venv/bin/python3" ]]; then
  PYTHON_BIN="${SCRIPT_DIR}/../.venv/bin/python3"
elif command -v python3 &>/dev/null; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

exec "${PYTHON_BIN}" "${PYTHON_SCRIPT}" "$@"

