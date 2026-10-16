#!/usr/bin/env bash
# ==============================================================================
# Automated 5G AI Edge Profiling Suite (128 -> 512 -> 1024 Tokens)
# Usage: ./nr-binder <UE_IP> ./run-all-profiling.sh [VLLM_URL]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_URL="${1:-http://10.34.211.196:30090/v1/chat/completions}"

echo "================================================================="
echo "   STARTING 5G AI EDGE SLO PROFILING SUITE                      "
echo "   Target URL: ${VLLM_URL}                                      "
echo "================================================================="
echo ""

echo "[1/3] Running 128 Tokens Profiling..."
"${SCRIPT_DIR}/profile-vllm-128.sh" "${VLLM_URL}"
echo ""
echo "[*] Waiting 5 seconds for Prometheus and Envoy window to settle..."
sleep 5

echo "[2/3] Running 512 Tokens Profiling..."
"${SCRIPT_DIR}/profile-vllm-512.sh" "${VLLM_URL}"
echo ""
echo "[*] Waiting 5 seconds for Prometheus and Envoy window to settle..."
sleep 5

echo "[3/3] Running 1024 Tokens Profiling..."
"${SCRIPT_DIR}/profile-vllm-1024.sh" "${VLLM_URL}"
echo ""

echo "================================================================="
echo "   ALL 3 PROFILING TESTS COMPLETED                              "
echo "   Check your Grafana dashboard to see the 3 distinct pulses!   "
echo "================================================================="

