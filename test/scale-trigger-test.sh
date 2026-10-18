#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Sustained Autoscaling & Load Balancing Test Harness
#
# Runs sustained continuous load to evaluate the full autoscaling lifecycle:
#   - Normal operation under SLO
#   - Knee saturation & SLO violation
#   - Controller scale-up trigger
#   - ~60s pod startup & model loading while traffic continuously flows
#   - 2-instance steady-state load balancing
#   - Load ramp-down & scale-down stabilization
#
# Usage via nr-binder:
#   ./ueransim/build/nr-binder <UE_IP> 5g-placement-controller/test/scale-trigger-test.sh [PROFILE|STAGES] [DURATION] [VLLM_URL]
#
# Profiles available:
#   - ramp   (default) : 10 -> 20 -> 50 -> 100 -> 20 (Full lifecycle: baseline, scale-up, peak, ramp-down)
#   - full             : 5 -> 10 -> 20 -> 50 -> 100 -> 200 (Complete capacity staircase)
#   - quick            : 10 -> 80 (Fast 2-stage scale-up trigger verification)
#   - custom           : Any space-separated string passed via STAGES or 1st argument
#
# Examples:
#   # Run default 5-stage ramp (90s dwell per stage):
#   ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/scale-trigger-test.sh
#
#   # Run full 6-stage staircase with 90s dwell:
#   ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/scale-trigger-test.sh full
#
#   # Run quick 2-stage test (120s dwell to observe startup):
#   ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/scale-trigger-test.sh quick 120
#
#   # Custom stages:
#   STAGES="10 30 80 150 20" ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/scale-trigger-test.sh
# ==============================================================================
set -euo pipefail

ulimit -n 65535 2>/dev/null || true

ARG_PROFILE="${1:-ramp}"
ARG_DURATION="${2:-90}"
ARG_URL="${3:-http://10.34.211.197:30090/v1/chat/completions}"

# Resolve profile to stages
case "${ARG_PROFILE}" in
  ramp)
    DEFAULT_STAGES="10 20 50 100 20"
    ;;
  full)
    DEFAULT_STAGES="5 10 20 50 100 200"
    ;;
  quick)
    DEFAULT_STAGES="10 80"
    ;;
  *)
    # Custom stage string passed directly as 1st argument
    DEFAULT_STAGES="${ARG_PROFILE}"
    ;;
esac

STAGES_PARAM="${STAGES:-${DEFAULT_STAGES}}"
DURATION_PARAM="${DURATION:-${ARG_DURATION}}"
VLLM_URL="${VLLM_URL:-${ARG_URL}}"
MODE_PARAM="${MODE:-closed_loop}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_TEST="${SCRIPT_DIR}/sustained_load_test.py"
ANALYZE_SCRIPT="${SCRIPT_DIR}/analyze_results.py"
RESULTS_DIR="${SCRIPT_DIR}/results"

mkdir -p "${RESULTS_DIR}"

echo "================================================================================"
echo "   5G AI EDGE: SUSTAINED AUTOSCALING & LOAD BALANCING EXPERIMENT               "
echo "================================================================================"
echo "   Target URL          : ${VLLM_URL}"
echo "   Mode                : ${MODE_PARAM}"
echo "   Profile / Stages    : ${STAGES_PARAM} concurrent workers"
echo "   Dwell per Stage     : ${DURATION_PARAM} seconds (accommodates ~60s pod startup)"
echo "   Steady-State Tail   : Last 40% of each stage duration"
echo "   SLO Target          : P90 <= 3000 ms (3.0s)"
echo "================================================================================"
echo ""
echo "[*] Make sure the controller is running in another terminal:"
echo "    PYTHONPATH=5g-placement-controller/controller python3 5g-placement-controller/controller/main.py --policy adaptive --loop"
echo ""

# ------------------------------------------------------------------------------
# Pre-Flight: Check if 5G UE link / UERANSIM PDU session is active
# ------------------------------------------------------------------------------
HEALTH_URL="${VLLM_URL%/v1/*}/health"
echo "[*] Verifying 5G UE link to ${VLLM_URL}..."
RETRY_COUNT=0
MAX_RETRIES=60

while ! curl -s --max-time 3 "${HEALTH_URL}" >/dev/null 2>&1 && \
      ! curl -s --max-time 3 -X POST "${VLLM_URL}" -H "Content-Type: application/json" -d '{"model":"probe"}' >/dev/null 2>&1; do
  RETRY_COUNT=$((RETRY_COUNT + 1))
  if [ "${RETRY_COUNT}" -ge "${MAX_RETRIES}" ]; then
    echo "[!] ERROR: 5G UE connection / target service not reachable after 3 minutes."
    echo "    Please verify UERANSIM process and gNB/UPF connectivity."
    exit 1
  fi
  echo "    [WAIT] 5G link / UERANSIM not responding. Waiting for PDU session to establish... (${RETRY_COUNT}/${MAX_RETRIES})"
  sleep 3
done
echo "[+] 5G UE link is active and target service is reachable!"
echo ""

# Execute sustained load generator
python3 "${PYTHON_TEST}" \
  --url "${VLLM_URL}" \
  --mode "${MODE_PARAM}" \
  --stages "${STAGES_PARAM}" \
  --duration "${DURATION_PARAM}" \
  --tail-ratio 0.40 \
  --warmup 5 \
  --cooldown 10 \
  --slo-threshold-ms 3000.0 \
  --max-tokens 128 \
  --min-tokens 120 \
  --output-dir "${RESULTS_DIR}"

echo ""
echo "================================================================================"
echo "   EXPERIMENT COMPLETE! GENERATING STATISTICAL REPORT...                       "
echo "================================================================================"

# Find the most recently generated JSONL file
LATEST_JSONL=$(ls -t "${RESULTS_DIR}"/requests_*.jsonl 2>/dev/null | head -n 1 || true)

if [ -n "${LATEST_JSONL}" ]; then
  python3 "${ANALYZE_SCRIPT}" "${LATEST_JSONL}" --slo-ms 3000.0
else
  echo "[!] No results JSONL found in ${RESULTS_DIR}"
fi
