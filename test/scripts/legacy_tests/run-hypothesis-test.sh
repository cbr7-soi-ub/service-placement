#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Mobility Hypothesis Test Suite Runner
#
# Usage:
#   ./run-hypothesis-test.sh [MODE] [WORKLOADS] [PHASE_DURATION] [OPTIONS]
#
# Arguments:
#   MODE            : 'static' (single replica, no controller),
#                     'proposed', 'baseline', 'all', or 'plot'
#   WORKLOADS       : Comma-separated UEs (default: '10,20,50' or '20')
#   PHASE_DURATION  : Duration in seconds per phase t1..t4 (default: 60)
#
# Examples:
#   # 1. Run Single Static Replica test (No Controller needed!) across 20 UE:
#   ./run-hypothesis-test.sh static "20" 60
#
#   # 2. Run Single Static Replica with automatic UERANSIM phase switching (t1->t4):
#   ./run-hypothesis-test.sh static "20" 60 --auto-switch-ues
#
#   # 3. Run Single Static Replica test across all 3 workloads (10, 20, 50 UE):
#   ./run-hypothesis-test.sh static "10,20,50" 60
#
#   # 4. Run Proposed Approach (Mobility + SLO-Aware) across 10, 20, 50 UE:
#   ./run-hypothesis-test.sh proposed "10,20,50" 60
#
#   # 5. Run Default K3s Baseline across 10, 20, 50 UE:
#   ./run-hypothesis-test.sh baseline "10,20,50" 60
#
#   # 6. Point directly to a custom vLLM URL:
#   ./run-hypothesis-test.sh static "20" 60 --vllm-url http://10.34.211.196:30090/v1/chat/completions
#
#   # 7. Generate chart from existing results:
#   ./run-hypothesis-test.sh plot
#
#   # 8. Run LAN experiment with run labelling, think time distribution, and custom run name:
#   ./run-hypothesis-test.sh static "20" 60 --auto-switch-ues --network-label lan --run-name run_20_3 --think-time-dist exp --think-time-mean-ms 500
# ==============================================================================
set -euo pipefail

ulimit -n 65535 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Resolve Python environment (checks local .venv or system python3)
if [[ -f "${ROOT_DIR}/.venv/bin/python3" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python3"
elif [[ -f "${SCRIPT_DIR}/.venv/bin/python3" ]]; then
  PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python3"
elif command -v python3 &>/dev/null; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

ORIG_ARGS=("$@")
MODE="${1:-static}"

if [[ "${MODE}" == "plot" ]]; then
  WORKLOADS="10,20,50"
  DURATION="60"
  shift 1
else
  WORKLOADS="${2:-10,20,50}"
  DURATION="${3:-60}"
  if [[ $# -ge 3 ]]; then
    shift 3
  else
    shift $#
  fi
fi

# Detect --run-name from any supplied argument
RUN_NAME=""
for ((i=0; i<${#ORIG_ARGS[@]}; i++)); do
  arg="${ORIG_ARGS[i]}"
  if [[ "${arg}" == "--run-name" ]] && (( i + 1 < ${#ORIG_ARGS[@]} )); then
    RUN_NAME="${ORIG_ARGS[i+1]}"
  elif [[ "${arg}" == --run-name=* ]]; then
    RUN_NAME="${arg#--run-name=}"
  fi
done

RESULTS_DIR="${SCRIPT_DIR}/results/mobility_hypothesis"
if [[ -n "${RUN_NAME}" ]]; then
  TARGET_DIR="${RESULTS_DIR}/${RUN_NAME}"
else
  TARGET_DIR="${RESULTS_DIR}"
fi
SUMMARY_CSV="${TARGET_DIR}/hypothesis_summary.csv"
CHART_OUTPUT="${TARGET_DIR}/end_to_end_p90_slo_mobility_split.png"

echo "================================================================="
echo "   5G MEC MOBILITY TRAFFIC SPLIT TEST SUITE                      "
echo "================================================================="
echo "   Python Runtime : ${PYTHON_BIN}"
echo "   Mode           : ${MODE}"
echo "   Workloads (UE) : ${WORKLOADS}"
echo "   Phase Duration : ${DURATION}s per split"
echo "   Results Dir    : ${TARGET_DIR}"
if [[ -n "${RUN_NAME}" ]]; then
  echo "   Run Name       : ${RUN_NAME}"
fi
if [[ "${MODE}" == "static" || "${MODE}" == "single" ]]; then
  echo "   [NOTE] Running in Single Static Replica mode."
  echo "          NO controller is required; traffic evaluates cross-gNB"
  echo "          routing impact on RT and SLO against the static pod."
fi
echo "================================================================="
echo ""

run_mode() {
  local target_mode=$1
  shift
  echo "[*] Launching hypothesis test in '${target_mode}' mode..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/mobility_load_test.py" \
    --mode "${target_mode}" \
    --workloads "${WORKLOADS}" \
    --phase-duration "${DURATION}" \
    --output-dir "${RESULTS_DIR}" \
    --save-csv "hypothesis_summary.csv" \
    --save-json "hypothesis_summary.json" \
    "$@"
}

run_plot() {
  echo ""
  echo "[*] Generating publication hypothesis chart..."
  if [[ -f "${SUMMARY_CSV}" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/../legacy_plotters/plot_hypothesis.py" \
      --results "${SUMMARY_CSV}" \
      --output "${CHART_OUTPUT}"
  else
    echo "[!] No live test CSV found at ${SUMMARY_CSV}. Plotting reference hypothesis dataset..."
    "${PYTHON_BIN}" "${SCRIPT_DIR}/../legacy_plotters/plot_hypothesis.py" \
      --reference \
      --output "${CHART_OUTPUT}"
  fi
}

case "${MODE}" in
  static|single)
    run_mode "static" "$@"
    run_plot
    ;;
  baseline)
    run_mode "baseline" "$@"
    run_plot
    ;;
  proposed)
    run_mode "proposed" "$@"
    run_plot
    ;;
  all)
    echo "[1/2] Running Baseline / Static Mode..."
    run_mode "baseline" "$@"
    echo ""
    echo "[*] Waiting 10s cooldown before starting Proposed mode..."
    sleep 10
    echo "[2/2] Running Proposed Mode..."
    run_mode "proposed" "$@"
    run_plot
    ;;
  plot)
    run_plot
    ;;
  *)
    echo "[ERROR] Unknown mode '${MODE}'. Allowed: static | baseline | proposed | all | plot"
    exit 1
    ;;
esac

echo ""
echo "================================================================="
echo "   TEST EXECUTION COMPLETE                                       "
echo "   Chart Output: ${CHART_OUTPUT}"
echo "================================================================="
