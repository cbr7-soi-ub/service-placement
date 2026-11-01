#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Multi-Workload UE Ramp-Up Benchmark Runner
#
# Tests scalability and tail latency across multiple concurrent UE workloads
# (e.g., 7 UEs -> 14 UEs -> 21 UEs) across all 4 mobility phases (T1..T4).
#
# Usage:
#   ./run_rampup_benchmark.sh [MODE] [WORKLOADS] [PHASE_DURATION] [WAIT_RAMP_UP] [OPTIONS]
#
# Arguments:
#   MODE           : 'proposed' (default), 'baseline', or 'both'
#   WORKLOADS      : Comma-separated UE ramp-up list (default: '7,14,21')
#   PHASE_DURATION : Duration in seconds per mobility phase (default: 60)
#   WAIT_RAMP_UP   : Stabilization wait time & endpoint readiness timeout in sec (default: 90)
#
# Examples:
#   # 1. Run Proposed Controller across 7, 14, 21 UEs with 90s ramp-up wait:
#   ./run_rampup_benchmark.sh proposed "7,14,21" 60 90
#
#   # 2. Run Baseline across 7, 14, 21 UEs:
#   ./run_rampup_benchmark.sh baseline "7,14,21" 60 90
#
#   # 3. Run Both consecutively:
#   ./run_rampup_benchmark.sh both "7,14,21" 60 90
# ==============================================================================
set -euo pipefail

ulimit -n 65535 2>/dev/null || true

# Auto-cleanup UERANSIM TUN interfaces on script termination
trap 'sudo "${SCRIPT_DIR}/run-multi-ue.sh" stop >/dev/null 2>&1 || true' EXIT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Resolve Python environment
if [[ -f "${ROOT_DIR}/.venv/bin/python3" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python3"
elif [[ -f "${SCRIPT_DIR}/.venv/bin/python3" ]]; then
  PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python3"
elif command -v python3 &>/dev/null; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

MODE="${1:-proposed}"
WORKLOADS="${2:-7,14,21}"
PHASE_DURATION="${3:-60}"
WAIT_RAMP_UP="${4:-90}"

# Shift positional arguments if provided
if [[ $# -ge 4 ]]; then
  shift 4
elif [[ $# -ge 3 ]]; then
  shift 3
elif [[ $# -ge 2 ]]; then
  shift 2
elif [[ $# -ge 1 ]]; then
  shift 1
fi

RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results/unified_benchmark/rampup_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${RESULTS_DIR}"
RESULTS_DIR="$(cd "${RESULTS_DIR}" && pwd)"

echo "========================================================================"
echo "   5G MEC MULTI-WORKLOAD UE RAMP-UP BENCHMARK HARNESS                   "
echo "========================================================================"
echo "   Python Binary    : ${PYTHON_BIN}"
echo "   Target Mode      : ${MODE}"
echo "   UE Ramp-Up Tiers : ${WORKLOADS}"
echo "   Phase Duration   : ${PHASE_DURATION}s per mobility phase (T1..T4)"
echo "   Ramp-Up Waiting  : ${WAIT_RAMP_UP}s (vLLM pod deployment & cooldown)"
echo "   Results Directory: ${RESULTS_DIR}"
echo "========================================================================"
echo ""

run_single_mode() {
  local target_mode=$1
  shift
  local run_subfolder="run_${target_mode}"
  local target_out="${RESULTS_DIR}/${run_subfolder}"
  mkdir -p "${target_out}"

  echo ""
  echo "------------------------------------------------------------------------"
  echo "  STARTING BENCHMARK: Mode = ${target_mode^^} | Workloads = ${WORKLOADS}"
  echo "------------------------------------------------------------------------"

  "${PYTHON_BIN}" "${SCRIPT_DIR}/unified_benchmark_runner.py" \
    --mode "${target_mode}" \
    --workloads "${WORKLOADS}" \
    --phase-duration "${PHASE_DURATION}" \
    --cooldown 5.0 \
    --wait-ready-sec "${WAIT_RAMP_UP}" \
    --ramp-up-wait "${WAIT_RAMP_UP}" \
    --slo-threshold-ms 3000.0 \
    --ttft-slo-threshold-ms 1000.0 \
    --auto-switch-ues \
    --output-dir "${RESULTS_DIR}" \
    --run-name "${run_subfolder}" \
    --save-csv "unified_benchmark_summary.csv" \
    --save-json "unified_benchmark_summary.json" \
    "$@"

  echo "[✓] Completed benchmark for mode: ${target_mode}"
  echo "    Output files saved in: ${target_out}"
}

case "${MODE}" in
  proposed)
    run_single_mode "proposed" "$@"
    ;;
  baseline)
    run_single_mode "baseline" "$@"
    ;;
  both|all)
    echo "[1/2] Executing Baseline (K3s Default) Ramp-Up Suite..."
    run_single_mode "baseline" "$@"

    echo ""
    echo "========================================================================"
    echo "  Resting ${WAIT_RAMP_UP}s before starting Proposed Controller Suite... "
    echo "========================================================================"
    sleep "${WAIT_RAMP_UP}"

    echo "[2/2] Executing Proposed Controller Ramp-Up Suite..."
    run_single_mode "proposed" "$@"
    ;;
  *)
    echo "[ERROR] Unknown mode '${MODE}'. Choose: proposed | baseline | both"
    exit 1
    ;;
esac

echo ""
echo "========================================================================"
echo "   RAMP-UP BENCHMARK RUN COMPLETE!                                      "
echo "   Results directory: ${RESULTS_DIR}"
echo "========================================================================"
echo "To generate the scalability and tail-latency comparison charts, run:"
echo "   ${PYTHON_BIN} ${SCRIPT_DIR}/scripts/legacy_plotters/plot_rampup_scalability.py --results-dir ${RESULTS_DIR}"
echo "========================================================================"

