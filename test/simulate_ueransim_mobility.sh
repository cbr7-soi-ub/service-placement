#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Multi-UE & UERANSIM Mobility Simulator
#
# Spawns and manages multi-UE attachments across gNB-2 and gNB-3 according to
# the 4 mobility traffic split phases:
#   t1: 80% gnb-2, 20% gnb-3
#   t2: 50% gnb-2, 50% gnb-3
#   t3: 20% gnb-2, 80% gnb-3
#   t4: 10% gnb-2, 90% gnb-3
#
# Usage:
#   ./simulate_ueransim_mobility.sh [TOTAL_UES] [PHASE_DURATION] [MODE]
#
# Arguments:
#   TOTAL_UES       : 10, 20, or 50 UEs (default: 20)
#   PHASE_DURATION  : Dwell seconds per phase (default: 60)
#   MODE            : 'auto' (detect UERANSIM), 'ueransim' (real TUN), or 'virtual'
#
# Examples:
#   # Run 20 UE mobility simulation with 60s per phase:
#   sudo ./simulate_ueransim_mobility.sh 20 60
#
#   # Run 10 UE quick test:
#   sudo ./simulate_ueransim_mobility.sh 10 15
# ==============================================================================
set -euo pipefail

TOTAL_UES="${1:-20}"
PHASE_DURATION="${2:-60}"
MODE="${3:-auto}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMPDIR_UE="/tmp/ueransim-mobility-configs"

# Discover nr-ue binary across potential repository and install locations
NR_UE="${UERANSIM_BIN:-}"
if [[ -z "$NR_UE" ]]; then
  for cand in \
    "${SCRIPT_DIR}/build/nr-ue" \
    "${SCRIPT_DIR}/../Open5GS-Testbed/ueransim/build/nr-ue" \
    "/home/member/Open5GS-Testbed/ueransim/build/nr-ue" \
    "$HOME/Open5GS-Testbed/ueransim/build/nr-ue" \
    "$HOME/ueransim/build/nr-ue" \
    "$(command -v nr-ue 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      NR_UE="$cand"
      break
    fi
  done
fi

GNB2_IP="10.34.211.196"
GNB3_IP="10.34.210.3"

# Detect if real UERANSIM binary is available and user is root
if [[ "${MODE}" == "auto" ]]; then
  if [[ -n "${NR_UE}" && -x "${NR_UE}" && $EUID -eq 0 ]]; then
    MODE="ueransim"
  else
    MODE="virtual"
  fi
fi

echo "================================================================="
echo "   5G MEC UERANSIM MOBILITY SPLIT SIMULATOR                      "
echo "================================================================="
echo "   Simulation Mode  : ${MODE}"
echo "   Total UEs        : ${TOTAL_UES}"
echo "   Phase Dwell Time : ${PHASE_DURATION}s"
echo "   Target gNodeBs   : gnb-2 (${GNB2_IP}) & gnb-3 (${GNB3_IP})"
echo "================================================================="
echo ""

PIDS=()
cleanup() {
  echo ""
  echo "[*] Cleaning up simulated UE instances..."
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  echo "[*] Stopped."
}
trap cleanup SIGINT SIGTERM EXIT

launch_ueransim_split() {
  local count_gnb2=$1
  local count_gnb3=$2
  local phase_label=$3

  echo ""
  echo ">>> Entering Phase ${phase_label}: ${count_gnb2} UEs on gnb-2 | ${count_gnb3} UEs on gnb-3"

  if [[ "${MODE}" == "ueransim" ]]; then
    # Real UERANSIM TUN mode
    mkdir -p "${TMPDIR_UE}"
    for i in $(seq 1 "${count_gnb2}"); do
      imsi="0010110000020${i}"
      cfg="${TMPDIR_UE}/ue-gnb2-${imsi}.yaml"
      cat > "${cfg}" <<EOF
supi: 'imsi-${imsi}'
mcc: '001'
mnc: '01'
key: '465B5CE8B199B49FAA5F0A2EE238A6BC'
op: 'E8ED289DEBA952E4283B54E88E6183CA'
opType: 'OPC'
amf: '8000'
gnbSearchList:
  - ${GNB2_IP}
sessions:
  - type: 'IPv4'
    apn: 'embb.testbed'
    slice: { sst: 1 }
EOF
      "${NR_UE}" -c "${cfg}" > /dev/null 2>&1 &
      PIDS+=($!)
    done

    for j in $(seq 1 "${count_gnb3}"); do
      imsi="0010110000030${j}"
      cfg="${TMPDIR_UE}/ue-gnb3-${imsi}.yaml"
      cat > "${cfg}" <<EOF
supi: 'imsi-${imsi}'
mcc: '001'
mnc: '01'
key: '465B5CE8B199B49FAA5F0A2EE238A6BC'
op: 'E8ED289DEBA952E4283B54E88E6183CA'
opType: 'OPC'
amf: '8000'
gnbSearchList:
  - ${GNB3_IP}
sessions:
  - type: 'IPv4'
    apn: 'embb.testbed'
    slice: { sst: 1 }
EOF
      "${NR_UE}" -c "${cfg}" > /dev/null 2>&1 &
      PIDS+=($!)
    done
  else
    echo "  [Virtual Mode] Traffic generator will inject X-Serving-GNB headers & IP tags directly."
  fi

  echo "  [Phase ${phase_label}] Running for ${PHASE_DURATION}s..."
  sleep "${PHASE_DURATION}"

  # Terminate processes for this phase before next shift
  if [[ "${MODE}" == "ueransim" ]]; then
    for pid in "${PIDS[@]:-}"; do
      kill "${pid}" 2>/dev/null || true
    done
    PIDS=()
    sleep 2
  fi
}

# Phase t1: 80% gnb-2, 20% gnb-3
u2_t1=$(( TOTAL_UES * 80 / 100 ))
u3_t1=$(( TOTAL_UES - u2_t1 ))
launch_ueransim_split "${u2_t1}" "${u3_t1}" "t1 (80:20)"

# Phase t2: 50% gnb-2, 50% gnb-3
u2_t2=$(( TOTAL_UES * 50 / 100 ))
u3_t2=$(( TOTAL_UES - u2_t2 ))
launch_ueransim_split "${u2_t2}" "${u3_t2}" "t2 (50:50)"

# Phase t3: 20% gnb-2, 80% gnb-3
u2_t3=$(( TOTAL_UES * 20 / 100 ))
u3_t3=$(( TOTAL_UES - u2_t3 ))
launch_ueransim_split "${u2_t3}" "${u3_t3}" "t3 (20:80)"

# Phase t4: 10% gnb-2, 90% gnb-3
u2_t4=$(( TOTAL_UES * 10 / 100 ))
u3_t4=$(( TOTAL_UES - u2_t4 ))
launch_ueransim_split "${u2_t4}" "${u3_t4}" "t4 (10:90)"

echo ""
echo "[✓] Mobility multi-UE simulation completed across all 4 phases."
