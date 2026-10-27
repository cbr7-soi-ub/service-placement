#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Multi-UE & UERANSIM Mobility Manager (Laptop / Host)
#
# Spawns, monitors, and manages multiple UERANSIM UE instances attached to
# Edge Site 1 (gnb-2: 10.34.211.196) and Edge Site 2 (gnb-3: 10.34.210.3).
# Creates real Linux 'uesimtun*' TUN interfaces with subnets:
#   - gnb-2: 10.63.1.0/24 (local to vLLM replica)
#   - gnb-3: 10.64.1.0/24 (cross-edge traversal to vLLM replica)
#
# Usage:
#   sudo ./run-multi-ue.sh start [TOTAL_UES] [--split GNB2:GNB3]
#   sudo ./run-multi-ue.sh start --gnb2 [COUNT] --gnb3 [COUNT]
#   sudo ./run-multi-ue.sh status
#   sudo ./run-multi-ue.sh stop
#   sudo ./run-multi-ue.sh mobility [TOTAL_UES] [PHASE_DURATION]
#
# Examples:
#   # 1. Launch 20 UEs with 80:20 split (16 on gnb-2, 4 on gnb-3):
#   sudo ./run-multi-ue.sh start 20 --split 80:20
#
#   # 2. Launch explicit counts (e.g. 10 on gnb-2, 10 on gnb-3):
#   sudo ./run-multi-ue.sh start --gnb2 10 --gnb3 10
#
#   # 3. View status of all active UE processes and uesimtun interfaces:
#   sudo ./run-multi-ue.sh status
#
#   # 4. Run automated 4-phase mobility lifecycle (t1->t2->t3->t4):
#   sudo ./run-multi-ue.sh mobility 20 60
#
#   # 5. Stop all running UEs and clean up TUN devices:
#   sudo ./run-multi-ue.sh stop
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="/tmp/ueransim-multi-ue"
PIDS_FILE="${STATE_DIR}/ue_state.txt"
CONFIGS_DIR="${STATE_DIR}/configs"
LOGS_DIR="${STATE_DIR}/logs"

# Default 5G Testbed Parameters
DEFAULT_GNB2_IP="10.34.211.196"
DEFAULT_GNB3_IP="10.34.210.3"
DEFAULT_MCC="001"
DEFAULT_MNC="01"
DEFAULT_KEY="465B5CE8B199B49FAA5F0A2EE238A6BC"
DEFAULT_OPC="E8ED289DEBA952E4283B54E88E6183CA"
DEFAULT_AMF="8000"
DEFAULT_SST="1"
DEFAULT_APN="embb.testbed"
DEFAULT_START_IMSI_GNB2=1000002001
DEFAULT_START_IMSI_GNB3=1000003001

# Locate UERANSIM nr-ue binary
find_nr_ue() {
  local candidates=(
    "${UERANSIM_BIN:-}"
    "${SCRIPT_DIR}/build/nr-ue"
    "${SCRIPT_DIR}/../Open5GS-Testbed/ueransim/build/nr-ue"
    "/home/member/Open5GS-Testbed/ueransim/build/nr-ue"
    "$HOME/Open5GS-Testbed/ueransim/build/nr-ue"
    "$HOME/ueransim/build/nr-ue"
    "$(command -v nr-ue 2>/dev/null || true)"
  )
  for c in "${candidates[@]}"; do
    if [[ -n "$c" && -x "$c" ]]; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

check_root() {
  if [[ $EUID -ne 0 ]]; then
    echo "[ERROR] This command requires root privileges (sudo) to create Linux TUN devices." >&2
    echo "        Please re-run as: sudo $0 $*" >&2
    exit 1
  fi
}

generate_ue_config() {
  local out_file=$1
  local imsi=$2
  local gnb_ip=$3
  local apn=$4

  cat > "${out_file}" <<EOF
supi: 'imsi-${imsi}'
mcc: '${DEFAULT_MCC}'
mnc: '${DEFAULT_MNC}'
key: '${DEFAULT_KEY}'
op: '${DEFAULT_OPC}'
opType: 'OPC'
amf: '${DEFAULT_AMF}'
imei: '356938035643803'
imeiSv: '4370816125816151'
tunNetmask: '255.255.255.0'
gnbSearchList:
  - ${gnb_ip}
sessions:
  - type: 'IPv4'
    apn: '${apn}'
    slice:
      sst: ${DEFAULT_SST}
configured-nssai:
  - sst: ${DEFAULT_SST}
default-nssai:
  - sst: ${DEFAULT_SST}
EOF
}

stop_all_ues() {
  echo "[*] Stopping active UERANSIM UE instances..."
  local stopped=0

  if [[ -f "${PIDS_FILE}" ]]; then
    while IFS=":" read -r pid imsi site cfg log; do
      if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
        stopped=$(( stopped + 1 ))
      fi
    done < "${PIDS_FILE}"
    rm -f "${PIDS_FILE}"
  fi

  # Fallback cleanup of any orphaned nr-ue processes
  local orphaned
  orphaned=$(pgrep -f "nr-ue -c /tmp/ueransim-multi-ue" 2>/dev/null || true)
  if [[ -n "${orphaned}" ]]; then
    for opid in ${orphaned}; do
      kill "${opid}" 2>/dev/null || true
      stopped=$(( stopped + 1 ))
    done
  fi

  echo "[*] Stopped ${stopped} UE process(es)."
  echo "[*] Waiting for TUN interfaces to teardown..."
  sleep 2

  local remaining_tuns
  remaining_tuns=$(ip link show | grep -o 'uesimtun[0-9]*' | tr '\n' ' ' || true)
  if [[ -n "${remaining_tuns}" ]]; then
    echo "    Remaining TUNs (may belong to another session): ${remaining_tuns}"
  else
    echo "    [✓] All uesimtun interfaces cleared."
  fi
}

show_status() {
  echo "================================================================="
  echo "   UERANSIM MULTI-UE STATUS                                      "
  echo "================================================================="

  local running_count=0
  if [[ -f "${PIDS_FILE}" ]]; then
    echo "Tracked UE Instances (${PIDS_FILE}):"
    printf "  %-8s %-18s %-8s %-8s %-25s\n" "PID" "IMSI" "SITE" "STATE" "CONFIG"
    printf "  %-8s %-18s %-8s %-8s %-25s\n" "--------" "------------------" "--------" "--------" "-------------------------"
    while IFS=":" read -r pid imsi site cfg log; do
      if [[ -n "${pid}" ]]; then
        local st="STOPPED"
        if kill -0 "${pid}" 2>/dev/null; then
          st="RUNNING"
          running_count=$(( running_count + 1 ))
        fi
        printf "  %-8s %-18s %-8s %-8s %-25s\n" "${pid}" "imsi-${imsi}" "${site}" "${st}" "$(basename "${cfg}")"
      fi
    done < "${PIDS_FILE}"
  else
    echo "No tracked state file found at: ${PIDS_FILE}"
  fi

  echo ""
  echo "Active 'uesimtun*' Network Interfaces:"
  if command -v ip &>/dev/null; then
    local found_tun=0
    while read -r line; do
      if [[ -n "${line}" ]]; then
        found_tun=1
        local ifname
        ifname=$(echo "${line}" | awk '{print $2}' | tr -d ':')
        local ipinfo
        ipinfo=$(ip -o -4 addr show "${ifname}" 2>/dev/null | awk '{print $4}' || echo "no-ip")
        local site_tag="unknown"
        if [[ "${ipinfo}" == 10.63.* ]]; then
          site_tag="gnb-2 (Edge Site 1 - Local vLLM)"
        elif [[ "${ipinfo}" == 10.64.* ]]; then
          site_tag="gnb-3 (Edge Site 2 - Cross-Edge)"
        fi
        echo "  - ${ifname}: ${ipinfo}  [${site_tag}]"
      fi
    done < <(ip -o link show | grep 'uesimtun' || true)

    if [[ "${found_tun}" -eq 0 ]]; then
      echo "  (No uesimtun interfaces currently active)"
    fi
  fi
  echo "================================================================="
}

start_multi_ue() {
  check_root

  local count_gnb2=$1
  local count_gnb3=$2
  local gnb2_ip="${3:-$DEFAULT_GNB2_IP}"
  local gnb3_ip="${4:-$DEFAULT_GNB3_IP}"

  local nr_ue_bin
  if ! nr_ue_bin=$(find_nr_ue); then
    echo "[ERROR] Could not find 'nr-ue' binary." >&2
    echo "        Please build UERANSIM or specify: export UERANSIM_BIN=/path/to/nr-ue" >&2
    exit 1
  fi

  mkdir -p "${CONFIGS_DIR}" "${LOGS_DIR}"
  touch "${PIDS_FILE}"

  local total=$(( count_gnb2 + count_gnb3 ))
  echo "[*] Spawning ${total} UERANSIM UEs using binary: ${nr_ue_bin}"
  echo "    gnb-2: ${count_gnb2} UEs -> ${gnb2_ip} (Subnet: 10.63.1.0/24)"
  echo "    gnb-3: ${count_gnb3} UEs -> ${gnb3_ip} (Subnet: 10.64.1.0/24)"
  echo ""

  local launched=0

  # Launch gnb-2 UEs
  if [[ "${count_gnb2}" -gt 0 ]]; then
    echo "  [Site: gnb-2]"
    for i in $(seq 1 "${count_gnb2}"); do
      local suffix=$(( DEFAULT_START_IMSI_GNB2 + i ))
      local imsi="${DEFAULT_MCC}${DEFAULT_MNC}${suffix}"
      local cfg="${CONFIGS_DIR}/ue-gnb2-${imsi}.yaml"
      local log="${LOGS_DIR}/ue-gnb2-${imsi}.log"

      generate_ue_config "${cfg}" "${imsi}" "${gnb2_ip}" "${DEFAULT_APN}"
      "${nr_ue_bin}" -c "${cfg}" > "${log}" 2>&1 &
      local pid=$!
      echo "${pid}:${imsi}:gnb-2:${cfg}:${log}" >> "${PIDS_FILE}"
      echo "    [UE $((launched + 1))] imsi-${imsi} attached to gnb-2 (PID: ${pid})"
      launched=$(( launched + 1 ))
      sleep 0.2
    done
  fi

  # Launch gnb-3 UEs
  if [[ "${count_gnb3}" -gt 0 ]]; then
    echo "  [Site: gnb-3]"
    for j in $(seq 1 "${count_gnb3}"); do
      local suffix=$(( DEFAULT_START_IMSI_GNB3 + j ))
      local imsi="${DEFAULT_MCC}${DEFAULT_MNC}${suffix}"
      local cfg="${CONFIGS_DIR}/ue-gnb3-${imsi}.yaml"
      local log="${LOGS_DIR}/ue-gnb3-${imsi}.log"

      generate_ue_config "${cfg}" "${imsi}" "${gnb3_ip}" "${DEFAULT_APN}"
      "${nr_ue_bin}" -c "${cfg}" > "${log}" 2>&1 &
      local pid=$!
      echo "${pid}:${imsi}:gnb-3:${cfg}:${log}" >> "${PIDS_FILE}"
      echo "    [UE $((launched + 1))] imsi-${imsi} attached to gnb-3 (PID: ${pid})"
      launched=$(( launched + 1 ))
      sleep 0.2
    done
  fi

  echo ""
  echo "[*] Waiting 5 seconds for 5G NAS registration and PDU session setup..."
  sleep 5
  show_status
}

run_mobility_lifecycle() {
  check_root

  local total_ues="${1:-20}"
  local phase_sec="${2:-60}"

  echo "================================================================="
  echo "   UERANSIM AUTOMATED MOBILITY LIFECYCLE                         "
  echo "================================================================="
  echo "   Total Workload : ${total_ues} UEs"
  echo "   Phase Duration : ${phase_sec} seconds per split"
  echo "   4 Phases       : t1 (80:20) -> t2 (50:50) -> t3 (20:80) -> t4 (10:90)"
  echo "================================================================="

  trap 'echo ""; echo "[*] Interrupted! Cleaning up..."; stop_all_ues; exit 130' SIGINT SIGTERM

  local phases=(
    "t1:80:20"
    "t2:50:50"
    "t3:20:80"
    "t4:10:90"
  )

  for p in "${phases[@]}"; do
    local p_name=$(echo "${p}" | cut -d: -f1)
    local pct2=$(echo "${p}" | cut -d: -f2)
    local pct3=$(echo "${p}" | cut -d: -f3)

    local ues_gnb2=$(( total_ues * pct2 / 100 ))
    local ues_gnb3=$(( total_ues - ues_gnb2 ))

    echo ""
    echo "================================================================="
    echo "   ENTERING PHASE ${p_name} (${pct2}:${pct3})                    "
    echo "   gnb-2: ${ues_gnb2} UEs  |  gnb-3: ${ues_gnb3} UEs             "
    echo "================================================================="

    stop_all_ues
    start_multi_ue "${ues_gnb2}" "${ues_gnb3}"

    echo "[*] Phase ${p_name} running for ${phase_sec}s..."
    sleep "${phase_sec}"
  done

  echo ""
  echo "[✓] Mobility lifecycle simulation complete. Cleaning up..."
  stop_all_ues
}

# ------------------------------------------------------------------------------
# CLI Argument Router
# ------------------------------------------------------------------------------
COMMAND="${1:-help}"
shift 1 2>/dev/null || true

case "${COMMAND}" in
  start)
    TOTAL_UES=10
    SPLIT="50:50"
    COUNT_GNB2=""
    COUNT_GNB3=""

    while [[ $# -gt 0 ]]; do
      case "$1" in
        --gnb2)
          COUNT_GNB2="$2"
          shift 2
          ;;
        --gnb3)
          COUNT_GNB3="$2"
          shift 2
          ;;
        --split)
          SPLIT="$2"
          shift 2
          ;;
        [0-9]*)
          TOTAL_UES="$1"
          shift 1
          ;;
        *)
          echo "[ERROR] Unknown option: $1"
          exit 1
          ;;
      esac
    done

    if [[ -n "${COUNT_GNB2}" || -n "${COUNT_GNB3}" ]]; then
      C2="${COUNT_GNB2:-0}"
      C3="${COUNT_GNB3:-0}"
      start_multi_ue "${C2}" "${C3}"
    else
      P2=$(echo "${SPLIT}" | cut -d: -f1)
      C2=$(( TOTAL_UES * P2 / 100 ))
      C3=$(( TOTAL_UES - C2 ))
      start_multi_ue "${C2}" "${C3}"
    fi
    ;;

  stop)
    check_root
    stop_all_ues
    ;;

  status)
    show_status
    ;;

  mobility)
    TOTAL_UES="${1:-20}"
    PHASE_SEC="${2:-60}"
    run_mobility_lifecycle "${TOTAL_UES}" "${PHASE_SEC}"
    ;;

  help|-h|--help)
    echo "5G MEC Multi-UE & UERANSIM Mobility Manager"
    echo ""
    echo "Usage:"
    echo "  sudo $0 start [TOTAL_UES] [--split GNB2:GNB3]     Start multi-UE with given ratio"
    echo "  sudo $0 start --gnb2 [COUNT] --gnb3 [COUNT]       Start explicit UE counts per site"
    echo "  sudo $0 status                                    Display active UEs & uesimtun devices"
    echo "  sudo $0 stop                                      Stop all running UEs & teardown TUNs"
    echo "  sudo $0 mobility [TOTAL_UES] [PHASE_DURATION]     Run automated 4-phase mobility"
    echo ""
    echo "Examples:"
    echo "  sudo $0 start 20 --split 80:20"
    echo "  sudo $0 start --gnb2 16 --gnb3 4"
    echo "  sudo $0 status"
    echo "  sudo $0 mobility 20 60"
    echo "  sudo $0 stop"
    ;;

  *)
    echo "[ERROR] Unknown command '${COMMAND}'. Run '$0 help' for usage."
    exit 1
    ;;
esac
