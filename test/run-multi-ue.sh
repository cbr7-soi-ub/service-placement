#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Multi-UE & UERANSIM Mobility Manager (Laptop / Host)
#
# Spawns, monitors, and manages multiple UERANSIM UE instances using fixed IMSIs
# with pre-allocated static IP reservations in Open5GS:
#   - gnb-2 (Edge Site 1 - Local vLLM)   : 10.34.211.196 -> APN embb.gnb2.testbed -> IP 10.63.1.<100+i>
#   - gnb-3 (Edge Site 2 - Cross-Edge)   : 10.34.210.3   -> APN embb.gnb3.testbed -> IP 10.64.1.<100+i>
#   - core  (Core Site)                  : 10.34.211.140 -> APN embb.testbed      -> IP 172.16.45.<100+i>
#
# Fixed IMSI Range: imsi-001015000000001 through imsi-001015000000050 (50 UEs)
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
#   # 2. Launch explicit counts per site:
#   sudo ./run-multi-ue.sh start --gnb2 16 --gnb3 4
#
#   # 3. View status of all active UE processes and uesimtun interfaces:
#   sudo ./run-multi-ue.sh status
#
#   # 4. Run automated 4-phase mobility lifecycle (t1->t2->t3->t4):
#   sudo ./run-multi-ue.sh mobility 20 60
#
#   # 5. Stop all running UEs and teardown TUN devices:
#   sudo ./run-multi-ue.sh stop
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="/tmp/ueransim-multi-ue"
PIDS_FILE="${STATE_DIR}/ue_state.txt"
CONFIGS_DIR="${STATE_DIR}/configs"
LOGS_DIR="${STATE_DIR}/logs"

# Default 5G Open5GS Parameters
DEFAULT_GNB2_IP="10.34.211.196"
DEFAULT_GNB3_IP="10.34.210.3"
DEFAULT_CORE_IP="10.34.211.140"
DEFAULT_MCC="001"
DEFAULT_MNC="01"
DEFAULT_KEY="465B5CE8B199B49FAA5F0A2EE238A6BC"
DEFAULT_OPC="E8ED289DEBA952E4283B54E88E6183CA"
DEFAULT_AMF="8000"
DEFAULT_SST="1"
DEFAULT_IMSI_PREFIX="0010150000000"

find_nr_ue() {
  local candidates=(
    "${UERANSIM_BIN:-}"
    "${SCRIPT_DIR}/build/nr-ue"
    "${SCRIPT_DIR}/../../5g-ai-edge/ueransim/build/nr-ue"
    "${SCRIPT_DIR}/../Open5GS-Testbed/ueransim/build/nr-ue"
    "/home/member/Open5GS-Testbed/ueransim/build/nr-ue"
    "$HOME/projects/lab/5g-ai-edge/ueransim/build/nr-ue"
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

# Generate complete, compliant UERANSIM YAML config
generate_ue_config() {
  local out_file=$1
  local imsi=$2
  local gnb_ip=$3
  local apn=$4

  cat > "${out_file}" <<EOF
supi: 'imsi-${imsi}'
mcc: '${DEFAULT_MCC}'
mnc: '${DEFAULT_MNC}'
protectionScheme: 0
homeNetworkPublicKey: '5a8d38864820197c3394b92613b20b91633cbd897119273bf8e4a6f4eec0a650'
homeNetworkPublicKeyId: 1
routingIndicator: '0000'
key: '${DEFAULT_KEY}'
op: '${DEFAULT_OPC}'
opType: 'OPC'
amf: '${DEFAULT_AMF}'
imei: '356938035643803'
imeiSv: '4370816125816151'
tunNetmask: '255.255.255.0'
gnbSearchList:
  - ${gnb_ip}
uacAic:
  mps: false
  mcs: false
uacAcc:
  normalClass: 0
  class11: false
  class12: false
  class13: false
  class14: false
  class15: false
sessions:
  - type: 'IPv4'
    apn: '${apn}'
    slice:
      sst: ${DEFAULT_SST}
configured-nssai:
  - sst: ${DEFAULT_SST}
default-nssai:
  - sst: ${DEFAULT_SST}
integrity:
  IA1: true
  IA2: true
  IA3: true
ciphering:
  EA1: true
  EA2: true
  EA3: true
integrityMaxRate:
  uplink: 'full'
  downlink: 'full'
EOF
}

setup_routes() {
  check_root
  echo "[*] Configuring Linux policy routing for active 'uesimtun*' interfaces..."

  local count=0
  while read -r line; do
    if [[ -z "${line}" ]]; then
      continue
    fi
    local ifname
    ifname=$(echo "${line}" | awk '{print $2}' | tr -d ':')
    local ip_cidr
    ip_cidr=$(ip -o -4 addr show "${ifname}" 2>/dev/null | awk '{print $4}' || true)
    local ip
    ip="${ip_cidr%%/*}"

    if [[ -z "${ip}" || "${ip}" == "no-ip" ]]; then
      continue
    fi

    # Only configure policy routes for testbed subnets
    if [[ "${ip}" != 10.63.1.* && "${ip}" != 10.64.1.* && "${ip}" != 172.16.45.* ]]; then
      continue
    fi

    # Extract last octet as table index (e.g. 10.63.1.101 -> 101, table_id = 1101)
    local last_octet
    last_octet="${ip##*.}"
    local table_id=$(( 1000 + last_octet ))

    # 1. Enable loose reverse-path filtering (rp_filter=2) so return packets are accepted
    sysctl -w "net.ipv4.conf.${ifname}.rp_filter=2" >/dev/null 2>&1 || true

    # 2. Add default route out this TUN device in dedicated routing table
    ip route replace default dev "${ifname}" proto static table "${table_id}"

    # 3. Add ip rule directing traffic originating from this UE IP into table_id
    ip rule del from "${ip}" lookup "${table_id}" 2>/dev/null || true
    ip rule add from "${ip}" lookup "${table_id}" priority 1000

    # 4. Add ip rule directing traffic explicitly bound to this interface into table_id
    ip rule del oif "${ifname}" lookup "${table_id}" 2>/dev/null || true
    ip rule add oif "${ifname}" lookup "${table_id}" priority 1001 2>/dev/null || true

    echo "    [✓] ${ifname} (${ip}) -> Table ${table_id} (default dev ${ifname})"
    count=$(( count + 1 ))
  done < <(ip -o link show | grep 'uesimtun' || true)

  if [[ "${count}" -gt 0 ]]; then
    sysctl -w net.ipv4.conf.all.rp_filter=2 >/dev/null 2>&1 || true
    sysctl -w net.ipv4.conf.default.rp_filter=2 >/dev/null 2>&1 || true
    echo "[*] Policy routing active for ${count} UE interface(s)."
  else
    echo "    (No matching uesimtun interfaces found to configure)"
  fi
}

clean_routes() {
  check_root
  echo "[*] Cleaning up policy routing rules and tables for uesimtun..."
  while read -r rule_ip; do
    if [[ -n "${rule_ip}" ]]; then
      ip rule del from "${rule_ip}" 2>/dev/null || true
    fi
  done < <(ip rule show 2>/dev/null | grep -E "from (10\.63\.1\.|10\.64\.1\.|172\.16\.45\.)" | awk '{print $2}' || true)

  while read -r oif_dev; do
    if [[ -n "${oif_dev}" ]]; then
      ip rule del oif "${oif_dev}" 2>/dev/null || true
    fi
  done < <(ip rule show 2>/dev/null | grep "oif uesimtun" | awk '{for(i=1;i<=NF;i++) if($i=="oif") print $(i+1)}' || true)

  for tid in $(seq 1100 1250); do
    ip route flush table "${tid}" 2>/dev/null || true
  done
  echo "    [✓] Cleared policy routing rules."
}

stop_all_ues() {
  echo "[*] Stopping active UERANSIM UE instances..."
  clean_routes >/dev/null 2>&1 || true
  local stopped=0

  if [[ -f "${PIDS_FILE}" ]]; then
    while IFS=":" read -r pid imsi site apn cfg log; do
      if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
        stopped=$(( stopped + 1 ))
      fi
    done < "${PIDS_FILE}"

    # Force kill any hung UE processes
    sleep 0.5
    while IFS=":" read -r pid imsi site apn cfg log; do
      if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        kill -9 "${pid}" 2>/dev/null || true
      fi
    done < "${PIDS_FILE}"
    rm -f "${PIDS_FILE}"
  fi

  # Fallback cleanup of any orphaned nr-ue processes from multi-ue
  local orphaned
  orphaned=$(pgrep -f "nr-ue -c /tmp/ueransim-multi-ue" 2>/dev/null || true)
  if [[ -n "${orphaned}" ]]; then
    for opid in ${orphaned}; do
      kill "${opid}" 2>/dev/null || true
      stopped=$(( stopped + 1 ))
    done
    sleep 0.5
    for opid in ${orphaned}; do
      kill -9 "${opid}" 2>/dev/null || true
    done
  fi

  echo "[*] Stopped ${stopped} UE process(es)."
  echo "[*] Waiting for TUN interfaces to teardown..."
  sleep 3.0
  # Forcibly remove any hung TUN devices
  local remaining_tuns
  remaining_tuns=$(ip link show | grep -o 'uesimtun[0-9]*' | tr '\n' ' ' || true)
  if [[ -n "${remaining_tuns}" ]]; then
    echo "    Forcibly clearing hung TUN devices: ${remaining_tuns}"
    for tun in ${remaining_tuns}; do
      ip link delete "${tun}" 2>/dev/null || true
    done
  fi
  if [[ "${stopped}" -ge 20 ]]; then
    echo "    [*] Allowing 5.0s buffer for 5G Core AMF/SMF context release..."
    sleep 5.0
  fi
  echo "    [✓] All uesimtun interfaces cleared."
}

show_status() {
  echo "================================================================="
  echo "   UERANSIM MULTI-UE STATUS                                      "
  echo "================================================================="

  local running_count=0
  if [[ -f "${PIDS_FILE}" ]]; then
    echo "Tracked UE Instances (${PIDS_FILE}):"
    printf "  %-8s %-18s %-8s %-20s %-8s %-20s\n" "PID" "IMSI" "SITE" "APN" "STATE" "CONFIG"
    printf "  %-8s %-18s %-8s %-20s %-8s %-20s\n" "--------" "------------------" "--------" "--------------------" "--------" "--------------------"
    while IFS=":" read -r pid imsi site apn cfg log; do
      if [[ -n "${pid}" ]]; then
        local st="STOPPED"
        if kill -0 "${pid}" 2>/dev/null; then
          st="RUNNING"
          running_count=$(( running_count + 1 ))
        fi
        printf "  %-8s %-18s %-8s %-20s %-8s %-20s\n" "${pid}" "imsi-${imsi}" "${site}" "${apn}" "${st}" "$(basename "${cfg}")"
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
        if [[ "${ipinfo}" == 10.63.1.* ]]; then
          site_tag="gnb-2 (Edge Site 1 - Local vLLM)"
        elif [[ "${ipinfo}" == 10.64.1.* ]]; then
          site_tag="gnb-3 (Edge Site 2 - Cross-Edge)"
        elif [[ "${ipinfo}" == 172.16.45.* ]]; then
          site_tag="core (Core Site)"
        fi
        local ip_clean="${ipinfo%%/*}"
        local has_rule="NO"
        if ip rule show 2>/dev/null | grep -q "from ${ip_clean}"; then
          has_rule="YES (Table $(( 1000 + ${ip_clean##*.} )))"
        fi
        echo "  - ${ifname}: ${ipinfo}  [${site_tag}]  Policy Route: ${has_rule}"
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
  local count_core="${3:-0}"
  local gnb2_ip="${4:-$DEFAULT_GNB2_IP}"
  local gnb3_ip="${5:-$DEFAULT_GNB3_IP}"
  local core_ip="${6:-$DEFAULT_CORE_IP}"

  local nr_ue_bin
  if ! nr_ue_bin=$(find_nr_ue); then
    echo "[ERROR] Could not find 'nr-ue' binary." >&2
    echo "        Please build UERANSIM or specify: export UERANSIM_BIN=/path/to/nr-ue" >&2
    exit 1
  fi

  # Stop any lingering instances and clean up stale state from previous runs
  stop_all_ues >/dev/null 2>&1 || true
  mkdir -p "${CONFIGS_DIR}" "${LOGS_DIR}"
  rm -f "${PIDS_FILE}"
  touch "${PIDS_FILE}"

  local total=$(( count_gnb2 + count_gnb3 + count_core ))
  if [[ "${total}" -gt 50 ]]; then
    echo "[WARNING] Requested ${total} UEs exceeds the provisioned 50-UE range (001015000000001..050)." >&2
  fi

  echo "[*] Spawning ${total} UERANSIM UEs using binary: ${nr_ue_bin}"
  echo "    gnb-2 : ${count_gnb2} UEs -> ${gnb2_ip} (APN: embb.gnb2.testbed -> Static: 10.63.1.101+)"
  echo "    gnb-3 : ${count_gnb3} UEs -> ${gnb3_ip} (APN: embb.gnb3.testbed -> Static: 10.64.1.101+)"
  if [[ "${count_core}" -gt 0 ]]; then
    echo "    core  : ${count_core} UEs -> ${core_ip} (APN: embb.testbed      -> Static: 172.16.45.101+)"
  fi
  echo ""

  local ue_idx=1

  # Launch gnb-2 UEs (UEs 1 .. count_gnb2)
  if [[ "${count_gnb2}" -gt 0 ]]; then
    echo "  [Site: gnb-2]"
    for _ in $(seq 1 "${count_gnb2}"); do
      local imsi="${DEFAULT_IMSI_PREFIX}$(printf "%02d" "${ue_idx}")"
      local cfg="${CONFIGS_DIR}/ue-${ue_idx}-${imsi}-gnb2.yaml"
      local log="${LOGS_DIR}/ue-${ue_idx}-${imsi}-gnb2.log"
      local apn="embb.gnb2.testbed"

      generate_ue_config "${cfg}" "${imsi}" "${gnb2_ip}" "${apn}"
      "${nr_ue_bin}" -c "${cfg}" > "${log}" 2>&1 &
      local pid=$!
      echo "${pid}:${imsi}:gnb-2:${apn}:${cfg}:${log}" >> "${PIDS_FILE}"
      echo "    [UE ${ue_idx}] imsi-${imsi} -> gnb-2 (Expected IP: 10.63.1.$((100 + ue_idx)), PID: ${pid})"
      ue_idx=$(( ue_idx + 1 ))
      sleep 0.2
    done
  fi

  # Launch gnb-3 UEs (UEs count_gnb2+1 .. count_gnb2+count_gnb3)
  if [[ "${count_gnb3}" -gt 0 ]]; then
    echo "  [Site: gnb-3]"
    for _ in $(seq 1 "${count_gnb3}"); do
      local imsi="${DEFAULT_IMSI_PREFIX}$(printf "%02d" "${ue_idx}")"
      local cfg="${CONFIGS_DIR}/ue-${ue_idx}-${imsi}-gnb3.yaml"
      local log="${LOGS_DIR}/ue-${ue_idx}-${imsi}-gnb3.log"
      local apn="embb.gnb3.testbed"

      generate_ue_config "${cfg}" "${imsi}" "${gnb3_ip}" "${apn}"
      "${nr_ue_bin}" -c "${cfg}" > "${log}" 2>&1 &
      local pid=$!
      echo "${pid}:${imsi}:gnb-3:${apn}:${cfg}:${log}" >> "${PIDS_FILE}"
      echo "    [UE ${ue_idx}] imsi-${imsi} -> gnb-3 (Expected IP: 10.64.1.$((100 + ue_idx)), PID: ${pid})"
      ue_idx=$(( ue_idx + 1 ))
      sleep 0.2
    done
  fi

  # Launch Core UEs if requested
  if [[ "${count_core}" -gt 0 ]]; then
    echo "  [Site: core]"
    for _ in $(seq 1 "${count_core}"); do
      local imsi="${DEFAULT_IMSI_PREFIX}$(printf "%02d" "${ue_idx}")"
      local cfg="${CONFIGS_DIR}/ue-${ue_idx}-${imsi}-core.yaml"
      local log="${LOGS_DIR}/ue-${ue_idx}-${imsi}-core.log"
      local apn="embb.testbed"

      generate_ue_config "${cfg}" "${imsi}" "${core_ip}" "${apn}"
      "${nr_ue_bin}" -c "${cfg}" > "${log}" 2>&1 &
      local pid=$!
      echo "${pid}:${imsi}:core:${apn}:${cfg}:${log}" >> "${PIDS_FILE}"
      echo "    [UE ${ue_idx}] imsi-${imsi} -> core (Expected IP: 172.16.45.$((100 + ue_idx)), PID: ${pid})"
      ue_idx=$(( ue_idx + 1 ))
      sleep 0.2
    done
  fi

  echo ""
  local expected_total=$(( count_gnb2 + count_gnb3 + count_core ))
  local max_wait=$(( 35 + expected_total * 2 ))
  echo "[*] Waiting for 5G NAS registration & PDU session establishment (expecting ${expected_total} UEs, timeout ${max_wait}s)..."
  local ready_tuns=0
  for attempt in $(seq 1 "${max_wait}"); do
    ready_tuns=$(ip -o -4 addr show 2>/dev/null | grep -E "uesimtun.*(10\.63\.1\.|10\.64\.1\.|172\.16\.45\.)" | wc -l || true)
    if [[ "${ready_tuns}" -ge "${expected_total}" && "${expected_total}" -gt 0 ]]; then
      echo "    [✓] All ${ready_tuns}/${expected_total} uesimtun interface(s) established in ${attempt}s!"
      break
    fi
    sleep 1
  done

  if [[ "${ready_tuns}" -lt "${expected_total}" ]]; then
    echo "    [!] Warning: Only ${ready_tuns}/${expected_total} uesimtun interfaces established after ${max_wait}s."
    echo "        Checking for failed UE processes..."
    while IFS=":" read -r pid imsi site apn cfg log; do
      if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
        echo "        [FAIL] UE PID ${pid} (imsi-${imsi}, ${site}) crashed/exited! Recent log:"
        tail -n 3 "${log}" 2>/dev/null | sed 's/^/          /' || true
      fi
    done < "${PIDS_FILE}"
  fi

  setup_routes
  show_status
}

run_mobility_lifecycle() {
  check_root

  local total_ues="${1:-20}"
  local phase_sec="${2:-60}"

  echo "================================================================="
  echo "   UERANSIM AUTOMATED MOBILITY LIFECYCLE (FIXED IMSI POOL)       "
  echo "================================================================="
  echo "   Total Workload : ${total_ues} UEs (using fixed pool 001015000000001..)"
  echo "   Phase Duration : ${phase_sec} seconds per split"
  echo "   Phases         : t1 (80:20) -> t2 (50:50) -> t3 (20:80) -> t4 (10:90)"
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
    start_multi_ue "${ues_gnb2}" "${ues_gnb3}" 0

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
    COUNT_CORE=0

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
        --core)
          COUNT_CORE="$2"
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

    if [[ -n "${COUNT_GNB2}" || -n "${COUNT_GNB3}" || "${COUNT_CORE}" -gt 0 ]]; then
      C2="${COUNT_GNB2:-0}"
      C3="${COUNT_GNB3:-0}"
      start_multi_ue "${C2}" "${C3}" "${COUNT_CORE}"
    else
      P2=$(echo "${SPLIT}" | cut -d: -f1)
      C2=$(( TOTAL_UES * P2 / 100 ))
      C3=$(( TOTAL_UES - C2 ))
      start_multi_ue "${C2}" "${C3}" "${COUNT_CORE}"
    fi
    ;;

  stop)
    check_root
    stop_all_ues
    ;;

  routes|setup-routes)
    setup_routes
    ;;

  clean-routes)
    clean_routes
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
    echo "5G MEC Multi-UE & UERANSIM Mobility Manager (Fixed IMSI & Static IP Pool)"
    echo ""
    echo "Usage:"
    echo "  sudo $0 start [TOTAL_UES] [--split GNB2:GNB3]     Start multi-UE with given ratio"
    echo "  sudo $0 start --gnb2 [COUNT] --gnb3 [COUNT]       Start explicit UE counts per site"
    echo "  sudo $0 setup-routes                              Configure Linux policy routing for active TUNs"
    echo "  sudo $0 clean-routes                              Clear custom policy routing rules & tables"
    echo "  sudo $0 status                                    Display active UEs & uesimtun devices"
    echo "  sudo $0 stop                                      Stop all running UEs & teardown TUNs"
    echo "  sudo $0 mobility [TOTAL_UES] [PHASE_DURATION]     Run automated 4-phase mobility"
    echo ""
    echo "Examples:"
    echo "  sudo $0 start 20 --split 80:20"
    echo "  sudo $0 start --gnb2 16 --gnb3 4"
    echo "  sudo $0 setup-routes"
    echo "  sudo $0 status"
    echo "  sudo $0 mobility 20 60"
    echo "  sudo $0 stop"
    ;;

  *)
    echo "[ERROR] Unknown command '${COMMAND}'. Run '$0 help' for usage."
    exit 1
    ;;
esac
