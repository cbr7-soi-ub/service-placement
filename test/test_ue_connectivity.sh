#!/usr/bin/env bash
# ==============================================================================
# 5G MEC Multi-UE & nr-binder Connectivity Verification Tool
#
# Inspects all active uesimtun* interfaces on the host, verifies Linux policy
# routing rules, and tests end-to-end data plane reachability to the 5G UPF
# gateway and the vLLM edge inference service.
#
# Usage:
#   ./test_ue_connectivity.sh [VLLM_URL]
#
# Example:
#   ./test_ue_connectivity.sh
#   ./test_ue_connectivity.sh http://10.34.211.196:30090/health
# ==============================================================================
set -eo pipefail

VLLM_URL="${1:-http://10.34.211.196:30090/health}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Locate nr-binder binary if available
NR_BINDER=""
if [[ -n "${UERANSIM_BIN:-}" && -x "$(dirname "${UERANSIM_BIN}")/nr-binder" ]]; then
  NR_BINDER="$(dirname "${UERANSIM_BIN}")/nr-binder"
elif [[ -x "${SCRIPT_DIR}/../../Open5GS-Testbed/ueransim/build/nr-binder" ]]; then
  NR_BINDER="${SCRIPT_DIR}/../../Open5GS-Testbed/ueransim/build/nr-binder"
elif [[ -x "${HOME}/ueransim/build/nr-binder" ]]; then
  NR_BINDER="${HOME}/ueransim/build/nr-binder"
elif [[ -x "./build/nr-binder" ]]; then
  NR_BINDER="./build/nr-binder"
fi

echo "================================================================="
echo "   5G MEC MULTI-UE DATA PLANE & NR-BINDER CONNECTIVITY CHECK    "
echo "================================================================="
echo "Target vLLM URL : ${VLLM_URL}"
if [[ -n "${NR_BINDER}" ]]; then
  echo "nr-binder Bin   : ${NR_BINDER}"
else
  echo "nr-binder Bin   : Not detected (using curl --interface directly)"
fi
echo "================================================================="
echo ""

# Scan active uesimtun interfaces
tuns=()
while read -r line; do
  if [[ -n "${line}" ]]; then
    dev=$(echo "${line}" | awk '{print $2}' | tr -d ':')
    tuns+=( "${dev}" )
  fi
done < <(ip -o link show 2>/dev/null | grep 'uesimtun' | sort -V || true)

if [[ ${#tuns[@]} -eq 0 ]]; then
  echo "[!] No 'uesimtun*' interfaces found on this host."
  echo "    Spawn UEs first using: sudo ./run-multi-ue.sh start 20 --split 80:20"
  exit 1
fi

echo "Discovered ${#tuns[@]} active uesimtun interface(s):"
printf "  %-11s %-15s %-8s %-14s %-12s %-15s\n" "INTERFACE" "UE IP" "SITE" "POLICY ROUTE" "PING GW" "HTTP STATUS"
printf "  %-11s %-15s %-8s %-14s %-12s %-15s\n" "-----------" "---------------" "--------" "--------------" "------------" "---------------"

success_count=0
fail_count=0

for dev in "${tuns[@]}"; do
  ip_cidr=$(ip -o -4 addr show "${dev}" 2>/dev/null | awk '{print $4}' || true)
  ip="${ip_cidr%%/*}"

  if [[ -z "${ip}" ]]; then
    printf "  %-11s %-15s %-8s %-14s %-12s %-15s\n" "${dev}" "no-ip" "-" "NO" "FAIL" "FAIL"
    fail_count=$(( fail_count + 1 ))
    continue
  fi

  # Determine site & gateway
  site="unknown"
  gw=""
  if [[ "${ip}" == 10.63.1.* ]]; then
    site="gnb-2"
    gw="10.63.1.1"
  elif [[ "${ip}" == 10.64.1.* ]]; then
    site="gnb-3"
    gw="10.64.1.1"
  elif [[ "${ip}" == 172.16.45.* ]]; then
    site="core"
    gw="172.16.45.1"
  fi

  # Check policy routing
  has_pbr="NO"
  if ip rule show 2>/dev/null | grep -q "from ${ip}"; then
    has_pbr="YES"
  fi

  # Test Ping to UPF Gateway
  ping_status="PASS"
  if ! ping -c 1 -W 1 -I "${ip}" "${gw}" >/dev/null 2>&1; then
    if ! ping -c 1 -W 1 -I "${dev}" "${gw}" >/dev/null 2>&1; then
      ping_status="FAIL"
    fi
  fi

  # Test HTTP to vLLM
  http_code=""
  if [[ -n "${NR_BINDER}" ]]; then
    # Test via nr-binder
    http_code=$("${NR_BINDER}" "${ip}" curl -s -m 4 -o /dev/null -w "%{http_code}" "${VLLM_URL}" 2>/dev/null || true)
  fi

  if [[ -z "${http_code}" || "${http_code}" == "000" ]]; then
    # Fallback to curl --interface <ip>
    http_code=$(curl -s -m 4 -o /dev/null -w "%{http_code}" --interface "${ip}" "${VLLM_URL}" 2>/dev/null || true)
  fi

  if [[ -z "${http_code}" || "${http_code}" == "000" ]]; then
    # Fallback to curl --interface <dev>
    http_code=$(curl -s -m 4 -o /dev/null -w "%{http_code}" --interface "${dev}" "${VLLM_URL}" 2>/dev/null || true)
  fi

  http_display="${http_code}"
  if [[ "${http_code}" == "200" ]]; then
    http_display="200 OK ✓"
    success_count=$(( success_count + 1 ))
  else
    http_display="${http_code:-ERR} ✗"
    fail_count=$(( fail_count + 1 ))
  fi

  printf "  %-11s %-15s %-8s %-14s %-12s %-15s\n" "${dev}" "${ip}" "${site}" "${has_pbr}" "${ping_status}" "${http_display}"
done

echo ""
echo "================================================================="
echo "Connectivity Summary: ${success_count} Passed | ${fail_count} Failed"
if [[ "${fail_count}" -gt 0 ]]; then
  echo "[!] Some interfaces failed reachability."
  echo "    Ensure policy routing is active: sudo ./run-multi-ue.sh setup-routes"
else
  echo "[✓] All active UEs are fully connected to the 5G data plane and vLLM!"
fi
echo "================================================================="
