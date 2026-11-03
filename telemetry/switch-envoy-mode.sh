#!/usr/bin/env bash
# ==============================================================================
# 5G MEC UPF Envoy Mode Switcher (Core, gnb-2, gnb-3)
#
# Switches Envoy UPF routing between:
#   1. roundrobin : Cluster-wide round-robin across all vLLM pods (via Envoy)
#   2. spillover  : Locality-preferred breakout (Priority 0) with cluster spillover (Priority 1)
#
# Usage:
#   ./switch-envoy-mode.sh [roundrobin | spillover | status] [timeout_sec]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${SCRIPT_DIR}/configmaps"

MODE="${1:-status}"

# Helper function: Check HTTP status code for an endpoint
check_endpoint() {
  local ip="$1"
  local port="${2:-30090}"
  local path="${3:-/health}"
  local timeout="${4:-2}"
  local code
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time "${timeout}" "http://${ip}:${port}${path}" 2>/dev/null || true)
  if [[ -z "${code}" || "${code}" == "000" ]]; then
    echo "FAIL"
  else
    echo "${code}"
  fi
}

format_status() {
  local code="$1"
  if [[ "${code}" == "200" ]]; then
    echo "HTTP 200"
  elif [[ "${code}" == "FAIL" ]]; then
    echo "HTTP FAIL"
  else
    echo "HTTP ${code}"
  fi
}

case "${MODE}" in
  roundrobin|rr)
    echo "========================================================================"
    echo "  Applying UPF Envoy Mode: CLUSTER ROUND-ROBIN (Core, gnb-2, gnb-3)"
    echo "========================================================================"
    kubectl apply -f "${CONFIG_DIR}/upf-envoy-mode-roundrobin.yaml"
    echo "[*] Restarting UPF Envoy pods on core-5g, gnb-2, and gnb-3..."
    kubectl -n open5gs delete pod upf-0 upf-gnb-2-0 upf-gnb-3-0
    echo "[*] Waiting for all UPF Envoy pods to become Ready..."
    if ! kubectl -n open5gs wait --for=condition=Ready pod/upf-0 pod/upf-gnb-2-0 pod/upf-gnb-3-0 --timeout=90s; then
      echo "[!] Warning: Some UPF Envoy pods did not report Ready within 90s (continuing to health check)..."
    fi
    echo "[✓] All UPF Envoys now operating in CLUSTER ROUND-ROBIN mode."
    ;;

  spillover|sp)
    echo "========================================================================"
    echo "  Applying UPF Envoy Mode: LOCALITY-PREFERRED WITH SPILLOVER (Core, gnb-2, gnb-3)"
    echo "========================================================================"
    kubectl apply -f "${CONFIG_DIR}/upf-envoy-mode-spillover.yaml"
    echo "[*] Restarting UPF Envoy pods on core-5g, gnb-2, and gnb-3..."
    kubectl -n open5gs delete pod upf-0 upf-gnb-2-0 upf-gnb-3-0
    echo "[*] Waiting for all UPF Envoy pods to become Ready..."
    if ! kubectl -n open5gs wait --for=condition=Ready pod/upf-0 pod/upf-gnb-2-0 pod/upf-gnb-3-0 --timeout=90s; then
      echo "[!] Warning: Some UPF Envoy pods did not report Ready within 90s (continuing to health check)..."
    fi
    echo "[✓] All UPF Envoys now operating in LOCALITY + SPILLOVER mode."
    ;;

  strict_local|local|sl)
    echo "========================================================================"
    echo "  Applying UPF Envoy Mode: STRICT LOCAL BREAKOUT ONLY (Core, gnb-2, gnb-3)"
    echo "========================================================================"
    kubectl apply -f "${CONFIG_DIR}/upf-envoy-mode-local.yaml"
    echo "[*] Restarting UPF Envoy pods on core-5g, gnb-2, and gnb-3..."
    kubectl -n open5gs delete pod upf-0 upf-gnb-2-0 upf-gnb-3-0
    echo "[*] Waiting for all UPF Envoy pods to become Ready..."
    if ! kubectl -n open5gs wait --for=condition=Ready pod/upf-0 pod/upf-gnb-2-0 pod/upf-gnb-3-0 --timeout=90s; then
      echo "[!] Warning: Some UPF Envoy pods did not report Ready within 90s (continuing to health check)..."
    fi
    echo "[✓] All UPF Envoys now operating in STRICT LOCAL mode."
    ;;
  status)
    echo "========================================================================"
    echo "  CURRENT UPF ENVOY ROUTING STATUS"
    echo "========================================================================"
    echo "--- core-5g Envoy Cluster Targets ---"
    kubectl -n open5gs get configmap upf-envoy-config -o jsonpath='{.data.envoy\.yaml}' | grep -A 10 "cluster:" || true
    echo ""
    echo "--- gnb-2 Envoy Cluster Targets ---"
    kubectl -n open5gs get configmap upf-gnb-2-envoy-config -o jsonpath='{.data.envoy\.yaml}' | grep -A 10 "cluster:" || true
    echo ""
    echo "--- gnb-3 Envoy Cluster Targets ---"
    kubectl -n open5gs get configmap upf-gnb-3-envoy-config -o jsonpath='{.data.envoy\.yaml}' | grep -A 10 "cluster:" || true
    echo ""
    echo "--- Envoy UPF Pods ---"
    kubectl -n open5gs get pods -l app=upf -o wide
    kubectl -n open5gs get pods -l app=upf-gnb-2 -o wide
    kubectl -n open5gs get pods -l app=upf-gnb-3 -o wide
    ;;

  help|-h|--help)
    echo "Usage: $0 [roundrobin | spillover | strict_local | status] [timeout_sec]"
    exit 0
    ;;

  *)
    echo "Usage: $0 [roundrobin | spillover | strict_local | status] [timeout_sec]"
    exit 1
    ;;
esac

# Health check across all three sites with polling and tolerance
if [[ "${MODE}" == "status" ]]; then
  DEFAULT_TIMEOUT=0
else
  DEFAULT_TIMEOUT=60
fi
WAIT_TIMEOUT="${2:-${ENVOY_HEALTH_TIMEOUT:-${DEFAULT_TIMEOUT}}}"

echo ""
if [[ ${WAIT_TIMEOUT} -gt 0 ]]; then
  echo "[*] Verifying Envoy Health Endpoints on Port 30090 (waiting up to ${WAIT_TIMEOUT}s for warmup)..."
else
  echo "[*] Verifying Envoy Health Endpoints on Port 30090..."
fi

START_TIME=$(date +%s)
POLL_INTERVAL=2
LAST_LOG_TIME=0
ALL_READY=false

while true; do
  C1_STATUS=$(check_endpoint "10.34.211.140")
  C2_STATUS=$(check_endpoint "10.34.211.196")
  C3_STATUS=$(check_endpoint "10.34.210.3")

  if [[ "${C1_STATUS}" == "200" && "${C2_STATUS}" == "200" && "${C3_STATUS}" == "200" ]]; then
    ALL_READY=true
    break
  fi

  NOW=$(date +%s)
  ELAPSED=$(( NOW - START_TIME ))
  if [[ ${ELAPSED} -ge ${WAIT_TIMEOUT} ]]; then
    ALL_READY=false
    break
  fi

  if [[ "${MODE}" != "status" ]] && [[ $(( NOW - LAST_LOG_TIME )) -ge 4 ]]; then
    echo "    Endpoints warming up... (${ELAPSED}s elapsed: core-5g=${C1_STATUS}, gnb-2=${C2_STATUS}, gnb-3=${C3_STATUS})"
    LAST_LOG_TIME=${NOW}
  fi

  sleep "${POLL_INTERVAL}"
done

echo "    core-5g (10.34.211.140:30090/health): $(format_status "${C1_STATUS}")"
echo "    gnb-2   (10.34.211.196:30090/health): $(format_status "${C2_STATUS}")"
echo "    gnb-3   (10.34.210.3:30090/health)  : $(format_status "${C3_STATUS}")"

if [[ "${ALL_READY}" == "true" ]]; then
  echo "[✓] All UPF Envoy health endpoints are verified healthy (HTTP 200)."
else
  echo "[!] Note: One or more Envoy health endpoints did not return HTTP 200 within ${WAIT_TIMEOUT}s (tolerated)."
fi
echo "========================================================================"
