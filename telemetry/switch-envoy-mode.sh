#!/usr/bin/env bash
# ==============================================================================
# 5G MEC UPF Envoy Mode Switcher (Core, gnb-2, gnb-3)
#
# Switches Envoy UPF routing between:
#   1. roundrobin : Cluster-wide round-robin across all vLLM pods (via Envoy)
#   2. spillover  : Locality-preferred breakout (Priority 0) with cluster spillover (Priority 1)
#
# Usage:
#   ./switch-envoy-mode.sh [roundrobin | spillover | status]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="${SCRIPT_DIR}/configmaps"

MODE="${1:-status}"

case "${MODE}" in
  roundrobin|rr)
    echo "========================================================================"
    echo "  Applying UPF Envoy Mode: CLUSTER ROUND-ROBIN (Core, gnb-2, gnb-3)"
    echo "========================================================================"
    kubectl apply -f "${CONFIG_DIR}/upf-envoy-mode-roundrobin.yaml"
    echo "[*] Restarting UPF Envoy pods on core-5g, gnb-2, and gnb-3..."
    kubectl -n open5gs delete pod upf-0 upf-gnb-2-0 upf-gnb-3-0
    echo "[*] Waiting for all UPF Envoy pods to become Ready..."
    kubectl -n open5gs wait --for=condition=Ready pod/upf-0 pod/upf-gnb-2-0 pod/upf-gnb-3-0 --timeout=90s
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
    kubectl -n open5gs wait --for=condition=Ready pod/upf-0 pod/upf-gnb-2-0 pod/upf-gnb-3-0 --timeout=90s
    echo "[✓] All UPF Envoys now operating in LOCALITY + SPILLOVER mode."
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

  *)
    echo "Usage: $0 [roundrobin | spillover | status]"
    exit 1
    ;;
esac

# Health check across all three sites
echo ""
echo "[*] Verifying Envoy Health Endpoints on Port 30090..."
C1_STATUS=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://10.34.211.140:30090/health || echo "FAIL")
C2_STATUS=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://10.34.211.196:30090/health || echo "FAIL")
C3_STATUS=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://10.34.210.3:30090/health || echo "FAIL")
echo "    core-5g (10.34.211.140:30090/health): HTTP ${C1_STATUS}"
echo "    gnb-2   (10.34.211.196:30090/health): HTTP ${C2_STATUS}"
echo "    gnb-3   (10.34.210.3:30090/health)  : HTTP ${C3_STATUS}"
echo "========================================================================"
