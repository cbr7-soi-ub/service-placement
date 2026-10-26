#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Stepped Ramping Load Test (256 Tokens)
# Fires concurrent bursts in increasing stages: 5 -> 10 -> 20 -> 50 -> 100 -> 200 -> 300
#
# Usage via nr-binder:
#   ./ueransim/build/nr-binder <UE_IP> ./ramp-load-test-128.sh [COOLDOWN_SEC] [VLLM_URL]
#
# Examples:
#   # Run default ramp (5, 10, 20, 50, 100, 200, 300) with 5s cooldown between stages:
#   ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/ramp-load-test-128.sh
#
#   # Run with custom stages via environment variable:
#   STAGES="5 10 20 30" ./ueransim/build/nr-binder 10.64.1.3 5g-placement-controller/test/ramp-load-test-128.sh
# ==============================================================================
set -euo pipefail

# Ensure sufficient file descriptors for high concurrency bursts
ulimit -n 65535 2>/dev/null || true

COOLDOWN_SEC="${1:-5}"
VLLM_URL="${2:-http://10.34.211.196:30090/v1/chat/completions}"
MODELS_URL="${VLLM_URL%/v1/*}/v1/models"
DETECTED_MODEL=$(curl -s --max-time 3 "${MODELS_URL}" 2>/dev/null | grep -o '"id":"[^"]*"' | head -n1 | cut -d'"' -f4 || true)
MODEL_NAME="${MODEL:-${DETECTED_MODEL:-/models/Qwen3-4B-Instruct-2507}}"

# Default stepped ramp stages
STAGES_STR="${STAGES:-5 10 20 50 100 200 300}"
read -ra STAGES_ARR <<< "$STAGES_STR"

BASE_DIR=$(mktemp -d)

cleanup() {
  echo ""
  echo "[*] Aborting / Cleaning up background requests..."
  kill $(jobs -p) 2>/dev/null || true
  rm -rf "$BASE_DIR"
  echo "[*] Done."
}
trap cleanup SIGINT SIGTERM EXIT

echo "================================================================="
echo "   5G AI EDGE STEPPED RAMPING STRESS TEST (256 TOKENS)           "
echo "================================================================="
echo "   Target URL    : ${VLLM_URL}"
echo "   Ramp Stages   : ${STAGES_STR} concurrent requests"
echo "   Cooldown      : ${COOLDOWN_SEC}s between stages"
echo "================================================================="
echo ""

send_burst_request() {
  local stage=$1
  local req_id=$2
  local stage_dir=$3
  local tmp_file="${stage_dir}/res_${req_id}.txt"
  
  local start_ts
  start_ts=$(date +%s%3N)
  
  local response
  response=$(curl -s -i -X POST "${VLLM_URL}" \
    -H "Content-Type: application/json" \
    --max-time 180 \
    -d "{
      \"model\": \"${MODEL_NAME}\",
      \"messages\": [
        {
          \"role\": \"system\",
          \"content\": \"You are a real-time 5G MEC edge intelligence controller supervising multi-access edge computing nodes, UPF user plane function offloading, and autonomous workload orchestration.\"
        },
        {
          \"role\": \"user\",
          \"content\": \"CRITICAL 5G MEC INCIDENT TELEMETRY REPORT:\n- Node edge-02 (Site gnb-2): Thermal throttling threshold reached at 88C; GPU temperature is critical. PCIe bus saturation at 94%, NVLink peer memory bandwidth throttled to 12 GB/s, and vLLM token generation latency P99 degraded to 420ms (SLO violation target < 200ms). Active PDU sessions: 88 connected UEs, CQI averaging 7.1, with 3.8% packet loss across the N3 interface.\n- Node edge-01 (Site gnb-1): Available headroom - CPU 28% utilized, GPU VRAM 35% utilized (8.4 GB free), ambient temperature 24C, active PDU sessions: 42 UEs with CQI averaging 12.4 and N3 latency 8.2ms.\n- Node edge-03 (Site gnb-3): Available headroom - CPU 41% utilized, GPU VRAM 52% utilized (6.1 GB free), ambient temperature 27C, active PDU sessions: 35 UEs with CQI averaging 11.8.\n- Core UPF Router: Backhaul aggregate throughput saturated at 9.4 Gbps across N6 data network. Jitter spikes exceeding 18ms detected on ultra-reliable low-latency communication (URLLC) slices serving autonomous automated guided vehicles (AGVs).\n\nOPERATIONAL DIRECTIVE:\nProvide an immediate, actionable 5-stage emergency response and mitigation plan in at least 200 words:\n1. Proactive traffic steering and UE handover triggers across gNB cells.\n2. Workload migration sequence using LMCache P2P KV-cache transfer to preserve LLM session context without recomputation.\n3. GPU and CPU resource headroom re-balancing to ensure zero packet drop.\n4. URLLC queue priority and QoS flow enforcement rules on UPF N3/N6 interfaces.\n5. Automated health check verification and post-incident recovery criteria.\"
        }
      ],
      \"max_tokens\": 256,
      \"min_tokens\": 240,
      \"temperature\": 0.7
    }" 2>/dev/null || true)
  
  local end_ts
  end_ts=$(date +%s%3N)
  local client_rtt=$(( end_ts - start_ts ))
  
  local http_status
  http_status=$(echo "${response}" | grep -i '^HTTP/' | tail -n 1 | awk '{print $2}' || echo "000")
  
  local envoy_time
  envoy_time=$(echo "${response}" | grep -i '^x-envoy-upstream-service-time:' | tr -d '\r\n' | awk '{print $2}' || echo "0")
  
  local ttft_ms="0"
  local body
  body=$(echo "${response}" | sed -n '/^\r\{0,1\}$/,$p' | tail -n +2)
  if command -v jq >/dev/null 2>&1 && echo "${body}" | jq -e . >/dev/null 2>&1; then
    ttft_ms=$(echo "${body}" | jq -r '.metrics.time_to_first_token_ms // 0')
  fi

  echo "${req_id},${http_status},${client_rtt},${envoy_time},${ttft_ms}" > "${tmp_file}"
}

TOTAL_STAGES=${#STAGES_ARR[@]}
STAGE_INDEX=0

for BURST in "${STAGES_ARR[@]}"; do
  STAGE_INDEX=$(( STAGE_INDEX + 1 ))
  STAGE_DIR="${BASE_DIR}/stage_${BURST}"
  mkdir -p "${STAGE_DIR}"

  echo "-----------------------------------------------------------------"
  echo ">>> [STAGE ${STAGE_INDEX}/${TOTAL_STAGES}] FIRING ${BURST} REQUESTS SIMULTANEOUSLY..."
  echo "-----------------------------------------------------------------"
  
  STAGE_START=$(date +%s%3N)
  
  # Fire all requests concurrently all at once
  for i in $(seq 1 "${BURST}"); do
    send_burst_request "${BURST}" "$i" "${STAGE_DIR}" &
  done

  # Wait for this entire stage batch to complete
  wait
  
  STAGE_END=$(date +%s%3N)
  STAGE_SECS=$(awk "BEGIN {print (${STAGE_END} - ${STAGE_START}) / 1000}")

  # Aggregate stage results using Python
  STAGE_DIR="${STAGE_DIR}" BURST="${BURST}" STAGE_SECS="${STAGE_SECS}" python3 -c '
import glob, math, os

stage_dir = os.environ.get("STAGE_DIR", "")
burst = int(os.environ.get("BURST", 0))
stage_secs = float(os.environ.get("STAGE_SECS", 0))

results = []
success = 0
failed = 0

for f in glob.glob(f"{stage_dir}/res_*.txt"):
    with open(f) as fp:
        line = fp.read().strip()
        if not line: continue
        parts = line.split(",")
        if len(parts) >= 5:
            req_id, status, rtt, envoy_t, ttft = parts
            if status == "200":
                success += 1
                try:
                    results.append((float(rtt), float(envoy_t), float(ttft)))
                except:
                    pass
            else:
                failed += 1

results.sort(key=lambda x: x[0])
n = len(results)

def quantile(vals, q):
    if not vals: return 0.0
    idx = int(math.ceil(q * len(vals))) - 1
    return vals[max(0, min(idx, len(vals)-1))]

if n > 0:
    rtts = [x[0] for x in results]
    envoys = [x[1] for x in results]
    ttfts = [x[2] for x in results]
    
    print(f"  [Stage {burst} Result] Completed: {success}/{burst} (200 OK) | Failed: {failed} | Time: {stage_secs:.2f}s | Rate: {success/stage_secs:.2f} req/s")
    print(f"    - Client Latency (RTT)   : Mean={sum(rtts)/n:.1f}ms | P50={quantile(rtts, 0.50):.1f}ms | P90={quantile(rtts, 0.90):.1f}ms | Max={max(rtts):.1f}ms")
    print(f"    - Envoy Upstream Latency : Mean={sum(envoys)/n:.1f}ms | P50={quantile(envoys, 0.50):.1f}ms | P90={quantile(envoys, 0.90):.1f}ms | Max={max(envoys):.1f}ms")
    print(f"    - TTFT (Prefill Latency) : Mean={sum(ttfts)/n:.1f}ms | P50={quantile(ttfts, 0.50):.1f}ms | P90={quantile(ttfts, 0.90):.1f}ms | Max={max(ttfts):.1f}ms")
else:
    print(f"  [Stage {burst} Result] ALL {burst} REQUESTS FAILED / TIMED OUT!")
'

  # If not the last stage, pause for cooldown so Grafana shows a clean staircase step
  if [ "${STAGE_INDEX}" -lt "${TOTAL_STAGES}" ]; then
    echo "[*] Cooldown ${COOLDOWN_SEC}s before next stage (check Grafana stair-step)..."
    sleep "${COOLDOWN_SEC}"
  fi
  echo ""
done

echo "================================================================="
echo "   RAMPING STRESS TEST COMPLETED ACROSS ALL STAGES!              "
echo "   Check your Grafana dashboard to observe:                      "
echo "   1. Staircase increase in UE Request Arrival Rate (lambda_n)   "
echo "   2. Active in-flight requests queueing up                      "
echo "   3. P90 SLO degradation threshold under peak load              "
echo "================================================================="

