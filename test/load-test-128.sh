#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge: Single-UE Load Testing Script (256 Tokens)
#
# Usage via nr-binder:
#   ./ueransim/build/nr-binder <UE_IP> ./load-test-128.sh [COUNT] [CONCURRENCY] [DELAY_SEC] [VLLM_URL]
#
# Examples:
#   # Send 10 requests sequentially (1 by 1):
#   ./ueransim/build/nr-binder 10.63.1.4 5g-placement-controller/test/load-test-128.sh 10 1
#
#   # Send 20 requests with 3 parallel concurrent requests:
#   ./ueransim/build/nr-binder 10.63.1.4 5g-placement-controller/test/load-test-128.sh 20 3
# ==============================================================================
set -euo pipefail

TOTAL_REQUESTS="${1:-100}"
CONCURRENCY="${2:-2}"
DELAY_SEC="${3:-0}"
VLLM_URL="${4:-http://10.34.211.196:30090/v1/chat/completions}"
MODELS_URL="${VLLM_URL%/v1/*}/v1/models"
DETECTED_MODEL=$(curl -s --max-time 3 "${MODELS_URL}" 2>/dev/null | grep -o '"id":"[^"]*"' | head -n1 | cut -d'"' -f4 || true)
MODEL_NAME="${MODEL:-${DETECTED_MODEL:-/models/Qwen3-4B-Instruct-2507}}"

RESULTS_DIR=$(mktemp -d)
trap 'rm -rf "$RESULTS_DIR"' EXIT

echo "================================================================="
echo "   5G AI EDGE LOAD TESTING: 256 TOKENS WORKLOAD                  "
echo "================================================================="
echo "   Target URL    : ${VLLM_URL}"
echo "   Total Requests: ${TOTAL_REQUESTS}"
echo "   Concurrency   : ${CONCURRENCY} parallel workers"
echo "   Delay between : ${DELAY_SEC}s"
echo "================================================================="
echo ""

send_request() {
  local req_id=$1
  local tmp_file="${RESULTS_DIR}/res_${req_id}.txt"
  
  local start_ts
  start_ts=$(date +%s%3N)
  
  local response
  response=$(curl -s -i -X POST "${VLLM_URL}" \
    -H "Content-Type: application/json" \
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
  
  if [ "${http_status}" = "200" ]; then
    printf "  [Req %3d/%3d] HTTP %s | Client RTT: %5d ms | Envoy Upstream: %5s ms | TTFT: %s ms\n" \
      "${req_id}" "${TOTAL_REQUESTS}" "${http_status}" "${client_rtt}" "${envoy_time}" "${ttft_ms}"
  else
    printf "  [Req %3d/%3d] HTTP %s (FAILED) | RTT: %5d ms\n" \
      "${req_id}" "${TOTAL_REQUESTS}" "${http_status}" "${client_rtt}"
  fi
}

TEST_START=$(date +%s%3N)

for i in $(seq 1 "${TOTAL_REQUESTS}"); do
  send_request "$i" &
  
  # Throttle background jobs to stay within CONCURRENCY
  while [ "$(jobs -r -p | wc -l)" -ge "${CONCURRENCY}" ]; do
    sleep 0.05
  done
  
  if [ "${DELAY_SEC}" != "0" ] && [ "$i" -lt "${TOTAL_REQUESTS}" ]; then
    sleep "${DELAY_SEC}"
  fi
done

# Wait for all background requests to finish
wait

TEST_END=$(date +%s%3N)
TOTAL_TEST_SECS=$(awk "BEGIN {print (${TEST_END} - ${TEST_START}) / 1000}")

TOTAL_TEST_SECS="${TOTAL_TEST_SECS}" RESULTS_DIR="${RESULTS_DIR}" python3 -c '
import glob, math, os

results_dir = os.environ.get("RESULTS_DIR", "")
total_test_secs = float(os.environ.get("TOTAL_TEST_SECS", 0))

results = []
success = 0
failed = 0

for f in glob.glob(f"{results_dir}/res_*.txt"):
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

print("\n" + "="*65)
print("              LOAD TESTING SUMMARY REPORT (128 TOKENS)           ")
print("="*65)
print(f"Total Requests Sent     : {success + failed}")
print(f"Successful (HTTP 200)   : {success}")
print(f"Failed / Errors         : {failed}")
print(f"Total Test Duration     : {total_test_secs:.2f} s")
if total_test_secs > 0:
    print(f"Achieved Throughput     : {success / total_test_secs:.2f} req/s")
print("-" * 65)

if n > 0:
    rtts = [x[0] for x in results]
    envoys = [x[1] for x in results]
    ttfts = [x[2] for x in results]

    def quantile(vals, q):
        idx = int(math.ceil(q * len(vals))) - 1
        return vals[max(0, min(idx, len(vals)-1))]

    print(f"Client Latency (RTT)    : Min={min(rtts):.1f}ms | Mean={sum(rtts)/n:.1f}ms | P50={quantile(rtts, 0.50):.1f}ms | P90={quantile(rtts, 0.90):.1f}ms | Max={max(rtts):.1f}ms")
    print(f"Envoy Upstream Latency  : Min={min(envoys):.1f}ms | Mean={sum(envoys)/n:.1f}ms | P50={quantile(envoys, 0.50):.1f}ms | P90={quantile(envoys, 0.90):.1f}ms | Max={max(envoys):.1f}ms")
    print(f"Time To First Token     : Min={min(ttfts):.1f}ms | Mean={sum(ttfts)/n:.1f}ms | P50={quantile(ttfts, 0.50):.1f}ms | P90={quantile(ttfts, 0.90):.1f}ms | Max={max(ttfts):.1f}ms")
print("="*65)
'

