#!/usr/bin/env bash
# ==============================================================================
# 5G AI Edge Profiling Script: 1024 Tokens (Heavy / Deep Reasoning Workload)
# Usage: ./nr-binder <UE_IP> ./profile-vllm-1024.sh [VLLM_URL]
# ==============================================================================
set -euo pipefail

VLLM_URL="${1:-http://10.34.211.196:30090/v1/chat/completions}"
TMP_OUT=$(mktemp)
trap 'rm -f "$TMP_OUT"' EXIT

echo "[*] Profiling ~1024 Tokens workload against: ${VLLM_URL}"
START_TS=$(date +%s%3N)

curl -s -i -X POST "${VLLM_URL}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-AWQ",
    "messages": [
      {
        "role": "system",
        "content": "You are a principal 5G network slicing and multi-access edge computing (MEC) architect."
      },
      {
        "role": "user",
        "content": "Provide a comprehensive, exhaustive technical specification (at least 800 words) detailing how 5G User Plane Function (UPF) local breakout, dynamic Envoy sidecar proxying, and distributed KV-cache sharing (LMCache with vLLM) cooperate to eliminate Time-To-First-Token (TTFT) cold-start penalties during high-velocity gNodeB handovers. Detail the control-plane interactions, user-plane packet flows, queueing delay formulas, and failover topologies."
      }
    ],
    "max_tokens": 1024,
    "min_tokens": 980,
    "temperature": 0.7
  }' > "$TMP_OUT"

END_TS=$(date +%s%3N)
CLIENT_RTT=$(( END_TS - START_TS ))

# Parse HTTP headers and body
X_UE_IP=$(grep -i '^x-ue-ip:' "$TMP_OUT" | tr -d '\r\n' | awk '{print $2}' || echo "N/A")
X_UPF_SITE=$(grep -i '^x-upf-site:' "$TMP_OUT" | tr -d '\r\n' | awk '{print $2}' || echo "N/A")
X_ENVOY_TIME=$(grep -i '^x-envoy-upstream-service-time:' "$TMP_OUT" | tr -d '\r\n' | awk '{print $2}' || echo "N/A")
HTTP_STATUS=$(grep -i '^HTTP/' "$TMP_OUT" | tail -n 1 | awk '{print $2}' || echo "unknown")

# Extract JSON body
BODY=$(sed -n '/^\r\{0,1\}$/,$p' "$TMP_OUT" | tail -n +2)

if command -v jq >/dev/null 2>&1 && echo "$BODY" | jq -e . >/dev/null 2>&1; then
  PROMPT_TOKENS=$(echo "$BODY" | jq -r '.usage.prompt_tokens // "N/A"')
  COMPLETION_TOKENS=$(echo "$BODY" | jq -r '.usage.completion_tokens // "N/A"')
  TOTAL_TOKENS=$(echo "$BODY" | jq -r '.usage.total_tokens // "N/A"')
  TTFT_MS=$(echo "$BODY" | jq -r '.metrics.time_to_first_token_ms // "N/A"')
  GEN_TIME_MS=$(echo "$BODY" | jq -r '.metrics.generation_time_ms // "N/A"')
  QUEUE_TIME_MS=$(echo "$BODY" | jq -r '.metrics.queue_time_ms // "N/A"')
  TOKENS_PER_SEC=$(echo "$BODY" | jq -r '.metrics.tokens_per_second // "N/A"')
  CONTENT=$(echo "$BODY" | jq -r '.choices[0].message.content // "N/A"')
else
  PROMPT_TOKENS="N/A"
  COMPLETION_TOKENS="N/A"
  TOTAL_TOKENS="N/A"
  TTFT_MS="N/A"
  GEN_TIME_MS="N/A"
  QUEUE_TIME_MS="N/A"
  TOKENS_PER_SEC="N/A"
  CONTENT="$BODY"
fi

echo ""
echo "================================================================="
echo "               PROFILING REPORT: 1024 TOKENS                     "
echo "================================================================="
printf "%-32s : %s\n" "HTTP Status" "${HTTP_STATUS}"
printf "%-32s : %s\n" "Client IP (x-ue-ip)" "${X_UE_IP}"
printf "%-32s : %s\n" "UPF Ingress Site (x-upf-site)" "${X_UPF_SITE}"
printf "%-32s : %s ms\n" "Envoy Upstream Time" "${X_ENVOY_TIME}"
printf "%-32s : %s ms\n" "Total Client RTT" "${CLIENT_RTT}"
echo "-----------------------------------------------------------------"
printf "%-32s : %s\n" "Prompt Tokens" "${PROMPT_TOKENS}"
printf "%-32s : %s\n" "Completion (Generated) Tokens" "${COMPLETION_TOKENS}"
printf "%-32s : %s\n" "Total Tokens" "${TOTAL_TOKENS}"
echo "-----------------------------------------------------------------"
printf "%-32s : %s ms\n" "Time To First Token (TTFT)" "${TTFT_MS}"
printf "%-32s : %s ms\n" "vLLM Queue Time" "${QUEUE_TIME_MS}"
printf "%-32s : %s ms\n" "vLLM Generation Time" "${GEN_TIME_MS}"
printf "%-32s : %s tok/s\n" "vLLM Decode Throughput" "${TOKENS_PER_SEC}"
echo "================================================================="
echo ""
echo "[Generated Response Preview]:"
echo "${CONTENT}" | head -n 12
echo "..."

