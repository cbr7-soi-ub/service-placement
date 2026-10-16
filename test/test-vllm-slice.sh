#!/usr/bin/env bash
set -euo pipefail

VLLM_URL="${1:-http://10.34.211.196:30090/v1/chat/completions}"

echo "[*] Sending long prompt to ${VLLM_URL} ..."
curl -i "${VLLM_URL}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-AWQ",
    "messages": [
      {
        "role": "system",
        "content": "You are an expert 5G and Multi-Access Edge Computing (MEC) network architect."
      },
      {
        "role": "user",
        "content": "Write a detailed, step-by-step technical breakdown (at least 800 words) explaining how 5G User Plane Function (UPF) local breakout, Envoy sidecar proxies, and distributed KV-cache sharing (LMCache with vLLM) work together to minimize Time-To-First-Token (TTFT) and Time-Per-Output-Token (TPOT) for mobile users moving across multiple gNodeBs. Include packet walkthroughs, queueing theory equations, and failure recovery scenarios."
      }
    ],
    "max_tokens": 1024,
    "temperature": 0.7
  }'
echo ""
