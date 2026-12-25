#!/usr/bin/env bash
# Smoke-test the ported Neutrino-2 GGUF with frank's llama-server build.
# Usage: tools/smoke_test.sh <gguf-path> [port]
set -u
GGUF="${1:?usage: smoke_test.sh <gguf> [port]}"
PORT="${2:-8790}"
SERVER=/home/alex/Development/frank/llama.cpp/build/bin/llama-server
LOG=/tmp/neutrino-smoke-server.log

curl -s "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && { echo "port ${PORT} busy"; exit 1; }

nohup "${SERVER}" -m "${GGUF}" --alias neutrino-2 --host 127.0.0.1 --port "${PORT}" \
  -ngl 999 -c 8192 -fa on -np 1 --jinja --cache-reuse 256 --metrics --slots \
  --load-mode mmap --cache-ram 0 --timeout 14400 \
  --reasoning on --reasoning-format auto \
  >"${LOG}" 2>&1 &
SPID=$!
echo "llama-server pid ${SPID}; log ${LOG}"

ok=0
for i in $(seq 1 240); do
  if curl -s "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ok=1; break; fi
  sleep 2
done
if [ "${ok}" = 0 ]; then
  echo "server did not come up; tail:"
  tail -20 "${LOG}"
  exit 1
fi
echo "server healthy after ~$((i*2))s"

# /health answers while the weights are still loading; wait for a real
# completion (llama-server 503s those with "Loading model" until then)
echo "--- waiting for the model to finish loading ---"
for i in $(seq 1 120); do
  curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2
  }' 2>/dev/null | grep -q '"choices"' && break
  sleep 5
done
if ! curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d '{
    "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2
  }' 2>/dev/null | grep -q '"choices"'; then
  echo "model never finished loading; tail:"
  tail -20 "${LOG}"
  exit 1
fi
echo "model loaded after ~$((i*5))s"

echo "--- chat completion ---"
curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
  "max_tokens": 96, "temperature": 0.0
}' | python3 -c "
import json, sys
r = json.load(sys.stdin)
if 'error' in r: print('ERROR:', r['error']); raise SystemExit(1)
m = r['choices'][0]['message']
print('content:', (m.get('content') or '')[:400])
if m.get('reasoning_content'): print('reasoning:', m['reasoning_content'][:200])
print('tokens:', r['usage'])
"
echo "--- timing (128 max tokens, greedy) ---"
curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Count from one to thirty with no other text."}],
  "max_tokens": 128, "temperature": 0.0
}' | python3 -c "
import json, sys
r = json.load(sys.stdin)
u = r.get('usage', {})
print('completion tokens:', u.get('completion_tokens'), 'total time:', r.get('timelines', r.get('total_time')))
print((r['choices'][0]['message'].get('content') or '')[:200])
"
echo "--- server metrics ---"
curl -s "http://127.0.0.1:${PORT}/metrics" 2>/dev/null | grep -E "tokens_per_second|prompt_processed|tokens_processed" | head -5
echo "server left running on port ${PORT} (pid ${SPID}); stop with: kill ${SPID}"
