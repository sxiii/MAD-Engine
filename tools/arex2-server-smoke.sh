#!/usr/bin/env bash
# AR2 server smoke (TODO AR2): the serving route on the dense AREX-2 file — boot, /health, a
# non-streaming chat completion and a streaming one, then exit. Runs inside tools/card-cycle.sh
# (the route is stopped for the duration), so port 18090 is free.
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${AREX2_GGUF:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}"
[ -f "$GGUF" ] || { echo "no model at $GGUF" >&2; exit 1; }
PORT="${SMOKE_PORT:-18090}"
BIN=target/release/mad-engine-server
[ -x "$BIN" ] || cargo build -p server --release

"$BIN" --model "$GGUF" --host 127.0.0.1 --port "$PORT" --ctx 32768 --kv q8 > /tmp/arex2-smoke.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT

# wait for the load (the 15 GB file + the card copy)
for i in $(seq 1 120); do
    sleep 2
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" || true)
    [ "$code" = 200 ] && break
    kill -0 $SRV 2>/dev/null || { echo "server died during boot"; tail -20 /tmp/arex2-smoke.log; exit 1; }
done
[ "${code:-000}" = 200 ] || { echo "no /health after 240 s"; tail -20 /tmp/arex2-smoke.log; exit 1; }
echo "== health ok"

body() {
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'content-type: application/json' \
        -d "{\"model\":\"arex2\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":24,\"stream\":$2,\"temperature\":0,\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}"
}

echo "== non-streaming"
R=$(body "Say hi in one word." false)
echo "$R" | head -c 400; echo
echo "$R" | grep -q '"content"' || { echo "no content in the reply"; exit 1; }

echo "== streaming"
S=$(body "Count 1 to 3." true)
echo "$S" | grep -q "data:" || { echo "no SSE chunks"; echo "$S" | head -c 300; exit 1; }
echo "SSE ok"

echo "SMOKE OK"