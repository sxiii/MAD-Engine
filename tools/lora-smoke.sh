#!/bin/sh
# lora-smoke.sh — the GPU gates of the rank-32 / q/k/v LoRA work (93ba414), one card cycle:
#   S1  the lora kernel tests (dense rank 2 + rank 32, expert slots) against the f32 oracle
#   S2  the load probe on the converted PEFT adapter (r=32, q/k/v/o) — every tensor's lookup
#       resolves through engine::lora::dense/experts the way the weight structs call them
#   S3  the load probe on the old Cyber adapter (r=2, attn_output/ssm_out/ffn_down*) — the
#       pre-existing adapter must keep loading after the target expansion
#   S4  a live server run with --lora on the real UD-IQ4_XS model: boot, /health, a chat
#       completion, a streaming one — the end-to-end proof the adapter applies
# Run inside tools/card-cycle.sh (the route is stopped for the duration, port 18090 is free).
set -u
set -o pipefail
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
LORA_NEW=$HOME/ai-models/qwen4/lora/Qwen4-35B-A3B-pi-adapted.gguf
LORA_OLD=$HOME/ai-models/qwen4/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf
PORT=${PORT:-18090}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/lora-smoke-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/smoke.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE" | tee -a "$LOG"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL" | tee -a "$LOG"; exit 1; }
[ -f "$LORA_NEW" ] || { echo "missing adapter $LORA_NEW" | tee -a "$LOG"; exit 1; }

rc=0

echo "== S1 lora kernel tests" | tee -a "$LOG"
if cargo test --offline -p engine --release --test lora -- --ignored --nocapture 2>&1 | tee -a "$LOG"; then
    echo "S1 ok" | tee -a "$LOG"
else
    echo "S1 FAILED" | tee -a "$LOG"; rc=1
fi

echo "== S2 load probe: pi-adapted (r=32, q/k/v/o)" | tee -a "$LOG"
if MAD_ENGINE_LORA="$LORA_NEW" cargo test --offline -p engine --release \
    --test lora_load_probe -- --ignored --exact adapter_loads_and_lookups --nocapture 2>&1 | tee -a "$LOG"; then
    echo "S2 ok" | tee -a "$LOG"
else
    echo "S2 FAILED" | tee -a "$LOG"; rc=1
fi

echo "== S3 load probe: Cyber (r=2, legacy targets)" | tee -a "$LOG"
if [ -f "$LORA_OLD" ] &&
    MAD_ENGINE_LORA="$LORA_OLD" cargo test --offline -p engine --release \
        --test lora_load_probe -- --ignored --exact adapter_loads_and_lookups --nocapture 2>&1 |
        tee -a "$LOG"; then
    echo "S3 ok" | tee -a "$LOG"
else
    echo "S3 FAILED" | tee -a "$LOG"; rc=1
fi

echo "== S4 live server with --lora" | tee -a "$LOG"
# the serving drafter config (--spec 2 --margins 0.5,1): the 2026-12-22 acceptance sweep put
# it 10 % ahead of the automatic default on tool-call decode
MAD_ENGINE_MODEL="$MODEL" "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 32768 --kv q8 --spec 2 \
    --margins 0.5,1 --lora "$LORA_NEW" >"$OUT/server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true; wait $SRV 2>/dev/null || true' EXIT
i=0
while true; do
    kill -0 "$SRV" 2>/dev/null || {
        echo "S4: server exited before ready" | tee -a "$LOG"
        tail -20 "$OUT/server.log" | tee -a "$LOG"
        rc=1
        break
    }
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null)
    [ "$code" = 200 ] && break
    sleep 3
    i=$((i + 1))
    [ $i -gt 150 ] && {
        echo "S4: not ready after 450 s" | tee -a "$LOG"
        kill $SRV 2>/dev/null
        rc=1
        break
    }
done
if [ "${code:-000}" = 200 ]; then
    R=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'content-type: application/json' \
        -d '{"model":"mad-engine","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16,"temperature":0}')
    echo "$R" | head -c 300 | tee -a "$LOG"
    echo | tee -a "$LOG"
    echo "$R" | grep -q '"content"' || {
        echo "S4: no content in the reply" | tee -a "$LOG"
        rc=1
    }
    S=$(curl -s -N -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'content-type: application/json' \
        -d '{"model":"mad-engine","messages":[{"role":"user","content":"Count 1 to 3."}],"max_tokens":24,"temperature":0,"stream":true}')
    echo "$S" | grep -q "data:" || {
        echo "S4: no SSE chunks" | tee -a "$LOG"
        rc=1
    }
    [ $rc = 0 ] && echo "S4 ok" | tee -a "$LOG"
fi
kill $SRV 2>/dev/null || true
wait $SRV 2>/dev/null || true

echo | tee -a "$LOG"
echo "== lora-smoke done rc=$rc, log $OUT/smoke.txt" | tee -a "$LOG"
exit $rc