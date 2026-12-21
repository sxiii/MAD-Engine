#!/bin/sh
# arex2-bench.sh — AR4 (TODO AR4): the PROTOCOL.md-shaped sweep of the AREX-2 (qwen35 dense 27B)
# engine server, against the 2026-12-21 llama.cpp baseline (tools/arex2-baseline.sh,
# bench/results/card-cycle-20261221-074102/): plain 21.7-22.4 tok/s, teacher MTP 19.7-25.2 tok/s.
# The claim under measurement: ~30 tok/s plain and ~75-105 tok/s at depth-2 MTP in-engine.
# Two configurations in one card cycle, each on a fresh server: plain (--spec off) and the teacher
# sidecar (--spec 2 --mtp-sidecar). Per configuration: bench-endpoint copy/long/reason, seeds 1-5,
# 512 tokens, the protocol's sampling (temp 1.0, top_p 0.95, top_k 20), cold prompts
# (cache_prompt false), the novel.txt warm-up. Results land under bench/results/arex2-bench-<stamp>/.
# Run inside a tools/card-cycle.sh cycle (the card is free when this starts).
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
BENCH=$REPO/target/release/bench-endpoint
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
DRAFT=$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf
PORT=${PORT:-18092}
CTX=${CTX:-131072}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-bench-$STAMP}
mkdir -p "$OUT" || exit 1

[ -x "$ENGINE" ] || { echo "missing $ENGINE; cargo build --release -p server"; exit 1; }
[ -x "$BENCH" ] || { echo "missing $BENCH; cargo build --release -p benchrun --bin bench-endpoint"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

# PROTOCOL.md rule 2/6: record the clock level and the environment block with the results.
cat /sys/class/drm/card1/device/power_dpm_force_performance_level >"$OUT/clocks.txt" 2>&1 || true
cat /sys/class/drm/card1/device/mem_info_vram_used >"$OUT/vram-before.txt" 2>&1 || true
if [ -x target/release/bench-env ]; then target/release/bench-env >"$OUT/env.txt" 2>&1 || true; fi
git rev-parse HEAD >"$OUT/commit.txt" 2>&1 || true

run_sweep() { # $1 label, rest: extra server args
    label=$1; shift
    echo "=== $label: starting engine server ($*) ==="
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx "$CTX" "$@" \
        >"$OUT/server-$label.log" 2>&1 &
    pid=$!
    i=0
    while true; do
        kill -0 "$pid" 2>/dev/null || { echo "$label: server exited before ready"; tail -20 "$OUT/server-$label.log"; return 1; }
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
            -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "$label: server failed to become ready"; tail -20 "$OUT/server-$label.log"; kill "$pid" 2>/dev/null; return 1; fi
    done
    echo "=== $label: ready, running the sweep ==="
    "$BENCH" --url "http://127.0.0.1:$PORT" --model mad-engine \
        --prompts copy,long,reason --seeds 5 --n 512 --out "$OUT/$label.jsonl" \
        || echo "$label: bench-endpoint failed (rc $?)"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 5
}

run_sweep plain
run_sweep mtp --spec 2 --mtp-sidecar "$DRAFT"
cat /sys/class/drm/card1/device/mem_info_vram_used >"$OUT/vram-after.txt" 2>&1 || true
echo "=== arex2-bench done: $OUT ==="