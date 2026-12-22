#!/bin/sh
# arex2-long-debug.sh — AR4 blocker: the q35d server path deterministically loses the GPU on the
# ~19.5K-token `long` workload (ring comp_1.0.1 timeout -> hard recovery -> VK_ERROR_DEVICE_LOST,
# engine thread gone), in BOTH the plain and the MTP config; copy (1336 tokens) is fine. This bisects
# the failure by prompt length and by KV format, inside one card cycle.
#
# Two ladders on fresh servers with PF_TRACE=1: the default (`--ctx 131072` picks KV q8 auto, the
# config that crashed) and an explicit `--kv f16` (the guard says F16 fits dense at any ctx). Each
# ladder posts byte-truncated copies of bench/workloads/long.txt (roughly 2K/4K/8K/16K/19.5K tokens)
# at max_tokens 32 and records the HTTP result, wall time and the PF_TRACE lines the request produced,
# under bench/results/arex2-long-debug-<stamp>/. The point is to see the last chunk line before the
# ring dies: which prefill chunk (pos/n), and whether f16 moves the boundary.
# Run inside a tools/card-cycle.sh cycle (the card is free when this starts).
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
CTX=${CTX:-131072}
LONG=$REPO/bench/workloads/long.txt
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug-$STAMP}
mkdir -p "$OUT" || exit 1

[ -x "$ENGINE" ] || { echo "missing $ENGINE; cargo build --release -p server"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }
[ -f "$LONG" ] || { echo "missing $LONG"; exit 1; }

STEPS="8192 16384 32768 65536 full"

run_ladder() { # $1 label, rest: extra server args
    label=$1; shift
    echo "=== $label: starting engine server ($*) ==="
    PF_TRACE=1 MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx "$CTX" "$@" \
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
    echo "=== $label: ready, running the ladder ==="
    trace0=$(grep -c '^pf_trace' "$OUT/server-$label.log" 2>/dev/null || echo 0)
    for kb in $STEPS; do
        kill -0 "$pid" 2>/dev/null || { echo "$label $kb: server gone, skipping the rest" | tee -a "$OUT/ladder.txt"; break; }
        if [ "$kb" = full ]; then
            src=$LONG
        else
            src=$OUT/long-$kb.txt; head -c "$kb" "$LONG" >"$src"
        fi
        python3 - "$src" "$OUT/payload-$label-$kb.json" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": 32, "temperature": 0, "cache_prompt": False},
          open(sys.argv[2], "w"))
EOF
        bytes=$(wc -c <"$src")
        t0=$(date +%s)
        code=$(curl -s -o "$OUT/resp-$label-$kb.json" -w '%{http_code}' --max-time 300 \
            -H 'content-type: application/json' --data @"$OUT/payload-$label-$kb.json" \
            "http://127.0.0.1:$PORT/v1/chat/completions")
        rc=$?
        t1=$(date +%s)
        trace1=$(grep -c '^pf_trace' "$OUT/server-$label.log" 2>/dev/null || echo 0)
        echo "$label $kb (${bytes} B): rc=$rc http=$code wall=$((t1 - t0))s pf_trace=+$((trace1 - trace0))" \
            | tee -a "$OUT/ladder.txt"
        trace0=$trace1
        if [ $rc -ne 0 ] || [ "$code" != 200 ]; then
            echo "--- $label $kb failed; last pf_trace lines ---" >>"$OUT/ladder.txt"
            grep '^pf_trace' "$OUT/server-$label.log" 2>/dev/null | tail -8 >>"$OUT/ladder.txt"
            echo "--- $label $kb failed; server log tail ---" >>"$OUT/ladder.txt"
            tail -30 "$OUT/server-$label.log" >>"$OUT/ladder.txt"
        fi
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 5
}

run_ladder q8auto
run_ladder f16 --kv f16
echo "=== arex2-long-debug done: $OUT ==="