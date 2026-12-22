#!/bin/sh
# arex2-long-debug2.sh — AR4 blocker, round 2. Round 1 (arex2-long-debug.sh) showed the q35d GPU
# hang is NOT the KV format (q8 auto and f16 both die on the full `long` prompt) and put the
# boundary between 16460 prompt tokens (64 KiB, fine) and ~19505 (78 KiB, dead); with PF_MAX=2048
# that spans "9 chunks, last partial" (works) vs "10 chunks" (dies). PF_TRACE prints nothing on the
# q35d path, so this round bisects by prompt length on the server and adds two controls:
#   A. the FULL prompt on a completely fresh server (rules out accumulated live-sequence state —
#      in both prior runs the long prompt arrived after earlier requests);
#   B. the FULL prompt at --ctx 32768 (the dense-chunk scratch span and the untiered cache size are
#      ctx-dependent; if the hang is ctx-scratch shaped it moves here).
# Then an ascending ladder 17K-19K tokens to pin the token boundary, and a fresh-server retry of
# the first failing step (deterministic-per-prompt vs cumulative). Results in
# bench/results/arex2-long-debug2-<stamp>/ladder2.txt. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
LONG=$REPO/bench/workloads/long.txt
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug2-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder2.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

srv_pid=""
start_server() { # $1 ctx, rest: extra args
    ctx=$1; shift
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null; sleep 3
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx "$ctx" "$@" \
        >"$OUT/server-$SRVLOG.log" 2>&1 &
    srv_pid=$!
    i=0
    while true; do
        kill -0 "$srv_pid" 2>/dev/null || { echo "server(ctx=$ctx $*) exited before ready" | tee -a "$LOG"; tail -20 "$OUT/server-$SRVLOG.log" >>"$LOG"; return 1; }
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
            -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "server(ctx=$ctx $*) not ready" | tee -a "$LOG"; tail -20 "$OUT/server-$SRVLOG.log" >>"$LOG"; kill $srv_pid 2>/dev/null; return 1; fi
    done
    return 0
}

probe() { # $1 label, $2 src file
    label=$1; src=$2
    python3 - "$src" "$OUT/payload-$label.json" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": 32, "temperature": 0, "cache_prompt": False},
          open(sys.argv[2], "w"))
EOF
    t0=$(date +%s)
    code=$(curl -s -o "$OUT/resp-$label.json" -w '%{http_code}' --max-time 300 \
        -H 'content-type: application/json' --data @"$OUT/payload-$label.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    rc=$?
    t1=$(date +%s)
    ptok=$(python3 -c "import json; print(json.load(open('$OUT/resp-$label.json')).get('usage',{}).get('prompt_tokens','?'))" 2>/dev/null || echo '?')
    echo "$label: rc=$rc http=$code wall=$((t1 - t0))s prompt_tokens=$ptok" | tee -a "$LOG"
    if [ $rc -ne 0 ] || [ "$code" != 200 ]; then
        echo "--- $label FAILED, server log tail ---" >>"$LOG"
        tail -12 "$OUT/server-$SRVLOG.log" >>"$LOG"
        return 1
    fi
    return 0
}

# A: full prompt on a fresh server
SRVLOG=A-full-fresh
start_server 131072 && probe A-full-fresh "$LONG"
fullA=$?

# B: full prompt at ctx 32768 on a fresh server
SRVLOG=B-full-ctx32k
start_server 32768 && probe B-full-ctx32k "$LONG"
fullB=$?

# C: ascending ladder at the default ctx, one server for all steps (cumulative view)
SRVLOG=C-ladder
first_fail=""
if start_server 131072; then
    for kb in 67584 69632 71680 73728 75776; do
        head -c "$kb" "$LONG" >"$OUT/long-$kb.txt"
        if ! probe "C-$kb" "$OUT/long-$kb.txt"; then first_fail=$kb; break; fi
    done
    if [ -z "$first_fail" ]; then probe C-full "$LONG"; fi
fi

# D: fresh-server retry of the first failing step (deterministic vs cumulative)
if [ -n "$first_fail" ]; then
    SRVLOG=D-retry
    if start_server 131072; then probe "D-retry-$first_fail" "$OUT/long-$first_fail.txt"; fi
elif [ $fullA -ne 0 ] || [ $fullB -ne 0 ]; then
    # the ladder passed but a control failed: retry the full prompt fresh at the default ctx
    SRVLOG=D-retry
    if start_server 131072; then probe "D-retry-full" "$LONG"; fi
fi

kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null
echo "=== arex2-long-debug2 done: $OUT (fullA=$fullA fullB=$fullB first_fail=${first_fail:-none}) ==="