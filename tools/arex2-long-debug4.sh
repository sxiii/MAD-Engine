#!/bin/sh
# arex2-long-debug4.sh — AR4 blocker, round 4: the boundary experiment. Rounds 1-3 put the hang's
# edge between 18372 (9 prefill chunks of 2048, 15/15 fine) and 18881 prompt tokens (10 chunks,
# 5 of 6 dead, one escape). Two candidate triggers remain and this round separates them:
#   H1. 18372-token prompt (9 chunks, always survives prefill) generating 600 tokens — decode walks
#       past position 18432. A crash here means the trigger is the DECODE POSITION, not the chunk
#       count (the dense attention / GDN step at pos >= ~18.4K).
#   H2. 18881-token prompt (10 chunks) with max_tokens 1 — prefill alone, no decode to speak of.
#       A crash here means the trigger is the 10th PREFILL CHUNK itself.
#   H3. 16460-token prompt (9 chunks, the smallest long one) generating 2100 tokens — decode walks
#       to ~18560, a second sample of H1 from a different start.
# Each probe on its own fresh server (round 3 showed even request #1 can die, so a clean per-probe
# server is the only honest read). Results in bench/results/arex2-long-debug4-<stamp>/ladder4.txt.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
W=$REPO/bench/workloads
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug4-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder4.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

SRVLOG=x
srv_pid=""
start_server() {
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 131072 \
        >"$OUT/server-$1.log" 2>&1 &
    srv_pid=$!
    SRVLOG=$1
    i=0
    while true; do
        kill -0 "$srv_pid" 2>/dev/null || { echo "server($SRVLOG) exited before ready" | tee -a "$LOG"; tail -20 "$OUT/server-$SRVLOG.log" >>"$LOG"; return 1; }
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
            -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "server($SRVLOG) not ready" | tee -a "$LOG"; tail -20 "$OUT/server-$SRVLOG.log" >>"$LOG"; kill $srv_pid 2>/dev/null; return 1; fi
    done
    return 0
}

probe() { # $1 label, $2 src file, $3 max_tokens
    label=$1; src=$2; mt=$3
    python3 - "$src" "$OUT/payload-$label.json" "$mt" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": int(sys.argv[3]),
           "temperature": 0, "cache_prompt": False},
          open(sys.argv[2], "w"))
EOF
    t0=$(date +%s)
    code=$(curl -s -o "$OUT/resp-$label.json" -w '%{http_code}' --max-time 600 \
        -H 'content-type: application/json' --data @"$OUT/payload-$label.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    rc=$?
    t1=$(date +%s)
    ptok=$(python3 -c "import json; print(json.load(open('$OUT/resp-$label.json')).get('usage',{}).get('prompt_tokens','?'))" 2>/dev/null || echo '?')
    ctok=$(python3 -c "import json; print(json.load(open('$OUT/resp-$label.json')).get('usage',{}).get('completion_tokens','?'))" 2>/dev/null || echo '?')
    echo "$label: rc=$rc http=$code wall=$((t1 - t0))s prompt_tokens=$ptok completion_tokens=$ctok" | tee -a "$LOG"
    [ $rc -eq 0 ] && [ "$code" = 200 ]
}

run_probe() { # $1 label, $2 src, $3 max_tokens
    kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null 2>/dev/null; sleep 3
    if start_server "$1"; then probe "$1" "$2" "$3"; fi
    kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null 2>/dev/null; sleep 3
}

head -c 73728 "$W/long.txt" >"$OUT/long-73728.txt"   # 18372 tokens, 9 chunks
head -c 75776 "$W/long.txt" >"$OUT/long-75776.txt"   # 18881 tokens, 10 chunks
head -c 65536 "$W/long.txt" >"$OUT/long-65536.txt"   # 16460 tokens, 9 chunks

run_probe H1-decode-past-18432 "$OUT/long-73728.txt" 600
run_probe H2-prefill-10-chunks "$OUT/long-75776.txt" 1
run_probe H3-decode-past-18432-b "$OUT/long-65536.txt" 2100

echo "=== arex2-long-debug4 done: $OUT ==="