#!/bin/sh
# arex2-long-debug6.sh — AR4 blocker, round 6: the boundary and the chunk-size A/B. Round 5 made it
# deterministic: the full 19534-token prompt with max_tokens 1 (prefill only) died 4 of 4 on fresh
# servers, the 18881-token one passed 3 of 3 — the edge is between them. Two questions:
#   B. where exactly is the edge? Byte cuts of long.txt at 76288/76800/77312/77824/78336 (about
#      19011/19140/19268/19396/19522 prompt tokens after the chat template), max_tokens 1, one
#      fresh server each. A sharp edge at "chunk 10 wider than 512 padded tokens" (18881's last
#      chunk pads to 512, the full one's to 1152) would show up as a cut just past 18944 tokens;
#   C. does the chunk SIZE matter? The full prompt at --prefill-chunk 1024 (20 chunks, last one
#      tiny) and at 512 (39 chunks): if it survives, the trigger is the 2048-wide chunk at position
#      18432; if it dies the same, the trigger is the total span (padded end 19584) or the content.
# Results in bench/results/arex2-long-debug6-<stamp>/ladder6.txt. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
W=$REPO/bench/workloads
DD=/sys/class/drm/card1/device/devcoredump/data
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug6-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder6.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

srv_pid=""
SRVLOG=x

grab_dump() {
    sleep 2
    if [ -r "$DD" ]; then
        cat "$DD" >"$OUT/devcoredump-$1.bin" 2>/dev/null && echo "  dump copied" | tee -a "$LOG"
    fi
}

run_probe() { # $1 label, $2 src, rest: extra server args
    label=$1; src=$2; shift 2
    kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null; sleep 3
    SRVLOG=$label
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 131072 "$@" \
        >"$OUT/server-$SRVLOG.log" 2>&1 &
    srv_pid=$!
    i=0
    while true; do
        kill -0 "$srv_pid" 2>/dev/null || { echo "$SRVLOG: server exited before ready" | tee -a "$LOG"; return 1; }
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
            -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "$SRVLOG: not ready" | tee -a "$LOG"; kill $srv_pid 2>/dev/null; return 1; fi
    done
    python3 - "$src" "$OUT/payload-$label.json" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": 1, "temperature": 0, "cache_prompt": False},
          open(sys.argv[2], "w"))
EOF
    t0=$(date +%s)
    code=$(curl -s -o "$OUT/resp-$label.json" -w '%{http_code}' --max-time 600 \
        -H 'content-type: application/json' --data @"$OUT/payload-$label.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    rc=$?
    t1=$(date +%s)
    ptok=$(python3 -c "import json; print(json.load(open('$OUT/resp-$label.json')).get('usage',{}).get('prompt_tokens','?'))" 2>/dev/null || echo '?')
    echo "$label ($*): rc=$rc http=$code wall=$((t1 - t0))s prompt_tokens=$ptok" | tee -a "$LOG"
    [ $rc -eq 0 ] && [ "$code" = 200 ] || { echo "  CRASH" | tee -a "$LOG"; grab_dump "$label"; }
}

for kb in 76288 76800 77312 77824 78336; do
    head -c "$kb" "$W/long.txt" >"$OUT/long-$kb.txt"
    run_probe "B-$kb" "$OUT/long-$kb.txt"
done
run_probe C-1024 "$W/long.txt" --prefill-chunk 1024
run_probe C-512 "$W/long.txt" --prefill-chunk 512

kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null
echo "=== arex2-long-debug6 done: $OUT ==="