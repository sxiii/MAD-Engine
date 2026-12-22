#!/bin/sh
# arex2-long-debug3.sh — AR4 blocker, round 3. Round 2 (arex2-long-debug2.sh) killed the prompt-length
# theory: the FULL `long` prompt (19534 tokens) succeeds on a fresh server at both ctx 131072 and
# 32768, and the 18881-token prompt that died mid-ladder also succeeds alone on a fresh server. The
# hang needs CUMULATIVE state: it fired on ladder request #6 in round 2 and on bench request #8 in
# cycle 2 (hi + novel warm-up + 5 copy seeds + long), never on requests #1-2. This round separates
# "repetition" from "pattern" from "count":
#   E. the full prompt four times back-to-back on one fresh server (pure repetition; if the hang is
#      request-count or GPU-busy-time shaped it fires here regardless of prompt variety);
#   F. the cycle-2 shape without the warm-up: five 1336-token copy prompts, then the full prompt
#      (does a medium-prompt history trigger it?);
#   G. round 2's ladder minus one request: 16926, 17380, 17849, then 18881 (if dropping one request
#      moves the crash, the trigger is a count/threshold, not the 18881 prompt after a specific set).
# Results in bench/results/arex2-long-debug3-<stamp>/ladder3.txt. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
W=$REPO/bench/workloads
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug3-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder3.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

srv_pid=""
start_server() {
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null; sleep 3
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 131072 \
        >"$OUT/server-$SRVLOG.log" 2>&1 &
    srv_pid=$!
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
    label=$1; src=$2; mt=${3:-32}
    python3 - "$src" "$OUT/payload-$label.json" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": int(sys.argv[3]) if len(sys.argv) > 3 else 32,
           "temperature": 0, "cache_prompt": False},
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
    [ $rc -eq 0 ] && [ "$code" = 200 ]
}

# E: the full prompt four times on one fresh server
SRVLOG=E-repeats
for i in 1 2 3 4; do
    start_server 2>/dev/null && break
done
if [ -n "$srv_pid" ] && kill -0 "$srv_pid" 2>/dev/null; then
    probe E-full-1 "$W/long.txt" || { echo "E stopped early" | tee -a "$LOG"; }
    probe E-full-2 "$W/long.txt" || true
    probe E-full-3 "$W/long.txt" || true
    probe E-full-4 "$W/long.txt" || true
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null; sleep 3
fi

# F: the cycle-2 shape: five copy prompts, then the full one
head -c 75776 "$W/long.txt" >"$OUT/long-75776.txt" 2>/dev/null || cp "$W/long.txt" "$OUT/long-75776.txt"
SRVLOG=F-copy-history
if start_server; then
    for i in 1 2 3 4 5; do probe "F-copy-$i" "$W/copy.txt" || true; done
    probe F-full "$W/long.txt" || true
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null; sleep 3
fi

# G: round 2's ladder minus the 18372 request
SRVLOG=G-minus-one
if start_server; then
    for kb in 67584 69632 71680; do
        head -c "$kb" "$W/long.txt" >"$OUT/long-$kb.txt"
        probe "G-$kb" "$OUT/long-$kb.txt" || true
    done
    probe G-75776 "$OUT/long-75776.txt" || true
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null
fi

echo "=== arex2-long-debug3 done: $OUT ==="