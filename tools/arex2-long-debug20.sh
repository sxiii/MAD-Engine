#!/bin/sh
# AR4 step 2 (handoff #3): server-level validation of the PF_FLUSH_K fix. One card cycle.
#   S1: fresh AREX-2 server, ctx 131072, long.txt (19483 tokens) 4x back-to-back
#   S2: ladder 16926 -> 18881 tokens (the round-18 failing shape region)
# Every probe: max_tokens 1, temperature 0, cache_prompt off, hard timeout 600 s.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf
PORT=18092
W=$REPO/bench/workloads
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$REPO/bench/results/arex2-long-fix1-$STAMP
mkdir -p "$OUT" || exit 1
LOG=$OUT/probes.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }

killall mad-engine-server 2>/dev/null; sleep 3
MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 131072 \
    >"$OUT/server.log" 2>&1 &
srv=$!
i=0
while true; do
    kill -0 $srv 2>/dev/null || { echo "server exited before ready" | tee -a "$LOG"; tail -5 "$OUT/server.log"; exit 1; }
    curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
        -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
    sleep 3; i=$((i+1))
    [ $i -gt 150 ] && { echo "not ready in 450 s" | tee -a "$LOG"; kill $srv; exit 1; }
done
echo "server ready after ~$((i*3)) s" | tee -a "$LOG"

probe() { # $1 label, $2 payload file
    code=$(timeout 600 curl -s -o "$OUT/resp-$1.json" -w "%{http_code}" \
        -H "Content-Type: application/json" --data @"$2" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    ok=$(python3 -c "import json; d=json.load(open('$OUT/resp-$1.json')); assert d.get('choices'); print('ok')" 2>/dev/null || echo BAD)
    echo "$1: http=$code $ok" | tee -a "$LOG"
}

python3 - "$W/long.txt" "$OUT" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
out = sys.argv[2]
for i in range(1, 5):
    json.dump({"model": "mad-engine",
               "messages": [{"role": "user", "content": txt}],
               "max_tokens": 1, "temperature": 0, "cache_prompt": False},
              open(f"{out}/payload-long{i}.json", "w"))
# ladder: prefixes of long.txt sized to ~16926 and ~18881 tokens (byte approximations)
n = len(txt)
for i, frac in [(1, 0.87), (2, 0.97)]:
    json.dump({"model": "mad-engine",
               "messages": [{"role": "user", "content": txt[:int(n * frac)]}],
               "max_tokens": 1, "temperature": 0, "cache_prompt": False},
              open(f"{out}/payload-ladder{i}.json", "w"))
EOF

for i in 1 2 3 4; do probe "long$i" "$OUT/payload-long$i.json"; done
probe "ladder1" "$OUT/payload-ladder1.json"
probe "ladder2" "$OUT/payload-ladder2.json"

kill $srv 2>/dev/null; wait $srv 2>/dev/null
grep -c ": http=200 ok" "$LOG" | xargs -I{} echo "{} of 6 probes ok"