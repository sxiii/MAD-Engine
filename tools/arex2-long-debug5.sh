#!/bin/sh
# arex2-long-debug5.sh — AR4 blocker, round 5: the rate matrix. Rounds 2-4 showed the hang needs a
# prompt over ~18432 tokens (9 chunks of 2048) and is then PROBABILISTIC: the full 19534-token
# prompt died 3 of 4 times (debug1 q8 + f16, debug3 E), the 18881-token one 2 of 4 (debug2 C,
# debug3 G), while one-off probes on fresh servers (debug2 A/B/D, debug4 H1/H2/H3) all passed. A
# single probe cannot rule a trigger in or out at ~50% — this round repeats each shape on its own
# fresh server and counts:
#   P1. the full prompt (19534 tokens, 10 chunks) with max_tokens 1, four attempts — prefill only;
#   P2. the 18881-token prompt (10 chunks) with max_tokens 1, three attempts — the lower edge;
#   P3. the full prompt with max_tokens 64, two attempts — prefill + a little decode.
# If P1/P2 never crash but P3 does, the trigger needs decode after the long prefill; if P1 crashes,
# the 10th prefill chunk alone is enough. After every crash the script tries to copy the kernel's
# devcoredump (/sys/class/drm/card1/device/devcoredump/data) into the results — it is root-only for
# this user, so a failed copy is logged and the file is left in place for a sudo capture; with any
# crash and no dump copied, the script sleeps 300 s at the end so the dump survives the restore.
# Results in bench/results/arex2-long-debug5-<stamp>/ladder5.txt. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
W=$REPO/bench/workloads
DD=/sys/class/drm/card1/device/devcoredump/data
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug5-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder5.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

srv_pid=""
SRVLOG=x
crashes=0
dump_copied=0

grab_dump() { # $1 label
    if [ -r "$DD" ]; then
        if cat "$DD" >"$OUT/devcoredump-$1.bin" 2>/dev/null; then
            echo "  devcoredump copied to devcoredump-$1.bin" | tee -a "$LOG"
            dump_copied=1
        else
            echo "  devcoredump exists but unreadable (root-only?); left in place" | tee -a "$LOG"
        fi
    elif [ -e "$DD" ]; then
        echo "  devcoredump exists, stat refused" | tee -a "$LOG"
    else
        echo "  no devcoredump file" | tee -a "$LOG"
    fi
}

probe() { # $1 label, $2 src, $3 max_tokens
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
    echo "$label: rc=$rc http=$code wall=$((t1 - t0))s" | tee -a "$LOG"
    if [ $rc -ne 0 ] || [ "$code" != 200 ]; then
        crashes=$((crashes + 1))
        echo "$label: CRASH" | tee -a "$LOG"
        tail -6 "$OUT/server-$SRVLOG.log" >>"$LOG"
        grab_dump "$label"
        return 1
    fi
    return 0
}

run_probe() { # $1 label, $2 src, $3 max_tokens
    kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null; sleep 3
    SRVLOG=$1
    MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 131072 \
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
    probe "$1" "$2" "$3"
}

head -c 75776 "$W/long.txt" >"$OUT/long-75776.txt"

for i in 1 2 3 4; do run_probe "P1-full-mt1-$i" "$W/long.txt" 1 || true; done
for i in 1 2 3; do run_probe "P2-18881-mt1-$i" "$OUT/long-75776.txt" 1 || true; done
for i in 1 2; do run_probe "P3-full-mt64-$i" "$W/long.txt" 64 || true; done

kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null
echo "=== crashes=$crashes dump_copied=$dump_copied ===" | tee -a "$LOG"
if [ "$crashes" -gt 0 ] && [ "$dump_copied" = 0 ]; then
    echo "holding 300 s so the devcoredump survives for a sudo capture..." | tee -a "$LOG"
    sleep 300
fi
echo "=== arex2-long-debug5 done: $OUT ==="