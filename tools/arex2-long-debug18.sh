#!/bin/sh
# arex2-long-debug18.sh — AR4 blocker, round 18: validate the workarounds on the SERVER. Round 17's
# RADV_DEBUG=hang report pinned the hang on a gemm_f16 cooperative-matrix dispatch (grid 4x216/4x112,
# M=6912 N=2048 K=5120, SPLIT=1) inside the FFN prods, waves stuck memory-busy (SPI_BUSY/GL1CC_BUSY)
# — the kernel is provably bounded, addresses verified in range, hundreds of identical dispatches pass:
# a driver/hardware-level deadlock under sustained WMMA load, not an engine logic bug. Two candidate
# workarounds, both proven in-process (rounds 14/16): narrower chunks (1024) and periodic partial sync
# (the new MAD_SYNC_K=512 knob). The round-6 C-1024 server crash (single observation) must be
# re-checked at the real AR4 config, so: fresh server per probe, --ctx 262144 (q8 auto), the FULL
# 19483-token long.txt prompt, max_tokens 1.
#   S0     control: default 2048 chunks (expect the crash)
#   S1..S3 --prefill-chunk 1024, three repeats
#   S4..S5 default 2048 + MAD_SYNC_K=512, two repeats
# Results in bench/results/arex2-long-debug18-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
PORT=${PORT:-18092}
W=$REPO/bench/workloads
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug18-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/ladder18.txt
[ -x "$ENGINE" ] || { echo "missing $ENGINE"; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

srv_pid=""
SRVLOG=x

run_probe() { # $1 label, rest: server args (env via SRV_ENV)
    label=$1; shift
    kill ${srv_pid:-} 2>/dev/null; wait ${srv_pid:-} 2>/dev/null; sleep 3
    SRVLOG=$label
    env ${SRV_ENV:-} MAD_ENGINE_MODEL=$MODEL "$ENGINE" --host 127.0.0.1 --port "$PORT" --ctx 262144 "$@" \
        >"$OUT/server-$SRVLOG.log" 2>&1 &
    srv_pid=$!
    i=0
    while true; do
        kill -0 "$srv_pid" 2>/dev/null || { echo "$label: server exited before ready" | tee -a "$LOG"; return 1; }
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
            -d '{"model":"mad-engine","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("choices")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "$label: not ready" | tee -a "$LOG"; kill $srv_pid 2>/dev/null; return 1; fi
    done
    python3 - "$W/long.txt" "$OUT/payload-$label.json" <<'EOF'
import json, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
json.dump({"model": "mad-engine",
           "messages": [{"role": "user", "content": txt}],
           "max_tokens": 1, "temperature": 0, "cache_prompt": False},
          open(sys.argv[2], "w"))
EOF
    echo "=== $label: $* (env: ${SRV_ENV:-none}) ===" | tee -a "$LOG"
    code=$(curl -s -o "$OUT/resp-$label.json" -w "%{http_code}" \
        -H "Content-Type: application/json" \
        --data @"$OUT/payload-$label.json" \
        "http://127.0.0.1:$PORT/v1/chat/completions")
    verdict=ok
    [ "$code" = "200" ] || verdict=HTTP-$code
    grep -q "DEVICE_LOST\|DeviceLost\|engine thread is gone" "$OUT/server-$SRVLOG.log" && verdict=HANG
    echo "$label: http=$code verdict=$verdict" | tee -a "$LOG"
    kill $srv_pid 2>/dev/null; wait $srv_pid 2>/dev/null; sleep 2
}

run_probe S0-control
SRV_ENV=MAD_SYNC_K=512 run_probe S4-sync512-a
SRV_ENV=MAD_SYNC_K=512 run_probe S5-sync512-b
SRV_ARGS="" run_probe S1-chunk1024-a --prefill-chunk 1024
SRV_ARGS="" run_probe S2-chunk1024-b --prefill-chunk 1024
SRV_ARGS="" run_probe S3-chunk1024-c --prefill-chunk 1024

kill ${srv_pid:-} 2>/dev/null
echo "=== arex2-long-debug18 done: $OUT ==="