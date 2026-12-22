#!/bin/sh
# arex2-long-debug15.sh — AR4 blocker, round 15: the driver-side net. Round 14 maps the hang RATE;
# this round asks the driver and the recorder's own diagnosis paths. Config throughout: the smallest
# known-hanging shape — PF_CTX=131072 KV_Q8=1, chunk 2048, prompt 2112 (two chunks, the hang always
# lands in chunk 1), 32 layers.
#   Z0     RADV_DEBUG=help once (stderr only; captures this build's real option list)
#   Z1/Z2  MAD_KTRACE=1: on a hang the fault report dumps radv's vendor info (the offending shader
#          name) and the last 64 traced dispatches
#   Z3/Z4  MAD_KTRACE=1 MAD_SYNC=1: one dispatch in flight at a time — if the hang survives it, the
#          last traced dispatch IS the culprit; if it passes, the race is in queue overlap
#   Z5..Z7 RADV_DEBUG=llvm: compile with LLVM instead of ACO — a pass here points at ACO codegen
#          (a miscompiled barrier/schedule deadlocks only under some scheduling)
# Results in bench/results/arex2-long-debug15-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug15-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery15.txt
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

run_repro() { # $1 label, rest: env assignments for the test process
    label=$1; shift
    echo "=== $label: $* ===" | tee -a "$LOG"
    env MAD_ENGINE_AREX2=$MODEL KV_Q8=1 PF_CTX=131072 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 \
        "$@" timeout "${TO:-300}" cargo test -p engine --release \
        --test arex2_long_repro -- --ignored --nocapture --test-threads=1 \
        >"$OUT/test-$label.log" 2>&1
    rc=$?
    verdict=ok
    grep -q "DEVICE_LOST\|DeviceLost" "$OUT/test-$label.log" && verdict=HANG
    grep -q "OutOfBudget" "$OUT/test-$label.log" && verdict=OOM
    last=$(grep "^chunk" "$OUT/test-$label.log" | tail -1)
    echo "$label: rc=$rc verdict=$verdict | $last" | tee -a "$LOG"
}

# the option list itself (device opens, options print to stderr, then it exits fast)
env MAD_ENGINE_AREX2=$MODEL RADV_DEBUG=help timeout 60 cargo test -p engine --release \
    --test arex2_long_repro -- --ignored --nocapture >"$OUT/test-Z0-radv-help.log" 2>&1
echo "Z0 radv help captured: $(grep -c . "$OUT/test-Z0-radv-help.log") lines" | tee -a "$LOG"

run_repro Z1-ktrace-a MAD_KTRACE=1
run_repro Z2-ktrace-b MAD_KTRACE=1
run_repro Z3-sync-a MAD_KTRACE=1 MAD_SYNC=1
run_repro Z4-sync-b MAD_KTRACE=1 MAD_SYNC=1
TO=900 run_repro Z5-llvm-a RADV_DEBUG=llvm
TO=900 run_repro Z6-llvm-b RADV_DEBUG=llvm
TO=900 run_repro Z7-llvm-c RADV_DEBUG=llvm

echo "=== arex2-long-debug15 done: $OUT ==="