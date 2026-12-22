#!/bin/sh
# arex2-long-debug14.sh — AR4 blocker, round 14: the probability map. Round 13 proved verdicts flip
# on identical configs, so single runs cannot rank configs. This battery repeats each config enough
# to estimate a hang rate per axis and answers: does the rate actually track (a) layer count 31->32,
# (b) chunk width 2048 vs 1024 vs 512, (c) number of chunks (prompt >2048 vs single chunk-0), and
# (d) is chunk-0-only (pos 0, one chunk, 32 layers) ever a hang at all?
#   Y1..Y5  32 layers, 2 chunks (2112 tok), 2048-wide  — the smallest known-hanging shape
#   Y6..Y8  32 layers, full 19483-tok prompt, 2048-wide — the high-rate shape
#   Y9..Y11 32 layers, full prompt, 1024-wide           — does narrow really pass?
#   Y12..Y13 32 layers, full prompt, 512-wide          — C-512 server control passed once
#   Y14..Y16 32 layers, prompt exactly 2048 (one chunk, pos-0 only) — baseline flakiness of chunk 0
#   Y17..Y19 31 layers, 2 chunks (2112 tok), 2048-wide — layer-count control
# All: PF_CTX=131072 KV_Q8=1 (q8 cache like the server). Results in
# bench/results/arex2-long-debug14-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug14-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery14.txt
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

run_repro() { # $1 label, rest: env assignments for the test process
    label=$1; shift
    echo "=== $label: $* ===" | tee -a "$LOG"
    env MAD_ENGINE_AREX2=$MODEL KV_Q8=1 "$@" timeout 300 cargo test -p engine --release \
        --test arex2_long_repro -- --ignored --nocapture --test-threads=1 \
        >"$OUT/test-$label.log" 2>&1
    rc=$?
    verdict=ok
    grep -q "DEVICE_LOST\|DeviceLost" "$OUT/test-$label.log" && verdict=HANG
    grep -q "OutOfBudget" "$OUT/test-$label.log" && verdict=OOM
    last=$(grep "^chunk" "$OUT/test-$label.log" | tail -1)
    echo "$label: rc=$rc verdict=$verdict | $last" | tee -a "$LOG"
}

B=PF_CTX=131072
run_repro Y1-l32c2k-a  $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro Y2-l32c2k-b  $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro Y3-l32c2k-c  $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro Y4-l32c2k-d  $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro Y5-l32c2k-e  $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro Y6-l32full-a $B PF_CHUNK=2048 PF_LAYERS=32
run_repro Y7-l32full-b $B PF_CHUNK=2048 PF_LAYERS=32
run_repro Y8-l32full-c $B PF_CHUNK=2048 PF_LAYERS=32
run_repro Y9-l32k1024-a $B PF_CHUNK=1024 PF_LAYERS=32
run_repro Y10-l32k1024-b $B PF_CHUNK=1024 PF_LAYERS=32
run_repro Y11-l32k1024-c $B PF_CHUNK=1024 PF_LAYERS=32
run_repro Y12-l32k512-a $B PF_CHUNK=512 PF_LAYERS=32
run_repro Y13-l32k512-b $B PF_CHUNK=512 PF_LAYERS=32
run_repro Y14-l32one-a $B PF_CHUNK=2048 PF_PROMPT=2048 PF_LAYERS=32
run_repro Y15-l32one-b $B PF_CHUNK=2048 PF_PROMPT=2048 PF_LAYERS=32
run_repro Y16-l32one-c $B PF_CHUNK=2048 PF_PROMPT=2048 PF_LAYERS=32
run_repro Y17-l31c2k-a $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=31
run_repro Y18-l31c2k-b $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=31
run_repro Y19-l31c2k-c $B PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=31

echo "=== arex2-long-debug14 done: $OUT ==="