#!/bin/sh
# arex2-long-debug10.sh — AR4 blocker, round 10: the 28-35 cut pinpoint. Round 9's battery: chunk 1
# (pos 2048) of a 2048-chunk prefill hangs the GPU deterministically in-process (even on a 2112-
# token prompt — position-dependent, not cumulative), PF_LAYERS=17 (layers 0..16, attention 3/7/11/
# 15 included) passes all ten chunks, PF_LAYERS=63 hangs. Attention layers are il % 4 == 3, so the
# next one past the 17-layer cut is 19. This battery walks the cut up through it on the fast 2112-
# token prompt (two chunks, the hang on chunk 1):
#   S18..S21  PF_LAYERS = 18/19/20/21 — GDN 17, GDN 18, attention 19, GDN 20;
#   S24/S28   PF_LAYERS = 24/28 — attention 23, 27 included;
#   S36/S48   PF_LAYERS = 36/48 — the pattern's middle;
#   S64       PF_LAYERS = 64 — the whole trunk (the round-8 control).
# Whichever cut first hangs indicts the layer it adds; the GDN-vs-attention split tells us whether
# the bug is the attention path at pos >= 2048 (expected: 19 hangs, 18 does not) or a GDN layer.
# Results in bench/results/arex2-long-debug10-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug10-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery9.txt
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

run_repro() { # $1 label, rest: env assignments for the test process
    label=$1; shift
    echo "=== $label: $* ===" | tee -a "$LOG"
    env MAD_ENGINE_AREX2=$MODEL "$@" timeout 300 cargo test -p engine --release \
        --test arex2_long_repro -- --ignored --nocapture --test-threads=1 \
        >"$OUT/test-$label.log" 2>&1
    rc=$?
    verdict=ok
    grep -q "DEVICE_LOST\|DeviceLost" "$OUT/test-$label.log" && verdict=HANG
    grep -q "OutOfBudget" "$OUT/test-$label.log" && verdict=OOM
    last=$(grep "^chunk" "$OUT/test-$label.log" | tail -1)
    echo "$label: rc=$rc verdict=$verdict | $last" | tee -a "$LOG"
}

# the 32 repeat checks the boundary's stability (a race would flip it)
for pair in 29:29 30:30 31:31 32:32 32b:32 33:33 34:34 35:35 36:36; do
    run_repro "T${pair%%:*}" PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=${pair##*:}
done

echo "=== arex2-long-debug10 done: $OUT ==="