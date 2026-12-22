#!/bin/sh
# arex2-long-debug8.sh — AR4 blocker, round 8: the in-process bisection battery. Round 7's repro
# (arex2_long_repro) caught the hang red-handed: ctx 32768, chunk 2048, F16 KV — chunk 0 (pos 0)
# completes in 2.0 s, chunk 1 (pos 2048) loses the GPU (VK_ERROR_DEVICE_LOST). Chunk 512 never
# hangs; the server's chunk-2048 runs usually get past chunk 1, so the hang is layout/timing
# sensitive — but in-process it is reproducible, and the engine's own bisection env applies:
# PF_UNTIL_GDN (stop after layer 0's mixer), PF_GDN_STAGE (stop inside layer 0's GDN at a stage),
# PF_LAYERS (cut the trunk), PF_MIX_BREAK. The battery, all at ctx 32768 / chunk 2048 / F16 KV
# unless noted:
#   R0  the plain repro again (determinism check);
#   R0b PF_PROMPT=2112 — two chunks only: does chunk 1 hang on a 2K-token prompt too (position-
#       dependent) or only inside the 19.5K prompt (cumulative)?
#   R1  PF_UNTIL_GDN=1 — stop after layer 0's GDN mixer add;
#   R2..R5  PF_GDN_STAGE=0..3 — stop inside layer 0's GDN at projections / conv / delta / norm;
#   R6  PF_LAYERS=1 — the whole of layer 0;
#   R7  PF_LAYERS=17 — the first 17 layers;
#   R8  KV_Q8=1 PF_CTX=131072 — the server's exact configuration (q8 KV, 2048 chunks);
#   R9  PF_LAYERS=63 — all but the last layer.
# A hang shows as DeviceLost in the test log; a clean run finishes the prefill and the tail step.
# Results in bench/results/arex2-long-debug8-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug8-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery8.txt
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

run_repro R0-repro PF_CTX=32768 PF_CHUNK=2048
run_repro R0b-short PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112
run_repro R1-untill-gdn PF_CTX=32768 PF_CHUNK=2048 PF_UNTIL_GDN=1
run_repro R2-stage0 PF_CTX=32768 PF_CHUNK=2048 PF_GDN_STAGE=0
run_repro R3-stage1 PF_CTX=32768 PF_CHUNK=2048 PF_GDN_STAGE=1
run_repro R4-stage2 PF_CTX=32768 PF_CHUNK=2048 PF_GDN_STAGE=2
run_repro R5-stage3 PF_CTX=32768 PF_CHUNK=2048 PF_GDN_STAGE=3
run_repro R6-layer1 PF_CTX=32768 PF_CHUNK=2048 PF_LAYERS=1
run_repro R7-layer17 PF_CTX=32768 PF_CHUNK=2048 PF_LAYERS=17
run_repro R8-q8-131k KV_Q8=1 PF_CTX=131072 PF_CHUNK=2048
run_repro R9-layer63 PF_CTX=32768 PF_CHUNK=2048 PF_LAYERS=63

echo "=== arex2-long-debug8 done: $OUT ==="