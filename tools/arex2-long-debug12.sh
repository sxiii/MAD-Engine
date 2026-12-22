#!/bin/sh
# arex2-long-debug12.sh — AR4 blocker, round 12: inside the attention mixer of layer 31. Round 11
# pinned the hang to layer 31's attention mixer (PF_MIX_BREAK=31 still hangs) and showed it is not
# the round width, the context or the KV format. The engine now carries PF_ATTN_STAGE (0..3: stop
# after the qkv projections / prep / the dense rounds / the pack) and PF_ATTN_LAYER (limit the stop
# to one layer). All runs: PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32, layer 31 unless
# noted:
#   W0..W3  PF_ATTN_STAGE = 0..3 — which phase of layer 31's mixer hangs;
#   W4/W5   PF_ATTN_LAYER = 27 / 3 with stage 2 — the same phase on two layers that pass (control);
#   W6      the control repeat (no stage: expect the hang).
# Results in bench/results/arex2-long-debug12-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug12-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery12.txt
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

B="PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 PF_ATTN_LAYER=31"
run_repro W0-stage0 $B PF_ATTN_STAGE=0
run_repro W1-stage1 $B PF_ATTN_STAGE=1
run_repro W2-stage2 $B PF_ATTN_STAGE=2
run_repro W3-stage3 $B PF_ATTN_STAGE=3
run_repro W4-layer27-rounds PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 PF_ATTN_LAYER=27 PF_ATTN_STAGE=2
run_repro W5-layer3-rounds PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 PF_ATTN_LAYER=3 PF_ATTN_STAGE=2
run_repro W6-control PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32

echo "=== arex2-long-debug12 done: $OUT ==="