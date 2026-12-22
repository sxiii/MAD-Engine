#!/bin/sh
# arex2-long-debug16.sh — AR4 blocker, round 16: the partial-sync bisection. Round 15: MAD_SYNC=1
# (one dispatch in flight) PASSES 2/2 where the plain config HANGS 5/5 (round 14), and
# RADV_DEBUG=llvm still HANGS 3/3 — so no infinite-loop kernel, no ACO codegen; the hang needs
# CONCURRENT dispatches inside one large command buffer. New engine knobs MAD_SYNC_K=N (flush every
# N-th dispatch) and MAD_SYNC_KN=name (flush after every dispatch of one kernel) bisect WHERE the
# serialization is needed. Config: the reliable hanger — PF_CTX=131072 KV_Q8=1 chunk 2048 prompt
# 2112 (two chunks), 32 layers.
#   V0     plain control (expect the hang, this cycle's baseline)
#   V1..V8 MAD_SYNC_K = 512,128,32,8 — the flush-distance threshold
#   V9..V10 MAD_SYNC_KN=attn_dense (the KV reader), V11 attn_prep (the KV writer),
#   V12 pf_gdn_delta35 (the state reader), V13 pf_gdn_conv35 (the window reader)
# Results in bench/results/arex2-long-debug16-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug16-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery16.txt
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

run_repro V0-control
run_repro V1-k512-a MAD_SYNC_K=512
run_repro V2-k512-b MAD_SYNC_K=512
run_repro V3-k128-a MAD_SYNC_K=128
run_repro V4-k128-b MAD_SYNC_K=128
run_repro V5-k32-a MAD_SYNC_K=32
run_repro V6-k32-b MAD_SYNC_K=32
run_repro V7-k8 MAD_SYNC_K=8
run_repro V8-k1 MAD_SYNC_K=1
run_repro V9-kn-attn-dense-a MAD_SYNC_KN=attn_dense
run_repro V10-kn-attn-dense-b MAD_SYNC_KN=attn_dense
run_repro V11-kn-attn-prep MAD_SYNC_KN=attn_prep
run_repro V12-kn-gdn-delta MAD_SYNC_KN=pf_gdn_delta35
run_repro V13-kn-gdn-conv MAD_SYNC_KN=pf_gdn_conv35

echo "=== arex2-long-debug16 done: $OUT ==="