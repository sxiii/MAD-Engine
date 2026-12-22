#!/bin/sh
# arex2-long-debug13.sh — AR4 blocker, round 13: the alternation check. Round 12's surprise: with
# layer 31's mixer stopped at different phases, stage 1 (after prep) HUNG, stage 2 (after the dense
# rounds) PASSED, stage 3 (after the pack) HUNG — a prefix hangs while its superset passes, which
# rules out "one kernel hangs". Either the verdicts are flaky (then repeats flip them) or the hang
# tracks the recording's ending (then they are stable and the trigger is structural). This battery
# repeats each stopping point twice and adds stage 4 (the FULL mixer recorded, the break before the
# residual add — isolating "break after the mixer" from "the mixer's dispatch set"):
#   X1/X2  stage 1 twice, X3/X4 stage 2 twice, X5/X6 stage 3 twice, X7/X8 stage 4 twice,
#   X9     the no-stage control (expect the hang).
# All: PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 PF_ATTN_LAYER=31. Results in
# bench/results/arex2-long-debug13-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug13-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery13.txt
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
run_repro X1-stage1-a $B PF_ATTN_STAGE=1
run_repro X2-stage1-b $B PF_ATTN_STAGE=1
run_repro X3-stage2-a $B PF_ATTN_STAGE=2
run_repro X4-stage2-b $B PF_ATTN_STAGE=2
run_repro X5-stage3-a $B PF_ATTN_STAGE=3
run_repro X6-stage3-b $B PF_ATTN_STAGE=3
run_repro X7-stage4-a $B PF_ATTN_STAGE=4
run_repro X8-stage4-b $B PF_ATTN_STAGE=4
run_repro X9-control PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32

echo "=== arex2-long-debug13 done: $OUT ==="