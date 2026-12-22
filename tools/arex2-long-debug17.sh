#!/bin/sh
# arex2-long-debug17.sh — AR4 blocker, round 17: the RADV hang report. Round 16: ANY partial sync
# (every 512 dispatches, or after any one of attn_dense/attn_prep/pf_gdn_delta35/pf_gdn_conv35)
# turns the 5/5 hanger green — the hang needs a long unsplit dispatch run inside one command
# buffer. Mesa's own tool for this: RADV_DEBUG=hang writes $HOME/radv_dumps_<pid>_<time>/ with
# trace.log marking "the last trace point reached by the CP" (the hung command itself), the bound
# pipeline's SPIR-V, and umr wave/ring dumps. If the forced syncshaders behind it hide the race the
# runs pass — which is itself the answer (shader-level overlap). Either way we learn where it lives.
#   W1/W2  RADV_DEBUG=hang, the reliable hanger (ctx 131072 q8, chunk 2048, prompt 2112, 32 layers)
#   W3     RADV_DEBUG=hang + MAD_KTRACE=1 (dispatch trace beside the CP trace)
# Each run's radv_dumps_* is copied into the results dir. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug17-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery17.txt
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

run_repro() { # $1 label, rest: env assignments for the test process
    label=$1; shift
    echo "=== $label: $* ===" | tee -a "$LOG"
    before=" $(ls -d "$HOME"/radv_dumps_* 2>/dev/null | tr '\n' ' ') "
    env MAD_ENGINE_AREX2=$MODEL KV_Q8=1 PF_CTX=131072 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 \
        "$@" timeout 600 cargo test -p engine --release \
        --test arex2_long_repro -- --ignored --nocapture --test-threads=1 \
        >"$OUT/test-$label.log" 2>&1
    rc=$?
    verdict=ok
    grep -q "DEVICE_LOST\|DeviceLost" "$OUT/test-$label.log" && verdict=HANG
    grep -q "OutOfBudget" "$OUT/test-$label.log" && verdict=OOM
    last=$(grep "^chunk" "$OUT/test-$label.log" | tail -1)
    echo "$label: rc=$rc verdict=$verdict | $last" | tee -a "$LOG"
    # copy only the radv dump dirs this run created
    for d in "$HOME"/radv_dumps_*; do
        [ -d "$d" ] || continue
        case "$before" in *" $d "*) continue ;; esac
        cp -r "$d" "$OUT/" 2>/dev/null && echo "  dump copied: $(basename "$d")" | tee -a "$LOG"
    done
}

run_repro W1-hang-a RADV_DEBUG=hang
run_repro W2-hang-b RADV_DEBUG=hang
run_repro W3-hang-ktrace RADV_DEBUG=hang MAD_KTRACE=1

echo "=== arex2-long-debug17 done: $OUT ==="