#!/bin/sh
# arex2-long-debug11.sh — AR4 blocker, round 11: inside layer 31. Round 10 pinned the boundary:
# PF_LAYERS=31 passes, PF_LAYERS=32 hangs deterministically (twice) on chunk 1 (pos 2048) of a
# 2048-chunk prefill at ctx 32768 — layer 31 is the 8th attention layer (il % 4 == 3: 3,7,11,15,
# 19,23,27,31), structurally identical to the seven that pass. This battery separates the candidate
# axes, all on the fast 2112-token prompt unless noted (PF_CTX=32768 PF_CHUNK=2048 PF_LAYERS=32):
#   U1  PF_MIX_BREAK=31 — layer 31's attention mixer runs, its FFN does not;
#   U2/U3  ATT_ROUND=256 / 128 — the round width (rounds per chunk: 8 / 16 instead of 32);
#   U4/U5  PF_CTX=65536 / 16384 — the dense_chunks_pf split (nch 32 / 8, span 2048 both);
#   U6  PF_CTX=131072 KV_Q8=1 — the server's exact split (nch 33, span 4032) on the short prompt;
#   U7/U8  PF_CHUNK=1024 — chunk 1 at pos 1024 keeps every column inside c=0 (span 2048): if it
#       hangs, the c>=1 partial-tile path is not required;
#   U9  the T32 control repeat;
#   U10  PF_LAYERS=31 on the FULL 19483-token prompt — the 31-layer cut must also pass long.
# Results in bench/results/arex2-long-debug11-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug11-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/battery11.txt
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

B="PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32"
run_repro U1-mixbreak31 $B PF_MIX_BREAK=31
run_repro U2-round256 $B ATT_ROUND=256
run_repro U3-round128 $B ATT_ROUND=128
run_repro U4-ctx65k PF_CTX=65536 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro U5-ctx16k PF_CTX=16384 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro U6-ctx131k-q8 PF_CTX=131072 KV_Q8=1 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro U7-chunk1024 PF_CTX=32768 PF_CHUNK=1024 PF_PROMPT=2112 PF_LAYERS=32
run_repro U8-chunk1024-q8 PF_CTX=131072 KV_Q8=1 PF_CHUNK=1024 PF_PROMPT=2112 PF_LAYERS=32
run_repro U9-control PF_CTX=32768 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32
run_repro U10-layers31-long PF_CTX=32768 PF_CHUNK=2048 PF_LAYERS=31

echo "=== arex2-long-debug11 done: $OUT ==="