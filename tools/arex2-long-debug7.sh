#!/bin/sh
# arex2-long-debug7.sh — AR4 blocker, round 7: the in-process matrix. Round 6 localized the hang to
# the prefill chunk shape at the SERVER's context: the full 19534-token prompt dies at
# --prefill-chunk 2048 (10 chunks) and 1024 (20 chunks) but SURVIVES at 512 (39 chunks), and the
# same full prompt survived at --ctx 32768 (debug2 B) while dying at --ctx 131072 in 8 of 9 runs.
# The AR2 gates only ever ran in-process at CTX 8192, so the server's 131072 split (dense_chunks_pf:
# 33 chunks of span 4032 instead of 16 of 2048) is untested territory. arex2_long_repro runs the
# same prefill35d path in-process with per-chunk stderr lines — the last line before a hang is the
# hung chunk — at four (ctx, chunk) points:
#   A. ctx 131072, chunk 2048 (the server's default: expect the hang, see which chunk);
#   B. ctx 131072, chunk 512 (the server configuration that survived: expect clean);
#   C. ctx 32768, chunk 2048 (debug2 B's surviving server config: expect clean);
#   D. ctx 131072, chunk 1024 (round 6's crashing server config: expect the hang).
# Each run under `timeout 420`; a device-lost panic ends the run and the next starts fresh (the
# ring reset has proven reliable across processes tonight). Results in
# bench/results/arex2-long-debug7-<stamp>/. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/arex2-long-debug7-$STAMP}
mkdir -p "$OUT" || exit 1
LOG=$OUT/matrix7.txt
[ -f "$MODEL" ] || { echo "missing model $MODEL"; exit 1; }

run_repro() { # $1 label, rest: env assignments for the test process
    label=$1; shift
    echo "=== $label: $* ===" | tee -a "$LOG"
    env "$@" timeout 420 cargo test -p engine --release --test arex2_long_repro \
        -- --ignored --nocapture --test-threads=1 >"$OUT/test-$label.log" 2>&1
    rc=$?
    echo "$label: rc=$rc" | tee -a "$LOG"
    tail -5 "$OUT/test-$label.log" | tee -a "$LOG"
}

run_repro A-2048-ctx131k MAD_ENGINE_AREX2=$MODEL PF_CTX=131072 PF_CHUNK=2048
run_repro B-512-ctx131k MAD_ENGINE_AREX2=$MODEL PF_CTX=131072 PF_CHUNK=512
run_repro C-2048-ctx32k MAD_ENGINE_AREX2=$MODEL PF_CTX=32768 PF_CHUNK=2048
run_repro D-1024-ctx131k MAD_ENGINE_AREX2=$MODEL PF_CTX=131072 PF_CHUNK=1024

echo "=== arex2-long-debug7 done: $OUT ==="