#!/usr/bin/env bash
# QM5 needle hang, round 2 (2026-12-21): the bisect showed every truncated trunk (PF_LAYERS 1/3/4/8)
# clears the full 124,916-token prefill in seconds while the full 40-layer trunk dies at ~100-102K
# positions — and both deaths came ~110-136 s into a sustained-load run. Two hypotheses remain:
#   depth  — something at cache positions past ~100K (then PF_LAYERS=20, half the attention work at
#            the same depth, hangs at ~100K too);
#   load   — sustained near-max bandwidth/power stalls a dispatch past the ring timeout (then
#            PF_LAYERS=20 survives past 100K, PF_LAYERS=39 — nine of ten attention layers — dies).
# Case 3 (240K) afterwards: full work at twice the depth; depth-bound dies at ~100K again, load-bound
# dies later or not at all.
set -uo pipefail
cd "$(dirname "$0")/.."
export MAD_ENGINE_QWEN36="${QWEN36_GGUF:-$HOME/ai-models/qwen36/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf}"
[ -f "$MAD_ENGINE_QWEN36" ] || { echo "no model at $MAD_ENGINE_QWEN36" >&2; exit 1; }

run() {
    local label="$1"; shift
    echo
    echo "=== $label: ${*:-<defaults>}"
    local t0=$SECONDS
    env "$@" cargo test -p engine --release --test q35_needle -- \
        --ignored --exact needle_logprob --nocapture 2>&1 |
        grep -E 'prefill 1[0-2][0-9]|test result|panicked|DeviceLost|ranks|finished in' | tail -6
    echo "=== $label rc=${PIPESTATUS[0]} after $((SECONDS - t0))s"
}

run layers20-half-attn PF_LAYERS=20 NEEDLE_ONLY=128000
run layers39-nine-attn PF_LAYERS=39 NEEDLE_ONLY=128000
run case3-240k-full NEEDLE_ONLY=240000

echo
echo "=== bisect 2 done"