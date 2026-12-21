#!/usr/bin/env bash
# QM5 gate 2 bisect (2026-12-21): the needle test at 262144 hung the compute ring in prefill
# chunk 100,352..101,376 of case 2 (kOchreRetryBudget, ~128K prompt) — the first time q35 prefill
# ever passed ~64K, and attn_dense is the first kernel that attends the whole cache (qwen4's
# prefill never reads past MAX_CELLS = 2051 cells thanks to the indexer). This script reruns case 2
# with PF_LAYERS cutting the trunk at increasing depth: the hang's family shows by which cut still
# hangs. Layers 0..2 are GDN; layer 3 is the first dense attention (full_attention_interval 4).
# A hung run ends by itself: ring timeout -> reset -> VK_ERROR_DEVICE_LOST -> the test panics.
set -uo pipefail
cd "$(dirname "$0")/.."
export MAD_ENGINE_QWEN36="${QWEN36_GGUF:-$HOME/ai-models/qwen36/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf}"
[ -f "$MAD_ENGINE_QWEN36" ] || { echo "no model at $MAD_ENGINE_QWEN36" >&2; exit 1; }

run() {
    local label="$1"; shift
    echo
    echo "=== $label: ${*:-<defaults>}"
    env "$@" NEEDLE_ONLY=128000 cargo test -p engine --release --test q35_needle -- \
        --ignored --exact needle_logprob --nocapture 2>&1 |
        grep -E 'prefill (9[0-9]|10[0-9])|test result|panicked|DeviceLost|ranks|FAILED|ok\.' | tail -8
    echo "=== $label rc=${PIPESTATUS[0]}"
}

run full                       # reproduce: expect the hang at 100352..101376
run layers1-gdn0-moe PF_LAYERS=1   # one GDN layer + its MoE: no attention at all
run layers3-gdn-only PF_LAYERS=3   # layers 0-2, still no attention
run layers4-first-attn PF_LAYERS=4 # + layer 3, the first dense attention
run layers8-two-attn PF_LAYERS=8   # + layer 7

echo
echo "=== bisect done"